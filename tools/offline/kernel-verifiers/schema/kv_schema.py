#!/usr/bin/env python3
"""Kernel evidence certificates: the schema, the digests and the checker (Python 3 standard library only).

A certificate records one verifier's verdict on one obligation of one kernel, pinned to the exact contract and binary
it was checked against:

  kernel_id        "<backend>/<role>", a kernel of the contract manifest (schema/contracts.json)
  symbol           the binary's kernel symbol; must equal the manifest's
  binary_sha256    SHA-256 of the binary (see binary_sha256 below); must equal the value computed here
  contract_sha256  SHA-256 of the kernel's canonical contract; must equal the value computed here
  obligation       frame_ok | exec_ok | read_ok | rho_ok
  discharger       sentryward | tensorlean | litmus
  verifier_version "<discharger>@<version>": the SentryWard commit (40 hex digits), the TensorLean release, or the
                   litmus runner label
  status           pass | fail | pending | unsupported
  evidence         per status and discharger (see EVIDENCE below); optional only for pending
  cert_sha256      SHA-256 of the canonical JSON of every other field: an edit that is not re-sealed is refused

The four obligations are the clauses of a kernel contract that the proofs assume and an external verifier or a
hardware test can discharge:

  frame_ok  every load and store of every launch in the declared domain stays inside the declared read, write and
            scratch spans
  exec_ok   every launch in the declared domain runs to completion with no data race, undefined behavior or fault,
            under the declared preconditions and layout
  read_ok   every output is unchanged when every byte outside the declared read spans is poisoned: the kernel reads
            nothing it does not declare
  rho_ok    every output element satisfies the kernel kind's local relation rho over the inputs its exact semantics
            reads, and does not depend on the initial scratch bytes

Spans. Each kernel row's `ins`, `outs` and `scratch` list its buffers' byte sizes by kind: `{"step": [per_row,
per_req, fixed]}` for a buffer sized by the step (`rows * per_row + reqs * per_req + fixed` bytes) or `{"plan":
granule}` for a plan-sized pool (a positive multiple of `granule` bytes), or `{"plan_tail": [granule, tail]}` for a
pool with a last part (whole granules of `granule` bytes, then `tail` bytes).

Digests. contract_sha256 is the SHA-256 of the canonical JSON (sorted keys, no spaces, ASCII) of the object
{backend, target, shape, kernel row without id, matches_shape, deployed and the gate markers unmapped_family,
group_family, bindings_declared and needs_params}. The row's `id` is its index in the table, not a term of the
contract, so adding or reordering rows never changes another row's digest; the row's `symbol` is a term of it. binary_sha256 is the code object's own SHA-256
when the plugin's adopted build manifest records one for the symbol (basis "code_object"; see adopted_pins);
otherwise it is the SHA-256 of the canonical binary descriptor {backend, target, symbol, fixes} (basis "descriptor"),
which changes with the symbol or a compiled width. A `pass` needs basis "code_object": a verdict counts only
against pinned bytes.

The Rust programs around this file are not on `main`: the Rust half of `kernel-verifiers`, the exporter `kv-export`, the
litmus and clean receipt runners and the server boot that read the receipt table. The tag archive/pre-v11-cutover has
them. Comments here name them for the form of what they wrote or read.

Usage:
  kv_schema.py check [--production] [--deployed KEYS] [--root DIR] [--trusted FILE]
                                     the clean kernel evidence (kv_clean.clean_check): every sealed receipt under
                                     DIR/evidence/clean/ is well formed and is the receipt of a deployed line of KEYS
                                     (default std/kernels/receipts/receipt_keys.d) at that line's own path; the
                                     compiled receipt table (receipt-table), the per-backend kernel-evidence counts
                                     (DIR/evidence/counts/<backend>.md) and FILE's index of them (default
                                     trust/README.md) are their regenerations. With --production every deployed
                                     line must also be backed by its sealed receipt (kv_clean.clean_backing)
  kv_schema.py seed  [--root DIR]    rebuild certs/<backend>.litmus.json from the sealed receipts under
                                     evidence/<backend>/ (a certificate exists if and only if its receipt does), then
                                     regenerate certs/<backend>.seed.json: one pending certificate per kernel and
                                     obligation, with the default discharger, except where certs/ already holds
                                     that discharger's result
  kv_schema.py record LOG --deployed KEYS [--log RUNLOG] [--root DIR]
                                     record every `RESULT {json}` line of a clean receipt run's LOG against the clean
                                     deployed rows KEYS (std/kernels/receipts/receipt_keys.d, kv_clean.py): the
                                     row's sealed receipt (DIR/evidence/clean/<target>/<entry>[@<group>].litmus); a line
                                     whose key is no deployed line's key byte for byte (canonical JSON) is refused, naming
                                     the differing fields, and so is a line with no deployed line for its entry;
                                     each receipt's log_sha256 is RUNLOG's SHA-256 when given (the runner's
                                     `--receipt-out FILE` writes the RESULT line to FILE and its run log to FILE.log),
                                     else LOG's
  kv_schema.py receipt-table --deployed KEYS [--root DIR]
                                     print the compiled receipt table a server's boot reads, from the sealed clean receipts backing the deployed lines KEYS (kv_clean.py)
  kv_schema.py digests KERNEL_ID     print the kernel's contract and binary digests
  kv_schema.py summary [--deployed KEYS] [--root DIR] [--write [--trusted FILE]]
                                     print the kernel-evidence table: per backend, obligation and discharger, the clean
                                     deployed rows KEYS (default std/kernels/receipts/receipt_keys.d; absent, no
                                     rows) counted pass when their sealed receipt backs them, fail or unsupported as it
                                     records, else pending (kv_clean.clean_summary); with --write, write it split by
                                     backend instead, one whole file per backend (DIR/evidence/counts/<backend>.md,
                                     deleting a backend's file once it has no deployed row) and FILE's generated block
                                     (TABLE_BEGIN to TABLE_END, default trust/README.md), an index of those files
                                     that holds no count: the only way either changes, and a seal for one backend
                                     changes only that backend's file. The schema's tests check them
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# kv_clean (the clean deployed rows) sits beside this file; under `python3 -I` the script's directory is not on the
# path, so it is put there (this tool's own directory, nothing else).
sys.path.insert(0, str(Path(__file__).resolve().parent))

CONTRACTS_SCHEMA = "coral-kernel-contracts/2"
CODE_OBJECTS_SCHEMA = "coral-kernel-code-objects/1"
# The members of one contract row, as `kv-export` wrote them: every row has exactly these, plus
# an optional `deployed` marker (deployed rows). A row with a member outside the form (a stale `family`, a misspelled
# `exact`) or one missing would otherwise be hashed as-is and could match certificates sealed over the wrong form.
ROW_KEYS = frozenset({"id", "role", "symbol", "rows_lo", "rows_hi", "comm", "exact", "ins", "outs", "scratch", "pre",
                      "fixes", "matches_shape"})
# `covered_rows: [lo, hi]`, optional (no row of the manifest has it): a span inside [rows_lo, rows_hi] that every
# recorded run must reach; record refuses a run whose cases do not (row_claim_errors).
ROW_OPTIONAL_KEYS = frozenset({"deployed", "covered_rows"})
# A deployed (h100-live) row: no `matches_shape` (it is not built for the manifest's shape), and the declaration's
# fields beside the contract (EntryDecl: what the kernel ensures for others, exact extents, written views, sum stages).
DEPLOYED_ROW_KEYS = ROW_KEYS - {"matches_shape"}
# A launch group's row adds its member roles in launch order, its repeated segment and, required, its
# family (the composed op: an entry row has none, its family is the declaration's).
# `unmapped_family` marks an entry or group row whose family names no family.rs operator, so its precondition list has
# no contract to be checked against (kernel-verifiers coverage); `group_family` marks a group member naming its group's
# family and `bindings_declared` a multi-member group, whose outputs and member-parameter bindings are declared, not
# derived; `needs_params` a row carrying a multi-writer precondition whose declaration names no
# params; `unregistered_fns` an entry row naming extent or view functions the litmus registry
# (deployed::named_fns) does not hold, so no run can derive them and no receipt can back the row;
# `outside_readers: "checked"` a multi-member group whose program's launch plans passed Conformance's reader rule
# (kernel-verifiers readers.rs), which is the only way a group
# leaves `bindings_declared`; Its bindings are in its
# key (the group's `launch_config.bindings`), so a changed binding re-keys it. `writers_derived` lists the row's
# multi-writer preconditions whose declared writer list equals the set kernel-verifiers derived from the program's launch
# plans (deployed/writers.rs), `writers_differ` each one
# whose declared list differs from that set (`"<id>: declared but not derived ...; derived but not declared ..."`), and `outputs_derived: true` marks a group-family member whose group the reader rule checked; each is the only
# way its precondition or member leaves UNDERIVED.
# None of the markers is part of the contract digest. One more,
# `fast_math`, lists the fast-math words of the row's builds (kv-export's `fast_math_words`: every compiler flag a code
# object records but flush to zero); it is never refused itself (a clean receipt must refuse its planted numeric
# controls whatever the build, kv_clean.clean_receipt_gaps). It is not in the digest either: the code object's own
# SHA-256 pins the build.
DEPLOYED_ROW_OPTIONAL_KEYS = ROW_OPTIONAL_KEYS | {"ensures", "extents", "written", "sums", "members", "repeat",
                                                 "discharges", "member_ops", "outputs", "unmapped_family",
                                                 "group_family", "bindings_declared",
                                                 "needs_params", "unregistered_fns", "launch_requires",
                                                 "standalone_key", "workspace",
                                                 "outside_readers", "admissible", "writers_derived",
                                                 "writers_differ", "outputs_derived", "fast_math"}
# A group row's `discharges`: the preconditions its members' own writers discharge inside the group (kernel-verifiers
# deployed/discharge.rs), `{member, pre, writer, relation}` each. Until receipts carry per-relation verdicts each is a
# go/no-go caveat; the ensures-arm rule then requires the writer's receipt to pass `relation`.
# Its `member_ops` ([{member, reads, writes}], every member once in launch order: the group operands its parameters are
# bound to, by its kernel-table signature) and `outputs` (the group's external written operands) are what the
# `no_contract_output` member status is checked against (no_contract_errors).
GROUP_ROW_KEYS = frozenset({"members", "family", "discharges", "member_ops", "outputs"})
CERTS_SCHEMA = "coral-kernel-certs/1"
OBLIGATIONS = ("frame_ok", "exec_ok", "read_ok", "rho_ok")
STATUSES = ("pass", "fail", "pending", "unsupported")
# What each discharger can decide, and on which targets. SentryWard and TensorLean read PTX, so they apply only to
# targets with a PTX front end (NVIDIA `sm_*`); the litmus harness runs the binary, so it applies everywhere.
DISCHARGERS = {
    "sentryward": {"obligations": {"frame_ok", "exec_ok"}, "ptx_only": True, "version": re.compile(r"[0-9a-f]{40}")},
    "tensorlean": {"obligations": {"exec_ok", "rho_ok"}, "ptx_only": True, "version": re.compile(r"[\w.+-]+")},
    "litmus": {"obligations": set(OBLIGATIONS), "ptx_only": False, "version": re.compile(r"[\w.+-]+")},
}
# The litmus runner that recomputes the reference footprint on the CPU: it never runs the binary, so it cannot pass.
LITMUS_CPU_RUNNER = "cpu-reference"
# The SentryWard report flags (the coral-evidence/1 record convention) each obligation needs, all true, per run.
SENTRYWARD_FLAGS = {
    "frame_ok": ("footprint_passed", "writes_contained", "reads_contained", "no_limitations", "assumptions_pinned"),
    "exec_ok": ("race_free", "no_limitations", "assumptions_pinned"),
}

REQUIRED = ("kernel_id", "symbol", "binary_sha256", "contract_sha256", "obligation", "discharger",
            "verifier_version", "status", "cert_sha256")
OPTIONAL = ("evidence",)
HEX64 = re.compile(r"[0-9a-f]{64}")

ROOT = Path(__file__).resolve().parent.parent
# The kernel plugins, whose kernels/*/manifests/ hold the adopted build manifests the code-object pins come from.
PLUGINS = ROOT.parent.parent.parent / "std" / "kernels"


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha256_of(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def is_ptx_target(target: str) -> bool:
    return target.startswith("sm_")


# ---------------------------------------------------------------- the manifest


# A row's members that are not terms of its contract: `id` (its index in the table) and the gate markers.
NOT_CONTRACT = ("id", "matches_shape", "deployed", "standalone_key", "unmapped_family", "group_family",
                "bindings_declared", "needs_params", "unregistered_fns",
                "outside_readers", "covered_rows", "writers_derived", "writers_differ",
                "outputs_derived", "fast_math")


def contract_row(row: dict) -> dict:
    """The terms of contract row `row` that its contract_sha256 binds: every member but NOT_CONTRACT (`id` and the gate
    markers). The symbol is one of them."""
    return {k: v for k, v in row.items() if k not in NOT_CONTRACT}


@dataclass
class Kernel:
    kernel_id: str
    backend: str
    target: str
    row: dict
    contract_sha256: str
    binary_sha256: str
    binary_basis: str   # "code_object" | "descriptor"
    live: bool = False  # in a deployed backend's block (the block's `deployed` flag, from the program table)


class Manifest:
    """The contract manifest plus the pinned code objects, indexed by kernel id."""

    def __init__(self, contracts: dict, code_objects: dict | None = None):
        if contracts.get("schema") != CONTRACTS_SCHEMA:
            raise ValueError(f"contract manifest schema is {contracts.get('schema')!r}, expected {CONTRACTS_SCHEMA!r}")
        code_objects = code_objects or {"schema": CODE_OBJECTS_SCHEMA, "backends": {}}
        if code_objects.get("schema") != CODE_OBJECTS_SCHEMA:
            raise ValueError(f"code-object pins schema is {code_objects.get('schema')!r}, "
                             f"expected {CODE_OBJECTS_SCHEMA!r}")
        pins = code_objects.get("backends", {})
        # The deployed backends: the blocks the manifest flags `deployed` (one per backend of coral-model-programs'
        # program table, written by `kv-export contracts`). Their rows are written from the release programs and pinned by the
        # deployed report, not by a plugin build manifest.
        self.deployed_backends = tuple(b["backend"] for b in contracts["backends"] if b.get("deployed") is True)
        self.shape = contracts["shape"]
        # Every operator's `requires` and `launch_requires` ([id, expression]), from the IDL (`kv-export contracts`).
        self.operators: dict = contracts.get("operators", {})
        # The AdmissibleOracle constants (`kv-export contracts`' `admissible` block, from coral-offline-litmus: the one
        # source); empty when absent, so every admissible relation is refused.
        self.admissible: dict = contracts.get("admissible") or {}
        self.kernels: dict[str, Kernel] = {}
        self.backends: list[str] = []
        for b in contracts["backends"]:
            backend, target = b["backend"], b["target"]
            live = b.get("deployed") is True
            self.backends.append(backend)
            for row in b["kernels"]:
                kid = f"{backend}/{row['role']}"
                if kid in self.kernels:
                    raise ValueError(f"contract manifest lists {kid} twice")
                keys, optional = ((DEPLOYED_ROW_KEYS, DEPLOYED_ROW_OPTIONAL_KEYS) if live
                                  else (ROW_KEYS, ROW_OPTIONAL_KEYS))
                if live and "members" in row:
                    keys, optional = keys | GROUP_ROW_KEYS, optional - GROUP_ROW_KEYS
                unknown, missing = set(row) - keys - optional, keys - set(row)
                if unknown or missing:
                    raise ValueError(f"contract row {kid} is not in the row form: unknown members {sorted(unknown)}, "
                                     f"missing members {sorted(missing)}")
                # `unmapped_family` and `unregistered_fns` are gate markers, not contract.
                contract = contract_row(row)
                pinned = live_pin(pins.get(backend, {}), row) if live else pins.get(backend, {}).get(row["symbol"])
                if pinned is not None and not HEX64.fullmatch(pinned):
                    raise ValueError(f"code-object pin for {backend} {row['symbol']} is not a SHA-256: {pinned!r}")
                binary = pinned or sha256_of({"backend": backend, "target": target, "symbol": row["symbol"],
                                              "fixes": row["fixes"]})
                self.kernels[kid] = Kernel(
                    kernel_id=kid, backend=backend, target=target, row=row,
                    contract_sha256=sha256_of({"backend": backend, "target": target, "shape": self.shape,
                                               "kernel": contract}),
                    binary_sha256=binary, binary_basis="code_object" if pinned else "descriptor", live=live)
        for backend in pins:
            if backend in self.deployed_backends:
                continue  # a deployed entry with no row is not a malformed manifest
            for sym in pins[backend]:
                if not any(k.backend == backend and k.row["symbol"] == sym for k in self.kernels.values()):
                    raise ValueError(f"code-object pin for {backend} {sym}, which no manifest kernel names")

    @classmethod
    def load(cls, root: Path = ROOT, plugins: Path = PLUGINS, deployed: Path | None = None) -> "Manifest":
        """The manifest under `root` with its pins: the plugins' build manifests, and the deployed rows' pins from
        `kv-export deployed`'s report `deployed` (required once the manifest has a deployed row)."""
        contracts = json.loads((root / "schema" / "contracts.json").read_text(encoding="utf-8"))
        pins = adopted_pins(contracts, plugins)
        has_deployed_rows = any(b.get("deployed") is True and b["kernels"] for b in contracts["backends"])
        if deployed is not None or has_deployed_rows:
            pins["backends"].update(deployed_pins(deployed))
        return cls(contracts, pins)


# The deployed rows (one block per deployed backend, the report's `backends`: coral-model-programs' program table names
# each program's backend) are written by `kv-export contracts` from the release programs. Their pins
# are the code SHA-256s `kv-export deployed` reports. That report is a derived file, passed with --deployed and never
# committed, so it cannot go stale; kv_schema reads that JSON, never a build manifest. Every entry the report lists is pinned: a library image by
# `LiveProgram::pins`, an entry of a program's own image by `LiveProgram::code_image` (its image manifest's digest). A
# contract row whose image has no pinned bytes carries key.code_sha256 UNPINNED_SHA256: no pass possible.
DEPLOYED_REPORT_SCHEMA = "coral-deployed-kernels/1"
UNPINNED_SHA256 = "0" * 64


NO_DEPLOYED_REPORT = ("the deployed report was not given: generate it with `kv-export deployed > FILE` and pass "
                      "--deployed FILE (kv-export is at the tag archive/pre-v11-cutover)")


def deployed_report(path: Path | None) -> dict:
    """`kv-export deployed`'s report at `path`. No path or a missing file is an error, never an empty report: an absent
    report would silently empty the deployed pins and the coverage check."""
    if path is None:
        raise ValueError(NO_DEPLOYED_REPORT)
    if not path.is_file():
        raise ValueError(f"{path} missing: run kv-export deployed")
    rep = json.loads(path.read_text(encoding="utf-8"))
    if rep.get("schema") != DEPLOYED_REPORT_SCHEMA:
        raise ValueError(f"{path}: schema is {rep.get('schema')!r}, expected {DEPLOYED_REPORT_SCHEMA!r}")
    live = rep.get("backends")
    if not isinstance(live, list) or not live or not all(isinstance(b, str) for b in live):
        raise ValueError(f"{path}: `backends` is not a non-empty list of deployed backend names")
    for r in rep.get("rows", []):
        if r.get("backend") not in live:
            raise ValueError(f"{path}: {r.get('program')} names backend {r.get('backend')!r}, not one of {live}")
    return rep


def deployed_pins(path: Path | None) -> dict:
    """The deployed rows' pins from `kv-export deployed`'s report: `{backend: {(target, program, symbol): code_sha256}}`
    (a kernel is its program's own pinned image and symbol, at the key's target, the exact
    key-form string `EntryDecl::key` uses). A report row with no target is refused, never defaulted. An entry its
    program still lists as undeclared (the report's `undeclared`) pins nothing: it has no contract row. Inside one
    (backend, target, program), one symbol pinned to two code objects is refused."""
    rep = deployed_report(path)
    pending = {(u.get("program"), u.get("entry")) for u in rep.get("undeclared", [])}
    out: dict = {}
    for r in rep["rows"]:
        if (r["program"], r["symbol"]) in pending:
            continue
        target = r.get("target")
        if not isinstance(target, str) or not target:
            raise ValueError(f"{path}: {r['backend']} {r['program']} {r['symbol']} names no target")
        at = (target, r["program"], r["symbol"])
        had = out.setdefault(r["backend"], {}).setdefault(at, r["code_sha256"])
        if had != r["code_sha256"]:
            raise ValueError(f"{path}: {r['backend']} {target} {r['program']} {r['symbol']} is pinned to two code "
                             f"objects ({had}, {r['code_sha256']})")
    return out


def live_pin(pins: dict, row: dict) -> str | None:
    """The pin of deployed row `row` among one backend's deployed pins ([`deployed_pins`]): the pin of
    (its key's target, program, symbol) for every program in its deployments, which must agree (a row is checked only
    against its own programs' images, so a row citing another program's digest fails its key check). None when no
    deployment pins it."""
    d = row.get("deployed") if isinstance(row.get("deployed"), dict) else {}
    key = d.get("key") if isinstance(d.get("key"), dict) else {}
    target, deps = key.get("target"), d.get("deployments") if isinstance(d.get("deployments"), list) else []
    shas = sorted({pins[(target, p, row["symbol"])] for p in deps if (target, p, row["symbol"]) in pins})
    if len(shas) > 1:
        raise ValueError(f"{row['role']}: its deployments pin {row['symbol']} at {target} to {len(shas)} code objects "
                         f"({', '.join(shas)})")
    return shas[0] if shas else None


def adopted_pins(contracts: dict, plugins: Path = PLUGINS) -> dict:
    """The code-object pins, derived from the plugins' adopted build manifests (the one record of each digest): a
    kernel whose symbol names an entry `<plugins>/<backend>/kernels/*/manifests/<symbol>.manifest` is pinned to that
    manifest's `code-sha256`, the SHA-256 of the code object the build produced. Two manifests for one symbol, or a
    manifest with no `code-sha256`, is refused."""
    pins: dict[str, dict[str, str]] = {}
    for b in contracts["backends"]:
        backend = b["backend"]
        for row in b["kernels"]:
            sym = row["symbol"]
            found = sorted((plugins / backend / "kernels").glob(f"*/manifests/{sym}.manifest"))
            if not found:
                continue
            if len(found) > 1:
                raise ValueError(f"{backend} {sym} has {len(found)} build manifests: "
                                 + ", ".join(str(f.relative_to(plugins)) for f in found))
            m = re.search(r"^code-sha256 ([0-9a-f]{64})$", found[0].read_text(encoding="utf-8"), re.M)
            if not m:
                raise ValueError(f"{found[0].relative_to(plugins)} records no code-sha256")
            pins.setdefault(backend, {})[sym] = m.group(1)
    return {"schema": CODE_OBJECTS_SCHEMA, "backends": pins}


# ---------------------------------------------------------------- certificates


def seal(cert: dict) -> dict:
    """Return `cert` with its cert_sha256 set over every other field."""
    body = {k: v for k, v in cert.items() if k != "cert_sha256"}
    return {**body, "cert_sha256": sha256_of(body)}


def make_cert(m: Manifest, kernel_id: str, obligation: str, discharger: str, verifier_version: str, status: str,
              evidence: dict | None = None) -> dict:
    """A sealed certificate for `kernel_id`, its digests taken from the manifest."""
    k = m.kernels[kernel_id]
    cert = {"kernel_id": kernel_id, "symbol": k.row["symbol"], "binary_sha256": k.binary_sha256,
            "contract_sha256": k.contract_sha256, "obligation": obligation, "discharger": discharger,
            "verifier_version": f"{discharger}@{verifier_version}", "status": status}
    if evidence is not None:
        cert["evidence"] = evidence
    return seal(cert)


def _evidence_errors(cert: dict, k: Kernel | None, pinned: bool) -> list[str]:
    """Every reason `cert`'s status and evidence are refused. `pinned`: whether `k` runs pinned bytes
    ([`has_pinned_bytes`]: its own code object, or for a launch group, whose symbol joins its members' and so is never
    pinned itself, every member's)."""
    status, disc, ob = cert["status"], cert["discharger"], cert["obligation"]
    ev = cert.get("evidence")
    if status == "pending":
        return [] if ev is None or isinstance(ev, dict) else ["evidence must be an object"]
    if not isinstance(ev, dict):
        return [f"status `{status}` needs an evidence object"]
    if status in ("fail", "unsupported"):
        return [] if isinstance(ev.get("reason"), str) and ev["reason"].strip() else \
            [f"status `{status}` needs evidence.reason (why the verifier refused or cannot decide)"]
    # pass
    errs = []
    if k is not None and not pinned:
        errs.append("status `pass` needs a pinned code object (schema/code_objects.json) for the symbol (a group: for "
                    "every member); a verdict on an unpinned binary does not count")
    if disc == "sentryward":
        runs = ev.get("runs")
        if not isinstance(runs, list) or not runs:
            return errs + ["sentryward pass needs evidence.runs (one coral-evidence/1 entry per checked shape)"]
        for i, r in enumerate(runs):
            if not isinstance(r, dict) or not HEX64.fullmatch(str(r.get("input", ""))):
                errs.append(f"evidence.runs[{i}].input is not the SHA-256 of the SentryWard input")
                continue
            rep = r.get("report") if isinstance(r.get("report"), dict) else {}
            bad = [f for f in SENTRYWARD_FLAGS[ob] if rep.get(f) is not True]
            if bad:
                errs.append(f"evidence.runs[{i}].report does not establish {ob}: {', '.join(bad)} not true")
    elif disc == "litmus":
        if not HEX64.fullmatch(str(ev.get("report_sha256", ""))):
            errs.append("litmus pass needs evidence.report_sha256 (SHA-256 of the litmus report)")
        cases = ev.get("cases")
        if not isinstance(cases, list) or not cases or not all(isinstance(c, str) and c.strip() for c in cases):
            errs.append("litmus pass needs evidence.cases (the names of the cases the run checked, at least one)")
        if cert["verifier_version"] == f"litmus@{LITMUS_CPU_RUNNER}":
            errs.append(f"the `{LITMUS_CPU_RUNNER}` litmus runner never runs the binary, so it cannot pass a kernel")
    elif disc == "tensorlean":
        if not HEX64.fullmatch(str(ev.get("proof_sha256", ""))):
            errs.append("tensorlean pass needs evidence.proof_sha256 (SHA-256 of the checked proof)")
    return errs


# The verifier results that state no verdict: `unsupported` (the verifier cannot decide the kernel; evidence.reason
# says why). Its digests record what it was run against, but it attests nothing about those bytes, so a stale binding
# is not an error: it still covers its obligation, counted as not discharged like a missing one, and `check` counts
# the stale ones (stale_unbound) for the next verifier run to refresh. A `pass` or `fail` attests the bytes it checked
# and is refused once they change (binding_errors) until it is rebound (sentryward/pipeline.py rebind: same entry
# PTX, same inputs) or rerun. `pending` seeds stay bound: `seed` regenerates them offline.
NO_EVIDENCE = ("unsupported",)


def binding_errors(cert: dict, k: Kernel) -> list[str]:
    """The reasons `cert` is not bound to kernel `k` as the manifest builds it now: its contract and binary digests."""
    errs = []
    if cert["contract_sha256"] != k.contract_sha256:
        errs.append(f"contract_sha256 does not match the exported contract (manifest: {k.contract_sha256})")
    if cert["binary_sha256"] != k.binary_sha256:
        errs.append(f"binary_sha256 does not match the pinned binary ({k.binary_basis}: {k.binary_sha256})")
    if errs and cert.get("discharger") == "sentryward" and cert.get("status") in ("pass", "fail"):
        errs.append("a SentryWard verdict counts only on the bytes it checked: rebind it where its entry's PTX and "
                    "inputs are unchanged (sentryward/pipeline.py rebind), or run "
                    "SentryWard on the new ones")
    return errs


def stale_unbound(certs: list[dict], m: Manifest) -> list[str]:
    """The accepted no-verdict certificates (NO_EVIDENCE) whose kernel's contract or binary changed since they were
    recorded: report-only (each still counts as not discharged); the next verifier run refreshes them."""
    out = []
    for c in certs:
        k = m.kernels.get(c["kernel_id"])
        if k is not None and c["status"] in NO_EVIDENCE and binding_errors(c, k):
            what = [f for f in ("contract_sha256", "binary_sha256") if c[f] != getattr(k, f)]
            out.append(f"{c['kernel_id']} {c['obligation']} by {c['discharger']} ({c['status']}): {', '.join(what)} "
                       "changed since it was recorded")
    return out


def cert_errors(cert, m: Manifest) -> list[str]:
    """Every reason `cert` is refused (empty: accepted)."""
    if not isinstance(cert, dict):
        return ["not a JSON object"]
    errs = []
    missing = [f for f in REQUIRED if f not in cert]
    extra = [f for f in cert if f not in REQUIRED + OPTIONAL]
    if missing:
        errs.append(f"missing field(s) {', '.join(missing)}")
    if extra:
        errs.append(f"unknown field(s) {', '.join(extra)}")
    if missing:
        return errs
    for f in REQUIRED:
        if not isinstance(cert[f], str):
            errs.append(f"field {f} is not a string")
    if errs:
        return errs
    ob, disc, status = cert["obligation"], cert["discharger"], cert["status"]
    if ob not in OBLIGATIONS:
        errs.append(f"obligation `{ob}` is not one of {', '.join(OBLIGATIONS)}")
    if disc not in DISCHARGERS:
        errs.append(f"discharger `{disc}` is not one of {', '.join(DISCHARGERS)}")
    if status not in STATUSES:
        errs.append(f"status `{status}` is not one of {', '.join(STATUSES)}")
    for f in ("binary_sha256", "contract_sha256", "cert_sha256"):
        if not HEX64.fullmatch(cert[f]):
            errs.append(f"{f} is not a lowercase hex SHA-256")
    k = m.kernels.get(cert["kernel_id"])
    if k is None:
        errs.append(f"kernel_id `{cert['kernel_id']}` is not a kernel of the contract manifest")
    else:
        if cert["symbol"] != k.row["symbol"]:
            errs.append(f"symbol `{cert['symbol']}` differs from the manifest's `{k.row['symbol']}`")
        if status not in NO_EVIDENCE:
            errs += binding_errors(cert, k)
    if disc in DISCHARGERS:
        spec = DISCHARGERS[disc]
        if ob in OBLIGATIONS and ob not in spec["obligations"]:
            errs.append(f"{disc} cannot discharge {ob} (it decides {', '.join(sorted(spec['obligations']))})")
        if k is not None and spec["ptx_only"] and not is_ptx_target(k.target):
            errs.append(f"{disc} reads PTX; target {k.target} has no PTX front end")
        ver = cert["verifier_version"]
        if not ver.startswith(disc + "@") or not spec["version"].fullmatch(ver[len(disc) + 1:]):
            errs.append(f"verifier_version `{ver}` is not `{disc}@<version>` "
                        f"(version pattern {spec['version'].pattern})")
    if errs:
        return errs
    errs += _evidence_errors(cert, k, k is not None and has_pinned_bytes(m, k))
    if HEX64.fullmatch(cert["cert_sha256"]) and seal(cert)["cert_sha256"] != cert["cert_sha256"]:
        errs.append("cert_sha256 does not match the certificate's fields (edited without re-sealing)")
    return errs


def file_errors(path: Path, m: Manifest, rel: str) -> tuple[list[str], list[dict]]:
    """(errors, accepted certificates) of one certificate file."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"{rel}: not readable JSON ({e})"], []
    if not isinstance(doc, dict) or doc.get("schema") != CERTS_SCHEMA or not isinstance(doc.get("certificates"), list):
        return [f"{rel}: not a certificate file ({{\"schema\": \"{CERTS_SCHEMA}\", \"certificates\": [...]}})"], []
    errs, ok = [], []
    for i, c in enumerate(doc["certificates"]):
        kid = c.get("kernel_id", "?") if isinstance(c, dict) else "?"
        ce = cert_errors(c, m)
        errs += [f"{rel}: certificates[{i}] ({kid}): {e}" for e in ce]
        if not ce:
            ok.append(c)
    return errs, ok


def cert_files(root: Path) -> list[Path]:
    """Every certificate file under `root`: each .json under certs/, and any other .json whose schema tag is the
    certificate schema (the manifest and the code-object pins are not certificate files)."""
    out = []
    for p in sorted(root.rglob("*.json")):
        rel = p.relative_to(root).parts
        if any(part in ("target", "__pycache__") or part.startswith(".") for part in rel):
            continue
        if rel[0] == "certs":
            out.append(p)
            continue
        try:
            if json.loads(p.read_text(encoding="utf-8")).get("schema") == CERTS_SCHEMA:
                out.append(p)
        except (OSError, ValueError, AttributeError):
            continue
    return out


# ---------------------------------------------------------------- litmus receipts
#
# A litmus receipt (schema RECEIPT_SCHEMA, file `evidence/<backend>/<role>.litmus` under this tree, JSON) records one
# live litmus run of one kernel of the contract manifest (entry = its role), keyed by exactly what was run:
#
#   key.entry                      the row's role: the program's kernel-table name (`<entry>` or `<entry>@<config>`),
#                                  or the group's name for a group row. One code object holds several kernels, and two
#                                  table entries can launch one kernel identically at two sites; the entry keeps every
#                                  deployed row's key its own, so boot step 3, which looks a
#                                  receipt up by its row's key digest, knows which row a receipt proves
#   key.code_sha256                SHA-256 of the code object (the build manifest's `code-sha256`)
#   key.target                     the device target, e.g. "cuda:sm_90:32" or "hip:gfx90a:64"
#   key.launch_config              the launch configuration object (grid rule, block, shared bytes, cluster, `pdl`;
#                                  `fixes` when the declaration has any); null for a collective (a comm: true row: the
#                                  communicator library's call has no launch of its own, its width is the row's fixes)
#   key.vendor_config_bytes        lowercase hex of the vendor library's config bytes (e.g. a serialized
#                                  cublasLtMatmulAlgo_t); "" for a kernel with none
#   key.output_match_summary       how outputs were compared with the reference: {"mode": "exact" | "approximate",
#                                  "outputs": {operand: accept rule}}, or {"mode": "member", "group": <group role>}
#                                  for a launch-group member (no output judged; its group's row judges them); measured
#                                  values go in the receipt's "measured", not here
#   key.rel_spec_runtime_encoding  lowercase hex of the runtime encoding of the relation spec the outputs were judged by
#
#   runner          the litmus runner label; the `cpu-reference` runner never runs the binary, so it cannot pass
#   report_sha256   SHA-256 of the full litmus report
#   obligations     {frame_ok, exec_ok, read_ok, rho_ok} -> {"status": pass | fail | pending | unsupported,
#                   "cases": [case name, ...]}: the cases the run checked; a `pass` needs at least one. What a litmus
#                   run checks per obligation: frame_ok, guard bytes around every span unchanged and the footprint
#                   inside the declared spans; exec_ok, a clean launch (no fault, no error); read_ok, every byte outside
#                   the read set poisoned and the outputs bit-identical; rho_ok, the outputs agree with the oracle
#   pdl             present exactly when key.launch_config.pdl.enabled is true: {early_reads_disjoint,
#                   early_writes_empty} -> {"status", "cases"} (the early-start read set is disjoint from the
#                   predecessor's write set, and the kernel writes nothing before the predecessor completes)
#   ensures         optional, {relation id: {"status", "cases"}}: each relation the row's declaration lists in
#                   `ensures`, its host check run on the run's own outputs. A precondition another kernel guarantees
#                   (guarantor kind `kernel`, relation = the precondition's `expr`) counts only when every deployed
#                   configuration of that writer passes it here
#   member_rho      a launch group's receipt only, required there: {member role: {"status", "cases"}}, each member the
#                   group row lists (members, then repeat.members), that member's rho on the inputs it observed in the
#                   group run, or `per_kernel_receipt` naming the standalone receipt that judges it; each member's
#                   rho_ok certificate is its verdict here
#   external_rho    a launch group's receipt only, required there: {"status", "cases"}, the coarse check of the group's
#                   external outputs. The group's rho_ok is `pass` exactly when external_rho and every member pass
#                   (group_rho_errors)
#   log_sha256      SHA-256 of the full litmus run log the receipt was recorded from (the log stays in the pool's
#                   artifact store, outside git): a receipt without it does not count
#   receipt_sha256  SHA-256 of the canonical JSON of every other field: an edit that is not re-sealed is refused
#
# Production kernels are the rows of the contract manifest marked `deployed`:
#
#   "deployed": {"deployments": [deployment id, ...], "key": {the seven key fields above}}
#
# naming the deployments (coral-serve program ids, e.g. "deepseek-v2-lite-tp1") whose release packages load the row's
# code object, and the key they deploy it with; key.code_sha256 must equal the row's pinned code object. A row with
# two deployed keys is two rows (one kernel id per deployed binary and config). The marker is not part of the
# contract digest. Rows without it are not production kernels. Which receipt backs a deployed line is the clean rule's
# (kv_clean.clean_receipt_gaps over std/kernels/receipts/receipt_keys.d).

RECEIPT_SCHEMA = "coral-litmus-receipt/1"
RECEIPT_KEY = ("entry", "code_sha256", "target", "launch_config", "vendor_config_bytes", "output_match_summary",
               "rel_spec_runtime_encoding")
# The declaration facts a clean key carries, all three or none (the clean receipt runner's `KeyDecl`): decl_digest, the
# SHA-256 of the row's declaration's canonical bytes (coral_clean_iface::decl_bytes, which boot recomputes), the
# declaration's ops and each arg's operand. A key without them is the seven-field form, which is accepted too.
RECEIPT_KEY_DECL = ("decl_digest", "ops", "operands")
# The declaration's view digest (coral_clean_iface::key_bytes: its declared layout, lanes layout, non-finite rules and
# op, which boot recomputes and refuses a mismatch of): optional, and only on a key with RECEIPT_KEY_DECL.
RECEIPT_KEY_VIEW = "view_digest"
# A launch group's judging key's member order (the clean receipt runner's `KeyRow::group_members`; boot's
# `run_ordered` reads it): the entries of the member launches its receipt ran before the judging launch, in launch
# order. Optional, a list of entries, and only on a key that judges outputs (never mode `member`).
RECEIPT_KEY_GROUP_MEMBERS = "group_members"
RECEIPT_KEY_ALL = RECEIPT_KEY + RECEIPT_KEY_DECL + (RECEIPT_KEY_VIEW, RECEIPT_KEY_GROUP_MEMBERS)
RECEIPT_REQUIRED = ("schema", "entry", "key", "runner", "report_sha256", "log_sha256", "obligations", "receipt_sha256")
NO_LOG_DIGEST = "receipt has no run-log digest (log_sha256: the SHA-256 of its full litmus run log)"
# Optional receipt fields: `pdl` (the early-start checks), `measured` (what the run measured per output, e.g. the
# largest error over its bound and the drop-one-term record: outside the key, inside the seal) and
# `ensures` ({relation id: verdict}: each relation the entry's declaration lists in `ensures`, its host check run on
# the run's own outputs; a consumer whose precondition a kernel guarantees needs its relation's verdict to pass,
# its relation's verdict), `count_controls` and `oracle_control` (a launch group's runner controls,
# group_control_errors), `member_rho` and `external_rho` (a launch group's per-member and external rho verdicts;
# group_rho_errors), and `plant` (the name of the sabotage a control run planted under the deployed key: kept so the
# receipt can never pass for a real run; planted_receipt_error).
RECEIPT_OPTIONAL = ("pdl", "measured", "ensures", "member_rho", "external_rho", "count_controls", "oracle_control",
                    "plant", "covered_rows", "lines")
# `covered_rows` ([lo, hi]: the smallest and largest step rows among the cases of every RESULT line merged into the
# receipt) and `lines` (each merged line's own receipt_sha256, in log order) are written by record (RowLines.settle).

# A fused-MoE image's own invariance under any reordering of the routing table inside one expert's run (litmus
# relations::SORTED_RUN_ORDER_FREE); the case id prefix of the group run that permutes the table on the device; and
# where the group receipt carries the planted runs' counts (PLANTED_MOVED_PATH, the one place naming it): per shape
# the run covers (the runner's EntryShape name, `rows<r>`, the same name its `order_free_permute_<shape>` cases use),
# the sorted_ids slots each planted run of the align changed, in run order, e.g. {"rows16": [23, 23, 23], "rows128":
# [770, 770, 770]}. The kernel-litmus runner emits it on the permuted run's RESULT line.
ORDER_FREE, ORDER_FREE_CASE = "sorted_run_order_free", "order_free_permute"
PLANTED_MOVED_PATH = ("ensures", ORDER_FREE, "planted_moved")
PLANTED_MOVED_AT = ".".join(PLANTED_MOVED_PATH)


def at_path(d, path: tuple[str, ...]):
    """The value at `path` in nested objects `d`, or None when a step is missing or not an object."""
    for step in path:
        if not isinstance(d, dict):
            return None
        d = d.get(step)
    return d


def moved_errors(pm) -> list[str]:
    """Why `pm` is not a planted_moved map: an object from shape keys to non-empty lists of slot counts (integers
    >= 0). An empty map is well formed."""
    if not isinstance(pm, dict):
        return ["is not a map of shapes to moved-slot counts"]
    return [f"shape {sh!r}: is not a non-empty list of moved-slot counts (integers >= 0)" for sh, n in sorted(pm.items())
            if not (isinstance(sh, str) and sh and isinstance(n, list) and n
                    and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in n))]
# A relation identifier (coral-offline-litmus deployed::relations).
RELATION_ID = re.compile(r"[a-z0-9_]+")
PDL_CHECKS = ("early_reads_disjoint", "early_writes_empty")
HEX = re.compile(r"(?:[0-9a-f]{2})*")
# A kernel entry name, or `entry@config`: one launch configuration of it (declarations are per entry and launch
# configuration, so a row role and its receipt carry the configuration tag).
ENTRY = re.compile(r"[A-Za-z0-9_.-]+(?:@[A-Za-z0-9_.-]+)?")
def seal_receipt(r: dict) -> dict:
    body = {k: v for k, v in r.items() if k != "receipt_sha256"}
    return {**body, "receipt_sha256": sha256_of(body)}


def planted_receipt_error(r) -> str | None:
    """Why receipt `r` backs nothing: it carries `plant`, so it is a sabotage control's run (its passes say the litmus
    missed the plant, never that the kernel is right). None for a real run's receipt."""
    if isinstance(r, dict) and "plant" in r:
        return f"carries plant {r['plant']!r}: a planted sabotage control's run backs no kernel"
    return None


def pdl_enabled(key: dict) -> bool:
    lc = key.get("launch_config") if isinstance(key, dict) else None
    pdl = lc.get("pdl") if isinstance(lc, dict) else None
    return isinstance(pdl, dict) and pdl.get("enabled") is True


# A key's output-match modes: every output bitwise, some within a bound, or none judged (a launch-group member, whose
# group carries the relation; the key names the group).
MATCH_MODES = ("exact", "approximate", "member")


# The accept rules of the litmus relations judged against the EXACT operation (coral-offline-litmus entry.rs,
# LitmusRho::accept), beside the AdmissibleOracle tier (ADMISSIBLE_ACCEPT, below), which judges every other value
# output. Coral keeps one numeric judge for values: AdmissibleOracle. A key naming an analytical bound rule (`ulps`,
# `b+1ulp`, `pick_key`) is refused like a fixed tolerance. A fixed, hand-set tolerance
# (e.g. a decl's `tolerance_bounds` [abs, rel]) may stay a dev smoke check, never receipt evidence. `bitwise` is exact
# equality; `act8` judges a quantizer's codes and scales; `topk_within` judges ids against the exact scores.
DERIVED_ACCEPTS = ("bitwise", "act8", "topk_within")
# The AdmissibleOracle tier (coral-offline-litmus admissible.rs, the one home of its constants): a kernel's output, of
# any family, judged against an fp64 reference within `ulps` ulp of the output format plus `rel_row` times the row's
# largest |reference|. It is not a derived bound: a receipt judged by it must pass every
# admissible arm (admissible_arm_gaps, which kv_clean.clean_receipt_gaps runs).
ADMISSIBLE_ACCEPT = "admissible"
# The receipt arms (`measured.admissible.<arm>.status`) an admissible receipt must pass: both planted controls refused
# by the threshold (`controls`), cross-request locality and NaN/Inf strictness.
ADMISSIBLE_ARMS = ("controls", "locality_ok", "nonfinite_ok")
# The one exemption from an arm passing: cross-request locality on a row that serves exactly one row. Its receipt may
# record locality_ok {"status": "not_applicable", "why": "single_row"} (no other row exists to perturb) only when its
# key pins the rows it serves to SINGLE_ROW_BUCKET: launch_config.rows, in the form (lo, hi] on every key (a library
# pick's manifest bucket; a kernel row's declaration bucket [lo, hi) keyed as [lo - 1, hi - 1], recorded only when the
# declaration states one). Any other key, any other why, and any other arm refuse not_applicable
# (admissible_arm_gaps).
SINGLE_ROW_ARM = "locality_ok"
SINGLE_ROW_WHY = "single_row"
SINGLE_ROW_BUCKET = [0, 1]
ADMISSIBLE_UNCOVERED = {
    "unowned": "have no owner (pool_owner), so locality never perturbed them",
    "unperturbed": "are owned but no locality rerun changed them (non-floating: the case's locality_operands must)",
}


def key_relations(key) -> dict | None:
    """`key`'s relations object (rel_spec_runtime_encoding), or None when it does not decode to one."""
    try:
        rel = json.loads(bytes.fromhex(key["rel_spec_runtime_encoding"]).decode("utf-8"))
    except (KeyError, ValueError, TypeError, UnicodeDecodeError):
        return None
    relations = rel.get("relations") if isinstance(rel, dict) else None
    return relations if isinstance(relations, dict) else None


def is_admissible(r) -> bool:
    """Whether relation `r` states the AdmissibleOracle accept rule: `admissible`, or an act8 pair marked
    `bound: "admissible"` (its per-value allowance from the one formula, in the dequantized domain)."""
    return isinstance(r, dict) and (r.get("accept") == ADMISSIBLE_ACCEPT
                                    or (r.get("accept") == "act8" and r.get("bound") == ADMISSIBLE_ACCEPT))


def uses_admissible(key) -> bool:
    """Whether any output of `key` is judged under AdmissibleOracle."""
    return any(is_admissible(r) for r in (key_relations(key) or {}).values())


def admissible_arm_gaps(r: dict) -> list[str]:
    """Why receipt `r`'s admissible arms do not pass (empty: they do): its `measured.admissible` record must exist,
    every ADMISSIBLE_ARMS arm (the corrupted-input controls, cross-request locality, NaN/Inf strictness) must have
    status `pass` (`no_result` or a missing arm is a gap, named), and each ADMISSIBLE_UNCOVERED list must be present and
    empty. The one exemption (single_row_gaps): locality_ok `not_applicable` with why `single_row` on a receipt whose
    key admits exactly one row. kv_clean.clean_receipt_gaps runs it on every clean receipt."""
    at = "AdmissibleOracle"
    meas = (r.get("measured") or {}).get("admissible") if isinstance(r, dict) else None
    if not isinstance(meas, dict):
        return [f"{at}: the receipt has no measured.admissible record (its arms never ran)"]
    errs = []
    for arm in ADMISSIBLE_ARMS:
        v = meas.get(arm)
        status = v.get("status") if isinstance(v, dict) else None
        if status == "not_applicable" and arm == SINGLE_ROW_ARM:
            errs += [f"{at}: arm {arm} is 'not_applicable': {x}" for x in single_row_gaps(r, v)]
        elif status != "pass":
            errs.append(f"{at}: arm {arm} is {status!r}, not `pass`")
    for field, why in ADMISSIBLE_UNCOVERED.items():
        names = meas.get(field)
        if not isinstance(names, list):
            errs.append(f"{at}: the receipt does not record its {field} operands")
        elif names:
            errs.append(f"{at}: operands {', '.join(map(str, names))} {why}")
    return errs


def single_row_gaps(r: dict, arm: dict) -> list[str]:
    """Why receipt `r`'s `not_applicable` locality arm `arm` is not the single-row exemption (empty: it is): the arm's
    why must be SINGLE_ROW_WHY and the receipt key's launch_config.rows must be SINGLE_ROW_BUCKET (a library pick or a
    kernel row that serves exactly one row, so no other row exists for locality to perturb)."""
    errs = []
    if arm.get("why") != SINGLE_ROW_WHY:
        errs.append(f"its why is {arm.get('why')!r}, not {SINGLE_ROW_WHY!r}")
    key = r.get("key") if isinstance(r.get("key"), dict) else {}
    launch = key.get("launch_config")
    rows = launch.get("rows") if isinstance(launch, dict) else None
    if rows != SINGLE_ROW_BUCKET:
        errs.append(f"its key admits rows {rows!r}, not exactly one row {SINGLE_ROW_BUCKET}")
    return errs


# A collective's key (a library call the communicator runs: comm: true) has no launch of its own to configure, so its
# launch_config is null; every other key's launch_config is an object (the grid rule, block, shared bytes, ...).
NULL_LAUNCH_NOT_COMM = "key.launch_config is null on a row that is not a collective (comm: true)"


def key_decl_errors(key: dict) -> list[str]:
    """Why `key`'s declaration facts (RECEIPT_KEY_DECL) are not well formed: some but not all three, a decl_digest
    that is not a lowercase hex SHA-256, ops not a list of strings, or operands not a list of nulls and
    {dtype, layout, row} objects."""
    have = [f for f in RECEIPT_KEY_DECL if f in key]
    if not have:
        return [f"key has {RECEIPT_KEY_VIEW} but none of {', '.join(RECEIPT_KEY_DECL)}"] if RECEIPT_KEY_VIEW in key else []
    if len(have) != len(RECEIPT_KEY_DECL):
        return [f"key has {', '.join(have)} but not all of {', '.join(RECEIPT_KEY_DECL)}"]
    errs = []
    if not isinstance(key["decl_digest"], str) or not HEX64.fullmatch(key["decl_digest"]):
        errs.append("key.decl_digest is not a lowercase hex SHA-256")
    if RECEIPT_KEY_VIEW in key and (not isinstance(key[RECEIPT_KEY_VIEW], str) or not HEX64.fullmatch(key[RECEIPT_KEY_VIEW])):
        errs.append("key.view_digest is not a lowercase hex SHA-256")
    if not isinstance(key["ops"], list) or not all(isinstance(o, str) for o in key["ops"]):
        errs.append("key.ops is not a list of strings")
    ok = lambda o: o is None or (isinstance(o, dict) and set(o) == {"dtype", "layout", "row"}
                                and isinstance(o["dtype"], str) and isinstance(o["layout"], str)
                                and isinstance(o["row"], int) and not isinstance(o["row"], bool) and o["row"] >= 0)
    if not isinstance(key["operands"], list) or not all(ok(o) for o in key["operands"]):
        errs.append("key.operands is not a list of null or {dtype, layout, row} objects")
    return errs


# ---------------------------------------------------------------- the grid rule boot reads
#
# Boot reads a kernel key's launch_config.grid_rule with coral-clean-iface's `row_launch::grid_dims` (`[a, b, c]`: three
# dimensions split at top-level `, `) and `grid_expr::parse` per dimension (a number or an expression over numbers,
# `R`/`rows`, `p:<name>`, `c:<name>`, `+ - * /`, parentheses, `ceil(a, b)`, `clamp(x, lo, hi)`).
# A key it cannot read is dropped as malformed, so its row has no key at boot. grid_rule_errors mirrors that grammar so
# a key line is refused here, by name, before it is sealed; kv_schema_tests/grid_rules.txt lists the grammar's verdicts.

GRID_ATOMS = "a number, R, rows, p:<name>, c:<name>, ceil(a, b) or clamp(x, lo, hi)"
_GRID_WS = " \t\n\r\x0c"   # Rust's u8::is_ascii_whitespace
_U64_MAX = 2 ** 64 - 1


class GridSyntax(ValueError):
    """A grid dimension boot's grammar does not read; the message names the offending atom or text."""


def grid_dims(rule: str) -> list[str]:
    """`row_launch::grid_dims`: the three dimensions of `[a, b, c]`. Raises GridSyntax."""
    if not (rule.startswith("[") and rule.endswith("]")) or len(rule) < 2:
        raise GridSyntax("is not `[a, b, c]`")
    inner = rule[1:-1]
    dims, depth, start = [], 0, 0
    for i, c in enumerate(inner):
        if c == "(":
            depth += 1
        elif c == ")":
            if depth == 0:
                raise GridSyntax(f"has an unopened `)` at `{inner[i:]}`")
            depth -= 1
        elif c == "," and depth == 0:
            if inner[i + 1:i + 2] != " ":
                raise GridSyntax("separates dimensions by `,` without one space after it")
            dims.append(inner[start:i])
            start = i + 2
    if depth != 0:
        raise GridSyntax("has an unclosed `(`")
    dims.append(inner[start:])
    if len(dims) != 3:
        raise GridSyntax(f"has {len(dims)} dimensions, not 3")
    for d in dims:
        if not d or d.strip(_GRID_WS) != d:
            raise GridSyntax(f"has an empty or space-padded dimension `{d}`")
    return dims


def grid_expr_check(text: str) -> None:
    """`grid_expr::parse`: raises GridSyntax naming the first atom or text it does not read."""
    s, i = text, 0

    def ws():
        nonlocal i
        while i < len(s) and s[i] in _GRID_WS:
            i += 1

    def eat(c: str) -> bool:
        nonlocal i
        ws()
        if s[i:i + 1] == c:
            i += 1
            return True
        return False

    def word() -> str:
        nonlocal i
        ws()
        st = i
        name = lambda j: j < len(s) and s[j].isascii() and (s[j].isalnum() or s[j] == "_")
        while True:
            while name(i) or s[i:i + 1] == ":":
                i += 1
            # A declared size parameter `p:<name>` names its source's text verbatim, which may join words by `*` and
            # `/` with no space (`p:K/128` names `size:K/128`): such an operator continues the word.
            if not (s[i:i + 1] in ("*", "/") and name(i + 1) and s[st:i].startswith("p:") and i > st + 2):
                break
            i += 1
        return s[st:i]

    def need(c: str, what: str):
        if not eat(c):
            raise GridSyntax(f"expects `{c}` {what} at `{s[i:]}`")

    def total():
        prod()
        while eat("+") or eat("-"):
            prod()

    def prod():
        atom()
        while eat("*") or eat("/"):
            atom()

    def args(n: int, f: str):
        need("(", f"after {f}")
        total()
        for _ in range(1, n):
            need(",", f"between {f}'s {n} arguments")
            total()
        need(")", f"closing {f}'s {n} arguments")

    def atom():
        if eat("("):
            total()
            need(")", "closing a parenthesis")
            return
        w = word()
        if w == "":
            raise GridSyntax(f"expects an operand ({GRID_ATOMS}) at `{s[i:]}`")
        if w == "ceil":
            args(2, "ceil")
        elif w == "clamp":
            args(3, "clamp")
        elif w.isdigit():
            if int(w) > _U64_MAX:
                raise GridSyntax(f"names `{w}`, a number past u64")
        elif not (w in ("R", "rows") or w.startswith("p:") or w.startswith("c:")):
            raise GridSyntax(f"names `{w}`, which is not {GRID_ATOMS}")

    total()
    ws()
    if i != len(s):
        raise GridSyntax(f"has trailing text `{s[i:]}`")


def grid_rule_why(rule: str) -> str | None:
    """Why boot cannot read grid rule `rule` (`row_launch::grid_rule_exprs`), naming the dimension and the bad atom, or
    None when it can."""
    try:
        for j, d in enumerate(grid_dims(rule)):
            if d.isdigit():
                continue
            try:
                grid_expr_check(d)
            except GridSyntax as e:
                raise GridSyntax(f"dimension {j} `{d}` {e}") from None
    except GridSyntax as e:
        return f"key.launch_config.grid_rule `{rule}` is not boot's grid grammar: {e}"
    return None


def grid_rule_errors(key: dict) -> list[str]:
    """[grid_rule_why] of `key`'s launch_config.grid_rule; a key with no grid rule string has none to read (boot reads
    it as no expression grid)."""
    lc = key.get("launch_config") if isinstance(key, dict) else None
    rule = lc.get("grid_rule") if isinstance(lc, dict) else None
    why = grid_rule_why(rule) if isinstance(rule, str) else None
    return [why] if why else []


def group_members_errors(key: dict) -> list[str]:
    """A key's `group_members` (optional): a list of entries, on a group's judging key only (never a member key)."""
    if RECEIPT_KEY_GROUP_MEMBERS not in key:
        return []
    gm, oms = key[RECEIPT_KEY_GROUP_MEMBERS], key.get("output_match_summary")
    if not isinstance(gm, list) or not all(isinstance(m, str) and ENTRY.fullmatch(m) for m in gm):
        return ["key.group_members is not a list of entries"]
    if isinstance(oms, dict) and oms.get("mode") == "member":
        return ["key.group_members on a member key: only a group's judging key records its member order"]
    return []


def key_errors(key, comm: bool | None = None) -> list[str]:
    """Every reason `key` is not a well-formed seven-field receipt key. `comm` is the row's `comm` mark (None for a
    receipt's key, which must equal its row's): a null `launch_config` is a collective's and refused on any other row
    (NULL_LAUNCH_NOT_COMM)."""
    if not isinstance(key, dict):
        return ["key is not an object"]
    errs = []
    missing = [f for f in RECEIPT_KEY if f not in key]
    extra = [f for f in key if f not in RECEIPT_KEY_ALL]
    if missing:
        errs.append(f"key lacks {', '.join(missing)}")
    if extra:
        errs.append(f"key has unknown field(s) {', '.join(extra)}")
    if missing:
        return errs
    errs += key_decl_errors(key)
    if not isinstance(key["entry"], str) or not ENTRY.fullmatch(key["entry"]):
        errs.append("key.entry is not a role (`<entry>` or `<entry>@<config>`)")
    if not isinstance(key["code_sha256"], str) or not HEX64.fullmatch(key["code_sha256"]):
        errs.append("key.code_sha256 is not a lowercase hex SHA-256")
    if not isinstance(key["target"], str) or not key["target"]:
        errs.append("key.target is not a non-empty string")
    if key["launch_config"] is None:
        if comm is False:
            errs.append(NULL_LAUNCH_NOT_COMM)
    elif not isinstance(key["launch_config"], dict):
        errs.append("key.launch_config is not an object")
    else:
        pdl = key["launch_config"].get("pdl")
        if pdl is not None and (not isinstance(pdl, dict) or not isinstance(pdl.get("enabled"), bool)):
            errs.append("key.launch_config.pdl is not {\"enabled\": true | false, ...}")
        elif pdl_enabled(key) and not isinstance(pdl.get("early_reads"), list):
            errs.append("key.launch_config.pdl is enabled without its early-start read set (pdl.early_reads)")
    for f in ("vendor_config_bytes", "rel_spec_runtime_encoding"):
        if not isinstance(key[f], str) or not HEX.fullmatch(key[f]):
            errs.append(f"key.{f} is not lowercase hex")
    oms = key["output_match_summary"]
    if not isinstance(oms, dict) or oms.get("mode") not in MATCH_MODES:
        errs.append("key.output_match_summary is not an object with mode " + " | ".join(MATCH_MODES))
    elif oms["mode"] == "member" and (not isinstance(oms.get("group"), str) or not ENTRY.fullmatch(oms["group"])):
        errs.append("key.output_match_summary has mode member without the group that judges it")
    errs += group_members_errors(key)
    # The mode and the relation encoding must agree, once the fields themselves are well formed.
    return errs or relation_mode_errors(key)


def relation_mode_errors(key: dict) -> list[str]:
    """Why a key's output-match mode disagrees with its relation encoding: a key that judges no output (no relation in
    rel_spec_runtime_encoding) must say `member` (naming its group), never `exact` or `approximate` (an empty list is
    vacuously all-exact), and a `member` key must judge no output."""
    try:
        rel = json.loads(bytes.fromhex(key["rel_spec_runtime_encoding"]).decode("utf-8"))
    except (ValueError, TypeError, UnicodeDecodeError):
        return ["key.rel_spec_runtime_encoding is not hex of a JSON relation spec"]
    relations = rel.get("relations") if isinstance(rel, dict) else None
    if not isinstance(relations, dict):
        return ["key.rel_spec_runtime_encoding has no relations object"]
    mode = key["output_match_summary"]["mode"]
    if not relations and mode != "member":
        return [f"key judges no output (no relation) but its output_match_summary mode is `{mode}`, not `member`"]
    if relations and mode == "member":
        return ["key's output_match_summary mode is `member` but it judges outputs (relations present)"]
    return []


# A receipt verdict's statuses: a certificate's, plus `not_applicable`, which only a launch-group member's rho_ok may
# carry (its group's receipt judges its outputs; member_rho_errors).
RECEIPT_STATUSES = STATUSES + ("not_applicable",)


def verdict_errors(v) -> list[str]:
    """Every reason `v` is not a verdict {"status": RECEIPT_STATUSES, "cases": [non-empty names]} (a pass needs a
    case)."""
    if not isinstance(v, dict) or set(v) != {"status", "cases"} or v["status"] not in RECEIPT_STATUSES:
        return [f"is not {{\"status\": {' | '.join(RECEIPT_STATUSES)}, \"cases\": [...]}}"]
    cases = v["cases"]
    if not isinstance(cases, list) or not all(isinstance(c, str) and c.strip() for c in cases):
        return ["cases is not a list of case names"]
    if len(set(cases)) != len(cases):
        return ["cases lists a case twice"]
    if v["status"] == "pass" and not cases:
        return ["a `pass` with no cases: the run checked nothing"]
    return []


def is_span(v) -> bool:
    """Whether `v` is a step-row span [lo, hi]: two integers, 0 <= lo <= hi."""
    return isinstance(v, list) and len(v) == 2 and all(type(x) is int for x in v) and 0 <= v[0] <= v[1]


def merged_lines_errors(r: dict) -> list[str]:
    """Why receipt `r`'s covered_rows or lines (record's merge of several RESULT lines) is malformed."""
    errs = []
    if "covered_rows" in r and not is_span(r["covered_rows"]):
        errs.append("covered_rows is not a step-row span [lo, hi]")
    if "lines" in r and not (isinstance(r["lines"], list) and r["lines"]
                             and all(isinstance(x, str) and HEX64.fullmatch(x) for x in r["lines"])):
        errs.append("lines is not a non-empty list of lowercase hex SHA-256 digests")
    return errs


def receipt_errors(r) -> list[str]:
    """Every reason `r` is not a well-formed, sealed receipt (whatever its verdicts)."""
    if not isinstance(r, dict):
        return ["not a JSON object"]
    errs = []
    if not isinstance(r.get("log_sha256"), str) or not HEX64.fullmatch(r["log_sha256"]):
        errs.append(NO_LOG_DIGEST)
    missing = [f for f in RECEIPT_REQUIRED if f not in r and f != "log_sha256"]
    extra = [f for f in r if f not in RECEIPT_REQUIRED + RECEIPT_OPTIONAL]
    if missing:
        errs.append(f"missing field(s) {', '.join(missing)}")
    if extra:
        errs.append(f"unknown field(s) {', '.join(extra)}")
    if missing:
        return errs
    if r["schema"] != RECEIPT_SCHEMA:
        errs.append(f"schema is {r['schema']!r}, expected {RECEIPT_SCHEMA!r}")
    if not isinstance(r["entry"], str) or not ENTRY.fullmatch(r["entry"]):
        errs.append("entry is not a kernel entry name")
    errs += key_errors(r["key"])
    if not isinstance(r["runner"], str) or not DISCHARGERS["litmus"]["version"].fullmatch(r["runner"]):
        errs.append("runner is not a litmus runner label")
    if not isinstance(r["report_sha256"], str) or not HEX64.fullmatch(r["report_sha256"]):
        errs.append("report_sha256 is not a lowercase hex SHA-256")
    obs = r["obligations"]
    if not isinstance(obs, dict) or set(obs) != set(OBLIGATIONS):
        errs.append(f"obligations must map exactly {', '.join(OBLIGATIONS)} to a verdict")
    else:
        errs += [f"obligations.{ob}: {e}" for ob in OBLIGATIONS for e in verdict_errors(obs[ob])]
        errs += member_rho_errors(r["key"], obs)
    if pdl_enabled(r["key"]) or "pdl" in r:
        pdl = r.get("pdl")
        if not pdl_enabled(r["key"]):
            errs.append("pdl checks recorded for a launch config without PDL enabled")
        elif not isinstance(pdl, dict) or set(pdl) != set(PDL_CHECKS):
            errs.append(f"PDL is enabled: pdl must map exactly {', '.join(PDL_CHECKS)} to a verdict")
        else:
            errs += [f"pdl.{c}: {e}" for c in PDL_CHECKS for e in verdict_errors(pdl[c])]
    if "measured" in r and not isinstance(r["measured"], dict):
        errs.append("measured is not an object")
    if "plant" in r and not (isinstance(r["plant"], str) and r["plant"].strip()):
        errs.append("plant is not a non-empty name")
    errs += merged_lines_errors(r)
    if at_path(r, PLANTED_MOVED_PATH) is not None:
        errs += [f"{PLANTED_MOVED_AT}: {e}" for e in moved_errors(at_path(r, PLANTED_MOVED_PATH))]
    if "ensures" in r:
        ens = r["ensures"]
        if not isinstance(ens, dict) or not ens or not all(isinstance(x, str) and RELATION_ID.fullmatch(x) for x in ens):
            errs.append("ensures is not a non-empty map of relation ids to verdicts")
        else:
            for rel, ver in sorted(ens.items()):
                if PLANTED_MOVED_PATH[:2] == ("ensures", rel) and isinstance(ver, dict):
                    ver = {x: y for x, y in ver.items() if x != PLANTED_MOVED_PATH[2]}
                errs += [f"ensures.{rel}: {e}" for e in verdict_errors(ver)]
                if isinstance(ver, dict) and ver.get("status") == "not_applicable":
                    errs.append(f"ensures.{rel} is `not_applicable`: a listed relation is checked or it fails")
    if "member_rho" in r:
        errs += member_rho_field_errors(r)
    if "external_rho" in r:
        ext = r["external_rho"]
        errs += [f"external_rho: {e}" for e in verdict_errors(ext)]
        if isinstance(ext, dict) and ext.get("status") == "not_applicable":
            errs.append("external_rho is `not_applicable`: a group's external outputs are judged")
        elif is_member_key(r.get("key")):
            errs.append("external_rho on a launch-group member's receipt: only its group's receipt carries it")
        rho = (r.get("obligations") or {}).get("rho_ok") if isinstance(r.get("obligations"), dict) else None
        if isinstance(rho, dict) and rho.get("status") == "pass" and isinstance(ext, dict) and ext.get("status") != "pass":
            errs.append(f"rho_ok is `pass` but external_rho is `{ext.get('status')}`: a group passes only when its "
                        "external outputs do")
    if not isinstance(r["receipt_sha256"], str) or not HEX64.fullmatch(r["receipt_sha256"]):
        errs.append("receipt_sha256 is not a lowercase hex SHA-256")
    elif seal_receipt(r)["receipt_sha256"] != r["receipt_sha256"]:
        errs.append("receipt_sha256 does not match the receipt's fields (edited without re-sealing)")
    return errs


# A member the group run does not judge (its case gives no member oracle, or its declaration states no rho) is judged
# by a standalone run of it: its member_rho entry is {"status": PER_KERNEL_RECEIPT, "cases": [...], "receipt":
# {"entry": <its entry@config>, "key": <the key a standalone run of it gives>}}, and its standalone receipt
# (per_kernel_path: evidence/<backend>/per_kernel/<entry@config>.litmus, written by record) with exactly that entry and
# key must pass rho_ok (per_kernel_receipts). It certifies only that member's rho_ok, through its group's receipt.
PER_KERNEL_RECEIPT = "per_kernel_receipt"
# A member that writes only operator-internal scratch (no contract operand: its row has no outs, and it writes no group
# output) need not be judged on its own when a LATER member covers it: {"status": NO_CONTRACT_OUTPUT, "cases": [...],
# "covered_by": <that member's role>, "cover_check": {"status": "pass", "poisoned": [operands], "patterns": ["0xFF",
# "0xA5"]}}. The cover's own status
# on the same run is exactly `pass`, it writes every group output the scratch flows into, and the run's frame_ok passes
# (no reader of the scratch outside the group). `cover_check` is the litmus runner's (run_group): it re-ran the cover's
# oracle with every group-written operand poisoned, under both patterns (COVER_PATTERNS), and got bitwise-identical
# wants; `poisoned` must name every operand
# a member writes before the cover (member_ops). no_contract_errors.
NO_CONTRACT_OUTPUT = "no_contract_output"
# The poison patterns cover_check must show it ran, in order: every group-written operand filled with each.
COVER_PATTERNS = ["0xFF", "0xA5"]
# A workspace-only member's cover check (`"workspace": true`): the group run
# itself, twice in one job, every workspace operand poisoned 0xFF and then 0xA5 before the first launch (one fill can
# agree with a correct answer by coincidence, an index read as -1 taken as "no candidate"); both runs pass, and its
# poisoned list is exactly the group row's `workspace`.
WORKSPACE_PATTERNS = ["0xFF", "0xA5"]
# A member of an AdmissibleOracle group with no oracle of its own: {"status": ADMISSIBLE_GROUP,
# "cases": [...]}. The group's final outputs are judged under Admissible and the footprint arms (frame_ok, read_ok) run
# per member launch, so the group's receipt backs the member when those pass; it needs no rho or per-kernel receipt of
# its own. Only on a receipt whose key states an admissible relation (uses_admissible); a derived group keeps the
# member relation rule.
ADMISSIBLE_GROUP = "admissible_group"
# The member statuses that are not a verdict of the member's own rho.
JUDGED_ELSEWHERE = (PER_KERNEL_RECEIPT, NO_CONTRACT_OUTPUT, ADMISSIBLE_GROUP)


def member_rho_field_errors(r: dict) -> list[str]:
    """Why receipt `r`'s `member_rho` is malformed, from the receipt alone: not a non-empty map of member roles to
    verdicts, a verdict `not_applicable` (a member is judged), on a member's own receipt, or a member verdict other
    than `pass` while the group's rho_ok passes. Completeness against the group row's members is group_receipt_errors'."""
    mr = r["member_rho"]
    if not isinstance(mr, dict) or not mr or not all(isinstance(x, str) and ENTRY.fullmatch(x) for x in mr):
        return ["member_rho is not a non-empty map of member roles to verdicts"]
    errs = []
    if is_member_key(r.get("key")):
        errs.append("member_rho on a launch-group member's receipt: only its group's receipt carries the members' rho")
    for role, ver in sorted(mr.items()):
        if isinstance(ver, dict) and ver.get("status") == PER_KERNEL_RECEIPT:
            rc = ver.get("receipt")
            if (set(ver) != {"status", "cases", "receipt"} or not isinstance(rc, dict) or set(rc) != {"entry", "key"}
                    or rc["entry"] != role):
                errs.append(f"member_rho.{role} is `{PER_KERNEL_RECEIPT}` without a receipt {{entry: {role}, key}}")
            elif is_member_key(rc["key"]) or key_errors(rc["key"]):
                errs.append(f"member_rho.{role} is `{PER_KERNEL_RECEIPT}` but names a key that judges no output (mode "
                            "member, or malformed): a standalone run under it passes no rho, so nothing would judge "
                            "the member")
            continue
        if isinstance(ver, dict) and ver.get("status") == ADMISSIBLE_GROUP:
            if not uses_admissible(r.get("key")):
                errs.append(f"member_rho.{role} is `{ADMISSIBLE_GROUP}` on a group whose key states no admissible "
                            "relation: a derived group judges each member's own rho")
            elif set(ver) != {"status", "cases"}:
                errs.append(f"member_rho.{role} is `{ADMISSIBLE_GROUP}` with fields other than status and cases")
            continue
        if isinstance(ver, dict) and ver.get("status") == NO_CONTRACT_OUTPUT:
            if not isinstance(ver.get("covered_by"), str):
                errs.append(f"member_rho.{role} is `{NO_CONTRACT_OUTPUT}` without covered_by naming the member that "
                            "covers it")
            cc = ver.get("cover_check")
            ws = isinstance(cc, dict) and cc.get("workspace") is True
            keys = {"status", "poisoned", "patterns"} | ({"workspace"} if ws else set())
            if not (isinstance(cc, dict) and set(cc) == keys
                    and isinstance(cc["poisoned"], list) and all(isinstance(x, str) for x in cc["poisoned"])):
                errs.append(f"member_rho.{role} is `{NO_CONTRACT_OUTPUT}` without the runner's cover_check "
                            "{status, poisoned, patterns}")
            elif ws and cc["patterns"] != WORKSPACE_PATTERNS:
                errs.append(f"member_rho.{role}.cover_check.patterns is {cc['patterns']!r}, not {WORKSPACE_PATTERNS!r}: "
                            "a workspace cover's evidence is the run with its workspace poisoned 0xFF and then 0xA5")
            elif not ws and cc["patterns"] != COVER_PATTERNS:
                errs.append(f"member_rho.{role}.cover_check.patterns is {cc['patterns']!r}, not {COVER_PATTERNS!r}: "
                            "both poison patterns must have run")
            elif cc["status"] != "pass":
                errs.append(f"member_rho.{role}.cover_check is `{cc['status']}`, not `pass`: the cover's oracle was not "
                            "shown to read only group-external inputs")
            if set(ver) - {"status", "cases", "covered_by", "cover_check"}:
                errs.append(f"member_rho.{role} has unknown fields {sorted(set(ver) - {'status', 'cases', 'covered_by', 'cover_check'})}")
            continue
        if isinstance(ver, dict) and "covers" in ver:
            cv = ver["covers"]
            if not (isinstance(cv, dict) and cv and all(isinstance(k, str) and isinstance(x, str) and x.startswith("act8 of ")
                                                        for k, x in cv.items())):
                errs.append(f"member_rho.{role}.covers is not a map of scales operands to \"act8 of <codes>\"")
            ver = {k: x for k, x in ver.items() if k != "covers"}
        errs += [f"member_rho.{role}: {e}" for e in verdict_errors(ver)]
        if isinstance(ver, dict) and ver.get("status") == "not_applicable":
            errs.append(f"member_rho.{role} is `not_applicable`: a member is judged on its observed inputs")
    rho = (r.get("obligations") or {}).get("rho_ok") if isinstance(r.get("obligations"), dict) else None
    if isinstance(rho, dict) and rho.get("status") == "pass":
        errs += [f"rho_ok is `pass` but member {role}'s rho is `{ver.get('status')}`: a group passes only when every "
                 "member does" for role, ver in sorted(mr.items())
                 if isinstance(ver, dict) and ver.get("status") not in ("pass",) + JUDGED_ELSEWHERE]
    return errs


def group_members(k: "Kernel") -> list[str]:
    """Deployed row `k`'s launch-group members in launch order (members, then repeat.members); empty for a row that
    is not a group."""
    return list(k.row.get("members") or []) + list((k.row.get("repeat") or {}).get("members") or [])


# A launch group's receipt records the runner's own controls: `count_controls` {count id: entry} for every row count
# its key names (the repeat count; each `row:<id>` in a stage's depth_fn), the repeat count as {"class": "footprint",
# "shifted": {"-1": "not_pass", "+1": "not_pass"}}, every other as {"class": "depth_only", "depth_moved": {"-1": true,
# "+1": true}}; and `oracle_control` {"status": "refused", "output", "element"} (a want moved past its bound was
# refused). Checked on a group receipt whose rho_ok passes, so a receipt from an older runner, or a hand-edited one,
# backs nothing.
ROW_COUNT_IN_DEPTH = re.compile(r"row:([A-Za-z_][A-Za-z0-9_.:]*)")
FOOTPRINT_CONTROL = {"class": "footprint", "shifted": {"-1": "not_pass", "+1": "not_pass"}}
DEPTH_ONLY_CONTROL = {"class": "depth_only", "depth_moved": {"-1": True, "+1": True}}


def group_control_errors(r: dict) -> list[str]:
    """Why group receipt `r` does not show the runner's count and oracle controls (the block above)."""
    lc = (r.get("key") or {}).get("launch_config") or {}
    rep = lc.get("repeat") or {}
    ids = [rep["count"]] if rep.get("count") else []
    for st in list(lc.get("stages") or []) + list(rep.get("stages") or []):
        for mt in ROW_COUNT_IN_DEPTH.finditer(str(st.get("depth_fn", "")) if isinstance(st, dict) else ""):
            if mt.group(1) not in ids:
                ids.append(mt.group(1))
    errs = []
    cc = r.get("count_controls")
    if not isinstance(cc, dict):
        errs.append("a launch group's receipt without count_controls: its row counts' controls are not shown")
        cc = {}
    for i in ids:
        e = cc.get(i)
        if not isinstance(e, dict) or "class" not in e:
            errs.append(f"count_controls has no entry with a class for count {i}")
        elif i == rep.get("count"):
            if e != FOOTPRINT_CONTROL:
                errs.append(f"count_controls.{i} is {e!r}: the repeat count is a footprint count, refused when shifted "
                            "by -1 and +1")
        elif e != DEPTH_ONLY_CONTROL:
            errs.append(f"count_controls.{i} is {e!r}: a depth-only count shows its depth moved under each shift "
                        "(-1 and +1)")
    errs += [f"count_controls names {x}, which the group's key does not" for x in sorted(set(cc) - set(ids))]
    oc = r.get("oracle_control")
    if not (isinstance(oc, dict) and oc.get("status") == "refused" and isinstance(oc.get("output"), str)
            and isinstance(oc.get("element"), int)):
        errs.append(f"oracle_control is {oc!r}, not `refused` with its output and element: the planted oracle control "
                    "did not show the relation refusing a moved want")
    return errs


def group_receipt_errors(k: "Kernel", r: dict) -> list[str]:
    """Why sealed receipt `r` does not fit row `k` as a launch group's receipt must: a group row's receipt carries
    `external_rho` and `member_rho` with exactly one verdict per member the row lists (a missing member is refused: its
    outputs would go unjudged); a row that is not a group carries neither."""
    members = group_members(k)
    mr = r.get("member_rho")
    if not members:
        return [f"{f} on a row that is not a launch group" for f in ("member_rho", "external_rho") if f in r]
    errs = [] if "external_rho" in r else ["a launch group's receipt without external_rho"]
    if not isinstance(mr, dict):
        return errs + [f"a launch group's receipt without member_rho: no verdict for members {', '.join(members)}"]
    errs += [f"member_rho has no verdict for member {x}" for x in members if x not in mr]
    errs += [f"member_rho names {x}, not a member of {k.row['role']}" for x in sorted(mr) if x not in members]
    rho = (r.get("obligations") or {}).get("rho_ok") if isinstance(r.get("obligations"), dict) else None
    if isinstance(rho, dict) and rho.get("status") == "pass":
        errs += group_control_errors(r)
    return errs


def per_kernel_path(root: Path, backend: str, role: str) -> Path:
    """Where launch-group member `role`'s standalone (per-kernel) receipt lives: beside the kernels' own receipts, in
    `per_kernel/`, so it never passes for the member's own receipt."""
    return root / "evidence" / backend / "per_kernel" / f"{role}.litmus"


def per_kernel_receipts(m: Manifest, root: Path, g: "Kernel", r: dict) -> tuple[dict[str, dict], list[str]]:
    """The standalone receipt judging each `per_kernel_receipt` member of group `g`'s receipt `r` (role -> receipt),
    and why any such member is not judged: its member row carries no `standalone_key` (kv-export's
    `EntryDecl::key(.., None)` of the same launch: code object, launch config with fixes and grid, the relation encoding
    with member_rows); its standalone receipt (per_kernel_path) is missing, malformed, or not keyed exactly so in all
    seven fields; or its rho_ok does not pass. The key comes from the manifest, never from the case's line."""
    got, errs = {}, []
    for role, ver in sorted((r.get("member_rho") or {}).items()):
        if not (isinstance(ver, dict) and ver.get("status") == PER_KERNEL_RECEIPT):
            continue
        rc = ver["receipt"]
        at = f"member {role} is judged by a per-kernel receipt"
        k = m.kernels.get(f"{g.backend}/{role}")
        sk = k.row.get("standalone_key") if k is not None else None
        path = per_kernel_path(root, g.backend, role)
        rel = path.relative_to(root).as_posix()
        if not isinstance(sk, dict):
            errs.append(f"{at}, but its member row carries no standalone_key")
            continue
        if rc["key"] != sk:
            errs.append(f"{at} keyed other than its in-group launch's standalone_key")
            continue
        try:
            x = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            errs.append(f"{at}, but there is none ({rel})")
            continue
        except (OSError, ValueError) as e:
            errs.append(f"{at}, but {rel} is unreadable ({e})")
            continue
        if receipt_errors(x):
            errs.append(f"{at}, but {rel} is malformed: {'; '.join(receipt_errors(x))}")
        elif planted_receipt_error(x):
            errs.append(f"{at}, but {rel} {planted_receipt_error(x)}")
        elif x["entry"] != rc["entry"] or x["key"] != sk:
            errs.append(f"{at}, but {rel} is not on the member's in-group key (standalone_key)")
        elif x["obligations"]["rho_ok"]["status"] != "pass":
            errs.append(f"{at} whose rho_ok is `{x['obligations']['rho_ok']['status']}`, not `pass`")
        else:
            got[role] = x
    return got, errs


def no_contract_errors(m: Manifest, g: "Kernel", r: dict) -> list[str]:
    """Why a `no_contract_output` member of group `g`'s receipt `r` may not claim it: (a) it writes a contract operand
    (its row has outs, unless it is a workspace writer whose writes are all the group's workspace, or it writes a group
    output); (b) its covered_by is not a member of the receipt later in the
    launch order whose own status on this run is exactly `pass` (not per_kernel_receipt, no_contract_output or
    no_result), or its cover_check did not poison every operand a member writes before the cover; (c) the run's frame_ok
    does not pass; (d) the cover does not write every group output the scratch flows into (through the later members
    that read it). Read and write sets are the group row's `member_ops`; a member missing there is refused. The cover's
    oracle reading only group-external inputs is the runner's check (cover_check, required `pass` by
    member_rho_field_errors)."""
    order = group_members(g)
    ops = {x.get("member"): x for x in g.row.get("member_ops") or [] if isinstance(x, dict)}
    outputs = set(g.row.get("outputs") or [])
    mr = r.get("member_rho") or {}
    errs = []
    for role, ver in sorted(mr.items()):
        if not (isinstance(ver, dict) and ver.get("status") == NO_CONTRACT_OUTPUT):
            continue
        at = f"member {role} claims `{NO_CONTRACT_OUTPUT}`"
        k = m.kernels.get(f"{g.backend}/{role}")
        if role not in ops or k is None:
            errs.append(f"{at}, but the group row lists no operands for it")
            continue
        mine = set(ops[role].get("writes") or [])
        # A workspace writer (cover_check workspace, writes only the group's workspace) has outs: its workspace spans,
        # which the workspace path below checks; any other member with outs writes a contract operand.
        ws_only = (isinstance(ver.get("cover_check"), dict) and ver["cover_check"].get("workspace") is True
                   and bool(mine) and mine <= set(g.row.get("workspace") or []))
        if (k.row.get("outs") and not ws_only) or mine & outputs:
            errs.append(f"{at}, but it writes a contract operand ({', '.join(sorted(mine & outputs)) or 'its row has outs'})")
        cover = ver["covered_by"]
        cv = mr.get(cover)
        if cover not in order or order.index(cover) <= order.index(role):
            errs.append(f"{at}, but its cover {cover} is not a member later in the group's launch order")
            continue
        before = {o for x in order[:order.index(cover)] for o in (ops.get(x) or {}).get("writes") or []}
        unpoisoned = before - set(ver["cover_check"]["poisoned"])
        if ver["cover_check"].get("workspace") is True:
            ws = sorted(g.row.get("workspace") or [])
            if not mine <= set(ws):
                errs.append(f"{at} as a workspace writer, but it also writes {', '.join(sorted(mine - set(ws)))}, "
                            "which is not the group's workspace")
            if sorted(ver["cover_check"]["poisoned"]) != ws:
                errs.append(f"{at} as a workspace writer, but its cover_check poisoned {sorted(ver['cover_check']['poisoned'])}"
                            f", not exactly the group's workspace {ws}")
            if not set((ops.get(cover) or {}).get("writes") or []) & outputs:
                errs.append(f"{at} as a workspace writer, but its cover {cover} writes no group output")
        elif unpoisoned:
            errs.append(f"{at}, but its cover_check did not poison {', '.join(sorted(unpoisoned))}, written by a member "
                        f"before {cover}")
        if not isinstance(cv, dict) or cv.get("status") != "pass":
            errs.append(f"{at}, but its cover {cover}'s verdict is "
                        f"`{cv.get('status') if isinstance(cv, dict) else None}`, not `pass`")
        if r["obligations"]["frame_ok"]["status"] != "pass":
            errs.append(f"{at}, but the run's frame_ok is `{r['obligations']['frame_ok']['status']}`: a reader of its "
                        "scratch outside the group is not ruled out")
        flows = set(mine)
        for later in order[order.index(role) + 1:]:
            x = ops.get(later) or {}
            if flows & set(x.get("reads") or []):
                flows |= set(x.get("writes") or [])
        missing = (flows & outputs) - set((ops.get(cover) or {}).get("writes") or [])
        if missing:
            errs.append(f"{at}, but its cover {cover} does not write the group outputs its scratch flows into: "
                        f"{', '.join(sorted(missing))}")
    return errs


def group_rho_errors(m: Manifest, root: Path, k: "Kernel", r: dict) -> list[str]:
    """Every reason sealed receipt `r` is not a valid receipt for row `k` as a launch group: group_receipt_errors, a
    `per_kernel_receipt` member with no passing standalone receipt behind it (per_kernel_receipts), and a rho_ok that is
    not exactly (external_rho passes AND every member passes or is judged by a passing standalone receipt): a pass
    without that is refused (receipt_errors catches most of it), and so is a non-pass with it."""
    errs = group_receipt_errors(k, r)
    if errs or not group_members(k):
        return errs
    got, errs = per_kernel_receipts(m, root, k, r)
    nc = no_contract_errors(m, k, r)
    errs += nc
    ok = r["external_rho"]["status"] == "pass" and not nc and all(
        v["status"] in ("pass", NO_CONTRACT_OUTPUT) or (v["status"] == PER_KERNEL_RECEIPT and role in got)
        or (v["status"] == ADMISSIBLE_GROUP and uses_admissible(r["key"]))
        for role, v in r["member_rho"].items())
    rho = r["obligations"]["rho_ok"]["status"]
    if ok and rho != "pass":
        errs.append(f"rho_ok is `{rho}` but external_rho and every member pass: rho_ok is their conjunction")
    elif not ok and rho == "pass":
        errs.append("rho_ok is `pass` but external_rho or a member does not pass: rho_ok is their conjunction")
    return errs


def is_member_key(key) -> bool:
    """Whether `key` is a launch-group member's (output_match_summary mode `member`)."""
    oms = key.get("output_match_summary") if isinstance(key, dict) else None
    return isinstance(oms, dict) and oms.get("mode") == "member"


def key_group(key) -> str:
    """The launch group a member key names (output_match_summary.group), empty for a key that is no member."""
    group = key["output_match_summary"].get("group") if is_member_key(key) else None
    return group if isinstance(group, str) else ""


def member_rho_errors(key, obs: dict) -> list[str]:
    """Why the obligations `obs` of a receipt keyed `key` misplace rho_ok: a launch-group member's rho_ok must be
    `not_applicable` (its group's receipt carries its verdict, member_rho; a member reporting its own, pass or not, is
    refused), and `not_applicable` appears nowhere else (not on another obligation, not on an entry's or a group's
    rho_ok)."""
    errs = []
    member = is_member_key(key)
    for ob in OBLIGATIONS:
        st = obs[ob].get("status") if isinstance(obs.get(ob), dict) else None
        if st != "not_applicable":
            continue
        if ob != "rho_ok":
            errs.append(f"obligations.{ob} is `not_applicable`: only a launch-group member's rho_ok may be")
        elif not member:
            errs.append("obligations.rho_ok is `not_applicable` but the key is not a launch-group member's")
    rho = obs.get("rho_ok")
    if member and isinstance(rho, dict) and rho.get("status") != "not_applicable":
        errs.append(f"obligations.rho_ok is `{rho.get('status')}`: a launch-group member reports no rho_ok of its "
                    f"own; its group's receipt carries it")
    return errs


# Planted numeric-defect controls (litmus numeric_controls.rs): after an output passes its relation, litmus plants a
# defect on the kernel's observed output and the case's own judge must refuse it. The plants each output needs, by
# its relation's accept rule: a value output `one_off` and `drift`; an index output (pick keys, top-k ids) `discrete`
# and `off_by_one`; any other output (bitwise, an act8 pair quantizing the launch's own output) `discrete`.
VALUE_PLANTS = ("one_off", "drift")
INDEX_PLANTS = ("discrete", "off_by_one")
BITWISE_PLANTS = ("discrete",)
# The one plant that may be `not_applicable`: zero_small on an output whose rows hold one element (its why
# SINGLE_ELEMENT_WHY). Every element of such a row is its row's largest, so the row-scaled term zero_small probes is
# relative to the element itself and the defect it looks for cannot exist; one_off and drift still must be refused.
# Accepted only when the receipt KEY's relation for that output states row width 1; any other plant, why or key
# refuses (numeric_control_gaps).
SINGLE_ELEMENT_PLANT = "zero_small"
SINGLE_ELEMENT_WHY = "single_element_row"


# Every accept rule a litmus relation encodes (DERIVED_ACCEPTS and ADMISSIBLE_ACCEPT), by the plants it needs. Each is
# listed once; a rule in no list is a gap by name (required_plants), never a weaker default.
VALUE_ACCEPTS = (ADMISSIBLE_ACCEPT,)
INDEX_ACCEPTS = ("topk_within",)
BITWISE_ACCEPTS = ("bitwise",)


def required_plants(rel) -> tuple[tuple[str, ...], bool] | None:
    """(the plants output relation `rel` needs, whether it also records rho_hw), or None for an accept rule no list
    names (a gap). An act8 pair takes the value plants when judged against the oracle's values and the byte flip when it
    quantizes the launch's own output (`values: "operand"`)."""
    accept = rel.get("accept") if isinstance(rel, dict) else None
    if accept == "act8":
        return (BITWISE_PLANTS, False) if rel.get("values") == "operand" else (VALUE_PLANTS, True)
    if accept in VALUE_ACCEPTS:
        return VALUE_PLANTS, True
    if accept in INDEX_ACCEPTS:
        return INDEX_PLANTS, False
    if accept in BITWISE_ACCEPTS:
        return BITWISE_PLANTS, False
    return None


def numeric_control_gaps(r: dict) -> list[str]:
    """Why receipt `r` (its rho_ok passing) does not show that its relations detect a numeric defect: each output its
    key judges needs every plant required_plants names `refused` at every shape rho_ok passed (its verdict's `cases`),
    none `accepted` or `no_result` (no_result never counts), and a value output records `rho_hw` (data; its size is
    not checked). An output whose accept rule names no plants is a gap. A receipt whose rho_ok does not pass gets none
    (that is its own gap)."""
    if (((r.get("obligations") or {}).get("rho_ok") or {}).get("status")) != "pass":
        return []
    meas = r.get("measured") if isinstance(r.get("measured"), dict) else {}
    controls = meas.get("numeric_controls")
    outs = meas.get("outputs") if isinstance(meas.get("outputs"), dict) else {}
    relations = key_relations(r.get("key")) or {}
    if not isinstance(controls, list):
        return ["the receipt records no planted numeric controls (measured.numeric_controls): re-record it"]
    shapes = r["obligations"]["rho_ok"].get("cases")
    if not (isinstance(shapes, list) and shapes):
        return ["rho_ok names no shapes (its `cases`), so no plant can be required at each"]
    errs = []
    for op, rel in sorted(relations.items()):
        if op == "workspace" and isinstance(rel, list):
            continue  # a launch group's operator workspace: operand names, judged by no relation
        need = required_plants(rel)
        if need is None:
            errs.append(f"output {op}: accept rule {rel.get('accept') if isinstance(rel, dict) else rel!r} names no "
                        "planted numeric controls (kv_schema VALUE_ACCEPTS, INDEX_ACCEPTS, BITWISE_ACCEPTS)")
            continue
        plants, hw = need
        for plant in plants:
            mine = [c for c in controls if isinstance(c, dict) and c.get("output") == op and c.get("plant") == plant]
            for sh in shapes:
                if not any(c.get("shape") == sh for c in mine):
                    errs.append(f"output {op}: no `{plant}` plant was run at shape {sh}")
            for c in mine:
                st = c.get("status")
                if st == "accepted":
                    errs.append(f"output {op}: plant `{plant}` (shape {c.get('shape')}) was accepted: the relation is "
                                "too loose to show the op")
                elif st != "refused":
                    errs.append(f"output {op}: plant `{plant}` (shape {c.get('shape')}) is {st!r}, not refused "
                                f"({c.get('why')}): no_result never counts")
        for c in controls:
            if isinstance(c, dict) and c.get("output") == op and c.get("status") == "not_applicable":
                errs += [f"output {op}: plant `{c.get('plant')}` (shape {c.get('shape')}) is 'not_applicable': {x}"
                         for x in single_element_gaps(rel, c)]
        if hw:
            m = outs.get(op) if isinstance(outs.get(op), dict) else {}
            v = m.get("rho_hw")
            if not (isinstance(v, dict) and all(isinstance(v.get(f), (int, float)) and not isinstance(v.get(f), bool)
                                                for f in ("abs", "rel_row"))):
                errs.append(f"output {op}: the receipt records no rho_hw {{abs, rel_row}} "
                            f"(measured.outputs.{op}.rho_hw)")
    return errs


def single_element_gaps(rel, c: dict) -> list[str]:
    """Why plant record `c` (status `not_applicable`) of an output judged by key relation `rel` is not the single-element
    exemption (empty: it is): the plant must be SINGLE_ELEMENT_PLANT, its why SINGLE_ELEMENT_WHY, and the key's relation
    must state rows of one element (`row` == 1), read from the key, never from the record."""
    errs = []
    if c.get("plant") != SINGLE_ELEMENT_PLANT:
        errs.append(f"only `{SINGLE_ELEMENT_PLANT}` may be not_applicable")
    if c.get("why") != SINGLE_ELEMENT_WHY:
        errs.append(f"its why is {c.get('why')!r}, not {SINGLE_ELEMENT_WHY!r}")
    row = rel.get("row") if isinstance(rel, dict) else None
    if row != 1 or isinstance(row, bool):
        errs.append(f"its key's relation states rows of {row!r} elements, not 1")
    return errs


def receipt_path(root: Path, kernel_id: str) -> Path:
    """Where the receipt of kernel `<backend>/<role>` lives: `<root>/evidence/<backend>/<role>.litmus`."""
    backend, role = kernel_id.split("/", 1)
    return root / "evidence" / backend / f"{role}.litmus"


# A launch group (several consecutive launches judged together at the group's end) is one deployed row with `members`
# (its member roles in launch order); each member is its own deployed row keyed {"mode": "member", "group": <group>}.
# The group's key is made from its members' keys: key.code_sha256 is GROUP_CODE_SHA256 (a group runs no image of its
# own) and key.launch_config is {"members": [{code_sha256, launch_config} of each member's key, in launch order],
# "stages": [{member, output, unit, depth_fn, d} of every stage of the group's bound, intermediates included, in launch
# order]}, so any change to a member's bytes or configuration, or to a stage's depth, changes it. A group's receipt is pinned when all its members are.
GROUP_CODE_SHA256 = UNPINNED_SHA256
def live_rows(m: Manifest) -> dict[str, Kernel]:
    """The deployed rows (a deployed backend's rows with a `deployed` marker holding a key), by kernel id
    (`<backend>/<role>`; a group and its members are rows of one backend)."""
    return {kid: k for kid, k in m.kernels.items() if k.backend in m.deployed_backends
            and isinstance(k.row.get("deployed"), dict) and isinstance(k.row["deployed"].get("key"), dict)}


def _named_code_sha256(v) -> list:
    """Every `code_sha256` value inside `v` (a group key's `launch_config`: its members' keys, and its repeat's
    segment keys), in order."""
    if isinstance(v, dict):
        return [x for kk, vv in v.items() for x in ([vv] if kk == "code_sha256" else _named_code_sha256(vv))]
    if isinstance(v, list):
        return [x for vv in v for x in _named_code_sha256(vv)]
    return []


def has_pinned_bytes(m: Manifest, k: Kernel) -> bool:
    """Whether deployed row `k` runs pinned bytes: its own code object; for a group, every member's (its repeated
    segment's included), a non-empty list of fixed members (a repeat segment alone does not make one), and every member
    code_sha256 its key names (`launch_config`, the bytes the group's receipt ran) one of those pins: a group key naming
    other bytes than the pinned members' does not count."""
    members = k.row.get("members")
    if members is None:
        return k.binary_basis == "code_object"
    if not members:
        return False
    live = live_rows(m)
    segment = (k.row.get("repeat") or {}).get("members") or []
    rows = [live.get(f"{k.backend}/{x}") for x in members + segment]
    if any(r is None or r.binary_basis != "code_object" for r in rows):
        return False
    pins = {r.binary_sha256 for r in rows}
    key = (k.row.get("deployed") or {}).get("key") or {}
    named = _named_code_sha256(key.get("launch_config"))
    return bool(named) and all(x in pins for x in named)


# Who writes a precondition's buffer, and which group outputs a group member writes, are derived from the program's
# launch plans by kernel-verifiers (deployed/writers.rs over the verified writers_of; the reader rule's binding check for
# group members). The export marks what it derived (`writers_derived`, `outputs_derived`).


# The host backend (`cpu-live`, kernel-verifiers src/cpu_live.rs) keys its rows by a checked-in pin of the CPU
# kernels' code image (schema/cpu-live.pin.json), not by the checking build. The deployed report carries `cpu_code`:
# the pin's source digest and the checking build's (every image line but the build settings, so a debug check and the
# release pin agree when the sources do). A mismatch means a file of the CPU kernels or their path dependencies, a
# lock entry or the toolchain changed since the pin: every cpu-live receipt is for other code (re-pin with
# `kv-export cpu-pin` from a release build, regenerate the manifest, re-record with `kv-export cpu-litmus`).


# ---------------------------------------------------------------- the compiled receipt table (boot step 3)

# Boot step 3 reads nothing about receipts from a package. It rebuilds the `coral-receipt 1`
# statement of a kernel it loads from values it computes or has compiled in, writing `pass` in every obligation, and
# looks the row's compiled key digest up in RECEIPTS (the table `receipt-table` prints from the in-tree sealed receipts, which
# land only through reviewed evidence PRs): no entry, or a statement digest that differs, is a gap. No table is
# committed: the server that read one is not on `main`.
RECEIPT_STATEMENT_HEADER = "coral-receipt 1"
def receipt_statement(key_sha256: str, code_sha256: str, target: str, receipt_sha256: str, log_sha256: str,
                      member_of: str | None = None, members: tuple[str, ...] = (),
                      vendor_lib_sha256: str | None = None) -> bytes:
    """The `coral-receipt 1` statement: ASCII, one `\n` after every line, lines in this order: the header, key-sha256,
    code-sha256 (all zeros for a group row), target, vendor-lib-sha256 (only when the key has one), the four obligations
    (`pass`, rho_ok `not_applicable` for a member row), member-of (member rows), one `member <digest> pass` per member in
    launch order (group rows), receipt-sha256, log-sha256."""
    lines = [RECEIPT_STATEMENT_HEADER, f"key-sha256 {key_sha256}", f"code-sha256 {code_sha256}", f"target {target}"]
    if vendor_lib_sha256 is not None:
        lines.append(f"vendor-lib-sha256 {vendor_lib_sha256}")
    lines += [f"obligation {ob} pass" for ob in ("exec_ok", "frame_ok", "read_ok")]
    lines.append(f"obligation rho_ok {'not_applicable' if member_of is not None else 'pass'}")
    if member_of is not None:
        lines.append(f"member-of {member_of}")
    lines += [f"member {d} pass" for d in members]
    lines += [f"receipt-sha256 {receipt_sha256}", f"log-sha256 {log_sha256}"]
    return "".join(f"{x}\n" for x in lines).encode("ascii")


# The generated table's text around its entries: the boot side's form, byte for byte (the zero-entry module is exactly
# the file the boot side committed). Plain Rust outside `verus!` (a table inside `verus!` cost the boot crate's Verus
# run minutes); `#[rustfmt::skip]` keeps one entry per line.
# The head of the table of typed deployed keys (kv_clean.typed_row), as `clean-receipts receipt-table` wrote it from the
# sealed typed receipts (std/kernels/receipts/receipts.d) and as it is regenerated here byte for byte. Its text is part of
# the table's bytes, which recorded runs name by digest (`receipt-table sha256:`), so it stays as they read it.
RECEIPT_TABLE_HEAD_TYPED = (
    "//! **The compiled litmus receipt table** (kernel-contracts.md 2.2 step 3), step 3's root of trust: generated by\n"
    '//! `clean-receipts receipt-table` from the sealed typed receipts (`std/kernels/receipts/receipts.d/`, each\n'
    '//! record backing its deployed key byte for byte). Do not edit.\n'
    "//! Plain Rust, outside `verus!`: verified code reads it only through the server's evidence bundle\n"
    '//! (`DeployBundle::receipts`, row `code-pin`).\n'
    '\n'
    "/// `(key_sha256, receipt_sha256, log_sha256, statement_sha256)` per passing in-tree receipt, sorted by key, one per key.\n"
)
RECEIPT_TABLE_HEAD = (
    "//! **The compiled litmus receipt table** (kernel-contracts.md 2.2 step 3), step 3's root of trust: generated by\n"
    "//! `kv_schema.py receipt-table --deployed std/kernels/receipts/receipt_keys.d` from the sealed clean receipts\n"
    "//! (`evidence/clean/<target>/*.litmus`, kv_clean.py: each one backing its deployed line's key byte for byte);\n"
    "//! ci/freshness.py regenerates it and requires an empty diff. Do not edit.\n"
    "//! Plain Rust, outside `verus!`: verified code reads it only through `receipts::compiled_receipts` (row "
    "`code-pin`).\n\n"
    "/// `(key_sha256, receipt_sha256, log_sha256, statement_sha256)` per passing in-tree receipt, sorted by key, one per key.\n"
)
RECEIPT_TABLE_SIG = "#[rustfmt::skip]\npub const RECEIPTS: &[([u8; 32], [u8; 32], [u8; 32], [u8; 32])] = &[\n"


def receipt_table_module(entries: list[tuple[str, str, str, str]], refused: list[str], typed: bool = False) -> str:
    """The generated receipt table module: the boot side's form, one entry per line, each digest as
    `[0x.., ...]` (32 bytes); a key refused (no entry) is listed as a further line of the item's doc."""
    def arr(h: str) -> str:
        return "[" + ", ".join(f"0x{h[i:i + 2]}" for i in range(0, 64, 2)) + "]"
    doc = "".join(f"/// Refused (no entry, a gap at boot): {x}\n" for x in refused)
    body = "".join(f"    ({', '.join(arr(h) for h in e)}),\n" for e in entries)
    return (RECEIPT_TABLE_HEAD_TYPED if typed else RECEIPT_TABLE_HEAD) + doc + RECEIPT_TABLE_SIG + body + "];\n"


# ---------------------------------------------------------------- recording litmus runs

# A litmus run prints one `RESULT <canonical JSON>` line per entry and launch configuration (coral-offline-litmus,
# entry::ResultLine): entry, symbol, key (the seven fields), runner ("litmus@<label>"), device, detector, obligations
# ({obligation or PDL check: {"status": pass | fail | no_result, "cases": [...], "why": ...}}) and, optionally,
# measured. `record` turns each into the entry's sealed receipt and its litmus certificates.
RESULT_PREFIX = "RESULT "
RESULT_STATUS = {"pass": "pass", "fail": "fail", "no_result": "pending", "not_applicable": "not_applicable"}
LITMUS_CERTS_SUFFIX = ".litmus.json"


def result_receipt(line: str, log_sha256: str | None = None) -> tuple[dict, dict]:
    """The sealed receipt of one RESULT line, and each obligation's reason (`why`) for a status other than pass.
    report_sha256 is the SHA-256 of the line itself (the run's full report for this entry); log_sha256, when given, the
    SHA-256 of the whole run log the line was read from. Raises ValueError."""
    res = json.loads(line[len(RESULT_PREFIX):])
    if not isinstance(res, dict):
        raise ValueError("a RESULT line is not a JSON object")
    if "inputs" in res:
        # kernel-litmus --inputs (coral-offline-litmus file_inputs::InputsMark): the operands came from a file, a
        # diagnostic run; whatever it passed, it is never a receipt of the entry
        raise ValueError(f"carries inputs {res['inputs']!r}: a run on file inputs (kernel-litmus --inputs) records no "
                         "receipt")
    runner = str(res.get("runner", ""))
    obs, why = {}, {}
    for name, v in (res.get("obligations") or {}).items():
        if not isinstance(v, dict) or v.get("status") not in RESULT_STATUS:
            raise ValueError(f"obligation {name}: status {v.get('status') if isinstance(v, dict) else v!r} unknown")
        obs[name] = {"status": RESULT_STATUS[v["status"]], "cases": list(v.get("cases") or [])}
        if v["status"] != "pass":
            why[name] = str(v.get("why") or v["status"])
    r = {"schema": RECEIPT_SCHEMA, "entry": res.get("entry"), "key": res.get("key"),
         "runner": runner.removeprefix("litmus@"),
         "report_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest(),
         **({"log_sha256": log_sha256} if log_sha256 is not None else {}),
         "obligations": {ob: obs[ob] for ob in OBLIGATIONS if ob in obs}}
    if "plant" in res:
        r["plant"] = str(res["plant"])
    pdl = {c: obs[c] for c in PDL_CHECKS if c in obs}
    if pdl:
        r["pdl"] = pdl
    ens = res.get("ensures")
    if ens is not None:
        if not isinstance(ens, dict):
            raise ValueError("ensures is not an object")
        r["ensures"] = {}
        for rel, v in ens.items():
            if not isinstance(v, dict) or v.get("status") not in ("pass", "fail", "no_result"):
                raise ValueError(f"ensures {rel}: status {v.get('status') if isinstance(v, dict) else v!r} unknown")
            r["ensures"][rel] = {"status": RESULT_STATUS[v["status"]], "cases": list(v.get("cases") or [])}
            if PLANTED_MOVED_PATH[:2] == ("ensures", rel) and PLANTED_MOVED_PATH[2] in v:
                r["ensures"][rel][PLANTED_MOVED_PATH[2]] = v[PLANTED_MOVED_PATH[2]]
            if v["status"] != "pass":
                why[f"ensures.{rel}"] = str(v.get("why") or v["status"])
    ext = res.get("external_rho")
    if ext is not None:
        if not isinstance(ext, dict) or ext.get("status") not in ("pass", "fail", "no_result"):
            raise ValueError(f"external_rho: status {ext.get('status') if isinstance(ext, dict) else ext!r} unknown")
        r["external_rho"] = {"status": RESULT_STATUS[ext["status"]], "cases": list(ext.get("cases") or [])}
        if ext["status"] != "pass":
            why["external_rho"] = str(ext.get("why") or ext["status"])
    mr = res.get("member_rho")
    if mr is not None:
        if not isinstance(mr, dict):
            raise ValueError("member_rho is not an object")
        r["member_rho"] = {}
        for role, v in mr.items():
            if not isinstance(v, dict) or v.get("status") not in ("pass", "fail", "no_result") + JUDGED_ELSEWHERE:
                raise ValueError(f"member_rho {role}: status {v.get('status') if isinstance(v, dict) else v!r} unknown")
            if v["status"] == PER_KERNEL_RECEIPT:
                r["member_rho"][role] = {"status": PER_KERNEL_RECEIPT, "cases": list(v.get("cases") or []),
                                         "receipt": v.get("receipt")}
                why[f"member_rho.{role}"] = str(v.get("why") or v["status"])
                continue
            if v["status"] == ADMISSIBLE_GROUP:
                r["member_rho"][role] = {"status": ADMISSIBLE_GROUP, "cases": list(v.get("cases") or [])}
                continue
            if v["status"] == NO_CONTRACT_OUTPUT:
                r["member_rho"][role] = {"status": NO_CONTRACT_OUTPUT, "cases": list(v.get("cases") or []),
                                         "covered_by": v.get("covered_by"), "cover_check": v.get("cover_check")}
                continue
            r["member_rho"][role] = {"status": RESULT_STATUS[v["status"]], "cases": list(v.get("cases") or [])}
            if isinstance(v.get("covers"), dict):
                # the member's internal act8 scales, judged inside its own act8 relation
                r["member_rho"][role]["covers"] = v["covers"]
            if v["status"] != "pass":
                why[f"member_rho.{role}"] = str(v.get("why") or v["status"])
    for f in ("count_controls", "oracle_control"):
        if isinstance(res.get(f), dict):
            r[f] = res[f]
    if isinstance(res.get("measured"), dict):
        r["measured"] = res["measured"]
    if at_path(r, PLANTED_MOVED_PATH) is not None and moved_errors(at_path(r, PLANTED_MOVED_PATH)):
        raise ValueError(f"{PLANTED_MOVED_AT} {moved_errors(at_path(r, PLANTED_MOVED_PATH))[0]}")
    return seal_receipt(r), why


def log_digest(text: bytes) -> str:
    """The SHA-256 of a whole litmus run log, as receipts record it (log_sha256)."""
    return hashlib.sha256(text).hexdigest()


def planted_line(line: str) -> str | None:
    """The plant a RESULT line carries (`"plant": "<name>"`, a sabotage control run under the deployed key), or None."""
    try:
        res = json.loads(line[len(RESULT_PREFIX):])
    except ValueError:
        return None
    return str(res["plant"]) if isinstance(res, dict) and "plant" in res else None


def line_case_rows(line: str) -> list[int]:
    """The step rows of each case RESULT line `line` ran (its top-level `cases`, each with `rows`). Raises ValueError."""
    cases = json.loads(line[len(RESULT_PREFIX):]).get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("the line lists no cases, so it shows no step rows covered")
    rows = [c.get("rows") if isinstance(c, dict) else None for c in cases]
    if not all(type(x) is int and x >= 0 for x in rows):
        raise ValueError("a case of the line has no step row count (`rows`)")
    return rows


def row_claim_errors(row: dict, span: list[int]) -> list[str]:
    """Why covered step rows `span` miss the row's own `covered_rows` [lo, hi], when it names one (a span inside its
    [rows_lo, rows_hi] that every record must reach); empty when it names none."""
    if "covered_rows" not in row:
        return []
    lo, hi, claim = row["rows_lo"], row["rows_hi"], row["covered_rows"]
    if not (is_span(claim) and lo <= claim[0] and claim[1] <= hi):
        return [f"the row's covered_rows {claim!r} is not a span inside its [rows_lo, rows_hi] = [{lo}, {hi}]"]
    if span[0] > claim[0] or span[1] < claim[1]:
        return [f"the cases cover rows {span}, short of the row's covered_rows {claim}"]
    return []


def receipt_fails(r: dict) -> bool:
    """Whether sealed receipt `r` carries a verdict `fail` or `pending` anywhere."""
    verdicts = [*r["obligations"].values(), *(r.get("pdl") or {}).values(), *(r.get("ensures") or {}).values(),
                *(r.get("member_rho") or {}).values(), *([r["external_rho"]] if "external_rho" in r else [])]
    return any(v.get("status") in ("fail", "pending") for v in verdicts)


@dataclass
class RowLines:
    """The accepted RESULT lines of one run for one row (its receipt file), and the numbers of its refused ones."""
    row: dict
    label: str
    lines: list = field(default_factory=list)    # (line number, sealed receipt, case rows)
    refused: list = field(default_factory=list)

    def add(self, n: int, r: dict, line: str) -> str | None:
        """Take line `n` (receipt `r`); returns why it is refused, if it is."""
        try:
            self.lines.append((n, r, line_case_rows(line)))
            return None
        except ValueError as e:
            self.refused.append(n)
            return f"line {n} ({r['entry']}): {e}"

    def settle(self) -> tuple[dict | None, str]:
        """The receipt this row records (None, and why, when it records none). Its lines merge: any failing line fails
        the row, so the first failing line's receipt is recorded, else the last line's; either way with covered_rows,
        the smallest and largest step rows over every line's cases, and lines, each line's own receipt_sha256. A
        refused line refuses the row, and so does a span short of the row's own covered_rows (row_claim_errors)."""
        nums = ", ".join(str(n) for n, _, _ in self.lines)
        if self.refused:
            return None, (f"lines {nums} ({self.label}) not recorded: line(s) "
                          f"{', '.join(map(str, self.refused))} of the same row were refused")
        rows = [x for _, _, rows in self.lines for x in rows]
        span = [min(rows), max(rows)]
        errs = row_claim_errors(self.row, span)
        if errs:
            return None, f"lines {nums} ({self.label}): " + "; ".join(errs)
        failing = [r for _, r, _ in self.lines if receipt_fails(r)]
        chosen = failing[0] if failing else self.lines[-1][1]
        return seal_receipt({**chosen, "covered_rows": span,
                             "lines": [r["receipt_sha256"] for _, r, _ in self.lines]}), ""


def record_rows(targets: dict[Path, RowLines], done: list[str], refused: list[str]) -> None:
    """Write each row's settled receipt (RowLines.settle) to its path, or add why it records none to `refused`."""
    for path, t in targets.items():
        if not t.lines:
            continue
        r, why = t.settle()
        if r is None:
            refused.append(why)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(r, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        done.append(t.label)


def verdict_cert(m: Manifest, kid: str, ob: str, r: dict, v: dict) -> dict:
    """The litmus certificate of verdict `v` of sealed receipt `r` for kernel `kid`'s obligation `ob`: a pass cites its
    cases, anything else its status (the run's own words are in the report its report_sha256 names)."""
    ev = ({"report_sha256": r["report_sha256"], "cases": v["cases"]} if v["status"] == "pass"
          else {"reason": v["status"], "report_sha256": r["report_sha256"]})
    return make_cert(m, kid, ob, "litmus", r["runner"], v["status"], ev)


def receipt_certs(m: Manifest, k: Kernel, r: dict, per_kernel: dict[str, dict] | None = None) -> list[dict]:
    """The litmus certificates of sealed receipt `r` for kernel `k`, a function of the receipt alone: one per
    obligation, except a launch-group member's rho_ok when its own receipt says `not_applicable`. Members are judged in
    their group's run, so a group's receipt certifies each member's rho_ok from its `member_rho` verdict; a
    `per_kernel_receipt` member's rho_ok is certified from the standalone receipt that judges it (`per_kernel`: role ->
    receipt, per_kernel_receipts), citing that receipt's report."""
    certs = [verdict_cert(m, k.kernel_id, ob, r, r["obligations"][ob]) for ob in OBLIGATIONS
             if r["obligations"][ob]["status"] != "not_applicable"]
    mr = r.get("member_rho") or {}
    for role, v in sorted(mr.items()):
        if v["status"] == NO_CONTRACT_OUTPUT:
            # judged through its cover (no_contract_errors held when this receipt was accepted)
            cv = mr[v["covered_by"]]
            certs.append(verdict_cert(m, f"{k.backend}/{role}", "rho_ok", r, {"status": cv["status"], "cases": cv["cases"]}))
        elif v["status"] == ADMISSIBLE_GROUP:
            # judged through its Admissible group's final outputs (the group's rho_ok)
            certs.append(verdict_cert(m, f"{k.backend}/{role}", "rho_ok", r, r["obligations"]["rho_ok"]))
        elif v["status"] != PER_KERNEL_RECEIPT:
            certs.append(verdict_cert(m, f"{k.backend}/{role}", "rho_ok", r, {"status": v["status"], "cases": v["cases"]}))
        elif per_kernel and role in per_kernel:
            own = per_kernel[role]
            certs.append(verdict_cert(m, f"{k.backend}/{role}", "rho_ok", own, own["obligations"]["rho_ok"]))
    return certs


def litmus_docs(m: Manifest, root: Path) -> tuple[dict[str, dict], list[str]]:
    """**certs/<backend>.litmus.json, derived**: for every deployed backend, the certificates of exactly the sealed
    receipts under evidence/<backend>/ (receipt_certs), sorted. A certificate exists if and only if its receipt does:
    retiring a receipt is deleting its file and rebuilding. Returns (documents, receipts that yield no certificate,
    each with why: malformed, planted (planted_receipt_error), or naming no kernel of the manifest)."""
    docs, skipped = {}, []
    for backend in m.backends:
        certs = []
        for p in sorted((root / "evidence" / backend).glob("*.litmus")):
            kid = f"{backend}/{p.stem}"
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                skipped.append(f"{kid}: unreadable ({e})")
                continue
            errs = receipt_errors(r) or [e for e in [planted_receipt_error(r)] if e]
            k = m.kernels.get(kid)
            per_kernel = {}
            if not errs and k is not None and isinstance(k.row.get("deployed"), dict):
                dk = k.row["deployed"]["key"]
                errs = [f"key.{f} differs from the row's deployed key: a receipt from before the row changed; "
                        "re-record it or delete it" for f in RECEIPT_KEY if r["key"].get(f) != dk.get(f)]
            if not errs and k is not None:
                per_kernel, _ = per_kernel_receipts(m, root, k, r)
                errs = group_rho_errors(m, root, k, r) + [f"member_rho names {x}, no kernel of the manifest"
                                                          for x in (r.get("member_rho") or {})
                                                          if f"{backend}/{x}" not in m.kernels]
            if errs or k is None:
                skipped.append(f"{kid}: " + ("; ".join(errs) if errs else "no kernel of the manifest"))
                continue
            certs += receipt_certs(m, k, r, per_kernel)
        if certs or (root / "certs" / f"{backend}{LITMUS_CERTS_SUFFIX}").exists():
            certs.sort(key=lambda c: (c["kernel_id"], OBLIGATIONS.index(c["obligation"])))
            docs[f"{backend}{LITMUS_CERTS_SUFFIX}"] = {"schema": CERTS_SCHEMA, "certificates": certs}
    return docs, skipped


def write_litmus_certs(m: Manifest, root: Path) -> list[str]:
    """Rebuild every certs/<backend>.litmus.json from the receipts present (litmus_docs), the only writer of those
    files. Returns the receipts that yield no certificate."""
    docs, skipped = litmus_docs(m, root)
    for name, doc in docs.items():
        write_doc(root / "certs" / name, doc)
    return skipped


# ---------------------------------------------------------------- the kernel-evidence counts

# Proof-style dischargers check the binary statically; the litmus harness tests it by running it.
KIND = {"sentryward": "proof", "tensorlean": "proof", "litmus": "test"}
SUMMARY_HEADER = ["Backend", "Obligation", "Discharger", "Kind", *STATUSES]
# What a `pass` in the table counts, printed above it: the one backing rule boot's compiled receipt table uses.
SUMMARY_PASS_NOTE = ("A `pass` counts a deployed row whose sealed receipt backs it (`kv_clean.clean_backing`, the rule "
                     "boot's compiled receipt table uses): every obligation and every admissible arm passes, and every "
                     "planted numeric defect on every judged output was refused.")


def summary(root: Path = ROOT, keys: Path | None = None) -> dict[tuple[str, str, str], dict[str, int]]:
    """(backend, obligation, discharger) -> status -> count over the clean deployed rows `keys` (default: the
    workspace's std/kernels/receipts/receipt_keys.d; absent, no rows) and their sealed receipts under `root`
    (kv_clean.clean_summary). The receipts are the evidence: no certificate file sits in between."""
    import kv_clean
    path = keys if keys is not None else kv_clean.keys_path(root)
    rows = kv_clean.clean_rows(path) if path.exists() else []
    return kv_clean.clean_summary(rows, root)


def summary_rows(text: str) -> tuple[dict[tuple[str, str, str], tuple[str, dict[str, int]]], bool]:
    """(rows, found) of the kernel-evidence table in a markdown text: the table whose header is SUMMARY_HEADER."""
    rows, in_table, found = {}, False, False
    for line in text.split("\n"):
        if not line.lstrip().startswith("|"):
            in_table = False
            continue
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if cells == SUMMARY_HEADER:
            in_table, found = True, True
            continue
        if not in_table or set("".join(cells)) <= set("-: "):
            continue
        if len(cells) != len(SUMMARY_HEADER) or not all(c.isdigit() for c in cells[4:]):
            rows[("?", line.strip(), "?")] = ("?", {})
            continue
        rows[(cells[0], cells[1], cells[2])] = (cells[3], dict(zip(STATUSES, map(int, cells[4:]))))
    return rows, found


# The kernel-evidence counts are split by backend so that receipt seals for different hardware never touch the same
# generated text: one whole generated file per backend under COUNTS_DIR (evidence/counts/<backend slug>.md, written only
# by `summary --write`), and, in trust/README.md between these two lines, a generated index naming those files.
# The index lists backends, not counts, so it changes only when a backend gains its first deployed row or loses its
# last; an H100-only seal rewrites evidence/counts/h100.md and nothing else. The block lets ci/freshness.py check the
# index and the trusted-text signature rule (tools/cap_delta.py, through ci/generated_refresh.py's BLOCK) exempt it.
TABLE_BEGIN = "<!-- begin generated by `kv_schema.py summary --write`: edit the receipts, never this table -->"
TABLE_END = "<!-- end generated by `kv_schema.py summary --write` -->"
# The per-backend files: the only files in COUNTS_DIR (relative to the kernel-verifiers root), each opened by COUNTS_HEAD.
COUNTS_DIR = Path("evidence") / "counts"
COUNTS_HEAD = ("<!-- generated by `kv_schema.py summary --write` from the deployed rows and their sealed receipts: "
               "edit the receipts, never this file -->")
# How trust/README.md links a backend's file: the kernel-verifiers root is tools/offline/kernel-verifiers.
COUNTS_LINK = "../tools/offline/kernel-verifiers/" + COUNTS_DIR.as_posix()


def counts_name(backend: str) -> str:
    """The file name of `backend`'s counts under COUNTS_DIR: the backend with `:` spelled `-` (cpu:ref:1 ->
    cpu-ref-1.md), as evidence/clean/ spells a target."""
    return backend.replace(":", "-") + ".md"


def table_span(text: str) -> tuple[int, int] | str:
    """(start, end) offsets of the generated block in `text` (TABLE_BEGIN's line through TABLE_END's line, its
    newline excluded), or why there is no single well-formed block."""
    lines = text.split("\n")
    begins = [i for i, line in enumerate(lines) if line == TABLE_BEGIN]
    ends = [i for i, line in enumerate(lines) if line == TABLE_END]
    if len(begins) != 1 or len(ends) != 1 or ends[0] < begins[0]:
        return (f"needs exactly one generated kernel-evidence block: a line `{TABLE_BEGIN}`, then a line "
                f"`{TABLE_END}` (found {len(begins)} begin and {len(ends)} end lines)")
    start = sum(len(line) + 1 for line in lines[:begins[0]])
    end = sum(len(line) + 1 for line in lines[:ends[0]]) + len(TABLE_END)
    return start, end


def backends(counts: dict[tuple[str, str, str], dict[str, int]]) -> list[str]:
    """The backends of a summary(), sorted."""
    return sorted({b for b, _, _ in counts})


def index_md(names: list[str]) -> str:
    """The generated index for trust/README.md: one line per backend, linking its counts file. No count appears in it."""
    lines = ["The counts, one generated file per backend (a seal for one backend rewrites only that backend's file):", ""]
    lines += [f"- `{b}`: [{COUNTS_LINK.removeprefix('../')}/{counts_name(b)}]({COUNTS_LINK}/{counts_name(b)})"
              for b in names]
    if not names:
        lines.append("- no deployed rows")
    return "\n".join(lines) + "\n"


def stale_counts(root: Path = ROOT, keys: Path | None = None) -> dict[str, int]:
    """Backend -> its stale sealed receipts (kv_clean.stale_receipts: a target awaiting the typed-key reseal)."""
    import kv_clean
    path = keys if keys is not None else kv_clean.keys_path(root)
    rows = kv_clean.clean_rows(path) if path.exists() else []
    return {kv_clean.backend_of(t): n for t, n in kv_clean.stale_receipts(rows, root).items()}


def count_backends(root: Path = ROOT, keys: Path | None = None) -> list[str]:
    """The backends with a counts file: those with deployed rows and those with stale receipts, sorted."""
    return sorted(set(backends(summary(root, keys))) | set(stale_counts(root, keys)))


def table_block(root: Path = ROOT, keys: Path | None = None) -> str:
    """The generated block of trust/README.md, markers included: the index of the backends' counts files (index_md), with a
    blank line on each side."""
    return f"{TABLE_BEGIN}\n\n{index_md(count_backends(root, keys))}\n{TABLE_END}"


def counts_files(root: Path = ROOT, keys: Path | None = None) -> dict[str, str]:
    """Each backend's counts file under COUNTS_DIR: file name -> text, COUNTS_HEAD then the backend's rows of
    summary_md, then its stale receipts, if any (kept, backing nothing, until the reseal re-records them)."""
    counts, stale = summary(root, keys), stale_counts(root, keys)
    out = {}
    for b in count_backends(root, keys):
        rows = {k: v for k, v in counts.items() if k[0] == b}
        body = f"{COUNTS_HEAD}\n\n# Kernel evidence: `{b}`\n\n" + (table_md(rows) if rows else "No deployed row.\n")
        if b in stale:
            body += (f"\nStale: {stale[b]} sealed receipt(s) kept, backing nothing: each one's (target, entry) is in the "
                     f"deployed receipt-key census with no key row (boot refuses it NoKey); a reseal re-records "
                     f"them.\n")
        out[counts_name(b)] = body
    return out


def write_table(text: str, root: Path = ROOT, keys: Path | None = None) -> str:
    """`text` with its generated block replaced by the receipts' (table_block); ValueError without one."""
    span = table_span(text)
    if isinstance(span, str):
        raise ValueError(span)
    return text[:span[0]] + table_block(root, keys) + text[span[1]:]


def write_counts(root: Path = ROOT, keys: Path | None = None) -> list[str]:
    """Rewrite COUNTS_DIR under `root` to counts_files: write each file whose text differs, delete every other `.md`
    file there (a backend with no deployed row left). The names written or deleted."""
    d = root / COUNTS_DIR
    want = counts_files(root, keys)
    changed = []
    for p in sorted(d.glob("*.md")) if d.is_dir() else []:
        if p.name not in want:
            p.unlink()
            changed.append(p.name)
    for name, body in want.items():
        p = d / name
        if not p.is_file() or p.read_text(encoding="utf-8") != body:
            d.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
            changed.append(name)
    return changed


def table_errors(body: str, actual: dict[tuple[str, str, str], dict[str, int]], where: str) -> list[str]:
    """The kernel-evidence table in `body` against the counts `actual`, row by row: a count, kind or row that differs is
    named."""
    rows, found = summary_rows(body)
    if not found:
        return [f"{where} has no kernel-evidence table (header: | {' | '.join(SUMMARY_HEADER)} |)"]
    errs = []
    for key, (kind, counts) in sorted(rows.items()):
        if key[0] == "?":
            errs.append(f"{where}: malformed kernel-evidence row {key[1]!r}")
        elif key not in actual:
            errs.append(f"{where} lists {' '.join(key)}, which no deployed row of its backend has")
        elif kind != KIND.get(key[2]) or counts != actual[key]:
            errs.append(f"{where} says {' '.join(key)} is {kind} {counts}; the receipts say "
                        f"{KIND.get(key[2])} {actual[key]}")
    for key in sorted(set(actual) - set(rows)):
        errs.append(f"{where} has no kernel-evidence row for {' '.join(key)} ({actual[key]})")
    return errs


def summary_errors(text: str, root: Path = ROOT, where: str = "trust/README.md",
                   keys: Path | None = None) -> list[str]:
    """The kernel-evidence counts are the generator's: the generated block in `text` (trust/README.md) is exactly
    table_block, and COUNTS_DIR under `root` holds exactly counts_files, one file per backend of the clean deployed rows,
    each listing that backend's (obligation, discharger) groups with each group's kind and per-status counts. A hand
    edit in a counts file is named row by row where it changes a count, and otherwise (order, spacing, header) as a
    file that is not the generator's; a missing, extra or misnamed file is named."""
    errs = []
    span = table_span(text)
    if isinstance(span, str):
        errs.append(f"{where} {span}")
    elif text[span[0]:span[1]] != table_block(root, keys):
        errs.append(f"{where}'s generated kernel-evidence block is not the generator's index of the counts files")
    actual = summary(root, keys)
    want = counts_files(root, keys)
    d = root / COUNTS_DIR
    have = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    for name in have:
        if name not in want:
            errs.append(f"{COUNTS_DIR.as_posix()}/{name} is not the counts file of a backend with deployed rows or stale "
                        f"receipts")
    for b in backends(actual):
        name = counts_name(b)
        f = f"{COUNTS_DIR.as_posix()}/{name}"
        if name not in have:
            errs.append(f"{f} is missing: {b} has deployed rows")
            continue
        body = (d / name).read_text(encoding="utf-8")
        row_errs = table_errors(body, {k: v for k, v in actual.items() if k[0] == b}, f)
        errs += row_errs
        if not row_errs and body != want[name]:
            errs.append(f"{f} is not the generator's output")
    if errs:
        errs.append("regenerate them (never edit them by hand), from coral/: python3 tools/offline/kernel-verifiers/"
                    "schema/kv_schema.py summary --write")
    return errs


def table_md(counts: dict[tuple[str, str, str], dict[str, int]]) -> str:
    """SUMMARY_PASS_NOTE and the kernel-evidence table of `counts`: one row per (backend, obligation, discharger)."""
    lines = [SUMMARY_PASS_NOTE, "", "| " + " | ".join(SUMMARY_HEADER) + " |",
             "| " + " | ".join(["---"] * 4 + ["---:"] * len(STATUSES)) + " |"]
    for (b, ob, d), c in sorted(counts.items()):
        lines.append(f"| {b} | `{ob}` | {d} | {KIND[d]} | " + " | ".join(str(c[s]) for s in STATUSES) + " |")
    return "\n".join(lines) + "\n"


def summary_md(root: Path = ROOT, keys: Path | None = None) -> str:
    """The whole kernel-evidence table, every backend (print with `kv_schema.py summary`): one row per (backend,
    obligation, discharger) of the clean deployed rows (summary). Committed split by backend (counts_files)."""
    return table_md(summary(root, keys))


# ---------------------------------------------------------------- seeds


# The discharger each obligation is assigned to until a verifier result replaces the seed.
LITMUS_RUNNERS = {"h100": "h100-live", "mi210": "mi210-live"}
SENTRYWARD_SUBMODULE = "coral/tools/offline/kernel-verifiers/sentryward/upstream"


def sentryward_pin(start: Path = ROOT) -> str:
    """The SentryWard commit the repository pins: the gitlink of SENTRYWARD_SUBMODULE (one source)."""
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=start, capture_output=True, text=True,
                         check=True).stdout.strip()
    out = subprocess.run(["git", "ls-tree", "HEAD", SENTRYWARD_SUBMODULE], cwd=top, capture_output=True, text=True,
                         check=True).stdout.split()
    if len(out) < 3 or out[1] != "commit":
        raise ValueError(f"{SENTRYWARD_SUBMODULE} is not a submodule gitlink at HEAD")
    return out[2]


def default_discharger(k: Kernel, ob: str, pin: str) -> tuple[str, str]:
    if ob == "frame_ok" and is_ptx_target(k.target):
        return "sentryward", pin
    return "litmus", LITMUS_RUNNERS.get(k.backend, f"{k.backend}-live")


SEED_SUFFIX = ".seed.json"


def recorded_keys(root: Path) -> set[tuple[str, str, str]]:
    """(kernel_id, obligation, discharger) of every certificate outside the seed files: a verifier's result."""
    keys = set()
    for p in cert_files(root):
        if p.name.endswith(SEED_SUFFIX):
            continue
        try:
            certs = json.loads(p.read_text(encoding="utf-8")).get("certificates", [])
        except (OSError, ValueError, AttributeError):
            continue
        keys |= {(c.get("kernel_id"), c.get("obligation"), c.get("discharger")) for c in certs if isinstance(c, dict)}
    return keys


def seed_docs(m: Manifest, pin: str, recorded: set[tuple[str, str, str]] = frozenset()) -> dict[str, dict]:
    """certs/<backend>.seed.json -> its document: one pending certificate per kernel and obligation, assigned to its
    default discharger, unless `recorded` (recorded_keys) already holds that discharger's result. `pin` is the
    SentryWard commit (sentryward_pin)."""
    docs = {}
    for backend in m.backends:
        certs = []
        for k in (k for k in m.kernels.values() if k.backend == backend):
            for ob in OBLIGATIONS:
                disc, ver = default_discharger(k, ob, pin)
                if (k.kernel_id, ob, disc) in recorded:
                    continue
                certs.append(make_cert(m, k.kernel_id, ob, disc, ver, "pending"))
        docs[f"{backend}{SEED_SUFFIX}"] = {"schema": CERTS_SCHEMA, "certificates": certs}
    return docs


def doc_text(doc: dict) -> str:
    """A certificate file's text: one certificate per line, so a file diffs per certificate."""
    lines = [json.dumps(c, sort_keys=True) for c in doc["certificates"]]
    return f'{{"schema": "{doc["schema"]}", "certificates": [\n' + ",\n".join(lines) + "\n]}\n"


def write_doc(path: Path, doc: dict) -> None:
    """Write certificate file `path` (doc_text)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc_text(doc), encoding="utf-8")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["check", "seed", "digests", "summary", "record", "receipt-table"])
    ap.add_argument("kernel_id", nargs="?", help="digests: the kernel id; record: a log file of RESULT lines")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--trusted", help="check, summary --write: the file holding the kernel-evidence index (default: "
                                      "trust/README.md)")
    ap.add_argument("--write", action="store_true",
                    help="summary: write the per-backend counts files and the --trusted file's index block instead of "
                         "printing the table")
    ap.add_argument("--production", action="store_true",
                    help="check: every deployed line must be backed by its sealed receipt")
    ap.add_argument("--log", help="record: the run log the RESULT lines came from, when it is not LOG itself (its "
                                  "SHA-256 is each receipt's log_sha256)")
    ap.add_argument("--sentryward-pin", help="seed: the SentryWard commit (default: the submodule gitlink)")
    ap.add_argument("--deployed", help="seed: `kv-export deployed`'s report; check, summary, record, receipt-table: the "
                                       "clean deployed rows (default std/kernels/receipts/receipt_keys.d)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    deployed = Path(a.deployed) if a.deployed else None
    if a.cmd in ("receipt-table", "record"):
        import kv_clean
        if deployed is None:
            print(f"kv_schema {a.cmd}: needs --deployed (the clean deployed rows, receipt_keys.d)", file=sys.stderr)
            return 2
        try:
            rows = kv_clean.clean_rows(deployed)
        except ValueError as e:
            print(f"kv_schema {a.cmd}: {e}", file=sys.stderr)
            return 2
        if a.cmd == "receipt-table":
            entries, refused = kv_clean.receipt_table_clean(rows, root)
            for e in refused:
                print(f"kv_schema receipt-table: refused {e}", file=sys.stderr)
            print(receipt_table_module(entries, refused, typed=any(row.typed for row in rows)), end="")
            return 0
        if not a.kernel_id:
            print("record: name the log file holding the RESULT lines", file=sys.stderr)
            return 2
        raw = Path(a.kernel_id).read_bytes()
        run_log = Path(a.log).read_bytes() if a.log else raw
        done, refused = kv_clean.record_clean(rows, raw.decode("utf-8").splitlines(), root,
                                              log_sha256=log_digest(run_log))
        for e in refused:
            print(f"refused: {e}")
        print(f"recorded {len(done)} receipt(s), refused {len(refused)}")
        return 1 if refused else 0
    if a.cmd == "check":
        import kv_clean
        keys = deployed if deployed is not None else kv_clean.keys_path(root)
        try:
            rows = kv_clean.clean_rows(keys)
        except ValueError as e:
            print(f"kv_schema check: {e}")
            print(f"kv_schema: 1 problem(s) in {root}")
            return 1
        errs = kv_clean.clean_check(rows, root, a.production)
        trusted = Path(a.trusted) if a.trusted else root.parent.parent.parent / "trust" / "README.md"
        if trusted.is_file():
            errs += summary_errors(trusted.read_text(encoding="utf-8"), root, where=trusted.name, keys=keys)
        else:
            errs.append(f"{trusted} does not exist (it holds the kernel-evidence index)")
        backing = kv_clean.clean_backing(rows, root)
        backed = sum(1 for row in rows if row.key_sha256 in backing and not backing[row.key_sha256][1])
        print(f"kv_schema: {backed} of {len(rows)} deployed lines backed by a sealed receipt"
              f"{' (every line must be: --production)' if a.production else ''}")
        for t, n in kv_clean.stale_receipts(rows, root).items():
            print(f"kv_schema: {n} stale sealed receipt(s) of {t} kept, backing nothing (no deployed line: in the "
                  f"deployed receipt-key census with no key row)")
        for e in errs:
            print(e)
        print(f"kv_schema: {len(errs)} problem(s) in {root}")
        return 1 if errs else 0
    if a.cmd == "summary":
        if not a.write:
            sys.stdout.write(summary_md(root, deployed))
            return 0
        trusted = Path(a.trusted) if a.trusted else root.parent.parent.parent / "trust" / "README.md"
        text = trusted.read_text(encoding="utf-8")
        try:
            new = write_table(text, root, deployed)
        except ValueError as e:
            print(f"{trusted}: {e}", file=sys.stderr)
            return 1
        if new != text:
            trusted.write_text(new, encoding="utf-8")
        print(f"kv_schema: {trusted.name}'s kernel-evidence index {'rewritten' if new != text else 'already current'}")
        changed = write_counts(root, deployed)
        print(f"kv_schema: {COUNTS_DIR.as_posix()}/: {', '.join(changed) + ' rewritten' if changed else 'already current'}")
        return 0
    m = Manifest.load(root, deployed=deployed)
    if a.cmd == "seed":
        for e in write_litmus_certs(m, root):
            print(f"no certificate: {e}")
        for name, doc in seed_docs(m, a.sentryward_pin or sentryward_pin(root), recorded_keys(root)).items():
            write_doc(root / "certs" / name, doc)
            print(f"wrote certs/{name} ({len(doc['certificates'])} certificates)")
        return 0
    k = m.kernels.get(a.kernel_id or "")
    if k is None:
        print(f"unknown kernel id {a.kernel_id!r}", file=sys.stderr)
        return 2
    print(json.dumps({"kernel_id": k.kernel_id, "symbol": k.row["symbol"], "contract_sha256": k.contract_sha256,
                      "binary_sha256": k.binary_sha256, "binary_basis": k.binary_basis}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
