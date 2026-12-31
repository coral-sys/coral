#!/usr/bin/env python3
"""The pinned SentryWard frame_ok reader: which deployed kernels a SentryWard certificate discharges frame_ok for.

frame_ok is the kernel obligation that every load and store of every launch stays inside the declared read, write
and scratch spans (schema/kv_schema.py). SentryWard (a PTX verifier) decides it for some kernels; the pipeline
writes one certificate per kernel to certs/<backend>.sentryward.json. This reader is what a SentryWard
discharge reads: it returns the certificates that discharge frame_ok, each with the deployed key its kernel is
launched under, and refuses every other one with its reason. A certificate discharges only when all of these hold:

  1. kv_schema.cert_errors accepts it: the exact field set, every type, the seal (cert_sha256 over every other
     field), the kernel is a row of the contract manifest with this symbol, binary_sha256 equals the row's pinned code
     object and contract_sha256 the row's exported contract, and a pass names a pinned code object;
  2. discharger `sentryward`, status `pass` (`unsupported`, `fail` and `pending` discharge nothing), an obligation
     verifiers.json lets SentryWard discharge (frame_ok), and verifier_version `sentryward@<the pinned commit>`;
  3. the kernel is a deployed row whose deployed key runs exactly the certified code object (key.code_sha256 equals
     binary_sha256): the key is what boot matches a launch to;
  4. the evidence is exactly {runs[, entry_ptx_sha256]}; each run is exactly {input, report, run, shape}, its report
     holds exactly the pinned commit's report flags (verifiers.json sentryward.report_flags), each a boolean, and every
     flag frame_ok needs (kv_schema.SENTRYWARD_FLAGS) is true;
  5. no other certificate in the file names the same kernel and obligation (two would be two sources; both refused).

  frame_certs.py [--root DIR] [--deployed REPORT] [--certs FILE]
      print each discharged kernel and the count of refusals by status; exit 1 when a `pass` certificate is refused
      (a pass that fails a pin is a defect; an `unsupported` one is the normal state of an undecided kernel)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "schema"))
import kv_schema as kv  # noqa: E402
import kv_verifiers  # noqa: E402

DOC_KEYS = frozenset({"schema", "certificates"})
PASS_EVIDENCE_KEYS = frozenset({"runs"})
PASS_EVIDENCE_OPTIONAL = frozenset({"entry_ptx_sha256"})
RUN_KEYS = frozenset({"input", "report", "run", "shape"})


@dataclass(frozen=True)
class Discharge:
    """One discharged obligation: the kernel, the bytes and contract it holds on, and the deployed key boot matches."""
    kernel_id: str
    obligation: str
    symbol: str
    binary_sha256: str
    contract_sha256: str
    key_sha256: str
    entry: str
    cert_sha256: str


def evidence_errors(ev, flags: list[str]) -> list[str]:
    """Every reason a pass certificate's evidence is not in the pinned form (rule 4)."""
    if not isinstance(ev, dict):
        return ["evidence is not an object"]
    errs = [f"unknown evidence member {k}" for k in sorted(set(ev) - PASS_EVIDENCE_KEYS - PASS_EVIDENCE_OPTIONAL)]
    errs += [f"missing evidence member {k}" for k in sorted(PASS_EVIDENCE_KEYS - set(ev))]
    if "entry_ptx_sha256" in ev and not (isinstance(ev["entry_ptx_sha256"], str)
                                         and kv.HEX64.fullmatch(ev["entry_ptx_sha256"])):
        errs.append("evidence.entry_ptx_sha256 is not a lowercase hex SHA-256")
    runs = ev.get("runs")
    if "runs" in ev and (not isinstance(runs, list) or not runs):
        return errs + ["evidence.runs is not a non-empty list"]
    for i, r in enumerate(runs or []):
        at = f"evidence.runs[{i}]"
        if not isinstance(r, dict):
            errs.append(f"{at} is not an object")
            continue
        errs += [f"unknown member {at}.{k}" for k in sorted(set(r) - RUN_KEYS)]
        errs += [f"missing member {at}.{k}" for k in sorted(RUN_KEYS - set(r))]
        if "input" in r and not (isinstance(r["input"], str) and kv.HEX64.fullmatch(r["input"])):
            errs.append(f"{at}.input is not a lowercase hex SHA-256")
        if "run" in r and not (isinstance(r["run"], str) and r["run"].strip()):
            errs.append(f"{at}.run is not a non-empty name")
        if "shape" in r:
            sh = r["shape"]
            dims = sh.get("dims") if isinstance(sh, dict) else None
            if not (isinstance(sh, dict) and set(sh) == {"dims"} and isinstance(dims, dict) and dims
                    and all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in dims.items())):
                errs.append(f"{at}.shape is not exactly {{dims: {{name: non-negative integer}}}}")
        if "report" in r:
            rep = r["report"]
            if not isinstance(rep, dict):
                errs.append(f"{at}.report is not an object")
                continue
            errs += [f"{at}.report has unknown flag {k}" for k in sorted(set(rep) - set(flags))]
            errs += [f"{at}.report is missing flag {k}" for k in sorted(set(flags) - set(rep))]
            errs += [f"{at}.report.{k} is not a boolean" for k in sorted(rep) if type(rep[k]) is not bool]
            errs += [f"{at}.report.{k} is not true: frame_ok is not established"
                     for k in kv.SENTRYWARD_FLAGS["frame_ok"] if rep.get(k) is False]
    return errs


def discharge_errors(cert, m: kv.Manifest, pins: dict) -> list[str]:
    """Every reason `cert` does not discharge its obligation (rules 1 to 4); empty: it discharges."""
    errs = kv.cert_errors(cert, m)
    if errs:
        return errs
    sw = pins["sentryward"]
    if cert["discharger"] != "sentryward":
        errs.append(f"discharger `{cert['discharger']}` is not sentryward")
    if cert["status"] != "pass":
        errs.append(f"status `{cert['status']}` discharges nothing (only `pass` does)")
    if cert["obligation"] not in sw["discharges"]:
        errs.append(f"SentryWard does not discharge {cert['obligation']} (verifiers.json: "
                    f"{', '.join(sw['discharges'])})")
    if cert["verifier_version"] != f"sentryward@{sw['commit']}":
        errs.append(f"verifier_version `{cert['verifier_version']}` is not the pinned sentryward@{sw['commit']}")
    k = m.kernels[cert["kernel_id"]]
    key = (k.row.get("deployed") or {}).get("key") if k.live else None
    if not isinstance(key, dict):
        errs.append(f"{cert['kernel_id']} is not a deployed row with a key: nothing boot launches")
    elif key.get("code_sha256") != cert["binary_sha256"]:
        errs.append(f"the deployed key runs code {key.get('code_sha256')}, not the certified {cert['binary_sha256']}")
    if k.binary_basis != "code_object":
        errs.append("the kernel's binary is not a pinned code object")
    if errs:
        return errs
    return evidence_errors(cert.get("evidence"), sw["report_flags"])


def read(doc, m: kv.Manifest, pins: dict) -> tuple[list[Discharge], list[tuple[int, str, str, str]]]:
    """(the discharges, the refusals as (index, kernel_id, status, reason)) of one certificate file's parsed JSON."""
    if not isinstance(doc, dict) or set(doc) != DOC_KEYS or doc.get("schema") != kv.CERTS_SCHEMA \
            or not isinstance(doc.get("certificates"), list):
        return [], [(-1, "?", "?", f"not exactly {{schema: {kv.CERTS_SCHEMA!r}, certificates: [...]}}")]
    certs = doc["certificates"]
    seen: dict[tuple[str, str], list[int]] = {}
    for i, c in enumerate(certs):
        if isinstance(c, dict):
            seen.setdefault((str(c.get("kernel_id")), str(c.get("obligation"))), []).append(i)
    out, refused = [], []
    for i, c in enumerate(certs):
        kid = c.get("kernel_id", "?") if isinstance(c, dict) else "?"
        status = c.get("status", "?") if isinstance(c, dict) else "?"
        errs = discharge_errors(c, m, pins)
        if not errs and len(seen[(kid, c["obligation"])]) > 1:
            errs = [f"{kid} {c['obligation']} is certified {len(seen[(kid, c['obligation'])])} times in one file"]
        if errs:
            refused += [(i, str(kid), str(status), e) for e in errs]
            continue
        key = m.kernels[kid].row["deployed"]
        out.append(Discharge(kid, c["obligation"], c["symbol"], c["binary_sha256"], c["contract_sha256"],
                             key["key_sha256"], key["key"]["entry"], c["cert_sha256"]))
    return out, refused


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(kv.ROOT))
    ap.add_argument("--deployed", help="kv-export deployed's report (default: none; deployed rows need it)")
    ap.add_argument("--certs", help="the certificate file (default: certs/h100-live.sentryward.json)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    pins = kv_verifiers.load(root / "verifiers.json")
    m = kv.Manifest.load(root, deployed=Path(a.deployed) if a.deployed else None)
    path = Path(a.certs) if a.certs else root / "certs" / "h100-live.sentryward.json"
    out, refused = read(json.loads(path.read_text(encoding="utf-8")), m, pins)
    for d in out:
        print(f"discharged {d.obligation} {d.kernel_id} key {d.key_sha256} code {d.binary_sha256}")
    by_status: dict[str, set[int]] = {}
    for i, _, status, _ in refused:
        by_status.setdefault(status, set()).add(i)
    print(f"{len(out)} discharged; refused: " +
          (", ".join(f"{len(v)} {k}" for k, v in sorted(by_status.items())) or "none"))
    bad = [r for r in refused if r[2] == "pass" or r[0] < 0]
    for i, kid, _, e in bad:
        print(f"refused pass certificates[{i}] ({kid}): {e}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
