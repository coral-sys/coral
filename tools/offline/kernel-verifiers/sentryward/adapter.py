#!/usr/bin/env python3
"""SentryWard adapter: export kernel declarations for SentryWard, and turn its verdicts into certificates.

SentryWard (the submodule upstream/ beside this file, a static PTX verifier) checks one fixed launch of one PTX kernel. This adapter is
the only place its inputs and outputs meet the certificate schema (../schema/kv_schema.py). The submodule is not on
`main`, so the commands that read its pin (`decls`, `record`) stop with an error:

  decls   --backend B [--out F]   the backend's kernel declarations as a SentryWard manifest: per kernel the symbol,
                                  the footprint spans (ins, outs, scratch, each {"step": [per_row, per_req, fixed]}
                                  or {"plan": granule} in bytes, as the contract manifest writes them), the
                                  row range, the named preconditions and the contract and binary digests a verdict
                                  must be recorded against. Only targets with a PTX front end are accepted.
  record  --kernel K --evidence E [--obligation frame_ok|exec_ok] [--out F]
                                  read a coral-evidence/1 record (the SentryWard record convention: one entry per
                                  checked shape with `verifier`, `kind`, `shape`, `input`, `tool_commit`, `report`,
                                  `run`) and print, or append to F, a sealed certificate: `pass` when every entry's
                                  report sets the obligation's flags, `fail` otherwise, `unsupported` when the record
                                  says why the kernel cannot be checked at the pin (`unsupported` field)
  validate F                      check one certificate file against the manifest

Every entry must name the pinned SentryWard commit (the gitlink of coral/tools/offline/kernel-verifiers/sentryward/upstream); a record from
another commit is refused, so a verdict always names the verifier that produced it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "schema"))
import kv_schema as kv  # noqa: E402

DECLS_SCHEMA = "coral-sentryward-decls/2"
EVIDENCE_SCHEMA = "coral-evidence/1"


def decls(m: kv.Manifest, backend: str, pin: str) -> dict:
    """The SentryWard declaration manifest of `backend`."""
    ks = [k for k in m.kernels.values() if k.backend == backend]
    if not ks:
        raise ValueError(f"no backend {backend!r} in the contract manifest ({', '.join(m.backends)})")
    if not kv.is_ptx_target(ks[0].target):
        raise ValueError(f"{backend} targets {ks[0].target}, which has no PTX front end; its frames are litmus-tested")
    return {
        "schema": DECLS_SCHEMA, "tool_commit": pin, "backend": backend, "target": ks[0].target, "shape": m.shape,
        "kernels": [{"kernel_id": k.kernel_id, "symbol": k.row["symbol"], "role": k.row["role"],
                     "rows": [k.row["rows_lo"], k.row["rows_hi"]], "comm": k.row["comm"],
                     "footprints": {"ins": k.row["ins"], "outs": k.row["outs"], "scratch": k.row["scratch"]},
                     "pre": k.row["pre"], "contract_sha256": k.contract_sha256, "binary_sha256": k.binary_sha256}
                    for k in ks],
    }


def record(m: kv.Manifest, kernel_id: str, evidence: dict, obligation: str, pin: str) -> dict:
    """A sealed certificate for `kernel_id` from a coral-evidence/1 record; raises ValueError on a malformed record."""
    if obligation not in kv.SENTRYWARD_FLAGS:
        raise ValueError(f"SentryWard decides {', '.join(kv.SENTRYWARD_FLAGS)}, not {obligation}")
    if evidence.get("schema") != EVIDENCE_SCHEMA:
        raise ValueError(f"evidence schema is {evidence.get('schema')!r}, expected {EVIDENCE_SCHEMA!r}")
    k = m.kernels.get(kernel_id)
    if k is None:
        raise ValueError(f"{kernel_id} is not a kernel of the contract manifest")
    if evidence.get("entry") != k.row["symbol"]:
        raise ValueError(f"record is for entry {evidence.get('entry')!r}, but {kernel_id} is {k.row['symbol']!r}")
    if "unsupported" in evidence:
        return kv.make_cert(m, kernel_id, obligation, "sentryward", pin, "unsupported",
                            {"reason": str(evidence["unsupported"])})
    entries = evidence.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("record has no entries")
    runs, failing = [], []
    for i, e in enumerate(entries):
        if e.get("verifier") != "sentryward":
            raise ValueError(f"entries[{i}] is from verifier {e.get('verifier')!r}")
        if e.get("tool_commit") != pin:
            raise ValueError(f"entries[{i}] ran SentryWard {e.get('tool_commit')!r}; the pin is {pin}")
        rep = e.get("report") or {}
        runs.append({"shape": e.get("shape"), "input": e.get("input"), "run": e.get("run"), "report": rep})
        bad = [f for f in kv.SENTRYWARD_FLAGS[obligation] if rep.get(f) is not True]
        if bad:
            failing.append(f"{e.get('run', i)}: {', '.join(bad)}")
    # The checked entry's own PTX digest (ptx.entry_ptx_sha256), when the record names it: what `pipeline.py rebind`
    # compares to carry the verdict to a rebuilt module whose entry is byte-identical.
    own = {"entry_ptx_sha256": evidence["entry_ptx_sha256"]} if "entry_ptx_sha256" in evidence else {}
    if own and not kv.HEX64.fullmatch(str(own["entry_ptx_sha256"])):
        raise ValueError("entry_ptx_sha256 is not a lowercase hex SHA-256")
    if failing:
        return kv.make_cert(m, kernel_id, obligation, "sentryward", pin, "fail",
                            {"reason": "report flags not true: " + "; ".join(failing), "runs": runs, **own})
    return kv.make_cert(m, kernel_id, obligation, "sentryward", pin, "pass", {"runs": runs, **own})


def append(path: Path, cert: dict) -> None:
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else \
        {"schema": kv.CERTS_SCHEMA, "certificates": []}
    doc["certificates"].append(cert)
    kv.write_doc(path, doc)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decls")
    d.add_argument("--backend", required=True)
    d.add_argument("--out")
    r = sub.add_parser("record")
    r.add_argument("--kernel", required=True)
    r.add_argument("--evidence", required=True)
    r.add_argument("--obligation", default="frame_ok")
    r.add_argument("--out")
    v = sub.add_parser("validate")
    v.add_argument("file")
    for p in (d, r, v):
        p.add_argument("--root", default=str(kv.ROOT))
        p.add_argument("--pin", help="the SentryWard commit (default: the submodule gitlink)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    m = kv.Manifest.load(root)
    if a.cmd == "validate":
        errs, _ = kv.file_errors(Path(a.file), m, a.file)
        for e in errs:
            print(e)
        return 1 if errs else 0
    pin = a.pin or kv.sentryward_pin(root)
    if a.cmd == "decls":
        text = json.dumps(decls(m, a.backend, pin), indent=1) + "\n"
        if a.out:
            Path(a.out).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    cert = record(m, a.kernel, json.loads(Path(a.evidence).read_text(encoding="utf-8")), a.obligation, pin)
    errs = kv.cert_errors(cert, m)
    if errs:
        print("\n".join(f"refused: {e}" for e in errs), file=sys.stderr)
        return 1
    if a.out:
        append(Path(a.out), cert)
    else:
        print(json.dumps(cert, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
