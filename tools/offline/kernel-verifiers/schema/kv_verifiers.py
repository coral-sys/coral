#!/usr/bin/env python3
"""The pinned external kernel verifiers (kernel-verifiers/verifiers.json), read strictly (Python 3 standard library).

verifiers.json is the one place that names, per formal verifier, the exact version a certificate or proof must carry
and which kernel obligations (frame_ok, exec_ok, read_ok, rho_ok; schema/kv_schema.py) its verdict may discharge:

  sentryward.commit          the SentryWard commit (40 hex digits) every discharging certificate names
                             (`verifier_version` "sentryward@<commit>")
  sentryward.discharges      the obligations a SentryWard pass discharges: frame_ok only (exec_ok, read_ok and rho_ok
                             stay with hardware receipts)
  sentryward.report_flags    the report flags the pinned commit writes per run, every one present in a discharging run
  tensorlean.repo / commit   TensorLean (its Lean 4 PTX semantics, `PtxSem`) at the pinned commit
  tensorlean.proofs_repo / proofs_commit
                             the exported proofs (TensorLean.proof) at the pinned commit
  tensorlean.lean_toolchain  the Lean 4 toolchain the proofs are checked with
  tensorlean.discharges      the obligations a TensorLean proof may discharge
  tensorlean.axioms          the axioms a discharging theorem may depend on (its recorded `#print axioms`)
  tensorlean.declared_axioms the `axiom` declarations a proof file may make (empty: none)

Every member is required and no other is allowed; a missing, unknown or malformed member refuses the whole file, so
every reader fails closed.

  kv_verifiers.py [--root DIR]   print the pins, or the reasons the file is refused (exit 1)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCHEMA = "coral-kernel-verifiers/1"
ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "verifiers.json"
OBLIGATIONS = ("frame_ok", "exec_ok", "read_ok", "rho_ok")
HEX40 = re.compile(r"[0-9a-f]{40}")
NAME = re.compile(r"[A-Za-z_][\w.]*")

# Per verifier: member -> kind ("commit", "url", "toolchain", "obligations", "names").
FORM = {
    "sentryward": {"commit": "commit", "discharges": "obligations", "report_flags": "names"},
    "tensorlean": {"repo": "url", "commit": "commit", "proofs_repo": "url", "proofs_commit": "commit",
                   "lean_toolchain": "toolchain", "discharges": "obligations", "axioms": "names",
                   "declared_axioms": "names"},
}


def member_errors(where: str, kind: str, v) -> list[str]:
    if kind == "commit":
        return [] if isinstance(v, str) and HEX40.fullmatch(v) else [f"{where} is not a 40-hex commit"]
    if kind == "url":
        return [] if isinstance(v, str) and v.startswith("https://") and " " not in v else [f"{where} is not a URL"]
    if kind == "toolchain":
        return [] if isinstance(v, str) and re.fullmatch(r"leanprover/lean4:v[\w.+-]+", v) else \
            [f"{where} is not a `leanprover/lean4:v<version>` toolchain"]
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v) or len(set(v)) != len(v):
        return [f"{where} is not a list of distinct strings"]
    if kind == "obligations":
        bad = [x for x in v if x not in OBLIGATIONS]
        return ([f"{where} names {', '.join(bad)}, not an obligation"] if bad else []) + \
            ([f"{where} is empty"] if not v else [])
    bad = [x for x in v if not NAME.fullmatch(x)]
    return [f"{where} holds malformed names {', '.join(bad)}"] if bad else []


def errors(doc) -> list[str]:
    """Every reason `doc` (the parsed verifiers.json) is refused; empty: accepted."""
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    errs = []
    if doc.get("schema") != SCHEMA:
        errs.append(f"schema is {doc.get('schema')!r}, expected {SCHEMA!r}")
    want = {"schema", *FORM}
    errs += [f"unknown member {k}" for k in sorted(set(doc) - want)]
    errs += [f"missing member {k}" for k in sorted(want - set(doc))]
    for ver, form in FORM.items():
        sec = doc.get(ver)
        if ver not in doc:
            continue
        if not isinstance(sec, dict):
            errs.append(f"{ver} is not an object")
            continue
        errs += [f"unknown member {ver}.{k}" for k in sorted(set(sec) - set(form))]
        errs += [f"missing member {ver}.{k}" for k in sorted(set(form) - set(sec))]
        for k, kind in form.items():
            if k in sec:
                errs += member_errors(f"{ver}.{k}", kind, sec[k])
    return errs


def load(path: Path = PATH) -> dict:
    """The pins, or ValueError naming every reason the file is refused."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: not readable JSON ({e})") from e
    errs = errors(doc)
    if errs:
        raise ValueError(f"{path} refused: " + "; ".join(errs))
    return doc


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    try:
        doc = load(Path(a.root) / "verifiers.json")
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print(json.dumps(doc, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
