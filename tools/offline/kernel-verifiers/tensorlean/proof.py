#!/usr/bin/env python3
"""The pinned TensorLean proof reader: which kernel obligations a TensorLean Lean 4 proof bundle discharges.

TensorLean (github.com/TensorLean/TensorLean) proves, in Lean 4 over its PTX semantics, that one PTX kernel entry is
race free, terminates and computes its tensor specification. A proof bundle is one directory: `bundle.json` and the
files it lists (the Lean 4 proof files and the PTX they include). This reader refuses a bundle unless every check
below passes; it never runs Lean. The recorded axioms come from the offline `lake build` at the pinned toolchain.

bundle.json (coral-tensorlean-proof/1; every member required, no other allowed):
  kernel_id, symbol                the deployed kernel (schema/contracts.json) and its entry symbol
  binary_sha256, contract_sha256   must equal the kernel's pinned code object and exported contract
  tensorlean_commit, proofs_commit, lean_toolchain
                                   must equal verifiers.json's tensorlean pins
  instance                         the proof's instance path in TensorLean.proof (`<lib>/<kernel>/<id>`)
  ptx                              {file, entry_ptx_sha256}: the PTX file the proofs include, and the digest of the
                                   entry's own PTX in it (sentryward/ptx.py entry_ptx_sha256)
  theorems                         {obligation: [theorem name, ...]}: each obligation verifiers.json lets TensorLean
                                   discharge, with the theorems that state it
  axioms                           {theorem name: [axiom, ...]}: each theorem's recorded `#print axioms`
  tolerance                        the numeric relation the functional theorem proves; must equal the contract's
  files                            {relative path: SHA-256}: every file of the bundle but bundle.json

The checks:
  1. the pins: tensorlean_commit, proofs_commit and lean_toolchain equal verifiers.json's;
  2. the kernel: a deployed row of the manifest with this symbol, binary_sha256 its pinned code object
     (basis code_object) and the deployed key's code, contract_sha256 its exported contract;
  3. the files: exactly the bundle's files are listed (none unlisted, none missing, no path leaving the bundle) and
     each file's SHA-256 is the listed one;
  4. the Lean: with comments and string literals removed, no `sorry`, `admit`, `sorryAx`, `native_decide` or
     `skipKernelTC`, and no `axiom` declaration outside verifiers.json's declared_axioms (empty); every theorem named
     is declared in a listed file; every theorem's recorded axioms are within verifiers.json's axioms, and the
     recorded set covers exactly the named theorems;
  5. the PTX: a listed Lean file includes the bundle's PTX file (`include_str`) and names the symbol; the entry's own
     PTX digest equals ptx.entry_ptx_sha256 and equals OUR pinned PTX's: the PTX the pinned build assembled into the
     kernel's code object (ptx.py's ptx.json: its code_sha256 must be the kernel's binary_sha256);
  6. the tolerance: equal (canonical JSON) to the `relations` of the contract's runtime encoding
     (deployed key rel_spec_runtime_encoding): a looser or a different relation is refused.

  proof.py check BUNDLE_DIR --ptx PTX_DIR [--root DIR] [--deployed REPORT]
      print the obligations the bundle discharges, or every reason it is refused (exit 1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "schema"))
sys.path.insert(0, str(HERE.parent / "sentryward"))
import kv_schema as kv  # noqa: E402
import kv_verifiers  # noqa: E402
import ptx as ptxmod  # noqa: E402

SCHEMA = "coral-tensorlean-proof/1"
BUNDLE = "bundle.json"
KEYS = frozenset({"schema", "kernel_id", "symbol", "binary_sha256", "contract_sha256", "tensorlean_commit",
                  "proofs_commit", "lean_toolchain", "instance", "ptx", "theorems", "axioms", "tolerance", "files"})
PIN_FIELDS = {"tensorlean_commit": "commit", "proofs_commit": "proofs_commit", "lean_toolchain": "lean_toolchain"}
FORBIDDEN = re.compile(r"(?<![\w'])(sorry|admit|sorryAx|native_decide|skipKernelTC)(?![\w'])")
AXIOM_DECL = re.compile(r"(?m)^[ \t]*(?:@\[[^\]]*\][ \t]*)?(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*"
                        r"axiom\s+([^\s:({\[]+)")
INCLUDE = re.compile(r'include_str\s+"([^"]+)"')


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def strip_lean(text: str, strings: bool) -> str:
    """`text` without Lean comments (`-- ...` and nested `/- ... -/`), and without string literals when `strings`."""
    out, i, n, depth = [], 0, len(text), 0
    while i < n:
        two = text[i:i + 2]
        if depth:
            if two == "/-":
                depth, i = depth + 1, i + 2
            elif two == "-/":
                depth, i = depth - 1, i + 2
            else:
                i += 1
            continue
        if two == "/-":
            depth, i = 1, i + 2
        elif two == "--":
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append('""' if strings else text[i:j + 1])
            i = j + 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def contract_relations(k: kv.Kernel):
    """The `relations` of the kernel's contract runtime encoding, or None when the row has none."""
    enc = ((k.row.get("deployed") or {}).get("key") or {}).get("rel_spec_runtime_encoding")
    try:
        return json.loads(bytes.fromhex(enc))["relations"] if isinstance(enc, str) else None
    except (ValueError, KeyError, TypeError):
        return None


def our_ptx_digests(ptx_dir: Path) -> dict[str, tuple[str, str, str]]:
    """symbol-independent index of OUR pinned PTX from ptx.py's output: image name -> (PTX path, PTX text digest,
    code_sha256). Only images ptx.py kept (its cubin equalled the manifest pin) are listed."""
    doc = json.loads((ptx_dir / "ptx.json").read_text(encoding="utf-8"))
    if doc.get("schema") != ptxmod.PTX_SCHEMA:
        raise ValueError(f"ptx.json schema is {doc.get('schema')!r}, expected {ptxmod.PTX_SCHEMA!r}")
    return {name: (str(ptx_dir / v["ptx"]), v["ptx_sha256"], v["code_sha256"])
            for name, v in doc["images"].items() if "ptx" in v}


def our_entry_digest(ours: dict[str, tuple[str, str, str]], symbol: str, code_sha256: str) -> str | None:
    """The entry PTX digest of `symbol` in our pinned PTX whose build is `code_sha256`; None when none is kept."""
    for path, text_sha, code in ours.values():
        if code != code_sha256:
            continue
        text = Path(path).read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != text_sha:
            continue
        try:
            return ptxmod.entry_ptx_sha256(text, symbol)
        except ValueError:
            continue
    return None


def bundle_errors(root: Path, b: dict, m: kv.Manifest, pins: dict, ours: dict) -> list[str]:
    """Every reason bundle `b` (the parsed bundle.json of directory `root`) discharges nothing; empty: it discharges
    every obligation in its `theorems`."""
    if not isinstance(b, dict):
        return ["bundle.json is not a JSON object"]
    errs = [f"unknown member {k}" for k in sorted(set(b) - KEYS)] + \
        [f"missing member {k}" for k in sorted(KEYS - set(b))]
    if errs:
        return errs
    if b["schema"] != SCHEMA:
        return [f"schema is {b['schema']!r}, expected {SCHEMA!r}"]
    for f in ("kernel_id", "symbol", "binary_sha256", "contract_sha256", "instance", *PIN_FIELDS):
        if not isinstance(b[f], str):
            errs.append(f"{f} is not a string")
    if not (isinstance(b["ptx"], dict) and set(b["ptx"]) == {"file", "entry_ptx_sha256"}
            and all(isinstance(v, str) for v in b["ptx"].values())):
        errs.append("ptx is not exactly {file, entry_ptx_sha256}")
    th, ax, files = b["theorems"], b["axioms"], b["files"]
    if not (isinstance(th, dict) and th and all(isinstance(v, list) and v and all(isinstance(x, str) for x in v)
                                                for v in th.values())):
        errs.append("theorems is not a non-empty {obligation: [theorem name, ...]}")
    if not (isinstance(ax, dict) and all(isinstance(v, list) and all(isinstance(x, str) for x in v)
                                         for v in ax.values())):
        errs.append("axioms is not {theorem name: [axiom, ...]}")
    if not (isinstance(files, dict) and files and all(isinstance(v, str) for v in files.values())):
        errs.append("files is not a non-empty {path: SHA-256}")
    if errs:
        return errs
    tl = pins["tensorlean"]
    # 1. the pins
    for f, pin in PIN_FIELDS.items():
        if b[f] != tl[pin]:
            errs.append(f"{f} `{b[f]}` is not the pinned {tl[pin]}")
    # 2. the kernel
    k = m.kernels.get(b["kernel_id"])
    if k is None:
        return errs + [f"kernel_id `{b['kernel_id']}` is not a kernel of the contract manifest"]
    if b["symbol"] != k.row["symbol"]:
        errs.append(f"symbol `{b['symbol']}` differs from the manifest's `{k.row['symbol']}`")
    errs += kv.binding_errors({"contract_sha256": b["contract_sha256"], "binary_sha256": b["binary_sha256"]}, k)
    key = (k.row.get("deployed") or {}).get("key") if k.live else None
    if k.binary_basis != "code_object":
        errs.append("the kernel's binary is not a pinned code object")
    if not isinstance(key, dict):
        errs.append(f"{b['kernel_id']} is not a deployed row with a key: nothing boot launches")
    elif key.get("code_sha256") != b["binary_sha256"]:
        errs.append(f"the deployed key runs code {key.get('code_sha256')}, not {b['binary_sha256']}")
    bad_ob = [o for o in th if o not in tl["discharges"]]
    if bad_ob:
        errs.append(f"TensorLean does not discharge {', '.join(bad_ob)} (verifiers.json)")
    # 3. the files
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {BUNDLE}
    listed = set(files)
    for p in sorted(listed):
        if p.startswith("/") or ".." in Path(p).parts:
            errs.append(f"files lists {p}, outside the bundle")
    errs += [f"file {p} is in the bundle but not listed" for p in sorted(present - listed)]
    errs += [f"file {p} is listed but missing" for p in sorted(listed - present)]
    for p in sorted(listed & present):
        if sha256_file(root / p) != files[p]:
            errs.append(f"file {p} does not match its listed SHA-256")
    if errs:
        return errs
    # 4. the Lean
    lean = {p: (root / p).read_text(encoding="utf-8") for p in sorted(listed) if p.endswith(".lean")}
    if not lean:
        errs.append("the bundle lists no Lean file")
    declared: set[str] = set()
    for p, text in lean.items():
        code = strip_lean(text, strings=True)
        for hit in sorted({mt.group(1) for mt in FORBIDDEN.finditer(code)}):
            errs.append(f"{p} uses `{hit}`")
        for name in AXIOM_DECL.findall(code):
            if name not in tl["declared_axioms"]:
                errs.append(f"{p} declares axiom `{name}` (verifiers.json declared_axioms: "
                            f"{', '.join(tl['declared_axioms']) or 'none'})")
        declared |= {n.replace("«", "").replace("»", "") for n in
                     re.findall(r"(?m)^[ \t]*(?:@\[[^\]]*\][ \t]*)?(?:(?:private|protected|noncomputable)\s+)*"
                                r"(?:theorem|lemma|abbrev|def)\s+([^\s:({\[]+)", code)}
    named = {t for v in th.values() for t in v}
    for t in sorted(named):
        last = t.replace("«", "").replace("»", "").split(".")[-1]
        if not any(d.split(".")[-1] == last for d in declared):
            errs.append(f"theorem `{t}` is not declared in a listed Lean file")
    if set(ax) != named:
        errs.append(f"axioms records {sorted(set(ax))}, the theorems are {sorted(named)}")
    for t, used in sorted(ax.items()):
        extra = [a for a in used if a not in tl["axioms"]]
        if extra:
            errs.append(f"theorem `{t}` depends on axioms outside verifiers.json's: {', '.join(extra)}")
    # 5. the PTX
    pf = b["ptx"]["file"]
    if pf not in listed:
        return errs + [f"the PTX file {pf} is not listed"]
    includes = [p for p, text in lean.items()
                if any((root / Path(p).parent / inc).resolve() == (root / pf).resolve()
                       for inc in INCLUDE.findall(strip_lean(text, strings=False)))]
    if not includes:
        errs.append(f"no listed Lean file includes the PTX file {pf}")
    elif not any(f'"{b["symbol"]}"' in strip_lean(lean[p], strings=False) for p in includes):
        errs.append(f"no Lean file that includes {pf} names the entry {b['symbol']}")
    try:
        got = ptxmod.entry_ptx_sha256((root / pf).read_text(encoding="utf-8"), b["symbol"])
    except ValueError as e:
        return errs + [f"the PTX file {pf}: {e}"]
    if got != b["ptx"]["entry_ptx_sha256"]:
        errs.append(f"ptx.entry_ptx_sha256 is not the entry's own PTX digest ({got})")
    mine = our_entry_digest(ours, b["symbol"], b["binary_sha256"])
    if mine is None:
        errs.append(f"no pinned PTX of ours builds {b['binary_sha256']} with entry {b['symbol']} (ptx.py)")
    elif mine != got:
        errs.append(f"the proved PTX entry {got} is not our pinned PTX entry {mine}")
    # 6. the tolerance
    rel = contract_relations(k)
    if rel is None:
        errs.append(f"{b['kernel_id']}'s contract has no runtime relation encoding")
    elif kv.canonical(b["tolerance"]) != kv.canonical(rel):
        errs.append(f"tolerance {kv.canonical(b['tolerance']).decode()} is not the contract's "
                    f"{kv.canonical(rel).decode()}")
    return errs


def read(root: Path, m: kv.Manifest, pins: dict, ours: dict) -> tuple[list[str], list[str]]:
    """(the obligations the bundle at `root` discharges, the reasons it discharges none): all or nothing."""
    try:
        b = json.loads((root / BUNDLE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [], [f"{BUNDLE}: not readable JSON ({e})"]
    errs = bundle_errors(root, b, m, pins, ours)
    return ([] if errs else sorted(b["theorems"])), errs


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("bundle")
    c.add_argument("--ptx", required=True, help="ptx.py's output directory (OUR pinned PTX)")
    c.add_argument("--root", default=str(kv.ROOT))
    c.add_argument("--deployed", help="kv-export deployed's report")
    a = ap.parse_args(argv)
    root = Path(a.root)
    pins = kv_verifiers.load(root / "verifiers.json")
    m = kv.Manifest.load(root, deployed=Path(a.deployed) if a.deployed else None)
    obs, errs = read(Path(a.bundle), m, pins, our_ptx_digests(Path(a.ptx)))
    for e in errs:
        print(f"refused: {e}", file=sys.stderr)
    if obs:
        print(f"discharged {', '.join(obs)}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
