#!/usr/bin/env python3
"""The SentryWard certificate pipeline: every kernel the declarations list at a pin, to a sealed certificate.

  entries --backend B --out DIR            the library entries (Triton builds, nvcc entries of kernel sets) the backend
                                           poses: DIR/entries.txt for ptx.py --entries, DIR/manifests.txt for
                                           kv-export triton-families
  inputs --backend B --ptx DIR --out DIR [--families F]
                                           one SentryWard input per kernel and checked shape, from the declarations
                                           (adapter.py decls) and each kernel's build manifest; a kernel the pipeline
                                           cannot pose gets an `unsupported` record with the reason instead
  check DIR --ptx P --sentryward SW [-j]   run the pinned SentryWard (checkout SW, its native verifier built) on every
                                           input of DIR; write one coral-evidence/1 record per kernel to DIR/evidence/
  rebind WORK [--old-ptx DIR]              carry each stale pass or fail of certs/<backend>.sentryward.json to the
                                           current contract and binary when its entry's own PTX (ptx.entry_ptx) and
                                           every posed input are byte-identical, so a rerun would hand SentryWard the
                                           same inputs (WORK: what `inputs` and ptx.py wrote at this tree; no SentryWard
                                           build); the rest stay stale and their certificates are refused (file_errors)
  seal DIR --backend B [--out F]           seal every record of DIR through adapter.record into one certificate file
                                           (default certs/<backend>.sentryward.json, rewritten whole), then validate it

`entries`, ptx.py, `inputs`, `check` and `seal` follow each other on a build host; the script that ran them is at the tag
archive/pre-v11-cutover (sentryward/run_all.sh), with the exporter it needs. Every kernel of the backend ends as `pass`, `fail` or
`unsupported` (an unsupported certificate names why).

How a kernel is posed. Its build manifest (`<symbol>.manifest` under the plugins, the code object's one record) gives
the entry's dims, grid, block, shared bytes and parameters in signature order; buffers carry their direction, element
type and extent. The deployment's launch config (`fixes` in the contract row's deployed key) binds dims by name, and
`rows` takes each checked row count in [rows_lo, rows_hi] (ROW_SAMPLES, capped). Each buffer becomes one SentryWard
object whose footprint is its declared extent and direction (`footprint_reads: containment`), so SentryWard checks
that every access of every CTA stays inside the declared bytes and that read-only buffers are never stored to. An
optional buffer is passed when the contract row's input and output counts say the role passes it (the one subset that
matches), else null. A kernel with a dim no fix binds, with no PTX, or in a launch group is `unsupported`.

A library entry (a Triton build, or an nvcc entry of a kernel set such as std/kernels/h100/kernels/sm90-qwen) has a
build manifest with parameters and constants but no sizes and no grid. Its launch description is the family ABI its
manifest binds under (rendered in the same `family` grammar by `kv-export triton-families`, at the
tag archive/pre-v11-cutover); its PTX is its own
build's (ptx.py). Its dims are bound by the deployment's fixes, the manifest's integer constants and the planners'
sizing (TRITON_DIMS: one lane), and its buffers must match the contract row's inputs and outputs in count and direction. Scratch pointers pass as null, and
an alias at an offset into another buffer is its own object over that buffer's tail.

Verdicts: a run whose footprint SentryWard decides as violated makes the kernel `fail` (a finding), except when every
violation sits at an offset loaded from memory and the row declares value premises, which the pipeline does not
pass as tensor_properties (then `unsupported`, naming them); a run SentryWard cannot decide (unsupported construct, timeout, a limitation) makes it `unsupported` with SentryWard's reason; `pass`
needs every run's footprint, both halves, contained with no limitation.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "schema"))
import adapter as sw  # noqa: E402
import kv_schema as kv  # noqa: E402
import ptx as ptxmod  # noqa: E402

PLUGINS = kv.ROOT.parents[2] / "std"
ROW_SAMPLES = (1, 2, 16, 128)  # row counts checked, each clipped to the row's [rows_lo, rows_hi]; plus rows_lo
ELEM_BYTES = {"bf16": 2, "f16": 2, "f32": 4, "i32": 4, "u32": 4, "i64": 8, "u64": 8, "u8": 1, "i8": 1,
              "fp8e4m3": 1, "e4m3": 1, "fp8e5m2": 1}
DIRECTION = {"read": "read", "write": "write", "readwrite": "readwrite"}
INPUT_SCHEMA = "spverify.kernel-input/v1"
VIOLATED = ("violated",)
# SentryWard results of a run that analysed the whole launch: only these can back a `pass` (an `unsupported` or budget
# result may carry a footprint verdict over the accesses it reached, which is not every access).
COMPLETE = ("race_free", "verified", "potential_race", "not_wellsynced")


# ---------------------------------------------------------------- the build manifest's family block


def manifests() -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for p in PLUGINS.rglob("manifests/*.manifest"):
        found.setdefault(p.stem, []).append(p)
    return found


def parse_family(text: str) -> dict | None:
    """The `family` block of a build manifest: dims, grid, params, rels; None when the manifest has none."""
    lines = [ln.split(None, 1)[1] for ln in text.splitlines() if ln.startswith("family ")]
    if not lines:
        return None
    fam = {"dims": [], "grid": None, "params": [], "rels": []}
    for ln in lines:
        head, _, rest = ln.partition(" ")
        if head == "dims":
            fam["dims"] = rest.split()
        elif head == "grid":
            fam["grid"] = rest.split()
        elif head == "param":
            fam["params"].append(rest.split())
        elif head == "rel":
            fam["rels"].append(rest.split(None, 1))
    return fam


def manifest_field(text: str, key: str) -> str | None:
    m = re.search(rf"^{re.escape(key)} (.*)$", text, re.M)
    return m.group(1) if m else None


def evaluate(expr: str, env: dict[str, int]) -> int:
    """A prefix-form size (`mul`/`add`/`sub`/`ceil`/`div`/`min`/`max`/`mod`, integers, dims) at `env`."""
    pos = 0

    def term() -> int:
        nonlocal pos
        m = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|\d+)\s*").match(expr, pos)
        if not m:
            raise ValueError(f"cannot read size {expr!r}")
        tok, pos = m.group(1), m.end()
        if tok.isdigit():
            return int(tok)
        if pos < len(expr) and expr[pos] == "(":
            pos += 1
            args = [term()]
            while expr[pos] == ",":
                pos += 1
                args.append(term())
            if expr[pos] != ")":
                raise ValueError(f"cannot read size {expr!r}")
            pos += 1
            a, b = args[0], args[1] if len(args) > 1 else None
            ops = {"mul": lambda: a * b, "add": lambda: a + b, "sub": lambda: a - b, "ceil": lambda: -(-a // b),
                   "div": lambda: a // b,
                   "min": lambda: min(a, b), "max": lambda: max(a, b), "mod": lambda: a % b}
            if tok not in ops:
                raise ValueError(f"unknown size operator {tok} in {expr!r}")
            return ops[tok]()
        if tok not in env:
            raise KeyError(tok)
        return env[tok]

    v = term()
    if pos != len(expr):
        raise ValueError(f"cannot read size {expr!r}")
    return v


def rels_hold(rels: list, env: dict[str, int]) -> bool:
    for r in rels:
        kind, args = r[0], (r[1].split() if len(r) > 1 else [])
        if kind in ("Divides", "AtMost", "Least") and len(args) == 2:
            a, b = evaluate(args[0], env), evaluate(args[1], env)
            if (kind == "Divides" and (a == 0 or b % a)) or (kind == "AtMost" and a > b) or (kind == "Least" and a < b):
                return False
    return True


# ---------------------------------------------------------------- PTX


def ptx_params(ptx: str, symbol: str) -> list[str] | None:
    """Each parameter of entry `symbol` as its PTX declaration (`.u64`, `.f32`, `.b8[32]`, ...); None if absent."""
    m = re.search(r"\.entry\s+" + re.escape(symbol) + r"\s*\((.*?)\)", ptx, re.S)
    if not m:
        return None
    out = []
    for decl in [d.strip() for d in m.group(1).split(",") if d.strip()]:
        t = re.findall(r"\.(u8|u16|u32|u64|s8|s16|s32|s64|b8|b16|b32|b64|f16|f32|f64)\b", decl)
        arr = re.search(r"\[(\d+)\]", decl)
        out.append(f".{t[0]}" + (f"[{arr.group(1)}]" if arr else "") if t else decl)
    return out


# ---------------------------------------------------------------- posing one kernel


def opt_choice(params: list[list[str]], row: dict) -> set[str] | None:
    """The optional buffers the contract row's role passes: the one subset whose read and written buffer counts,
    with the required ones, equal the row's `ins` and `outs` counts; None when no subset or several match."""
    req_in = sum(1 for p in params if p[1] == "buf" and p[2] in ("read", "readwrite"))
    req_out = sum(1 for p in params if p[1] == "buf" and p[2] in ("write", "readwrite"))
    opts = [p for p in params if p[1] == "opt"]
    fits = []
    for mask in range(1 << len(opts)):
        chosen = [opts[i] for i in range(len(opts)) if mask >> i & 1]
        n_in = req_in + sum(1 for p in chosen if p[2] in ("read", "readwrite"))
        n_out = req_out + sum(1 for p in chosen if p[2] in ("write", "readwrite"))
        if n_in == len(row["ins"]) and n_out == len(row["outs"]):
            fits.append({p[0] for p in chosen})
    return fits[0] if len(fits) == 1 else None


def scalar_arg(index: int, ptype: str, value: float | int) -> dict:
    """A scalar argument in the PTX parameter's own type (SentryWard refuses any other)."""
    if ptype in (".f32", ".f64"):
        return {"parameter": index, "type": ptype[1:], "value": float(value)}
    if ptype not in (".u64", ".s64", ".b64", ".u32", ".s32", ".b32"):
        raise ValueError(f"parameter {index} is PTX {ptype}, not a scalar the pipeline can pass")
    return {"parameter": index, "type": ptype[1:], "value": int(value)}


def pose(row: dict, fam: dict, text: str, ptx: str, symbol: str, env: dict[str, int]) -> dict:
    """The SentryWard input of one launch of `symbol` at dims `env`."""
    types = ptx_params(ptx, symbol)
    if types is None:
        raise ValueError(f"the PTX has no entry {symbol}")
    # The `tag` parameter is the launch tag words the call passes first: one by-value word array, or one 64-bit
    # parameter a word (as many as the PTX has beyond the manifest's other parameters).
    tag_words = len(types) - len(fam["params"]) + 1 if any(p[1] == "tag" for p in fam["params"]) else 1
    if tag_words < 1 or (tag_words != 1 and not any(p[1] == "tag" for p in fam["params"])) or \
            (not any(p[1] == "tag" for p in fam["params"]) and len(types) != len(fam["params"])):
        raise ValueError(f"the PTX entry has {len(types)} parameters, the manifest {len(fam['params'])}")
    chosen = opt_choice(fam["params"], row)
    if chosen is None and not any(p[1] == "opt" for p in fam["params"]):
        bufs = [f"{p[0]} {p[2]}" for p in fam["params"] if p[1] == "buf"]
        raise ValueError(f"the launch description's buffers ({', '.join(bufs)}) disagree with the contract row's "
                         f"{len(row['ins'])} inputs and {len(row['outs'])} outputs (a readwrite buffer is both)")
    if chosen is None:
        raise ValueError("the contract row's input and output counts match no single choice of optional buffers")
    decls, args, fps = [], [], []
    i = 0
    for p in fam["params"]:
        name, kind, t = p[0], p[1], types[i]
        if kind == "tag":
            for j in range(i, i + tag_words):
                m = re.fullmatch(r"\.b8\[(\d+)\]", types[j])
                if m and tag_words == 1 and int(m.group(1)) % 8 == 0:
                    args += [{"parameter": j, "offset": o, "type": "u64", "value": 0}
                             for o in range(0, int(m.group(1)), 8)]
                elif types[j] in (".u64", ".b64", ".s64"):
                    args.append({"parameter": j, "type": "u64", "value": 0})
                else:
                    raise ValueError(f"tag parameter {j} is PTX {types[j]}, not a tag word")
            i += tag_words
            continue
        elif kind in ("buf", "opt"):
            if t not in (".u64", ".b64", ".s64"):
                raise ValueError(f"buffer {name} is PTX {t}, not a 64-bit pointer")
            if kind == "opt" and name not in chosen:
                args.append({"parameter": i, "type": "u64", "value": 0})
                i += 1
                continue
            direction, elem, extent = p[2], p[3], p[5]
            if elem not in ELEM_BYTES:
                raise ValueError(f"buffer {name} has element type {elem}, of no known width")
            decls.append({"parameter": i, "type": "pointer", "space": "global", "object": name})
            fps.append({"object": name, "direction": DIRECTION[direction],
                        "extent_bytes": evaluate(extent, env) * ELEM_BYTES[elem]})
        elif kind in ("i64", "i32", "u32"):
            args.append(scalar_arg(i, t, evaluate(p[2], env)))
        elif kind == "given32" or (kind == "f32" and p[2] == "given"):
            args.append(scalar_arg(i, t, 1))
        elif kind == "f32" and p[2] == "fixed":
            args.append(scalar_arg(i, t, struct.unpack("<f", struct.pack("<I", int(p[3])))[0]))
        elif kind == "null":
            if t not in (".u64", ".b64", ".s64"):
                raise ValueError(f"null parameter {name} is PTX {t}, not a 64-bit pointer")
            args.append({"parameter": i, "type": "pointer", "value": None})  # SentryWard's null pointer
        elif kind == "alias":
            # A second pointer into buffer p[2], p[3] of its elements in. At offset 0 it is the same SentryWard object.
            # A SentryWard pointer declaration names an object at its base, so at a positive offset it is its own
            # object over the target's bytes from that offset on, with the target's direction: an access it makes is
            # inside the target exactly when it is inside this object, except one below the alias's own base (still
            # inside the target), which this object reports as a violation: stricter, never laxer.
            target = next((q for q in fam["params"] if q[0] == p[2] and q[1] in ("buf", "opt")), None)
            if target is None or (target[1] == "opt" and target[0] not in chosen):
                raise ValueError(f"alias {name} points into {p[2]}, which is not a passed buffer")
            off = evaluate(p[3], env) * ELEM_BYTES[target[3]]
            whole = evaluate(target[5], env) * ELEM_BYTES[target[3]]
            if off == 0:
                decls.append({"parameter": i, "type": "pointer", "space": "global", "object": p[2]})
            elif off < whole:
                decls.append({"parameter": i, "type": "pointer", "space": "global", "object": f"{p[2]}+{off}"})
                fps.append({"object": f"{p[2]}+{off}", "direction": DIRECTION[target[2]], "extent_bytes": whole - off})
            else:
                raise ValueError(f"alias {name} starts {off} bytes into {p[2]}, at or past its {whole} bytes")
        else:
            raise ValueError(f"parameter {name} has kind {kind}, which the pipeline cannot pass")
        i += 1
    block = [int(x) for x in (manifest_field(text, "block") or "").split("x")]
    block += [1] * (3 - len(block)) if len(block) in (1, 2) else []  # a Triton manifest writes the x extent only
    grid = [evaluate(g, env) for g in fam["grid"]]
    if len(block) != 3 or len(grid) != 3 or min(grid + block) < 1:
        raise ValueError(f"launch geometry grid {grid} block {block} is not three positive sizes")
    return {"schema": INPUT_SCHEMA, "entry": symbol,
            "launch": {"grid_dim": grid, "block_dim": block,
                       "dynamic_shared_bytes": int(manifest_field(text, "shared") or 0)},
            "declarations": decls, "arguments": args, "footprints": fps, "footprint_reads": "containment"}


# A Triton family's problem dimensions at a posed launch of `rows` rows in one lane (one request), in terms of the row
# count, the lane count and the code object's constants, as the launch planners size them: `M`/`R` the rows; `EM`
# the expert-sorted, block-padded pick count (vLLM's bound `ceil((n + experts * block_m) / block_m) * block_m`); `N`
# the lanes (when no fix binds it: the fused-MoE `N` is a fixed width); `C` the chunk programs, padded to `R / 64 + N`, `U` the
# `cu_seqlens` entries (`N + 2` for a chunked launch, whose trailing empty lane names the padding programs, else
# `N + 1`), `P` the pool slots (one per lane after the null entry) and `S` the state ring's slots (one per row and
# one more); `X` the convolved row's width `2 H K + HV V`.
# A dim neither a fix nor this table binds leaves the kernel unsupported, naming it.
LANES = 1
TRITON_DIMS = {
    "M": "rows", "R": "rows",
    "EM": "mul(ceil(add(mul(rows,top_k),mul(E,BLOCK_SIZE_M)),BLOCK_SIZE_M),BLOCK_SIZE_M)",
    "N": "lanes", "C": "add(div(rows,64),lanes)", "P": "add(lanes,1)", "S": "add(rows,1)",
    "X": "add(mul(mul(2,H),K),mul(HV,V))",
}


def manifest_consts(text: str) -> dict[str, int]:
    """The integer compile-time constants a Triton build manifest records (`const NAME VALUE`)."""
    out = {}
    for m in re.finditer(r"^const (\S+) (-?\d+)$", text, re.M):
        out[m.group(1)] = int(m.group(2))
    return out


def triton_env(fam: dict, env: dict[str, int], consts: dict[str, int]) -> dict[str, int]:
    """`env` (rows and fixes) with the constants and each family dim TRITON_DIMS binds; KeyError names an unbound one."""
    e = {**consts, **env, "lanes": LANES}
    for d in fam["dims"]:
        if d in env:
            continue
        if d == "U":
            e[d] = LANES + (2 if "C" in fam["dims"] else 1)
        elif d in TRITON_DIMS:
            e[d] = evaluate(TRITON_DIMS[d], e)
        else:
            raise KeyError(d)
    return e


def shapes(row: dict, fam: dict, fixes: dict[str, int], consts: dict[str, int] | None = None) -> list[dict[str, int]] | str:
    """The dims of every checked launch, or why there are none. With `consts` (a Triton family): the family dims
    TRITON_DIMS binds from the row count, the lane count and the code object's constants."""
    if consts is not None:
        unbound = [d for d in fam["dims"] if d not in fixes and d not in TRITON_DIMS and d != "U"]
        if unbound:
            return (f"Triton family dims {', '.join(unbound)} are bound by no fix of the deployment's launch config "
                    f"({', '.join(sorted(fixes)) or 'none'}) and no launch-planner rule (TRITON_DIMS)")
        lo, hi = row["rows_lo"], row["rows_hi"]
        counts = sorted({lo, *(min(max(r, lo), hi, max(ROW_SAMPLES)) for r in ROW_SAMPLES)})
        envs = []
        for r in counts:
            try:
                env = triton_env(fam, {"rows": r, **fixes}, consts)
                if rels_hold(fam["rels"], env):
                    envs.append(env)
            except (KeyError, ValueError):
                continue
        return envs or f"no row count in {counts} binds every family dim and meets its relations"
    unbound = [d for d in fam["dims"] if d not in fixes and d != "rows"]
    if unbound:
        return (f"dims {', '.join(unbound)} are bound by no fix of the deployment's launch config "
                f"({', '.join(sorted(fixes)) or 'none'}) and are not the row count")
    lo, hi = row["rows_lo"], row["rows_hi"]
    counts = sorted({lo, *(min(max(r, lo), hi, max(ROW_SAMPLES)) for r in ROW_SAMPLES)})
    if "rows" not in fam["dims"] or "rows" in fixes:
        counts = [lo]
    envs = []
    for r in counts:
        env = {"rows": r, **fixes}
        try:
            if rels_hold(fam["rels"], env):
                envs.append(env)
        except (KeyError, ValueError):
            continue
    return envs or f"no row count in {counts} meets the manifest's relations"


def build_inputs(backend: str, ptx_dir: Path, out: Path, root: Path = kv.ROOT, families: dict | None = None) -> dict:
    """Write out/inputs/<kernel>/<shape>.json for every posable kernel and out/plan.json listing every kernel.
    `families`: `kv-export triton-families`' output (each library manifest's family ABI block, by entry)."""
    families = families or {}
    m = kv.Manifest.load(root, deployed=deployed_report(root))
    pin = kv.sentryward_pin(root)
    decls = sw.decls(m, backend, pin)
    ptx_index = json.loads((ptx_dir / "ptx.json").read_text(encoding="utf-8"))["images"] if (ptx_dir / "ptx.json").is_file() else {}
    found = manifests()
    plan = {"schema": "coral-sentryward-plan/1", "backend": backend, "tool_commit": pin, "kernels": []}
    for k in decls["kernels"]:
        kid, sym = k["kernel_id"], k["symbol"]
        row = m.kernels[kid].row
        entry = {"kernel_id": kid, "symbol": sym,
                 "premises": [q["id"] for q in row.get("pre", []) if isinstance(q, dict) and q.get("kind") == "value"]}
        plan["kernels"].append(entry)

        def unsupported(why: str) -> None:
            entry["unsupported"] = why

        if "members" in row:
            unsupported(f"a launch group of {len(row['members'])} launches ({', '.join(row['members'])}); SentryWard "
                        "checks one launch of one kernel, and each member is certified as its own row")
            continue
        # Copies of a manifest (fixture copies beside a binder) name the same code object: keep those pinning the
        # row's bytes, one per distinct text.
        paths = found.get(sym, [])
        pinned = [p for p in paths if f"code-sha256 {m.kernels[kid].binary_sha256}" in p.read_text(encoding="utf-8")]
        if pinned and len({p.read_text(encoding="utf-8") for p in pinned}) == 1:
            paths = pinned[:1]
        if not paths:
            unsupported(f"no build manifest names {sym} (a vendor library's code object such as cuBLASLt, or not "
                        "onboarded): there is no PTX to read")
            continue
        if len(paths) > 1:
            unsupported(f"{len(paths)} build manifests name {sym}: " + ", ".join(str(p) for p in paths))
            continue
        text = paths[0].read_text(encoding="utf-8")
        compiler = (manifest_field(text, "provenance compiler") or "").split(" ")[0]
        src = (manifest_field(text, "provenance source") or "").split(" ")[0]
        fam, consts = parse_family(text), None
        # A model image's entries share its PTX (named by the image's source); a library entry (a Triton build, or an
        # nvcc entry of a kernel set) has its own, named by its manifest's entry, and its launch description is the
        # family ABI its manifest binds under (`kv-export triton-families`), not a block of the manifest.
        image = paths[0].stem if paths[0].stem in ptx_index else \
            next((i for i, v in ptx_index.items() if v.get("ptx") and Path(src).stem == i), None)
        if fam is None and paths[0].stem in families:
            got = families[paths[0].stem]
            if "refused" in got:
                unsupported(f"its build manifest binds no Triton family ABI: {got['refused']}")
                continue
            fam, consts = parse_family("\n".join(got["lines"])), manifest_consts(text)
        if compiler not in ("nvcc", "triton"):
            unsupported(f"a {compiler or 'prebuilt'} code object ({paths[0].relative_to(PLUGINS.parent)}): the "
                        "pipeline takes PTX only from nvcc and Triton builds (ptx.py)")
            continue
        if fam is None:
            unsupported(f"no launch description: {paths[0].relative_to(PLUGINS.parent)} has no family block and binds "
                        "no Triton family ABI (kv-export triton-families)")
            continue
        if image is None or not ptx_index[image].get("ptx"):
            why = ptx_index.get(image or paths[0].stem, {}).get("refused", "no PTX was built for it (ptx.py)")
            unsupported(f"{compiler} code object {paths[0].stem} has no PTX: {why}")
            continue
        if ptx_index[image]["code_sha256"] != m.kernels[kid].binary_sha256:
            unsupported(f"the PTX's build is {ptx_index[image]['code_sha256']}, the row pins "
                        f"{m.kernels[kid].binary_sha256}")
            continue
        ptx_path = ptx_dir / ptx_index[image]["ptx"]
        lc = row["deployed"]["key"].get("launch_config") or {} if "deployed" in row else {}
        fixes = {n: v for n, v in (lc["fixes"] if "fixes" in lc else row.get("fixes", []))}
        envs = shapes(row, fam, fixes, consts)
        if isinstance(envs, str):
            unsupported(envs)
            continue
        ptx = ptx_path.read_text(encoding="utf-8")
        entry["ptx"], entry["shapes"] = ptx_path.name, []
        try:
            for env in envs:
                inp = pose(row, fam, text, ptx, manifest_field(text, "symbol") or sym, env)
                name = f"rows-{env['rows']}"
                env = {d: v for d, v in env.items() if d == "rows" or d in fam["dims"]}
                d = out / "inputs" / kid.replace("/", "__")
                d.mkdir(parents=True, exist_ok=True)
                body = json.dumps(inp, sort_keys=True, separators=(",", ":"))
                (d / f"{name}.json").write_text(body, encoding="utf-8")
                entry["shapes"].append({"run": name, "dims": env, "input": str((d / f"{name}.json").relative_to(out))})
        except (ValueError, KeyError) as e:
            entry.pop("shapes"), entry.pop("ptx")
            unsupported(f"cannot pose the launch: {e}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    return plan


def library_entries(backend: str, root: Path = kv.ROOT) -> list[Path]:
    """The build manifest of every library entry the backend poses: a Triton or nvcc code object of a kernel set (no
    `family` block of its own, its PTX from its own build, ptx.py --entries), not a launch group,
    pinning the row's bytes. `kv-export triton-families` reads these; ptx.py builds their entries."""
    m = kv.Manifest.load(root, deployed=deployed_report(root))
    found, out = manifests(), []
    for k in sw.decls(m, backend, kv.sentryward_pin(root))["kernels"]:
        kid, sym = k["kernel_id"], k["symbol"]
        row = m.kernels[kid].row
        pinned = sorted({p.read_text(encoding="utf-8"): p for p in found.get(sym, [])
                         if f"code-sha256 {m.kernels[kid].binary_sha256}" in p.read_text(encoding="utf-8")}.values())
        if "members" in row or len(pinned) != 1:
            continue
        text = pinned[0].read_text(encoding="utf-8")
        compiler = (manifest_field(text, "provenance compiler") or "").split(" ")[0]
        if parse_family(text) is None and compiler in ("triton", "nvcc") and pinned[0] not in out:
            out.append(pinned[0])
    return out


def deployed_report(root: Path) -> Path | None:
    """The deployed report for the manifest's live pins: $CORAL_KV_DEPLOYED (`kv-export deployed`'s report),
    else one written from the checked-in rows (the test harness's, equal for the pins)."""
    env = os.environ.get("CORAL_KV_DEPLOYED")
    if env:
        return Path(env)
    sys.path.insert(0, str(HERE.parent / "schema" / "kv_schema_tests"))
    from kv_schema_harness import REPORT  # noqa: E402
    return REPORT


# ---------------------------------------------------------------- running SentryWard


def flags(out: dict, inp: dict) -> dict:
    """The coral-evidence/1 report flags of one SentryWard output."""
    fp = (out.get("evidence") or {}).get("footprint") or {}
    checks = out.get("checks") or {}
    fa = out.get("frontend_assumptions") or {}
    return {
        "race_free": out.get("result") in ("race_free", "verified"),
        "footprint_passed": checks.get("footprint") == "passed",
        "writes_contained": fp.get("writes") == "contained",
        "reads_contained": fp.get("reads") == "contained",
        "no_limitations": not out.get("verification_limitations"),
        # The run used only the pin's default assumptions: the input states no override, invariant or branch choice.
        "assumptions_pinned": not any(k in inp for k in ("assumptions", "address_invariants", "branch_decisions",
                                                         "tensor_properties")),
        "no_atomics": not fa.get("atomic_uses"),
    }


def run_one(sw_dir: Path, ptx: str, inp_path: str, timeout: int, mem: int) -> tuple[dict, float]:
    env = dict(os.environ, PYTHONPATH=str(sw_dir), SENTRYWARD_PTX_NATIVE=str(sw_dir / "build/cmake/sentryward-ptx"))
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, "-m", "sentryward", ptx, "--input", inp_path, "--timeout", str(timeout),
                        "--memory-limit-mib", str(mem)], capture_output=True, text=True, env=env, cwd=sw_dir,
                       timeout=timeout + 120)
    secs = time.monotonic() - t0
    try:
        return json.loads(p.stdout), secs
    except ValueError:
        return {"result": "tool_failure", "diagnostics": [{"code": "no_json_output",
                                                           "message": (p.stderr or "").strip()[-400:]}]}, secs


def check(work: Path, ptx_dir: Path, sw_dir: Path, jobs: int, timeout: int, mem: int, replay: bool = False) -> None:
    """Run SentryWard on every input of `work` and write the records; `replay`: read the outputs a previous run left
    in work/outputs (with its times in work/times.json) instead of running SentryWard again."""
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    pin = plan["tool_commit"]
    (work / "evidence").mkdir(exist_ok=True)
    (work / "outputs").mkdir(exist_ok=True)
    tasks = [(k, s) for k in plan["kernels"] if "shapes" in k for s in k["shapes"]]
    results: dict[tuple[str, str], tuple[dict, float]] = {}
    times_path = work / "times.json"
    if replay:
        times = json.loads(times_path.read_text(encoding="utf-8")) if times_path.is_file() else {}
        for k, sh in tasks:
            o = json.loads((work / "outputs" / f"{k['kernel_id'].replace('/', '__')}.{sh['run']}.json").read_text())
            results[(k["kernel_id"], sh["run"])] = (o, times.get(f"{k['kernel_id']} {sh['run']}",
                                                                  o.get("elapsed_seconds") or 0.0))
        tasks = []
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(run_one, sw_dir, str((ptx_dir / k["ptx"]).resolve()), str((work / s["input"]).resolve()), timeout, mem): (k["kernel_id"], s["run"])
                for k, s in tasks}
        for f in cf.as_completed(futs):
            key = futs[f]
            try:
                results[key] = f.result()
            except subprocess.TimeoutExpired:
                results[key] = ({"result": "timeout", "diagnostics": [{"code": "wall_clock_exceeded"}]}, timeout + 120.0)
            o, secs = results[key]
            print(f"{key[0]} {key[1]}: {o.get('result')} footprint={(o.get('checks') or {}).get('footprint')} "
                  f"{secs:.1f}s", flush=True)
    if not replay:
        times_path.write_text(json.dumps({f"{a} {b}": round(t, 1) for (a, b), (_, t) in results.items()}, indent=1,
                                         sort_keys=True) + "\n")
    for k in plan["kernels"]:
        kid = k["kernel_id"]
        runs = []
        for sh in k.get("shapes", []):
            o, t = results[(kid, sh["run"])]
            (work / "outputs" / f"{kid.replace('/', '__')}.{sh['run']}.json").write_text(json.dumps(o, indent=1))
            runs.append({"run": sh["run"], "dims": sh["dims"], "input": (work / sh["input"]).read_bytes(),
                         "output": o, "seconds": t})
        ev = kernel_evidence(k, pin, runs)
        if "ptx" in k and "unsupported" not in ev:
            ev["entry_ptx_sha256"] = ptxmod.entry_ptx_sha256((ptx_dir / k["ptx"]).read_text(encoding="utf-8"),
                                                             k["symbol"])
        (work / "evidence" / f"{kid.replace('/', '__')}.json").write_text(json.dumps(ev, indent=1) + "\n")


def kernel_evidence(k: dict, pin: str, runs: list[dict]) -> dict:
    """The coral-evidence/1 record of plan kernel `k` from its SentryWard runs (each: run name, dims, the input's bytes,
    SentryWard's output, seconds). A run whose footprint SentryWard finds violated is kept with the reason (the record
    then seals as `fail`); a run that does not establish every frame_ok flag otherwise makes the record `unsupported`
    with SentryWard's reason; else every run is an entry (`pass`)."""
    ev = {"schema": sw.EVIDENCE_SCHEMA, "decl": k["kernel_id"], "entry": k["symbol"]}
    if "unsupported" in k:
        return {**ev, "unsupported": k["unsupported"]}
    entries, open_, violated = [], [], []
    for r in runs:
        o = r["output"]
        rep = flags(o, json.loads(r["input"]))
        fp = (o.get("evidence") or {}).get("footprint") or {}
        entries.append({"verifier": "sentryward", "kind": "footprint", "shape": {"dims": r["dims"]},
                        "input": hashlib.sha256(r["input"]).hexdigest(), "tool_commit": pin, "report": rep,
                        "run": r["run"], "result": o.get("result"), "seconds": round(r["seconds"], 1)})
        if fp.get("writes") in VIOLATED or fp.get("reads") in VIOLATED:
            # the samples name the PTX by its file name only (the work directory is a host path)
            samples = [{**v, "location": {**v["location"], "file": Path(v["location"]["file"]).name}}
                       if isinstance(v.get("location"), dict) and "file" in v["location"] else v
                       for v in (fp.get("violations") or [])[:2]]
            violated.append(f"{r['run']}: {o.get('result')}, writes {fp.get('writes')}, reads {fp.get('reads')} "
                            f"({fp.get('violation_count')} violations; e.g. {json.dumps(samples, sort_keys=True)[:300]})")
        elif not all(rep[f] for f in kv.SENTRYWARD_FLAGS["frame_ok"]) or o.get("result") not in COMPLETE:
            codes = sorted({d.get("code", "?") for d in o.get("diagnostics") or []})
            bad = [f for f in kv.SENTRYWARD_FLAGS["frame_ok"] if not rep[f]] or ["the whole launch"]
            open_.append(f"{r['run']}: {o.get('result')}, {', '.join(bad)} not established "
                         f"(diagnostics: {', '.join(codes) or 'none'})")
    ev["seconds"] = round(sum(r["seconds"] for r in runs), 1)
    if violated and k.get("premises") and all(
            v.get("offset_kind") == "symbolic" for r in runs
            for v in ((r["output"].get("evidence") or {}).get("footprint") or {}).get("violations") or []):
        # Every violation is at an offset loaded from memory, and the row declares value premises on its inputs that
        # the pipeline does not pass as SentryWard tensor_properties: the verdict is relative to no premise, not
        # to the contract.
        return {**ev, "unsupported": f"data-indexed accesses leave the footprint under no premise; the row's value "
                                     f"premises ({', '.join(k['premises'])}) are not yet passed to SentryWard: "
                                     + "; ".join(violated), "runs": entries}
    if violated:
        return {**ev, "entries": entries, "violations": violated}
    if open_:
        return {**ev, "unsupported": "SentryWard did not decide the footprint: " + "; ".join(open_), "runs": entries}
    return {**ev, "entries": entries}


def certify(m: kv.Manifest, ev: dict, pin: str) -> dict:
    """The sealed frame_ok certificate of one record (adapter.record); a `fail` names the violations."""
    cert = sw.record(m, ev["decl"], ev, "frame_ok", pin)
    if ev.get("violations") and cert["status"] == "fail":
        body = {k: v for k, v in cert.items() if k != "cert_sha256"}
        body["evidence"] = {**body["evidence"], "reason": "footprint violated: " + "; ".join(ev["violations"])}
        cert = kv.seal(body)
    return cert


# ---------------------------------------------------------------- rebinding



def rebind(m: kv.Manifest, certs: list[dict], work: Path, ptx_dir: Path, old_ptx: Path | None = None
           ) -> tuple[list[dict], list[str], int]:
    """Carry each stale `pass` or `fail` of `certs` to the kernel's current contract and binary when a rerun would
    hand SentryWard byte-identical inputs: the entry's own PTX (ptx.entry_ptx) and every posed launch input. `work` is
    the current tree's `inputs` output (plan.json and inputs/) and `ptx_dir` its PTX; the
    entry's old PTX digest is the certificate's evidence.entry_ptx_sha256, else the entry's PTX in `old_ptx` (ptx.py's
    output at the build the certificate names: its ptx.json code_sha256 must equal the certificate's binary_sha256).
    Returns (the certificates, rebound ones re-sealed, the rest unchanged; why each stale verdict stays stale; the
    number rebound)."""
    plan = {k["kernel_id"]: k for k in json.loads((work / "plan.json").read_text(encoding="utf-8"))["kernels"]}
    old_index = (json.loads((old_ptx / "ptx.json").read_text(encoding="utf-8"))["images"]
                 if old_ptx is not None else {})
    out, refused, n = [], [], 0
    for c in certs:
        k = m.kernels.get(c["kernel_id"])
        if c["status"] not in ("pass", "fail") or k is None or not kv.binding_errors(c, k):
            out.append(c)
            continue

        def keep(why: str) -> None:
            refused.append(f"{c['kernel_id']} ({c['status']}): {why}")
            out.append(c)

        pk = plan.get(c["kernel_id"])
        if pk is None or "shapes" not in pk:
            keep(f"not posed now: {(pk or {}).get('unsupported', 'not in the plan')}")
            continue
        new_digest = ptxmod.entry_ptx_sha256((ptx_dir / pk["ptx"]).read_text(encoding="utf-8"), c["symbol"])
        ev = c.get("evidence") or {}
        was = ev.get("entry_ptx_sha256")
        if was is None:
            olds = [v for v in old_index.values() if v.get("code_sha256") == c["binary_sha256"] and v.get("ptx")]
            if not olds:
                keep(f"no entry PTX digest recorded and no old PTX built as {c['binary_sha256']} (--old-ptx)")
                continue
            try:
                was = ptxmod.entry_ptx_sha256((old_ptx / olds[0]["ptx"]).read_text(encoding="utf-8"), c["symbol"])
            except ValueError as e:
                keep(f"the old PTX: {e}")
                continue
        if was != new_digest:
            keep(f"its entry PTX changed ({was} -> {new_digest}): run SentryWard on it again")
            continue
        runs = {r.get("run"): r.get("input") for r in ev.get("runs") or []}
        now = {s["run"]: hashlib.sha256((work / s["input"]).read_bytes()).hexdigest() for s in pk["shapes"]}
        if runs != now:
            diff = sorted(r for r in set(runs) | set(now) if runs.get(r) != now.get(r))
            keep(f"its posed launch inputs changed ({', '.join(map(str, diff))}): run SentryWard on it again")
            continue
        body = {f: v for f, v in c.items() if f != "cert_sha256"}
        body.update(binary_sha256=k.binary_sha256, contract_sha256=k.contract_sha256,
                    evidence={**ev, "entry_ptx_sha256": new_digest})
        out.append(kv.seal(body))
        n += 1
    return out, refused, n


# ---------------------------------------------------------------- sealing


def seal(work: Path, backend: str, out: Path, root: Path = kv.ROOT) -> int:
    m = kv.Manifest.load(root, deployed=deployed_report(root))
    pin = kv.sentryward_pin(root)
    certs = []
    for p in sorted((work / "evidence").glob("*.json")):
        certs.append(certify(m, json.loads(p.read_text(encoding="utf-8")), pin))
    certs.sort(key=lambda c: c["kernel_id"])
    kv.write_doc(out, {"schema": kv.CERTS_SCHEMA, "certificates": certs})
    errs, _ = kv.file_errors(out, m, str(out))
    for e in errs:
        print(e, file=sys.stderr)
    counts: dict[str, int] = {}
    for c in certs:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    print(f"{out}: {len(certs)} certificates: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    return 1 if errs else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("entries")
    e.add_argument("--backend", default="h100-live")
    e.add_argument("--out", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--backend", default="h100-live")
    i.add_argument("--ptx", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--families", help="kv-export triton-families' output for the entries' manifests")
    c = sub.add_parser("check")
    c.add_argument("work")
    c.add_argument("--ptx", required=True)
    c.add_argument("--sentryward", required=True)
    c.add_argument("--jobs", type=int, default=8)
    c.add_argument("--timeout", type=int, default=900)
    c.add_argument("--memory-limit-mib", type=int, default=16384)
    c.add_argument("--replay", action="store_true", help="reuse the outputs of a previous run in WORK/outputs")
    r = sub.add_parser("rebind", help="carry stale pass/fail certificates to a rebuilt module whose entry PTX and "
                                      "posed inputs are byte-identical (no SentryWard run)")
    r.add_argument("work", help="the folder with ptx.py's output (WORK/ptx) and that of `inputs` (WORK/run) at the current tree")
    r.add_argument("--old-ptx", help="ptx.py's output at the build a certificate without entry_ptx_sha256 names")
    r.add_argument("--backend", default="h100-live")
    s = sub.add_parser("seal")
    s.add_argument("work")
    s.add_argument("--backend", default="h100-live")
    s.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "entries":
        paths = library_entries(a.backend)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "entries.txt").write_text("".join(f"{p.stem}\n" for p in paths), encoding="utf-8")
        (out / "manifests.txt").write_text("".join(f"{p}\n" for p in paths), encoding="utf-8")
        print(f"{len(paths)} library entries: {out / 'entries.txt'} (ptx.py --entries), {out / 'manifests.txt'} "
              "(kv-export triton-families)")
        return 0
    if a.cmd == "inputs":
        fams = json.loads(Path(a.families).read_text(encoding="utf-8")) if a.families else None
        plan = build_inputs(a.backend, Path(a.ptx), Path(a.out), families=fams)
        posed = sum(1 for k in plan["kernels"] if "shapes" in k)
        print(f"{len(plan['kernels'])} kernels: {posed} posed "
              f"({sum(len(k['shapes']) for k in plan['kernels'] if 'shapes' in k)} launches), "
              f"{len(plan['kernels']) - posed} unsupported")
        return 0
    if a.cmd == "rebind":
        work, path = Path(a.work), kv.ROOT / "certs" / f"{a.backend}.sentryward.json"
        m = kv.Manifest.load(kv.ROOT, deployed=deployed_report(kv.ROOT))
        certs, refused, n = rebind(m, json.loads(path.read_text(encoding="utf-8"))["certificates"], work / "run",
                                   work / "ptx", Path(a.old_ptx) if a.old_ptx else None)
        kv.write_doc(path, {"schema": kv.CERTS_SCHEMA, "certificates": certs})
        for why in refused:
            print(f"still stale: {why}")
        print(f"{path}: {n} verdict(s) rebound, {len(refused)} still stale")
        return 1 if refused else 0
    if a.cmd == "check":
        check(Path(a.work), Path(a.ptx), Path(a.sentryward), a.jobs, a.timeout, a.memory_limit_mib, a.replay)
        return 0
    return seal(Path(a.work), a.backend, Path(a.out) if a.out else kv.ROOT / "certs" / f"{a.backend}.sentryward.json")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
