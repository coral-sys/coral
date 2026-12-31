#!/usr/bin/env python3
"""Build the PTX SentryWard reads, from the very build that produces each pinned code object.

  python3 -I ptx.py OUT --kernels DIR [--kernels DIR ...] [--triton VERSION=PYTHON ...] [--entries FILE]
                    [--docker docker]

For every spec under each DIR/specs it rebuilds the code object the way tools/kbuild/cuda_rebuild.py does and keeps
the PTX that build assembled; the code object's SHA-256 must equal its manifest's `code-sha256`
(DIR/manifests/<name>.manifest), and only then is the PTX written, as OUT/<name>.ptx. That PTX is what ptxas turned
into the pinned bytes, so a verdict on it is a verdict on them (ptxas is trusted, like every compiler). OUT/ptx.json
records, per name, the PTX and code object digests and the compiler, or the refusal.

- nvcc model images (`"image"`, `"compiler": "nvcc"`, such as std/kernels/h100/images) and nvcc entries
  (`"entry"`, `"compiler": "nvcc"`): the nvcc steps of `cuda_rebuild.build_nvcc` (the pinned nvcc image, the spec's
  flags, the fixed module id) with `-keep`, so the device compiler's PTX is kept beside the cubin.
- Triton entries (`"compiler": "triton"`): `cuda_rebuild.build_triton` in the interpreter `--triton VERSION=PYTHON`
  names, whose install must be the pinned wheel's (`cuda_rebuild.triton_files` against toolchains.json, as
  cuda_rebuild.py checks); the one `triton.compile` writes the cubin and the PTX its bundled ptxas assembled it from.

`--entries FILE` (one name a line) limits the entries (not the images) to those named: the pipeline's `entries`
step lists the ones the backend's declarations pose. Run on a build host with Docker, the pinned nvcc image and the
pinned Triton wheels (never on the orchestration host).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KBUILD = HERE.parents[2] / "kbuild"
sys.path.insert(0, str(KBUILD))
import cuda_rebuild as cr  # noqa: E402

PTX_SCHEMA = "coral-sentryward-ptx/1"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# One PTX entry's own text: the module header and every top-level item its body reaches. A model image compiles every
# kernel of its .cu file into one module, so one kernel's edit changes the whole cubin's digest; the entry's own PTX
# changes only when that kernel (or a function or variable it uses) does. SentryWard reads the entry and what it
# reaches, so a verdict on an entry holds for any module whose entry_ptx is byte-identical.
HEADER = re.compile(r"\.(version|target|address_size)\b")
ITEM_NAME = re.compile(r"\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z_$%][\w$]*)|([A-Za-z_$%][\w$]*)\s*(?:\[[^\]]*\]\s*)*$")
IDENT = re.compile(r"[A-Za-z_$%][\w$]*")


def ptx_items(ptx: str) -> list[str]:
    """The top-level items of a PTX module, comments dropped and whitespace runs collapsed: header directives, and each
    declaration or definition (a function ends at its body's closing brace, anything else at its `;`)."""
    text = re.sub(r"/\*.*?\*/", " ", re.sub(r"//[^\n]*", "", ptx), flags=re.S)
    items, cur, depth = [], [], 0
    for line in text.splitlines():
        if depth == 0 and not "".join(cur).strip() and HEADER.match(line.strip()):
            items.append(" ".join(line.split()))
            continue
        for ch in line + "\n":
            cur.append(ch)
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            if depth != 0 or ch not in ";}":
                continue  # an item ends only at depth 0 on `;` or `}`: join its text only there (linear time)
            body = "".join(cur)
            if ch == ";" or (re.search(r"\.(entry|func)\b", body) and not re.search(r"=\s*\{", body)):
                if body.strip():
                    items.append(" ".join(body.split()))
                cur = []
    if "".join(cur).strip():
        raise ValueError(f"PTX ends inside an item: {''.join(cur).strip()[:80]!r}")
    return items


def item_name(item: str) -> str | None:
    """The name an item defines or declares (a function's, or a variable's before its initializer); None for a header
    directive."""
    if HEADER.match(item):
        return None
    m = ITEM_NAME.search(item.split("(")[0] if ".entry" not in item and ".func" not in item else item)
    if m and m.group(1):
        return m.group(1)
    head = item.split("=")[0].rstrip("; ")
    m = ITEM_NAME.search(head)
    return m.group(2) if m else None


def entry_ptx(ptx: str, symbol: str) -> str:
    """`symbol`'s own PTX: the header directives, then in module order every item the entry reaches through names its
    body uses (functions it calls, variables it addresses, transitively). Raises if the module defines no such
    entry."""
    items = ptx_items(ptx)
    names = [item_name(it) for it in items]
    roots = [i for i, it in enumerate(items) if names[i] == symbol and re.search(r"\.entry\b", it)]
    if not roots:
        raise ValueError(f"the PTX defines no entry {symbol}")
    keep, todo = set(roots), list(roots)
    while todo:
        used = set(IDENT.findall(items[todo.pop()]))
        for j, n in enumerate(names):
            if n is not None and j not in keep and n in used:
                keep.add(j)
                todo.append(j)
    return "\n".join(it for i, it in enumerate(items) if names[i] is None or i in keep) + "\n"


def entry_ptx_sha256(ptx: str, symbol: str) -> str:
    return sha(entry_ptx(ptx, symbol).encode())


def pinned_sha(kernels: Path, image: str) -> str:
    text = (kernels / "manifests" / f"{image}.manifest").read_text(encoding="utf-8")
    m = re.search(r"^code-sha256 ([0-9a-f]{64})$", text, re.M)
    if not m:
        raise ValueError(f"manifests/{image}.manifest records no code-sha256")
    return m.group(1)


def build_kept(spec: dict, kernels: Path, chain: dict, docker: str, out: Path) -> Path:
    """cuda_rebuild.build_nvcc with `-keep -keep-dir /o/keep/<name>`: the same nvcc steps (from `nvcc --dryrun`, the
    module id read from a file), which leave the device compiler's PTX in that directory. Returns that PTX file."""
    src_dir = cr.source_of(spec, kernels).resolve().parent
    root = Path(os.path.commonpath([kernels.resolve().parent, src_dir]))
    rel = kernels.resolve().relative_to(root)
    keep = out.resolve().parent / "keep" / out.stem
    keep.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.resolve().parent) as tmp:
        base = [docker, "run", "--rm", "--network", "none", "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{root}:/p:ro",
                "-v", f"{out.resolve().parent}:/o", "-v", f"{tmp}:/m:ro", "-w", f"/p/{rel}"]
        nvcc = base + ["--entrypoint", "nvcc", chain["image"]]
        v = subprocess.run(nvcc + ["--version"], capture_output=True, text=True, check=True).stdout
        if chain["release"] not in v:
            raise ValueError(f"nvcc in {chain['image']} is not {chain['release']}")
        args = [*cr.nvcc_flags(spec), "-keep", "-keep-dir", f"/o/keep/{out.stem}", "-o", f"/o/{out.name}", spec["file"]]
        dry = subprocess.run(nvcc + ["--dryrun", *args], capture_output=True, text=True, check=True)
        (Path(tmp) / "module_id").write_text(cr.module_id(spec, kernels))
        (Path(tmp) / "steps.sh").write_text(cr.nvcc_script(dry.stderr + dry.stdout, "/m/module_id"))
        r = subprocess.run(base + ["--entrypoint", "/bin/sh", chain["image"], "-e", "/m/steps.sh"], capture_output=True,
                           text=True)
        if r.returncode != 0:
            raise ValueError(f"nvcc failed: {(r.stderr or r.stdout).strip().splitlines()[-3:]}")
    ptx = sorted(keep.glob(f"{Path(spec['file']).stem}*.ptx"))
    if len(ptx) != 1:
        raise ValueError(f"nvcc -keep left {len(ptx)} PTX files for {spec['file']}: {[p.name for p in ptx]}")
    return ptx[0]


def triton_install(py: str, version: str, chains: dict) -> None:
    """Refuse an interpreter whose Triton install is not the pinned wheel's (cuda_rebuild.py's check)."""
    pin = chains.get("triton", {}).get(version, {})
    got = cr.triton_files(py)
    if got != pin.get("files"):
        raise ValueError(f"Triton {version} install files {got} are not the toolchains.json wheel's ({pin.get('wheel')})")


def keep_one(spec: dict, kernels: Path, chains: dict, pythons: dict, docker: str, out: Path) -> dict:
    """Rebuild one spec's code object into OUT and keep its PTX; the record for ptx.json. Raises on any refusal."""
    name = spec.get("image") or spec["entry"]
    src = cr.source_of(spec, kernels)
    if sha(src.read_bytes()) != spec["source_sha256"]:
        raise ValueError(f"source {src.name} digest is not the spec's")
    want = pinned_sha(kernels, name)
    obj = out / f"{name}.cubin"
    if spec["compiler"] == "triton":
        version = spec["triton"]
        if version not in pythons:
            raise ValueError(f"no interpreter for Triton {version} (--triton {version}=PYTHON)")
        triton_install(pythons[version], version, chains)
        kept = out / f"{name}.triton.ptx"
        cr.build_triton(spec, kernels, pythons[version], obj, ptx=kept)
    else:
        kept = build_kept(spec, kernels, chains["nvcc"], docker, obj)
    got = sha(obj.read_bytes())
    if got != want:
        raise ValueError(f"the rebuilt cubin is {got}, the manifest pins {want}: its PTX is not the pinned build's")
    text = kept.read_bytes()
    (out / f"{name}.ptx").write_bytes(text)
    if kept.parent == out and kept.name != f"{name}.ptx":
        kept.unlink()
    return {"ptx": f"{name}.ptx", "ptx_sha256": sha(text), "code_sha256": got, "compiler": spec["compiler"],
            "kernels": str(kernels)}


def main(argv: list[str]) -> int:
    if len(argv) < 3 or "--kernels" not in argv:
        print(__doc__, file=sys.stderr)
        return 2
    out, dirs, pythons, docker, only = Path(argv[0]), [], {}, "docker", None
    it = iter(argv[1:])
    for a in it:
        if a == "--kernels":
            dirs.append(Path(next(it)))
        elif a == "--triton":
            v, _, py = next(it).partition("=")
            pythons[v] = py
        elif a == "--docker":
            docker = next(it)
        elif a == "--entries":
            only = {ln.strip() for ln in Path(next(it)).read_text(encoding="utf-8").splitlines() if ln.strip()}
        else:
            print(f"ptx.py: unknown argument {a}", file=sys.stderr)
            return 2
    out.mkdir(parents=True, exist_ok=True)
    images, rc = {}, 0
    for kernels in dirs:
        chains = json.loads((kernels / "toolchains.json").read_text(encoding="utf-8"))
        for sp in sorted((kernels / "specs").glob("*.json")):
            spec = json.loads(sp.read_text(encoding="utf-8"))
            name = spec.get("image") or spec.get("entry")
            if not name or spec.get("compiler") not in ("nvcc", "triton") or (spec.get("image") and spec["compiler"] != "nvcc"):
                continue
            if not spec.get("image") and only is not None and name not in only:
                continue
            if name in images:
                images[name] = {"refused": f"two kernel directories have a spec named {name}"}
                rc = 1
                continue
            try:
                images[name] = keep_one(spec, kernels, chains, pythons, docker, out)
                print(f"{name}: PTX kept ({spec['compiler']}), cubin {images[name]['code_sha256']} = pinned", flush=True)
            except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as e:
                images[name] = {"refused": str(e)}
                print(f"{name}: REFUSED: {e}", file=sys.stderr, flush=True)
                rc = 1
    (out / "ptx.json").write_text(json.dumps({"schema": PTX_SCHEMA, "images": images}, indent=1, sort_keys=True) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
