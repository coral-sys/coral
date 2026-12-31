#!/usr/bin/env python3
"""Lease kit helper: the one implementation of the pins, the code-object staging and the code-object check.

stage-kit.sh and preflight-check.sh both call it, so the host and the node judge code objects the same way.

  lease_kit.py pins CORAL_DIR OUT_DIR [--target PREFIX] [--kit KIT_DIR]
      Derive every pin from the coral tree at one commit into OUT_DIR:
        toolchain        the Rust channel (rust-toolchain.toml)
        target           the manifest target prefix the kit stages for (default cuda:sm_90)
        libs.sha256      "<sha256>  <file>" per vendor library the manifests pin (code-sha256 + vendor-lib lines)
        models.tsv       "<name> <hf repo> <revision>" per model in KIT_DIR/models.tsv
        models/<name>.sha256  the sha256sum -c list of each model's files
  lease_kit.py stage-code CORAL_DIR OUT_CODE_DIR --objects DIR [--objects DIR ...] [--target PREFIX] [--served FILE]
      Copy, for every manifest of the target, the object whose sha256 is its code-sha256 into OUT_CODE_DIR/<set>/.
      Objects are found by digest under any --objects pool (a base set, a delta, a single extra object).
      Refuses (exit 1) naming each manifest whose code-sha256 has no object.
      With --served FILE (the code digests that the served plans name, one SHA-256 a line) only those manifests must have
      an object. Each object is copied once a manifest, as <manifest>.hsaco (.cubin for cuda), the name the MI210 server
      reads. Every other manifest without an object is printed (ABSENT) and listed in OUT_CODE_DIR/SERVED, beside the served
      digests. Refused by name: a served digest with no object or no manifest of the target, a line that is no digest, an
      empty or missing FILE.
  lease_kit.py fetch-member PKG==VERSION MEMBER OUT SHA256
      Download PKG's manylinux x86_64 wheel from PyPI (urllib: no curl or pip needed), extract the file named MEMBER
      to OUT, and refuse (exit 1, OUT removed) unless its sha256 is SHA256.
  lease_kit.py code-check CORAL_DIR CODE_DIR [--target PREFIX]
      Exit 1, naming each manifest, when a manifest's code-sha256 has no object under CODE_DIR. Vendor-library
      manifests are judged by the pinned-library check, not here. When stage-code left CODE_DIR/SERVED, a manifest that it
      lists as absent may lack its object, but never one whose digest it lists as served.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile

DEFAULT_TARGET = "cuda:sm_90"
# Every code-object manifest dir (set = the dir holding manifests/, or the model for a model's own images):
#   coral/std/kernels/<device>/kernels/<set>/manifests/*.manifest
#   coral/std/kernels/<device>/images/manifests/*.manifest        (the model images, set `images`)
#   coral/std/kernels/<device>/images/<model>/manifests/*.manifest (set `<model>`)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_dirs(coral):
    """[(set_name, manifests dir)] for every code-object manifest dir of the tree, kernels and model images."""
    out = []

    def subdirs(d):
        return sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))) if os.path.isdir(d) else []

    kroot = os.path.join(coral, "std", "kernels")
    for device in subdirs(kroot):
        kdir = os.path.join(kroot, device, "kernels")
        out += [(kset, os.path.join(kdir, kset, "manifests")) for kset in subdirs(kdir)]
        idir = os.path.join(kroot, device, "images")
        out += [("images" if x == "manifests" else x,
                 os.path.join(idir, x) if x == "manifests" else os.path.join(idir, x, "manifests"))
                for x in subdirs(idir)]
    return [(k, d) for k, d in out if os.path.isdir(d)]


def manifests(coral, target):
    """Yield (path, set_name, fields) for every code-object manifest whose target starts with `target`."""
    for kset, mdir in manifest_dirs(coral):
        for name in sorted(os.listdir(mdir)):
            if not name.endswith(".manifest"):
                continue
            path = os.path.join(mdir, name)
            fields = {}
            with open(path, encoding="utf-8") as f:
                for line in f:
                    key, _, val = line.rstrip("\n").partition(" ")
                    fields.setdefault(key, val)
            if fields.get("target", "").startswith(target) and "code-sha256" in fields:
                yield path, kset, fields


def rel(coral, path):
    return os.path.relpath(path, coral)


def cmd_pins(a):
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    import tomllib  # here, not at the top: a node's Python may predate 3.11, and the other commands run there

    with open(os.path.join(a.coral, "rust-toolchain.toml"), "rb") as f:
        channel = tomllib.load(f)["toolchain"]["channel"]
    write(os.path.join(a.out, "toolchain"), channel + "\n")
    write(os.path.join(a.out, "target"), a.target + "\n")
    libs = {}
    for path, _, fields in manifests(a.coral, a.target):
        lib = fields.get("vendor-lib")
        if not lib:
            continue
        prev = libs.setdefault(lib, fields["code-sha256"])
        if prev != fields["code-sha256"]:
            sys.exit(f"pins: {lib} has two digests ({prev}, {fields['code-sha256']}), second at {rel(a.coral, path)}")
    write(os.path.join(a.out, "libs.sha256"), "".join(f"{d}  {lib}\n" for lib, d in sorted(libs.items())))
    rows = []
    for line in open(os.path.join(a.kit, "models.tsv"), encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, source = line.split()
        if source.startswith("ref:"):
            ref = json.load(open(os.path.join(a.coral, source[4:]), encoding="utf-8"))
            repo, rev = ref["revision"].split()
            sums = dict(ref["weights_sha256"])
            sums["model.safetensors.index.json"] = ref["weights_index_sha256"]
            body = "".join(f"{d}  {n}\n" for n, d in sorted(sums.items()))
        elif source.startswith("hf:"):
            spec, _, sums_rel = source[3:].partition(":")
            repo, _, rev = spec.partition("@")
            body = open(os.path.join(a.kit, sums_rel), encoding="utf-8").read()
        else:
            sys.exit(f"pins: models.tsv source {source!r} is neither ref: nor hf:")
        rows.append(f"{name} {repo} {rev}\n")
        write(os.path.join(a.out, "models", name + ".sha256"), body)
    write(os.path.join(a.out, "models.tsv"), "".join(rows))
    print(f"pins: toolchain {channel}, {len(libs)} vendor libs, {len(rows)} models -> {a.out}")


def index_pools(pools):
    by_digest = {}
    for pool in pools:
        if os.path.isfile(pool):
            by_digest.setdefault(sha256_file(pool), pool)
            continue
        for dirpath, _, files in os.walk(pool):
            for name in sorted(files):
                p = os.path.join(dirpath, name)
                if os.path.isfile(p):
                    by_digest.setdefault(sha256_file(p), p)
    return by_digest


def code_objects(code_dir):
    found = set()
    if os.path.isdir(code_dir):
        for dirpath, _, files in os.walk(code_dir):
            for name in files:
                found.add(sha256_file(os.path.join(dirpath, name)))
    return found


DIGEST = re.compile(r"[0-9a-f]{64}")
# In a staged code dir: the lines `served <digest>` and `absent <digest> <manifest>` of a stage made with --served.
SERVED = "SERVED"


def lines_of(path, who):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().splitlines()
    except (OSError, UnicodeDecodeError) as e:
        sys.exit(f"{who}: {path}: {e}")


def served_digests(path):
    """The code digests of a --served FILE; refuses an empty or missing file and a line that is no digest."""
    lines = lines_of(path, "stage-code: --served")
    for n, line in enumerate(lines, 1):
        if not DIGEST.fullmatch(line):
            sys.exit(f"stage-code: --served {path}:{n}: {line!r} is no SHA-256")
    if not lines:
        sys.exit(f"stage-code: --served {path} names no digest")
    return set(lines)


def staged_lists(code_dir):
    """The (served, absent) digests that stage-code --served left in `code_dir`; both empty for a stage without the option."""
    path, lists = os.path.join(code_dir, SERVED), {"served": set(), "absent": set()}
    if os.path.lexists(path):
        for n, line in enumerate(lines_of(path, "code-check"), 1):
            kind, digest = (line.split(" ") + [""])[:2]
            if kind not in lists or not DIGEST.fullmatch(digest):
                sys.exit(f"code-check: {path}:{n}: {line!r} is neither `served <digest>` nor `absent <digest> <manifest>`")
            lists[kind].add(digest)
    return lists["served"], lists["absent"]


def cmd_stage_code(a):
    served = None if a.served is None else served_digests(a.served)
    pool = index_pools(a.objects)
    missing, absent, named, placed = [], [], set(), {}
    for path, kset, fields in manifests(a.coral, a.target):
        if fields.get("vendor-lib"):
            continue
        d = fields["code-sha256"]
        named.add(d)
        src = pool.get(d)
        if src is None and served is not None and d not in served:
            absent.append((d, rel(a.coral, path)))
            continue
        if src is None:
            missing.append(f"NOCODE {rel(a.coral, path)} code-sha256 {d}")
            continue
        # The server looks for an object by its manifest's name, and two manifests may pin one object: each gets its copy.
        stem = os.path.basename(path).removesuffix(".manifest")
        name = os.path.basename(src) if served is None else stem + (".hsaco" if a.target.startswith("hip") else ".cubin")
        dest = os.path.join(a.out, kset, name)
        other = placed.get(dest)
        if other is not None and other != d:
            dest = os.path.join(a.out, kset, f"{d[:16]}-{os.path.basename(src)}")
        if dest not in placed:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copyfile(src, dest)
            placed[dest] = d
    unknown = sorted((served or set()) - named)
    for m in missing + [f"NOMANIFEST served digest {d}" for d in unknown]:
        print(m, file=sys.stderr)
    if missing:
        sys.exit(f"stage-code: {len(missing)} {'manifest(s)' if served is None else 'served manifest(s)'} have no object in "
                 "the --objects pools")
    if unknown:
        sys.exit(f"stage-code: {len(unknown)} served digest(s) are of no code-object manifest of {a.target}")
    print(f"stage-code: {len(placed)} objects -> {a.out}")
    if served is not None:
        for d, m in absent:
            print(f"ABSENT {m} code-sha256 {d}")
        print(f"stage-code: {len(served)} served digests, all with an object; {len(absent)} other manifest(s) have none")
        write(os.path.join(a.out, SERVED), "".join([f"served {d}\n" for d in sorted(served)] +
                                                   [f"absent {d} {m}\n" for d, m in absent]))


def cmd_code_check(a):
    have = code_objects(a.code)
    served, absent = staged_lists(a.code)
    have |= absent - served
    bad = [f"{rel(a.coral, p)} code-sha256 {f['code-sha256']}"
           for p, _, f in manifests(a.coral, a.target)
           if not f.get("vendor-lib") and f["code-sha256"] not in have]
    for b in bad:
        print(b)
    sys.exit(1 if bad else 0)


def fetch(url, out):
    with urllib.request.urlopen(url, timeout=120) as r, open(out, "wb") as f:
        shutil.copyfileobj(r, f)


def cmd_fetch_member(a):
    pkg, _, ver = a.spec.partition("==")
    meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/{ver}/json", timeout=60))
    wheels = [u for u in meta["urls"] if u["filename"].endswith(".whl") and "x86_64" in u["filename"]
              and "linux" in u["filename"]]
    if not wheels:
        sys.exit(f"fetch-member: {a.spec} has no linux x86_64 wheel on PyPI")
    with tempfile.TemporaryDirectory() as tmp:
        whl = os.path.join(tmp, wheels[0]["filename"])
        fetch(wheels[0]["url"], whl)
        if sha256_file(whl) != wheels[0]["digests"]["sha256"]:
            sys.exit(f"fetch-member: {whl} does not match PyPI's digest")
        with zipfile.ZipFile(whl) as z:
            names = [n for n in z.namelist() if os.path.basename(n) == a.member]
            if not names:
                sys.exit(f"fetch-member: {a.member} not in {wheels[0]['filename']}")
            with z.open(names[0]) as src, open(a.out + ".part", "wb") as dst:
                shutil.copyfileobj(src, dst)
    got = sha256_file(a.out + ".part")
    if got != a.sha256:
        os.remove(a.out + ".part")
        sys.exit(f"fetch-member: {a.member} from {a.spec} has sha256 {got}, the pin is {a.sha256}")
    os.replace(a.out + ".part", a.out)
    print(f"fetch-member: {a.out} {got}")


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pins")
    s.add_argument("coral")
    s.add_argument("out")
    s.add_argument("--kit", default=os.path.dirname(os.path.abspath(__file__)))
    s.add_argument("--target", default=DEFAULT_TARGET)
    s = sub.add_parser("stage-code")
    s.add_argument("coral")
    s.add_argument("out")
    s.add_argument("--objects", action="append", required=True)
    s.add_argument("--target", default=DEFAULT_TARGET)
    s.add_argument("--served")
    s = sub.add_parser("fetch-member")
    s.add_argument("spec")
    s.add_argument("member")
    s.add_argument("out")
    s.add_argument("sha256")
    s = sub.add_parser("code-check")
    s.add_argument("coral")
    s.add_argument("code")
    s.add_argument("--target", default=DEFAULT_TARGET)
    a = p.parse_args()
    {"pins": cmd_pins, "stage-code": cmd_stage_code, "code-check": cmd_code_check,
     "fetch-member": cmd_fetch_member}[a.cmd](a)


if __name__ == "__main__":
    main()
