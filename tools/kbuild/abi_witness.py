#!/usr/bin/env python3
"""Hardware witness for the `kernel-abi-extract` trust assumption on HIP: three independent readings of each kernel's
parameter block must agree.

The boot loader checks each kernel's manifest `param` lines against its `abi <offset> <size>` lines, which the build
wrote from the code object's AMDGPU metadata note with this repo's own msgpack reader (`family.abi_lines`). That reader
is trusted. This tool checks it against two readings that share no code with it:

- A: the manifest's `abi` lines (what boot trusts), and `family.abi_lines` over the object (the extractor reproduces
  them from the bytes the manifest's `code-sha256` names); and the kind of each parameter, a pointer or a value (a
  number, or a struct passed by value), from the manifest's `param` lines. A struct is one value here: the `PASS` line
  names it, and `struct_witness.py` holds what is inside it.
- B: LLVM's own decode of the same note (`llvm-readobj --notes` from the ROCm install), parsed as text here: the
  kernel's explicit `.args` (`.offset`, `.size`, `.value_kind`; the `hidden_*` arguments the runtime appends are not the
  caller's) and its `.kernarg_segment_size`.
- C: the kernel descriptor the hardware loads (`<symbol>.kd`, 64 bytes; `kernarg_size` is the u32 at byte 8), read
  from the ELF symbol table by a reader written here, not the note.

An object passes when A's lines and kinds equal B's explicit arguments, B's `.kernarg_segment_size` equals C's
`kernarg_size`, and C covers the end of the last explicit argument. With `--controls`, every object also runs its
planted controls, each of which must be refused for its own reason: LLVM's reading with the first explicit argument's
`.size` changed (`NOTE_MISMATCH`); LLVM's reading with the first pointer read as a value, and with the first value read
as a pointer (`KIND_MISMATCH`; an object without an argument of that kind has no such control); and a copy of the
object with the descriptor's `kernarg_size` lowered below the arguments' end (`KD_KERNARG`). A control that passes
voids the run.

Input: `--pairs FILE`, one `<manifest> <object>` per line, or `--manifests DIR --objects DIR` (each repeatable): every
manifest with `abi` lines paired with the object whose SHA-256 is its `code-sha256`. A manifest with none is listed as
`MISSING`. It fails the run when a served plan names it: `--served DIR` (repeatable) is a directory of the plans'
receipt keys (`*.key`, one per contract; its `launches` name each code object by the same digest), and a key's code
object that no manifest names fails the run too (`UNNAMED`: the keys are of other manifests). Without `--served` every
manifest counts as served. Output: one `PASS`/`FAIL` line per object, one `CONTROL` line per control, then the run
the `witness:` lines (`witness: control <control>:<entry> REFUSED` per planted control, `witness: result ...`) and a summary;
exit 0 only when every object passes, every control is refused and no served manifest is without its object.

Stdlib only (plus this directory's family.py).
"""
import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family import BUNDLE_MAGIC, FamilyError, abi_lines, unbundle  # noqa: E402

KD_KERNARG_AT = 8
KD_SIZE = 64

# The two kinds compared. A manifest's word for each parameter, and LLVM's `.value_kind`; any other word is refused.
POINTER, VALUE = "pointer", "value"
POINTER_WORDS = {"ptr", "null", "buf", "opt", "peer", "peer_opt", "alias", "alias_opt"}
VALUE_WORDS = {"i32", "i64", "u32", "u64", "f32", "bool", "given32", "given_int"}
STRUCT_WORD = re.compile(r"b[1-9][0-9]*")  # `b<bytes>`: a struct passed by value
NOTE_KINDS = {"global_buffer": POINTER, "by_value": VALUE}

# A receipt key's launches that call a vendor library, not a code object of a manifest here.
LIBRARY_LAUNCHES = {"coral.simt/blaslt", "coral.simt/coll-code"}


class Refused(Exception):
    """One reading disagrees, with the reason code first."""

    def __init__(self, code: str, msg: str):
        super().__init__(f"{code}: {msg}")
        self.code = code


# --- A: the manifest -----------------------------------------------------------------------------------------------


def manifest_abi(text: str) -> tuple[str, str, list[tuple[int, int]]]:
    """The manifest's symbol, code-sha256 and `abi` lines as (offset, size)."""
    symbol = sha = None
    abi = []
    for line in text.splitlines():
        w = line.split()
        if len(w) == 2 and w[0] == "symbol":
            symbol = w[1]
        elif len(w) == 2 and w[0] == "code-sha256":
            sha = w[1]
        elif len(w) == 3 and w[0] == "abi":
            abi.append((int(w[1]), int(w[2])))
    if symbol is None or sha is None or not abi:
        raise Refused("MANIFEST", "no symbol, code-sha256 or abi lines")
    return symbol, sha, abi


def manifest_params(text: str) -> list[list[str]]:
    """Each parameter's words, its name first, in order: from the manifest's `param <name> <word> ..` lines, or from its
    `family param <name> <word> ..` lines (a family binder's copy)."""
    lines = [line.split() for line in text.splitlines()]
    plain = [w[1:] for w in lines if w[:1] == ["param"]]
    family = [w[2:] for w in lines if w[:2] == ["family", "param"]]
    if bool(plain) == bool(family):
        raise Refused("MANIFEST", f"{len(plain)} param lines and {len(family)} family param lines, not one of the two")
    return plain or family


def manifest_structs(text: str) -> list[str]:
    """The names of the parameters that are structs passed by value."""
    return [w[0] for w in manifest_params(text) if len(w) > 1 and STRUCT_WORD.fullmatch(w[1])]


def manifest_kinds(text: str) -> list[str]:
    """Each parameter's kind (`POINTER` or `VALUE`), in order."""
    out = []
    for w in manifest_params(text):
        word = w[1] if len(w) > 1 else ""
        if word in POINTER_WORDS:
            out.append(POINTER)
        elif word in VALUE_WORDS or STRUCT_WORD.fullmatch(word):
            out.append(VALUE)
        else:
            raise Refused("MANIFEST", f"param {' '.join(w)!r}: neither a pointer nor a value")
    return out


def manifest_args(text: str) -> tuple[str, str, list[tuple[int, int, str]]]:
    """The manifest's symbol, code-sha256 and parameters as (offset, size, kind): one `abi` line per parameter."""
    symbol, sha, abi = manifest_abi(text)
    kinds = manifest_kinds(text)
    if len(kinds) != len(abi):
        raise Refused("MANIFEST", f"{len(kinds)} parameters but {len(abi)} abi lines")
    return symbol, sha, [(o, s, k) for (o, s), k in zip(abi, kinds)]


# --- B: LLVM's note decode, as text --------------------------------------------------------------------------------

KEY = re.compile(r"^(\.?[A-Za-z_][\w.]*):(\s|$)")


def _scalar(s: str):
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    return int(s) if re.fullmatch(r"-?[0-9]+", s) else s


def _node(toks: list, i: int, ind: int):
    """The YAML block at `toks[i]` (indent `ind`): a sequence of `- ` items or a mapping, block style only."""
    if toks[i][1] == "-" or toks[i][1].startswith("- "):
        out = []
        while i < len(toks) and toks[i][0] == ind and (toks[i][1] == "-" or toks[i][1].startswith("- ")):
            rest = toks[i][1][1:].strip()
            if not rest:
                v, i = _node(toks, i + 1, toks[i + 1][0])
            elif KEY.match(rest):
                toks[i] = [ind + 2, rest]
                v, i = _node(toks, i, ind + 2)
            else:
                v, i = _scalar(rest), i + 1
            out.append(v)
        return out, i
    out = {}
    while i < len(toks) and toks[i][0] == ind and not toks[i][1].startswith("- "):
        m = KEY.match(toks[i][1])
        if not m:
            raise Refused("NOTES", f"not a YAML key line: {toks[i][1]!r}")
        key, rest = m.group(1), toks[i][1][m.end():].strip()
        if rest:
            out[key], i = _scalar(rest), i + 1
        elif i + 1 < len(toks) and (toks[i + 1][0] > ind or (toks[i + 1][0] == ind and toks[i + 1][1][:2] == "- ")):
            out[key], i = _node(toks, i + 1, toks[i + 1][0])
        else:
            out[key], i = None, i + 1
    return out, i


def notes_metadata(text: str) -> dict:
    """The AMDGPU metadata map in `llvm-readobj --notes` output: the YAML block from its `amdhsa.kernels:` line, at
    that line's indent, until a line indented less or the document end (`...`)."""
    lines = text.splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "amdhsa.kernels:"]
    if len(starts) != 1:
        raise Refused("NOTES", f"{len(starts)} amdhsa.kernels blocks in the note dump, not one")
    base = len(lines[starts[0]]) - len(lines[starts[0]].lstrip(" "))
    toks = []
    for line in lines[starts[0]:]:
        s = line.strip()
        if s in ("...", "---") or (s and len(line) - len(line.lstrip(" ")) < base):
            break
        if s and not s.startswith("#"):
            toks.append([len(line) - len(line.lstrip(" ")), s])
    meta, _ = _node(toks, 0, base)
    return meta


def notes_args(text: str, symbol: str) -> tuple[list[tuple[int, int, str]], int]:
    """Kernel `symbol`'s explicit arguments (offset, size, kind) and `.kernarg_segment_size`, from LLVM's note dump."""
    kernels = notes_metadata(text).get("amdhsa.kernels") or []
    ks = [k for k in kernels if isinstance(k, dict) and k.get(".name") == symbol]
    if len(ks) != 1:
        raise Refused("NOTES", f"{len(ks)} kernels named {symbol} in the note dump, not one")
    args, out = ks[0].get(".args") or [], []
    for n, a in enumerate(args):
        kind, off, size = a.get(".value_kind"), a.get(".offset"), a.get(".size")
        if not isinstance(kind, str) or type(off) is not int or type(size) is not int:
            raise Refused("NOTES", f"{symbol}: .args[{n}] lacks .value_kind, .offset or .size")
        if kind.startswith("hidden_"):
            continue
        if kind not in NOTE_KINDS:
            raise Refused("NOTES", f"{symbol}: .args[{n}] has .value_kind {kind}, neither a pointer nor a value")
        out.append((off, size, NOTE_KINDS[kind]))
    seg = ks[0].get(".kernarg_segment_size")
    if type(seg) is not int:
        raise Refused("NOTES", f"{symbol}: no .kernarg_segment_size")
    return out, seg


# --- C: the kernel descriptor, from the ELF symbol table -----------------------------------------------------------


def kd_kernarg_size(obj: bytes, symbol: str) -> tuple[int, int]:
    """`kernarg_size` of `<symbol>.kd` and its file offset: a 64-bit little-endian ELF's `.symtab` entry, located
    through its section's address and file offset. Written here, apart from family.py's ELF reader."""
    if obj[:4] != b"\x7fELF" or obj[4] != 2 or obj[5] != 1:
        raise Refused("ELF", "not a 64-bit little-endian ELF")
    shoff, = struct.unpack_from("<Q", obj, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", obj, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", obj, shoff + i * shentsize) for i in range(shnum)]
    want = (symbol + ".kd").encode()
    found = []
    for s in secs:
        if s[1] != 2:  # SHT_SYMTAB
            continue
        strtab = secs[s[6]]
        names = obj[strtab[4]:strtab[4] + strtab[5]]
        for j in range(s[5] // 24):
            name, _info, _other, shndx, value, size = struct.unpack_from("<IBBHQQ", obj, s[4] + j * 24)
            end = names.find(b"\0", name)
            if names[name:end] == want:
                found.append((shndx, value, size))
    if len(found) != 1:
        raise Refused("KD", f"{len(found)} symbols {want.decode()}, not one")
    shndx, value, size = found[0]
    if size != KD_SIZE or shndx >= len(secs):
        raise Refused("KD", f"{want.decode()}: size {size}, section {shndx}")
    sec = secs[shndx]
    at = sec[4] + (value - sec[3])
    if sec[1] == 8 or not (sec[4] <= at and at + KD_SIZE <= sec[4] + sec[5]):  # SHT_NOBITS has no bytes
        raise Refused("KD", f"{want.decode()} lies outside its section")
    return struct.unpack_from("<I", obj, at + KD_KERNARG_AT)[0], at + KD_KERNARG_AT


# --- the comparison ------------------------------------------------------------------------------------------------


def compare(symbol: str, a: list, b: list, seg: int, kd: int) -> None:
    """A against B (explicit args `b`, `.kernarg_segment_size` `seg`) and C (descriptor `kernarg_size` `kd`); refused,
    by reason code, at the first disagreement."""
    places_a, places_b = [x[:2] for x in a], [x[:2] for x in b]
    if places_a != places_b:
        raise Refused("NOTE_MISMATCH", f"{symbol}: manifest abi {places_a} != LLVM's explicit args {places_b}")
    for n, ((at, _, ours), (_, _, theirs)) in enumerate(zip(a, b)):
        if ours != theirs:
            raise Refused("KIND_MISMATCH", f"{symbol}: argument {n} at offset {at} is a {ours} in the manifest, a "
                          f"{theirs} in the object")
    end = a[-1][0] + a[-1][1]
    if kd < end or kd != seg:
        raise Refused("KD_KERNARG", f"{symbol}: descriptor kernarg_size {kd}, note {seg}, arguments end at {end}")


def plant_note(b: list) -> list:
    """LLVM's explicit arguments with the first one's `.size` raised by 4: a note that disagrees with the manifest."""
    return [(b[0][0], b[0][1] + 4, b[0][2])] + b[1:]


def plant_kind(b: list, kind: str) -> list:
    """LLVM's explicit arguments with the first one of `kind` read as the other kind."""
    n = next(n for n, x in enumerate(b) if x[2] == kind)
    return b[:n] + [(b[n][0], b[n][1], VALUE if kind == POINTER else POINTER)] + b[n + 1:]


def plant_kd(obj: bytes, symbol: str, a: list) -> bytes:
    """A copy of `obj` whose descriptor `kernarg_size` is 4 bytes short of the explicit arguments' end."""
    _, at = kd_kernarg_size(obj, symbol)
    end = a[-1][0] + a[-1][1]
    return obj[:at] + struct.pack("<I", end - 4) + obj[at + 4:]


def low_kd(obj: bytes, symbol: str, a: list) -> int:
    """The descriptor `kernarg_size` C reads from the planted copy ([`plant_kd`])."""
    return kd_kernarg_size(plant_kd(obj, symbol, a), symbol)[0]


def readobj_notes(readobj: str, obj: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".co") as f:
        f.write(obj)
        f.flush()
        r = subprocess.run([readobj, "--notes", f.name], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise Refused("READOBJ", f"{readobj} --notes rc {r.returncode}: {r.stderr.strip()[:200]}")
    return r.stdout


def witness(manifest: Path, objpath: Path, readobj: str, controls: bool) -> list[str]:
    """The result lines of one object (and its controls); the first word of each is PASS, FAIL, CONTROL or VOID."""
    entry = manifest.stem
    try:
        text = manifest.read_text()
        symbol, sha, a = manifest_args(text)
        raw = objpath.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise Refused("SHA", f"{objpath.name} is not the object the manifest's code-sha256 names")
        if [f"abi {o} {s}" for o, s, _ in a] != abi_lines(raw, symbol, str(objpath)):
            raise Refused("EXTRACT", "family.abi_lines over the object does not reproduce the manifest's abi lines")
        obj = unbundle(raw, str(objpath)) if raw.startswith(BUNDLE_MAGIC) else raw
        b, seg = notes_args(readobj_notes(readobj, obj), symbol)
        kd, _ = kd_kernarg_size(obj, symbol)
        compare(symbol, a, b, seg, kd)
    except (Refused, FamilyError, OSError, struct.error) as e:
        return [f"FAIL {entry}: {e}"]
    structs = "".join(f"; struct {name} read as one value, struct_witness.py opens it" for name in manifest_structs(text))
    out = [f"PASS {entry}: {len(a)} args, kernarg_size {kd}{structs}"]
    if controls:
        planted = [
            ("note", "NOTE_MISMATCH", lambda: compare(symbol, a, plant_note(b), seg, kd)),
        ]
        planted += [(f"kind-{k}", "KIND_MISMATCH", lambda k=k: compare(symbol, a, plant_kind(b, k), seg, kd))
                    for k in (POINTER, VALUE) if any(x[2] == k for x in b)]
        planted.append(("kd", "KD_KERNARG", lambda: compare(symbol, a, b, seg, low_kd(obj, symbol, a))))
        out += run_controls(entry, planted)
    return out


def run_controls(entry: str, planted: list) -> list[str]:
    """Each planted control's line: CONTROL when refused for its own reason code, else VOID (the run is void)."""
    out = []
    for name, code, run in planted:
        try:
            run()
            out.append(f"VOID {entry}: control {name} passed")
        except Refused as e:
            word = "CONTROL" if e.code == code else "VOID"
            out.append(f"{word} {entry}: control {name} refused ({e.code}; want {code})")
    return out


def match_objects(manifest_dirs: list, object_dirs: list) -> list:
    """Every manifest with `abi` lines under `manifest_dirs`, as (manifest, code-sha256, object): the object under
    `object_dirs` with that SHA-256, or None."""
    objects = {}
    for d in object_dirs:
        for f in sorted(Path(d).rglob("*")):
            if f.is_file():
                objects.setdefault(hashlib.sha256(f.read_bytes()).hexdigest(), f)
    out = []
    for d in manifest_dirs:
        for m in sorted(Path(d).rglob("*.manifest")):
            lines = m.read_text().splitlines()
            if any(line.startswith("abi ") for line in lines):
                sha = next((line.split()[1] for line in lines if line.startswith("code-sha256 ")), None)
                out.append((m, sha, objects.get(sha)))
    return out


def pairs_by_sha(manifest_dirs: list, object_dirs: list) -> tuple[list, list]:
    """[`match_objects`] as the (manifest, object) pairs, and the entries with no object."""
    found = match_objects(manifest_dirs, object_dirs)
    return [(m, o) for m, _, o in found if o], [m.stem for m, _, o in found if not o]


def served_code(key_dirs: list) -> set[str]:
    """The SHA-256 of every code object that a served plan launches, from the plans' receipt keys (`*.key`, JSON). A
    directory that is missing, holds no key or launches no code object is refused, and so is a key that cannot be read
    or names no launch: each would make manifests unserved without saying so."""
    out = set()
    for d in key_dirs:
        keys = sorted(Path(d).glob("*.key"))
        if not keys:
            raise Refused("SERVED", f"{Path(d).name} is missing or holds no receipt key")
        code = set()
        for k in keys:
            try:
                launches = [(x["how"]["kind"], x["code"]) for x in json.loads(k.read_text())["launches"]]
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise Refused("SERVED", f"{k.name} is no receipt key: {type(e).__name__} {e}") from e
            if not launches:
                raise Refused("SERVED", f"{k.name} names no launch")
            code |= {sha for kind, sha in launches if kind not in LIBRARY_LAUNCHES}
        if not code:
            raise Refused("SERVED", f"the keys of {Path(d).name} launch no code object")
        out |= code
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=Path, help="file of '<manifest> <object>' lines")
    ap.add_argument("--manifests", action="append", default=[], help="a directory of manifests (with --objects)")
    ap.add_argument("--objects", action="append", default=[], help="a directory of code objects, matched by SHA-256")
    ap.add_argument("--readobj", required=True, help="the ROCm install's llvm-readobj")
    ap.add_argument("--served", action="append", default=[], help="a directory of the served plans' receipt keys; "
                    "without it every manifest counts as served")
    ap.add_argument("--controls", action="store_true", help="run the planted controls per object")
    args = ap.parse_args(argv)
    if args.served and not args.manifests:
        ap.error("--served goes with --manifests")
    pairs, lines, missing, unserved = [], [], [], []
    if args.pairs:
        for row in args.pairs.read_text().splitlines():
            if row.strip() and not row.startswith("#"):
                m, o = row.split()
                pairs.append((Path(m), Path(o)))
    if args.manifests:
        found = match_objects(args.manifests, args.objects)
        pairs += [(m, o) for m, _, o in found if o]
        try:
            served = served_code(args.served) if args.served else {sha for _, sha, _ in found}
        except Refused as e:
            print(f"abi_witness: {e}")
            return 1
        missing = [(m.stem, sha in served) for m, sha, o in found if not o]
        unserved = sorted({entry for entry, is_served in missing if not is_served})
        lines += [f"MISSING {entry}: no object with its code-sha256, {'served' if s else 'not served'}"
                  for entry, s in missing]
        lines += [f"UNNAMED {sha}: a served plan launches it, no manifest names it"
                  for sha in sorted(served - {sha for _, sha, _ in found})]
    for m, o in pairs:
        lines += witness(m, o, args.readobj, args.controls)
    for line in lines:
        print(line)
    first = [line.split()[0] for line in lines]
    passed, objects = first.count("PASS"), first.count("PASS") + first.count("FAIL")
    # The `witness:` lines: one per planted control, REFUSED when refused for its own reason, NOT-REFUSED otherwise,
    # then the result.
    for line in lines:
        w = line.split()
        if w[0] in ("CONTROL", "VOID") and len(w) >= 4 and w[2] == "control":
            print(f"witness: control {w[3]}:{w[1].rstrip(':')} {'REFUSED' if w[0] == 'CONTROL' else 'NOT-REFUSED'}")
    if unserved:
        print(f"witness: result no object and not served: {' '.join(unserved)}")
    gone = sum(is_served for _, is_served in missing)
    count = f"{len(missing)} manifests with no object, {gone} of them served"
    print(f"witness: result {passed}/{objects} objects PASS, {count}")
    print(f"abi_witness: {passed}/{objects} objects PASS, {first.count('CONTROL')} controls refused, "
          f"{first.count('VOID')} void, {first.count('UNNAMED')} unnamed, {count}")
    return 0 if passed == objects and objects and not gone and not {"VOID", "UNNAMED"} & set(first) else 1


if __name__ == "__main__":
    sys.exit(main())
