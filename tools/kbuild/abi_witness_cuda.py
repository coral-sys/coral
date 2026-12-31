#!/usr/bin/env python3
"""Hardware witness for the `kernel-abi-extract` trust assumption on CUDA: three independent readings of each cubin entry's
parameter block must agree (the CUDA half of `abi_witness.py`, which reads AMDGPU notes).

The boot loader checks each kernel's manifest `param` lines against its `abi <offset> <size>` lines, which the build
wrote from the cubin's `.nv.info.<entry>` EIATTR_KPARAM_INFO records with this repo's own reader (`family.abi_lines`).
That reader is trusted. This tool checks it against two readings that share no code with it:

- A: the manifest's `abi` lines (what boot trusts), and `family.abi_lines` over the cubin (the extractor reproduces
  them from the bytes the manifest's `code-sha256` names).
- B: NVIDIA's own decode of the same records (`cuobjdump -elf` from the CUDA toolkit), parsed as text here: each
  EIATTR_KPARAM_INFO record's `Offset` and `Size` under `.nv.info.<entry>`, sorted by offset.
- C: the size of the entry's parameter constant bank section (`.nv.constant0.<entry>`) in the ELF section headers,
  read by a reader written here, minus the parameter base of the cubin's architecture (`PARAM_BASE`): the bank must
  cover the end of the last parameter, with less than 8 bytes of padding.

An entry passes when A's lines equal B's records and C covers them. With `--controls`, every entry also runs two
planted controls, each of which must be refused for its own reason: NVIDIA's reading with the first parameter's size
raised by 4 (`NOTE_MISMATCH`), and a copy of the cubin whose bank section is 8 bytes short of the parameters' end
(`CBANK_SIZE`). A control that passes voids the run.

Input and output as `abi_witness.py` (`--pairs`, or `--manifests DIR --objects DIR`); `--cuobjdump` names the CUDA
toolkit's cuobjdump. One `PASS`/`FAIL` line per entry, one `CONTROL` line per control, the `witness:` lines
(`witness: control <control>:<entry> REFUSED`, `witness: result ...`) and a summary; exit 0 only when every entry
passes, every control is refused and no manifest is without its cubin (`MISSING`: an entry nobody checked). Stdlib only (plus this directory's family.py and abi_witness.py).
"""
import argparse
import hashlib
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abi_witness import Refused, manifest_abi, pairs_by_sha, run_controls  # noqa: E402
from family import FamilyError, abi_lines  # noqa: E402

# Where the kernel parameters start in constant bank 0, by SM generation (Volta to Ada: 0x160; Hopper and later:
# 0x210), read from the cubin's e_flags SM number.
PARAM_BASE_SM90 = 0x210
PARAM_BASE_OLDER = 0x160
SHT_PROGBITS = 1

# --- B: cuobjdump's decode, as text ---------------------------------------------------------------------------------

KPARAM = re.compile(r"Offset\s*:\s*(0x[0-9a-fA-F]+)\s+Size\s*:\s*(0x[0-9a-fA-F]+)")


def cuobjdump_params(text: str, symbol: str) -> list[tuple[int, int]]:
    """Entry `symbol`'s EIATTR_KPARAM_INFO (offset, size) records in `cuobjdump -elf` output, sorted by offset."""
    lines = text.splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == f".nv.info.{symbol}"]
    if len(starts) != 1:
        raise Refused("CUOBJDUMP", f"{len(starts)} .nv.info.{symbol} sections in the dump, not one")
    out, attr = [], None
    for line in lines[starts[0] + 1:]:
        if line.startswith("."):  # the next section
            break
        s = line.strip()
        if s.startswith("Attribute:"):
            attr = s.split(":", 1)[1].strip()
        elif s.startswith("Value:") and attr == "EIATTR_KPARAM_INFO":
            m = KPARAM.search(s)
            if not m:
                raise Refused("CUOBJDUMP", f"{symbol}: an EIATTR_KPARAM_INFO value without Offset and Size: {s!r}")
            out.append((int(m.group(1), 16), int(m.group(2), 16)))
    if not out:
        raise Refused("CUOBJDUMP", f"{symbol}: no EIATTR_KPARAM_INFO records")
    return sorted(out)


# --- C: the parameter bank section, from the ELF section headers -----------------------------------------------------


def _sections(obj: bytes) -> tuple[list, bytes]:
    if obj[:4] != b"\x7fELF" or obj[4] != 2 or obj[5] != 1:
        raise Refused("ELF", "not a 64-bit little-endian ELF")
    shoff, = struct.unpack_from("<Q", obj, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", obj, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", obj, shoff + i * shentsize) for i in range(shnum)]
    strtab = secs[shstrndx]
    return secs, obj[strtab[4]:strtab[4] + strtab[5]]


def param_base(obj: bytes) -> int:
    """The parameter base for the cubin's SM: e_flags keeps the SM number in its low byte (CUDA ELF ABI 7) or in bits
    8-15 (ABI 8)."""
    flags, = struct.unpack_from("<I", obj, 0x30)
    abi = obj[8]
    sm = (flags >> 8) & 0xFF if abi >= 8 else flags & 0xFF
    if not 50 <= sm < 200:
        raise Refused("ELF", f"e_flags {flags:#x} (ABI {abi}) names no SM")
    return PARAM_BASE_SM90 if sm >= 90 else PARAM_BASE_OLDER


def bank_section(obj: bytes, symbol: str) -> tuple[int, int]:
    """The size of `.nv.constant0.<symbol>` and the file offset of its section header's sh_size field."""
    secs, names = _sections(obj)
    want = f".nv.constant0.{symbol}".encode()
    shoff, = struct.unpack_from("<Q", obj, 0x28)
    shentsize, = struct.unpack_from("<H", obj, 0x3A)
    found = []
    for i, s in enumerate(secs):
        end = names.find(b"\0", s[0])
        if names[s[0]:end] == want:
            found.append((i, s))
    if len(found) != 1:
        raise Refused("CBANK", f"{len(found)} sections {want.decode()}, not one")
    i, s = found[0]
    if s[1] != SHT_PROGBITS:
        raise Refused("CBANK", f"{want.decode()} has section type {s[1]}, not PROGBITS")
    return s[5], shoff + i * shentsize + 32  # sh_size sits after sh_name, sh_type, sh_flags, sh_addr, sh_offset


# --- the comparison ------------------------------------------------------------------------------------------------


def compare(symbol: str, a: list, b: list, bank: int) -> None:
    """A against B (`b`) and C (`bank`, the parameter bytes of the bank section); refused at the first disagreement."""
    if a != b:
        raise Refused("NOTE_MISMATCH", f"{symbol}: manifest abi {a} != cuobjdump's EIATTR_KPARAM_INFO {b}")
    end = a[-1][0] + a[-1][1]
    if not end <= bank < end + 8:
        raise Refused("CBANK_SIZE", f"{symbol}: parameter bank holds {bank} bytes, the parameters end at {end}")


def plant_note(b: list) -> list:
    """cuobjdump's records with the first one's size raised by 4: a reading that disagrees with the manifest."""
    return [(b[0][0], b[0][1] + 4)] + b[1:]


def plant_bank(obj: bytes, symbol: str, a: list) -> bytes:
    """A copy of `obj` whose bank section is 8 bytes short of the parameters' end."""
    _, at = bank_section(obj, symbol)
    end = a[-1][0] + a[-1][1]
    return obj[:at] + struct.pack("<Q", param_base(obj) + end - 8) + obj[at + 8:]


def bank_bytes(obj: bytes, symbol: str) -> int:
    size, _ = bank_section(obj, symbol)
    return size - param_base(obj)


def cuobjdump_elf(cuobjdump: str, obj: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(obj)
        f.flush()
        r = subprocess.run([cuobjdump, "-elf", f.name], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise Refused("CUOBJDUMP", f"{cuobjdump} -elf rc {r.returncode}: {r.stderr.strip()[:200]}")
    return r.stdout


def witness(manifest: Path, objpath: Path, cuobjdump: str, controls: bool) -> list[str]:
    """The result lines of one entry (and its controls); the first word of each is PASS, FAIL, CONTROL or VOID."""
    entry = manifest.stem
    try:
        symbol, sha, a = manifest_abi(manifest.read_text())
        obj = objpath.read_bytes()
        if hashlib.sha256(obj).hexdigest() != sha:
            raise Refused("SHA", f"{objpath.name} is not the object the manifest's code-sha256 names")
        if [f"abi {o} {s}" for o, s in a] != abi_lines(obj, symbol, str(objpath)):
            raise Refused("EXTRACT", "family.abi_lines over the cubin does not reproduce the manifest's abi lines")
        b = cuobjdump_params(cuobjdump_elf(cuobjdump, obj), symbol)
        bank = bank_bytes(obj, symbol)
        compare(symbol, a, b, bank)
    except (Refused, FamilyError, OSError, struct.error) as e:
        return [f"FAIL {entry}: {e}"]
    out = [f"PASS {entry}: {len(a)} params, bank {bank} bytes"]
    if controls:
        planted = [
            ("note", "NOTE_MISMATCH", lambda: compare(symbol, a, plant_note(b), bank)),
            ("cbank", "CBANK_SIZE", lambda: compare(symbol, a, b, bank_bytes(plant_bank(obj, symbol, a), symbol))),
        ]
        out += run_controls(entry, planted)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=Path, help="file of '<manifest> <object>' lines")
    ap.add_argument("--manifests", action="append", default=[], help="a directory of manifests (with --objects)")
    ap.add_argument("--objects", action="append", default=[], help="a directory of cubins, matched by SHA-256")
    ap.add_argument("--cuobjdump", required=True, help="the CUDA toolkit's cuobjdump")
    ap.add_argument("--controls", action="store_true", help="run both planted controls per entry")
    args = ap.parse_args(argv)
    pairs, missing = [], []
    if args.pairs:
        for row in args.pairs.read_text().splitlines():
            if row.strip() and not row.startswith("#"):
                m, o = row.split()
                pairs.append((Path(m), Path(o)))
    if args.manifests:
        p, missing = pairs_by_sha(args.manifests, args.objects)
        pairs += p
    lines = [f"MISSING {e}: no object with its code-sha256" for e in missing]
    for m, o in pairs:
        lines += witness(m, o, args.cuobjdump, args.controls)
    for line in lines:
        print(line)
    first = [line.split()[0] for line in lines]
    passed, entries = first.count("PASS"), first.count("PASS") + first.count("FAIL")
    # The `witness:` lines: one per planted control, REFUSED when refused for its own reason, NOT-REFUSED otherwise,
    # then the result.
    for line in lines:
        w = line.split()
        if w[0] in ("CONTROL", "VOID") and len(w) >= 4 and w[2] == "control":
            print(f"witness: control {w[3]}:{w[1].rstrip(':')} {'REFUSED' if w[0] == 'CONTROL' else 'NOT-REFUSED'}")
    print(f"witness: result {passed}/{entries} entries PASS, {len(missing)} manifests with no cubin")
    print(f"abi_witness_cuda: {passed}/{entries} entries PASS, {first.count('CONTROL')} controls refused, "
          f"{first.count('VOID')} void, {len(missing)} manifests with no cubin")
    return 0 if passed == entries and "VOID" not in first and entries and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
