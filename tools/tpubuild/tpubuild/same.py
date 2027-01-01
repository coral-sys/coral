"""`python3 -m tpubuild.same KEPT OTHER`: are two builds of the same texts the same programs? Nothing here compiles, and nothing needs JAX.

Two compiles of one text never give the same bytes: each program holds the running number of its module, and its file the checksums over it. So
the files are taken apart and all that they hold is compared. Their records (`said.py` reads them) are protocol buffers and hold the machine code, the constants and the memory plan. Two things may differ:
the module's number, the same two numbers wherever it stands, and two settings that only a compile with the dump on has.
Each pair is asked a second time with one bit of the largest record turned, which has to be told."""
import argparse
import io
import pathlib
import sys

from tpubuild import said
from tpubuild.folder import Refused, head_of, verify

#: Fields by their numbers: a module's `id`, and the debug options `xla_dump_hlo_as_text` and `xla_dump_to`.
MODULE_NUMBER, DUMP = 5, frozenset({109, 112})


def _varint(data: bytes, at: int) -> tuple[int, int]:
    number = shift = 0
    while True:
        byte = data[at]
        at += 1
        number |= (byte & 0x7F) << shift
        if byte < 0x80:
            return number, at
        shift += 7
        if shift > 63:
            raise ValueError("no varint")


def records(file: bytes) -> list[bytes]:
    """All records (`said` says what the file is). Each byte of it is a head's or a record's, or it is no file of the form that is known."""
    return [r.text() for r in said.records(io.BytesIO(file))]


def _fields(data: bytes) -> list[tuple[int, int, int | bytes]]:
    """Number, kind and value of each field, or ValueError if the bytes are no protocol buffer."""
    at, found = 0, []
    while at < len(data):
        tag, at = _varint(data, at)
        number, kind = tag >> 3, tag & 7
        if number == 0 or kind not in (0, 1, 2, 5):
            raise ValueError("no field")
        if kind == 0:
            value, at = _varint(data, at)
        else:
            size = {1: 8, 5: 4}.get(kind)
            if size is None:
                size, at = _varint(data, at)
            value = data[at : at + size]
            at += size
            if len(value) != size:
                raise ValueError("cut")
        found.append((number, kind, value))
    return found


def differences(kept: bytes, other: bytes, path: tuple = ()) -> list[tuple]:
    """Path, kept value and other value of every place that differs. Where the two have other fields, the whole of them is one place."""
    if kept == other:
        return []
    try:
        ours, theirs = _fields(kept), _fields(other)
    except (ValueError, IndexError):
        return [(path, kept, other)]
    found = []
    if len(theirs) > len(ours):
        found = [((*path, number), None, value) for number, _, value in theirs if number in DUMP]
        theirs = [field for field in theirs if field[0] not in DUMP]
    if [f[:2] for f in ours] != [f[:2] for f in theirs]:
        return [(path, kept, other)]
    for (number, kind, a), (_, _, b) in zip(ours, theirs):
        if a != b:
            found += differences(a, b, (*path, number)) if kind == 2 else [((*path, number), a, b)]
    return found


def not_allowed(found: list[tuple]) -> list[tuple]:
    """What of it makes two programs."""
    number = lambda d: d[0][-1:] == (MODULE_NUMBER,) and isinstance(d[1], int) and isinstance(d[2], int)
    first = next((d[1:] for d in found if number(d)), None)
    return [d for d in found if not (number(d) and d[1:] == first) and not (d[1] is None and d[0][-1] in DUMP)]


def compare(kept: bytes, other: bytes) -> list[tuple]:
    """All that makes the two files two programs; none if they are the same."""
    ours, theirs = records(kept), records(other)
    if len(ours) != len(theirs):
        return [((), f"{len(ours)} records", f"{len(theirs)} records")]
    every = lambda theirs: [d for i, (a, b) in enumerate(zip(ours, theirs)) for d in differences(a, b, (f"record {i}",))]
    found = not_allowed(every(theirs))
    largest = max(range(len(theirs)), key=lambda i: len(theirs[i]))
    planted = bytearray(theirs[largest])
    planted[len(planted) // 2] ^= 1
    if not_allowed(every([*theirs[:largest], bytes(planted), *theirs[largest + 1 :]])) == found:
        raise RuntimeError("a turned bit was not told: the comparison is blind")
    return found


def folders(kept: pathlib.Path, other: pathlib.Path) -> tuple[int, list[str]]:
    """How many programs were compared, and a line for each that is another one."""
    first, second = verify(kept), verify(other)
    if head_of(first) != head_of(second):
        raise Refused(f"two compilers or meshes: {head_of(first)} and {head_of(second)}")
    files = [{p["text_sha256"]: folder / p["file"] for p in made["programs"]} for folder, made in ((kept, first), (other, second))]
    if files[0].keys() != files[1].keys():
        raise Refused(f"{len(files[0].keys() ^ files[1].keys())} texts are in one folder alone")
    told = []
    for digest in sorted(files[0]):
        if found := compare(files[0][digest].read_bytes(), files[1][digest].read_bytes()):
            path, a, b = found[0]
            told.append(f"{digest}: {len(found)} places differ, the first at {path}: {str(a)[:80]} | {str(b)[:80]}")
    return len(files[0]), told


def main() -> int:
    parser = argparse.ArgumentParser(prog="tpubuild.same", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kept", type=pathlib.Path)
    parser.add_argument("other", type=pathlib.Path)
    args = parser.parse_args()
    try:
        count, told = folders(args.kept, args.other)
    except Refused as e:
        print(f"tpubuild: refused: {e}", file=sys.stderr)
        return 1
    for line in told:
        print(line)
    print(f"same: {count - len(told)} of {count} programs are the same but for their module's number; a turned bit was told in {count} of {count}")
    return 1 if told else 0


if __name__ == "__main__":
    sys.exit(main())
