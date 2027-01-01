"""A folder of programs (`coral-programs/1`) as files: what a server pins and loads. Nothing here compiles, and nothing needs JAX.

It holds `manifest.json`, `texts/<sha256>.mlir` and `programs/<sha256>.pjrt`. A unit of a plan names its program by the SHA-256 of
the text. Two compiles of one text give different bytes, so the manifest is all that says which program came from which text.

`python3 -m tpubuild.folder --old OLD --new NEW --names NAMES --texts TEXTS --out OUT` joins two folders of one compiler: a text that OLD has
keeps its program there, so that only changed texts get new bytes.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import tempfile

from tpubuild import Refused, said

FORMAT = "coral-programs/1"
#: What a manifest says of all its programs together.
HEAD = ("format", "libtpu", "xla", "mesh", "options")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: pathlib.Path, data: bytes) -> None:
    """The whole file or none of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.chmod(name, 0o644)
    os.replace(name, path)


def envelope(data: bytes) -> int:
    """How many bytes stand in front of the PJRT program in what JAX serializes, 0 if none do: a length as a varint, then a header
    of that length, which names its format. PJRT refuses a file that still has them."""
    length = 0
    for at, byte in enumerate(data[:5]):
        length |= (byte & 0x7F) << (7 * at)
        if byte < 0x80:
            end = at + 1 + length
            return end if end < len(data) and b"pjrt_ifrt" in data[at + 1 : end] else 0
    return 0


def read_names(path: pathlib.Path, texts: dict[str, bytes]) -> dict[str, str]:
    """Name -> digest, from the engine's list: a line `<name> <sha256 of its text>` each. Two names may have one text."""
    names = {}
    for line in path.read_text().splitlines():
        name, _, digest = line.partition(" ")
        if not re.fullmatch(r"[A-Za-z0-9_]+", name) or name in names:
            raise Refused(f"names: {line!r} is no new name with a digest")
        if digest not in texts:
            raise Refused(f"names: {name} has the text {digest!r}, which is not among the texts")
        names[name] = digest
    unnamed = sorted(texts.keys() - names.values())
    if unnamed:
        raise Refused(f"names: {len(unnamed)} texts have no name, the first is {unnamed[0]}")
    return names


def write_by_name(names: dict[str, str], texts: dict[str, bytes], manifest: dict, libtpu: str, out: pathlib.Path) -> None:
    """The same facts as the server's start reads them: a file for each name, and lists of files with their digests."""
    head = {k: v for k, v in manifest.items() if k != "programs"}
    programs = {p["text_sha256"]: p for p in manifest["programs"]}
    for name, digest in names.items():
        # The verified start reads the first line, the pins, and no JSON.
        pins = f"{digest} {programs[digest]['sha256']}\n"
        write(out / "manifests" / f"{name}.manifest", (pins + json.dumps(head | programs[digest], indent=1) + "\n").encode())
        write(out / "objects" / f"{name}.mlir", texts[digest])
    files = sorted({(p["file"], p["sha256"]) for p in manifest["programs"]})
    write(out / "program-files", "".join(f"{file} {digest}\n" for file, digest in files).encode())
    write(out / "libtpu-files", f"libtpu.so {libtpu}\n".encode())


def one_layout_a_shape(programs: list[dict]) -> None:
    """An array that one program leaves is taken by others. All of them have to see arrays of its type and shape lie alike."""
    seen = {}
    for program in programs:
        for row in program["inputs"] + program["outputs"]:
            what = f"{row['dtype']}{row['shape']}"
            layout, first = seen.setdefault(what, (row["layout"], program["text_sha256"]))
            if layout != row["layout"]:
                raise Refused(f"{what} lies as {layout} in {first} and as {row['layout']} in {program['text_sha256']}")


def manifest_of(folder: pathlib.Path) -> dict:
    """The folder's manifest. A server's folder may have only one for each name: two names may have one text, and all have to agree."""
    if (folder / "manifest.json").exists():
        return json.loads((folder / "manifest.json").read_text())
    named = sorted((folder / "manifests").glob("*.manifest"))
    if not named:
        raise Refused(f"{folder}: neither manifest.json nor a manifest in manifests/")
    head, programs = None, {}
    for file in named:
        pins, _, rest = file.read_text().partition("\n")
        told = json.loads(rest)
        program = {k: v for k, v in told.items() if k not in HEAD}
        if pins != f"{program['text_sha256']} {program['sha256']}":
            raise Refused(f"{file.name}: its first line pins another text or program than the rest")
        head = head or {k: v for k, v in told.items() if k in HEAD}
        if told != head | program or programs.setdefault(program["text_sha256"], program) != program:
            raise Refused(f"{file.name}: it says otherwise than another name's manifest of the same folder")
    return head | {"programs": [programs[d] for d in sorted(programs)]}


def unnamed(folder: pathlib.Path, manifest: dict) -> list[str]:
    """The files of programs that the manifest does not name: nobody reads them here."""
    return sorted({f"programs/{f.name}" for f in (folder / "programs").iterdir()} - {p["file"] for p in manifest["programs"]})


def _said(program: dict) -> said.Said:
    """What a manifest says that a program takes and gives."""
    array = lambda row: said.Array(row["dtype"], tuple(row["shape"]), row["layout"], row.get("donated"))
    return said.Said(*(tuple(map(array, program[side])) for side in ("inputs", "outputs")))


def verify(folder: pathlib.Path) -> dict:
    """Reads a folder again and compares every text and program with its pin, and what each program's own file says that it takes and gives with the manifest. One file at a time, and never a whole one in
    memory: they have up to 443 MB."""
    manifest = manifest_of(folder)
    if manifest.get("format") != FORMAT:
        raise Refused(f"manifest format {manifest.get('format')}")
    if not manifest["programs"]:
        raise Refused("a manifest without programs")
    texts = [p["text_sha256"] for p in manifest["programs"]]
    if texts != sorted(set(texts)):
        raise Refused("the texts are not each named once, in order")
    for p in manifest["programs"]:
        if p["file"] != f"programs/{p['sha256']}.pjrt":
            raise Refused(f"{p['text_sha256']}: file {p['file']}")
        if not (folder / p["file"]).is_file():
            raise Refused(f"{p['text_sha256']}: {p['file']} is not there")
        with open(folder / p["file"], "rb") as program:
            if hashlib.file_digest(program, "sha256").hexdigest() != p["sha256"]:
                raise Refused(f"{p['text_sha256']}: the program is not the pinned one")
            program.seek(0)
            if envelope(program.read(1 << 20)):
                raise Refused(f"{p['text_sha256']}: JAX's envelope is still around the program")
            try:
                said.compare(said.read(program), _said(p), "the manifest")
            except Refused as e:
                raise Refused(f"{p['text_sha256']}: {e}") from e
        if sha256((folder / "texts" / f"{p['text_sha256']}.mlir").read_bytes()) != p["text_sha256"]:
            raise Refused(f"{p['text_sha256']}: the text is not the pinned one")
    one_layout_a_shape(manifest["programs"])
    return manifest


def head_of(manifest: dict) -> dict:
    return {k: v for k, v in manifest.items() if k != "programs"}


def join(old: pathlib.Path, new: pathlib.Path, names: pathlib.Path, texts: pathlib.Path, out: pathlib.Path) -> tuple[dict, int]:
    """The folder of `texts`: from `old` what it has, the rest from `new`. Also says how many came from `old`."""
    if out.exists():
        raise Refused(f"{out} is there already")
    first, second = verify(old), verify(new)
    if head_of(first) != head_of(second):
        raise Refused(f"two compilers or meshes: {head_of(first)} and {head_of(second)}")
    library = (old / "libtpu-files").read_text()
    if library != (new / "libtpu-files").read_text():
        raise Refused("two files libtpu.so")
    wanted = {}
    for file in sorted(texts.glob("*.mlir")):
        wanted[file.stem] = file.read_bytes()
        if sha256(wanted[file.stem]) != file.stem:
            raise Refused(f"{file.name}: the text is not the one that its name pins")
    named = read_names(names, wanted)
    has = [(folder, {p["text_sha256"]: p for p in made["programs"]}) for folder, made in ((old, first), (new, second))]
    programs, kept = [], 0
    for digest in sorted(wanted):
        found = [(folder, listed[digest]) for folder, listed in has if digest in listed]
        if not found:
            raise Refused(f"no program for the text {digest}")
        folder, program = found[0]
        kept += folder == old
        write(out / program["file"], (folder / program["file"]).read_bytes())
        write(out / "texts" / f"{digest}.mlir", wanted[digest])
        programs.append(program)
    manifest = head_of(first) | {"programs": programs}
    write_by_name(named, wanted, manifest, library.split()[1], out)
    write(out / "manifest.json", (json.dumps(manifest, indent=1) + "\n").encode())
    return verify(out), kept


def main() -> int:
    parser = argparse.ArgumentParser(prog="tpubuild.folder", description=__doc__)
    for name in ("old", "new", "names", "texts", "out"):
        parser.add_argument(f"--{name}", required=True, type=pathlib.Path)
    args = parser.parse_args()
    try:
        made, kept = join(args.old, args.new, args.names, args.texts, args.out)
    except Refused as e:
        print(f"tpubuild: refused: {e}", file=sys.stderr)
        return 1
    print(f"join: {len(made['programs'])} programs, {kept} of them the old folder's files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
