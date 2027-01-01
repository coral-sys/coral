"""Compiles texts into a folder of programs (`tpubuild.folder` says what one is)."""
import concurrent.futures
import hashlib
import importlib.metadata
import json
import pathlib

from tpubuild import calls
from tpubuild.compiler import WHOLE_SUMS, compile_text, prove_apart, prove_no_copy
from tpubuild.folder import FORMAT, Refused, one_layout_a_shape, read_names, sha256, verify, write, write_by_name
from tpubuild.targets import TARGETS, Target


def _texts(paths: list[pathlib.Path]) -> dict[str, bytes]:
    """Digest -> text. A file is named by the digest that the emitter gave its text."""
    files = []
    for path in paths:
        files += sorted(path.glob("*.mlir")) if path.is_dir() else [path]
    texts = {}
    for file in files:
        data = file.read_bytes()
        if file.name != f"{sha256(data)}.mlir":
            raise Refused(f"{file.name}: the text is not the one that its name pins, but {sha256(data)}")
        texts[file.stem] = data
    if not texts:
        raise Refused("no text")
    return texts


def _libtpu() -> str:
    """The digest of the library that compiles here, which a program is bound to."""
    found = [f for f in importlib.metadata.files("libtpu") or () if f.name == "libtpu.so"]
    if len(found) != 1:
        raise RuntimeError(f"{len(found)} files libtpu.so in the package libtpu")
    with open(found[0].locate(), "rb") as library:
        return hashlib.file_digest(library, "sha256").hexdigest()


def _head(target: Target) -> dict:
    return {
        "format": FORMAT,
        "libtpu": importlib.metadata.version("libtpu"),
        "xla": " ".join(target.devices()[0].client.platform_version.split()),
        "mesh": target.name,
        "options": {"num_replicas": target.chips, "num_partitions": 1},
    }


def _program(digest: str, data: bytes, target: Target, pinned: dict[str, str], out: pathlib.Path, wide_sums: frozenset[str], stores_stay: frozenset[str]) -> dict:
    text = data.decode("utf-8")
    try:
        calls.check(text, pinned)
        made = compile_text(text, target, wide_sums=digest in wide_sums, stores_stay=digest in stores_stay)
    except Refused as e:
        raise Refused(f"{digest}: {e}") from e
    if made.clear:
        print(f"build: {digest}: {made.clear} of {made.clear} pinned calls have their fast memory to themselves")
    signature = made.signature
    program = sha256(made.program)
    write(out / "texts" / f"{digest}.mlir", data)
    write(out / "programs" / f"{program}.pjrt", made.program)
    return {
        "text_sha256": digest,
        "sha256": program,
        "file": f"programs/{program}.pjrt",
        "inputs": [
            {"dtype": v.dtype, "shape": list(v.shape), "donated": signature.donated.get(i), "layout": made.input_layouts[i]}
            for i, v in enumerate(signature.inputs)
        ],
        "outputs": [
            {"dtype": v.dtype, "shape": list(v.shape), "layout": lies} for v, lies in zip(signature.outputs, made.output_layouts)
        ],
        "argument_bytes": made.arguments,
        "temporary_bytes": made.temporary,
        "code_bytes": made.code,
        # A small store of whole numbers that goes through the fast memory: argument -> bytes in all, and how often.
        "copied_bytes": {str(i): c.total for i, c in sorted(made.copied.items())},
        "copies": {str(i): c.number for i, c in sorted(made.copied.items())},
        "clear_calls": made.clear,
        "whole_sums": made.sums.whole if made.sums else None,
        "wide_sums": made.sums.wide if made.sums else {},
        "wide_sums_apart": made.sums.apart if made.sums else 0,
        # The sizes of the arrays that libtpu was told to leave in the large memory: with them the same text compiles to the same program again. None: it was told nothing.
        "stores_stay": None if made.stay is None else list(made.stay),
    }


def _kept(out: pathlib.Path, head: dict) -> dict[str, dict]:
    """The programs of an earlier build into this folder, if the same compiler made them for the same chips."""
    try:
        old = verify(out)
    except (OSError, ValueError, KeyError, Refused):
        return {}
    return {p["text_sha256"]: p for p in old["programs"]} if {k: old.get(k) for k in head} == head else {}


def _never_replaced(out: pathlib.Path, missing: list[str]) -> None:
    """Refuses to make a program anew that the folder's manifest names already. No two builds of a text have the same bytes, and evidence may name the file."""
    at = out / "manifest.json"
    if not at.exists():
        return
    try:
        there = {p["text_sha256"] for p in json.loads(at.read_text())["programs"]}
    except (ValueError, KeyError, TypeError) as e:
        raise Refused(f"{at} cannot be read: build into a new folder") from e
    if again := [d for d in missing if d in there]:
        raise Refused(f"{again[0]}: {out} has a program for this text, by another compiler, changed since, or asked less than a build asks now, and it is not made anew there ({len(again)} such): join, or build into a new folder")


def build(paths: list[pathlib.Path], target_name: str, out: pathlib.Path, jobs: int = 6, names: pathlib.Path | None = None, wide_sums=(), stores_stay=()) -> tuple[dict, int]:
    """Compiles each different text once and writes the folder; also says how many were compiled. The manifest comes last. A program that is there is kept or the build refused."""
    target = TARGETS[target_name]
    texts = _texts(paths)
    named = read_names(names, texts) if names else {}
    wide_sums = frozenset(wide_sums)
    if strangers := sorted(wide_sums - texts.keys()):
        raise Refused(f"let add in another type than bf16, but not among the texts: {strangers[0]}")
    stores_stay = frozenset(stores_stay)
    if strangers := sorted(stores_stay - texts.keys()):
        raise Refused(f"its stores are to stay in the large memory, but it is not among the texts: {strangers[0]}")
    pinned = calls.pinned()
    head = _head(target)

    def as_asked(d: str, p: dict) -> bool:
        """Whether an earlier build asked this program all that this one asks."""
        sums = target.generation not in WHOLE_SUMS or p.get("whole_sums") is not None and (not p["wide_sums"] or d in wide_sums)
        # A program that copies nothing by an older build was asked no less, so its file stays as it is: evidence hangs on its bytes, and no two builds have the same ones.
        copies = "copied_bytes" in p and (not p["copied_bytes"] or "copies" in p)
        return "clear_calls" in p and copies and sums and (p.get("stores_stay") is not None) == (d in stores_stay)

    programs = {d: p for d, p in _kept(out, head).items() if d in texts and as_asked(d, p)}
    missing = sorted(texts.keys() - programs.keys())
    _never_replaced(out, missing)
    if missing:
        prove_no_copy(target)
        if any("tpu_custom_call" in texts[d].decode() for d in missing):
            prove_apart(target, pinned)
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for made in pool.map(lambda d: _program(d, texts[d], target, pinned, out, wide_sums, stores_stay), missing):
            programs[made["text_sha256"]] = made
    one_layout_a_shape(list(programs.values()))
    manifest = head | {"programs": [programs[d] for d in sorted(programs)]}
    if named:
        write_by_name(named, texts, manifest, _libtpu(), out)
    write(out / "manifest.json", (json.dumps(manifest, indent=1) + "\n").encode())
    return manifest, len(missing)
