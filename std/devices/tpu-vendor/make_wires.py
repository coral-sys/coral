#!/usr/bin/env python3
"""Writes the tables of the TPU's programs, from what the emitter and tpubuild wrote. No row is typed.

  make_wires.py TEXTS BUILT MODEL-v6e   the files of that model's form for v6e, and no other: its rows in the parts src/wires_v6e/<MODEL>/part_<n>.rs, at most 2,000 lines each, and the list of the parts in <MODEL>.rs beside them, its digests and questions in std/kernels/tpu/src/v6e/, its pin
      in engines/<MODEL>/tpu/src/pins_v6e.rs. `gemma3-pictures-v6e` is a form of its own beside `gemma3-v6e`: its files are named `pictures`, and its pin is in engines/gemma3/tpu/src/pins_pictures.rs. The library has to be the one that std/devices/tpu/src/pins.rs names already.
  make_wires.py --check TEXTS BUILT MODEL [TEXTS BUILT MODEL]..   the same question of the programs of v5e, of every model that has a pin (engines/<MODEL>/tpu/src/pins.rs). **They are frozen: without --check they are refused.**
      TEXTS: the emitter's folder of a model's served programs (tests mesh_rank_texts and mesh_deepseek4_texts of tests/plans with CORAL_MESH_TEXTS set): `programs`, a line `<name> <ProgramWire as Rust
             prints it>`; `names`, a line `<name> <SHA-256 of the text>`; `rows`, a line `<name> <SHA-256> <question>` for each program of a merged unit; `texts/`.
      BUILT: the folder that `tpubuild build --names` wrote of the same texts, with `manifests/` and `libtpu-files`.
      The files of v5e: src/wires.rs, what each program takes and gives; std/kernels/tpu/src/launch_digests.rs and programs/rows.rs, the digest of each program and the question that asks for it; and the pins: of the
      driver's library in std/devices/tpu/src/pins.rs, of each model's programs in its own pins.rs.
  --check with the same words   writes nothing; ends with 1 if a file is not what it would write.
  --same                        needs no folder: prints the three tables of each form again from what stands in them, and ends with 1 if one is not the same byte for byte, or if two say different things of one program.

Refused: a line that is not wholly read, a program for another number of chips, a folder whose compiled files are for two kinds of chip, a name of one list that is not in the other, a text whose digest is not its own, a manifest that is of no program or names
another text, a model left out, and a program that runs alone and that the kernel library does not have.
"""
import hashlib
import pathlib
import re
import sys
import textwrap

HERE = pathlib.Path(__file__).resolve().parent
CORAL = HERE.parents[2]
WIRES = HERE / "src/wires.rs"
DIGESTS = CORAL / "std/kernels/tpu/src/launch_digests.rs"
QUESTIONS = CORAL / "std/kernels/tpu/src/programs/rows.rs"
PINS = CORAL / "std/devices/tpu/src/pins.rs"
CHIPS = 8
#: The rows of a model for v6e stand in files of at most so many lines. A program that is longer by itself has two arrays a line.
MOST = 2000
#: The files of a form that is not its model's first: they are named by what is in them.
STEM = {"gemma3-pictures": "pictures"}
V6E = {"deepseek2": "DeepSeek-V2-Lite", "deepseek4": "DeepSeek-V4-Flash", "gemma3": "Gemma 3 27B", "gemma3-pictures": "Gemma's pictures", "llama31": "Llama 3.1 8B"}

ELEMENTS = {"Bool", "I8", "I32", "I64", "U8", "U16", "U32", "F8E4M3Fn", "Bf16", "F16", "F32"}
ARRAY = r"ProgramArrayWire { element: (\w+), shape: \[([\d, ]*)\], place: (Whole|OnChip\(\d+\)|Cut { axis: \d+, parts: \d+ }) }"
TAKES = re.compile(r"ProgramTakesWire { slot: (\d+), array: " + ARRAY + r", donated: (true|false) }")
GIVES = re.compile(r"ProgramGivesWire { into: (InPlace|Fresh)\((\d+)\), array: " + ARRAY + r" }")
PROGRAM = re.compile(r"(\w+) ProgramWire { text_sha256: \[([\d, ]+)\], mesh: (\d+), takes: \[(.*)\], gives: \[(.*)\] }")

# A row of each table as this file writes it.
LINE = r"            %s element: \w+, shape: &\[[\d, ]*\], lies: (?:OnEach|At\((?:Whole|OnChip\(\d+\)|Cut { axis: \d+, parts: \d+ })\))%s },\n"
ROW = re.compile(r'    Row { name: "(\w+)", text_sha256: "([0-9a-f]{64})",\n        takes: &\[\n((?:' + LINE % (r"Takes { slot: \d+,", r", donated: (?:true|false)")
                 + r")+)        \],\n        gives: &\[\n((?:" + LINE % (r"Gives { into: (?:InPlace|Fresh)\(\d+\),", "") + r")+)        \] },\n")
PAIR = re.compile(r'    \("([^"\n]+)", "(\w+)"\),\n')


class Refused(Exception):
    pass


def every(what, pattern, text):
    """The matches of `pattern` in `text`, which has to be made of them alone, with `, ` between."""
    found, at = [], 0
    while at < len(text):
        m = pattern.match(text, at)
        if not m:
            raise Refused(f"{what}: not read from `{text[at:at + 80]}`")
        found.append(m.groups())
        at = m.end()
        if at < len(text):
            if not text.startswith(", ", at) or at + 2 == len(text):
                raise Refused(f"{what}: no `, ` before `{text[at:at + 80]}`")
            at += 2
    return found


def lines_of(what, arrays):
    """The lines of `arrays`, each (kind, number, element, shape, place, rest), where the number is of a slot or an argument. Eight that differ in their numbers and chips alone, both one up each time from chip 0 on, are one line."""
    lines, at = [], 0
    while at < len(arrays):
        kind, number, element, shape, _, rest = arrays[at]
        if element not in ELEMENTS:
            raise Refused(f"{what}: element {element}")
        each = [(kind, number + n, element, shape, f"OnChip({n})", rest) for n in range(CHIPS)]
        many = CHIPS if arrays[at:at + CHIPS] == each else 1
        lies = "OnEach" if many == CHIPS else f"At({arrays[at][4]})"
        lines.append((kind, number, f"element: {element}, shape: &[{shape}], lies: {lies}", rest))
        at += many
    return lines


def program(line):
    """A line of `programs`: the name, the text's digest in hex, and the row."""
    m = PROGRAM.fullmatch(line)
    if not m:
        raise Refused(f"not a program: `{line[:120]}`")
    name, digest, mesh, takes, gives = m.groups()
    numbers = [int(x) for x in digest.split(", ")]
    if len(numbers) != 32 or max(numbers) > 255:
        raise Refused(f"{name}: its digest is not 32 bytes")
    if int(mesh) != CHIPS:
        raise Refused(f"{name}: for {mesh} chips, not {CHIPS}")
    taken = [("slot", int(slot), *array, donated) for slot, *array, donated in every(name, TAKES, takes)]
    given = [(kind, int(number), *array, "") for kind, number, *array in every(name, GIVES, gives)]
    row_takes = [f"Takes {{ slot: {n}, {array}, donated: {donated} }}" for _, n, array, donated in lines_of(name, taken)]
    row_gives = [f"Gives {{ into: {kind}({n}), {array} }}" for kind, n, array, _ in lines_of(name, given)]
    if not row_takes or not row_gives:
        raise Refused(f"{name}: it takes or gives nothing")
    return name, bytes(numbers).hex(), row_takes, row_gives


def read(texts):
    rows = [program(line) for line in (texts / "programs").read_text().splitlines()]
    names = dict(line.split(" ") for line in (texts / "names").read_text().splitlines())
    if len({r[0] for r in rows}) != len(rows) or {r[0]: r[1] for r in rows} != names:
        raise Refused("`programs` and `names` do not name the same programs with the same digests")
    for name, digest, _, _ in rows:
        if hashlib.sha256((texts / "texts" / f"{digest}.mlir").read_bytes()).hexdigest() != digest:
            raise Refused(f"{name}: its text has another digest")
    if not rows:
        raise Refused("no program")
    return sorted(rows)


WIRES_HEAD = """\
//! **What each program of the TPU takes and gives**, by the digest of its text: the emitter's own
//! words, one row a program.
//!
//! Made by `make_wires.py` of this folder from what the emitter wrote beside the texts (`programs`,
//! by the test `mesh_rank_texts` of `tests/plans`). Not edited by hand.
//! Each program is for 8 chips, and each array begins at the first byte of its buffer. A line
//! `OnEach` is eight arrays, one a chip.
//!
//! **These programs are frozen.** Their texts are those that an earlier emitter, which is not in
//! this tree, wrote for Llama 3.1 8B. The emitter of this tree writes others, and nobody makes
//! these rows anew. The test `tests/plans/tests/mesh_targets.rs` names them, holds each, and lets
//! no other in.
use crate::table::Lies::*;
use crate::table::{Gives, Row, Takes};
use coral_plan_schema::program::ElementWire::*;
use coral_plan_schema::program::ProgramPlaceWire::*;
use coral_plan_schema::program::ProgramResultWire::*;

/// The programs, by name.
#[rustfmt::skip]
pub(crate) const PROGRAMS: &[Row] = &[
"""
DIGESTS_HEAD = """\
//! The launch digest of each program: the SHA-256 of its StableHLO text, as the lowering
//! (`std/lowerings/stablehlo`) writes it for the plans of the served models.
//!
//! **All are placeholders but that of the head over picked rows, which no unit is merged with**:
//! the SHA-256 of `no text yet: ` and the program's name. A start finds no text with such a digest
//! and refuses.
//!
//! Not typed by hand: a script writes them from the list of texts. A text that changes has another
//! digest, and a start refuses a program of the old one.
//!
//! **These programs are frozen.** Their texts are those that an earlier emitter, which is not in
//! this tree, wrote for Llama 3.1 8B. The emitter of this tree writes others, and nobody makes
//! these rows anew. The test `tests/plans/tests/mesh_targets.rs` names them, holds each, and lets
//! no other in.

/// (program, digest in lowercase hex), sorted by program.
#[rustfmt::skip]
pub const LAUNCH_DIGESTS: &[(&str, &str)] = &[
"""
QUESTIONS_HEAD = """\
//! The merged units' programs, written by a script from the texts of merged plans.
//!
//! **These programs are frozen.** Their texts are those that an earlier emitter, which is not in
//! this tree, wrote for Llama 3.1 8B. The emitter of this tree writes others, and nobody makes
//! these rows anew. The test `tests/plans/tests/mesh_targets.rs` names them, holds each, and lets
//! no other in.

/// (question, program), sorted by question.
#[rustfmt::skip]
pub const PROGRAMS: &[(&str, &str)] = &[
"""
QUESTIONS_MIDDLE = """\
];

/// (program, digest of its text in lowercase hex), sorted by program.
#[rustfmt::skip]
pub const PROGRAM_DIGESTS: &[(&str, &str)] = &[
"""


WIRES_USES = WIRES_HEAD.partition("use ")[2].partition("\n/// The programs")[0]


class Form:
    """The files of one form and how each begins: v5e's three for all models together (no `model`), or v6e's of one model, whose rows are in parts."""

    def __init__(self, model=None):
        self.model = model
        self.wires, self.digests, self.questions = WIRES, DIGESTS, QUESTIONS
        self.digests_head, self.questions_head = DIGESTS_HEAD, QUESTIONS_HEAD
        if model:
            kernels, stem = CORAL / "std/kernels/tpu/src/v6e", STEM.get(model, model)
            self.wires = HERE / f"src/wires_v6e/{stem}.rs"
            self.digests, self.questions = kernels / f"{stem}_digests.rs", kernels / f"{stem}_rows.rs"
            self.digests_head = (
                f"//! The launch digest of each program of {V6E[model]}'s form for v6e: the SHA-256 of its\n"
                "//! StableHLO text, or of `no text yet: ` and its name for one that no plan launches by itself.\n//!\n"
                "//! Not typed by hand: `std/devices/tpu-vendor/make_wires.py` writes it.\n\n"
                "/// (program, digest in lowercase hex), sorted by program.\n#[rustfmt::skip]\n"
                "pub const LAUNCH_DIGESTS: &[(&str, &str)] = &[\n")
            self.questions_head = (
                f"//! The programs of {V6E[model]}'s merged units for v6e, written by\n"
                "//! `std/devices/tpu-vendor/make_wires.py` from the texts of merged plans.\n\n"
                "/// (question, program), sorted by question.\n#[rustfmt::skip]\n"
                "pub const PROGRAMS: &[(&str, &str)] = &[\n")

    def part(self, n):
        return self.wires.with_suffix("") / f"part_{n}.rs"

    def part_head(self, n):
        said = f"Part {n} of the programs of {V6E[self.model]} for v6e. Made by `make_wires.py`, not edited by hand."
        # As the formatter sets a comment, at most 100 columns: it breaks a longer line, and the file would no longer be this script's.
        return ("".join(f"//! {line}\n" for line in textwrap.wrap(said, 96)) + "use " + WIRES_USES + "\n/// The programs, by name.\n#[rustfmt::skip]\npub(crate) const PROGRAMS: &[Row] = &[\n")

    def parts_there(self):
        return sorted(self.wires.with_suffix("").glob("*"))

    def wires_files(self, wires):
        """The files of the rows, by name of the program: v5e's one, or a model's list of parts and the parts."""
        rows = [wires[n] for n in sorted(wires)]
        if not self.model:
            return {self.wires: WIRES_HEAD + "".join(rows) + "];\n"}
        parts = []
        for text in rows:
            if text.count("\n") > MOST:
                text = two_a_line(text)
            long = text.count("\n")
            if not parts or parts[-1][0] + long > MOST:
                parts.append([0, ""])
            parts[-1][0] += long
            parts[-1][1] += text
        made = {self.part(n): self.part_head(n) + text + "];\n" for n, (_, text) in enumerate(parts, 1)}
        if lost := [at.name for at in self.parts_there() if at not in made]:
            raise Refused(f"{self.model}: {lost} is no part of this table any more: delete it")
        made[self.wires] = (
            f"//! **What each program of {V6E[self.model]} for v6e takes and gives**, by the digest of its\n"
            "//! text: the emitter's own words, one row a program, as `wires.rs` has them for `tpu`.\n//!\n"
            "//! Made by `make_wires.py` of this folder. Not edited by hand.\nuse crate::table::Row;\n"
            + "".join(f"\nmod part_{n};" for n in range(1, len(parts) + 1)) + ("\n" if parts else "")
            + "\n/// The programs, by name, in parts.\n#[rustfmt::skip]\npub(crate) const PROGRAMS: &[&[Row]] = &["
            + ", ".join(f"part_{n}::PROGRAMS" for n in range(1, len(parts) + 1)) + "];\n")
        return made

    def wires_read(self):
        """The rows that stand in these files: name -> row."""
        if not self.model:
            return {m[1]: m[0] for m in rows_in(self.wires.name, ROW, self.wires.read_text(), WIRES_HEAD, "];\n")}
        found = {}
        for n, _ in enumerate(self.parts_there(), 1):
            if not self.part(n).is_file():
                raise Refused(f"{self.model}: no part {n} among its {len(self.parts_there())} files")
            found |= {m[1]: m[0] for m in rows_in(f"{self.model}/part_{n}.rs", ROW, one_a_line(self.part(n).read_text()), self.part_head(n), "];\n")}
        return found


def row(name, digest, takes, gives):
    lines = lambda all_: "".join(f"            {x},\n" for x in all_)
    return f'    Row {{ name: "{name}", text_sha256: "{digest}",\n        takes: &[\n{lines(takes)}        ],\n        gives: &[\n{lines(gives)}        ] }},\n'


def two_a_line(text):
    """A row with its arrays two a line, as long as two of one kind follow each other."""
    return re.sub(r"( {12}(Takes|Gives) {.*},)\n {12}(\2 {.*},)\n", r"\1 \3\n", text)


def one_a_line(text):
    """[`two_a_line`] taken back. Another way to set them stays as it is, and is then no row of this script's."""
    return re.sub(r"^( {12}(Takes|Gives) {.*},) (\2 {.*},)$", r"\1\n            \3", text, flags=re.M)


def pairs(of):
    return "".join(f'    ("{a}", "{b}"),\n' for a, b in sorted(of.items()))


def rows_in(what, pattern, text, head, tail):
    """The rows of a table as matches of `pattern`: it has to be `head`, rows alone, and `tail`."""
    if not text.startswith(head) or not text.endswith(tail):
        raise Refused(f"{what}: it does not begin or end as this script writes it")
    found, at, end = [], len(head), len(text) - len(tail)
    while at < end:
        m = pattern.match(text, at, end)
        if not m:
            raise Refused(f"{what}: not a row of this script's: `{text[at:at + 100]}`")
        found.append(m)
        at = m.end()
    return found


def tables(form, wires, asked, listed):
    """The tables of `form`. `wires`: name -> its row in wires.rs; `asked`: question -> program; `listed`: every program that the kernel library has by itself."""
    digest = {name: ROW.fullmatch(text)[2] for name, text in wires.items()}
    merged = set(asked.values())
    if lost := merged - set(digest) or set(digest) - merged - set(listed):
        raise Refused(f"{sorted(lost)}: a program without a row, or one that nobody asks for and the kernel library does not have")
    if wrong := [n for n in merged if n != f"merged_{digest[n][:12]}"]:
        raise Refused(f"{sorted(wrong)}: the name of a merged unit's program is of another text")
    alone = {n: digest.get(n) or hashlib.sha256(f"no text yet: {n}".encode()).hexdigest() for n in listed}
    return form.wires_files(wires) | {
        form.digests: form.digests_head + pairs(alone) + "];\n",
        form.questions: form.questions_head + pairs(asked) + QUESTIONS_MIDDLE + pairs({n: digest[n] for n in merged}) + "];\n",
    }


def listed(form):
    return [m[1] for m in rows_in(form.digests.name, PAIR, form.digests.read_text(), form.digests_head, "];\n")]


def same():
    """The tables of each form printed again from what stands in them."""
    made = {}
    for form in [Form(), *map(Form, V6E)]:
        wires = form.wires_read()
        asked, middle, _ = form.questions.read_text().partition(QUESTIONS_MIDDLE)
        asked = {m[1]: m[2] for m in rows_in(form.questions.name, PAIR, asked + middle, form.questions_head, QUESTIONS_MIDDLE)}
        made |= tables(form, wires, asked, listed(form))
    return made


def questions(texts, names):
    """The questions of a folder's merged units, each with its program."""
    asked = {}
    for line in (texts / "rows").read_text().splitlines():
        name, digest, question = line.split(" ", 2)
        if names.get(name) != digest or asked.setdefault(question, name) != name:
            raise Refused(f"`rows`: {name} is not a program of this folder with that text, or its question has another program")
    return asked


def between(text, begins, ends, new):
    """`text` with what stands between the only `begins` and the next `ends` put in anew."""
    if text.count(begins) != 1:
        raise Refused(f"`{begins}` stands {text.count(begins)} times")
    at = text.index(begins) + len(begins)
    return text[:at] + new + text[text.index(ends, at):]


def rows_of(digest, wide):
    """The bytes of a digest as the lines of an array, `wide` a line."""
    return "".join("    " + " ".join(f"0x{b:02x}," for b in digest[i:i + wide]) + "\n" for i in range(0, len(digest), wide))


MESH = re.compile(rb'(?<=\n) "mesh": "(.*)",(?=\n)')


def one_kind(built):
    """The chips that every program of the folder was compiled for, by tpubuild's name. A start reads the same line in each manifest, and its target takes one kind."""
    kinds = {}
    for at in sorted((built / "manifests").iterdir(), key=lambda p: p.name):
        said = MESH.findall(at.read_bytes())
        if len(said) != 1:
            raise Refused(f"{at.name}: it says {len(said)} times for which chips its program was compiled")
        kinds.setdefault(said[0].decode(), at.name)
    if len(kinds) != 1:
        raise Refused(f"the programs of one folder are for the chips {', '.join(f'{k} ({n})' for k, n in sorted(kinds.items())) or 'of nobody'}")
    if not (kind := next(iter(kinds))).endswith(f"-{CHIPS}"):
        raise Refused(f"the programs are for {kind}, not {CHIPS} chips")
    return kind


def pins(rows, built, model, file="pins.rs"):
    """The files of the two pins as they should be. The pin of a set is the SHA-256 of its list, a line `<path> <sha256>` for each file, by path."""
    one_kind(built)
    of = {name: digest for name, digest, _, _ in rows}
    lines = []
    for at in sorted((built / "manifests").iterdir(), key=lambda p: p.name):
        data = at.read_bytes()
        name = at.name.removesuffix(".manifest")
        if of.pop(name, None) != data[:64].decode() or data[64:65] != b" " or data[129:130] != b"\n":
            raise Refused(f"{at.name}: it names no program of this folder with its text, or not in its first line")
        lines.append(f"{at.name} {hashlib.sha256(data).hexdigest()}\n")
    if of:
        raise Refused(f"no manifest of {sorted(of)}")
    runtime = (built / "libtpu-files").read_text()
    if not re.fullmatch(r"libtpu\.so [0-9a-f]{64}\n", runtime):
        raise Refused("`libtpu-files` is not one line of libtpu.so")
    of_model = CORAL / "engines" / model / "tpu/src" / file
    if not of_model.is_file():
        raise Refused(f"{model}: no application of this name has a pin")
    made = {}
    # In the formatter's own form: a byte a line inside `verus!`, 16 in plain Rust.
    for at, const, text, wide in ((PINS, "LIBTPU", runtime, 1), (of_model, "KERNEL_MANIFESTS", "".join(lines), 16)):
        digest = hashlib.sha256(text.encode()).digest()
        made[at] = between(at.read_text(), f"const {const}: [u8; 32] = [\n", "];", rows_of(digest, wide))
    return made


def served(words):
    """All files, from a folder of texts, a folder of compiled files and a word for each model."""
    of = {words[n + 2]: (pathlib.Path(words[n]), pathlib.Path(words[n + 1])) for n in range(0, len(words), 3)}
    models = {at.parents[2].name for at in (CORAL / "engines").glob("*/tpu/src/pins.rs")}
    if set(of) != models:
        raise Refused(f"the tables are of all models together: {sorted(models)}, not {sorted(of)}")
    wires, asked, made = {}, {}, {}
    for model, (texts, built) in sorted(of.items()):
        rows = read(texts)
        own = questions(texts, {name: digest for name, digest, _, _ in rows})
        if both := set(wires) & {r[0] for r in rows} or set(asked) & set(own):
            raise Refused(f"{model}: another model has {sorted(both)[:2]} too")
        wires |= {r[0]: row(*r) for r in rows}
        asked |= own
        for at, text in pins(rows, built, model).items():
            if made.setdefault(at, text) != text:
                raise Refused(f"{model}: built with another library than the model before")
    return made | tables(Form(), wires, asked, listed(Form()))


def of_v6e(texts, built, model):
    """The files of one model's form for v6e."""
    form, rows = Form(model), read(texts)
    engine, _, part = model.partition("-")
    made = pins(rows, built, engine, f"pins_{part or 'v6e'}.rs")
    if made.pop(PINS) != PINS.read_text():
        raise Refused("built with another library than the one that std/devices/tpu/src/pins.rs names")
    return made | tables(form, {r[0]: row(*r) for r in rows}, questions(texts, {name: digest for name, digest, _, _ in rows}), listed(form))


def main(args):
    words = [a for a in args if a not in ("--check", "--same")]
    if ("--same" in args) == bool(words) or len(words) % 3 or len(args) - len(words) > 1:
        sys.exit(__doc__)
    v6e = words[2].removesuffix("-v6e") if len(words) == 3 and words[2].endswith("-v6e") else None
    if v6e and v6e not in V6E:
        raise Refused(f"{words[2]}: no form of v6e")
    if words and not v6e and "--check" not in args:
        raise Refused("the files of v5e are frozen: only --check asks them")
    made = of_v6e(pathlib.Path(words[0]), pathlib.Path(words[1]), v6e) if v6e else served(words) if words else same()
    differ = [at for at, text in made.items() if not at.is_file() or at.read_text() != text]
    for at in differ:
        print(("not as made: " if len(args) > len(words) else "written: ") + str(at.relative_to(CORAL)))
        if len(args) == len(words):
            at.parent.mkdir(exist_ok=True)
            at.write_text(made[at])
    print(f"{len(made)} files, {sum(len(ROW.findall(one_a_line(text))) for text in made.values())} programs")
    return 1 if differ and len(args) > len(words) else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Refused as e:
        sys.exit(f"make_wires.py: {e}")
