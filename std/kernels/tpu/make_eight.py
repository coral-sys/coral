#!/usr/bin/env python3
"""Writes the parts and contracts of eight chips from the parts of one chip. No chip's text is typed.

  make_eight.py TABLE..           for a table `src/contracts/ranks/NAME.toml` it writes `src/contracts/ranks/parts/NAME.rs` and `src/contracts/ranks/NAME.rs`; `coral/tools/rust_form.py --write` puts them into form
  make_eight.py --check TABLE..   writes nothing; ends with 1 if a file is not what it would write, whatever its lines and commas

A table has `head_parts` and `head_contracts`, the first lines of the two files, and a `[[contract]]` for each contract:
  name, doc     of the contract
  part, part_doc    the name and the words of the part for eight chips
  one           the part for one chip, in the language of `contract-forms`; or `FILE:NAME`, a part of `contract-parts/src/FILE` as it stands there, which then says the same on an H100 and here
  once          the buffers that the host writes once for all chips; each other buffer is one a chip
  kept          those that no launch is given, beside all `Facts`
  lives         what the contract calls the part's numbers that are `Live`; without it `n`, the rows, are `rows`
  same          the weights that every chip has whole and that are one weight: the ports of chips 1 to 7 hold what chip 0's holds
  formats       what the contract names for each `Format` of the part
  handed        the buffers that a program takes in another format than the part reads them in, each with that format
  rows          the rows of the contract, without `RANKS` and `on`
  built         what the build states
  like, names   in the place of `one` and of all that is not said: another contract of the table, with these of its buffers under other names
How a part becomes one of eight chips:
  A buffer that is one a chip, and a value made of one, gets the chip's number behind its name. A statement that names one stands eight times, those that follow one another chip by chip; any other stands once.
  A launch is said to read a buffer whole, but for those that the part has a `reads!` for or cuts in `pieces!`.
  `CHIP` is the chip's number. `chip0![x]` is chip 0's x, and `chips![x]` the list of all eight, in a statement that stands once; `of_all![x]` names the eight one behind the other, as operands. `copies![port of x]` says for each chip but 0 that its port holds what x holds.
"""
import pathlib
import re
import sys
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
SHARED = HERE.parent / "contract-parts/src"
CHIPS = range(8)
WORDS = re.compile(r'"[^"]*"|\.?[A-Za-z_]\w*!?|\s+|.', re.S)
OPEN, CLOSE = "([{", ")]}"


def refuse(why):
    raise SystemExit(f"make_eight: {why}")


def split(text, at):
    """`text` cut at each `at` that stands in no bracket, without what is empty."""
    out, depth, last = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in OPEN) - (c in CLOSE)
        if c == at and depth == 0:
            out.append(text[last:i])
            last = i + 1
    return [s.strip() for s in out + [text[last:]] if s.strip()]


def inside(text, at):
    """The text in the bracket that opens at `at`, and the place behind it. `<` counts as one if it opens."""
    left, right = (("<", ">") if text[at] == "<" else (OPEN, CLOSE))
    depth = 0
    for i in range(at, len(text)):
        depth += (text[i] in left) - (text[i] in right)
        if depth == 0:
            return text[at + 1 : i], i + 1
    refuse("a bracket that does not close")


def one_chip(said):
    """The part for one chip: what stands between its `<>`, its `()` and its `{}`."""
    if re.fullmatch(r"\w+\.rs:\w+", said):
        file, name = said.split(":")
        whole = (SHARED / file).read_text()
        start = [m.start() for m in re.finditer(rf"^pub fn {name}<", whole, re.M)]
        if len(start) != 1:
            refuse(f"{said}: {len(start)} parts of that name")
        said = whole[start[0] :]
    said = re.sub(r"//.*", "", said)
    head = re.match(r"\s*pub fn \w+(?=<)", said) or refuse("a part begins with `pub fn NAME<`")
    counts, at = inside(said, head.end())
    buffers, at = inside(said, said.index("(", at))
    body, _ = inside(said, said.index("{", at))
    counts = [c.strip() for c in re.split(r",(?![^<]*>)", counts) if c.strip()]
    return counts, [[s.strip() for s in b.split(":", 1)] for b in split(buffers, ",")], split(body, ";")


def names_of(statement, each):
    """The words of `statement` that are one a chip, but for those that say their chip themselves."""
    left = re.sub(r"\b(chips?0?|of_all)!\s*\[[^\]]*\]", "", statement)
    return {w for w in WORDS.findall(left) if w in each or w == "CHIP"}


def of_chip(statement, each, chip):
    return "".join(f"{w}{chip}" if w in each else str(chip) if w == "CHIP" else w for w in WORDS.findall(statement))


def for_all(statement, each):
    def named(m):
        name = m[2].strip()
        if name not in each:
            refuse(f"{name} is not one a chip: {statement}")
        every = ", ".join(f"{name}{k}" for k in CHIPS)
        return f"{name}0" if m[1] == "chip0" else every if m[1] == "of_all" else f"list![{every}]"

    return re.sub(r"\b(chip0|chips|of_all)!\s*\[([^\]]*)\]", named, statement)


def cut_ports(statement, each):
    """`let [..] = ports![..]` in two: the ports of what all chips have once, and those of a chip."""
    m = re.fullmatch(r"let\s*\[(.*?)\]\s*=\s*ports!\s*\[(.*)\]", statement, re.S)
    if not m:
        return [statement]
    left, right = split(m[1], ","), split(m[2], ",")
    if len(left) != len(right):
        refuse(f"{len(left)} names for {len(right)} ports: {statement}")
    of = lambda one: [(a, b) for a, b in zip(left, right) if bool(names_of(b, each)) == one]
    return [f"let [{', '.join(a for a, _ in c)}] = ports![{', '.join(b for _, b in c)}]" for c in (of(False), of(True)) if c]


def same_weights(statement, same):
    """`let [..] = ports![..]` of one chip in two: its own ports, and by name those of the weights in `same`."""
    m = re.fullmatch(r"let\s*\[(.*?)\]\s*=\s*ports!\s*\[(.*)\]", statement, re.S)
    if not m or not same:
        return statement, []
    pairs = list(zip(split(m[1], ","), split(m[2], ",")))
    is_same = lambda view: any(re.fullmatch(rf"flat\({w}, n\)", view) for w in same)
    own = [(a, b) for a, b in pairs if not is_same(b)]
    return f"let [{', '.join(a for a, _ in own)}] = ports![{', '.join(b for _, b in own)}]" if own else None, [(a, b) for a, b in pairs if is_same(b)]


def body_of_eight(steps, each, same):
    """The statements for eight chips. `each`, the names that are one a chip, grows by what they bind."""
    checks, items, out, run = "RANKS == 8", [], [], []

    def give():
        for k in CHIPS:
            for s in run:
                own, copies = same_weights(s, same) if k else (s, [])
                out.extend([of_chip(own, each, k)] if own else [])
                out.extend(f"let {a}{k} = port![{of_chip(b, each, k)} copies {a}0]" for a, b in copies)
        run.clear()

    for step in (cut for step in steps for cut in cut_ports(step, each)):
        if m := re.fullmatch(r"checks!\s*\[(.*?),?\s*\]", step, re.S):
            checks += ", " + m[1]
        elif re.match(r"items!", step):
            items.append(step)
        elif m := re.fullmatch(r"copies!\s*\[(.*) of (\w+)\]", step, re.S):
            give()
            out.extend(f"mirror![{of_chip(m[1], each, k)} of {m[2]}]" for k in CHIPS[1:])
        elif names_of(step, each):
            if step != for_all(step, each):
                refuse(f"a statement of one chip that names another's: {step}")
            if bound := re.match(r"let\s+(\[.*?\]|\w+)", step, re.S):
                each |= set(re.findall(r"\w+", bound[1]))
            run.append(step)
        else:
            give()
            out.append(for_all(step, each))
    give()
    return [f"checks![{checks}]", *items, *out]


def docs(text):
    return "".join(f"/// {line}".rstrip() + "\n" for line in text.strip().splitlines())


def whole(c, table):
    """The entry `c` with what it takes of the one that it is `like`."""
    if "like" not in c:
        return c
    of = [o for o in table if o["name"] == c["like"] and "like" not in o]
    if len(of) != 1:
        refuse(f"{c['name']}: no contract with a text of its own is called {c['like']}")
    names, one = c.get("names", {}), of[0]["one"]
    if unknown := [n for n in names if not re.search(rf"^\s*{n}:", one, re.M)]:
        refuse(f"{c['name']}: {c['like']} has no buffer {unknown}")
    if clash := [n for n in names.values() if re.search(rf"\b{n}\b", one)]:
        refuse(f"{c['name']}: {c['like']} has {clash} already")
    for old, new in names.items():
        one = re.sub(rf"\b{old}\b", new, one)
    lists = {k: [names.get(b, b) for b in of[0][k]] for k in ("once", "kept", "same") if k in of[0]}
    return {**of[0], **lists, "one": one, **c}


def made(c):
    """(the part, the contract) of one entry of a table."""
    counts, buffers, steps = one_chip(c["one"])
    once = set(c.get("once", []))
    launch, same = [b for b, kind in buffers if kind == "Launch"], c.get("same", [])
    if unknown := [w for w in same if f"flat({w}, n)" not in "".join(steps)]:
        refuse(f"{c['name']}: no weight of all rows is called {unknown}")
    if unknown := set(c.get("handed", {})) - {b for b, _ in buffers}:
        refuse(f"{c['name']}: no buffer is called {sorted(unknown)}")
    buffers = [(b, kind) for b, kind in buffers if kind != "Launch"]
    if unknown := once - {b for b, _ in buffers}:
        refuse(f"{c['name']}: no buffer is called {sorted(unknown)}")
    each = {b for b, _ in buffers if b not in once}
    flat = {b for b in each if re.search(rf"\bflat\({b},", "".join(steps))}
    told = {b for s in steps if s.startswith("reads!") for b in each if re.search(rf"\b{b}\b", s)}
    told |= {b for b in each if re.search(rf"\bpieces!\s*\[{b}:", "".join(steps))}
    consts = [k for k in counts if k.startswith("const ")]
    formats = [k.split(":")[0] for k in counts if k.endswith("Format")]
    live = [k for k in counts if "Live<" in k or k.endswith(": Param")]
    if len(consts) + len(formats) + len(live) != len(counts) or live[:1] != ["n: Live<ROWS>"]:
        refuse(f"{c['name']}: a part has formats, constants, its rows and what else is live")
    called = lambda k: k if k.endswith(": Param") else re.sub(r"^\w+", lambda w: lives[w[0]], k)
    lives = c.get("lives", {"n": "rows"})
    if set(lives) != {k.split(":")[0] for k in live if "Live<" in k}:
        refuse(f"{c['name']}: a name for each of {live}")
    kept = set(c.get("kept", []))
    if unknown := kept - {b for b, _ in buffers}:
        refuse(f"{c['name']}: no buffer is called {sorted(unknown)}")
    if set(formats) != set(c.get("formats", {})):
        refuse(f"{c['name']}: a format for each of {formats}")
    eight = [(f"{b}{k}", kind, b) for b, kind in buffers for k in (CHIPS if b in each else [""])]
    say = lambda items: "".join(f"    {i},\n" for i in items)
    part = (
        docs(c["part_doc"])
        + f"#[part]\npub fn {c['part']}<\n{say([k for k in counts if k not in live] + ['const RANKS: usize'] + live)}>(\n"
        + say([f"{name}: Launch" for name in launch] + [f"{name}: {kind}" for name, kind, _ in eight])
        + ") {\n" + "".join(f"    {s};\n" for s in body_of_eight(steps, set(each), same)) + "}\n"
    )

    def handed(name, kind, b):
        use = kind.split("!")[0]
        if use not in ("In", "Out", "Pool", "Table"):
            refuse(f"{c['name']}: {b} is {use}, and no launch here takes that")
        shown = f"io.{name}" if b in told or use == "Pool" else f"&mut io.{name}" if use == "Out" else f"&flat(io.{name}, ROWS)" if b in flat else f"&io.{name}"
        return shown + (f" as {c['handed'][b]}" if b in c.get("handed", {}) else "")

    names = [k.removeprefix("const ").split(":")[0] for k in consts]
    given = ", ".join([c["formats"][f] for f in formats] + names + ["RANKS"] + [called(k).split(":")[0] for k in live])
    slots = say(f"{name}: {handed(name, kind, b)}" for name, kind, b in eight if b not in kept and not kind.startswith("Facts!"))
    contract = (
        docs(c["doc"])
        + f"#[kernel_contract(\n{say('{ ' + row + ', RANKS: 8, on: MESH }' for row in c['rows'])})]\n"
        + f"pub fn {c['name']}<\n{say(consts + ['const RANKS: usize'] + [called(k) for k in live] + ['build: Each<ROWS>'])}>(\n"
        + f"    io: {c['part']}::Buffers<{given}>,\n) {{\n    built(build {{ {c['built']} }});\n"
        + (f"    let {launch[0]} = " if launch else "    ")
        + f"launch(\n[1],\nbuild {{\n{slots}}},\n);\n    {c['part']}({''.join(l + ', ' for l in launch)}io);\n    in_ranges![];\n}}\n"
    )
    return part, contract


def files(table):
    """{file: its text} of a table."""
    t = tomllib.loads(table.read_text())
    said = f"//! Written by `make_eight.py` from `{table.name}`: change that.\n"
    pairs = [made(whole(c, t["contract"])) for c in t["contract"]]
    of = lambda head, which, tail="": said + t[head].strip() + "\n\n" + "\n".join(p[which] for p in pairs) + tail
    here = table.parent
    return {
        here / "parts" / f"{table.stem}.rs": of("head_parts", 0),
        here / f"{table.stem}.rs": of("head_contracts", 1, t.get("tail_contracts", "")),
    }


def bare(text):
    """`text` without what a formatter may change: its spaces, where a comment's lines break, and a comma in front of a closing bracket."""
    text = re.sub(r"^\s*//[/!]?", "", text, flags=re.M)
    return re.sub(r",(?=[)\]}>])", "", re.sub(r"\s+", "", text))


def main(args):
    check = args[:1] == ["--check"]
    bad = 0
    for table in map(pathlib.Path, args[check:] or refuse(__doc__)):
        for file, text in files(table).items():
            if not check:
                file.write_text(text)
            elif not file.is_file() or bare(file.read_text()) != bare(text):
                print(f"{file.name} is not what make_eight.py writes of {table.name}")
                bad = 1
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
