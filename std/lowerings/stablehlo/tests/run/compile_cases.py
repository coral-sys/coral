"""Compiles each case of a folder (src/cases.rs writes them), and each text that a test writes there without numbers, for TPU v5e chips (`CORAL_GENERATION=v6e`: for those; `CORAL_AT_ONCE`: so many at one time, 6 if it says nothing) as `tpubuild build` does, with every refusal under its name. No chip is needed.

    compile_cases.py FOLDER [NAME-PART]

Exit code 0: there was at least one text, a text made wrong was refused, and every text that has a target compiled, but for two lists of names that are open, each with its reason:
- MAY_COPY: the program copies kept arrays as a whole, these arguments and no others; it is compiled, and the bytes are printed.
- NOT_COMPILED: libtpu or tpubuild refuses the text, in these words.
A text that copies or is refused and is on neither list is red. So is a listed one that copies other arguments than it says, or none; that compiles, or is refused in other words; or that no test writes. So the
lists have what is open and nothing else. A text `exchanges-..` is red too if its program has other exchanges of floats between the chips than the text, by kind, type, size and number. A case for another number of chips is named and left out. Beside each stands the memory of a chip that its arguments take and that it needs besides them."""
import collections
import concurrent.futures
import math
import os
import re
import sys
import time
from pathlib import Path

from tpubuild import calls
from tpubuild.compiler import compile_text
from tpubuild.targets import TARGETS

STEP = "libtpu takes the states of the recurrent step into the chip's fast memory and back, of the pinned kernel too; a store that stays in the large memory would not be copied"
BOTH = "the copy check does not follow plain attention behind a store in one program; a server takes the pinned kernel there"
#: Texts whose programs are known to copy kept arrays: which arguments, and why it stands.
MAY_COPY = {
    "text-unit-recurrent-r32": ({4}, STEP),
    "text-unit-recurrent-r512": ({4}, STEP),
}
#: Texts that have no program: words of the refusal, and why it stands.
NOT_COMPILED = {
    "size-Both-Bf16-r32-q32-m64-p2048-on-8": ("argument 0, a kept array, passes through gather, which this check does not know", BOTH),
    "size-Both-Bf16-r512-q32-m64-p2048-on-8": ("argument 0, a kept array, passes through gather, which this check does not know", BOTH),
}
GENERATION = os.environ.get("CORAL_GENERATION", "v5e")
BY_CHIPS = {t.chips: t for t in TARGETS.values() if t.generation == GENERATION}


DTYPES = {"bf16": "bf16", "f32": "f32", "s32": "i32", "u32": "ui32", "s64": "i64"}
FLOATS = ("bf16", "f16", "f32")


def exchanges(text, of=re.compile(r'"stablehlo\.(all_\w+|collective_\w+)"(?:[^\n]*\(\{\n.*?\n *\}\))?[^\n]*?-> tensor<((?:\d+x)*)(\w+)>', re.S)):
    """What the chips exchange by a text: of each exchange its kind, its type and how many numbers it leaves."""
    return sorted((op.replace("_", "-"), dtype, math.prod(int(n) for n in shape.split("x") if n)) for op, shape, dtype in of.findall(text))


def left_of_them(hlo):
    """The same of a compiled program. One in two halves is told by the second, which has the result."""
    asked = re.findall(r"^.*? = (.*?) (all-to-all|all-\w+|reduce-scatter|collective-\w+)(?:-done)?\(", hlo, re.M)
    return sorted((op, DTYPES.get(dtype, dtype), math.prod(int(n) for n in shape.split(",") if n)) for what, op in asked for dtype, shape in re.findall(r"(\w+)\[([\d,]*)\]", what)[-1:])


def compiled(text, target, pinned, may_copy=False):
    """The program of `text`, or in words why it has none."""
    try:
        calls.check(text, pinned)
        return compile_text(text, target, may_copy=may_copy)
    except Exception as e:  # libtpu's errors have no type of their own
        return " ".join(f"{type(e).__name__}: {e}".split())[:900]


def verdict(name, made, text):
    """Whether the text `name`, `text`, is as it has to be, `ok`, `open` or `FAIL`, and in words what was made of it."""
    if name in NOT_COMPILED:
        words, why = NOT_COMPILED[name]
        if isinstance(made, str) and words in made:
            return "open", f"not compiled: {made[:200]} ({why})"
        return "FAIL", f"it stands in NOT_COMPILED, and now: {made if isinstance(made, str) else 'it compiles'}"
    if isinstance(made, str):
        return "FAIL", made
    memory = f"arguments {made.arguments} bytes, besides {made.temporary}, code {made.code}"
    # A pool that is laid anew under another shape is a second one, which `_no_copy` does not see: libtpu's text says it as a reshape. A store alone holds its rows besides, and no more.
    if name.startswith("size-Keep") and 2 * made.temporary >= made.arguments:
        return "FAIL", f"{memory}: a second pool"
    if name.startswith("exchanges"):
        asked, left = collections.Counter(exchanges(text)), collections.Counter(left_of_them(made.hlo))
        # Whole numbers are the same by every way: the chips have none of 64 bits and send them as two of 32.
        others = {x: n for x, n in left.items() if x[1] not in FLOATS}
        asked, left = ({x: n for x, n in sorted(c.items()) if x[1] in FLOATS} for c in (asked, left))
        if not asked or asked != left:
            crosses = re.compile(r" (?:\w+-)*(?:all|send|recv|permute|partition|replica)(?:-\w+)*\(")
            lines = [" ".join(x.split())[:200] for x in made.hlo.splitlines() if crosses.search(x) and not left_of_them(x)]
            return "FAIL", f"{memory}: the text exchanges floats {asked}, and the program {left}; other lines that speak of chips: {lines[:6]}"
        memory = f"{memory}, exchanges floats {left} as in the text, and whole numbers {others}"
    if name in MAY_COPY:
        arguments, why = MAY_COPY[name]
        if set(made.copied) == arguments:
            return "open", f"{memory}, copied by argument {made.copied} ({why})"
        return "FAIL", f"it stands in MAY_COPY for the arguments {sorted(arguments)}, and copies {made.copied or 'nothing'}"
    return "ok  ", memory


def main():
    begin = time.monotonic()
    part = sys.argv[2] if len(sys.argv) > 2 else ""
    cases = sorted(p.parent for p in Path(sys.argv[1]).glob("*/module.mlir") if part in p.parent.name)
    texts = {c: (c / "module.mlir").read_text() for c in cases}
    chips = {c: int(re.search(r"mhlo\.num_replicas = (\d+)", texts[c])[1]) for c in cases}
    left_out = [c for c in cases if chips[c] not in BY_CHIPS]
    asked = [c for c in cases if chips[c] in BY_CHIPS]
    pinned = calls.pinned()
    for n in set(chips[c] for c in asked):
        BY_CHIPS[n].devices()  # libtpu is loaded here, once: two threads that both load it fail
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("CORAL_AT_ONCE", 6))) as pool:
        said = dict(zip(asked, pool.map(lambda c: compiled(texts[c], BY_CHIPS[chips[c]], pinned, c.name in MAY_COPY), asked)))
    count = {"ok  ": 0, "open": 0, "FAIL": 0}
    for case in asked:
        how, words = verdict(case.name, said[case], texts[case])
        count[how] += 1
        print(f"{how} {case.name}: {GENERATION}-{chips[case]}, {words}", flush=True)
    for name in sorted((MAY_COPY.keys() | NOT_COMPILED.keys()) - {c.name for c in cases}):
        if part in name:
            count["FAIL"] += 1
            print(f"FAIL {name}: it is on a list, and no test writes it")
    uncaught = 0
    if asked:
        # The control: the same reading, and a number of a type that the chips do not have.
        planted = texts[asked[0]].replace('  "func.return"', '  %planted = "stablehlo.constant"() <{value = dense<0> : tensor<i3>}> : () -> tensor<i3>\n  "func.return"', 1)
        made = compiled(planted, BY_CHIPS[chips[asked[0]]], pinned)
        uncaught = not isinstance(made, str)
        print("FAIL control: a text with an i3 was compiled" if uncaught else f"control, refused as it should be: {made}")
    for case in left_out:
        print(f"left out {case.name}: no target has {chips[case]} chips")
    print(f"in {time.monotonic() - begin:.0f} s: {sum(not isinstance(m, str) for m in said.values())} of {len(cases)} cases compiled, {len(left_out)} left out; {count['open']} on a list, {count['FAIL']} red")
    return 1 if count["FAIL"] or uncaught or not asked else 0


if __name__ == "__main__":
    sys.exit(main())
