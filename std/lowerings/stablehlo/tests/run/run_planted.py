"""Changes the text of a case of the choice over all chips (src/emit/lists/tests.rs) in one place and asks that its numbers come out wrong: a control of the case, not of the emitter.

    run_planted.py FOLDER/lists-chosen-nothing-behind

Exit code 0: the text as it is gives its numbers, and each change is seen."""
import re
import sys
import tempfile
from pathlib import Path

import run_cases


def step(text, name, nth=0):
    """The `nth` line of operation `name`: the match, its result, its first operand, and the types of both."""
    lines = list(re.finditer(r'^  (%\w+) = "stablehlo\.' + name + r'"\((%\w+)[^\n]*: \((tensor<[^>]*>)[^\n]*\) -> (tensor<[^>]*>)\n', text, re.M))
    return lines[nth]


def before(text, at, more, value):
    """`more` in front of the line `at`, whose operand is then `value`."""
    return text[: at.start()] + more + at[0].replace(f"({at[2]}", f"({value}", 1) + text[at.end() :]


def behind(text, at, more, value):
    """`more` behind the line `at`; all that read its result read `value`."""
    return text[: at.end()] + more + re.sub(re.escape(at[1]) + r"\b", value, text[at.end() :])


def from_another(of, kind, to):
    """Chips 2 and 5 have each other's `of`."""
    pairs = [[c, {2: 5, 5: 2}.get(c, c)] for c in range(8)]
    return f'  {to} = "stablehlo.collective_permute"({of}) <{{source_target_pairs = dense<{pairs}> : tensor<8x2xi64>}}> : ({kind}) -> {kind}\n'


def turned(of, kind, to):
    """The parts of `of`, its dimension 1, from the last to the first."""
    return f'  {to} = "stablehlo.reverse"({of}) <{{dimensions = array<i64: 1>}}> : ({kind}) -> {kind}\n'


def parts_exchanged(text):
    """Chips 2 and 5 send each other's lists, so the parts stand at each other's places."""
    at = step(text, "all_to_all")
    return before(text, at, from_another(at[2], at[3], "%p0"), "%p0")


def higher_part_first(text):
    """The cut sees the parts from the last to the first, and its words are turned back: only which of equal scores goes first is another."""
    there = step(text, "all_to_all")
    lists = next(m for m in re.finditer(r'^  (%\w+) = "stablehlo\.reshape"\((%\w+)[^\n]*: \((tensor<[^>]*>)\) -> (tensor<[^>]*>)\n', text, re.M) if m[2] == there[1])
    text = behind(text, lists, turned(lists[1], lists[4], "%p0"), "%p0")
    words = step(text, "transpose", -1)
    return before(text, words, turned(words[2], words[3], "%p1"), "%p1")


def piece_left_out(text):
    """Chip 3 sends zeros, so its part has no entry."""
    at = step(text, "all_to_all")
    kind = at[3]
    more = f"""  %o0 = "stablehlo.replica_id"() : () -> tensor<ui32>
  %o1 = "stablehlo.constant"() <{{value = dense<3> : tensor<ui32>}}> : () -> tensor<ui32>
  %o2 = "stablehlo.compare"(%o0, %o1) <{{comparison_direction = #stablehlo<comparison_direction EQ>}}> : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  %o3 = "stablehlo.constant"() <{{value = dense<0.0> : {kind}}}> : () -> {kind}
  %o4 = "stablehlo.select"(%o2, %o3, {at[2]}) : (tensor<i1>, {kind}, {kind}) -> {kind}
"""
    return before(text, at, more, "%o4")


def rows_to_another(text):
    """The choices of chips 2 and 5 stand at each other's rows."""
    at = step(text, "all_gather", -1)
    return before(text, at, from_another(at[2], at[3], "%p0"), "%p0")


PLANTED = [("as it is", lambda text: text), ("two parts exchanged", parts_exchanged), ("a tie given to the higher part", higher_part_first), ("one chip's piece left out", piece_left_out), ("rows of one chip at another's", rows_to_another)]


def main():
    case = Path(sys.argv[1])
    chips, tolerance, donated, given, wanted = run_cases.read(case / "io.txt")
    text, wrong = (case / "module.mlir").read_text(), 0
    for name, change in PLANTED:
        with tempfile.TemporaryDirectory() as folder:
            changed = change(text)
            assert (changed == text) == (name == "as it is"), name
            (Path(folder) / "module.mlir").write_text(changed)
            said = run_cases.compare(run_cases.run(run_cases.compiled(Path(folder), chips), chips, donated, given), wanted, tolerance)
        right = isinstance(said, float)
        good = right == (name == "as it is")
        wrong += not good
        print(f"{'ok' if good else 'NOT SEEN'}: {name}: {'its numbers' if right else said}")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
