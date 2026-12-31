#!/usr/bin/env python3
"""The script of .github/workflows/pr-title.yml, taken out of that file, on good and bad titles; none of them is run as a command."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / ".github/workflows/pr-title.yml"
GOOD = (
    "feat: serve Qwen on one H100",
    "fix(runtime): release pages when a request is cancelled",
    "proof(core/theorems): close the last case",
    "perf(h100-fp8)!: join small launches",
    "refactor!: one form of a plan",
    "test: x",
    "docs(readme.md): name the pinned toolchain",
    "ci: check pull request titles",
    "build: pin rustup",
    "chore(deps_2): bump tokio",
    "style: sort imports",
    "revert: feat: serve Qwen on one H100",
    "fix: a colon: inside, #12 and (brackets)",
    "fix: caf\u00e9 \u2192 \u6a21\u578b",
    "fix: keep $(touch ran) and `touch ran` as text",
    "fix: \"quotes\" 'and' \\ ; touch ran | & > ran * ~ ${HOME}",
    "fix: ::error::no command ##[error]no command",
)
BEGIN, TYPE, SCOPE, SPACE = "does not begin with a type", "The type is not in the list", "The scope is one word", "one space and a summary"
BAD = {
    "": BEGIN,
    "Serve Qwen on one H100": BEGIN,
    "fix the cache": BEGIN,
    ": no type": BEGIN,
    " fix: a space in front": BEGIN,
    "fix : a space before the colon": BEGIN,
    "(core): a scope alone": BEGIN,
    "fix!(core): the mark before the scope": BEGIN,
    "fix(core: an open bracket": BEGIN,
    "$(touch ran): x": BEGIN,
    "`touch ran`: x": BEGIN,
    "\"; touch ran; \"": BEGIN,
    "'; touch ran; '": BEGIN,
    "::add-mask::x": BEGIN,
    "Fix: a capital": TYPE,
    "FEAT(core): capitals": TYPE,
    "feature: not a type": TYPE,
    "fixes: nearly a type": TYPE,
    "wip: unknown": TYPE,
    "fix(): an empty scope": SCOPE,
    "fix(Core): a capital scope": SCOPE,
    "fix(two words): a scope of two words": SCOPE,
    "fix($(touch ran)): x": BEGIN,
    "fix($HOME): x": SCOPE,
    "fix:no space": SPACE,
    "fix:": SPACE,
    "fix: ": SPACE,
    "fix:  two spaces": SPACE,
    "fix(core)!:x": SPACE,
    "fix: ends with a space ": "ends with a space",
    "fix: a\nsecond line": "a line break",
    "fix: x\n$(touch ran)": "a line break",
    "x\nfix: the form on the second line": "a line break",
    "fix: a\ttab": "a line break",
    'Revert "feat: serve Qwen on one H100"': "Write revert: and then the old title",
}


class Title(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = FILE.read_text(encoding="utf-8")
        [body] = re.findall(r"^        run: \|\n((?:          .*\n|\n)+)", cls.text, re.M)
        cls.script = textwrap.dedent(body)

    def ask(self, title: str) -> tuple[int, str]:
        """As GitHub's `shell: bash` runs it, in an empty folder, which has to stay empty."""
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as at:
            (script := Path(d, "script.sh")).write_text(self.script, encoding="utf-8")
            p = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)], cwd=at, env={"PATH": os.environ["PATH"], "HOME": at, "TITLE": title},
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
            self.assertEqual(os.listdir(at), [], f"{title!r} was run")
            self.assertEqual(p.stderr, "", title)
            return p.returncode, p.stdout

    def test_good(self):
        for title in GOOD:
            with self.subTest(title):
                code, said = self.ask(title)
                self.assertEqual((code, len(said.splitlines())), (0, 1), said)

    def test_bad(self):
        for title, why in BAD.items():
            with self.subTest(title):
                code, said = self.ask(title)
                self.assertEqual(code, 1, said)
                self.assertIn(why, said.splitlines()[0])
                self.assertIn("Example: fix(runtime): ", said)

    def test_the_example_and_the_types_that_it_names_are_good(self):
        said = self.ask("x")[1]
        [example] = re.findall(r"^Example: (.+)$", said, re.M)
        [types] = re.findall(r"^Types: ([a-z ]+)\.", said, re.M)
        self.assertEqual(types.split(), "feat fix proof perf refactor test docs ci build chore style revert".split())
        for title in (example, *(f"{t}: x" for t in types.split())):
            self.assertEqual(self.ask(title)[0], 0, title)

    def test_the_title_comes_by_the_environment_alone_and_nothing_else_is_there(self):
        self.assertEqual(re.findall(r"^ +(.*github\.event\.pull_request\.title.*)$", self.text, re.M), ["TITLE: ${{ github.event.pull_request.title }}"])
        self.assertNotIn("${{", self.script)
        self.assertNotIn("uses:", self.text)
        self.assertIn("\n    types: [opened, edited, reopened, synchronize]\n", self.text)
        self.assertIn("\n    permissions:\n      contents: none\n", self.text)


if __name__ == "__main__":
    unittest.main()
