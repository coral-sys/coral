"""Lint controls: class CrossCratePaths (run by tools/test_lint.py; shared harness in lint_harness.py). Which files may name a file of another crate by a
path: config/lint-rules/cross-crate-paths.toml, a list that only shrinks."""

from __future__ import annotations

import os
import subprocess
import tomllib

from lint_harness import CAP_BASE_ENV, WS, Base, crate_path, rule_config, rule_of

RULE = "cross-crate-paths"
RULE_FILE = f"config/lint-rules/{RULE}.toml"
LISTED = crate_path("coral-runtime-root-session", "tests/gate_stays.rs")
OTHER = crate_path("coral-runtime-executor", "src/lib.rs")


def grown(now: dict[str, int], base: dict[str, int] | None) -> int:
    """By how many places the list `now` is longer than the base's; 0 when it is not, or when the base has no such list."""
    return 0 if base is None else max(0, sum(now.values()) - sum(base.values()))


def counts_at(base: str) -> dict[str, int] | None:
    """The list at revision `base`, None when that revision has no such rule. An unreadable revision fails."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(WS), *args], capture_output=True, text=True, check=True).stdout
    if not git("ls-tree", "--name-only", base, f"./{RULE_FILE}").strip():
        return None
    return tomllib.loads(git("show", f"{base}:./{RULE_FILE}"))["ast"]["rules"][RULE]["counts"]


class CrossCratePaths(Base):
    def test_a_file_that_is_not_listed_is_refused(self):
        for text in self.cases([
            '#[path = "../../serving/src/stream.rs"]\nmod planted;\n',
            'const PLANTED: &str = include_str!("../../serving/src/stream.rs");\n',
            '#[cfg(test)]\n#[path = "../../serving/src/stream.rs"]\nmod planted;\n',
        ]):
            with self.subTest(text):
                self.t.append(OTHER, text)
                self.refused(f"{OTHER}:", "../../serving/src/stream.rs")

    def test_one_more_in_a_listed_file_is_refused(self):
        self.t.append(LISTED, '#[path = "../../serving/tests/support/planted.rs"]\nmod planted;\n')
        self.refused(f"{LISTED}:", "the file holds 2 findings, `counts` allows 1")

    def test_one_fewer_asks_for_the_lower_number(self):
        self.t.edit(LISTED, '#[path = "../../serving/tests/support/gate_lines.rs"]\n', "")
        self.refused(f"`counts` allows `{LISTED}` 1 finding(s)", "it holds 0")

    def test_what_is_no_file_of_another_crate_passes(self):  # positive control
        self.t.append(OTHER, '// "../../serving/src/stream.rs" in a comment\nconst PLANTED: [&str; 2] = ["../src/lib.rs", "../../serving/README.md"];\n')
        self.assertEqual(self.found(), [])

    def test_the_list_only_shrinks(self):
        now = rule_config(RULE)["counts"]
        base = os.environ.get(CAP_BASE_ENV, "")
        self.assertEqual(grown(now, counts_at(base) if base else None), 0, f"{RULE_FILE}: the sum of `counts` only falls")
        with self.assertRaises(subprocess.CalledProcessError):
            counts_at("no-such-revision")

    def test_a_longer_list_is_seen(self):
        had = {"a.rs": 2, "b.rs": 1}
        for now, more in (({"a.rs": 3, "b.rs": 1}, 1), (had | {"c.rs": 2}, 2), ({"a.rs": 2, "renamed.rs": 1}, 0), ({"a.rs": 1}, 0)):
            self.assertEqual(grown(now, had), more, now)
        self.assertEqual(grown(had, None), 0, "the change that brings the list in")

    def found(self) -> list[str]:
        """Every finding of the run, unfiltered: a plant that does not parse is one too."""
        self.t.whole = True  # an entry of `counts` names a file that the plant does not touch
        return self.new_findings((RULE,))

    def refused(self, *words: str) -> None:
        """The rule, and nothing else, refuses the plant, in one line with all of `words`."""
        found = self.found()
        self.assertEqual({rule_of(e) for e in found}, {RULE}, found)
        self.assertTrue(any(all(w in e for w in words) for e in found), found)
