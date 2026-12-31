"""Lint controls: class ArchiveReads (run by tools/test_lint.py; shared harness in lint_harness.py). A crate whose archive is to be whole
(tools/publish.py, WHOLE) reads no file by a path that climbs out of its folder: config/lint-rules/archive-reads.toml."""

from __future__ import annotations

from lint_harness import Base, crate_path, rule_config, rule_of

RULE = "archive-reads"
COUNTED = crate_path("coral-server-command", "src/tests.rs")
OUT = "../../../models/configs/gemma3_27b.config.json"
READS = (
    f'const PLANTED: &str = include_str!("{OUT}");\n',
    f'#[cfg(test)]\n#[path = "{OUT}"]\nmod planted;\n',
    'const PLANTED_TOO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/configs");\n',
    'fn planted() -> std::path::PathBuf { std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/configs") }\n',
)


class ArchiveReads(Base):
    def test_a_read_out_of_the_crate_is_refused(self):
        """Each form of a read, in each of the crates."""
        import publish  # here, not at the top: test_lint.py would take it for read by every control, and an edit of publish.py would run them all
        for name in self.cases(publish.WHOLE):
            with self.subTest(name=name):
                at = crate_path(name, "src/lib.rs")
                self.t.append(at, "".join(READS))
                found = self.refused(f"{at}:", "../")
                self.assertEqual(len(found), len(READS), found)

    def test_one_more_in_the_counted_file_is_refused(self):
        self.t.append(COUNTED, READS[0])
        self.refused(f"{COUNTED}:", "the file holds 5 findings, `counts` allows 4")

    def test_what_is_no_read_out_of_the_crate_passes(self):  # positive control
        """A comment, a path that stays in the crate, and a crate that is not asked."""
        for name, text in self.cases([("coral-server-startup", f'// include_str!("{OUT}")\nconst PLANTED: &str = "tests/data/../x and ..";\n'),
                                      ("coral-runtime-executor", READS[0])]):
            with self.subTest(name=name):
                self.t.append(crate_path(name, "src/lib.rs"), text)
                self.assertEqual(self.found(), [])

    def test_the_rule_names_the_folders_of_the_crates(self):
        import publish
        self.assertEqual(sorted(rule_config(RULE)["include"]), sorted(f"{crate_path(n)}/**" for n in publish.WHOLE))

    def found(self) -> list[str]:
        """Every finding of the run, unfiltered: a plant that does not parse is one too."""
        self.t.whole = True  # the entry of `counts` names a file that the plant does not touch
        return self.new_findings((RULE,))

    def refused(self, *words: str) -> list[str]:
        """The rule, and nothing else, refuses the plant, in one line with all of `words`."""
        found = self.found()
        self.assertEqual({rule_of(e) for e in found}, {RULE}, found)
        self.assertTrue(any(all(w in e for w in words) for e in found), found)
        return found
