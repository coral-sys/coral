#!/usr/bin/env python3
"""could_be_proved.py: a request that grows the trusted code says in its text how much of that could be proved, and why the rest is not."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cap_delta  # noqa: E402
import could_be_proved as c  # noqa: E402

LIST = "coral/config/lint-rules/tcb-inventory.toml"
SAYS = '[ast.rules.tcb-inventory]\ninclude = ["t/src/**"]\nexclude = ["t/src/off.rs"]\n'
GOOD = "could-be-proved: 1 lines, why not: the other two call the vendor's library"
SIZE = {"non_test": 12, "total": 16}


def body_env(body: str | None, **more: str) -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in ("CORAL_PR", "GH_TOKEN", "CORAL_PR_BODY", "CORAL_LINT_SIGNS")} | ({} if body is None else {"CORAL_PR_BODY": body}) | more


class Repo(unittest.TestCase):
    """main has a trusted file of three code lines and this rule; the request adds three to it, one of them inside a `verus!`."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.top = Path(d.name).resolve()
        self.git("init", "-q", "-b", "main")
        self.old = self.commit({LIST: SAYS, "coral/t/src/lib.rs": "fn a() {}\n// words\nverus! {\n}\n"})
        self.base = self.commit({"coral/tools/could_be_proved.py": "the rule\n"})
        self.git("checkout", "-q", "-b", "request")
        self.head = self.commit({"coral/t/src/lib.rs": "fn a() {}\n// words\nfn b() {}\nfn c() {}\nverus! {\n// more words\nfn p() {}\n}\n"})

    def git(self, *a: str) -> str:
        return subprocess.run(["git", "-C", str(self.top), "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, files: dict[str, str | None]) -> str:
        for f, text in files.items():
            (self.top / f).parent.mkdir(parents=True, exist_ok=True)
            (self.top / f).unlink() if text is None else (self.top / f).write_text(text)
        self.git("add", "-A"), self.git("commit", "-qm", "x")
        return self.git("rev-parse", "HEAD")

    def asked(self, body: str | None, base: str = "main") -> tuple[int, str]:
        """What the first seconds of a check say."""
        out = io.StringIO()
        with mock.patch.dict(os.environ, body_env(body), clear=True), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = c.main(["--workspace", str(self.top / "coral"), "--base", base])
        return rc, out.getvalue()

    def gate(self, body: str | None, grows: int = 3, **more: str) -> tuple[bool, str]:
        """What the size gate says for a growth that it measured."""
        with mock.patch.dict(os.environ, body_env(body, **more), clear=True):
            ok, lines = cap_delta.says_why(self.top / "coral", "main", grows, body, "the text")
        return ok, "\n".join(lines)


class TheLine(Repo):
    def test_control_a_growth_without_the_line_is_refused_with_the_line_to_copy(self):
        for says in (self.asked("Adds a call."), self.gate("Adds a call.")):
            self.assertIn(says[0], (1, False), says)
            self.assertIn("error[could-be-proved]: the trusted code grows, and the text", says[1])
            self.assertIn("no push is needed: `could-be-proved: <N> lines, why not: <words>`", says[1])
        self.assertIn("N from 0 to 3", self.gate("")[1])

    def test_a_good_line_passes_in_any_dress_and_so_does_none_at_all_with_its_reason(self):
        for body in (GOOD, f"Words.\r\n`{GOOD}`\r\n", "could-be-proved: 0 lines, why not: each is a contract that people read", "could-be-proved: 3 lines, why not: the proof comes with the next request"):
            self.assertEqual((self.asked(body)[0], self.gate(body)[0]), (0, True), body)

    def test_control_more_lines_than_the_growth_no_reason_another_form_and_two_lines_are_refused(self):
        for body, why in ((GOOD.replace("1 lines", "4 lines"), "4 lines are more than the 3 by which the trusted code grows"), ("could-be-proved: 0 lines, why not:", "gives no reason"), ("could-be-proved: 0 lines, why not: -", "gives no reason"),
                          ("could-be-proved: 2", "does not have the form"), ("could-be-proved: -1 lines, why not: a vendor's call", "does not have the form"), (f"{GOOD}\n{GOOD}", "has 2 lines that say")):
            ok, said = self.gate(body)
            self.assertFalse(ok, body)
            self.assertIn(why, said)
        self.assertEqual(self.asked(GOOD.replace("1 lines", "4 lines"))[0], 0)  # the first seconds count roughly, so they hold no number against the line

    def test_control_a_line_for_another_merge_does_not_count(self):
        late = f"Words.\nlate-sign: {self.head}\n{GOOD}\n"
        self.assertEqual((self.asked(late)[0], self.gate(late)[0]), (1, False))

    def test_a_shrink_tests_alone_and_files_off_the_list_ask_nothing(self):
        self.assertEqual(self.gate("", 0), (True, ""))
        self.assertEqual(self.gate("", -5), (True, ""))
        test = "fn a() {}\n// words\nverus! {\n}\n#[cfg(test)]\nmod tests {\n    fn t() { let x = \"}\"; }\n    fn u() {}\n}\n"
        for files in ({"coral/t/src/lib.rs": "fn a() {}\n"}, {"coral/t/src/lib.rs": test}, {"coral/t/src/more_tests.rs": "fn t() {}\n", "coral/t/src/off.rs": "fn o() {}\n", "coral/u.rs": "fn u() {}\n"}):
            self.git("checkout", "-q", "-B", "request", "main")
            self.commit(files)
            self.assertEqual(self.asked("Words."), (0, ""), files)

    def test_a_request_whose_head_is_older_than_the_rule_is_not_asked_in_the_merge_that_a_check_makes_either(self):
        self.git("checkout", "-q", "-B", "request", self.old)
        self.commit({"coral/t/src/lib.rs": "fn a() {}\nfn b() {}\nfn c() {}\n// words\nverus! {\n}\n"})
        self.assertEqual((self.asked("Words."), self.gate("Words.")), ((0, ""), (True, "")))
        self.git("checkout", "-q", "main"), self.git("merge", "-q", "--no-ff", "-m", "the check's", "request")
        self.assertEqual((self.asked("Words.", self.base)[0], cap_delta.says_why(self.top / "coral", self.base, 2, "Words.", "x")), (0, (True, [])))
        self.git("checkout", "-q", "-B", "newer", self.head)  # control: the same merge of a head that has the rule
        self.git("checkout", "-q", "-B", "check", self.base), self.git("merge", "-q", "--no-ff", "-m", "the check's", "newer")
        self.assertEqual(self.asked("Words.", self.base)[0], 1)

    def test_a_text_that_is_mended_needs_no_new_head_and_no_second_check(self):
        """In the check before the merge the gate does not go red by the line, so the check that runs counts; the first seconds say it, and at the same head they are content once the line is there."""
        ok, said = self.gate("Adds a call.", CORAL_LINT_SIGNS="advisory")
        self.assertTrue(ok, said)
        self.assertIn("note[could-be-proved]: the trusted code grows, and the text", said)
        self.assertNotIn("error[", said)
        self.assertEqual(self.asked("Adds a call.")[0], 1)
        self.assertEqual((self.asked(f"Adds a call.\n{GOOD}")[0], self.git("rev-parse", "HEAD")), (0, self.head))

    def test_a_text_that_nobody_can_read_is_said_and_not_judged_here(self):
        ok, said = self.gate(None)
        self.assertTrue(ok)  # the growth itself is refused then, by growth_verdict
        self.assertIn("the text is not read", said)
        self.assertEqual(self.asked(None), (0, ""))


class TheAddedLines(Repo):
    def test_what_stands_inside_a_verus_block_is_said_by_file_and_judged_by_nothing(self):
        self.assertEqual(c.grown(self.top / "coral", "main"), (3, {"coral/t/src/lib.rs": (3, 1)}))
        ok, said = self.gate(GOOD)
        self.assertTrue(ok)
        self.assertIn("1 of 3 added lines stand inside a `verus!` in files that the list of trusted code counts:\n  1 of 3 in coral/t/src/lib.rs", said)
        self.commit({"coral/t/src/lib.rs": "fn a() {}\nfn b() {}\n// words\nverus! {\n}\n"})
        self.assertIn("none stands inside a `verus!`", self.gate(GOOD, 1)[1])

    def test_words_and_texts_with_brackets_end_no_block(self):
        code, inside = c.shape('verus! {\n// }\nfn a() { "}" }\n}\nfn b() {}\n#[cfg(test)]\nuse x;\nfn d() {}\n')
        self.assertEqual((code, inside), ([True, False, True, True, True, False, False, True, False], [True, True, True, True, False, False, False, False, False]))


if __name__ == "__main__":
    unittest.main()
