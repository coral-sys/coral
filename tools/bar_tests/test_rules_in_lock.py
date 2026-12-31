"""tools/needs_sign.py: an edit of the rules that hold trusted calls and words asks where it lets something through that was refused, and at no other edit.
Run by tools/test_bar.py.

These rules say who may call what a trust assumption counts on, who makes a device, and where a word may stand that tells Verus something. Main edits them many times a day,
mostly when a file moves, so the guard reads what an edit lets through (`rule_asks`). The cases that must not ask are beside those that must. That the guard
reads each rule of this tree is asked in test_rules_of_this_tree.py, which every edit of a rule runs."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import needs_sign

# Built, not written out: a config's name in a test makes the bar run the whole file at each edit of it.
AT = "coral/config/" + "lint-rules/"
CALLS, WORDS, PICKS, ROWS = (f"{AT}{name}.toml" for name in ("send-call" + "site", "tc" + "b-words", "cho" + "ose", "tc" + "b-rows"))
ALL = needs_sign.ALL_RULES
ENGINE, SHELL, VENDOR, TRUSTED = "std/engine/src/lib.rs", "std/shell/src/lib.rs", "std/open/card/src/vendor.rs", "core/bytes/src/lib.rs"
BASE = {
    needs_sign.INVENTORY: '[ast.rules.tcb-inventory]\ninclude = ["core/bytes/**"]\nexclude = []\n',
    ALL: f'include = ["{AT[6:-1]}"]\n[ast]\n# test code\ntest_files = ["**/tests.rs", "tests/hardware/**"]\n',
    CALLS: '# who sends\n[ast.rules.send]\nkind = "restricted_constructors"\nexclude = ["tests/hardware/**"]\nledger = { file = "rows", key_column = "Function" }\nconstructors = [\n'
           f'  {{ name = "Card::send", type = "Card", function = "send", home = ["core/bytes/**"], allow = ["{ENGINE}"] }},\n  {{ name = "old_send", function = "old_send", allow = [] }},\n]\n',
    WORDS: '[ast.rules.words]\nkind = "tcb_boundary"\nforbid = ["external_body", "unsafe"]\nabsent = ["assume"]\nexclude = [\n  "core/bytes/src/**",  # bindings\n]\ntests = true\nreason = "outside"\n',
    PICKS: f'[ast.rules.picks]\nkind = "quarantined_syntax"\npatterns = ["choose|"]\nmodes = ["spec", "exec"]\nallow = [\n  {{ file = "{ENGINE}", item = "step" }},\n]\n',
    ROWS: '[ast.rules.rows]\nkind = "named_items"\ninclude = ["core/bytes/**", "core/more/**"]\nregistry = { dir = "rows", columns = ["Items"] }\nbaseline = [\n]\n',
    f"coral/{TRUSTED}": "pub fn send() {}\n",
    f"coral/{ENGINE}": "spec fn step() -> int { 1 }\n",
    f"coral/{VENDOR}": "fn open() {}\nfn old_send() {}\n",
}


class RulesInLock(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="rules-in-lock."))
        self.addCleanup(shutil.rmtree, self.d)
        subprocess.run(["git", "init", "-q", str(self.d)], check=True)
        self.base = self.commit(BASE)

    def commit(self, files: dict[str, str | None]) -> str:
        """A commit of BASE with `files` in place of its own; None: the file is not there."""
        for path in self.d.iterdir():
            if path.name != ".git":
                shutil.rmtree(path)
        for f, text in {**BASE, **files}.items():
            if text is not None:
                (self.d / f).parent.mkdir(parents=True, exist_ok=True)
                (self.d / f).write_text(text)
        git = ["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "c", "--allow-empty"], check=True)
        return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    def said(self, files: dict[str, str | None]) -> dict[str, str]:
        """{each file of rules that asks: why}, through the lock as the lander reads it."""
        head = self.commit(files)
        changed = needs_sign.changed_files(self.d, self.base, head)
        self.assertEqual({f for f in changed if f.startswith(AT) and not needs_sign.PREMISE_PATHS.search(f)}, set(), "the lander would not measure this change")
        asks, listed = needs_sign.lock_changes(self.d, self.base, head, changed)
        self.assertEqual([f for f in listed if needs_sign.RULES.search(f)], [])
        return {f: needs_sign.input_why(self.d, self.base, head, f) for f in asks if needs_sign.RULES.search(f)}

    def edit(self, f: str, a: str, b: str) -> dict[str, str]:
        self.assertEqual(BASE[f].count(a), 1, (f, a))
        return {f: BASE[f].replace(a, b)}

    def test_a_sign_for_one_edit_is_none_for_another(self):
        """The lander carries a sign to a head whose digests are those of the signed one, so two edits that let different things through may not have one."""
        for f, a, one, two in ((CALLS, 'type = "Card"', 'type = "Cart"', 'type = "Any"'), (WORDS, '"tcb_boundary"', '"other"', '"none"'), (CALLS, '"Function"', '"Other"', '"Third"'),
                               (CALLS, "constructors = [", 'include = ["std/**"]\nconstructors = [', 'include = ["std/x.rs"]\nconstructors = ['), (WORDS, "[ast.rules.words]", "[ast\n", "[ast.x\n"),
                               (CALLS, f'["{ENGINE}"]', f'["{ENGINE}", "{SHELL}"]', f'["{ENGINE}", "std/other.rs"]')):
            with self.subTest(f, one=one, two=two):
                got = []
                for b in (one, two, one):
                    head = self.commit(self.edit(f, a, b))
                    got.append(needs_sign.lock_changes(self.d, self.base, head, needs_sign.changed_files(self.d, self.base, head))[0][f])
                self.assertNotEqual(got[0], got[1])
                self.assertEqual(got[0], got[2])  # control: the same edit in another commit

    def test_one_fn_that_moved_explains_one_row(self):
        rows = "".join(f'  {{ file = "std/{x}.rs", item = "step" }},\n' for x in "ab")
        got = self.said(self.edit(PICKS, f'  {{ file = "{ENGINE}", item = "step" }},\n', rows) | {f"coral/{ENGINE}": "fn f() {}\n", "coral/std/a.rs": BASE[f"coral/{ENGINE}"], "coral/std/b.rs": "spec fn step() {}\n"})
        self.assertIn("std/b.rs", got.get(PICKS, ""))

    def test_the_line_of_a_call_that_is_not_ours_asks(self):
        """`transmute` has no fn here at all, and still can be called."""
        line = '  { name = "transmute", function = "transmute", allow = [] },\n'
        with_it = self.commit({CALLS: BASE[CALLS].replace("constructors = [\n", "constructors = [\n" + line)})
        self.assertIn("transmute no more", str(needs_sign.rule_asks(self.d, with_it, self.base)))

    def test_what_a_rule_lets_through_asks(self):
        two = '  { name = "old_send", function = "old_send", allow = [] },\n'
        for f, a, b, why in ((ALL, '"**/tests.rs"', f'"**/tests.rs", "{SHELL}"', f"`test_files` has {SHELL}"), (ALL, '"**/tests.rs"', f'"**/tests.rs", "{TRUSTED}"', f"`test_files` has {TRUSTED}"),
                             (ALL, f'include = ["{AT[6:-1]}"]', "include = []", "no more"), (ALL, f'include = ["{AT[6:-1]}"]\n', "", "`include` has"), (ALL, "[ast]", "[ast]\ntest_features = ['live']", "`test_features` is another one"),
                             (ALL, "[ast]", "strict = false\n[ast]", "`strict` is another one"), (ALL, '"tests/hardware/**"]\n', '"tests/hardware/**"]\n[ast.rules.send]\nkind = "none"\n', "`rules` is another one"),
                             (CALLS, f'allow = ["{ENGINE}"]', f'allow = ["{ENGINE}", "{SHELL}"]', f"send: Card::send: `allow` has {SHELL}"),
                             (CALLS, 'home = ["core/bytes/**"]', 'home = ["core/bytes/**", "std/**"]', "`home` has std/**"),
                             (CALLS, 'home = ["core/bytes/**"]', 'home = ["core/bytes/**", "std/open/card/src/**"]', "`home` has std/open/card/src/**"),
                             (CALLS, 'allow = []', f'allow = ["{SHELL}"]', f"old_send: `allow` has {SHELL}"),
                             (CALLS, '["tests/hardware/**"]', '["tests/hardware/**", "std/shell/**"]', "`exclude` has std/shell/**"),
                             (CALLS, 'type = "Card"', 'type = "Cart"', "`type` is another one"), (CALLS, '"Function"', '"Other"', "`ledger` is another one"),
                             (CALLS, 'ledger = { file = "rows", key_column = "Function" }\n', "", "`ledger` is another one"),
                             (CALLS, two, two + two, "`constructors` has two of one name"),
                             (CALLS, "constructors = [", 'include = ["core/**"]\nconstructors = [', "`include` is new"), (CALLS, "constructors = [", 'skip = ["std/**"]\nconstructors = [', "`skip` has std/**"),
                             (WORDS, '["external_body", "unsafe"]', '["external_body"]', "`forbid` has unsafe no more"), (WORDS, '["assume"]', "[]", "`absent` has assume no more"),
                             (WORDS, "tests = true", "tests = false", "`tests` is another one"), (WORDS, "tests = true\n", "", "`tests` is another one"), (WORDS, "# bindings\n", f'# bindings\n  "{SHELL}",\n', f"`exclude` has {SHELL}"),
                             (WORDS, '"tcb_boundary"', '"other"', "`kind` is another one"),
                             (PICKS, '["spec", "exec"]', '["spec"]', "`modes` has exec no more"), (PICKS, '["choose|"]', "[]", "`patterns` has choose| no more"),
                             (PICKS, '"step" },\n', f'"step" }},\n  {{ file = "{ENGINE}", item = "other" }},\n', "other"),
                             (PICKS, f'file = "{ENGINE}"', f'file = "{SHELL}"', SHELL),  # `step` still stands in the engine
                             (ROWS, ', "core/more/**"', "", "`include` has core/more/** no more"), (ROWS, "baseline = [\n", 'baseline = [\n  "a::b",\n', "`baseline` has a::b"), (ROWS, 'dir = "rows"', 'dir = "x"', "`registry` is another one")):
            with self.subTest(f, edit=a, to=b):
                got = self.said(self.edit(f, a, b))
                self.assertEqual([*got], [f])
                self.assertIn(why, got[f])

    def test_each_rule_on_what_is_taken_as_given_asks(self):
        """By its file's name: a word less, or a place more, asks; a word more does not."""
        for name in ("axioms" + "-at-home", "en" + "ds", "no-assume" + "-new", "no-self" + "-trust", "no-verifier" + "-external", "type-invariant" + "-construction", "uninterp" + "-outside-tcb"):
            f = f"{AT}{name}.toml"
            with self.subTest(name):
                self.assertTrue((Path(__file__).resolve().parents[3] / f).is_file(), "no rule of this tree has that name")
                text = BASE[WORDS].replace("rules.words", f"rules.{name}")
                was = self.commit({f: text})
                asks = lambda now: needs_sign.rule_asks(self.d, was, self.commit({f: now})).get(f, [])  # noqa: B023, E731
                self.assertIn("`forbid` has unsafe no more", str(asks(text.replace(', "unsafe"]', "]"))))
                self.assertIn(f"`exclude` has {SHELL}", str(asks(text.replace("# bindings\n", f'# bindings\n  "{SHELL}",\n'))))
                self.assertEqual(asks(text.replace(', "unsafe"]', ', "unsafe", "admit()"]')), [])
                self.assertRegex(f, needs_sign.PREMISE_PATHS)

    def test_a_rule_on_the_names_in_a_text_asks(self):
        """All that refuses an old name in a comment or page: a change may not drop the rule, or except a name, and bring the name back unasked."""
        text = '[ast.rules.texts]\nkind = "names_in_text"\nfiles = ["a/**"]\nknown = ["Kept"]\nnot_code = ["planted/**"]\n'
        for name in ("type-names", "fn-names", "packages"):
            f = f"{AT}{name}-in" + "-text.toml"
            with self.subTest(name):
                was = self.commit({f: text})
                asks = lambda now: needs_sign.rule_asks(self.d, was, self.commit({f: now})).get(f, [])  # noqa: B023, E731
                self.assertIn("rule texts is gone", str(asks(None)))
                self.assertIn("`known` has Old", str(asks(text.replace('["Kept"]', '["Kept", "Old"]'))))
                # a file of `not_code` counts for nothing as code: with one fewer more words are code, and with one more fewer are
                self.assertIn("`not_code` has planted/** no more", str(asks(text.replace('not_code = ["planted/**"]', "not_code = []"))))
                self.assertEqual(asks(text.replace('["planted/**"]', '["planted/**", "old/**"]')), [])
                self.assertIn("`files` has a/** no more", str(asks(text.replace('files = ["a/**"]', 'files = ["b/**"]'))))
                self.assertEqual(asks(text.replace('["Kept"]', "[]")), [])
                more = text + 'skip = ["a/x.rs"]\nnames = ["x", "y"]\nbeside = ["../ci"]\nquoted = false\n'
                was = self.commit({f: more})
                for old, new, why in (('["a/x.rs"]', '["a/x.rs", "a/y.rs"]', "`skip` has a/y.rs"), ('["x", "y"]', '["x"]', "`names` has y no more"), ('["../ci"]', "[]", "`beside` has ../ci no more"), ("quoted = false", "quoted = true", "`quoted` is another one")):
                    self.assertIn(why, str(asks(more.replace(old, new))))
                self.assertRegex(f, needs_sign.PREMISE_PATHS)
                self.assertRegex(f, needs_sign.RULES)

    def test_a_rule_on_an_old_word_that_code_could_take_up_asks(self):
        name = "counted" + "-places"
        f = f"{AT}{name}.toml"
        was = self.commit({f: BASE[WORDS].replace("rules.words", f"rules.{name}")})
        self.assertIn(f"rule {name} is gone", str(needs_sign.rule_asks(self.d, was, self.commit({f: None}))))
        self.assertRegex(f, needs_sign.PREMISE_PATHS)
        self.assertRegex(f, needs_sign.RULES)

    def test_a_rule_that_goes_or_cannot_be_read_asks(self):
        for what, files, f, why in (("its file goes", {WORDS: None}, WORDS, "rule words is gone"), ("the file above them goes", {ALL: None}, ALL, "is gone"), ("another name", self.edit(WORDS, "rules.words", "rules.others"), WORDS, "rule words is gone"),
                                    ("a file that the guard does not follow", {WORDS: None, f"{AT}words.toml": BASE[WORDS]}, WORDS, "rule words is gone"),
                                    ("the rule of a call that still can be made", {CALLS: None}, CALLS, "`constructors` has Card::send no more"),
                                    ("no TOML", {WORDS: "[ast\n"}, WORDS, "a form that the guard does not read"), ("a key for all rules", {WORDS: BASE[WORDS] + "[ast]\ntest_files = ['**']\n"}, WORDS, "a form that the guard does not read"),
                                    ("a constructor goes, its fn stays", self.edit(CALLS, 'name = "Card::send"', 'name = "Card::sent"'), CALLS, "`constructors` has Card::send no more")):
            with self.subTest(what):
                got = self.said(files) if f"{AT}words.toml" not in files else self.beside(files)
                self.assertIn(f, got)
                self.assertIn(why, got[f])

    def beside(self, files: dict[str, str | None]) -> dict[str, str]:
        head = self.commit(files)
        return {f: "; ".join(why) for f, why in needs_sign.rule_asks(self.d, self.base, head).items()}

    def test_a_rule_that_skips_the_crates_of_plain_rust_asks(self):
        """`verified_only`: false reads every crate. Without the key a rule skips those that Verus does not check, as with true."""
        with_it = {v: BASE[ROWS].replace('kind = "named_items"\n', f'kind = "named_items"\n{line}') for v, line in (("false", "verified_only = false\n"), ("true", "verified_only = true\n"), ("none", ""))}
        for was, now, asks in (("none", "false", False), ("true", "false", False), ("false", "true", True), ("false", "none", True), ("none", "true", True)):
            with self.subTest(was=was, now=now):
                old, new = self.commit({ROWS: with_it[was]}), self.commit({ROWS: with_it[now]})
                self.assertEqual(needs_sign.rule_asks(self.d, old, new).get(ROWS), ["rows: " + needs_sign.another("verified_only", *({"none": None}.get(v, v == "true") for v in (was, now)))] if asks else None)

    def test_control_what_lets_nothing_through_asks_nothing(self):
        moved = f"coral/{SHELL}"
        cases = {"a test file less": self.edit(ALL, '"**/tests.rs", ', ""), "a folder of rules more": self.edit(ALL, 'include = [', 'include = ["more.d", '), "a comment there": self.edit(ALL, "# test code", "# tests"), "a comment": self.edit(CALLS, "# who sends", "# who may send"), "its words to a reader": self.edit(WORDS, '"outside"', '"outside the core"'),
                 "one caller less": self.edit(CALLS, f'["{ENGINE}"]', "[]"), "one word more": self.edit(WORDS, '"unsafe"]', '"unsafe", "admit"]'), "one place more": self.edit(ROWS, ', "core/more/**"', ', "core/more/**", "std/**"'),
                 "every place": self.edit(ROWS, 'include = ["core/bytes/**", "core/more/**"]\n', ""), "the exception goes": self.edit(WORDS, '  "core/bytes/src/**",  # bindings\n', ""),
                 "a file whose text asks, since it is trusted": self.edit(CALLS, f'["{ENGINE}"]', f'["{ENGINE}", "{TRUSTED}"]'), "since it is the lock's": self.edit(CALLS, f'["{ENGINE}"]', f'["{ENGINE}", "{VENDOR}"]'),
                 "a call that nobody can make any more": self.edit(CALLS, '  { name = "old_send", function = "old_send", allow = [] },\n', "") | {f"coral/{VENDOR}": "fn open() {}\n"},
                 "a call more": self.edit(CALLS, "constructors = [\n", 'constructors = [\n  { name = "third", function = "third", allow = ["std/**"] },\n'),
                 "a new rule": {f"{AT}new-call" + "site.toml": BASE[CALLS].replace("rules.send", "rules.new")}, "the same rule in another file": {CALLS: None, f"{AT}other-call" + "site.toml": BASE[CALLS]},
                 "a fn moves with its line": self.edit(PICKS, ENGINE, SHELL) | {f"coral/{ENGINE}": "fn f() {}\n", moved: BASE[f"coral/{ENGINE}"]}}
        for what, files in cases.items():
            with self.subTest(what):
                self.assertEqual(self.said(files), {})

    def test_a_change_of_rules_alone_is_judged_without_the_claim(self):
        """This repository has no claim at all: its read would be a fault. The block names what is let through."""
        got, listed, read = needs_sign.measure(self.d, self.base, self.commit(self.edit(CALLS, f'["{ENGINE}"]', f'["{ENGINE}", "{SHELL}"]')))
        self.assertEqual(([*got], listed), ([CALLS], []))
        self.assertIn(f"{CALLS}: send: Card::send: `allow` has {SHELL}", read)
