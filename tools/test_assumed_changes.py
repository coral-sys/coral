#!/usr/bin/env python3
"""assumed_changes.py: a new name alone is no change of what the claim assumes, and anything else is. Definitions by hand here; the real reader's suite is bar_tests/test_bar_needs_sign.py and test_bar_claim_reach.py."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assumed_changes as a  # noqa: E402
import needs_sign  # noqa: E402


class Tree:
    """Definitions {path: text} and what each reads {path: [paths]}, as claim_reach.Tree gives them."""

    def __init__(self, defs, reads=None):
        self.defs, self.memo, self.file = defs, {}, {k: "x.rs" for k in defs}
        self.links = reads or {}

    def reach(self, roots):
        seen, todo = set(), [r for r in roots if r in self.defs]
        while todo:
            k = todo.pop()
            if k not in seen:
                seen.add(k)
                self.memo[k] = (set(self.links.get(k, ())), set())
                todo += [x for x in self.memo[k][0] if x in self.defs]
        return seen


ROOT = "spec::assumes"
OTHER = {"backend::Entry": "struct Entry { kernel : u8 }", "tests::Stood": "struct Stood { x : u8 }"}  # words of the same spelling elsewhere


class Names(unittest.TestCase):
    def changed(self, before, after, reads0, reads1):
        t0, t1 = Tree({**OTHER, **before}, reads0), Tree({**OTHER, **after}, reads1)
        return sorted(a.compare(t0, t1, {ROOT}, {ROOT}, {}, {}))

    BEFORE = {ROOT: "spec fn assumes ( s : Stood ) -> bool { s . held > 0 }", "radix::Stood": "struct Stood { held : nat }"}
    AFTER = {ROOT: "spec fn assumes ( s : Entry ) -> bool { s . held > 0 }", "radix::Entry": "struct Entry { held : nat }"}
    R0, R1 = {ROOT: ["radix::Stood"]}, {ROOT: ["radix::Entry"]}

    def test_replay_25236_a_name_that_others_have_too(self):  # such a word must not hold up a renaming
        self.assertEqual(self.changed(self.BEFORE, self.AFTER, self.R0, self.R1), [])

    def test_planted_the_word_now_means_another_definition(self):
        after = {ROOT: self.AFTER[ROOT]}
        self.assertEqual(self.changed(self.BEFORE, after, self.R0, {ROOT: ["backend::Entry"]}), ["radix::Stood", ROOT])
        # the old definition stands still, and the text names a new one beside it
        self.assertEqual(self.changed(self.BEFORE, {**self.AFTER, "radix::Stood": self.BEFORE["radix::Stood"]}, self.R0, self.R1), [ROOT])

    def test_planted_the_new_definition_says_something_else(self):
        for text in ("struct Entry { held : int }", "struct Entry { held : nat , more : nat }"):
            self.assertIn(ROOT, self.changed(self.BEFORE, {**self.AFTER, "radix::Entry": text}, self.R0, self.R1), text)

    def test_planted_one_word_of_a_statement(self):
        for text in ("spec fn assumes ( s : Entry ) -> bool { s . held >= 0 }", "spec fn assumes ( s : Entry ) -> bool { s . held > 1 }", "spec fn assumes ( s : Entry ) -> bool { true }"):
            self.assertEqual(self.changed(self.BEFORE, {**self.AFTER, ROOT: text}, self.R0, self.R1), [ROOT], text)

    def test_a_name_that_nobody_had_and_nobody_has(self):
        self.assertEqual(self.changed(self.BEFORE, {**self.BEFORE, ROOT: self.BEFORE[ROOT].replace(" s ", " state ")}, self.R0, self.R0), [])

    def test_a_requires_more_at_the_top_and_a_new_name_in_it(self):
        was = {"root::open": "pub fn open(n: u64) requires n < rows, ensures ok()"}
        known = ({"n", "rows", "ok"}, {"n", "tokens", "ok"})
        self.assertEqual(a.new_requires(was, {"root::open": was["root::open"].replace("rows", "tokens")}, known), {})
        self.assertEqual(list(a.new_requires(was, {"root::open": was["root::open"].replace("n < rows", "n < rows, n > 0")}, known)), ["requires of root::open"])
        self.assertEqual(a.new_requires(was, {"root::open": was["root::open"].replace("ok()", "better()")}, known), {})


class Contracts(unittest.TestCase):
    """New or changed text of a kernel's contract waits for a sign, a generated record alone does not."""
    AT = "coral/std/kernels/mi210/src/contracts/rows/embed.rs"
    TEXT = """//! The token embedding.
use crate::binaries::code::*;
/// One block a row.
#[kernel_contract(
    { binary: EMBED_BF16, VOCAB: 128_256, WIDTH: 4096, on: [ONE_GPU] },
)]
pub fn embed<const VOCAB: usize, const WIDTH: usize, rows: Live<ROWS>>(
    io: lookup::Buffers<bf16, VOCAB, WIDTH, rows>,
) {
    requires![ROWS <= binary.ROWS_MOST];
    launch([ROWS], binary { tok: io.tok, table: io.table, out: io.out, rows: ROWS });
    lookup(io);
}
"""
    CODE = 'pub const EMBED_BF16: Binary = Binary { entry: "embed_gather_bf16", block: [256, 1, 1], digest: "%s" };\n'
    PART = "#[part]\npub fn lookup<n: Live<ROWS>>(tok: In![i32; n]) {\n    out = op(\"coral/lookup\", [1], [tok]);\n}\n"

    def defs(self, *texts):
        out = {}
        for t in texts:
            for name, said, _ in a.said_by(t):
                out.setdefault(name, []).append(list(said))
        return out

    def changed(self, new, code=None, part=None, at=None, extra=None):
        now = {at or self.AT: new, **(extra or {})}
        return list(a.contracts_changed({self.AT: self.TEXT}, now, self.defs(self.TEXT, self.CODE % "aa", self.PART), self.defs(*now.values(), code or self.CODE % "aa", part or self.PART)))

    HELD = ["contract of mi210::embed"]

    def test_planted_what_it_says_has_changed(self):
        for why, old, new in (("the effect", "lookup(io);", "lookup_scaled(io);"), ("a bound", "ROWS <= binary.ROWS_MOST", "ROWS <= 2 * binary.ROWS_MOST"), ("a size more", "on: [ONE_GPU] },\n", "on: [ONE_GPU] },\n    { binary: EMBED_BF16, VOCAB: 32_000, WIDTH: 4096, on: UNSERVED },\n"),
                              ("an argument", "table: io.table", "table: io.tok"), ("who serves it", "on: [ONE_GPU]", "on: [ONE_GPU, TWO_GPU_COPY]")):
            self.assertEqual(self.changed(self.TEXT.replace(old, new)), self.HELD, why)
        self.assertEqual(self.changed(self.TEXT + self.TEXT.split("*;\n")[1].replace("fn embed", "fn embed_more")), ["contract of mi210::embed_more"])

    def test_planted_the_binary_that_it_speaks_of(self):
        two = self.CODE % "aa" + self.CODE.replace("EMBED_BF16", "EMBED2_BF16").replace("gather", "gather2") % "bb"
        self.assertEqual(self.changed(self.TEXT.replace("EMBED_BF16", "EMBED2_BF16"), code=two), self.HELD)  # another one that stands beside it
        other = self.CODE.replace("EMBED_BF16", "EMBED2_BF16").replace("gather", "gather2") % "aa"
        self.assertEqual(self.changed(self.TEXT.replace("EMBED_BF16", "EMBED2_BF16"), code=other), self.HELD)  # another one in its place
        self.assertEqual(self.changed(self.TEXT.replace("EMBED_BF16", "GATHER_BF16"), code=self.CODE.replace("EMBED_BF16", "GATHER_BF16") % "aa"), [])  # the same one by a new name

    def test_a_name_a_comment_or_a_digest_alone_is_none(self):
        self.assertEqual(self.changed(self.TEXT, code=self.CODE % "cc"), [])  # the binary was built anew
        self.assertEqual(self.changed(self.TEXT.replace("One block a row", "A block for each row").replace("lookup(io);", "lookup(io); // the gather")), [])
        self.assertEqual(self.changed(self.TEXT.replace("WIDTH", "LANES")), [])
        self.assertEqual(self.changed(self.TEXT.replace("lookup", "gathered"), part=self.PART.replace("fn lookup", "fn gathered")), [])
        self.assertEqual(self.changed(self.TEXT.replace("lookup", "gathered"), part=self.PART.replace("fn lookup", "fn gathered").replace("coral/lookup", "coral/other")), self.HELD)

    def test_a_list_of_sizes_that_a_contract_uses_counts_and_a_list_of_contracts_does_not(self):
        self.assertEqual(self.changed(self.TEXT + "pub const ALL: &[&str] = &[EMBED, MORE];\n"), [])
        self.assertEqual(self.changed(self.TEXT.replace("on: [ONE_GPU]", "on: SOME") + "const SOME: &[u8] = &[ONE_GPU];\n"), ["contract of mi210::embed", "contract of mi210::SOME"])

    def test_a_part_of_a_contract_says_what_a_kernel_computes(self):
        at = "coral/std/kernels/contract-parts/src/table.rs"
        self.assertTrue(a.CONTRACTS.match(at) and a.CONTRACTS.match(self.AT))
        part = lambda new, where=at: list(a.contracts_changed({at: self.PART}, {where: new}, self.defs(self.PART), self.defs(new)))
        self.assertEqual(part(self.PART.replace("[tok])", "[tok, tok])")), ["contract of contract-parts::lookup"])
        self.assertEqual(part(self.PART.replace("coral/lookup", "coral/scale")), ["contract of contract-parts::lookup"])
        self.assertEqual(part(self.PART + self.PART.replace("fn lookup", "fn more")), ["contract of contract-parts::more"])
        for why, new, where in (("a comment", "/// The gather.\n" + self.PART, at), ("a name", self.PART.replace("fn lookup", "fn gathered"), at), ("an argument's name", self.PART.replace("tok", "word"), at), ("a move", self.PART, at.replace("table", "rows"))):
            self.assertEqual(part(new, where), [], why)

    def test_a_name_part_makes_no_contract(self):
        at = "coral/std/kernels/contract-parts/src/table.rs"
        was = self.PART
        part = lambda new: list(a.contracts_changed({at: was}, {at: new}, self.defs(was), self.defs(new)))
        self.assertEqual(part(was.replace("coral/lookup", "coral/scale")), ["contract of contract-parts::lookup"])
        self.assertEqual(part("/// The gather.\n" + was), [])
        helper = "fn helper(part: u8) -> [u8; 1] {\n    [part]\n}\n"  # a name `part` makes no contract
        self.assertEqual(part(was + helper), [])

    def test_one_that_moves_and_one_that_goes_are_none(self):
        self.assertEqual(self.changed(self.TEXT, at="coral/std/kernels/mi210-rows/src/contracts/rows/embed.rs"), [])
        self.assertEqual(self.changed("//! nothing\n"), [])


class Judges(unittest.TestCase):
    """What judges a kernel's numbers waits for a sign: a change that lets a NaN pass for a NaN must not land without one."""
    MOD, TESTS = a.ORACLE + "oracle/mod.rs", a.ORACLE + "oracle/mod_tests.rs"
    CODE = "/// Every bit the same.\npub fn every_bit(want: &[f32], got: &[f32]) -> bool {\n    want.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits())\n}\n"
    CHECKS = "#[test]\nfn a_nan_is_refused() {\n    assert!(!every_bit(&[1.0], &[f32::NAN]));\n    assert!(every_bit(&[1.0], &[1.0]));\n}\n"

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.git("init", "-q")
        self.base = self.put({self.MOD: self.CODE, self.TESTS: self.CHECKS, a.ORACLE + "policy/admitted.txt": "one\n", "coral/server/x.rs": "fn x() {}\n"})

    def git(self, *x):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(self.d), *x], capture_output=True, text=True, check=True).stdout.strip()

    def put(self, files):
        for f, text in files.items():
            p = self.d / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.unlink() if text is None else p.write_text(text)
        self.git("add", "-A")
        self.git("commit", "-qm", "c")
        return self.git("rev-parse", "HEAD")

    def held(self, files):
        self.git("checkout", "-q", self.base)
        head = self.put(files)
        return [f[len(a.ORACLE):] for f in a.judges_changed(self.d, self.base, head, list(files), needs_sign.code_of, lambda d, rev, f: needs_sign.text_at(Path(d), rev, f))]

    def test_planted_the_judge_a_table_and_an_expectation(self):
        nan = self.CODE.replace("a.to_bits() == b.to_bits()", "a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()")
        self.assertEqual(self.held({self.MOD: nan}), ["oracle/mod.rs"])
        self.assertEqual(self.held({a.ORACLE + "policy/admitted.txt": "one\ntwo\n"}), ["policy/admitted.txt"])
        self.assertEqual(self.held({a.ORACLE + "judge/more.rs": "pub fn more() -> bool { true }\n"}), ["judge/more.rs"])
        self.assertEqual(self.held({self.TESTS: self.CHECKS.replace("    assert!(!every_bit(&[1.0], &[f32::NAN]));\n", "")}), ["oracle/mod_tests.rs"])
        self.assertEqual(self.held({self.TESTS: self.CHECKS.replace("assert!(!every_bit(&[1.0], &[f32::NAN]))", "assert!(every_bit(&[1.0], &[f32::NAN]))")}), ["oracle/mod_tests.rs"])

    def test_a_comment_a_new_test_and_a_name_are_none(self):
        self.assertEqual(self.held({self.MOD: self.CODE.replace("Every bit the same", "Bit for bit")}), [])
        self.assertEqual(self.held({self.TESTS: self.CHECKS + "#[test]\nfn another() {\n    assert!(every_bit(&[], &[]));\n}\n"}), [])
        named = lambda x: x.replace("every_bit", "bit_for_bit")
        self.assertEqual(self.held({self.MOD: named(self.CODE), self.TESTS: named(self.CHECKS)}), [])
        self.assertEqual(self.held({self.MOD: None, a.ORACLE + "oracle/bits.rs": self.CODE}), [])  # the file alone has another name
        self.assertEqual(self.held({"coral/server/x.rs": "fn y() {}\n"}), [])
        # a name that others keep (a case of input may be renamed from row, while a row of a kernel's data stays one); the import and the line break move with it
        self.base = self.put({self.MOD: "use super::{rows, rule};\npub fn all(set: &[Case]) -> bool {\n    let rows = rows(set);\n    rule.rows(rows.len())\n}\n"})
        cases = "use super::{rule, cases};\npub fn all(set: &[Case]) -> bool {\n    let cases = cases(set);\n    rule.rows(\n        cases.len(),\n    )\n}\n"
        self.assertEqual(self.held({self.MOD: cases}), [])

        arm = "pub fn of(x: Rule) -> bool {\n    match x {\n        Rule::Near(class) => %s,\n        Rule::Same => { let y = 1; y > 0 }\n    }\n}\n"
        self.base = self.put({self.MOD: arm % "RowClass::of(class).holds()"})
        self.assertEqual(self.held({self.MOD: arm.replace("%s,", "{\n            RowClass::of(class).holds()\n        }")}), [])
        self.assertEqual(self.held({self.MOD: arm.replace("%s,", "{\n            RowClass::of(class).fails()\n        }")}), ["oracle/mod.rs"])

        field = "pub struct Set {\n    pub rows: Vec<u8>,\n}\npub fn set(rows: Vec<u8>) -> Set {\n    Set { rows }\n}\n"
        self.base = self.put({self.MOD: field})
        self.assertEqual(self.held({self.MOD: field.replace("pub rows", "pub cases").replace("{ rows }", "{ cases: rows }")}), [])
        self.assertEqual(self.held({self.MOD: field.replace("pub rows", "pub cases").replace("{ rows }", "{ cases: Vec::new() }")}), ["oracle/mod.rs"])

    def test_planted_another_thing_is_no_new_name(self):
        code = "pub fn close(a: f32, b: f32, rule: f32, wide: f32) -> bool {\n    let least = a.min(b);\n    (a - b).abs() <= rule * least\n}\n"
        self.base = self.put({self.MOD: code})
        for old, new in (("a.min(b)", "a.max(b)"), ("<= rule * least", "<= wide * least"), ("<= rule", "<= 2.0 * rule"), ("a.min(b);", "a.min(a);"), ("rule: f32, wide: f32", "wide: f32, rule: f32")):
            self.assertEqual(self.held({self.MOD: code.replace(old, new)}), ["oracle/mod.rs"], new)


class Programs(unittest.TestCase):
    OLD = '"""What it does."""\nFOLDERS = {"copies_held", "copies_home", "copies_home/brought"}  # of the engine\ndef guards(p):\n    return p in FOLDERS\n'
    BEFORE = {"src/open/copies_home", "src/open/copies_home/brought", "src/open/copies_held", "src/open"}
    AFTER = {"src/open/copies_restored", "src/open/copies_restored/submitted", "src/open/copies_held", "src/open"}

    def alone(self, new, after=None):
        return a.paths_alone(self.OLD, new, self.BEFORE, after or self.AFTER)

    def test_a_folder_with_another_name(self):
        new = self.OLD.replace("copies_home/brought", "copies_restored/submitted").replace("copies_home", "copies_restored").replace("of the engine", "of ours").replace("What it does", "What this does")
        self.assertTrue(self.alone(new))

    def test_planted_a_string_that_is_no_such_folder_or_other_code(self):
        for why, new, after in (("a folder that is not there", self.OLD.replace("copies_home", "copies_away"), None), ("the old one stands still", self.OLD.replace("copies_home", "copies_restored"), self.AFTER | self.BEFORE),
                                ("one fewer", self.OLD.replace('"copies_home", ', ""), None), ("the code", self.OLD.replace("p in FOLDERS", "True"), None), ("it does not parse", "def (", None)):
            self.assertFalse(self.alone(new, after), why)


class WordsMean(unittest.TestCase):
    """What a contract's word means is believed as much as the contract: a request that edits it ALONE, and no contract, waits for the sign (the velocity lead, 30 December)."""

    def test_planted_one_line_in_each_file_asks_and_one_beside_them_does_not(self):
        with tempfile.TemporaryDirectory() as t:
            git = lambda *x: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", t, *x], capture_output=True, text=True, check=True).stdout.strip()

            def put(files):
                for f, text in files.items():
                    (Path(t) / f).parent.mkdir(parents=True, exist_ok=True)
                    (Path(t) / f).write_text(text)
                git("add", "-A"), git("commit", "-qm", "c")
                return git("rev-parse", "HEAD")
            git("init", "-q")
            mean = [*(f"coral/plan/contract-builders/src/{x}.rs" for x in ("said", "build", "formats", "variant")), "coral/std/kernels/contract-forms/src/forms.rs"]
            proved, contract = "coral/plan/contract-builders/src/ranks.rs", "coral/std/kernels/h100/src/contracts/x.rs"
            code = "/// What `reads` says.\npub fn reads(from: u32, to: u32) -> bool {\n    from <= to\n}\n"
            base = put({a.ROOTS: "premises = []\nconclusions = []\ncontracts = []\noutside = []\nsign = []\n", contract: "fn x() {}\n", **{f: code for f in (*mean, proved)},
                        **{f"coral/{d}/Cargo.toml": f'[package]\nname = "coral-{d.rsplit("/", 1)[-1]}"\n' for d in ("plan/contract-builders", "std/kernels/contract-forms", "std/kernels/h100")}})

            def asks(files):
                git("checkout", "-q", base)
                return sorted(a.measure(t, base, put(files)))
            self.assertEqual(len(mean), 5)
            for f in (*mean, proved):
                with self.subTest(f):
                    self.assertEqual(asks({f: code.replace("<=", "<")}), [f] if f in mean else [])
                    self.assertEqual(asks({f: code.replace("What `reads` says", "Another word")}), [])  # a comment
                    self.assertEqual(asks({f: code.replace("from", "first")}), [])  # a name
                    self.assertEqual(a.judge(f), f in mean)  # the lander asks by this which files it measures
            self.assertEqual(asks({f: code.replace("<=", "<") for f in mean}), sorted(mean))
            self.assertEqual(asks({"coral/std/kernels/contract-forms/src/more.rs": code}), ["coral/std/kernels/contract-forms/src/more.rs"])

    def test_the_files_are_there(self):
        root = Path(__file__).resolve().parents[2]
        for x in a.WORDS_MEAN:  # by git's own list: a checkout may leave folders out
            self.assertTrue(subprocess.run(["git", "-C", str(root), "ls-files", "--", x], capture_output=True, text=True, check=True).stdout.strip(), x)


class Verdicts(unittest.TestCase):
    """The four programs that say whether a proof, a contradiction or a planted fault counts wait for the sign; what else judges is told behind the landing."""

    def test_planted_one_line_in_each_of_the_four_asks_and_one_in_bar_sh_does_not(self):
        with tempfile.TemporaryDirectory() as t:
            git = lambda *x: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", t, *x], capture_output=True, text=True, check=True).stdout.strip()

            def put(files):
                for f, text in files.items():
                    (Path(t) / f).parent.mkdir(parents=True, exist_ok=True)
                    (Path(t) / f).write_text(text)
                git("add", "-A"), git("commit", "-qm", "c")
                return git("rev-parse", "HEAD")
            git("init", "-q")
            say = {f: "import sys\nLIMIT = 3\n" if f.endswith(".py") else "set -e\nlimit=3\nexit 0\n" for f in (*a.VERDICTS, "coral/tools/bar.sh")}
            self.assertEqual(len(a.VERDICTS), 4)
            base = put({a.ROOTS: "premises = []\nconclusions = []\ncontracts = []\noutside = []\nsign = []\n", **say})
            for f in sorted(say):
                git("checkout", "-q", base)
                head = put({f: say[f].replace("3", "4")})
                self.assertEqual(sorted(a.measure(t, base, head)), [f] if f in a.VERDICTS else [], f)
                git("checkout", "-q", base)
                # control: a comment alone, where needs_sign.py reads comments; of a shell program every edit asks
                self.assertEqual(sorted(a.measure(t, base, put({f: "# a word\n" + say[f]}))), [f] if f in a.VERDICTS and f.endswith(".sh") else [], f)


class Excuses(unittest.TestCase):
    """A row that excuses a proof from its vacuity probe landed with nobody asked: the rule looked at programs alone."""

    def test_planted_a_row_more_in_each_list(self):
        with tempfile.TemporaryDirectory() as t:
            git = lambda *x: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", t, *x], capture_output=True, text=True, check=True).stdout.strip()

            def put(on, files):
                on and git("checkout", "-q", on)
                for f, text in files.items():
                    (Path(t) / f).parent.mkdir(parents=True, exist_ok=True)
                    (Path(t) / f).write_text(text)
                git("add", "-A"), git("commit", "-qm", "c")
                return git("rev-parse", "HEAD")
            git("init", "-q")
            has = {f: "# words\n" + {1: "a.rs::f\t2\towner\twhy\n", 2: "a.rs::f\towner\t2027-01-02\twhy\n"}[k] for f, k in needs_sign.EXCUSES.items()}  # by the column that says how much
            none = {f: "# words\n" for f in has}
            base = put(None, {a.ROOTS: "premises = []\nconclusions = []\ncontracts = []\noutside = []\nsign = []\n", **none})
            full = put(base, has)
            for f in sorted(has):
                self.assertTrue(a.judge(f))
                self.assertEqual(sorted(a.measure(t, base, put(base, {f: has[f]}))), [f], "a row that comes")
                self.assertEqual(sorted(a.measure(t, full, put(full, {f: has[f].replace("2\t", "3\t")}))), [f], "a row that excuses more")
                for less in (none[f], "# other words\n" + has[f], has[f].replace("why", "another reason"), has[f].replace("2\t", "1\t")):  # controls: a row that goes, words alone, one that excuses less
                    self.assertEqual(a.measure(t, full, put(full, {f: less})), {}, less)


class Pins(unittest.TestCase):
    """A newer verus-lint and a newer verus-mutants landed once and nobody was asked, for the rule looked at programs alone."""

    OLD = "# Pinned.\nVERUS_LINT_GIT=https://a/lint\nVERUS_LINT_REV=ee47  # v0.8.108\nCARGO_STRATA_REV=12\nVERUS_MUTANTS_GIT=https://a/mutants\nVERUS_MUTANTS_REV=21  # v0.19.2\n"

    def asked(self, new, old=OLD):
        return [k.removesuffix(" of coral/tools/lint-tools.env") for k in a.pins_changed(old, new)]

    def test_planted_the_pin_of_a_judging_tool(self):
        for old, new, want in (("ee47", "b4c8", ["VERUS_LINT_REV"]), ("a/lint", "b/lint", ["VERUS_LINT_GIT"]), ("CARGO_STRATA_REV=12\n", "", ["CARGO_STRATA_REV"]), ("# Pinned.", "NEW_TOOL_REV=1", ["NEW_TOOL_REV"]), ("# Pinned.", "unset PATH", ["unset PATH"]), ("=21  # v0.19.2", "=82  # v0.20.1", ["VERUS_MUTANTS_REV"])):
            self.assertEqual(self.asked(self.OLD.replace(old, new)), want, new)
        self.assertEqual(self.asked(""), ["CARGO_STRATA_REV", "VERUS_LINT_GIT", "VERUS_LINT_REV", "VERUS_MUTANTS_GIT", "VERUS_MUTANTS_REV"])

    def test_a_comment_asks_nobody(self):
        self.assertEqual(self.asked(self.OLD.replace("# Pinned.", "# Pinned tools.").replace("# v0.8.108", "# v0.8.108, of main")), [])

    def test_two_commits(self):
        with tempfile.TemporaryDirectory() as d:
            git = lambda *x: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *x], check=True, capture_output=True, text=True).stdout.strip()
            path = Path(d) / a.PINS

            def put(text):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                git("add", "-A")
                git("commit", "-qm", "x", "--allow-empty")
                return git("rev-parse", "HEAD")
            git("init", "-q")
            (Path(d) / "coral/tools").mkdir(parents=True)
            (Path(d) / a.ROOTS).write_text("premises = []\nconclusions = []\ncontracts = []\noutside = []\n")
            base, lint, words = put(self.OLD), put(self.OLD.replace("ee47", "b4c8")), put(self.OLD.replace("ee47", "b4c8").replace("# Pinned.", "# Pinned tools."))
            self.assertTrue(a.judge(a.PINS))
            self.assertEqual((sorted(a.measure(f"{d}/.git", base, lint)), a.measure(f"{d}/.git", lint, words)), (["VERUS_LINT_REV of coral/tools/lint-tools.env"], {}))


class Believed(unittest.TestCase):
    """What a theorem under `believed` asks is believed of a machine: each definition that its `requires` reads waits for a sign, and nothing that it promises or proves does."""
    ROOTS = 'premises = ["coral_s::assumes"]\nbelieved = ["coral_t::story::by_its_texts"]\nconclusions = []\ncontracts = []\nends = []\nsign = ["coral/core/"]\noutside = ["Ghost"]\n'
    TREE = {
        a.ROOTS: ROOTS,
        "coral/core/s/Cargo.toml": '[package]\nname = "coral-s"\n',
        "coral/core/s/src/lib.rs": "pub open spec fn assumes(n: nat) -> bool { n > 0 }\npub open spec fn release_claim(n: nat) -> bool { n > 1 }\n",
        "coral/std/e/Cargo.toml": '[package]\nname = "coral-e"\n',
        "coral/std/e/src/lib.rs": "pub mod kinds;\npub mod words;\npub mod proofs;\n",
        "coral/std/e/src/kinds.rs": "pub struct KindWire { pub n: nat, pub at: SideWire }\npub enum SideWire { Left, Right }\npub const Left: u8 = 1;\npub struct Held<'a> { pub slot: PhantomData<&'a ()> }\n",
        "coral/std/e/src/words.rs": "pub use crate::kinds::KindWire as Kind;\nuse crate::kinds::SideWire as Side;\npub open spec fn files_hold(n: nat) -> bool { kernel_keeps(n) && lines(n) == 1 && exists|k: Kind| k.n == n && k.at == Side::Left || k.at == FIRST }\npub const FIRST: Side = Side::Right;\npub open spec fn kernel_keeps(n: nat) -> bool { n > 3 }\nspec fn lines(n: nat) -> nat { n + 1 }\n"
                                    "pub open spec fn told(n: nat) -> bool { n > 5 }\npub open spec fn unread(n: nat) -> bool { n > 7 }\n",
        "coral/std/e/src/proofs.rs": "use crate::words::*;\npub proof fn lemma_held(n: nat)\n    requires\n        files_hold(n),\n    ensures\n        told(n),\n{\n    reveal(told);\n}\n",
        "coral/tests/witness/tpu-root/Cargo.toml": '[package]\nname = "coral-t"\n[dependencies]\ncoral-e = "0"\ncoral-s = "0"\n',
        "coral/tests/witness/tpu-root/src/lib.rs": "pub mod story;\n",
        "coral/tests/witness/tpu-root/src/story.rs": "use coral_e::{proofs::lemma_held, words::{files_hold, told}};\nuse coral_s::release_claim;\npub fn by_its_texts(n: Ghost<nat>)\n    requires\n        files_hold(n@),\n    ensures\n        release_claim(n@),\n        told(n@),\n{\n    proof {\n        lemma_held(n@);\n    }\n}\n",
    }
    WORDS, STORY = "coral/std/e/src/words.rs", "coral/tests/witness/tpu-root/src/story.rs"

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.git("init", "-q")
        self.base = self.put(self.TREE)

    def git(self, *x):
        return subprocess.run(["git", "-C", self.d.name, "-c", "user.name=t", "-c", "user.email=t@t", *x], check=True, capture_output=True, text=True).stdout.strip()

    def put(self, files):
        for at, text in files.items():
            (Path(self.d.name) / at).parent.mkdir(parents=True, exist_ok=True)
            (Path(self.d.name) / at).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-qm", "x", "--allow-empty")
        return self.git("rev-parse", "HEAD")

    def asked(self, at, old, new):
        self.assertEqual(self.TREE[at].count(old), 1, old)
        return sorted(a.measure(f"{self.d.name}/.git", self.base, self.put({**self.TREE, at: self.TREE[at].replace(old, new)})))

    def test_planted_one_word_of_what_it_asks(self):
        for at, old, new, held in ((self.WORDS, "n > 3", "n > 4", "coral_e::words::kernel_keeps"), (self.WORDS, "n + 1", "n + 2", "coral_e::words::lines"), (self.WORDS, "kernel_keeps(n) && ", "", "coral_e::words::files_hold"),
                                   ("coral/std/e/src/kinds.rs", "pub n: nat", "pub n: int", "coral_e::kinds::KindWire"), ("coral/std/e/src/kinds.rs", "Left, Right", "Left, Right, Up", "coral_e::kinds::SideWire"),
                                   (self.WORDS, "Side = Side::Right", "Side = Side::Left", "coral_e::words::FIRST")):  # by the name that a re-export gives it
            self.assertIn(held, self.asked(at, old, new), old)

    def test_planted_a_condition_taken_out_of_the_theorem_itself(self):
        self.assertIn("coral_t::story::by_its_texts", self.asked(self.STORY, "files_hold(n@),", "files_hold(n@ + 1),"))

    def test_control_what_it_promises_what_proves_it_and_what_it_does_not_read(self):
        for at, old, new in ((self.WORDS, "n > 5", "n > 6"), (self.WORDS, "n > 7", "n > 8"), ("coral/std/e/src/kinds.rs", "u8 = 1", "u8 = 2"), ("coral/std/e/src/proofs.rs", "reveal(told);", "reveal(told); assert(true);"), (self.STORY, "told(n@),", "told(n@) && true,")):
            self.assertEqual(self.asked(at, old, new), [], old)

    def test_planted_one_that_is_not_followed_is_an_error_and_no_silence(self):
        for at, old, new in ((a.ROOTS, "story::by_its_texts", "story::by_its_text"), (self.STORY, "files_hold(n@),", "files_held(n@),")):
            with self.assertRaisesRegex(RuntimeError, "is defined nowhere"):
                self.asked(at, old, new)

    def test_planted_a_theorem_that_is_not_on_the_list(self):
        more = self.TREE[self.STORY].replace("by_its_texts", "by_its_runs")
        for new in (more.replace("use ", "// use "), more.replace("use ", "// use ").replace("pub fn", "pub proof fn")):
            with self.assertRaisesRegex(RuntimeError, "by_its_runs promises the release claim and is not under `believed`"):
                a.measure(f"{self.d.name}/.git", self.base, self.put({**self.TREE, self.STORY: self.TREE[self.STORY] + new}))
        for new in (more.replace("pub fn", "fn"), more.replace("        release_claim(n@),\n", "")):  # a step of a proof, and one that does not promise it
            self.assertEqual(a.measure(f"{self.d.name}/.git", self.base, self.put({**self.TREE, self.STORY: self.TREE[self.STORY] + new.replace("use ", "// use ")})), {})

    def test_the_list_itself_asks(self):
        self.assertEqual(self.asked(a.ROOTS, '"coral_t::story::by_its_texts"', ""), [a.ROOTS, "coral_t::story::by_its_texts"])


class TrustRows(unittest.TestCase):
    """A changed row of the trust page is named as one: a block that says there is none lets it land before the sign."""
    ROW = "coral/trust/assumptions/code-pin.md"
    PAGE = ("## 5. Trust base\n\nWhat may be trusted.\n\n| Clause | Statement | Why |\n| --- | :---: | --- |\n| **OS** | It keeps processes apart. | Nobody proves it. |\n"
            "| **REF** (authors) | The graph is the authors' `a \\| b`. | Nobody proves it. |\n\nA fault is an error.\n")

    def changed(self, before, after):
        return sorted(a.rows_changed(*(a.trust_assumptions(sorted({*before, *after}), t.get) for t in (before, after))))

    def page(self, old, new):
        self.assertEqual(self.PAGE.count(old), 1)
        return self.changed({a.TRUST_PAGE: self.PAGE}, {a.TRUST_PAGE: self.PAGE.replace(old, new)})

    def test_planted_a_row_that_says_something_else_is_new_or_is_gone(self):
        name = lambda k: f"trust assumption {k} of {a.TRUST_PAGE}"
        self.assertEqual(self.page("The graph is the authors'", "The graph is vLLM's"), [name("**REF** (authors)")])
        self.assertEqual(self.page("| **OS** | It keeps", "| **CM** | A channel. | - |\n| **OS** | It keeps"), [name("**CM**")])
        self.assertEqual(self.page("| **OS** | It keeps processes apart. | Nobody proves it. |\n", ""), [name("**OS**")])
        self.assertEqual(self.page("| **OS** |", "| **OS** (Linux) |"), sorted([name("**OS**"), name("**OS** (Linux)")]))
        self.assertEqual(self.changed({a.TRUST_PAGE: self.PAGE}, {}), [name("**OS**"), name("**REF** (authors)")])

    def test_control_a_sentence_beside_the_rows_and_layout_are_none(self):
        for old, new in (("What may be trusted.", "What we trust."), ("A fault is an error.", "A fault is an error that is told."), ("| Clause | Statement | Why |", "| Clause | It says | Why |"), ("| **OS** | It", "|  **OS**  |  It"),
                         ("| --- | :---: | --- |", "|---|---|---|")):
            self.assertEqual(self.page(old, new), [], new)
        self.assertIsNone(a.TRUST_ASSUMPTIONS.match("coral/docs/guarantee/05-what-is-claimed.md") or a.TRUST_ASSUMPTIONS.match("coral/trust/README.md"))

    def test_a_clause_of_what_k_says_is_a_row_too(self):  # the Sign-Off Deputy, 28 December 23:05 PT
        f = "coral/docs/guarantee/50b-what-k-says.md"
        text = "**What K says.**\n\n- **Bytes.** A call keeps to\n  its bytes.\n  - `fa3`: a count.\n- **Outputs.** Each byte is written.\n\nA word on both.\n"
        for old, new, rows in (
                ("its bytes.", "its rows.", ["Bytes."]), ("`fa3`: a count.", "`fa3`: two counts.", ["Bytes."]), ("- **Outputs.** Each byte is written.\n", "", ["Outputs."]), ("- **Outputs", "- **No race.** None.\n- **Outputs", ["No race."]),
                ("A word on both.", "Two words on both.", []), ("keeps to\n  its bytes", "keeps\n  to its bytes", []), ("What K says", "What K tells", [])):
            self.assertEqual(text.count(old), 1)
            self.assertEqual(self.changed({f: text}, {f: text.replace(old, new)}), [f"trust assumption {k} of {f}" for k in rows], new)

    def test_an_axiom_of_the_real_functions_is_a_row_too(self):  # the Sign-Off Deputy, 28 December 23:15 PT
        f = "coral/docs/guarantee/50e-real-functions.md"
        text = "### 5.3 Facts\n\nThree facts.\n\n| Axiom | What it assumes |\n| --- | --- |\n| `axiom_pi_pos` | `pi() > 0` |\n"
        self.assertEqual(self.changed({f: text}, {f: text.replace("pi() > 0", "pi() > 3")}), [f"trust assumption `axiom_pi_pos` of {f}"])
        self.assertEqual(self.changed({f: text}, {f: text.replace("Three facts", "The facts")}), [])

    def test_a_row_of_its_own_file_asks_whole_and_one_that_moves_asks_nothing(self):
        text = "| Row | Callers |\n| --- | --- |\n| `code-pin` | `device.rs` |\n\nLimit (1): one call.\n"
        self.assertEqual(self.changed({self.ROW: text}, {self.ROW: text.replace("device.rs", "other.rs")}), [f"trust assumption {self.ROW}"])  # another caller is no new name
        self.assertEqual(self.changed({self.ROW: text}, {self.ROW: text.replace("one call", "two calls")}), [f"trust assumption {self.ROW}"])
        there = self.ROW.replace("assumptions/", "assumptions/std/")
        self.assertNotEqual(there, self.ROW)  # else the page is held against itself
        self.assertEqual(self.changed({self.ROW: text}, {there: text}), [])
        self.assertEqual(self.changed({self.ROW: text}, {there: text.replace("one call", "two calls")}), [f"trust assumption {self.ROW}", f"trust assumption {there}"])  # the move hides no change


if __name__ == "__main__":
    unittest.main()
