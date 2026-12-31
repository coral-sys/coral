"""Controls of sign_same.py: main's renames alone carry a sign over, and each planted change beside them does not."""
import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import sign_same as S
BASE = "fn a() -> Row { row_of(1) }\nfn keep(n: u8) -> bool { n < 9 }\nfn other() { twin(2) }\n// the end\n"
OWN = "fn mine(x: Row) -> bool {\n    row_of(x) < 5 && keep(x)\n}\n"
class T(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup); self.d = d.name; self.g("init", "-q", "-b", "main"); self.put("a.rs", BASE); self.put("t.md", "one\ntwo\nthree\n"); self.base = self.commit()
        self.g("checkout", "-q", "-b", "pr"); self.put("own.rs", OWN); self.put("a.rs", BASE.replace("n < 9", "row_of(n) < 9")); self.signed = self.commit()
    def g(self, *a): return subprocess.run(["git", "-C", self.d, "-c", "user.name=t", "-c", "user.email=t@invalid", *a], check=True, capture_output=True, text=True).stdout.strip()
    def put(self, f, x): os.makedirs(os.path.dirname(f"{self.d}/{f}"), exist_ok=True); Path(f"{self.d}/{f}").write_text(x)
    def commit(self): self.g("add", "-A"); self.g("commit", "-q", "--allow-empty", "-m", "x"); return self.g("rev-parse", "HEAD")
    def main(self, *edits, f="a.rs"):
        self.g("checkout", "-q", "main"); x = Path(f"{self.d}/{f}").read_text()
        for a, b in edits: x = x.replace(a, b)
        self.put(f, x); return self.commit()
    def head(self, *edits, own=None, joined=None):
        """The request on today's main: its own files with `edits` applied."""
        self.g("checkout", "-q", "--detach", "main"); a, o = Path(f"{self.d}/a.rs").read_text().replace("n < 9", "row_of(n) < 9"), own or OWN
        for x, y in edits: a, o = a.replace(x, y), o.replace(x, y)
        self.put("a.rs", joined or a); self.put("own.rs", o); return self.commit()
    def ask(self, head, *files): return S.same(self.d, self.signed, head, "main", files)
    REN = ("row_of", "place_of")
    def test_mains_rename_alone(self):
        self.main(self.REN); yes, why, pairs = self.ask(self.head(self.REN)); self.assertTrue(yes, why); self.assertEqual(pairs, {"row_of": "place_of"})
    def test_a_line_that_the_formatter_breaks_for_the_longer_name(self):
        call = "    keep(row_of(x), row_of(x + 1), row_of(x + 2), row_of(x + 3), row_of(x + 4), row_of(x + 5));\n"; long = ("row_of", "place_of_the_row"); own = f"fn mine(x: u8) {{\n{call}}}\n"; self.g("checkout", "-q", "pr"); self.put("own.rs", own); self.signed = self.commit(); self.main(long)
        args = [f"place_of_the_row({x})" for x in ("x", "x + 1", "x + 2", "x + 3", "x + 4", "x + 5")]; broken = "    keep(\n" + "".join(f"        {x},\n" for x in args) + "    );\n"
        put = lambda x: self.ask(self.head(long, own=f"fn mine(x: u8) {{\n{x}}}\n")); self.assertTrue(put(broken)[0], put(broken)[1]); self.assertFalse(put(broken.replace("x + 3", "x + 4"))[0]); self.assertFalse(put(broken.replace("        place_of_the_row(x + 1)", "        // place_of_the_row(x + 1)"))[0])
    def test_nothing_changed_and_main_went_on(self):
        self.main(("the end", "the very end")); self.assertEqual(self.ask(self.head())[0], True)
    def test_planted_one_operator(self):
        self.main(self.REN)
        for x, y in (("< 5", "<= 5"), ("< 5", "< 6"), ("&&", "||"), ("row_of(n) < 9", "row_of(n) < 8"), ("-> bool", "-> u8")): self.assertFalse(self.ask(self.head(*((x, y), self.REN)))[0], y)
    def test_planted_a_moved_line(self):
        own = "fn one() {\n    first(1);\n    second(2);\n}\n"; self.g("checkout", "-q", "pr"); self.put("own.rs", own); self.signed = self.commit(); self.main(self.REN)
        self.assertTrue(self.ask(self.head(self.REN, own=own))[0]); yes, why, _ = self.ask(self.head(self.REN, own="fn one() {\n    second(2);\n    first(1);\n}\n")); self.assertFalse(yes, why)
    def test_planted_a_name_of_another_item(self):
        self.main(self.REN); self.assertFalse(self.ask(self.head(self.REN, ("keep(x)", "twin(x)")))[0], "a name that the other file has still")
        own = OWN.replace("keep(x)", "other(x)"); self.g("checkout", "-q", "pr"); self.put("own.rs", own); self.signed = self.commit(); yes, why, _ = self.ask(self.head(self.REN, ("other(x)", "twin(x)"), own=own)); self.assertFalse(yes); self.assertIn("own.rs: line 2 is `place_of(x) < 5 && twin(x)`", why)
    def test_planted_main_puts_a_name_that_was_there(self):  # main itself turned twin( into keep(: a change, no rename
        self.main(("twin(2)", "keep(2)")); self.g("checkout", "-q", "pr"); self.assertFalse(self.ask(self.head(("keep(x)", "twin(x)")))[0]); self.assertEqual({a: b for a, (b, had, _) in S.renames(self.d, self.base, "main", {"twin", "keep"}).items() if not had}, {}, "`keep` was there")
    def test_planted_a_new_name_that_the_signed_change_had(self):
        own = OWN.replace("keep(x)", "place_of(x)"); self.g("checkout", "-q", "pr"); self.put("own.rs", own); self.signed = self.commit(); self.main(self.REN); yes, why, _ = self.ask(self.head(self.REN, own=own)); self.assertFalse(yes, why)
    def test_half_renamed_a_file_more_and_a_text(self):
        self.main(self.REN); h = self.head(("row_of(x)", "place_of(x)")); self.assertFalse(self.ask(h)[0], "one place has the old name still"); self.head(self.REN); self.put("more.rs", "fn m() {}\n"); m = self.commit(); self.assertFalse(self.ask(m)[0]); self.assertTrue(self.ask(m, "own.rs", "a.rs")[0], "asked of the signed files alone")
    def test_two_renames_in_a_row_and_a_landing_that_also_changes(self):
        self.main(self.REN); self.main(("place_of", "spot_of")); yes, why, p = self.ask(self.head(("row_of", "spot_of"))); self.assertTrue(yes, why); self.assertEqual(p, {"row_of": "spot_of"})
        self.main(("fn keep(n: u8) -> bool { n < 9 }", "fn held(n: u8) -> bool { n < 7 }")); self.assertNotIn("keep", S.renames(self.d, self.base, "main", {"keep"}), "the line changed besides")
    def test_a_file_that_main_moved(self):
        self.g("checkout", "-q", "main"); self.g("mv", "a.rs", "b.rs"); self.commit(); self.g("checkout", "-q", "--detach", "main"); self.put("b.rs", BASE.replace("n < 9", "row_of(n) < 9")); self.put("own.rs", OWN); self.assertTrue(self.ask(self.commit())[0])
    def test_the_new_name_stood_in_another_crate_or_in_this_one(self):
        for other, yes in (("y/src/l.rs", True), ("x/src/l.rs", False)):
            self.setUp(); self.g("checkout", "-q", "main"); self.put("x/src/a.rs", "fn a() { row_of(1) }\n"); self.put(other, "fn place_of() {}\n"); self.commit(); self.g("checkout", "-q", "-B", "pr", "main"); self.put("x/src/own.rs", OWN); self.signed = self.commit()
            self.main(self.REN); self.g("checkout", "-q", "main"); self.g("reset", "-q", "--soft", "HEAD^"); self.main(self.REN, f="x/src/a.rs"); self.g("checkout", "-q", "--detach", "main"); self.put("x/src/own.rs", OWN.replace(*self.REN)); got = self.ask(self.commit()); self.assertEqual(got[0], yes, got)
    def test_a_landing_that_moves_a_file_and_renames_in_it(self):
        self.g("checkout", "-q", "main"); long = "".join(f"fn f{i}() {{ {i} }}\n" for i in range(30)); self.put("x/src/a.rs", long + "fn a() { row_of(1) }\n"); self.commit(); self.g("checkout", "-q", "-B", "pr", "main"); self.put("x/src/own.rs", OWN); self.signed = self.commit()
        self.g("checkout", "-q", "main"); self.g("mv", "x/src/a.rs", "x/src/b.rs"); self.put("x/src/b.rs", long + "fn a() { place_of(1) }\n"); self.put("a.rs", BASE.replace(*self.REN)); self.commit(); self.g("checkout", "-q", "--detach", "main"); self.put("x/src/own.rs", OWN.replace(*self.REN)); got = self.ask(self.commit()); self.assertTrue(got[0], got)
    def test_use_lists_that_the_formatter_sorts(self):
        own = "use p::{keep, row_of, Zed};\nuse q::a;\nfn m() {\n    row_of(1)\n}\n"; self.g("checkout", "-q", "pr"); self.put("own.rs", own); self.signed = self.commit(); self.main(("row_of", "aside"))
        new = "use p::{aside, keep, Zed};\nuse q::a;\nfn m() {\n    aside(1)\n}\n"; put = lambda x: self.ask(self.head(("row_of", "aside"), own=x)); self.assertTrue(put(new)[0], put(new)[1]); self.assertFalse(put(new.replace("use q::a;\n", "").replace("use p", "use q::a;\nuse p"))[0], "an order that is not the formatter's")
        for a, b in (("Zed", "Zod"), (", Zed", ""), ("use q::a;", "use q::b;"), ("use q::a;", "pub use q::a;")): self.assertFalse(put(new.replace(a, b))[0], b)
    def test_a_file_with_a_verus_block_is_laid_out_by_mains_own_program(self):
        """Main lays its blocks out anew by a program of its own (here: one argument a line) in the landing that brings the program. The signed change in that form is the same; one word more is not, and without the program nobody can say."""
        form = "import sys\nprint(sys.stdin.read().replace(', ', ',\\n'), end='')\n"
        old = "verus! {\n" + "".join(f"f{i}(a, b);\n" for i in range(9)) + "}\n"
        laid = lambda x: x.replace(", ", ",\n")  # noqa: E731
        for tool, slip, says in ((form, "", True), (form, "g();\n", False), ("import sys\nsys.exit(2)\n", "", False)):
            self.setUp()
            self.g("checkout", "-q", "main")
            self.put("k/src/v.rs", old)
            base = self.commit()
            self.put("k/src/v.rs", old.replace("f4(a, b)", "f4(a, c)"))
            signed = self.commit()
            self.g("reset", "-q", "--hard", base)
            self.put("k/src/v.rs", laid(old))
            self.put("coral/tools/rust_form.py", tool)
            self.put("coral/tools/lint-tools.env", "A=1\n")
            main = self.commit()
            self.g("checkout", "-q", "--detach", signed)
            self.g("merge", "-q", "-s", "ours", "--no-commit", main)
            self.g("checkout", main, "--", "coral")
            self.put("k/src/v.rs", laid(old.replace("f4(a, b)", "f4(a, c)")) + slip)
            head = self.commit()
            self.assertEqual(S.same(self.d, signed, head, main)[0], says, (slip, S.same(self.d, signed, head, main)))

    def test_a_folder_that_main_moved_takes_the_requests_new_files_along(self):
        self.g("checkout", "-q", "main"); self.put("x/held/one.rs", "fn one() { 1; 2; 3 }\n"); self.commit(); self.g("checkout", "-q", "-B", "pr", "main"); self.put("x/held/new.rs", "fn new_one() {}\n"); self.signed = self.commit()
        self.g("checkout", "-q", "main"); self.g("mv", "x/held", "x/state"); self.commit(); self.put("x/state/new.rs", "fn new_one() {}\n"); yes, why, _ = self.ask(self.commit_on_main_of_the_request()); self.assertTrue(yes, why)
        self.g("checkout", "-q", "--detach", "main"); self.put("x/other/new.rs", "fn new_one() {}\n"); self.assertFalse(self.ask(self.commit())[0], "another place than main's")
        self.g("checkout", "-q", "main"); self.put("x/held/stays.rs", "fn s() {}\n"); self.commit(); self.put("x/state/new.rs", "fn new_one() {}\n"); self.assertFalse(self.ask(self.commit_on_main_of_the_request())[0], "the old folder stands still")
    def commit_on_main_of_the_request(self): self.g("checkout", "-q", "--detach", "main"); return self.commit()
    def test_a_mode_or_a_binary_is_a_change(self):
        self.main(self.REN); self.head(self.REN); os.chmod(f"{self.d}/a.rs", 0o755); self.assertFalse(self.ask(self.commit())[0]); self.head(self.REN); Path(f"{self.d}/x.bin").write_bytes(b"\0\1"); self.assertFalse(self.ask(self.commit())[0])
    TESTED = "fn served(x: u8) -> bool {\n    let y = row_of(x);\n    y < 5\n}\n\n#[cfg(test)]\nmod tests {\n    fn tried(x: u8) -> bool {\n        let y = row_of(x);\n        y < 5\n    }\n}\n"
    def on_a_file_of_mains(self, signed, now):
        """The answer for a request that makes m.rs, which main has, `signed`, and `now` behind main's rename."""
        self.g("checkout", "-q", "-f", "main"); self.put("m.rs", self.TESTED); self.base = self.commit(); self.g("checkout", "-q", "-B", "pr", "main"); self.put("m.rs", signed); self.signed = self.commit(); self.g("checkout", "-q", "main")
        for f in ("a.rs", "m.rs"): self.put(f, Path(f"{self.d}/{f}").read_text().replace(*self.REN))
        self.commit(); self.g("checkout", "-q", "--detach", "main"); self.put("m.rs", now.replace(*self.REN)); return self.ask(self.commit())
    def test_planted_the_same_lines_out_of_a_test_into_served_code(self):
        more, i, j = "        unsafe { read(y) };\n", self.TESTED.index("    y < 5"), self.TESTED.index("        y < 5"); tried, served = self.TESTED[:j] + more + self.TESTED[j:], self.TESTED[:i] + more + self.TESTED[i:]
        self.assertEqual(self.on_a_file_of_mains(tried, tried)[1:], ("1 file(s) the same", {}), "control: the name stands beside the request's line alone"); yes, why, _ = self.on_a_file_of_mains(tried, served); self.assertFalse(yes); self.assertIn("m.rs: line 3 is `unsafe { read(y) };`", why)
        a, b = self.TESTED.replace("        y < 5", "        true"), self.TESTED.replace("    y < 5\n}\n\n", "    true\n}\n\n"); self.assertTrue(self.on_a_file_of_mains(a, a)[0], "control"); self.assertFalse(self.on_a_file_of_mains(a, b)[0], "a line that is taken away in another function")
    def test_planted_a_line_of_code_that_goes_into_a_comment_or_comes_out_of_one(self):
        two, one = "    // the bound\n    if row_of(x) > 5 {\n        return false;\n    }\n", "    // the bound if row_of(x) > 5 { return false; }\n"
        for a, b in ((two, one), (one, two)):
            own = lambda x: f"fn mine(x: u8) -> bool {{\n{x}    keep(x)\n}}\n"
            self.g("checkout", "-q", "-f", "pr"); self.put("own.rs", own(a)); self.signed = self.commit(); self.g("checkout", "-q", "-B", "main", self.base); self.main(self.REN); self.assertTrue(self.ask(self.head(self.REN, own=own(a)))[0], "control"); self.assertFalse(self.ask(self.head(self.REN, own=own(b)))[0], b)
    def test_planted_the_old_name_in_a_string(self):
        own = 'fn mine(x: u8) {\n    launch("row_of", x)\n}\n'; self.g("checkout", "-q", "pr"); self.put("own.rs", own); self.signed = self.commit(); self.main(self.REN); yes, why, _ = self.ask(self.head(self.REN, own=own)); self.assertFalse(yes); self.assertIn("stands in a string", why)
    def test_planted_main_takes_another_function_in_one_place_and_the_old_one_lives(self):
        self.main(("row_of(1)", "place_of(1)"), ("// the end", "fn place_of() {}\nfn row_of() {}")); yes, why, _ = self.ask(self.head(self.REN, joined=Path(f"{self.d}/a.rs").read_text().replace("n < 9", "place_of(n) < 9"))); self.assertFalse(yes); self.assertIn("`row_of` still lives in a.rs", why)
        self.setUp(); self.main(self.REN); self.assertTrue(self.ask(self.head(self.REN))[0], "control"); self.g("checkout", "-q", "main"); self.put("far.rs", "fn row_of() {}\n"); self.commit(); self.assertIn("`row_of` still lives in far.rs", self.ask(self.head(self.REN))[1])
        self.g("checkout", "-q", "main"); self.put("far.rs", "// it was row_of once\nfn f() {}\n"); self.commit(); self.assertTrue(self.ask(self.head(self.REN))[0], "a comment gives it no meaning")
    GLOBS = ("use p::*;", "use p::{q, *};", "use p::{\n    q,\n    r::*,\n};", "use p::/* x */*;", "fn z() { use p::Kind::*; }")
    def globbed(self, *mains, line="use p::*;", then=()):
        """The answer for a request with a file of its own in crate x, which has a glob import; mains: what main does behind the signed head, each a landing {file: a text or (old, new)}."""
        own = lambda x: {"x/src/own.rs": f"{line}\n{x}"}
        def put(files):
            for f, x in files.items(): self.put(f, x if isinstance(x, str) else Path(f"{self.d}/{f}").read_text().replace(*x))
            return self.commit()
        self.g("checkout", "-q", "-f", "-B", "main", self.base); self.g("checkout", "-q", "-B", "pr", "main"); self.signed = put(own(OWN)); self.g("checkout", "-q", "main")
        for edits in mains: put(edits)
        new = OWN
        for x, y in (*then, self.REN): new = new.replace(x, y)
        self.g("checkout", "-q", "--detach", "main"); return self.ask(put(own(new)))
    def test_a_name_that_is_new_in_the_whole_tree_carries_beside_a_glob_import(self):
        for line in self.GLOBS:
            yes, why, pairs = self.globbed({"a.rs": self.REN}, line=line); self.assertTrue(yes, (line, why)); self.assertEqual(pairs, {"row_of": "place_of"})
        self.assertFalse(self.globbed({"a.rs": self.REN}, then=[("< 5", "< 6")])[0], "and all else is compared as ever")
        self.assertTrue(self.globbed({"a.rs": self.REN, "t.md": "row_of was the name of place_of\n"})[0], "a page that names both brings none")
    def test_planted_a_glob_could_bring_another_crates_item_of_the_new_name(self):
        """As a function run_holds that another crate had, before main called held_run so."""
        self.g("checkout", "-q", "main"); self.put("far/src/runs.rs", "pub fn place_of() {}\n"); self.base = self.commit()
        for line in self.GLOBS:
            yes, why, _ = self.globbed({"a.rs": self.REN}, line=line); self.assertFalse(yes, line); self.assertIn("`place_of` stood in far before main called `row_of` so", why)
        self.assertTrue(self.globbed({"a.rs": self.REN}, line="use p::q;")[0], "control: with no glob a path would say so")
    def test_planted_a_later_landing_brings_the_new_name_into_another_file(self):
        yes, why, _ = self.globbed({"a.rs": self.REN}, {"far/src/runs.rs": "pub fn place_of() {}\n"}); self.assertFalse(yes); self.assertIn("a later landing wrote `place_of` in far/src/runs.rs", why)
        self.assertTrue(self.globbed({"a.rs": self.REN}, {"far/src/runs.rs": "pub fn some() {}\n"})[0])
        self.assertTrue(self.globbed({"a.rs": self.REN}, {"far/src/runs.rs": "pub fn place_of() {}\n"}, line="use p::q;")[0], "control: no glob")
    def test_planted_the_landing_itself_brings_another_thing_of_the_new_name(self):
        yes, why, _ = self.globbed({"a.rs": self.REN, "far/src/runs.rs": "pub fn place_of() {}\n"}); self.assertFalse(yes); self.assertIn("wrote it in far/src/runs.rs too", why)
    def test_planted_two_things_had_the_old_name_and_main_renamed_one(self):
        self.g("checkout", "-q", "main"); self.put("far/src/runs.rs", "pub fn row_of() {}\n"); self.base = self.commit()
        yes, why, _ = self.globbed({"a.rs": self.REN}); self.assertFalse(yes); self.assertIn("`row_of` still lives in far/src/runs.rs", why)
    def test_planted_a_glob_that_main_alone_brought_counts_too(self):
        self.g("checkout", "-q", "main"); self.put("far/src/runs.rs", "pub fn place_of() {}\n"); self.put("x/src/m.rs", BASE); self.base = self.commit(); own = lambda x: x.replace("n < 9", "row_of(n) < 9")
        for end, yes in (("// the end", True), ("use p::*;", False)):
            self.g("checkout", "-q", "-B", "pr", self.base); self.put("x/src/m.rs", own(BASE)); self.signed = self.commit(); self.g("checkout", "-q", "-B", "main", self.base); now = BASE.replace(*self.REN).replace("// the end", end); self.put("x/src/m.rs", now); self.put("a.rs", BASE.replace(*self.REN)); self.commit()
            self.g("checkout", "-q", "--detach", "main"); self.put("x/src/m.rs", own(now).replace(*self.REN)); got = self.ask(self.commit()); self.assertEqual(got[0], yes, got)
    def test_a_file_that_moves_with_the_rename_is_where_the_old_name_stood(self):
        long = "".join(f"fn f{i}() {{ {i} }}\n" for i in range(30)) + "fn u() { row_of(3) }\n"; self.g("checkout", "-q", "main"); self.put("far/src/runs.rs", long); self.base = self.commit()
        real, seen = self.commit, []
        def commit():  # the first landing takes the old file away as it brings the new one
            if os.path.exists(f"{self.d}/far/src/walks.rs"): Path(f"{self.d}/far/src/runs.rs").unlink(missing_ok=True); seen.append(1)
            return real()
        self.commit = commit; yes, why, _ = self.globbed({"a.rs": self.REN, "far/src/walks.rs": long.replace(*self.REN)}); self.assertTrue(yes and seen, why)
    def test_what_the_lander_reads(self):
        self.main(self.REN)
        for h, rc in ((self.head(self.REN), 0), (self.head(self.REN, ("< 5", "< 6")), 1)):
            r = subprocess.run([sys.executable, S.__file__, "--json", self.d, self.signed, h, "main"], capture_output=True, text=True); self.assertEqual(r.returncode, rc, r.stderr); got = json.loads(r.stdout); self.assertEqual((got["same"], got["pairs"]), (not rc, {} if rc else {"row_of": "place_of"}))
if __name__ == "__main__": unittest.main()
