import json
import subprocess

from bar_harness import HERE


class BarEditedOnly:
    """bar.sh's pre-merge rule: no lane checks a crate the diff does not edit. A reverse dependency (contract
    dependents included), a consumer or a reader of an edited file and the whole workspace's clippy stay out of the bar
    (the post-merge runs check them). Each test has its negative control: the same check does run when the diff edits
    the crate."""
    PART_OF = "Bar"

    # clippy

    def test_clippy_checks_the_edited_crates_not_the_workspace(self):
        self.commit("beta/src/lib.rs", "fn l(v: &[u8]) -> bool { v.len() == 0 }\n", "beta: a planted lint")
        self.commit("alpha/src/lib.rs", "// alpha only\n")
        rc, out = self.bar(base="HEAD~1")
        self.assertEqual(rc, 0, out)  # beta's lint is not this diff's: its crate is not edited
        clippy = self.args("clippy")
        self.assertIn(" -p alpha --all-targets --keep-going -- -D warnings", clippy)
        self.assertNotIn("--workspace", clippy)
        self.assertNotIn("-p beta", clippy)
        self.assertIn("1 edited crates, -D warnings", self.row(out, "clippy"))

    def test_clippy_fails_on_a_lint_in_an_edited_crate(self):  # negative control: the same lint, beta edited
        self.commit("beta/src/lib.rs", "fn l(v: &[u8]) -> bool { v.len() == 0 }\n", "beta: a planted lint")
        rc, out = self.bar(base="HEAD~1")
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.row(out, "clippy").split()[1], "101", out)
        self.assertIn("length comparison to zero (in beta)", out)

    def test_the_crates_that_use_an_edited_macro_crate_are_asked_too(self):
        """A macro crate's own clippy can be green while what it writes breaks clippy of the crate that uses it."""
        self.commit("beta/src/lib.rs", "fn l(v: &[u8]) -> bool { v.len() == 0 }\n", "beta: what the macro writes there")  # beta depends on alpha
        self.commit("alpha/src/lib.rs", "// alpha only\n")
        p = self.stub / "metadata.json"
        data = json.loads(p.read_text())
        for k in data["packages"]:
            if k["name"] == "alpha":
                k["targets"] = [{**t, "kind": ["proc-macro"]} if "lib" in t["kind"] else t for t in k["targets"]]
        p.write_text(json.dumps(data))
        rc, out = self.bar(base="HEAD~1")
        self.assertEqual(rc, 1, out)
        self.assertIn(" -p alpha -p beta --all-targets ", self.args("clippy"))
        self.assertIn("length comparison to zero (in beta)", out)
        self.assertIn("1 edited crates and 1 that use the macros of one, -D warnings", self.row(out, "clippy"))

    # Verus

    CONTRACT_BASE = "verus! { pub open spec fn fits(n: u64) -> bool { n < 10 } }\n"
    CALLER = "verus! { proof fn p() { assert(fits(1)); } }\n"

    def contract_change(self) -> None:
        (self.ws / "alpha" / "src" / "lib.rs").write_text(self.CONTRACT_BASE)
        (self.ws / "beta" / "src" / "lib.rs").write_text(self.CALLER)
        subprocess.run(self.git + ["commit", "-qam", "base"], check=True)
        (self.ws / "alpha" / "src" / "lib.rs").write_text(self.CONTRACT_BASE.replace("n < 10", "n < 11"))
        subprocess.run(self.git + ["commit", "-qam", "widen fits"], check=True)

    def test_a_contract_dependent_is_not_verified(self):  # beta depends on alpha and names fits
        self.contract_change()
        rc, out = self.bar({"beta": "verification results:: 3 verified, 1 errors"}, base="HEAD~1")
        self.assertEqual(rc, 0, out)  # beta's break is coral-main-verus's to find, after merge
        # beta names fits, whose contract changed: coral-main-verus verifies it after merge
        self.assertEqual(self.verus_runs(), ["verus focus -p alpha"])
        summary = out.split("bar.sh summary", 1)[1]  # affected.py still names beta in its own log lines
        self.assertNotIn("contract dependents", summary)
        self.assertNotIn("BAR_CONTRACT_BUDGET_S", out)

    def test_an_edited_caller_is_verified(self):  # negative control: beta edited too, its failure fails the bar
        self.contract_change()
        self.commit("beta/src/lib.rs", "// beta edited\n")
        rc, out = self.bar({"beta": "verification results:: 3 verified, 1 errors"}, base="HEAD~2")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL beta", out)

    # tests

    def test_consumer_tests_leave_the_bar(self):
        self.consumers('"coral/alpha/**" = ["beta"]')
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["alpha/alpha", "gamma/gamma"])
        self.assertNotIn("beta", self.args("test"))

    def reader(self) -> None:
        """Crate `rd` declares a run-time read of data/ (`[package.metadata.coral] reads`); then a commit edits a
        file there and nothing else."""
        (self.ws / "data").mkdir()
        (self.ws / "data" / "table.txt").write_text("1\n")
        self.add_crate("rd", ["vstd"], lib="verus! { proof fn p() {} }\n", verify=True,
                       meta={"coral": {"reads": ["../data"]}})
        self.commit("data/table.txt", "2\n", "edit the data")

    def test_a_reader_is_left_to_main_by_its_name(self):  # tests of crates that a request does not edit run behind the merge
        self.reader()
        rc, out = self.bar(base="HEAD~1")
        self.assertEqual(rc, 0, out)
        for tool in ("cargo-verus", "clippy", "test"):
            self.assertNotIn("-p rd", self.args(tool))
        self.assertIn("reading changed files at run time (coral-main-tests runs their tests): rd", self.row(out, "select"))
        self.assertIn("reader crates left to coral-main-tests: rd", self.row(out, "test"))

    def test_an_edited_reader_is_tested_verified_and_linted(self):  # negative control: rd's own source edited
        self.reader()
        self.commit("rd/src/lib.rs", "// rd edited\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertIn("-p rd", self.args("cargo-verus"))
        self.assertIn("-p rd", self.args("clippy"))
        self.assertIn("rd/rd", self.ran_binaries())
