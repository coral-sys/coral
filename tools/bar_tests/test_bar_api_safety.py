import json
import re
import shutil
import subprocess
from pathlib import Path

LLM_EQ = Path(__file__).resolve().parents[3]


class BarApiSafety:
    """An edited crate whose Cargo.toml asks for `check-api-safety` (tools/api_safety.py): the verus lane's one focus run
    gives it Verus's flag, and the lane passes only on that run's record. The real Verus and rustc run in
    tools/test_api_safety.py; here `cargo rustc` is the stub's."""

    PART_OF = "Bar"

    def flags(self, name: str = "alpha") -> str:
        (f,) = Path(self.tmp / "target" / "bar").glob(f"*/shim/api-safety/{name}")
        return f.read_text()

    ROOTS = {"coral-first": "engines/shared/first", "coral-nested": "engines/one/card-session"}  # a root at each of the two places

    def serving(self, roots: dict[str, str] = ROOTS, wire: str = "runtime/requests", low: tuple[str, ...] = (), **scope: str) -> None:
        """coral-runtime-serving, which asks for nothing, a crate of runtime/requests and the crates `roots`, which ask: committed. A root names
        coral-runtime-serving and beta (one of `low` coral-runtime-requests alone), and alpha as a dev-dependency. With them the tools that `hygiene.py --roots` loads."""
        for name, at in {"coral-runtime-serving": "runtime/serving", "coral-runtime-requests": wire, **roots}.items():
            plain = name == "coral-runtime-requests"
            self.add_crate(name, ["coral-runtime-requests"] if name in low else ["coral-runtime-serving", "beta"] if name in roots else [] if plain else ["vstd"],
                           "pub fn f() {}\n" if plain else "verus! { proof fn p() {} }\n", verify=not plain,
                           meta={"coral": scope} if scope and name == "coral-runtime-serving" else None)
            (self.ws / at).parent.mkdir(parents=True, exist_ok=True)
            (self.ws / name).rename(self.ws / at)
            p = self.stub / "metadata.json"
            p.write_text(p.read_text().replace(f"{self.ws}/{name}/", f"{self.ws}/{at}/"))
        meta = json.loads(p.read_text())
        for k in meta["packages"]:
            if k["name"] in roots:
                k["dependencies"].append({"name": "alpha", "kind": "dev"})
        p.write_text(json.dumps(meta))
        if roots:
            self.ask(*roots)
        tables = re.findall(r'"(\w+\.tsv)"', (LLM_EQ / "coral/tools/hygiene.py").read_text())
        for f in ("coral/tools/hygiene.py", "coral/tools/claim_ledger.py", "coral/tools/wall_clock.py", "coral/tools/trust_sign.py", "coral/tools/rust_items.py", "coral/tools/claim_reach.py", "ci/public_text_check.py",
                  *(f"coral/tools/{t}" for t in set(tables))):
            shutil.copy(LLM_EQ / f, self.ws.parent / f)
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "coral-runtime-serving and its roots"], check=True)

    WITH_REQUIRES = "verus! { pub fn f(n: u64) requires n < 10 { } }\n"

    def roots_name(self, at: str = "runtime/serving/src/lib.rs", text: str = WITH_REQUIRES, **says: str) -> None:
        """The library `at` with a contract, and what the roots' sources say (first=, nested=), committed: what main has."""
        (self.ws / at).write_text(text)
        for name, said in {"first": "f(1);", "nested": "f(1);", **says}.items():
            (self.ws / {"first": "engines/shared/first", "nested": "engines/one/card-session"}[name] / "src/lib.rs").write_text(f"verus! {{ fn main_loop() {{ {said} }} }}\n")
        subprocess.run(self.git + ["commit", "-qam", "a contract below the roots"], check=True)

    def write(self, at: str, text: str) -> None:
        """`at` holds `text` and nothing else, committed."""
        (self.ws / at).write_text("")
        self.commit(at, text)

    def asks(self, at: str, text: str, *whole: str, says: str = "") -> None:
        """An edit that leaves `text` in `at` runs Verus on `whole` in one run; `says` is in what the check prints."""
        self.write(at, text)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.verus_runs(), ["verus focus " + " ".join(f"-p {c}" for c in whole)] if whole else [], out)
        self.assertIn(says, out)

    def checks_every_root(self, at: str, text: str, *others: str) -> None:
        """An edit of `at` (a comment behind what it holds, or else the whole text) runs Verus on `others` and on both roots, and api_safety.py on both."""
        self.commit(at, text) if text.startswith(("// edit", "# edit")) or not (self.ws / at).exists() else self.write(at, text)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.verus_runs(), ["verus focus " + " ".join(f"-p {c}" for c in (*others, *self.ROOTS))], out)
        self.assertIn("api-safety of coral-first coral-nested: exit 0", self.row(out, "verus"))
        for name in self.ROOTS:
            self.assertIn("--no-cheating", self.flags(name))
            self.assertIn(f"{name}: 5 verified with --no-external-by-default -V check-api-safety --no-cheating", out)

    BELOW = "runtime/serving/src/lib.rs"

    def test_a_changed_requires_of_what_the_roots_name_checks_every_root(self):
        self.serving()
        self.roots_name()
        self.checks_every_root(self.BELOW, self.WITH_REQUIRES.replace("n < 10", "n < 9"), "coral-runtime-serving")

    def test_a_move_whose_paths_no_one_argument_holds_is_judged(self):  # checked_roots.py and edited_targets_py read them all
        self.serving()
        self.roots_name()
        self.plant_long_paths()
        self.move_long_paths()
        self.checks_every_root(self.BELOW, self.WITH_REQUIRES.replace("n < 10", "n < 9"), "coral-runtime-serving")

    def test_a_changed_requires_in_any_other_crate_a_root_names_checks_every_root(self):
        self.serving()
        self.roots_name("beta/src/lib.rs")
        self.checks_every_root("beta/src/lib.rs", self.WITH_REQUIRES.replace("n < 10", "n < 9"), "beta")

    def test_a_root_is_asked_for_the_contracts_that_it_names_alone(self):
        self.serving()
        self.roots_name(nested="g(1);")
        self.asks(self.BELOW, self.WITH_REQUIRES.replace("n < 10", "n < 9"), "coral-runtime-serving", "coral-first", says="checked roots left to coral-main-verus: 1 of 2 (coral-nested): they name no item whose contract this request changes")

    def test_a_body_alone_checks_no_root(self):  # the roots' own proofs take seconds, and what they stand on takes minutes to build
        self.serving()
        self.roots_name()
        self.asks(self.BELOW, self.WITH_REQUIRES.replace("{ }", "{ let m = n; }"), "coral-runtime-serving", says="checked roots left to coral-main-verus: 2 of 2 (coral-first coral-nested)")

    LEFT = "checked roots left to coral-main-verus: 2 of 2 (coral-first coral-nested)"

    def test_what_a_root_does_not_name_itself_is_mains(self):
        """What it stands on takes minutes to build, and coral-main-verus proves every root behind the landing."""
        small = "verus! { pub open spec fn small(n: u64) -> bool { n < 10 }\npub fn f(n: u64) requires small(n) { } }\n"
        for why, old, new in (("a contract that speaks of a changed one", small, small.replace("n < 10", "n < 9")), ("a file that does not parse", "pub fn g() {}\n", "pub fn g( {}\n"),
                              ("a trait", "verus! { pub trait T { fn a(&self) -> u64; } }\n", "verus! { pub trait T { fn a(&self) -> u32; } }\n"),
                              ("a macro", "macro_rules! m { () => { 1 } }\n", "macro_rules! m { () => { 2 } }\n"), ("a public use", "pub use crate::a::b;\nmod a { pub fn b() {} }\n", "pub use crate::c::b;\nmod c { pub fn b() {} }\n")):
            with self.subTest(why):
                self.setUp()
                self.serving()
                self.roots_name(text=old)
                self.asks(self.BELOW, new, "coral-runtime-serving", says=self.LEFT)

    def test_a_table_or_a_manifest_below_the_roots_is_mains(self):
        manifest = '[package]\nname = "coral-runtime-serving"\nversion = "0.1.0"\nedition = "2021"\n[package.metadata.verus]\nverify = true\n'
        for at, text in (("runtime/serving/src/kernels.txt", "one\n"), ("runtime/serving/Cargo.toml", manifest + "no-vstd = true\n")):
            with self.subTest(at):
                self.setUp()
                self.serving()
                self.roots_name()
                self.write("runtime/serving/Cargo.toml", manifest)
                self.write(at, text)
                rc, out = self.bar()
                self.assertEqual((rc, self.verus_runs()), (0, ["verus focus -p coral-runtime-serving"]), out)
                self.assertIn(self.LEFT, out)

    def test_planted_without_an_answer_every_root_is_checked(self):
        self.serving()
        self.roots_name(first="", nested="")
        (self.ws / "tools/checked_roots.py").write_text("raise SystemExit('planted')\n")
        subprocess.run(self.git + ["commit", "-qam", "a rule that fails"], check=True)
        self.checks_every_root(self.BELOW, self.WITH_REQUIRES.replace("{ }", "{ let m = n; }"), "coral-runtime-serving")

    # Where plain data stands or moves to (api_safety.py, LAYER_1), said here once more. In pieces: no real folder is named here before it is there.
    PLAIN_DATA = ("plan" + "/schema", "runtime" + "/requests", "server" + "/frontends/traits")

    def test_a_root_on_plain_data_alone_is_checked_for_any_edit_of_it(self):  # nothing long is built for it; the other root is main's
        for at in self.PLAIN_DATA:
            with self.subTest(at):
                self.setUp()
                self.serving(wire=f"{at}/one", low=("coral-first",))
                self.commit(f"{at}/one/src/lib.rs", "// edit\n")
                rc, out = self.bar()
                self.assertEqual((rc, self.verus_runs()), (0, ["verus focus -p coral-first"]), out)
                self.assertIn("checked root coral-first: proved here, stands on coral-runtime-requests and plain data alone", out)
                self.assertIn("checked roots left to coral-main-verus: 1 of 2 (coral-nested)", out)

    def test_planted_a_place_that_api_safety_py_does_not_name_checks_no_root(self):  # so the bar has the list from there, and none of its own
        for at in self.PLAIN_DATA:
            with self.subTest(at):
                self.setUp()
                self.serving(wire=f"{at}/one", low=("coral-first",))
                tool = self.ws / "tools/api_safety.py"
                self.assertEqual(tool.read_text().count(f'"{at}"'), 1)
                tool.write_text(tool.read_text().replace(f'"{at}"', '"no/such/place"'))
                subprocess.run(self.git + ["commit", "-qam", "a place is gone from the list"], check=True)
                self.commit(f"{at}/one/src/lib.rs", "// edit\n")
                rc, out = self.bar()
                self.assertEqual((rc, self.verus_runs()), (0, []), out)

    def test_an_edit_of_api_safety_py_checks_no_root(self):
        self.serving()
        self.commit("tools/api_safety.py", "# edit\n")
        rc, out = self.bar()
        self.assertEqual((rc, self.verus_runs()), (0, []), out)

    def test_a_module_scoped_crate_beside_a_root(self):  # no crate verified whole: an empty list under `set -u`
        self.serving(low=("coral-first",), verify_scope="modules")
        self.commit(self.BELOW, "// edit\n")  # a comment: no module of its own to verify
        self.commit("runtime/requests/src/lib.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual((rc, self.verus_runs()), (0, ["verus focus -p coral-first"]), out)

    def test_planted_a_root_no_edit_touched_fails_the_lane(self):  # what an edit of coral-runtime-serving broke in it
        self.serving()
        self.roots_name()
        self.write(self.BELOW, self.WITH_REQUIRES.replace("n < 10", "n < 9"))
        rc, out = self.bar(STUB_LEAK="coral-nested")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL api-safety: coral-nested: a public item shows what is not of Layer 1", out)
        self.assertIn("api-safety of coral-first coral-nested: exit 1", self.row(out, "verus"))

    def test_an_edited_root_joins_the_run_once(self):
        self.serving()
        self.roots_name()
        self.write(self.BELOW, self.WITH_REQUIRES.replace("n < 10", "n < 9"))
        self.commit("engines/shared/first/src/lib.rs", "verus! { fn main_loop() { f(2); } }\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        (run,) = self.verus_runs()
        self.assertEqual(sorted(run.split(" -p ")[1:]), ["coral-first", "coral-nested", "coral-runtime-serving"])

    def test_another_edit_checks_no_root(self):  # control: a dev-dependency of a root, and coral-runtime-serving's tests alone
        self.serving()
        self.list_target("coral-runtime-serving", "test", "t", "tests/t.rs")
        for at, runs in (("alpha/src/lib.rs", ["verus focus -p alpha"]), ("runtime/serving/tests/t.rs", [])):
            with self.subTest(at):
                (self.stub / "cargo-verus.args").unlink(missing_ok=True)
                self.commit(at, "// edit\n")
                rc, out = self.bar(STUB_TEST_TARGETS="coral-runtime-serving:t")
                self.assertEqual((rc, self.verus_runs()), (0, runs), out)

    def test_planted_a_place_of_roots_with_none_fails(self):  # nothing would judge what plain Rust calls
        self.serving({})
        self.commit("engines/shared/README.md", "moved\n")
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn("hygiene: engines/shared/ holds no crate", out)

    def test_a_believed_function_of_another_crate_is_red(self):
        """The one run writes what the crate reaches, and api_safety.py reads it: STUB_BELIEVES has alpha reach one that nobody proved."""
        self.ask()
        rc, out = self.bar(STUB_BELIEVES="alpha")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL api-safety: alpha: reaches `low::f` (of low::): its body is believed", out)

    def test_a_crate_that_asks_gets_the_flag_in_the_one_run(self):
        self.ask()
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(self.args("cargo-verus").splitlines()), 1)
        self.assertTrue(self.flags().endswith(
            "__VERUS_DRIVER_ARGS_SEP__".join(["", "--no-external-by-default", "-V", "check-api-safety", "--no-cheating\n"])))
        self.assertIn("api-safety of alpha: exit 0", self.row(out, "verus"))
        self.assertIn("alpha: 5 verified with --no-external-by-default -V check-api-safety --no-cheating", out)

    def test_what_the_lint_needs_is_built_beside_verus_and_waited_for(self):  # behind the proofs that build takes 2 to 7 minutes
        self.ask()
        rc, out = self.bar(STUB_WARM_S="4")
        self.assertEqual(rc, 0, out)
        self.assertRegex((self.stub / "warm.args").read_text(), r"\Acheck --keep-going -Zpublic-dependency --manifest-path \S+ --lib -p alpha\n\Z")  # once, and no `late`: the lint began behind it
        self.assertIn("api-safety of alpha: exit 0", self.row(out, "verus"))

    def test_a_red_verus_does_not_wait_for_that_build(self):
        self.ask()
        verus = self.stub / "bin" / "cargo-verus"  # red once that build has begun (at most 30 s), else it could be ended before its first word
        verus.write_text(verus.read_text().replace("#!/bin/bash\n", '#!/bin/bash\nfor _ in {1..600}; do [ ! -s "$STUB_DIR/warm.args" ] || break; sleep 0.05; done\n', 1))
        rc, out = self.bar(STUB_NO_PKG_ARGS="1", STUB_WARM_S="60", STUB_REAL_TIMEOUT="api_safety.py warm")  # the true one, which hands the signal on to what it began
        self.assertEqual(rc, 1, out)
        self.assertTrue((self.stub / "warm.args").exists())
        self.assertFalse((self.stub / "warm.end").exists(), "the check waited for it")
        self.assertNotIn("api-safety of alpha", out)

    def test_a_warm_crate_that_asks_runs_again(self):  # a pass recorded before the crate asked is not one with the flag
        self.assertEqual(self.bar()[0], 0)
        self.ask()
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("alpha: 5 verified with --no-external-by-default -V check-api-safety --no-cheating", out)

    def test_no_crate_asks_nothing_runs(self):
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("api-safety", self.row(out, "verus"))
        self.assertEqual(list((self.tmp / "target" / "bar").glob("*/shim/api-safety")), [])

    def test_planted_a_leaked_type_fails_the_verus_lane(self):
        self.ask()
        rc, out = self.bar(STUB_LEAK="alpha")
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"FAIL api-safety: alpha: a public item shows what is not of Layer 1 \(plan/schema, [^)]*\): type `Tracked`")
        self.assertIn("api-safety of alpha: exit 1", self.row(out, "verus"))

    def test_planted_a_misspelt_key_fails(self):
        self.ask(**{"check-api-saftey": True})
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn("unknown key 'check-api-saftey'", out)
        self.assertIn("a crate asks in a form nothing checks", self.row(out, "verus"))

    def test_planted_no_driver_arguments_fail(self):  # a cargo-verus that no longer sets them
        self.ask()
        rc, out = self.bar(STUB_NO_PKG_ARGS="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("cannot ask for check-api-safety", out)
