import json
import subprocess


class BarTestScope:
    """Module scope on a plain test crate (`verify_scope = "modules"`, not verified; coral-clean-boot-tests): bar.sh's
    pre-merge run tests only the edited test units, their in-crate users, the units that read an edited data file and
    the units that walk the crate's own tree, and the whole crate for anything it cannot map (a root line other than a
    new `mod`, a re-export, a declared-reads edit, a dependency's manifest or build script, a data file no unit names
    or one a unit may name at run time). A dependency's source edit alone does not check it whole: its tests run after
    the merge in coral-main-tests, as for a diff editing the dependency alone. Each negative control here fails when its
    guard is removed from module_scope."""

    PART_OF = "Bar"

    TC_FILES = {"Cargo.toml": '[package]\nname = "tc"\n\n[package.metadata.coral]\nverify_scope = "modules"\n'
                              'reads = ["../data"]\n',
                "src/lib.rs": "#[cfg(test)]\nmod helper;\n#[cfg(test)]\nmod a_tests;\n#[cfg(test)]\nmod b_tests;\n"
                              "#[cfg(test)]\nmod m;\n#[cfg(test)]\nmod walk_tests;\n#[cfg(test)]\n#[macro_use]\nmod mac;\n"
                              "#[cfg(test)]\nmod mac_tests;\n",
                "src/helper.rs": "pub fn h() {}\n",
                "src/a_tests.rs": "use crate::helper::h;\n#[test]\nfn a() { h(); }\n",
                "src/b_tests.rs": '#[test]\nfn b() { assert!(!include_str!("b_gaps.txt").is_empty()); }\n',
                "src/b_gaps.txt": "gap\n",
                "src/m.rs": "mod s;\n#[test]\nfn m() {}\n",
                "src/m/s.rs": "#[test]\nfn s() {}\n",
                "src/walk_tests.rs": '#[test]\nfn w() { let _ = std::fs::read_dir("../tc"); }\n',
                "src/mac.rs": "macro_rules! mk { () => { 1 } }\n",
                "src/mac_tests.rs": "#[test]\nfn k() { assert_eq!(mk!(), 1); }\n",
                "../data/x.json": "{}\n"}

    def add_test_crate(self) -> None:
        """A plain test crate `tc` (no Verus; dev-depends on alpha; reads ../data), module-scoped, committed."""
        d = self.ws / "tc"
        for f, text in self.TC_FILES.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        meta = json.loads((self.stub / "metadata.json").read_text())
        meta["workspace_members"].append("tc")
        meta["packages"].append({"id": "tc", "name": "tc", "manifest_path": str(d / "Cargo.toml"),
                                 "dependencies": [{"name": "alpha"}],
                                 "metadata": {"coral": {"verify_scope": "modules", "reads": ["../data"]}},
                                 "targets": [{"kind": ["lib"], "name": "tc", "src_path": str(d / "src" / "lib.rs")}]})
        (self.stub / "metadata.json").write_text(json.dumps(meta))
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "tc crate"], check=True)

    def rewrite(self, rel: str, text: str) -> None:
        """Commit `rel` with exactly `text` (commit() appends)."""
        (self.ws / rel).write_text(text)
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", f"rewrite {rel}"], check=True)

    def tc_tests(self, out: str) -> list[str]:
        """tc's test runs as `-p tc --lib -- FILTERS` (its library binary run with the edited units' filters) or
        `-p tc --tests -- ARGS` (every target: a whole-crate run), from the build's cargo test line and the binaries
        the test lane ran."""
        builds = [ln for ln in self.args("test").splitlines() if "-p tc " in ln]
        whole = any(" --tests" in ln for ln in builds)
        runs = [r[len("tc/tc"):].strip() for r in self.ran_binaries() if r.startswith("tc/tc")]
        return [f"-p tc {'--tests' if whole else '--lib'} --{' ' + a if a else ''}" for a in runs]

    def assert_whole(self, out: str, why: str) -> None:
        self.assertIn(f"module-scoped tc checked whole: {why}", out)
        self.assertFalse([c for c in self.tc_tests(out) if "--lib --" in c], out)

    def test_a_plain_test_crate_runs_only_the_edited_units_tests(self):
        self.add_test_crate()
        self.commit("tc/src/b_tests.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        # walk_tests reads the crate's own directory ("../tc"): every scoped run keeps it
        self.assertEqual(self.tc_tests(out), ["-p tc --lib -- b_tests:: walk_tests::"], out)
        self.assertNotIn("-p tc", self.args("cargo-verus"))
        self.assertNotIn("module_roots=tc", (self.tmp / "target").joinpath(*self.log("select.log")).read_text())

    def test_a_new_module_line_in_lib_rs_is_that_modules_edit(self):
        self.add_test_crate()
        (self.ws / "tc/src/c_tests.rs").write_text("#[test]\nfn c() {}\n")
        self.commit("tc/src/lib.rs", "#[cfg(test)]\nmod c_tests;\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --lib -- c_tests:: walk_tests::"], out)

    def test_any_other_lib_rs_line_runs_the_whole_crate(self):  # negative control: root_new_modules
        self.add_test_crate()
        (self.ws / "tc/src/c_tests.rs").write_text("#[test]\nfn c() {}\n")
        self.commit("tc/src/lib.rs", "#[cfg(test)]\nmod c_tests;\npub fn f() {}\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --tests --"], out)
        self.assertNotIn("-p tc", self.args("cargo-verus"))  # a plain crate's root is tested, never verified

    def test_a_removed_module_line_runs_the_whole_crate(self):  # negative control: old declarations kept
        self.add_test_crate()
        self.rewrite("tc/src/lib.rs", self.TC_FILES["src/lib.rs"].replace("#[cfg(test)]\nmod b_tests;\n", ""))
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --tests --"], out)

    def test_a_root_with_tests_of_its_own_runs_them_on_a_new_module(self):  # negative control: root tests
        self.add_test_crate()
        self.commit("tc/src/lib.rs", "#[test]\nfn root_t() {}\n")
        (self.ws / "tc/src/c_tests.rs").write_text("#[test]\nfn c() {}\n")
        self.commit("tc/src/lib.rs", "#[cfg(test)]\nmod c_tests;\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --tests --"], out)

    def test_a_helpers_users_run_with_it(self):  # negative control: crate::m users
        self.add_test_crate()
        self.commit("tc/src/helper.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --lib -- a_tests:: helper:: walk_tests::"], out)

    def test_a_macros_users_run_with_it(self):  # negative control: a macro used by name, not by module path
        self.add_test_crate()
        self.commit("tc/src/mac.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --lib -- mac:: mac_tests:: walk_tests::"], out)

    def test_a_root_reexport_runs_the_whole_crate(self):  # negative control: a module the root re-exports
        self.add_test_crate()
        self.commit("tc/src/lib.rs", "pub use helper::h;\n")
        self.commit("tc/src/helper.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --tests --"], out)

    def test_a_submodule_edit_runs_that_submodule(self):
        self.add_test_crate()
        self.commit("tc/src/m/s.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --lib -- m::s:: walk_tests::"], out)

    def test_a_data_file_runs_its_readers(self):
        self.add_test_crate()
        self.commit("tc/src/b_gaps.txt", "gap 2\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --lib -- b_tests:: walk_tests::"], out)

    def test_a_data_file_no_unit_names_runs_the_whole_crate(self):  # negative control: data_readers
        self.add_test_crate()
        self.commit("tc/src/orphan.txt", "x\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assert_whole(out, "src/orphan.txt is a data file no test unit names")

    def test_a_data_file_a_unit_may_name_at_run_time_runs_the_whole_crate(self):  # negative control: built names
        self.add_test_crate()
        self.commit("tc/src/a_tests.rs", '#[test]\nfn g() { let _ = format!("{}_gaps.txt", "b"); }\n')
        self.commit("tc/src/b_gaps.txt", "gap 2\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assert_whole(out, "src/b_gaps.txt is a data file no test unit names")

    def test_a_declared_reads_edit_runs_the_whole_crate(self):  # negative control: declared reads
        self.add_test_crate()
        self.commit("data/x.json", "{ }\n")
        self.commit("tc/src/b_tests.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assert_whole(out, "data/x.json is read by the crate's tests")

    def test_a_dependency_source_edit_runs_only_the_edited_units(self):
        self.add_test_crate()
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.commit("tc/src/b_tests.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --lib -- b_tests:: walk_tests::"], out)

    def test_a_dependency_manifest_edit_runs_the_whole_crate(self):  # negative control: dependency_dirs manifests
        self.add_test_crate()
        self.commit("alpha/Cargo.toml", '\n[dependencies]\nfoo = "1"\n')  # a build sees it
        self.commit("tc/src/b_tests.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assert_whole(out, "alpha/Cargo.toml is a dependency's manifest or build script")

    def test_a_planted_feature_in_a_dependency_runs_only_the_edited_units(self):  # manifest_edit_inert
        self.add_test_crate()
        self.commit("alpha/Cargo.toml", '\n[features]\nmutant = []\n')  # off by default, named by no crate
        self.commit("tc/src/b_tests.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.tc_tests(out), ["-p tc --lib -- b_tests:: walk_tests::"], out)

    def test_a_dependency_edit_with_a_declared_reads_edit_runs_the_whole_crate(self):  # negative control: reads kept
        self.add_test_crate()
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.commit("data/x.json", "{ }\n")
        self.commit("tc/src/b_tests.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~3")
        self.assertEqual(rc, 0, out)
        self.assert_whole(out, "data/x.json is read by the crate's tests")
