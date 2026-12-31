import os
import json
import subprocess


class BarModuleScope:
    """Module scope (`[package.metadata.coral] verify_scope = "modules"`): bar.sh's pre-merge run verifies and tests a
    module-scoped crate per edited top-level module, in one Verus run, and the whole crate when the diff cannot be
    attributed to modules."""

    PART_OF = "Bar"

    FILES = {"Cargo.toml": '[package]\nname = "eng"\n\n[package.metadata.coral]\nverify_scope = "modules"\n',
             "src/lib.rs": "pub mod store;\npub mod session;\npub mod plain;\n",
             "src/store.rs": "verus! { proof fn s() {} }\n",
             # a fn the selector keeps but the build drops: Verus finds no item in session. target_os is a predicate
             # the selector does not read (affected.cfg_value: unknown, so the code stays, fail closed), and no build
             # host is target_os "none" (cfg(any()), never true, is read as false and dropped by the selector)
             "src/session/mod.rs": "pub mod kv;\nverus! { #[cfg(target_os = \"none\")] proof fn never() {} }\n",
             "src/session/kv.rs": "verus! { proof fn k() {} }\n",
             "src/plain.rs": "pub fn p() {}\n",
             "tests/store_basic.rs": "#[test] fn t() {}\n",
             "tests/kv_use.rs": "use eng::session::kv;\n#[test] fn t() {}\n",
             "tests/other.rs": "#[test] fn t() {}\n"}

    def add_scoped_crate(self, scoped: bool = True) -> None:
        """A crate `eng` (modules store, session with session::kv, plain without verus! code), committed."""
        d = self.ws / "eng"
        for f, text in self.FILES.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text if scoped or f != "Cargo.toml" else '[package]\nname = "eng"\n')
        meta = json.loads((self.stub / "metadata.json").read_text())
        meta["workspace_members"].append("eng")
        coral = {"verify_scope": "modules"} if scoped else {}
        meta["packages"].append({"id": "eng", "name": "eng", "manifest_path": str(d / "Cargo.toml"),
                                 "dependencies": [{"name": "vstd"}],
                                 "metadata": {"verus": {"verify": True}, "coral": coral},
                                 "targets": [{"kind": ["lib"], "name": "eng", "src_path": str(d / "src" / "lib.rs")}]})
        (self.stub / "metadata.json").write_text(json.dumps(meta))
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "eng crate"], check=True)

    def eng_verus_args(self) -> list[str]:
        return [ln for ln in self.verus_runs() if "-p eng" in ln]

    def lib_modules(self, pkg: str = "eng") -> list[str]:
        """What each Verus driver run of PKG's library verified (its --verify-module flags, "+root" for --verify-root),
        as the driver read them from the package's own driver arguments."""
        return [ln.split(": ", 1)[1] for ln in self.args("driver-pkg-modules").splitlines()
                if ln.startswith(f"{pkg}.{pkg}: ")]

    def test_a_test_support_module_verifies_with_the_feature_on(self):  # runner's ready_harness
        # harness is declared under cfg(any(test, feature = "test-support")): the default library build has no such
        # module, so a bar that selects it without the feature fails "could not find module" (and coral-main-verus,
        # which builds without it, never verifies it). The focus run turns the crate's test-support on.
        self.add_scoped_crate()
        d = self.ws / "eng"
        (d / "Cargo.toml").write_text(self.FILES["Cargo.toml"] + '\n[features]\ntest-support = []\n')
        (d / "src" / "lib.rs").write_text(self.FILES["src/lib.rs"]
                                          + '#[cfg(any(test, feature = "test-support"))]\npub mod harness;\n')
        (d / "src" / "harness.rs").write_text("verus! { proof fn h() {} }\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "eng: a test-support module"], check=True)
        self.commit("eng/src/harness.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.eng_verus_args(), ["verus focus -p eng --features eng/test-support"], out)
        self.assertEqual(self.lib_modules(), ["harness"], out)
        self.assertIn("features: eng/test-support", out)

    def test_control_a_default_module_turns_no_feature_on(self):  # the same crate, an edit of a plain-build module
        self.add_scoped_crate()
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.eng_verus_args(), ["verus focus -p eng"], out)

    def test_one_edited_module_verifies_only_it(self):
        self.add_scoped_crate()
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.eng_verus_args(), ["verus focus -p eng"], out)
        self.assertEqual(self.lib_modules(), ["store"], out)
        row = self.row(out, "verus")
        self.assertIn("eng (module-scoped): verified store in the one focus run", row)
        self.assertIn("left to coral-main-verus (in-crate dependents): plain session", row)
        self.assertIn("relied on: note: verifying module store", out)

    def test_a_named_test_beside_a_module_filter_runs_and_changes_no_filter(self):
        # eng runs store's unit tests only: its named test in plain still runs, and the filtered run keeps its filter
        self.let_named_run()
        d = self.ws / "config/consumers"
        d.mkdir(parents=True, exist_ok=True)
        (d / "90-t.toml").write_text('[premerge]\n"coral/eng/src/**" = ["eng=plain::tests::t"]\n')
        self.add_scoped_crate()
        self.commit("eng/src/store.rs", "// edit\n")
        self.name_targets()  # one build: the named run keeps its filter (the stub cargo drops it)
        meta = json.loads((self.stub / "metadata.json").read_text())
        eng = next(p for p in meta["packages"] if p["name"] == "eng")
        eng["targets"] += [{"kind": ["test"], "name": n, "test": True, "src_path": str(self.ws / "eng" / "tests" / f"{n}.rs")}
                           for n in ("store_basic", "kv_use", "other")]
        (self.stub / "metadata.json").write_text(json.dumps(meta))
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        ran = [b for b in self.ran_binaries() if b.startswith("eng/eng")]
        self.assertIn("eng/eng --exact plain::tests::t", ran, out)
        self.assertIn("eng/eng store::", ran, out)
        self.assertNotIn("--skip", " ".join(ran))

    def test_two_edited_modules_verify_in_one_run(self):
        self.add_scoped_crate()
        self.commit("eng/src/session/kv.rs", "// edit\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.eng_verus_args(), ["verus focus -p eng"], out)
        self.assertEqual(self.lib_modules(), ["session store"], out)
        self.assertIn("left to coral-main-verus (in-crate dependents): plain", self.row(out, "verus"))

    def test_a_module_note_under_the_edited_module_counts(self):  # session holds only session::kv's functions
        self.add_scoped_crate()
        self.commit("eng/src/session/kv.rs", "// edit\n")
        rc, out = self.bar({"eng.module.session": "note: verifying module session::kv"})
        self.assertEqual(rc, 0, out)

    def test_an_edited_module_of_only_submodules_verifies_them(self):  # Verus refuses session, lists session::kv
        self.add_scoped_crate()
        self.commit("eng/src/session/kv.rs", "// edit\n")
        rc, out = self.bar(STUB_LIB_MODULES="store session::kv")
        self.assertEqual(rc, 0, out)
        # the first focus run is refused; a second one verifies session as session::kv, the module Verus listed
        self.assertEqual(self.eng_verus_args(), ["verus focus -p eng", "verus focus -p eng"], out)
        self.assertEqual(self.lib_modules(), ["session", "session::kv"], out)
        self.assertIn("note: eng module session has no Verus items of its own; verifying its submodules: session::kv", out)
        row = self.row(out, "verus")
        self.assertIn("second focus run for eng", row)
        self.assertIn("verified session in the one focus run (session as their submodules)", row)

    def test_a_refused_module_fails_and_the_others_still_run(self):  # negative control: refused, nothing listed under it
        # Verus lists only store: session (its verus! code in session::kv) is refused with nothing under it. It fails,
        # and store, which the same refusal stopped, is verified in a second run.
        self.add_scoped_crate()
        self.commit("eng/src/session/kv.rs", "// edit\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2", STUB_LIB_MODULES="store")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL eng: Verus refused module session and lists no module under it", out)
        self.assertEqual(self.eng_verus_args(), ["verus focus -p eng", "verus focus -p eng"], out)
        self.assertEqual(self.lib_modules(), ["session store", "store"], out)
        self.assertIn("relied on: note: verifying module store (driver stderr", out)
        self.assertIn("FAILED session store", self.row(out, "verus"))

    def test_a_module_with_verus_code_only_under_an_off_feature_is_not_selected(self):
        # The fixture's gpu module holds verus! code only under cfg(feature = "hw") (an inline mod and a `mod far;`),
        # which the verus step's default build leaves off, so Verus would refuse the module.
        self.add_scoped_crate()
        gated = ('pub fn host() {}\n#[cfg(feature = "hw")]\nmod pages {\n    verus! { proof fn p() {} }\n}\n'
                 '#[cfg(feature = "hw")]\nmod far;\n')
        self.commit("eng/Cargo.toml", '\n[features]\ndefault = ["on"]\non = []\nhw = []\n', msg="features")
        self.commit("eng/src/lib.rs", "pub mod gpu;\n", msg="declare gpu")
        self.commit("eng/src/gpu/far.rs", "verus! { proof fn f() {} }\n", msg="gated file")
        self.commit("eng/src/gpu.rs", gated)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.eng_verus_args(), [], out)
        self.assertIn("not selected, their verus! code is only under a cfg(feature) the default build leaves off: eng::gpu",
                      out)
        self.assertIn("only under a non-default cfg(feature), not verified: eng::gpu", self.row(out, "verus"))
        # Control: the same code under a feature the default build turns on is selected and verified.
        (self.ws / "eng/src/gpu.rs").unlink()
        self.commit("eng/src/gpu.rs", gated.replace('"hw"', '"on"'))
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.eng_verus_args()[-1:], ["verus focus -p eng"], out)
        self.assertEqual(self.lib_modules()[-1:], ["gpu"], out)

    def test_one_module_without_its_note_fails(self):  # negative control: a module Verus never reached
        self.add_scoped_crate()
        self.commit("eng/src/session/kv.rs", "// edit\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar({"eng.module.session": "-"}, base="HEAD~2")
        self.assertEqual(rc, 1, out)
        self.assertIn('FAIL eng: no "verifying module session" line in this run', out)
        self.assertNotIn('no "verifying module store"', out)

    def test_a_sibling_prefix_note_does_not_count(self):  # negative control: store_x is not under store
        self.add_scoped_crate()
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar({"eng.module.store": "note: verifying module store_x"})
        self.assertEqual(rc, 1, out)
        self.assertIn('no "verifying module store" line', out)

    def test_lib_rs_edit_with_verus_items_adds_the_root(self):  # a root edit that adds Verus items verifies the root
        self.add_scoped_crate()
        self.commit("eng/src/lib.rs", "verus! { proof fn r() {} }\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), ["store +root"], out)
        self.assertIn("eng (module-scoped): verified store and the root", self.row(out, "verus"))
        self.assertIn("-p eng --tests", self.args("test"), "a root edit runs every unit and integration test")

    def test_a_root_holding_verus_items_still_gets_the_root(self):  # a plain edit of a root that holds Verus items
        self.add_scoped_crate()
        self.commit("eng/src/lib.rs", "verus! { proof fn r() {} }\n", msg="root items")
        self.commit("eng/src/lib.rs", "pub fn root_edit() {}\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), [" +root"], out)
        self.assertIn("eng (module-scoped): verified no module and the root", self.row(out, "verus"))

    def test_lib_rs_alone_may_verify_zero(self):  # a root whose Verus items hold no proof obligation
        self.add_scoped_crate()
        self.commit("eng/src/lib.rs", "verus! { spec fn r() -> int { 0 } }\n")
        rc, out = self.bar({"eng": "verification results:: 0 verified, 0 errors"})
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), [" +root"], out)

    def test_a_plain_root_edit_asks_no_root(self):  # Verus panics on --verify-root for a root with no Verus items
        self.add_scoped_crate()
        self.commit("eng/src/lib.rs", "pub fn root_edit() {}\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), ["store"], out)
        self.assertIn("eng (module-scoped): verified store in", self.row(out, "verus"))
        self.assertIn("-p eng --tests", self.args("test"), "a root edit still runs every unit and integration test")

    def test_deleting_a_mod_line_from_an_itemless_root_passes(self):  # `pub mod item_rows;` and its file deleted
        self.add_scoped_crate()
        (self.ws / "eng/src/lib.rs").write_text("pub mod store;\npub mod session;\n")
        (self.ws / "eng/src/plain.rs").unlink()
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "delete plain"], check=True)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), [], out)
        self.assertIn("eng (module-scoped): no edited module holds verus! code, nothing to verify", self.row(out, "verus"))
        self.assertIn("-p eng --tests", self.args("test"), "a root edit still runs every unit and integration test")

    def test_a_root_whose_verus_code_holds_no_item_is_verified_without_it(self):
        # affected.py sees verus! code in the root, so the root is asked; Verus panics (the block holds only a `use`),
        # which says the root holds nothing to verify: the modules are verified in a second run without the root.
        self.add_scoped_crate()
        self.commit("eng/src/lib.rs", "verus! { use vstd::prelude::*; }\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), ["store +root", "store"], out)
        self.assertIn("eng's root holds no Verus items (Verus panics on --verify-root)", out)
        self.assertIn("eng (module-scoped): verified store in the one focus run", self.row(out, "verus"))
        self.assertNotIn("and the root", self.row(out, "verus"))

    def test_a_root_alone_with_no_verus_item_has_nothing_to_verify(self):
        self.add_scoped_crate()
        self.commit("eng/src/lib.rs", "verus! { use vstd::prelude::*; }\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), [" +root"], out)
        self.assertIn("eng (module-scoped): the edited root holds no Verus items, nothing to verify", self.row(out, "verus"))
        self.assertIn("impls not read, left to coral-main-verus (the edited root was not built): eng", self.row(out, "verus"))

    def test_a_root_panic_does_not_hide_module_errors(self):  # negative control: the second run is judged
        self.add_scoped_crate()
        self.commit("eng/src/lib.rs", "verus! { use vstd::prelude::*; }\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar({"eng": "verification results:: 4 verified, 1 errors"}, base="HEAD~2")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL eng: 1 errors", out)

    def test_a_build_stopped_by_a_real_error_is_not_retried(self):  # an error in a crate that eng needs
        # cargo stops at another crate's Verus error before it reaches eng: no refused module or root panic in the run,
        # so a second focus run would stop the same way. eng is reported unchecked, not as its modules failing.
        self.add_scoped_crate()
        stop = self.stub / "bin" / "cargo"
        stop.write_text(stop.read_text().replace('-p | --package)\n          p=$2; shift 2\n',
                                                 '-p | --package)\n          p=$2; shift 2\n'
                                                 '          [ "$p" = "${STUB_STOP_AT:-}" ] && '
                                                 '{ echo "error: could not compile \\`dep\\` (lib) due to 1 previous error" >&2; '
                                                 'exit 101; }\n', 1))
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(STUB_STOP_AT="eng")
        self.assertEqual(rc, 1, out)
        self.assertNotIn("second focus run", out)
        self.assertIn("FAIL eng (module-scoped): not built in this run (the build stopped at an earlier failure: dep)", out)
        self.assertIn("eng (module-scoped): NOT CHECKED store: the build stopped at an earlier failure in dep",
                      self.row(out, "verus"))
        self.assertNotIn("FAILED store", self.row(out, "verus"))

    def test_a_types_only_verus_module_selects_nothing(self):  # serve::plugins (types, associated types)
        self.add_scoped_crate()
        self.commit("eng/src/lib.rs", "pub mod plug;\n", msg="declare plug")
        self.commit("eng/src/plug.rs", "verus! {\npub struct Deployed;\npub trait Plugins { type Store; }\n"
                                       "impl Plugins for Deployed { type Store = u8; }\npub const N: u64 = 4;\n}\n")
        rc, out = self.bar({"eng": "verification results:: 0 verified, 0 errors"})
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), [], out)
        self.assertIn("eng (module-scoped): no edited module holds verus! code, nothing to verify", self.row(out, "verus"))

    def test_a_module_with_a_fn_that_verifies_zero_still_fails(self):  # negative control: 0 verified is never accepted
        self.add_scoped_crate()
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar({"eng": "verification results:: 0 verified, 0 errors"})
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.lib_modules(), ["store"], out)
        self.assertIn("FAIL eng: 0 verified", out)

    def test_a_planted_feature_in_the_crates_manifest_keeps_the_module_scope(self):  # else the bar runs the crate whole
        self.add_scoped_crate()
        self.commit("eng/Cargo.toml", '\n[features]\n', msg="a features table")
        self.commit("eng/Cargo.toml", "# the planted controls' switch\nmutant = []\n", msg="the switch")
        self.commit("eng/src/store.rs", '#[cfg(all(feature = "mutant", coral_mut = "mut-store-skip"))]\nfn planted() {}\n')
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), ["store"], out)
        self.assertNotIn("checked whole", out)

    def test_cargo_toml_edit_verifies_the_crate_whole(self):  # fail closed
        self.add_scoped_crate()
        self.commit("eng/Cargo.toml", '\n[dependencies]\nalpha = { path = "../alpha" }\n')
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("module-scoped eng checked whole: Cargo.toml", out)
        self.assertEqual(len(self.eng_verus_args()), 1, out)
        self.assertNotIn("--verify-module", self.eng_verus_args()[0])

    def test_a_crate_without_the_opt_in_is_verified_whole(self):
        self.add_scoped_crate(scoped=False)
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("--verify-module", self.args("cargo-verus"))
        self.assertNotIn("module-scoped", self.row(out, "verus"))

    def test_a_cached_replay_fails(self):  # negative control: the evidence rule (the driver ran this run)
        self.add_scoped_crate()
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(STUB_FRESH="eng", STUB_REPLAY="note: verifying module store")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL eng: the Verus driver did not run for it in this run", out)

    def test_a_module_without_verus_code_is_tested_not_verified(self):
        self.add_scoped_crate()
        self.commit("eng/src/plain.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.eng_verus_args(), [], out)
        self.assertIn("no edited module holds verus! code", self.row(out, "verus"))
        self.assertIn("-p eng --lib --message-format", self.args("test"))
        self.assertEqual(self.ran_binaries(), ["eng/eng plain::"])

    def test_tests_run_for_the_edited_modules_and_their_users(self):
        self.add_scoped_crate()
        self.commit("eng/src/session/kv.rs", "// edit\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2", STUB_TEST_TARGETS="eng:store_basic eng:kv_use eng:other")
        self.assertEqual(rc, 0, out)
        # store_basic by its name's prefix, kv_use by its `use eng::session::kv`; other by neither
        self.assertIn("-p eng --lib --test kv_use --test store_basic", self.args("test"))
        self.assertEqual(self.ran_binaries(), ["eng/eng session:: store::", "eng/kv_use", "eng/store_basic"])
        self.assertIn("eng (unit tests of: session,store; integration tests: kv_use,store_basic)",
                      self.row(out, "test"))

    def test_a_test_module_build_rs_declares_runs_by_its_own_filter(self):
        # coral-clean-boot-tests: build.rs declares each src/<name>.rs as a `#[cfg(test)] mod` through a macro the
        # root includes, so the root names no module; an edited or a new test file still runs only its own unit
        self.add_scoped_crate()
        self.commit("eng/build.rs", "fn main() {}\n")
        self.commit("eng/src/lib.rs", 'include!(concat!(env!("OUT_DIR"), "/test_modules.rs"));\n'
                                      "boot_test_modules!();\n")
        self.commit("eng/src/x_tests.rs", "#[test]\nfn x() {}\n")
        self.commit("eng/src/x_tests.rs", "#[test]\nfn x() {}\n// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["eng/eng x_tests::"], out)
        (self.stub / "bins.args").unlink()
        self.commit("eng/src/y_tests.rs", "#[test]\nfn y() {}\n")  # a new file: no root edit
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["eng/eng y_tests::"], out)

    def test_an_integration_target_needing_features_is_left_to_main(self):
        # `cargo test --test cpu_toy` without cpu_toy's required-features is refused by cargo ("target
        # cpu_toy requires the features: dev-serve, ..."), which failed the bar; such a target runs after merge
        self.add_scoped_crate()
        meta = json.loads((self.stub / "metadata.json").read_text())
        eng = next(p for p in meta["packages"] if p["name"] == "eng")
        eng["targets"].append({"kind": ["test"], "name": "kv_use", "required-features": ["dev-a", "dev-b"],
                               "src_path": str(self.ws / "eng" / "tests" / "kv_use.rs")})
        (self.stub / "metadata.json").write_text(json.dumps(meta))
        self.commit("eng/src/session/kv.rs", "// edit\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertIn("-p eng --lib --test store_basic --message-format", self.args("test"))
        self.assertIn("eng's kv_use needs features and is not edited: not run here", self.row(out, "test"))
        self.assertNotIn("--features", self.args("test"))

    def test_an_edited_feature_gated_test_file_runs_with_its_features(self):
        # `cargo test --test T` skips a target with required-features and compiles a whole-file
        # `#![cfg(feature = ..)]` to 0 tests, so a PR could edit such a file and pass with none of it run
        self.add_scoped_crate()
        meta = json.loads((self.stub / "metadata.json").read_text())
        eng = next(p for p in meta["packages"] if p["name"] == "eng")
        eng["targets"] += [{"kind": ["test"], "name": n, "src_path": str(self.ws / "eng" / "tests" / f"{n}.rs"), **f}
                           for n, f in (("kv_use", {"required-features": ["dev-a", "dev-b"]}), ("gated", {}))]
        (self.stub / "metadata.json").write_text(json.dumps(meta))
        self.commit("eng/tests/kv_use.rs", "#[test]\nfn one() {}\n#[test]\n#[ignore]\nfn slow() {}\n")
        self.commit("eng/tests/gated.rs", '//! doc\n#![cfg(feature = "dev-c")]\n#[test]\nfn two() {}\n')
        said = "".join(f"test {t} ... ok\\n" for t in ("t", "one", "two"))  # the stub cargo drops the names of a run with features
        rc, out = self.bar(base="HEAD~2", STUB_TEST_TARGETS="eng:kv_use eng:gated", STUB_TEST_OUT=said)
        self.assertEqual(rc, 0, out)
        named = "== test: named tests: cargo test --no-fail-fast -p eng "
        self.assertRegex(out, named + r"--features dev-a,dev-b --test kv_use -- --exact (t )?one\n")  # not `slow`
        self.assertIn(named + "--features dev-c --test gated -- --exact two\n", out)
        self.assertIn("--features dev-c --test gated", self.args("test"))
        self.assertIn("eng's kv_use runs with its features, as named tests", self.row(out, "test"))

    # --- the one focus run: whole crates and module-scoped crates in one cargo-verus invocation

    def test_a_whole_crate_and_a_scoped_crate_verify_in_one_run(self):
        self.add_scoped_crate()
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.verus_runs(), ["verus focus -p alpha -p eng"], out)
        self.assertEqual(self.lib_modules("alpha"), [""], out)  # alpha verified whole: no module flag reached it
        self.assertEqual(self.lib_modules(), ["store"], out)
        row = self.row(out, "verus")
        self.assertIn("crates expected 1, results lines seen 1", row)
        self.assertIn("eng (module-scoped): verified store in the one focus run", row)

    def test_a_scoped_crates_bin_is_built_unverified(self):
        # the --lib module runs never built a scoped crate's bins; in the one run they get --no-verify (a bin has none
        # of the library's modules, so the module flags would fail it)
        self.add_scoped_crate()
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(STUB_BINS="eng:eng-cli")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.lib_modules(), ["store"], out)
        self.assertNotIn("eng.eng_cli", self.args("driver-pkg-modules"), "the bin was verified")

    def test_no_per_package_driver_arguments_fails_closed(self):  # negative control: cargo-verus changed its handoff
        self.add_scoped_crate()
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar(STUB_NO_PKG_ARGS="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("no __VERUS_DRIVER_ARGS_FOR_eng-* from cargo-verus: cannot scope its modules", out)
        self.assertIn("FAIL eng: the Verus driver did not run for it in this run", out)

    def test_a_partial_line_never_passes_a_whole_crate(self):  # negative control: the flag reaching a whole crate
        self.add_scoped_crate()
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.commit("eng/src/store.rs", "// edit\n")
        rc, out = self.bar({"alpha": "verification results:: 5 verified, 0 errors (partial verification with `--verify-*`)"},
                           base="HEAD~2")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: compiler run", out)

    # --- a coral-std-shaped crate: root lib.rs at the crate directory, `#[path]` modules in their old directories,
    # some modules in verus! (ops), some plain Rust (models), and kernel data beside the package

    STD_FILES = {"Cargo.toml": '[package]\nname = "stdx"\ninclude = ["/Cargo.toml", "/lib.rs", "/ops/**/*.rs", '
                               '"/models/**/*.rs"]\n\n[lib]\npath = "lib.rs"\n\n[package.metadata.coral]\n'
                               'verify_scope = "modules"\n',
                 "lib.rs": '#[cfg(feature = "models")]\npub mod models {\n    #[path = "rwkv7/src/lib.rs"]\n'
                           '    pub mod rwkv7;\n}\npub mod ops {\n    #[path = "rwkv7/src/lib.rs"]\n    pub mod rwkv7;\n'
                           '    #[path = "ssd/src/lib.rs"]\n    pub mod ssd;\n}\n',
                 "ops/rwkv7/src/lib.rs": "pub mod wkv7;\n",
                 "ops/rwkv7/src/wkv7.rs": "verus! { proof fn w() {} }\n",
                 "ops/ssd/src/lib.rs": "verus! { proof fn s() {} }\n",
                 "models/rwkv7/src/lib.rs": "pub mod spec;\n",
                 "models/rwkv7/src/spec.rs": "pub fn spec() {}\n",
                 "kernels/h100/a.cu": "// vendored\n"}

    def add_std_crate(self) -> None:
        d = self.ws / "stdx"
        for f, text in self.STD_FILES.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        meta = json.loads((self.stub / "metadata.json").read_text())
        meta["workspace_members"].append("stdx")
        meta["packages"].append({"id": "stdx", "name": "stdx", "manifest_path": str(d / "Cargo.toml"),
                                 "dependencies": [{"name": "vstd"}],
                                 "metadata": {"verus": {"verify": True}, "coral": {"verify_scope": "modules"}},
                                 "targets": [{"kind": ["lib"], "name": "stdx", "src_path": str(d / "lib.rs")}]})
        (self.stub / "metadata.json").write_text(json.dumps(meta))
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "stdx crate"], check=True)

    def stdx_verus_args(self) -> list[str]:
        return [ln for ln in self.verus_runs() if "-p stdx" in ln]

    def stdx_test_runs(self) -> list[str]:
        return [r for r in self.ran_binaries() if r.startswith("stdx/")]

    def test_path_module_edit_verifies_only_that_module(self):
        self.add_std_crate()
        self.commit("stdx/ops/rwkv7/src/wkv7.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.stdx_verus_args(), ["verus focus -p stdx"], out)
        # ops::rwkv7's own file holds only `pub mod wkv7;` (Verus would refuse it): its edited verus submodule
        self.assertEqual(self.lib_modules("stdx"), ["ops::rwkv7::wkv7"], out)
        self.assertIn("relied on: note: verifying module ops::rwkv7::wkv7", out)
        self.assertEqual(self.stdx_test_runs(), ["stdx/stdx ops::rwkv7::"])

    def test_plain_module_of_a_mixed_crate_is_tested_not_verified(self):
        # a plain-Rust module's edit builds and runs its tests and never asks Verus for a "verifying module" note
        self.add_std_crate()
        self.commit("stdx/models/rwkv7/src/spec.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.stdx_verus_args(), [], out)
        self.assertIn("stdx (module-scoped): no edited module holds verus! code", self.row(out, "verus"))
        self.assertEqual(self.stdx_test_runs(), ["stdx/stdx models::rwkv7::"])

    def test_plain_and_verified_modules_together_verify_only_the_verified_one(self):
        self.add_std_crate()
        self.commit("stdx/models/rwkv7/src/spec.rs", "// edit\n")
        self.commit("stdx/ops/ssd/src/lib.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.stdx_verus_args(), ["verus focus -p stdx"], out)
        self.assertEqual(self.lib_modules("stdx"), ["ops::ssd"], out)
        self.assertEqual(self.stdx_test_runs(), ["stdx/stdx ops::ssd:: models::rwkv7::"])  # verified, then plain

    def test_root_lib_rs_outside_src_adds_the_root(self):
        self.add_std_crate()
        self.commit("stdx/lib.rs", "verus! { proof fn r() {} }\n")
        rc, out = self.bar({"stdx": "verification results:: 0 verified, 0 errors"})
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.stdx_verus_args(), ["verus focus -p stdx"], out)
        self.assertEqual(self.lib_modules("stdx"), [" +root"], out)

    def test_kernel_data_beside_the_package_selects_nothing(self):
        self.add_std_crate()
        self.commit("stdx/kernels/h100/a.cu", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.stdx_verus_args(), [], out)
        self.assertNotIn("stdx", self.row(out, "verus"))

    def test_an_unattributable_file_checks_the_crate_whole(self):  # negative control: fail closed
        self.add_std_crate()
        self.commit("stdx/build.rs", "fn main() {}\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("module-scoped stdx checked whole: build.rs", out)
        self.assertNotIn("--verify-module", " ".join(self.stdx_verus_args()))
