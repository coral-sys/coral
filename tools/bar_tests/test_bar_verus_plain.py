class BarVerusPlain:
    """An edited crate with `verify = false` that coral-main-verus builds under Verus (affected.py's verus_plain=): the verus
    lane's one focus run builds it too. Where such a crate has an `impl` of a trait with a spec fn,
    only a build under Verus's cfg misses that fn (E0046).

    An error of the compiler in a log stops the lanes within 2 s (test_bar_compile_ends.py). What the verus lane itself says and does behind such an error is asked with
    BAR_REST=1, which lets it go on; else the faster of the two decides what a test sees."""

    PART_OF = "Bar"

    IMPL = "struct Two;\nimpl Library for Two { fn f() {} }\n"

    def probe(self, lib: str = "pub fn f() {}\n") -> None:
        """A plain crate `probe` that names vstd and prints no results line; its driver refuses, like rustc under Verus's cfg,
        an `impl Library` with no `env`, in the crate or in the file it compiles in from alpha's tests."""
        self.add_crate("probe", ["vstd"], lib)
        verus = self.stub / "bin" / "verus"
        verus.write_text(verus.read_text().replace("set -- $STUB_VERUS_ARGS\n", f"""set -- $STUB_VERUS_ARGS
if [ "$CARGO_PKG_NAME" = probe ]; then
  src=$(cat {self.ws}/probe/src/lib.rs {self.ws}/alpha/tests/support/table.rs 2> /dev/null)
  if [[ "$src" == *"impl Library for Two"* && "$src" != *"fn env"* ]]; then
    echo 'error[E0046]: not all trait items implemented, missing: `env`' >&2
    echo 'error: could not compile `probe` (lib) due to 1 previous error' >&2
    exit 1
  fi
  exit 0
fi
""", 1))

    def test_an_impl_without_the_traits_spec_fn_fails(self):  # must fail
        self.probe()
        self.commit("probe/src/lib.rs", self.IMPL)
        rc, out = self.bar(BAR_REST="1")
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.verus_runs(), ["verus focus -p probe"])
        self.assertIn("error[E0046]: not all trait items implemented, missing: `env`", out)
        self.assertIn("FAIL probe: does not compile under Verus, though a plain build passes", out)
        self.assertIn("failing: probe", self.row(out, "verus"))

    def test_the_impl_with_it_passes_with_no_results_line(self):  # control
        self.probe()
        self.commit("probe/src/lib.rs", self.IMPL.replace("fn f() {}", "fn f() {} fn env() {}"))
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("ok   probe: built under Verus", out)
        self.assertIn("built under Verus, nothing to verify: probe", self.row(out, "verus"))

    def test_a_file_it_compiles_in_from_another_crate(self):
        mod = '#[path = "../../alpha/tests/support/table.rs"]\nmod table;\n'
        for lib, runs in ((mod, ["verus focus -p probe"]), ("#[cfg(test)]\n" + mod, [])):  # control: test code only
            with self.subTest(lib):
                self.setUp()
                self.probe(lib)
                self.commit("alpha/tests/support/table.rs", self.IMPL)
                rc, out = self.bar(BAR_REST="1")
                self.assertEqual((rc, self.verus_runs()), (1 if runs else 0, runs), out)

    def test_an_edit_of_its_tests_builds_nothing(self):
        self.probe()
        self.commit("probe/tests/t.rs", self.IMPL)
        self.list_target("probe", "test", "t", "tests/t.rs")
        rc, out = self.bar(STUB_TEST_TARGETS="probe:t")
        self.assertEqual((rc, self.verus_runs()), (0, []), out)
        self.assertIn("no verified crate selected", self.row(out, "verus"))

    def test_an_edit_with_no_impl_of_such_a_trait_builds_nothing(self):  # plain cargo checks all of it
        self.probe()
        self.commit("probe/src/lib.rs", "impl Drop for Two { fn drop(&mut self) {} }\n")
        rc, out = self.bar()
        self.assertEqual((rc, self.verus_runs()), (0, []), out)

    def test_it_joins_the_verified_crates_one_run(self):
        self.probe()
        self.commit("probe/src/lib.rs", self.IMPL.replace("fn f() {}", "fn f() {} fn env() {}"))
        self.commit("alpha/src/lib.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.verus_runs(), ["verus focus -p alpha -p probe"])
        self.assertIn("crates expected 1, results lines seen 1", self.row(out, "verus"))

    def test_a_scoped_roots_panic_does_not_hide_it(self):
        """scope_retry clears the run's exit code when a module-scoped root with no Verus item was its only failure: with a
        plain crate beside it, a second run builds that crate."""
        for impl, want in ((self.IMPL, 1), (self.IMPL.replace("fn f() {}", "fn f() {} fn env() {}"), 0)):
            with self.subTest(want):
                self.setUp()
                self.add_crate("eng", ["vstd"], verify=True, meta={"coral": {"verify_scope": "modules"}})
                self.probe()
                self.commit("eng/src/lib.rs", "verus! { use vstd::prelude::*; }\n")
                self.commit("probe/src/lib.rs", impl)
                rc, out = self.bar(base="HEAD~2", BAR_REST="1")
                self.assertEqual(rc, want, out)
                self.assertEqual(len(self.verus_runs()), 2, out)
                self.assertIn("FAIL probe: does not compile under Verus" if want else "ok   probe: built under Verus", out)
