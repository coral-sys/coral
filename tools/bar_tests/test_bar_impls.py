class BarImpls:
    """The verus lane's last question to its run: did Verus judge every impl that rustc sees (bar.sh, impls_check)? The program and the
    real Verus run in tools/test_impls.py; here it is the stub's."""

    PART_OF = "Bar"

    def test_the_impls_of_each_verified_crate_are_read_from_the_run(self):
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        (call,) = (self.stub / "impls.args").read_text().splitlines()
        self.assertRegex(call, r"^--out \S+/impls --artifacts \S+/verus-artifacts\.jsonl --program coral-server-command --metadata \S+/impls/metadata\.json alpha gamma$")
        self.assertIn("impls judged by Verus: 2 crates, exit 0 in ", self.row(out, "verus"))

    def test_planted_an_impl_verus_skipped_fails_the_lane_by_name(self):
        rc, out = self.bar(STUB_SKIPPED="alpha")
        self.assertEqual(rc, 1, out)
        self.assertIn("refused: crate alpha: impl t::Dev for alpha::A at alpha/src/lib.rs:3:1", out)
        self.assertIn("impls judged by Verus: 2 crates, exit 1, refused alpha: t::Dev for alpha::A in ", self.row(out, "verus"))

    def test_planted_a_host_without_the_program_fails_the_lane(self):
        rc, out = self.bar(STUB_NO_IMPLS="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("verus-lint-impls: not checked", out)
        self.assertIn("impls judged by Verus: 0 crates, exit 2", self.row(out, "verus"))

    def test_a_crate_built_under_verus_without_proofs_is_read_too(self):  # verify = false: Verus judges no impl of it
        self.add_crate("probe", ["vstd"], "pub fn f() {}\n")
        self.commit("probe/src/lib.rs", "struct Two;\nimpl Library for Two { fn f() {} }\n")
        rc, out = self.bar(STUB_SKIPPED="probe")
        self.assertEqual(rc, 1, out)
        self.assertRegex((self.stub / "impls.args").read_text(), r" probe\n$")
        self.assertIn("built under Verus, nothing to verify: probe", self.row(out, "verus"))
        self.assertIn("refused probe: t::Dev for probe::A", self.row(out, "verus"))

    def test_a_run_that_failed_is_not_read(self):  # its files are not all of this run
        rc, out = self.bar(plan={"alpha": "fail"})
        self.assertEqual((rc, (self.stub / "impls.args").exists()), (1, False), out)
