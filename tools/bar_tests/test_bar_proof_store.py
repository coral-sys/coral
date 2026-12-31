# A stand-in for ci/proof_store.py: `take` says the crates of $STUB_KEPT ("alpha:7") and lays Verus's output of each; every call is written down.
STORE = r'''import os, sys
a = sys.argv[1:]
open(os.environ["STUB_DIR"] + "/store.args", "a").write(" ".join(a) + "\n")
if a[0] == "take":
    if os.environ.get("STUB_STORE_BREAKS"):
        sys.exit("planted: the store cannot be read")
    to = a[a.index("--results") + 1]
    for c, n in (x.split(":") for x in os.environ.get("STUB_KEPT", "").split()):
        if c in a[a.index("--results") + 2:]:
            open(f"{to}/{c}.{c}.1", "w").write(f"verification results:: {n} verified, {os.environ.get('STUB_KEPT_ERRORS', 0)} errors\n")
            print(c, n, "f" * 40, "2026-12-28T09:00:00Z", sep="\t")
'''


class BarProofStore:
    PART_OF = "Bar"

    # proofs by content: a crate whose very texts were proved elsewhere is not verified again, and every later step sees its output

    def kept(self, **env):
        (self.ws.parent / "ci/proof_store.py").write_text(STORE)
        (self.tmp / "proofs").mkdir(exist_ok=True)
        rc, out = self.bar(CORAL_PROOFS=str(self.tmp / "proofs"), **env)
        return rc, out, self.args("store").splitlines()

    def words(self) -> str:
        """`<package> <what Verus was given for it>`, a line each run of the driver."""
        return self.args("driver-words")

    def test_a_kept_proof_is_taken_and_the_rest_is_proved(self):
        rc, out, asked = self.kept(STUB_KEPT="alpha:7")
        self.assertEqual(rc, 0, out)
        self.assertIn("ok   alpha: 7 verified (by content): these very texts were proved at ffffffffffff, 2026-12-28T09:00:00Z", out)
        self.assertIn("ok   gamma: 5 verified\n", out)
        run, = self.args("cargo-verus").strip().splitlines()
        self.assertIn("-p alpha -p gamma", run)  # built here, without the solver
        self.assertRegex(self.words(), r"alpha .*--no-verify")
        self.assertNotRegex(self.words(), r"gamma .*--no-verify")
        self.assertRegex(self.row(out, "verus"), r"crates expected 2, results lines seen 2; 1 verified \(by content\)")
        self.assertRegex(self.args("cost"), r"--line -p alpha ")  # its costs are judged against main's of today
        self.assertEqual([a.split()[0] for a in asked], ["take", "keep"])
        self.assertEqual(asked[1].split()[-1], "gamma")  # a proof that was taken is not kept again

    def test_all_taken_builds_all_and_proves_none(self):
        rc, out, asked = self.kept(STUB_KEPT="alpha:7 gamma:2")
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.words(), r"(?s)alpha .*--no-verify.*gamma .*--no-verify")
        self.assertIn("crates expected 2, results lines seen 2; 2 verified (by content)", self.row(out, "verus"))
        self.assertEqual(len(asked), 1)

    def test_planted_an_impl_that_verus_skipped_in_a_taken_crate_is_red(self):  # each question behind the run is asked of it too
        rc, out, _ = self.kept(STUB_KEPT="alpha:7", STUB_SKIPPED="alpha")
        self.assertEqual(rc, 1, out)
        self.assertIn("impls judged by Verus: 2 crates, exit 1, refused alpha: t::Dev for alpha::A in ", self.row(out, "verus"))

    def test_planted_a_taken_crate_that_does_not_build_is_red(self):
        rc, out, _ = self.kept(STUB_KEPT="alpha:7", plan={"alpha.compile": "fail"})
        self.assertEqual(rc, 1, out)

    def test_an_output_that_tells_an_error_is_red(self):  # negative control: the output is judged, the store's word is not enough
        rc, out, _ = self.kept(STUB_KEPT="alpha:7", STUB_KEPT_ERRORS="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: 1 errors", out)

    def test_a_store_that_breaks_and_none_at_all_prove_everything(self):
        rc, out, _ = self.kept(STUB_KEPT="alpha:7", STUB_STORE_BREAKS="1")
        self.assertEqual(rc, 0, out)
        self.assertIn("ok   alpha: 5 verified\n", out)
        self.assertNotIn("by content", out)

    def test_without_a_store_nothing_is_asked(self):
        self.kept()
        (self.stub / "store.args").unlink()
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertFalse((self.stub / "store.args").exists())

    def test_a_red_verus_lane_keeps_nothing(self):
        rc, out, asked = self.kept(plan={"gamma": "verification results:: 4 verified, 1 errors"})
        self.assertEqual(rc, 1, out)
        self.assertEqual([a.split()[0] for a in asked], ["take"])

    def test_a_crate_that_asks_for_api_safety_is_always_proved_here(self):  # its flag is asked of this run
        self.ask()
        rc, out, asked = self.kept(STUB_KEPT="alpha:7 gamma:2")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("alpha", asked[0].split("--results", 1)[1].split()[1:])
        self.assertIn("alpha: 5 verified with --no-external-by-default", out)
        self.assertIn("ok   gamma: 2 verified (by content)", out)
