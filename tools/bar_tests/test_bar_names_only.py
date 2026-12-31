"""A change that gives things other names and does nothing else is type-checked under Verus and proved on main (ci/names_only.py says whether it is one, by stand-in here; its own suite is ci/test_names_only.py; what builds the
crates, ci/types_focus.sh, is a stand-in too, its suite is ci/test_types_focus.py)."""
import subprocess


class BarNamesOnly:
    PART_OF = "Bar"

    def names(self, said: str, rc: int, builds: str = 'echo "types_focus.sh: 2 of 2 asked crates had their whole check; 7 crates from the store, 1 built: beta"') -> None:
        (self.ws.parent / "ci/names_only.py").write_text(f"import sys\nopen({str(self.stub / 'names.args')!r}, 'w').write(' '.join(sys.argv[1:]))\nprint({said!r})\nsys.exit({rc})\n")
        (self.ws.parent / "ci/types_focus.sh").write_text(f"echo \"$*\" > '{self.stub}/focus.args'\n{builds}\n")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "main"], check=True)
        self.commit("alpha/src/lib.rs", "// mine\n")

    def test_only_names_are_type_checked_and_nothing_is_proved(self):
        self.names("ONLY NAMES\ncrates\talpha beta", 0)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual((self.stub / "focus.args").read_text(), "alpha beta\n")
        self.assertRegex(self.row(out, "verus"), r"only names change \(ci/names_only\.py\): 2 crates built under Verus in \d+ s \(7 crates from the store, 1 built\), NOT PROVED here, main's next sweep proves them: alpha beta")
        self.assertRegex((self.stub / "names.args").read_text(), r"^\S+/repo [0-9a-f]{40} HEAD \S+/metadata\.json$")

    def test_the_gates_beside_the_proofs_stay(self):  # a gate that goes away with the proofs lets through what no name says
        self.ask("alpha")  # it asks for the checks of its interface, which stand in the run that proves it
        self.names("ONLY NAMES\ncrates\talpha beta", 0)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        runs = self.args("cargo-verus").splitlines()
        self.assertEqual((len(runs), "--no-verify" in runs[0], runs[0].count("-p alpha"), "-p beta" in runs[0]), (2, False, 1, False), runs)
        self.assertEqual(runs[1], "verus focus -p alpha -p beta --lib --keep-going -- --no-verify")
        # beta is not among the edited crates: built as one that is not, it had no library that the look for impls could read (a crate that no other of them uses)
        self.assertEqual((self.stub / "cargo-verus.edited").read_text().splitlines(), ["alpha", "alpha beta"])
        for says in ("PROVED here: alpha: crates expected 1, results lines seen 1", "api-safety of alpha: exit 0", "impls judged by Verus: ", "cost gate: NOT RUN for the crates that are not proved here"):
            self.assertIn(says, self.row(out, "verus"))

    def test_planted_an_impl_that_verus_skipped_is_red_without_proofs_too(self):
        self.names("ONLY NAMES\ncrates\talpha", 0)
        rc, out = self.bar(STUB_SKIPPED="alpha")
        self.assertEqual(rc, 1, out)
        self.assertIn("refused alpha: t::Dev for alpha::A", self.row(out, "verus"))

    def test_what_is_no_rename_is_proved_as_ever(self):
        for said, rc in (("coral/alpha/src/lib.rs:3: `1` is `2`", 1), ("", 2), ("ONLY NAMES\ncrates\t", 0), ("ONLY NAMES", 0)):  # another change, a program that broke, no crate that Verus proves
            with self.subTest(said):
                self.setUp()
                self.names(said, rc)
                code, out = self.bar()
                self.assertEqual(code, 0, out)
                self.assertNotIn("--no-verify", self.args("cargo-verus"))
                self.assertIn("-p alpha", self.args("cargo-verus"))
                self.assertIn("crates expected 1, results lines seen 1", self.row(out, "verus"))
                self.assertIn(f"== verus: names alone? {said.splitlines()[0] if said else 'no word (exit 2)'} (", out)

    def test_a_crate_that_does_not_compile_is_red(self):
        self.names("ONLY NAMES\ncrates\talpha", 0, "echo 'error[E0425]: cannot find function `f`'; echo 'error: could not compile `alpha` (lib) due to 1 previous error'; exit 101")
        rc, out = self.bar(BAR_REST="1")  # the lane's own word, not the stop at such an error
        self.assertEqual(rc, 1, out)
        self.assertIn("verus: does not compile under Verus: alpha", out)
