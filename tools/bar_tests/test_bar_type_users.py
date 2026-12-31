import re
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent


class BarTypeUsers:
    """What an edited public type asks of other crates (ci/type_users.py says which, by stand-in here; its own suite is ci/test_type_users.py): their quick tests that name it, and the compile of the outside crates that do.
    Else one more field in a public type passes the check and turns main red in those tests or in a crate of tests/external."""

    PART_OF = "Bar"

    def users(self, said: str, rc: int = 0, outside: str = "exit 0") -> None:
        """The diff edits alpha. type_users.py prints `said`; external_build.sh does `outside`, behind the real script's own line on what it may be asked."""
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        (ci / "type_users.py").write_text(f"import sys\nif sys.argv[1] == '--lost':\n    sys.exit(0)\nopen({str(self.stub / 'users.args')!r}, 'w').write(' '.join(sys.argv[2:]))\nprint('types: CoversWire', file=sys.stderr)\nprint({said!r})\nsys.exit({rc})\n")
        [asks] = [ln for ln in (TOOLS / "external_build.sh").read_text().splitlines() if ln.startswith('[[ "$*" =~ ')]
        (self.ws / "tools/external_build.sh").write_text(f'{asks}\necho "$*" > "{self.stub}/outside.args"\n{outside}\n')
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "main"], check=True)
        self.commit("alpha/src/lib.rs", "// mine\n")

    ENV = {"BAR_ALL_TESTS": ""}

    def test_a_test_of_another_crate_that_names_the_type_runs_and_its_red_is_the_checks(self):
        for fails, want in (("", 0), ("planted", 1)):  # must fail the second time
            with self.subTest(fails):
                self.setUp()
                self.users("run\tbeta=planted\nleft\tgamma/slow (9 s on main)")
                rc, out = self.bar(**self.ENV, STUB_TEST_BY_NAME="1", STUB_TEST_FILTERS="1", STUB_TEST_LIST="planted: test\n", **({"STUB_TEST_FAIL_NAMES": fails} if fails else {}))
                self.assertEqual((rc, self.ran_binaries()), (want, ["beta/beta --exact planted"]), out)
                self.assertRegex((self.stub / "users.args").read_text(), r"^\S+/coral \S+ alpha$")
                self.assertIn("; tests of other crates that name an edited type (CoversWire): beta", self.row(out, "test"))
                self.assertIn("; of these left to coral-main-tests: gamma/slow (9 s on main)", self.row(out, "test"))
                self.assertFalse((self.stub / "outside.args").exists())
                if fails:
                    self.assertIn("FAILED: beta/beta", self.row(out, "test"))

    def test_a_name_that_no_test_has_is_told_and_no_red(self):
        self.users("run\tbeta=planted beta=behind_a_cfg")
        rc, out = self.bar(**self.ENV, STUB_TEST_BY_NAME="1", STUB_TEST_LIST="planted: test\n")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("RAN NOTHING", out)

    def test_an_outside_crate_that_names_the_type_has_to_compile(self):
        red = "echo 'error[E0063]: missing field `then` in initializer of `CoversWire`'; echo '   --> session/run/src/kernels.rs:41:5'; exit 1"
        built = "echo 'external: the outside crates (-p plugin) build against the public API'; "
        for does, want, says in (("exit 0", 0, "the outside crates that it edits or that name an edited type compile, in"), (built + "echo 'external: 24 planted faults compile'", 0, "session-run plugin (24 planted faults compile)"),
                                 (built + "exit 124", 0, "(the crates compile; the planted faults had no answer and are left to coral-main-external)"), (red, 1, "an outside crate that it edits or that names an edited type FAILED to compile"),
                                 ("exit 124", 0, "the outside crates that it edits or that name an edited type: left to coral-main-quick, not compiled after "),
                                 (red.replace("exit 1", "exit 124"), 1, "FAILED to compile")):  # cut, but the compiler had found it
            with self.subTest(does):
                self.setUp()
                self.users("outside\tsession-run plugin", outside=does)
                rc, out = self.bar(**self.ENV)
                self.assertEqual(rc, want, out)
                self.assertEqual((self.stub / "outside.args").read_text(), "--check session-run plugin\n")
                self.assertIn(says, self.row(out, "test"))
                if want:
                    self.assertIn("tests/external: error[E0063]: missing field `then` in initializer of `CoversWire` (session/run/src/kernels.rs:41:5)", out)

    def test_a_request_that_edits_an_outside_crate_alone_asks_for_it(self):
        self.users("outside\tsession-run")
        subprocess.run([*self.git, "reset", "-q", "--hard", "HEAD~1"], check=True)  # without the edit of alpha
        for at, asked in (("tests/external/session/src/lib.rs", True), ("tests/other.md", False)):
            with self.subTest(at):
                (self.stub / "users.args").unlink(missing_ok=True)
                self.commit(at, "// mine\n")
                rc, out = self.bar(**self.ENV)
                self.assertEqual((rc, (self.stub / "users.args").exists()), (0, asked), out)
                subprocess.run([*self.git, "reset", "-q", "--hard", "HEAD~1"], check=True)

    def test_they_go_on_beside_the_other_lanes_and_no_longer(self):  # a type of a low crate, whose users no slot has built: each check left them to main, and none ever built them
        for builds, want in (("sleep 30; exit 1", "left to coral-main-quick, not compiled after "), ("sleep 3; exit 0", "compile, in "), ("echo 'error: x'; sleep 30", "FAILED to compile in ")):
            with self.subTest(builds):
                self.setUp()
                self.users("outside\tsession-run plugin", outside=builds)
                bar = self.ws / "tools/bar.sh"
                bar.write_text(bar.read_text().replace("\nOUTSIDE_S=60\n", "\nOUTSIDE_S=1\n"))
                slow = self.stub / "bin/cargo"  # the clippy lane takes 6 s
                slow.write_text(slow.read_text().replace("#!/bin/bash\n", '#!/bin/bash\n[ "${1:-}" != clippy ] || sleep 6\n', 1))
                rc, out = self.bar(**self.ENV, STUB_REAL_TIMEOUT="external_build.sh")
                self.assertEqual(rc, "FAILED" in want, out)
                self.assertIn(want, self.row(out, "test"))
                self.assertLess(int(re.search(r"compile(?:d after|, in| in) (\d+) s", self.row(out, "test"))[1]), 20)

    def test_control_no_answer_is_said_and_the_other_checks_go_on(self):
        self.users("run\tbeta=first", rc=1)
        rc, out = self.bar(**self.ENV)
        self.assertEqual((rc, self.ran_binaries()), (0, []), out)
        self.assertIn("which other crates' tests name an edited type is not known", self.row(out, "test"))
