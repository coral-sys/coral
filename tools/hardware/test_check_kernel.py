"""check_kernel.sh with a stand-in for the program: its words, its verdicts, and that it leaves nothing running.

Run: python3 -m unittest coral/tools/hardware/test_check_kernel.py
"""
# bar-reads: coral/tools/hardware/check_kernel.sh
import os
import signal
import subprocess
import tempfile
import unittest
import unittest.mock
from pathlib import Path

SCRIPT = Path(__file__).with_name("check_kernel.sh")
CONTRACT = "0123456789ab"
SERVE = ["--", "serve", "a-target", "/a/checkpoint", "127.0.0.1:0"]


class CheckKernel(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.at = Path(self.dir.name)

    def program(self, body: str) -> str:
        f = self.at / "program"
        f.write_text("#!/bin/bash\n" + body)
        f.chmod(0o755)
        return str(f)

    def run_it(self, program: str, *words: str, serve: list[str] = SERVE) -> subprocess.CompletedProcess[str]:
        call = ["bash", str(SCRIPT), program, CONTRACT, str(self.at / "out"), *words, *serve]
        return subprocess.run(call, capture_output=True, text=True, timeout=30, check=False)

    def test_the_program_gets_the_question_and_the_servers_words(self) -> None:
        p = self.program('echo "Q=$QUALIFY"; echo "G=$GRAPH_ORDER"; echo "B=${BROKEN:-}"; echo "A=$*"; echo "QUALIFY: VERDICT NO FAULT FOUND"\n')
        for f in ("m", "o"):
            (self.at / f).touch()
        r = self.run_it(p, "--short", "--plans", "2x2", "--checks", "values", "--broken", f"{self.at}/m:{self.at}/o:values")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        said = (self.at / "out/live.log").read_text()
        self.assertIn(f"Q=--out {self.at}/out/said --only {CONTRACT} --checks values --windows full --plans 2x2 --steps full\n", said)
        self.assertIn("G=serve a-target /a/checkpoint 127.0.0.1:0\n", said)
        self.assertIn(f"B={self.at}/m:{self.at}/o:values\n", said)
        self.assertIn("A=captured_graphs_leave_what_their_launches_leave --exact --ignored --nocapture\n", said)

    def test_the_programs_verdict_is_the_last_line_and_a_fault_is_printed(self) -> None:
        verdicts = {0: "NO FAULT FOUND; 1 question not asked", 1: "FAULT in values", 2: "BLIND: x", 3: "NOT ASKED: y", 4: "BROKEN OFF: z"}
        for code, verdict in verdicts.items():
            with self.subTest(code):
                out = self.at / "out"
                out.rename(self.at / f"was-{code}") if out.exists() else None
                said = f'echo "Values FAULT row, item 3: 1 is stored, 2 is right"; echo "[ 1.0 s] QUALIFY: VERDICT {verdict}"; exit {code}\n'
                r = self.run_it(self.program(said))
                self.assertEqual(r.returncode, code)
                self.assertEqual(r.stdout.splitlines()[-1], f"check_kernel {CONTRACT}: {verdict}")
                self.assertIn("item 3: 1 is stored, 2 is right", r.stdout)

    def broken_off(self, body: str, why: str) -> None:
        r = self.run_it(self.program(body))
        self.assertEqual(r.stdout.splitlines()[-1], f"check_kernel {CONTRACT}: BROKEN OFF: the program ended with {why}", r.stderr)
        self.assertEqual(r.returncode, 4)

    def test_a_program_that_ran_nothing_and_ended_well_is_no_pass(self) -> None:
        self.broken_off('echo "running 0 tests"\n', "0 and no verdict")

    def test_a_program_that_dies_without_a_verdict_is_no_pass(self) -> None:
        self.broken_off("exit 101\n", "101 and no verdict")

    def test_a_program_that_is_gone_before_it_is_waited_for_gives_its_code(self) -> None:
        # The shell's own `kill` says that the program is gone, as it does for one that crashed at once: no clock.
        gone = self.at / "gone.sh"
        gone.write_text('kill() { [ "$1" != -0 ]; }\n')
        with unittest.mock.patch.dict(os.environ, {"BASH_ENV": str(gone)}):
            self.broken_off("exit 127\n", "127 and no verdict")

    def test_a_code_and_a_verdict_that_do_not_belong_together_are_no_answer(self) -> None:
        for code, verdict in ((1, "NO FAULT FOUND"), (0, "FAULT in values"), (0, "NOT ASKED: y"), (134, "NO FAULT FOUND")):
            with self.subTest(code=code, verdict=verdict):
                out = self.at / "out"
                out.rename(self.at / f"was-{code}-{verdict[:3]}") if out.exists() else None
                self.broken_off(f'echo "QUALIFY: VERDICT {verdict}"; exit {code}\n', f"{code} and its verdict was: {verdict}")

    def test_a_wrong_call_starts_nothing(self) -> None:
        p = self.program(f"touch {self.at}/started\n")
        wrong = [
            (["--plan", "2x2"], SERVE),
            (["--broken", "/nobody/m:/nobody/o", "--plans", "2x2"], SERVE),
            (["--broken", f"{p}:{p}"], SERVE),
            (["--broken", p, "--plans", "2x2"], SERVE),
            (["--broken", f"{p}:{p}", "--plans", "2x2,4x4"], SERVE),
            ([], []),
        ]
        for words, serve in wrong:
            with self.subTest(words=words):
                self.assertEqual(self.run_it(p, *words, serve=serve).returncode, 64)
        (self.at / "out").mkdir()
        self.assertEqual(self.run_it(p).returncode, 64)
        self.assertFalse((self.at / "started").exists())

    def test_cut_from_outside_it_ends_its_program(self) -> None:
        # The program says its number through a pipe, and the test reads on until it has: no clock.
        started = self.at / "started"
        os.mkfifo(started)
        p = self.program(f"echo $$ > {started}\nexec sleep 600\n")
        call = ["bash", str(SCRIPT), p, CONTRACT, str(self.at / "out"), *SERVE]
        with subprocess.Popen(call, stdout=subprocess.PIPE, text=True) as one:
            pid = int(started.read_text())
            one.send_signal(signal.SIGTERM)
            said, _ = one.communicate()
        self.assertEqual(one.returncode, 4)
        self.assertIn("CUT from outside", said)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()
