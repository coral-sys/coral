#!/usr/bin/env python3
"""with-server.sh with a stand-in server, no GPU: every way to end has its exit code, the server gets its options and is gone afterwards,
and a binary that the guard refuses is never started."""
# bar-reads: coral/tests/hardware/live-server/with-server.sh coral/tools/served_build_guard.sh coral/tools/served_rustc.sh
import os
import shutil
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[2] / "tools"
COMMIT, OTHER = "c" * 40, "d" * 40
# `serve <target> <dir> <host:port> --gpus <list> [--deaf | --bad | --mute | --gone]`: answers every GET; tells its PID and its words first.
STAND_IN = """#!/usr/bin/env python3
import os, sys
print(os.getpid(), *sys.argv[1:], flush=True)
print("a lease is required:", os.environ.get("CORAL_REQUIRE_GPU_LEASE"), file=sys.stderr, flush=True)
import http.server, signal, threading, time
class Answer(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *_):
        pass
if "--gone" in sys.argv:
    sys.exit(2)
if "--mute" in sys.argv:
    time.sleep(60)
host, port = sys.argv[4].split(":")
server = http.server.HTTPServer((host, int(port)), Answer)
stop = lambda *_: threading.Thread(target=server.shutdown).start()
signal.signal(signal.SIGTERM, signal.SIG_IGN if "--deaf" in sys.argv else stop)
server.serve_forever(0.01)
sys.exit(3 if "--bad" in sys.argv else 0)
"""


class WithServer(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = Path(t.name)
        for f in ("served_build_guard.sh", "served_rustc.sh"):
            (self.dir / "tools").mkdir(exist_ok=True)
            shutil.copy(TOOLS / f, self.dir / "tools" / f)
        self.script = self.dir / "tests/hardware/live-server/with-server.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copy(HERE / "with-server.sh", self.script)
        self.binary, self.log = self.dir / "coral", self.dir / "serve.log"
        self.binary.write_text(STAND_IN)
        self.binary.chmod(0o755)
        subprocess.run(["bash", self.dir / "tools/served_build_guard.sh", "record", self.binary, COMMIT], check=True)

    def run_it(self, *serve: str, command: str = "true", commit: str = COMMIT) -> tuple[int, str]:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            at = "127.0.0.1:%d" % s.getsockname()[1]
        args = ["--binary", self.binary, "--commit", commit, "--target", "mi210", "--checkpoint", "/c", "--gpus", "0,1", "--at", at]
        args += ["--log", self.log, "--ready-s", "10", "--stop-s", "2", *serve, "--", "bash", "-c", command]
        r = subprocess.run(["bash", self.script, *args], capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def gone(self) -> None:
        """The server that started has ended."""
        pid = int(self.log.read_text().split()[0])
        self.assertRaises(ProcessLookupError, os.kill, pid, 0)

    def test_a_command_runs_against_the_server_which_is_then_stopped(self):
        rc, said = self.run_it("--pages", "5", command='curl -sf "http://$LIVE_AT/x" && kill -0 "$LIVE_PID" && echo reached')
        self.assertEqual((rc, "reached" in said), (0, True), said)
        first, lease = self.log.read_text().splitlines()[:2]
        self.assertEqual(lease, "a lease is required: 1")
        words = first.split()[1:]
        self.assertEqual((words[:3], words[4:]), (["serve", "mi210", "/c"], ["--gpus", "0,1", "--pages", "5"]))
        self.gone()

    def test_each_way_to_end_has_its_code(self):
        for serve, command, code, told in [
            ([], "exit 7", 7, "the command ended with 7, the server with 0"),
            ([], 'kill -TERM "$LIVE_PID"; sleep 0.3', 0, "the server with 0"),
            (["--bad"], "true", 70, "the server with 3"),
            (["--deaf"], "true", 71, "hangs at its stop"),
            (["--gone"], "true", 69, "the server ended with 2"),
            (["--mute", "--ready-s", "1"], "true", 71, "hangs at its start"),
        ]:
            with self.subTest(serve=serve, command=command):
                rc, said = self.run_it(*serve, command=command)
                self.assertEqual(rc, code, said)
                self.assertIn(told, said)
                self.gone()

    def refused(self, why: str, *serve: str, commit: str = COMMIT) -> None:
        rc, said = self.run_it(*serve, command="echo RAN", commit=commit)
        self.assertEqual(rc, 68, said)
        self.assertIn(why, said)
        self.assertNotIn("RAN", said)
        self.assertFalse(self.log.exists(), "the server was started")

    def test_a_binary_without_its_record_never_starts(self):
        Path(f"{self.binary}.served").unlink()
        self.refused("has no record")

    def test_a_binary_of_another_commit_or_changed_since_never_starts(self):
        self.refused("is not the record of this binary", commit=OTHER)
        self.binary.write_text(STAND_IN + "#\n")
        self.refused("is not the record of this binary")

    def recording_build(self) -> None:
        """The stand-in becomes a build with a recorder, which node-build.sh never made."""
        self.binary.write_text(STAND_IN + "# CORAL_RECORD_DIR\n")
        Path(f"{self.binary}.served").unlink()

    def test_a_recording_build_starts_only_by_name_and_says_what_it_is(self):
        self.recording_build()
        self.refused("has no record")
        rc, said = self.run_it("--recording", command="echo RAN")
        first = f"with-server: a RECORDING BUILD of {COMMIT}, a test build and not the served binary"
        self.assertEqual((rc, "RAN" in said, said.splitlines()[0]), (0, True, first), said)
        self.assertEqual(self.log.read_text().splitlines()[0], first)

    def test_a_served_binary_never_starts_as_a_recording_build(self):
        self.refused("has the record of a served binary", "--recording")
        Path(f"{self.binary}.served").unlink()
        self.refused("holds no recorder", "--recording")

    def test_a_build_with_the_flag_starts_only_by_name_and_says_what_it_is(self):
        self.refused("has the record of a served binary", "--test-build")
        Path(f"{self.binary}.served").unlink()
        self.refused("it does not take --unverified-test-build", "--test-build")
        self.binary.write_text(STAND_IN + "# --unverified-test-build\n")
        self.refused("has no record")
        self.refused("holds no recorder", "--recording")
        rc, said = self.run_it("--test-build", "--unverified-test-build", command="echo RAN")
        first = f"with-server: a TEST BUILD of {COMMIT}, not the served binary"
        self.assertEqual((rc, "RAN" in said, said.splitlines()[0]), (0, True, first), said)
        log = self.log.read_text()
        self.assertEqual((log.splitlines()[0], "--unverified-test-build" in log), (first, True), log)
        rc, said = self.run_it("--test-build", "--recording", command="true")
        self.assertEqual((rc, "with-server: --test-build and --recording" in said), (64, True), said)

    def test_a_wrong_call_starts_nothing(self):
        whole = ["--commit", COMMIT, "--target", "t", "--checkpoint", "/c", "--gpus", "0", "--at", "127.0.0.1:9", "--log", self.log]
        for args, why in [(["--", "true"], "no value for commit"), (whole, "no command"), (["--commit"], "--commit has no value")]:
            r = subprocess.run(["bash", self.script, "--binary", self.binary, *args], capture_output=True, text=True, timeout=10)
            self.assertEqual((r.returncode, why in r.stderr, self.log.exists()), (64, True, False), r.stderr)

    def test_an_address_where_another_server_answers_is_refused(self):
        rc, said = self.run_it(command=f'bash "{self.script}" --binary "{self.binary}" --commit {COMMIT} --target t --checkpoint /c '
                               f'--gpus 0 --at "$LIVE_AT" --log "{self.dir}/second.log" -- echo RAN')
        self.assertEqual((rc, "RAN" in said, (self.dir / "second.log").exists()), (64, False, False), said)
        self.assertIn("something answers at", said)


if __name__ == "__main__":
    unittest.main()
