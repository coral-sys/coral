"""CPU test of gpuwatch.py, the lease's read-only GPU watchdog, and of gpulock.sh's release of its .who label (no
GPU): a stand-in SMI prints the utilization a test sets, real flock(1) processes hold the locks, and a planted .who
names the holder.

Run: python3 -m unittest coral/tools/hardware/lease-kit/test_gpuwatch.py
"""
# bar-reads: coral/tools/hardware/lease-kit/gpuwatch.py coral/tools/hardware/lease-kit/gpulock.sh
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
WATCH = os.path.join(HERE, "gpuwatch.py")
GPULOCK = os.path.join(HERE, "gpulock.sh")


def dead_pid():
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


class Watch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.locks = os.path.join(self.tmp.name, "locks")
        os.makedirs(self.locks)
        self.smi = os.path.join(self.tmp.name, "smi.txt")
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            self.stop(p)
        self.tmp.cleanup()

    @staticmethod
    def stop(p):
        try:
            os.killpg(p.pid, signal.SIGKILL)   # the holder and its sleep
        except ProcessLookupError:
            pass
        p.wait()

    def util(self, *pcts, rocm=False):
        with open(self.smi, "w") as f:
            f.write("".join(f"card{i},{u},123\n" if rocm else f"{i}, {u}\n" for i, u in enumerate(pcts)))

    def who(self, g, text):
        with open(os.path.join(self.locks, f"gpu{g}.who"), "w") as f:
            f.write(text + "\n")

    def hold(self, g, style="gpulock"):
        """A live process holding GPU g's flock (flock(1) keeps it while its sleep runs; -o: the sleep has no copy of
        the descriptor), in its own process group: its pid."""
        path = os.path.join(self.locks, f"gpu{g}" if style == "gpulock" else f"gpu{g}.lock")
        p = subprocess.Popen(["flock", "-o", "-x", path, "sh", "-c", "echo held; exec sleep 300"], start_new_session=True, stdout=subprocess.PIPE, text=True)
        self.procs.append(p)
        self.addCleanup(p.stdout.close)
        self.assertEqual(p.stdout.readline(), "held\n", "the holder never took the lock")  # flock starts its command once it has it
        self.assertNotEqual(subprocess.run(["flock", "-n", path, "true"]).returncode, 0)
        return p.pid

    def check(self, *extra, style="gpulock", gpus=2):
        r = subprocess.run([sys.executable, WATCH, "check", "--locks", self.locks, "--style", style, "--gpus",
                            str(gpus), "--smi-cmd", f"cat {self.smi}", "--min-gap", "0", *extra],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout

    def line(self, out, g):
        return next(l for l in out.splitlines() if l.startswith(f"WATCH gpu{g} "))

    def test_free_flock_with_a_stale_who_is_free(self):
        """The flock is the truth: a .who left behind by a dead holder, on a free lock, reads FREE and mails no one."""
        self.util(0, 0)
        self.who(0, f"WHO=old-job pid={dead_pid()} since=x gpus=0 cmd=true")
        out = self.check()
        self.assertIn("WATCH gpu0 FREE", out)
        self.assertNotIn("NOTIFY", out)
        self.assertNotIn("STALE", out)

    def test_planted_dead_pid_lock_is_stale(self):
        """The lock is held (by a process the holder left behind) but the holder the .who names is dead."""
        self.util(0, 0)
        left = self.hold(0)
        gone = dead_pid()
        self.who(0, f"WHO=w2-run pid={gone} since=x gpus=0 cmd=serve")
        out = self.check()
        self.assertIn(f"WATCH gpu0 STALE LOCK holder w2-run pid {gone} is dead", self.line(out, 0))
        self.assertIn(str(left), self.line(out, 0))
        self.assertIn("NOTIFY\tw2-run\tGPU 0 STALE LOCK", out)

    def test_planted_alive_idle_holder_is_hung_and_mailed_once(self):
        self.util(0, 0)
        pid = self.hold(1)
        self.who(1, f"WHO=vua-s32 pid={pid} since=x gpus=1 cmd=serve")
        out = self.check()
        self.assertIn("WATCH gpu1 BUSY", out)   # no history yet: the first check never calls a holder hung
        out = self.check()
        self.assertIn(f"WATCH gpu1 HUNG holder vua-s32 pid {pid} alive, 0% GPU and no CPU progress", out)
        self.assertIn("NOTIFY\tvua-s32\tGPU 1 HUNG", out)
        out = self.check()
        self.assertIn("WATCH gpu1 HUNG", out)
        self.assertNotIn("NOTIFY", out)          # once per finding while it lasts

    def test_busy_gpu_stays_quiet(self):
        self.util(0, 57)
        pid = self.hold(1)
        self.who(1, f"WHO=perf-daily pid={pid} since=x gpus=1 cmd=bench")
        for _ in range(3):
            out = self.check()
            self.assertIn("WATCH gpu1 BUSY 57%", out)
        self.assertNotIn("NOTIFY\tperf-daily", out)

    def test_hung_needs_the_same_holder_at_both_checks(self):
        self.util(0, 0)
        first = self.hold(1)
        self.who(1, f"WHO=a pid={first} since=x gpus=1 cmd=x")
        self.check()
        self.stop(self.procs.pop())
        second = self.hold(1)
        self.who(1, f"WHO=b pid={second} since=x gpus=1 cmd=x")
        self.assertIn("WATCH gpu1 BUSY", self.check())

    def test_idle_free_gpu_is_mailed_to_the_lead_only(self):
        self.util(0, 9, rocm=True)
        self.check()
        out = self.check()
        self.assertIn("WATCH gpu0 IDLE", out)
        self.assertIn("NOTIFY\t-\tGPU 0 IDLE", out)
        self.assertIn("WATCH gpu1 FREE 9%", out)

    def test_an_episode_mails_once_then_resolved(self):
        """One mail per GPU per episode: not again while unchanged (until --repeat), and one `resolved` line when a
        timed check finds the GPU healthy again; then nothing."""
        self.util(0, 50)
        self.check()
        out = self.check()
        self.assertIn("NOTIFY\t-\tGPU 0 IDLE", out)
        self.assertNotIn("NOTIFY", self.check())
        self.assertIn("NOTIFY\t-\tGPU 0 IDLE", self.check("--repeat", "0"), "an unchanged episode mails again after --repeat")
        self.util(60, 50)
        out = self.check()
        self.assertIn("NOTIFY\t-\tGPU 0 resolved\tGPU 0: resolved: IDLE is over, now FREE 60%", out)
        self.assertNotIn("NOTIFY", self.check())

    def test_mi210_lock_and_who_forms(self):
        self.util(0, 0, rocm=True)
        pid = self.hold(0, style="mi210")
        self.who(0, f"perf-lad-mp k002-006 {pid} 2026-12-22T20:45:27Z")
        self.who(1, "released by v5so-w20 2026-12-22T20:19:58Z")
        self.check(style="mi210")
        out = self.check(style="mi210")
        self.assertIn(f"WATCH gpu0 HUNG holder perf-lad-mp pid {pid}", out)
        self.assertIn("WATCH gpu1 IDLE", out)

    def test_a_quick_rerun_keeps_the_last_readings(self):
        """A check under --min-gap after the last one has no 10 minutes of history (no IDLE or HUNG) and does not
        replace the readings the next timed check compares with."""
        self.util(0, 0)
        self.check()
        self.util(0, 50)
        out = self.check("--min-gap", "3600")
        self.assertIn("WATCH gpu0 FREE 0%", out)
        self.assertNotIn("NOTIFY", out)
        self.util(0, 0)
        out = self.check()
        self.assertIn("WATCH gpu0 IDLE", out)
        self.assertIn("WATCH gpu1 IDLE", out)    # compared with the first check's 0%, not the quick rerun's 50%
        self.assertIn("NOTIFY\t-\tGPU 0 IDLE", out)
        self.assertNotIn("NOTIFY", self.check("--min-gap", "3600"))   # a quick rerun keeps what was mailed

    def test_no_gpu_read_exits_2(self):
        with open(self.smi, "w") as f:
            f.write("garbage\n")
        r = subprocess.run([sys.executable, WATCH, "check", "--locks", self.locks, "--smi-cmd", f"cat {self.smi}"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("WATCH ERROR", r.stdout)

    def test_relay_mails_owner_box_and_lead(self):
        self.util(0, 0)
        pid = self.hold(1)
        self.who(1, f"WHO=w2-gemma pid={pid} since=x gpus=1 cmd=serve")
        boxes = os.path.join(self.tmp.name, "boxes")
        os.makedirs(os.path.join(boxes, "w2"))
        sent = os.path.join(self.tmp.name, "sent.txt")
        mail = os.path.join(self.tmp.name, "mail.sh")
        with open(mail, "w") as f:
            f.write(f'#!/bin/sh\nprintf "%s|" "$@" >> {sent}\necho >> {sent}\n')
        os.chmod(mail, 0o755)
        check = [sys.executable, WATCH, "check", "--locks", self.locks, "--gpus", "2", "--smi-cmd",
                 f"cat {self.smi}", "--min-gap", "0"]
        relay = [sys.executable, WATCH, "relay", "--lead", "hw-v2", "--from", "gpuwatch", "--mail", mail, "--boxes",
                 boxes, "--", *check]
        subprocess.run(relay, capture_output=True, text=True, check=True)
        r = subprocess.run(relay, capture_output=True, text=True, check=True)
        self.assertIn("WATCH gpu1 HUNG", r.stdout)
        with open(sent) as f:
            lines = f.read().splitlines()
        hung = [l for l in lines if "GPU 1 HUNG" in l]
        self.assertEqual(len(hung), 1, lines)
        self.assertTrue(hung[0].startswith("send|hw-v2,w2|--from|gpuwatch|--subject|"), hung[0])
        idle = [l for l in lines if "GPU 0 IDLE" in l]
        self.assertTrue(idle and idle[0].startswith("send|hw-v2|"), lines)


class Gpulock(unittest.TestCase):
    """gpulock.sh leaves no holder in .who once it releases: on exit, and on TERM (passed on to the command)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.locks = os.path.join(self.tmp.name, "locks")
        os.makedirs(self.locks)
        self.env = dict(os.environ, LEASE_LOCKS=self.locks, LEASE_ROOT=self.tmp.name, GPULOCK_IGNORE_APPS="1",
                        WHO="selftest")

    def tearDown(self):
        self.tmp.cleanup()

    def who(self):
        with open(os.path.join(self.locks, "gpu0.who")) as f:
            return f.read()

    def test_exit_releases_the_label_and_keeps_the_code(self):
        r = subprocess.run(["bash", GPULOCK, "0", "--", "sh", "-c", f"cat {self.locks}/gpu0.who; echo REQUIRED=$CORAL_REQUIRE_GPU_LEASE; exit 3"],
                           env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("REQUIRED=1\n", r.stdout)
        self.assertIn("WHO=selftest pid=", r.stdout)       # the label names the holder while it runs
        self.assertTrue(self.who().startswith("released by selftest "), self.who())

    def test_stdin_reaches_the_command(self):
        r = subprocess.run(["bash", GPULOCK, "0", "--", "cat"], env=self.env, input="through\n", capture_output=True,
                           text=True)
        self.assertEqual((r.returncode, r.stdout), (0, "through\n"), r.stderr)

    def test_term_is_passed_on_and_releases_the_label(self):
        p = subprocess.Popen(["bash", GPULOCK, "0", "--", "sh", "-c", "echo $$; exec sleep 300"], env=self.env, stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        child = int(p.stdout.readline())
        p.send_signal(signal.SIGTERM)
        self.assertEqual(p.wait(timeout=30), 143)
        self.assertFalse(os.path.exists(f"/proc/{child}"), "the command outlived gpulock's TERM")
        self.assertTrue(self.who().startswith("released by selftest "), self.who())
        # and the lock is free again
        self.assertEqual(subprocess.run(["flock", "-n", os.path.join(self.locks, "gpu0"), "true"]).returncode, 0)

    def alive_after_term_at_the_start(self, script):
        """Whether the command lives on when `script` gets TERM right behind the step that starts it, before the next one. The command is ended then."""
        at_once = os.path.join(self.tmp.name, "at_once.sh")
        with open(at_once, "w") as f:
            # bash runs this file first; from then on it looks before each step whether a command was started.
            f.write("""trap '[ -z "${!:-}" ] || { trap - DEBUG; kill -TERM $$; :; }' DEBUG\n""")
        with subprocess.Popen(["bash", script, "0", "--", "sh", "-c", "echo $$; exec sleep 300"], env=dict(self.env, BASH_ENV=at_once),
                              stdout=subprocess.PIPE, text=True) as p:
            self.assertEqual(p.wait(timeout=30), 143)
            said = os.read(p.stdout.fileno(), 64).decode()     # nothing where the command ended before it said its number
        alive = bool(said) and os.path.exists(f"/proc/{int(said)}")
        if alive:
            os.kill(int(said), signal.SIGKILL)
        return alive

    def test_term_before_the_command_is_noted_is_passed_on(self):
        """The command is started, and its number is written in the next step. A script that looks at the written number alone leaves it running."""
        self.assertFalse(self.alive_after_term_at_the_start(GPULOCK))
        with open(GPULOCK) as f:
            script = f.read()
        self.assertEqual(script.count("${CMD_PID:-${!:-}}"), 1)
        planted = os.path.join(self.tmp.name, "gpulock.sh")
        with open(planted, "w") as f:
            f.write(script.replace("${CMD_PID:-${!:-}}", "$CMD_PID"))
        shutil.copy(os.path.join(HERE, "lease-lib.sh"), self.tmp.name)
        self.assertTrue(self.alive_after_term_at_the_start(planted), "the planted fault is not seen")


if __name__ == "__main__":
    unittest.main()
