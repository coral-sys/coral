"""CPU test of mi210-join.sh, the shared MI210 lease's join wrapper, and of mi210-hold.sh's start (no GPU, no
batch system): a fake rocm-smi names four GPUs and a lease dir whose `current` names this host stands for the lease's
node, so the wrapper runs its command here.

Run: python3 -m unittest coral/tools/hardware/lease-kit/test_mi210_join.py
"""
# bar-reads: coral/tools/hardware/lease-kit/mi210-join.sh coral/tools/hardware/lease-kit/mi210-hold.sh
import fcntl
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
JOIN = os.path.join(HERE, "mi210-join.sh")
HOLD = os.path.join(HERE, "mi210-hold.sh")

# A rocm-smi stand-in: GPU i has unique id 0xa0..i and PCI bus 0000:i3:00.0.
SMI = r"""#!/bin/sh
g=$2
case "$3" in
  --showuniqueid) echo "GPU[$g]		: Unique ID: 0xa0a0a0a0a0a0a0a$g" ;;
  --showbus) echo "GPU[$g]		: PCI Bus: 0000:${g}3:00.0" ;;
esac
"""

# The command a test runs inside the lease: what it was given (GPUs, buses, unique ids) and how many lock files it
# holds open (none: the wrapper closes them for the command).
REPORT = 'echo "GPUS=$MI210_GPUS BUSES=$MI210_GPU_BUSES ROCR=$ROCR_VISIBLE_DEVICES HIP=${HIP_VISIBLE_DEVICES:-unset}"; ' \
         'echo "LOCKFDS=$(ls -l /proc/self/fd 2>/dev/null | grep -c "\\.lock")"; exit ${RC:-0}'



def stat(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().strip()
    except OSError:
        return "gone"


def running(pid):
    """Whether `pid` still runs: a killed child the wrapper did not start is reparented, and a CI container's init may
    leave it a zombie (state Z, still under /proc) until reaped; a zombie holds no GPU and runs nothing."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False

class Join(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lease = os.path.join(self.tmp.name, "lease")
        os.makedirs(self.lease)
        with open(os.path.join(self.lease, "current"), "w") as f:
            f.write(f"4242 {socket.gethostname().split('.')[0]} start=x end=y\n")
        self.smi = os.path.join(self.tmp.name, "rocm-smi")
        with open(self.smi, "w") as f:
            f.write(SMI)
        os.chmod(self.smi, 0o755)
        self.held = []

    def tearDown(self):
        for fd in self.held:
            os.close(fd)
        self.tmp.cleanup()

    def hold(self, gpu, who="other-job"):
        """Hold gpuN.lock the way another joined job does."""
        fd = os.open(os.path.join(self.lease, f"gpu{gpu}.lock"), os.O_CREAT | os.O_WRONLY)
        fcntl.flock(fd, fcntl.LOCK_EX)
        self.held.append(fd)
        with open(os.path.join(self.lease, f"gpu{gpu}.who"), "w") as f:
            f.write(f"{who} host 1 t\n")

    def join(self, gpus, gb, cmd=REPORT, label="t", **env):
        """`gpus` is "N" (--gpus N) or "@I,J" (--gpu-ids I,J); or a raw argument list."""
        e = dict(os.environ, MI210_LEASE_DIR=self.lease, MI210_SMI=self.smi, MI210_POLL_S="0.2", MI210_STALL_S="1",
                 MI210_JOIN_WAIT_S="3")
        e.update(env)
        if isinstance(gpus, list):
            sel = gpus
        else:
            gpus = str(gpus)
            sel = ["--gpu-ids", gpus[1:]] if gpus.startswith("@") else ["--gpus", gpus]
        return subprocess.run(["bash", JOIN, *sel, "--mem-gb", str(gb), "--label", label, "--", "bash", "-c", cmd],
                              env=e, capture_output=True, text=True, timeout=60)

    def free(self, gpu):
        fd = os.open(os.path.join(self.lease, f"gpu{gpu}.lock"), os.O_CREAT | os.O_WRONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(fd)

    def test_a_join_locks_its_gpus_names_them_by_unique_id_and_releases(self):
        r = self.join(2, 100, label="pfx")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("GPUS=0,1 BUSES=0000:03:00.0 0000:13:00.0 ROCR=GPU-a0a0a0a0a0a0a0a0,GPU-a0a0a0a0a0a0a0a1 HIP=unset",
                      r.stdout)
        self.assertIn("LOCKFDS=0", r.stdout, "the command holds no lock descriptor")
        self.assertTrue(self.free(0) and self.free(1), "released on exit")
        with open(os.path.join(self.lease, "gpu0.who")) as f:
            self.assertTrue(f.read().startswith("released by pfx "))
        with open(os.path.join(self.lease, "mem.budget")) as f:
            self.assertEqual(f.read(), "", "the memory reservation is gone")

    def test_a_count_takes_the_free_gpus_and_ids_take_exactly_those(self):
        self.hold(0)
        r = self.join(1, 10)
        self.assertIn("GPUS=1 ", r.stdout, r.stderr)
        r = self.join("@2,3", 10)
        self.assertIn("GPUS=2,3 ", r.stdout, r.stderr)
        # --gpu-ids 3 is GPU 3 alone, never three GPUs.
        r = self.join("@3", 10)
        self.assertIn("GPUS=3 BUSES=0000:33:00.0 ", r.stdout, r.stderr)
        r = self.join(3, 10)
        self.assertIn("GPUS=1,2,3 ", r.stdout, "--gpus 3 is three free GPUs")

    def test_a_held_gpu_makes_the_join_wait_naming_the_holder_and_takes_no_half(self):
        self.hold(1, who="receipt-row-a")
        r = self.join("@0,1", 10)
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertIn("STALL gpus", r.stderr)
        self.assertIn("gpu1=[receipt-row-a host 1 t]", r.stderr)
        self.assertTrue(self.free(0), "GPU 0 is not left locked by a join that could not get GPU 1")
        self.assertNotIn("GPUS=", r.stdout, "the command never ran")

    def test_the_memory_budget_waits_and_drops_dead_reservations(self):
        host = socket.gethostname().split(".")[0]
        live = subprocess.Popen(["sleep", "30"])
        try:
            with open(os.path.join(self.lease, "mem.budget"), "w") as f:
                f.write(f"{host} {live.pid} 400 heavy-row t\n")
            r = self.join(1, 100, MI210_MEM_BUDGET_GB="460")
            self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
            self.assertIn("STALL memory", r.stderr)
            self.assertIn("400 of 460 GB reserved", r.stderr)
            self.assertTrue(self.free(0), "the GPUs taken are released when the memory wait gives up")
            r = self.join(1, 60, MI210_MEM_BUDGET_GB="460")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        finally:
            live.kill()
            live.wait()
        # A reservation whose process is gone, or that names another host, does not count.
        with open(os.path.join(self.lease, "mem.budget"), "w") as f:
            f.write(f"{host} {live.pid} 400 dead-row t\nother-node 1 400 old-lease t\n")
        r = self.join(1, 100, MI210_MEM_BUDGET_GB="460")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_command_exit_code_is_the_joins(self):
        r = self.join(1, 1, RC="7")
        self.assertEqual(r.returncode, 7, r.stdout + r.stderr)
        self.assertTrue(self.free(0))

    def test_refusals(self):
        for args, env, why in [
            ((1, 500), {"MI210_MEM_BUDGET_GB": "460"}, "past the node's budget of 460 GB"),
            ((5, 1), {}, "5 GPUs asked for; the node has 4"),
            (("@0,7", 1), {}, "GPU 7: the node has GPUs 0..3"),
            (("@1,1", 1), {}, "names a GPU twice"),
            (("x", 1), {}, "--gpus 'x' is not a positive count"),
            (("@x", 1), {}, "--gpu-ids 'x' is not a comma list"),
            ((1, "0"), {}, "--mem-gb '0' is not a positive whole number"),
            # A bare number is refused: it could be a count or an index.
            ((["3"], 1), {}, "a bare number could be a count or an index: say --gpus or --gpu-ids"),
            ((["--gpus", "1", "--gpu-ids", "2"], 1), {}, "give exactly one of --gpus N and --gpu-ids"),
            (([], 1), {}, "give exactly one of --gpus N and --gpu-ids"),
        ]:
            r = self.join(*args, **env)
            self.assertEqual(r.returncode, 2, (args, r.stderr))
            self.assertIn(why, r.stderr)
        r = subprocess.run(["bash", JOIN, "--gpus", "1", "--mem-gb", "1", "--", "true"],
                           env=dict(os.environ, MI210_LEASE_DIR="/nonexistent"), capture_output=True, text=True,
                           timeout=30)
        self.assertEqual(r.returncode, 2)
        self.assertIn("is not a lease dir", r.stderr)
        # --lease names the lease when MI210_LEASE_DIR is unset (two shared leases, one dir each).
        e = {k: v for k, v in os.environ.items() if k != "MI210_LEASE_DIR"}
        r = subprocess.run(["bash", JOIN, "--lease", self.lease, "--gpus", "1", "--mem-gb", "1", "--", "bash", "-c", REPORT],
                           env=dict(e, MI210_SMI=self.smi), capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("GPUS=0 ", r.stdout)

    def test_a_login_host_joins_through_srun_on_the_leases_job(self):
        with open(os.path.join(self.lease, "current"), "w") as f:
            f.write("4242 lease-node start=x end=y\n")
        srun = os.path.join(self.tmp.name, "srun")
        with open(srun, "w") as f:
            f.write('#!/bin/sh\necho "SRUN $*"\n')
        os.chmod(srun, 0o755)
        r = self.join(1, 5, MI210_SRUN=srun)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SRUN --jobid=4242 --overlap -N1 -n1 bash", r.stdout)
        self.assertIn(f" --lease {self.lease} --gpus 1 --mem-gb 5 --label t ", r.stdout)
        self.assertIn("--inside -- bash -c", r.stdout)

    def current(self, started_ago_s):
        """Rewrite current as a lease that started `started_ago_s` seconds ago on this host."""
        import datetime
        t = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=started_ago_s)
        with open(os.path.join(self.lease, "current"), "w") as f:
            f.write(f"4242 {socket.gethostname().split('.')[0]} start={t.strftime('%Y-%m-%dT%H:%M:%SZ')} end=y\n")

    def test_a_reservation_admits_only_its_label_for_its_first_minutes(self):
        reserve = os.path.join(self.lease, "reserve")
        # The lease's first hour is the reserved label's: another job waits, and goes on once it has
        # said so and the hour is made to be over.
        self.current(0)
        with open(reserve, "w") as f:
            f.write("v5so-w20 60\n")
        e = dict(os.environ, MI210_LEASE_DIR=self.lease, MI210_SMI=self.smi, MI210_POLL_S="0.2", MI210_STALL_S="1")
        p = subprocess.Popen(["bash", JOIN, "--gpus", "1", "--mem-gb", "1", "--label", "other", "--", "bash", "-c", REPORT], env=e,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        said = p.stderr.readline()
        self.assertIn("STALL reserved", said)
        self.assertIn("the lease is v5so-w20's until", said)
        self.assertIsNone(p.poll(), "it waits")
        with open(reserve + ".new", "w") as f:
            f.write("v5so-w20 0\n")
        os.replace(reserve + ".new", reserve)
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0, out + err)
        self.assertTrue(os.path.exists(reserve), "another job's end leaves the reservation")
        # The reserved label runs at once; a failing run keeps the reservation (it may retry in its window), a
        # successful one frees the lease (the file is removed).
        self.current(0)
        r = self.join("@0,1", 8, label="v5so-w20", RC="3")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertTrue(os.path.exists(reserve), "a failing reserved job keeps its reservation")
        r = self.join("@0,1", 8, label="v5so-w20")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("STALL reserved", r.stderr)
        self.assertIn("GPUS=0,1 ", r.stdout)
        self.assertFalse(os.path.exists(reserve), "the reserved job's success removes the reservation")
        # Control: a reservation whose minutes have passed blocks nobody.
        with open(reserve, "w") as f:
            f.write("v5so-w20 1\n")
        self.current(120)
        r = self.join(1, 1, label="other")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("STALL reserved", r.stderr)
        # No reserve file at all: no reservation, and nothing printed about it.
        os.remove(reserve)
        r = self.join(1, 1, label="other")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("No such file", r.stderr)
        self.assertNotIn("STALL reserved", r.stderr)

    def daily(self, *lines):
        with open(os.path.join(self.lease, "daily"), "w") as f:
            f.write("".join(l + "\n" for l in lines))

    @staticmethod
    def window(lo, hi):
        """The UTC "HH:MM-HH:MM" window from `lo` to `hi` minutes after now (wrapping past midnight)."""
        now = int(time.time()) % 86400 // 60

        def hm(m):
            return f"{(m % 1440) // 60:02d}:{m % 60:02d}"
        return f"{hm(now + lo)}-{hm(now + hi)}"

    def test_a_daily_window_keeps_its_gpus_for_its_label(self):
        self.daily("# perf's daily bench", f"perf-daily {self.window(-5, 30)} 3")
        r = self.join(4, 10)
        self.assertEqual(r.returncode, 75, "four GPUs cannot be had while GPU 3 is perf-daily's")
        r = self.join(3, 10)
        self.assertIn("GPUS=0,1,2 ", r.stdout, r.stderr)
        r = self.join("@3", 10)
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertIn("STALL daily", r.stderr)
        self.assertIn("GPU 3 is in another label's daily window", r.stderr)
        r = self.join("@3", 10, label="perf-daily")
        self.assertIn("GPUS=3 ", r.stdout, r.stderr)
        # The lead time: from MI210_DAILY_LEAD_MIN before the window others already pick around it.
        self.daily(f"perf-daily {self.window(20, 50)} 3")
        self.assertIn("GPUS=0,1,2 ", self.join(3, 10, MI210_DAILY_LEAD_MIN="30").stdout)
        # Control: outside the window (and its lead time) GPU 3 is anyone's.
        self.assertIn("GPUS=3 ", self.join("@3", 10, MI210_DAILY_LEAD_MIN="10").stdout)

    def test_the_commands_whole_group_stops_before_the_gpus_are_freed(self):
        """The command runs in its own process group; the wrapper stops all of it (TERM, then KILL after
        MI210_KILL_GRACE_S) before releasing: a child the command left behind ignoring TERM (as a runner a timeout of
        the wrapper alone would orphan), and the command itself when the wrapper alone gets TERM."""
        mark = os.path.join(self.tmp.name, "left.pid")
        # The child ignores TERM itself (python, not a shell trap: the same on every host) and writes its own pid.
        child = (f"import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                 f"open({mark!r}, 'w').write(str(os.getpid())); time.sleep(300)")
        cmd = f"{sys.executable} -c \"{child}\" & while [ ! -s {mark} ]; do sleep 0.05; done; exit 0"
        r = self.join(1, 1, cmd=cmd, MI210_KILL_GRACE_S="1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(mark) as f:
            left = int(f.read())
        self.assertFalse(running(left), f"the left-behind child outlived the release: {stat(left)}; {r.stderr}")
        self.assertIn("outlived TERM by 1 s: KILL", r.stderr)
        self.assertTrue(self.free(0), "released after the group stopped")
        # TERM to the wrapper alone (what a timeout around it sends): its command stops too, then the GPU is free.
        e = dict(os.environ, MI210_LEASE_DIR=self.lease, MI210_SMI=self.smi, MI210_POLL_S="0.2", MI210_STALL_S="1",
                 MI210_JOIN_WAIT_S="3", MI210_KILL_GRACE_S="1")
        p = subprocess.Popen(["bash", JOIN, "--gpus", "1", "--mem-gb", "1", "--label", "t", "--", "bash", "-c",
                              "echo pid $$; exec sleep 300"], env=e, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        while not (line := p.stdout.readline()).startswith(b"pid ") and line:  # what the join says itself comes first
            pass
        child = int(line.split()[1])
        p.send_signal(15)
        p.communicate(timeout=60)
        self.assertEqual(p.returncode, 143)
        self.assertFalse(running(child), "the command outlived the wrapper's TERM")
        self.assertTrue(self.free(0))

    def test_a_dated_window_holds_its_gpus_that_day_only(self):
        today = time.strftime("%Y-%m-%d", time.gmtime())
        self.daily(f"v5hw2-nonfinite {today}T{self.window(0, 30)} 1")  # starts this minute: today
        self.assertIn("GPUS=0,2 ", self.join(2, 10).stdout, "others pick around the dated window")
        self.daily(f"v5hw2-nonfinite 2001-01-01T{self.window(-5, 30)} 1")
        self.assertIn("GPUS=0,1 ", self.join(2, 10).stdout, "control: another date holds nothing")

    def test_wait_start_waits_for_the_lease_to_start(self):
        os.remove(os.path.join(self.lease, "current"))
        r = self.join(1, 1)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("no live lease (--wait-start waits for one)", r.stderr)
        e = dict(os.environ, MI210_LEASE_DIR=self.lease, MI210_SMI=self.smi, MI210_POLL_S="0.2", MI210_STALL_S="1")
        p = subprocess.Popen(["bash", JOIN, "--gpus", "1", "--mem-gb", "1", "--wait-start", "--", "bash", "-c", REPORT],
                             env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        said = ""
        while "STALL lease-start" not in said and (line := p.stderr.readline()):
            said += line
        self.assertIsNone(p.poll(), "it waits while the lease has not started")
        self.current(0)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 0, said + err)
        self.assertIn("STALL lease-start", said)
        self.assertIn("GPUS=0 ", out)


class Hold(unittest.TestCase):
    def test_the_hold_writes_current_and_submits_its_successor_unless_stopped(self):
        with tempfile.TemporaryDirectory() as t:
            lease = os.path.join(t, "lease")
            os.makedirs(lease)
            bins = os.path.join(t, "bin")
            os.makedirs(bins)
            for name, body in (("squeue", 'echo "$(date -u -d "+3 seconds" +%FT%T)"'),
                               ("scontrol", 'echo "JobId=7 Command=/held/mi210-hold.sh"'),
                               ("sub", f'echo "SUBMIT $*" >> {t}/submitted')):
                with open(os.path.join(bins, name), "w") as f:
                    f.write("#!/bin/sh\n" + body + "\n")
                os.chmod(os.path.join(bins, name), 0o755)
            env = dict(os.environ, PATH=bins + os.pathsep + os.environ["PATH"], MI210_LEASE_DIR=lease, SLURM_JOB_ID="7",
                       MI210_SUBMIT="sub", MI210_SUBMIT_ARGS="-p part -t 1", MI210_RENEW_S="1", MI210_SLURM_TZ="UTC")
            r = subprocess.run(["bash", HOLD], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(os.path.join(lease, "current")) as f:
                self.assertTrue(f.read().startswith(f"7 {socket.gethostname().split('.')[0]} start="))
            with open(os.path.join(t, "submitted")) as f:
                self.assertEqual(f.read(), "SUBMIT -p part -t 1 --export=ALL /held/mi210-hold.sh\n",
                                 "the successor is the submitted script, not the spooled copy")
            # Control: a STOP file ends the chain.
            os.remove(os.path.join(t, "submitted"))
            open(os.path.join(lease, "STOP"), "w").close()
            r = subprocess.run(["bash", HOLD], env=env, capture_output=True, text=True, timeout=30)
            self.assertIn("STOP present: no successor", r.stdout)
            self.assertFalse(os.path.exists(os.path.join(t, "submitted")))


    def test_the_hold_reads_slurms_end_in_the_clusters_zone(self):
        """squeue's end time has no zone: it is the cluster's local time. 14:16:59 in UTC-6 (America/Chicago in
        December) is 20:16:59Z; read as UTC the hold would end, and renew, 6 hours early."""
        with tempfile.TemporaryDirectory() as t:
            lease, bins = os.path.join(t, "lease"), os.path.join(t, "bin")
            os.makedirs(lease)
            os.makedirs(bins)
            for name, body in (("squeue", 'echo "2025-12-23T14:16:59"'),  # past: the hold sleeps no time
                               ("scontrol", 'echo "JobId=7 Command=/held/mi210-hold.sh"'), ("sub", "true")):
                with open(os.path.join(bins, name), "w") as f:
                    f.write("#!/bin/sh\n" + body + "\n")
                os.chmod(os.path.join(bins, name), 0o755)
            env = dict(os.environ, PATH=bins + os.pathsep + os.environ["PATH"], MI210_LEASE_DIR=lease, SLURM_JOB_ID="7",
                       MI210_SUBMIT="sub", MI210_SLURM_TZ="America/Chicago", TZ="Asia/Tokyo")
            r = subprocess.run(["bash", HOLD], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(os.path.join(lease, "current")) as f:
                self.assertTrue(f.read().rstrip().endswith(" end=2025-12-23T20:16:59Z"), "the caller's TZ never counts")

if __name__ == "__main__":
    unittest.main()
