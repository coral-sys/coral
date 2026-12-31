#!/usr/bin/env python3
"""The whole harness on a CPU: every deployment's script dry, and each fault that it has to name, planted once.

Run: python3 -m unittest coral/tests/hardware/bench/repro/lib/test_repro.py
"""
# bar-reads: coral/tests/hardware/bench/repro
import concurrent.futures
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import unittest

REPRO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = sorted(os.path.basename(p) for p in glob.glob(REPRO + "/*.sh"))
ONE = "mi210-llama31-8b"


def edit(path, change):
    with open(path) as f:
        text = f.read()
    changed = change(text)
    assert changed != text, "nothing was planted in " + path
    with open(path, "w") as f:
        f.write(changed)


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.out = self.tmp + "/out"

    def play(self, script=ONE + ".sh", repro=REPRO, args=(), **env):
        words = dict(DRY_RUN="1", OUT=self.out, PATH=os.environ["PATH"], TMPDIR=self.tmp) | env
        r = subprocess.run(["bash", "%s/%s" % (repro, script), *args], env=words, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        # No process of a run outlives it: a stand-in's command line holds the folder of its start.
        left = subprocess.run(["pgrep", "-f", self.out + "/"], stdout=subprocess.PIPE, text=True).stdout
        self.assertEqual(left, "", r.stdout)
        return r.returncode, r.stdout

    def copy(self):
        shutil.copytree(REPRO, self.tmp + "/repro")
        return self.tmp + "/repro"

    def refused(self, played, name):
        code, said = played
        self.assertEqual(code, 1, said)
        self.assertRegex(said, name)
        self.assertNotIn("DONE", said)


class Whole(Case):
    def test_every_deployment_plays(self):
        """All at once, each a run of its own; one of them at all six levels, the others at the lowest and the highest."""
        self.assertGreaterEqual(len(SCRIPTS), 5)
        for script in SCRIPTS:  # each has a load of its own, so that none is made while another reads it
            os.makedirs(self.tmp + "/" + script)
        with concurrent.futures.ThreadPoolExecutor(len(SCRIPTS)) as pool:
            played = dict(zip(SCRIPTS, pool.map(lambda s: subprocess.run(["bash", REPRO + "/" + s], env=dict(
                {} if s == ONE + ".sh" else dict(USERS="1 32"), DRY_RUN="1", OUT=self.tmp + "/" + s, PATH=os.environ["PATH"], TMPDIR=self.tmp), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), SCRIPTS)))
        for script, r in played.items():
            with self.subTest(script):
                self.assertEqual(r.returncode, 0, r.stdout)
                run = "%s/%s/%s" % (self.tmp, script, script[:-3])
                with open(run + "/scores.json") as f:
                    levels = [x["users"] for x in json.load(f)["levels"]]
                self.assertEqual(levels, [1, 3, 8, 12, 24, 32] if script == ONE + ".sh" else [1, 32])
                self.assertEqual(len(glob.glob(run + "/*/c*/start[12]")), 4 * len(levels))
                self.assertEqual(glob.glob(run + "/*/c*/fault*"), [])
                for path in glob.glob(run + "/*/c*/start*/server.exit"):
                    with open(path) as f:
                        self.assertEqual(f.read(), "0\n", path)
                self.assertTrue(os.path.getsize("%s/%s/grid.svg" % (self.tmp, script)))


class Planted(Case):
    def test_a_load_with_another_sum(self):
        self.play(USERS="1")
        edit(self.out + "/data/pool/llama31.jsonl", lambda t: t.replace("made-up-00", "made-up-xx"))
        self.refused(self.play(USERS="1"), "WRONG SUM")

    def test_a_changed_start_line(self):
        repro = self.copy()
        edit(repro + "/%s.sh" % ONE, lambda t: t.replace("--max-num-seqs 32", "--max-num-seqs 16"))
        self.refused(self.play(repro=repro), "START LINE CHANGED: the words of vllm")
        self.assertFalse(os.path.exists(self.out + "/" + ONE))

    def test_a_server_that_dies_in_a_level_and_the_same_command_again(self):
        self.refused(self.play(USERS="1 3", STAND_IN_FAULT="vllm:3:dies"), r"vllm, 3 users, start 1: FAULT: SERVER DIED in the level: planted")
        self.assertEqual(sorted(os.listdir(self.out + "/%s/vllm/c3" % ONE)), ["fault1-start1", "fault1-start2"])
        code, said = self.play(USERS="1 3")
        self.assertEqual(code, 0, said)
        self.assertEqual(said.count("there already"), 6)
        self.assertEqual(len(re.findall("vllm, 3 users, start [12]: whole", said)), 2)

    def test_a_level_that_its_own_server_did_not_answer_alone(self):
        """Two servers on one port: one of them ends, and its client's requests go to the other one, whose own level is read with them."""
        self.refused(self.play(USERS="1", STAND_IN_FAULT="coral:1:asked-twice"), r"coral, 1 users, start 1: FAULT: CLIENT: NOT WHOLE: NOT THIS CLIENT ALONE: the server that answered read (\d+) prompt")
        shutil.rmtree(self.out)
        self.refused(self.play(USERS="1", STAND_IN_FAULT="vllm:1:ends-behind"), "vllm, 1 users, start 1: FAULT: SERVER ENDED before its level was read: planted")

    def test_a_run_that_is_told_to_end(self):
        """It stops its servers, starts none after that, and the same command goes on where it was."""
        run = self.out + "/" + ONE
        words = dict(DRY_RUN="1", OUT=self.out, PATH=os.environ["PATH"], TMPDIR=self.tmp, USERS="1 3 8")
        with open(self.tmp + "/log", "w") as log:
            p = subprocess.Popen(["bash", "%s/%s.sh" % (REPRO, ONE)], env=words, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(600):
            if glob.glob(run + "/*/c1/start1.now/requests.jsonl") or glob.glob(run + "/*/c1/start1.now/level/requests.jsonl"):
                break
            time.sleep(0.05)
        p.terminate()
        self.assertEqual(p.wait(60), 1)
        with open(self.tmp + "/log") as f:
            self.assertIn("STOPPED", f.read())
        self.assertEqual(subprocess.run(["pgrep", "-f", self.out + "/"], stdout=subprocess.PIPE, text=True).stdout, "")
        self.assertEqual(sorted(os.listdir(run + "/coral") + os.listdir(run + "/vllm")), ["c1", "c1"])
        code, said = self.play(USERS="1")
        self.assertEqual(code, 0, said)

    def test_a_server_that_ends_at_its_start(self):
        self.refused(self.play(USERS="1", STAND_IN_FAULT="coral:1:ends-at-start"), "SERVER ENDED AT ITS START: planted")

    def test_a_line_that_no_server_says(self):
        repro = self.copy()
        edit(repro + "/%s.sh" % ONE, lambda t: t.replace("plans for 2 GPUs", "plans for two GPUs"))
        self.refused(self.play(repro=repro, USERS="1"), "ANOTHER SERVER: the log of coral does not say")

    def test_another_build(self):
        self.refused(self.play(USERS="1", STAND_IN_FAULT="coral:1:another-build"), "ANOTHER SERVER: the log of coral does not say")

    def test_a_server_that_does_not_hear(self):
        code, said = self.play(USERS="1", STAND_IN_FAULT="vllm:1:deaf", DEAF_SECONDS="1")
        self.assertEqual(code, 0, said)
        self.assertEqual(said.count("did not hear SIGTERM and is killed"), 2)

    def test_a_first_packet_of_three_tokens(self):
        """It is counted as three, and a client that times all but one of them is refused."""
        code, said = self.play(USERS="3", STAND_IN_FAULT="vllm:any:first-three")
        self.assertEqual(code, 0, said)
        with open(self.out + "/%s/scores.json" % ONE) as f:
            level = json.load(f)["levels"][0]
        coral, vllm = (level[s]["mean"]["first_packet_tokens_mean"] for s in ("coral", "vllm"))
        self.assertTrue(1 <= coral < 2 and 3 <= vllm < 4, (coral, vllm))  # on a busy host the next token can come within the 2 ms of the first packet
        start = self.out + "/%s/vllm/c3/start1" % ONE
        with open(start + "/requests.jsonl") as f:
            lines = [json.loads(x) for x in f]
        with open(start + "/summary.json") as f:
            summary = json.load(f)
        seconds = sum((x["packets"][-1][0] - x["packets"][0][0]) / 1e3 for x in lines)
        summary["one_user"]["tokens_per_s"] = sum(x["answer_tokens"] - 1 for x in lines) / seconds
        with open(start + "/summary.json", "w") as f:
            json.dump(summary, f)
        self.refused(self.play(USERS="3"), "first-packet-timed")

    def test_what_a_reader_of_a_whole_run_refuses(self):
        code, said = self.play(USERS="3")
        self.assertEqual(code, 0, said)
        whole, at = self.tmp + "/whole", self.out + "/%s/coral/c3/start2" % ONE
        shutil.copytree(self.out, whole)
        for name, path, change in (
                ("session-missing", "/requests.jsonl", lambda t: "".join(x + "\n" for x in t.splitlines() if '"made-up-07"' not in x)),
                ("prompt-differs", "/requests.jsonl", lambda t: re.sub(r'("prompt_sha256":")....', r"\g<1>0000", t, count=1)),
                ("summary-differs", "/summary.json", lambda t: re.sub(r'("answer_tokens": )\d+', r"\g<1>7", t, count=1))):
            with self.subTest(name):
                shutil.rmtree(self.out)
                shutil.copytree(whole, self.out)
                edit(at + path, change)
                self.refused(self.play(USERS="3"), "REFUSED " + name)

    def test_the_files_of_a_real_run(self):
        """What a dry run does not ask: the files of a deployment, and no weight file beside them."""
        os.makedirs(self.tmp + "/model")
        for name in ("a.safetensors", "b.safetensors"):
            with open("%s/model/%s" % (self.tmp, name), "w") as f:
                f.write(name)
        known = self.tmp + "/known.json"

        def files(*names, sha=None):
            with open(known, "w") as f:
                json.dump({"files": {"{MODEL_DIR}/" + n: sha or hashlib.sha256(n.encode()).hexdigest() for n in names}}, f)
            return subprocess.run(["python3", "-I", REPRO + "/lib/sums.py", "files", known, "files"], env=dict(MODEL_DIR=self.tmp + "/model"),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout

        self.assertEqual(files("a.safetensors", "b.safetensors"), "")
        self.assertRegex(files("a.safetensors"), "^WEIGHTS TOO MANY: .*b.safetensors")
        self.assertRegex(files("a.safetensors", "b.safetensors", sha="0" * 64), "^WRONG SUM")
        self.assertRegex(files("a.safetensors", "b.safetensors", "c.json"), "^MISSING: .*c.json")

    def test_a_real_run_takes_the_build_of_this_checkout_alone(self):
        """No commit is written down: git says which one this is, and the server's own record which one it was built from. Without git the record alone counts."""
        coral = self.tmp + "/repo/coral"
        os.makedirs(coral + "/tools")
        for name in ("served_build_guard.sh", "served_rustc.sh"):
            shutil.copy("%s/../../../../tools/%s" % (REPRO, name), coral + "/tools/")
        repro = coral + "/tests/hardware/bench/repro"
        shutil.copytree(REPRO, repro)

        def git(*words):
            return subprocess.run(["git", "-C", self.tmp + "/repo", "-c", "user.name=x", "-c", "user.email=x@x", *words], stdout=subprocess.PIPE, text=True, check=True).stdout.strip()

        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "one")
        first, server = git("rev-parse", "HEAD"), self.tmp + "/server"
        with open(server, "w") as f:
            f.write("a server")
        # No load can be made below /proc, so a run whose server is taken ends there, before it fetches anything.
        names = dict.fromkeys("MODEL_DIR CORAL_CHECKPOINT CORAL_KERNELS CORAL_OBJECTS ROCM HIPBLASLT RCCL CORAL_RCCL_TUNER VLLM_RCCL_TUNER VLLM_IMAGE".split(), "x")

        def run():
            return self.play(repro=repro, DRY_RUN="0", args=["0,1"], DATA_DIR="/proc/none", CORAL=server, **names)

        self.refused(run(), "CORAL is no served build of this checkout")
        subprocess.run(["bash", coral + "/tools/served_build_guard.sh", "record", server, first], check=True)
        self.refused(run(), "the load is another one")
        git("commit", "-q", "--allow-empty", "-m", "two")
        self.refused(run(), "ANOTHER BUILD: CORAL is of commit %s and this checkout of %s" % (first, git("rev-parse", "HEAD")))
        shutil.rmtree(self.tmp + "/repo/.git")
        self.refused(run(), "the load is another one")

    def test_no_commit_of_this_repository_is_written_down(self):
        found = set()
        for folder, _, names in os.walk(REPRO):
            for name in names:
                if not name.endswith(".pyc"):
                    with open(os.path.join(folder, name), encoding="utf-8") as f:
                        found |= set(re.findall(r"\b[0-9a-f]{40}\b", f.read()))
        self.assertTrue(found, "the public files' own revisions")
        r = subprocess.run(["git", "-C", REPRO, "cat-file", "--batch-check"], input="".join("%s\n" % x for x in sorted(found)), stdout=subprocess.PIPE, text=True, check=True)
        self.assertEqual([line for line in r.stdout.splitlines() if not line.endswith(" missing")], [])

    def test_the_gpu_lease_of_a_real_run(self):
        """What the server would refuse is refused before the load is fetched, and what the server gets is what is set and no more. A run that is let through ends at a load below /proc."""
        with open(REPRO + "/lib/run_sweep.sh") as f:
            text = f.read()
        words = re.search(r"^lease_words\(\) \{.*?^\}", text, re.M | re.S)[0]
        in_a_job = "  if [ -v SLURM_JOB_ID ] && [ ! -v CORAL_GPU_LEASE ]; then export CORAL_GPU_LEASE=$SLURM_JOB_ID; fi\n"
        self.assertEqual(text.count(in_a_job), 1)
        names = set(re.findall(r"\{([A-Z][A-Z0-9_]*)\}", open("%s/%s.sh" % (REPRO, ONE)).read())) - {"PORT", "GPUS", "RANKS"}
        needs = {**dict.fromkeys(names | {"MODEL_DIR"}, "x"), "DATA_DIR": "/proc/none"}
        lease, job, need = "CORAL_GPU_LEASE", "SLURM_JOB_ID", "CORAL_REQUIRE_GPU_LEASE"
        for env, says in (({}, None), ({job: "17"}, {lease: "17", job: "17"}), ({lease: "17", job: "17", need: "1"}, {lease: "17", job: "17", need: "1"}),
                          ({lease: "16", job: "17"}, "is another job's"), ({lease: "16"}, "SLURM_JOB_ID is not set"), ({lease: ""}, "CORAL_GPU_LEASE is set to ''"),
                          ({need: "1"}, "requires a GPU lease"), ({need: "yes"}, "CORAL_REQUIRE_GPU_LEASE is 'yes'")):
            with self.subTest(env):
                code, said = self.play(DRY_RUN="0", args=["0,1"], **needs, **env)
                self.assertEqual(code, 1, said)
                if isinstance(says, str):
                    self.assertRegex(said, "REFUSED: GPU LEASE: .*" + says)
                    continue
                self.assertIn("CORAL is no served build of this checkout", said)
                r = subprocess.run(["bash", "-c", "set -uo pipefail\n%s%s\nlease_words\nprintf '%%s\\n' \"${LEASE_WORDS[@]}\"" % (in_a_job, words)], env={"PATH": os.environ["PATH"], **env}, stdout=subprocess.PIPE, text=True, check=True)
                self.assertEqual(dict(line.split("=", 1) for line in r.stdout.split()), says or {})

    def test_an_mi210_is_named_by_its_id_with_or_without_a_job(self):
        with open(REPRO + "/lib/run_sweep.sh") as f:
            visible = re.search(r"^visible\(\) \{.*?^\}", f.read(), re.M | re.S)[0]
        os.makedirs(self.tmp + "/bin")
        with open(self.tmp + "/bin/rocm-smi", "w") as f:
            f.write('#!/bin/sh\n[ "$2" = 7 ] || echo "GPU[$2]\t\t: Unique ID: 0x7c751202a10b5$2"\n')
        os.chmod(self.tmp + "/bin/rocm-smi", 0o755)
        for gpus, code, said in (("0,3", 0, "GPU-007c751202a10b50,GPU-007c751202a10b53\n"), ("0,7", 1, "")):
            r = subprocess.run(["bash", "-c", "set -uo pipefail; DRY_RUN=0 PLATFORM=rocm\n%s\nvisible %s" % (visible, gpus)], env={"PATH": self.tmp + "/bin:" + os.environ["PATH"]}, stdout=subprocess.PIPE, text=True)
            self.assertEqual((r.returncode, r.stdout), (code, said))

    def test_the_empty_mi210s_of_a_real_run(self):
        """Held against a made-up list of cards: the run's own, another one's, one without an id. No dry run asks this."""
        for i, used in enumerate((5, 1005, 7 * 10 ** 9)):
            os.makedirs("%s/drm/card%d/device" % (self.tmp, i))
            for name, text in (("unique_id", "aa%014d" % i), ("mem_info_vram_used", used)):
                with open("%s/drm/card%d/device/%s" % (self.tmp, i, name), "w") as f:
                    f.write("%s\n" % text)
        os.makedirs(self.tmp + "/drm/card3/device")
        with open(REPRO + "/lib/run_sweep.sh") as f:
            text = f.read()
        functions = "\n".join(re.search(r"^%s\(\) \{.*?^\}" % n, text, re.M | re.S)[0] for n in ("used_bytes", "gpus_empty"))
        for ids, empty in ((("0", "1"), 0), (("1", "2"), 1), (("7",), 1)):
            gpus = ",".join("GPU-aa%014d" % int(i) for i in ids)
            r = subprocess.run(["bash", "-c", "set -uo pipefail; PLATFORM=rocm DRY_RUN=0\n%s\ngpus_empty %s" % (functions, gpus)], env=dict(os.environ, DRM=self.tmp + "/drm"))
            self.assertEqual(r.returncode, empty, ids)

    def test_a_booking_counts_what_the_server_does_not_hold_yet(self):
        """A server that is to have 5 GB and holds 2 of them (one shared by its two processes) books 3; one that is gone, or that holds more, nothing."""
        with open(REPRO + "/lib/run_sweep.sh") as f:
            text = f.read()
        functions = "\n".join(re.search(r"^%s\(\) \{.*?^\}" % n, text, re.M | re.S)[0] for n in ("booked_gb", "held_gb"))
        server = subprocess.Popen(["python3", "-c", "import mmap, os, time\nm = mmap.mmap(-1, 1100 * 10 ** 6)\na = b'x' * 1100 * 10 ** 6\nm.write(a)\nr = os.fork()\n"
            "[m[i] for i in range(0, len(m), 4096)]\nr or print('ready', flush=True)\ntime.sleep(60)"], stdout=subprocess.PIPE, start_new_session=True)
        self.addCleanup(lambda: (os.killpg(server.pid, 9), server.wait(), server.stdout.close()))
        self.assertEqual(server.stdout.readline(), b"ready\n")

        def booked(name, line):
            at = tempfile.mkdtemp(dir=self.tmp)
            with open("%s/%s.lane1" % (at, name), "w") as f:
                f.write(line + "\n")
            return subprocess.run(["bash", "-c", "set -uo pipefail\n%s\nbooked_gb" % functions], env=dict(os.environ, BOOKINGS=at), stdout=subprocess.PIPE, text=True).stdout

        self.assertEqual(booked(os.getpid(), "5"), "5\n")
        self.assertEqual(booked(os.getpid(), "5 %d" % server.pid), "3\n")
        self.assertEqual(booked(os.getpid(), "1 %d" % server.pid), "0\n")
        self.assertEqual(booked(2 ** 30, "5"), "0\n")

    def test_the_gpus_of_a_call(self):
        self.refused(self.play(args=["0"]), "has 2 GPUs, not '0'")
        self.refused(self.play("mi210-gemma3-27b-text.sh", args=["0,1", "2,3"]), "does not hold both servers")

    def test_a_real_run_refuses_before_it_starts_anything(self):
        said = self.play(DRY_RUN="0", args=["0,1"])
        self.refused(said, "MISSING: the environment does not name .*DATA_DIR.* MODEL_DIR.* VLLM_IMAGE.* CORAL_CHECKPOINT")
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
