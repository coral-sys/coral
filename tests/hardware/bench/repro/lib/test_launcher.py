#!/usr/bin/env python3
"""The launcher `coral` at the root of the checkout, on a CPU: the real script, build_coral.sh, the check of a server's record and the deployments' scripts, in a git checkout made
here. Stand-ins are the compile, the kernels and libraries, and the server itself, which holds the lease and the weights against its pins as the real one does.

Run: python3 -m unittest coral/tests/hardware/bench/repro/lib/test_launcher.py
"""
# bar-reads: coral/coral
# bar-reads: coral/tests/hardware/bench/repro
# bar-reads: coral/tools/served_build_guard.sh
# bar-reads: coral/std/drivers/ffi/src/pinned_tree.rs
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import unittest

REPRO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORAL = os.path.abspath(REPRO + "/../../../..")
HERE = "tests/hardware/bench/repro"
V2 = "h100-deepseek-v2"
MINE = "--these-gpus-are-mine"
LOADER = {"LD_LIBRARY_PATH": "/modules/lib", "LD_PRELOAD": "libm.so.6", "LD_AUDIT": "/modules/audit.so"}
ROCM = dict(ROCM="/r oc", HIPBLASLT="/r oc/lib", RCCL="/rccl.so")

SERVER = '''#!/usr/bin/env python3
import hashlib, json, os, signal, sys
verb, target, folder = sys.argv[1:4]
now = {n: hashlib.sha256(open(os.path.join(folder, n), "rb").read()).hexdigest() for n in sorted(os.listdir(folder)) if n != "coral.pins"}
pins = os.path.join(folder, "coral.pins")
if verb == "pin":
    print("PIN", target)
    print("PINNED WITH", json.dumps(dict(os.environ)))
    if os.environ.get("PIN_FAILS"):
        sys.exit("coral pin: refused: the disk is full")
    json.dump(now, open(pins, "w"))
    sys.exit()
env = os.environ
print("SERVER " + json.dumps({"pid": os.getpid(), "words": sys.argv[1:], "env": dict(env)}), flush=True)
if not env.get("CORAL_GPU_LEASE") or env["CORAL_GPU_LEASE"] != env.get("SLURM_JOB_ID"):
    print("refused: the lease")
    sys.exit(2)
if json.load(open(pins)) != now:
    print("refused: a weight has another digest than its pin")
    sys.exit(2)
if env.get("WAITS"):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(43))
    print("WAITING", flush=True)
    signal.pause()
sys.exit(int(env.get("ENDS_WITH", 0)))
'''
# What costs an hour or the network, by its path in the checkout; each writes what the real one leaves.
STAND_INS = {
    "tools/hardware/lease-kit/node-build.sh": '''[ -z "${COMPILE_FAILS:-}" ] || { echo "error: could not compile"; exit 1; }
root=$(cd "$(dirname "$0")/../../.." && pwd); C=$(tar -xOf "$1" stage/C); echo compiled >> "$LEASE_ROOT/../compiled"
printf "%s|%s|%s" "${LD_LIBRARY_PATH:-}" "${LD_PRELOAD:-}" "${LD_AUDIT:-}" > "$LEASE_ROOT/../loader"
mkdir -p "$LEASE_ROOT/coral/$C/bin"; S=$LEASE_ROOT/coral/$C/bin/coral-server-${C:0:12}
cp "$root/stand-in-server" "$S"; chmod +x "$S"; bash "$root/tools/served_build_guard.sh" record "$S" "$C"
''',
    "stand-in-server": SERVER,
    "tools/served_rustc.sh": "# the wrapper\n",
    HERE + "/lib/served_objects.sh": 'echo one > "$4"\n',
    HERE + "/lib/build_kernels.py": "",
    HERE + "/lib/build_tuners.sh": "",
    HERE + "/lib/build_h100_files.py": '''import sys
w = sys.argv[3] + "/libraries"
print(f"export CUDA={w}\\nexport CUBLASLT={w}")
if sys.argv[1] == "h100-deepseek-v4":
    print(f"export NCCL={w}/libnccl.so.2\\nexport CORAL_NCCL_TUNER={w}/coral_tuner.so")
''',
}


def checkout(top, inside="coral", change=lambda text: text):
    """A git checkout at `top`, with the folder coral/ at `inside`: "" where it is all of the repository, as in the public one."""
    root = os.path.join(top, inside).rstrip("/")
    shutil.copytree(REPRO, root + "/" + HERE, ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(root + "/tools/hardware/lease-kit")
    shutil.copy(CORAL + "/tools/served_build_guard.sh", root + "/tools/")
    for name, text in STAND_INS.items():
        with open(root + "/" + name, "w") as f:
            f.write(text)
    with open(CORAL + "/coral") as f:
        text = change(f.read())
    with open(root + "/coral", "w") as f:
        f.write(text)
    os.chmod(root + "/coral", 0o755)
    for words in (("init", "-q"), ("add", "-A"), ("-c", "user.name=x", "-c", "user.email=x@x", "commit", "-q", "-m", "one")):
        subprocess.run(["git", "-C", top, *words], check=True)
    return root


class Launcher(unittest.TestCase):
    change = staticmethod(lambda text: text)

    @classmethod
    def setUpClass(cls):
        cls.top = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.top)
        cls.root = checkout(cls.top + "/a check out", change=cls.change)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.build, self.model = self.tmp + "/build", self.tmp + "/a model"
        self.write(self.model + "/model-1.safetensors", "weights")
        self.write(self.model + "/config.json", "{}")

    def write(self, path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    def env(self, more):
        words = dict(PATH=os.environ["PATH"], HOME=self.tmp + "/user", CORAL_BUILD=self.build) | more
        return {k: v for k, v in words.items() if v is not None}

    def play(self, *words, root=None, **env):
        """The exit code, what was said, and what the server was given, if it was started."""
        r = subprocess.run([(root or self.root) + "/coral", *words], env=self.env(env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60, stdin=subprocess.DEVNULL)
        given = re.search(r"^SERVER (.*)$", r.stdout, re.M)
        return r.returncode, r.stdout, given and json.loads(given[1])

    def start(self, *more, **env):
        return self.play("serve", V2, self.model, *more, **({"SLURM_JOB_ID": "17"} | env))

    def compiled(self):
        path = self.build + "/compiled"
        if not os.path.exists(path):
            return 0
        with open(path) as f:
            return len(f.readlines())

    def refused(self, played, words):
        """The launcher's own refusal: nothing was built, pinned or started."""
        code, said, given = played
        self.assertRegex(said, words)
        self.assertEqual((code, given, self.compiled()), (2, None, 0), said)
        self.assertFalse(os.path.exists(self.model + "/coral.pins"))

    def test_the_first_start(self):
        code, said, given = self.start()
        self.assertEqual(code, 0, said)
        w = self.build
        head = subprocess.run(["git", "-C", self.root, "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True).stdout.strip()
        self.assertIn(head[:12], said)
        self.assertEqual(given["words"], ["serve", V2, self.model, "127.0.0.1:8000", "--gpus", "0", "--kernels", w + "/source/coral/std/kernels/h100", "--objects", w + "/objects/h100-deepseek-v2-lite",
                                          "--cuda", w + "/libraries", "--lt-root", w + "/libraries", "--prefix-cache", "on", "--enable-prompt-tokens-details", "on"])
        self.assertEqual(given["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        steps = [said.find(x) for x in ("FIRST BUILD", "BUILT, commit", "trust at first use", "PIN " + V2, "starting " + V2, "SERVER")]
        self.assertTrue(-1 not in steps and steps == sorted(steps), said)

    def test_the_second_start_builds_and_pins_nothing(self):
        self.assertEqual(self.start()[0], 0)
        pins = os.stat(self.model + "/coral.pins").st_mtime_ns
        code, said, given = self.start()
        self.assertEqual((code, self.compiled()), (0, 1), said)
        self.assertNotRegex(said, "FIRST|PIN ")
        self.assertEqual(os.stat(self.model + "/coral.pins").st_mtime_ns, pins)
        self.assertTrue(given)

    def test_no_lease(self):
        played = self.start("127.0.0.1:81", "--pages", "a b", SLURM_JOB_ID=None)
        self.refused(played, "REFUSED: this is no Slurm job")
        line = played[1].splitlines()[-1]  # the exact line to type, typed
        r = subprocess.run(["bash", "-c", line], env=self.env({}), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout)
        given = json.loads(re.search(r"^SERVER (.*)$", r.stdout, re.M)[1])
        self.assertEqual((given["words"][3], given["words"][-2:]), ("127.0.0.1:81", ["--pages", "a b"]))

    def test_the_lease_of_a_slurm_job(self):
        env = self.start()[2]["env"]
        self.assertEqual((env["CORAL_GPU_LEASE"], env["SLURM_JOB_ID"]), ("17", "17"))

    def test_a_slurm_job_and_own_gpus(self):
        self.refused(self.start(MINE), "REFUSED: this is the Slurm job 17")

    def test_a_lease_of_another_job_stays_and_the_server_refuses_it(self):
        for more, env in (((), {}), ((MINE,), {"SLURM_JOB_ID": None})):
            code, said, given = self.start(*more, CORAL_GPU_LEASE="16", **env)
            self.assertEqual((code, given["env"]["CORAL_GPU_LEASE"]), (2, "16"), said)
            self.assertIn("refused: the lease", said)

    def test_own_gpus(self):
        code, said, given = self.start(MINE, SLURM_JOB_ID=None)
        self.assertEqual((code, given["env"]["CORAL_GPU_LEASE"], given["env"]["SLURM_JOB_ID"]), (0, "local", "local"), said)
        self.assertNotIn(MINE, given["words"])

    def test_the_loaders_names_reach_the_build_alone(self):
        """A server that is given one of them does not open its device."""
        for names in [[name] for name in LOADER] + [list(LOADER)]:
            shutil.rmtree(self.build, ignore_errors=True)
            if os.path.exists(self.model + "/coral.pins"):
                os.remove(self.model + "/coral.pins")
            code, said, given = self.start(ENDS_WITH="3", **{name: LOADER[name] for name in names})
            self.assertEqual(code, 3, said)
            with open(self.build + "/loader") as f:
                self.assertEqual(f.read(), "|".join(LOADER[name] if name in names else "" for name in LOADER), "what the build saw")
            pinned = json.loads(re.search(r"^PINNED WITH (.*)$", said, re.M)[1])
            self.assertEqual([name for name in LOADER if name in pinned], [], "what the pin saw")
            self.assertEqual([name for name in LOADER if name in given["env"]], [], "what the server saw")
            self.assertEqual(re.findall(r"^coral: (\w+) is set here; the server takes only its own pinned libraries, so it starts without it$", said, re.M), names, "what was said")
        self.assertNotIn("is set here", self.start()[1])

    def test_the_loaders_names_are_those_that_the_server_refuses(self):
        with open(CORAL + "/std/drivers/ffi/src/pinned_tree.rs") as f:
            refused = re.search(r"pub const LOADER_ENV: &\[&str\] = &\[(.*?)\];", f.read(), re.S)[1]
        with open(self.root + "/coral") as f:
            taken = re.search(r"^for name in (LD_.*); do$", f.read(), re.M)[1]
        self.assertEqual(taken.split(), re.findall(r'"(\w+)"', refused), "the launcher's names and the server's")
        self.assertEqual(taken.split(), list(LOADER))

    def test_a_wrong_target(self):
        for name in ("h100", "h100-deepseek-v2-lite", ""):
            self.refused(self.play("serve", name, self.model, SLURM_JOB_ID="17"), "REFUSED: no script .* starts a target `%s`.*there are:.* %s" % (name, V2))

    def test_every_target_that_has_a_script_starts_by_the_line_of_its_script(self):
        scripts = sorted(os.path.basename(p)[:-3] for p in glob.glob(REPRO + "/*.sh"))
        self.assertEqual(scripts, sorted(os.path.basename(p)[:-5] for p in glob.glob(REPRO + "/deployments/*.json")))
        self.assertGreaterEqual(len(scripts), 6)
        with open(REPRO + "/README.md") as f:
            page = f.read()
        for name in scripts:
            with open("%s/%s.sh" % (REPRO, name)) as f:
                command = re.search(r"^CORAL_COMMAND=\((.*?)\)$", f.read(), re.M | re.S)[1].replace('"', "").split()
            with open("%s/deployments/%s.json" % (REPRO, name)) as f:
                target, gpus = re.fullmatch(r"(\S+) on (\d+) GPUs", json.load(f)["served_target"]).groups()
            self.assertIn("| `%s.sh` | `%s` |" % (name, target), page)
            code, said, given = self.play("serve", target, self.model, SLURM_JOB_ID="17", **ROCM)
            self.assertEqual(code, 0, said)
            seen = given["env"] | dict.fromkeys(("GPUS", "RANKS"), ",".join(map(str, range(int(gpus))))) | {"CORAL_CHECKPOINT": self.model, "PORT": "8000"}
            self.assertEqual([seen["CORAL"], *given["words"]], [re.sub(r"\{(\w+)\}", lambda m: seen[m[1]], w) for w in command], name)
            self.assertNotIn("ROCR_VISIBLE_DEVICES", given["env"], "which GPUs are seen is Slurm's to say")

    def test_the_files_that_an_mi210_needs_are_told_before_the_build(self):
        self.refused(self.play("serve", "mi210", self.model, SLURM_JOB_ID="17", RCCL="/rccl.so"), "REFUSED: the environment does not name ROCM HIPBLASLT;")

    def test_a_script_that_is_not_ready(self):
        self.with_script('NOT_READY=""', 'NOT_READY="its kernels lack"', "REFUSED: NOT READY: its kernels lack")

    def test_a_script_whose_option_has_no_value(self):
        """Read in pairs, a flag would shift all that follows. That no script has one now is held by the test of all scripts' lines, which would meet this refusal."""
        self.with_script("--prefix-cache on", "--flag --prefix-cache on", "REFUSED: h100-deepseek-v2-lite.sh gives no value to --flag;")
        self.with_script("--enable-prompt-tokens-details on", "--flag", "REFUSED: h100-deepseek-v2-lite.sh gives no value to --flag;")

    def with_script(self, old, new, words):
        root = checkout(tempfile.mkdtemp(dir=self.tmp) + "/other", change=self.change)
        path = "%s/%s/h100-deepseek-v2-lite.sh" % (root, HERE)
        with open(path) as f:
            text = f.read()
        self.assertIn(old, text)
        self.write(path, text.replace(old, new))
        self.refused(self.play("serve", V2, self.model, root=root, SLURM_JOB_ID="17"), words)

    def test_a_missing_model(self):
        self.refused(self.play("serve", V2, SLURM_JOB_ID="17"), "REFUSED: which model")
        self.refused(self.play("serve", V2, self.tmp + "/none", SLURM_JOB_ID="17"), "REFUSED: no .safetensors file in the folder .*/none; .*hf download deepseek-ai/DeepSeek-V2-Lite-Chat --revision [0-9a-f]{40}")
        os.remove(self.model + "/model-1.safetensors")
        self.refused(self.start(), "REFUSED: no .safetensors file in the folder .*/a model;")

    def test_a_model_without_its_config(self):
        """`coral pin` refuses it too, but behind a build of many minutes."""
        os.remove(self.model + "/config.json")
        self.refused(self.start(), "REFUSED: no config.json in the folder .*/a model; .*hf download deepseek-ai/DeepSeek-V2-Lite-Chat --revision [0-9a-f]{40}")

    def test_a_model_folder_that_cannot_be_written(self):
        os.chmod(self.model, 0o555)
        self.addCleanup(os.chmod, self.model, 0o755)
        if os.access(self.model, os.W_OK):
            self.skipTest("this user can write into every folder")
        self.refused(self.start(), "REFUSED: .*a model has no coral.pins")

    def test_a_failed_build(self):
        code, said, given = self.start(COMPILE_FAILS="1")
        self.assertEqual((code, given), (1, None), said)
        self.assertRegex(said, "(?s)could not compile.*the server was not built.*coral: the build failed")
        self.assertFalse(os.path.exists(self.model + "/coral.pins"))

    def test_a_failed_pin(self):
        code, said, given = self.start(PIN_FAILS="1")
        self.assertEqual((code, given), (1, None), said)
        self.assertRegex(said, "(?s)the disk is full.*`coral pin` failed")
        self.assertIn("PIN", self.start()[1])

    def test_changed_weights(self):
        self.assertEqual(self.start()[0], 0)
        with open(self.model + "/coral.pins") as f:
            pins = f.read()
        self.write(self.model + "/model-1.safetensors", "other weights")
        code, said, _ = self.start()
        self.assertEqual(code, 2, said)
        self.assertIn("another digest than its pin", said)
        self.assertNotIn("PIN", said)
        with open(self.model + "/coral.pins") as f:
            self.assertEqual(f.read(), pins)

    def test_further_arguments(self):
        words = self.start("--gpus", "3", "--name", "two words", "--empty", "")[2]["words"]
        self.assertEqual(words[3], "127.0.0.1:8000")
        self.assertEqual(words[-6:], ["--gpus", "3", "--name", "two words", "--empty", ""])
        self.assertEqual(words.count("--gpus"), 1, "the server refuses an option that is given twice")
        words = self.start("--gpus=3")[2]["words"]  # no form of the server's, which refuses it by name: it gets the word as it is, and the launcher's own option stays
        self.assertEqual((words[-1], words.count("--gpus")), ("--gpus=3", 1))
        code, said, given = self.play("serve", "h100-qwen36-fp8-mtp", self.model, "--host-cache-pages", "16000", "--host-cache-states", "200", SLURM_JOB_ID="17")
        self.assertEqual([given["words"].count(w) for w in ("--host-cache-pages", "--host-cache-states", "16000", "200", "72000", "1000")], [1, 1, 1, 1, 0, 0], said)
        self.assertEqual(self.start("127.0.0.2:9", "--x", "1")[2]["words"][3], "127.0.0.2:9")

    def test_the_exit_status_and_the_signals_are_the_servers(self):
        self.assertEqual(self.start(ENDS_WITH="3")[0], 3)
        p = subprocess.Popen([self.root + "/coral", "serve", V2, self.model], env=self.env({"SLURM_JOB_ID": "17", "WAITS": "1"}), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.kill)
        pid = None
        for said in p.stdout:
            if said.startswith("SERVER "):
                pid = json.loads(said[7:])["pid"]
            if said == "WAITING\n":
                break
        self.assertEqual(pid, p.pid, "the server is the launcher's own process")
        p.send_signal(signal.SIGTERM)
        self.assertEqual(p.wait(20), 43)

    def test_a_checkout_that_is_all_of_the_repository(self):
        root = checkout(self.tmp + "/public tree", inside="", change=self.change)
        code, said, given = self.play("serve", V2, self.model, root=root, SLURM_JOB_ID="17")
        self.assertEqual(code, 0, said)
        self.assertEqual(given["words"][7], self.build + "/source/std/kernels/h100")

    def test_the_build_folder(self):
        for env, folder in (({"XDG_CACHE_HOME": self.tmp + "/cache"}, "/cache/coral"), ({}, "/user/.cache/coral")):
            code, said, _ = self.start(CORAL_BUILD=None, **env)
            self.assertEqual(code, 0, said)
            self.assertTrue(os.path.exists(self.tmp + folder + "/coral.env"))
        os.remove(self.model + "/coral.pins")
        for folder in (self.tmp + "/two words", "relative"):
            self.refused(self.start(CORAL_BUILD=folder), "REFUSED: the build folder has to be a whole path without spaces")

    def test_two_first_starts_at_once(self):
        both = [subprocess.Popen([self.root + "/coral", "serve", V2, self.model], env=self.env({"SLURM_JOB_ID": "17"}), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(2)]
        said = [p.communicate(timeout=60)[0] for p in both]
        self.assertEqual([p.returncode for p in both], [0, 0], said)
        self.assertEqual((self.compiled(), sum(s.count("PIN ") for s in said)), (1, 1), said)

    def test_other_words(self):
        for words in ((), ("pin", V2, self.model)):
            self.refused(self.play(*words), "REFUSED: the launcher knows `serve` alone")
        code, said, _ = self.play("--help")
        self.assertEqual(code, 0)
        self.assertIn("./coral serve TARGET MODEL [ADDRESS] [OPTION ..]", said)
        self.assertNotIn("set -", said)


# A fault in the launcher, the test that has to see it, and a word of what that test then says.
FAULTS = {
    "the server gets a loader's name": ('  unset "$name"\n', "", "test_the_loaders_names_reach_the_build_alone", "what the pin saw"),
    "the pin alone goes without them": ('9>&- || { code=$?; say "\\`coral pin', '9>&- && export LD_AUDIT=/x || { code=$?; say "\\`coral pin', "test_the_loaders_names_reach_the_build_alone", "what the server saw"),
    "the build goes without them": ("set -euo pipefail\n", "set -euo pipefail\nunset LD_LIBRARY_PATH\n", "test_the_loaders_names_reach_the_build_alone", "what the build saw"),
    "it takes a name away and says nothing": ('[ -z "${!name:-}" ] || say', "true || say", "test_the_loaders_names_reach_the_build_alone", "what was said"),
    "it speaks of names that are not set": ('[ -z "${!name:-}" ] || say', "say", "test_the_loaders_names_reach_the_build_alone", "what was said"),
    "it forgets a name of the server's": ("LD_PRELOAD LD_AUDIT; do", "LD_PRELOAD; do", "test_the_loaders_names_are_those_that_the_server_refuses", "the launcher's names and the server's"),
    "it takes a lease that nobody gave": ("else\n  refuse \"this is no Slurm job", "else\n  export SLURM_JOB_ID=local CORAL_GPU_LEASE=local; false && refuse \"this is no Slurm job", "test_no_lease", "this is no Slurm job"),
    "it writes over the lease": ("CORAL_GPU_LEASE=${CORAL_GPU_LEASE:-", "CORAL_GPU_LEASE=${NOTHING:-", "test_a_lease_of_another_job_stays_and_the_server_refuses_it", "'17'"),
    "own GPUs in a job of Slurm": ("[ $mine = no ] ||", "true ||", "test_a_slurm_job_and_own_gpus", "this is the Slurm job"),
    "it pins at every start": ('if [ ! -e "$model/coral.pins" ]; then', "if true; then", "test_changed_weights", "0 != 2"),
    "it goes on after a failed pin": ('"$CORAL" pin "$target" "$model" 9>&- || {', '"$CORAL" pin "$target" "$model" 9>&- || true || {', "test_a_failed_pin", "coral.pins"),
    "it says nothing of the first use": ("This is trust at first use.", "", "test_the_first_start", "is not true"),
    "it goes on after a failed build": ('"$BUILD" 9>&- || {', '"$BUILD" 9>&- || true || {', "test_a_failed_build", "coral.env"),
    "it listens on every address": ("address=127.0.0.1:8000", "address=0.0.0.0:8000", "test_the_first_start", "0.0.0.0:8000"),
    "it gives an option twice": ("|| kept+=", "|| true; kept+=", "test_further_arguments", "2 != 1"),
    "it splits an argument": ('"${start[@]}" "${options[@]}"\n', '"${start[@]}" ${options[@]}\n', "test_further_arguments", "words"),
    "it stays beside the server": ('exec "$CORAL" serve', '"$CORAL" serve', "test_the_exit_status_and_the_signals_are_the_servers", "own process"),
    "it takes a target for another": ('refuse "no script of', 'deployment=h100-qwen36-fp8 # refuse "no script of', "test_a_wrong_target", "no script"),
    "it does not look for the model": ('[ -d "$model" ] &&', "true ||", "test_a_missing_model", "no .safetensors"),
    "it does not look for config.json": ('[ -f "$model/config.json" ] ||', "true ||", "test_a_model_without_its_config", "no config.json"),
    "it builds before it asks for ROCm's files": ('[ -z "$lacks" ] ||', "true ||", "test_the_files_that_an_mi210_needs_are_told_before_the_build", "does not name"),
    "it starts a script that is not ready": ('[ -z "$not_ready" ] ||', "true ||", "test_a_script_that_is_not_ready", "NOT READY"),
    "it takes a flag for a pair": ("[[ ${command[i]} == --* &&", "[[ 1 ]] || [[", "test_a_script_whose_option_has_no_value", "gives no value"),
    "it takes any build folder": ("[[ $BUILD =~", "[[ / =~", "test_the_build_folder", "whole path"),
    "it takes no lock": ("flock -n 9 ||", "true ||", "test_two_first_starts_at_once", "!="),
    "it does not look whether it can write": ('[ -w "$model" ] ||', "true ||", "test_a_model_folder_that_cannot_be_written", "has no coral.pins"),
}


class Planted(unittest.TestCase):
    def test_each_fault_is_seen_for_its_reason(self):
        for name, (old, new, test, reason) in FAULTS.items():
            with self.subTest(name):
                def change(text, old=old, new=new):
                    assert old in text, "the fault finds no place: " + old
                    return text.replace(old, new)
                case = type("Launcher", (Launcher,), {"change": staticmethod(change)})
                r = unittest.TestResult()
                unittest.TestSuite([case(test)]).run(r)
                if r.skipped:
                    continue
                self.assertEqual((r.testsRun, len(r.failures), r.errors), (1, 1, []), name)
                self.assertIn(reason, r.failures[0][1])


if __name__ == "__main__":
    unittest.main()
