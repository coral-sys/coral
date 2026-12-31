"""CPU test of login.sh, the one entry to the MI210 cluster's login node, and of job-devices.sh, which gives a batch
job its leased GPUs. No ssh, no cluster: a stand-in ssh runs the remote command in a local bash, a stand-in apptainer
prints the arguments it got, and a stand-in rocm-smi names four GPUs.

Run: python3 -m unittest coral/tools/hardware/lease-kit/test_login.py
"""
# bar-reads: coral/tools/hardware/lease-kit/login.sh coral/tools/hardware/lease-kit/job-devices.sh coral/tests/hardware/bench/repro/lib/run_sweep.sh
import os
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
LOGIN = os.path.join(HERE, "login.sh")
DEVICES = os.path.join(HERE, "job-devices.sh")

# The ssh stand-in: records its arguments, then runs the remote command (its last argument) the way sshd would, through
# a shell, here on this machine.
SSH = """#!/bin/sh
printf '%s\\n' "$@" > "$SSH_ARGS"
for last; do :; done
exec sh -c "$last"
"""
# The apptainer stand-in: prints the arguments and the device variables the container would get.
APPTAINER = """#!/bin/sh
echo "APPTAINER $*"
"""
# rocm-smi: GPU i has unique id 0xa0..i.
SMI = """#!/bin/sh
echo "GPU[$2]		: Unique ID: 0xa0a0a0a0a0a0a0a$2"
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        bin_dir = os.path.join(self.dir, "bin")
        os.mkdir(bin_dir)
        for name, body in (("ssh", SSH), ("apptainer", APPTAINER), ("rocm-smi", SMI)):
            path = os.path.join(bin_dir, name)
            with open(path, "w") as f:
                f.write(body)
            os.chmod(path, 0o755)
        self.cfg = os.path.join(self.dir, "login.env")
        with open(self.cfg, "w") as f:
            f.write("LOGIN_HOST=login.example\nLOGIN_USER=worker\n")
        self.env = {
            "PATH": bin_dir + ":" + os.environ["PATH"],
            "HOME": self.dir,
            "CORAL_LOGIN_ENV": self.cfg,
            "SSH_ARGS": os.path.join(self.dir, "ssh-args"),
            # What a worker's own shell may carry: a GPU picked for some earlier run.
            "HIP_VISIBLE_DEVICES": "0",
            "ROCR_VISIBLE_DEVICES": "GPU-a0",
        }

    def tearDown(self):
        self.tmp.cleanup()

    def login(self, cmd, env=None, timeout="30"):
        return subprocess.run(["bash", LOGIN, "-t", timeout, cmd], env={**self.env, **(env or {})},
                              capture_output=True, text=True, timeout=60)


class LoginTest(Base):
    def test_remote_shell_starts_with_every_device_hidden(self):
        r = self.login('echo "HIP=[${HIP_VISIBLE_DEVICES-unset}] ROCR=[${ROCR_VISIBLE_DEVICES-unset}] '
                       'CUDA=[${CUDA_VISIBLE_DEVICES-unset}] REQUIRED=[${CORAL_REQUIRE_GPU_LEASE-unset}]"')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "HIP=[] ROCR=[] CUDA=[] REQUIRED=[1]")
        with open(self.env["SSH_ARGS"]) as f:
            args = f.read().splitlines()
        self.assertIn("worker@login.example", args)
        self.assertIn("BatchMode=yes", args)

    def test_containers_get_contain_and_hidden_devices_in_child_shells_too(self):
        for cmd in ("apptainer exec img.sif python3 -c x", "bash -c 'apptainer run img.sif'"):
            r = self.login(cmd)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("--contain --env HIP_VISIBLE_DEVICES=,ROCR_VISIBLE_DEVICES=,CUDA_VISIBLE_DEVICES=", r.stdout)

    def test_gpu_container_flags_are_refused_on_the_login_node(self):
        for flag in ("--rocm", "--nv"):
            r = self.login(f"apptainer exec {flag} img.sif true")
            self.assertEqual(r.returncode, 2, r.stdout)
            self.assertIn("would open its GPUs", r.stderr)
            self.assertNotIn("APPTAINER", r.stdout)

    def test_inside_a_job_apptainer_passes_through(self):
        # Slurm copies the exported function into a job; there it must not add --contain or refuse --rocm.
        r = self.login("SLURM_JOB_ID=7 bash -c 'apptainer exec --rocm img.sif true'")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "APPTAINER exec --rocm img.sif true")

    def test_the_remote_exit_code_comes_back(self):
        self.assertEqual(self.login("exit 5").returncode, 5)

    def test_no_settings_file_or_bad_usage_is_refused(self):
        r = self.login("true", env={"CORAL_LOGIN_ENV": os.path.join(self.dir, "missing")})
        self.assertEqual(r.returncode, 2)
        self.assertIn("no settings file", r.stderr)
        self.assertFalse(os.path.exists(self.env["SSH_ARGS"]), "ssh must not run without settings")
        self.assertEqual(self.login("true", timeout="ten").returncode, 2)
        r = subprocess.run(["bash", LOGIN], env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)

    def test_the_timeout_ends_a_hung_session(self):
        r = self.login("sleep 30", timeout="1")
        self.assertNotEqual(r.returncode, 0)


class JobDevicesTest(Base):
    def job(self, script, lease, job_id="42"):
        env = {**self.env, "JOB_DEVICES_SMI": "rocm-smi", "SLURM_JOB_ID": job_id,
               "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "",
               # What the login shell's modules leave set, copied into the job by Slurm.
               "LD_LIBRARY_PATH": "/opt/mods/lib", "LD_PRELOAD": "libx.so", "LD_AUDIT": "liba.so"}
        if lease is not None:
            env["CORAL_GPU_LEASE"] = lease
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)

    REPORT = ('; echo "rc=$? ROCR=[${ROCR_VISIBLE_DEVICES-unset}] HIP=[${HIP_VISIBLE_DEVICES-unset}] '
              'CUDA=[${CUDA_VISIBLE_DEVICES-unset}] GPUS=[${JOB_GPUS-unset}] '
              'LD=[${LD_LIBRARY_PATH-unset}${LD_PRELOAD-unset}${LD_AUDIT-unset}] REQUIRED=[${CORAL_REQUIRE_GPU_LEASE-unset}]"')

    def test_the_leased_job_gets_its_gpus_by_unique_id(self):
        r = self.job(f". {DEVICES} 2,3" + self.REPORT, lease="42")
        self.assertIn("rc=0 ROCR=[GPU-a0a0a0a0a0a0a0a2,GPU-a0a0a0a0a0a0a0a3] HIP=[unset] CUDA=[unset] GPUS=[2,3] "
                      "LD=[unsetunsetunset] REQUIRED=[1]", r.stdout, r.stderr)

    def test_without_the_lease_devices_stay_hidden(self):
        for lease in (None, "41"):
            r = self.job(f". {DEVICES} 0,1" + self.REPORT, lease=lease)
            self.assertIn("rc=1 ROCR=[] HIP=[] CUDA=[] GPUS=[unset]", r.stdout, r.stderr)
            self.assertIn("devices stay hidden", r.stderr)

    def test_a_unique_id_with_leading_zeros_is_padded_to_16_digits(self):
        """rocm-smi prints 0x37c751202a10b5e (15 digits) for an id starting with 0; ROCr names that GPU
        GPU-037c751202a10b5e, and the unpadded form matches no GPU, so the job sees none."""
        smi = os.path.join(self.dir, "short-smi")
        with open(smi, "w") as f:
            f.write('#!/bin/sh\necho "GPU[$2]\t\t: Unique ID: 0x37c751202a10b5e"\n')
        os.chmod(smi, 0o755)
        r = self.job(f"JOB_DEVICES_SMI={smi} . {DEVICES} 2" + self.REPORT, lease="42")
        self.assertIn("rc=0 ROCR=[GPU-037c751202a10b5e]", r.stdout, r.stderr)

    def test_every_unique_id_parser_pads(self):
        """Each MI210 wrapper that turns rocm-smi's unique id into a ROCR_VISIBLE_DEVICES name pads it to 16 digits
        (the parse follows its `--showuniqueid` call within a few lines)."""
        root = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
        for rel in ("tools/hardware/lease-kit/job-devices.sh", "tools/hardware/lease-kit/mi210-join.sh", "tests/hardware/bench/repro/lib/run_sweep.sh"):
            with open(os.path.join(root, rel)) as f:
                parts = f.read().split("--showuniqueid")[1:]
            self.assertTrue(parts, f"{rel}: no unique-id parse")
            for part in parts:
                self.assertIn("length(s) < 16", part[:300], rel)

    def test_bad_indexes_are_refused(self):
        for arg in ("", "0,", "a", "0,,1"):
            r = self.job(f". {DEVICES} {arg}" + self.REPORT, lease="42")
            self.assertIn("rc=2 ROCR=[]", r.stdout, (arg, r.stderr))
        r = self.job(f"JOB_DEVICES_SMI=true . {DEVICES} 0" + self.REPORT, lease="42")
        self.assertIn("rc=2 ROCR=[]", r.stdout, r.stderr)


if __name__ == "__main__":
    unittest.main()
