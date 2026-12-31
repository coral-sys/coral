#!/usr/bin/env python3
"""The programs that build Coral's kernel objects, without the network and without a compiler: what they refuse, and how a compiler is run in its image.

Run: python3 -m unittest coral/tests/hardware/bench/repro/lib/test_builders.py
"""
# bar-reads: coral/tests/hardware/bench/repro
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
import build_h100_files  # noqa: E402
import build_kernels  # noqa: E402
import toolchains  # noqa: E402

DIGEST = "sha256:" + "ab" * 32


class Builders(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def write(self, path, text):
        path = os.path.join(self.tmp, path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        return path

    def in_image(self, *words):
        """What proot is given; the program that stands in for it says so."""
        self.write("images/%s/config.json" % DIGEST[7:19], json.dumps({"config": {"Env": ["PATH=/cuda/bin:/bin", "HOME=/root"]}}))
        os.chmod(self.write("images/proot", '#!/bin/bash\nprintf "%s\\n" "$@"; echo "PATH=$PATH HOME=$HOME CI=${CI:-}"; exit 7\n'), 0o755)
        return subprocess.run([sys.executable, "-I", LIB + "/run_in_image.py", self.tmp + "/images", *words], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env=dict(os.environ, CI="1"))

    def test_a_compiler_in_its_image(self):
        r = self.in_image("run", "--rm", "--network", "none", "-u", "1:1", "-v", "/a b:/p:ro", "-w", "/p/x", "-e", "HOME=/tmp", "--entrypoint", "nvcc", "nvidia/cuda@" + DIGEST, "-O3", "k.cu")
        said = r.stdout.splitlines()
        self.assertEqual(r.returncode, 7, "the compiler's own exit code")
        self.assertEqual(said[said.index("/a b:/p") - 1:-1], ["-b", "/a b:/p", "-w", "/p/x", "/usr/bin/env", "nvcc", "-O3", "k.cu"])
        self.assertEqual(said[-1], "PATH=/cuda/bin:/bin HOME=/tmp CI=", "the image's environment, and nothing of this machine's")

    def test_the_files_of_nvcc_have_the_name_that_docker_gives_them(self):
        r = self.in_image("run", "--entrypoint", "nvcc", "nvidia/cuda@" + DIGEST, "--dryrun", "/tmp/tmpxft_0001f2ab_00000000-7_k.ii")
        self.assertEqual(r.returncode, 7)
        self.assertIn("\n/tmp/tmpxft_00000001_00000000-7_k.ii\n", r.stdout)
        self.assertNotIn("0001f2ab", r.stdout)

    def test_what_is_not_known_of_docker(self):
        for words, name in ((("run", "--gpus", "all", "nvidia/cuda@" + DIGEST), "no option --gpus"), (("pull", "x"), "only `run`"), (("run", "x@sha256:" + "cd" * 32), "not in ")):
            r = self.in_image(*words)
            self.assertEqual(r.returncode, 1)
            self.assertIn(name, r.stdout)

    def test_a_file_with_another_sum(self):
        source = self.write("file", "words")
        with self.assertRaisesRegex(SystemExit, "is not the pinned file"):
            toolchains.fetch("file://" + source, "0" * 64, self.tmp + "/got")
        self.assertFalse(os.path.exists(self.tmp + "/got"))
        toolchains.fetch("file://" + source, hashlib.sha256(b"words").hexdigest(), self.tmp + "/got")
        self.assertTrue(os.path.exists(self.tmp + "/got"))

    def test_a_tuner_without_its_compiler(self):
        """It says what lacks; `ls`, which finds nothing, does not end the program before."""
        os.makedirs(self.tmp + "/compilers")
        r = subprocess.run(["bash", LIB + "/build_tuners.sh", LIB + "/../../../../..", self.tmp], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("REFUSED: no hipcc of ROCm 7.1", r.stdout)

    def test_the_plugin_for_nccl_is_made_once(self):
        """The right one is kept, without its compiler; one that lacks or is another is made again."""
        right, made = b"the plugin", self.tmp + "/made"
        self.write("src" + build_h100_files.TAKES, "impl ReviewedTuner for CoralTuner {\n    const SHA256: [u8; 32] = [\n        %s\n    ];\n}\nunsafe impl ReviewedTuner for SumsTuner {\n    const SHA256: [u8; 32] = [\n        %s,\n    ];\n}\n"
                   % (", ".join(["0x00"] * 32), ", ".join("0x%02x" % b for b in hashlib.sha256(right).digest())))
        self.write("src" + build_h100_files.TUNER, 'echo made >> %s; printf "the plugin" > "$1/coral_tuner.so"\n' % made)
        os.makedirs(self.tmp + "/lib")
        for there, times in ((None, 1), (None, 1), ("another", 2)):
            if there:
                self.write("lib/coral_tuner.so", there)
            build_h100_files.tuner(self.tmp + "/lib", self.tmp + "/src", self.tmp + "/no-compilers")
            with open(made) as f:
                self.assertEqual(len(f.readlines()), times, there)
            with open(self.tmp + "/lib/coral_tuner.so", "rb") as f:
                self.assertEqual(f.read(), right)

    def test_the_sum_of_the_plugin_for_nccl_is_the_one_its_build_makes(self):
        root = os.path.abspath(LIB + "/../../../../..")
        with open(root + build_h100_files.TUNER) as f:
            self.assertIn('echo "%s ' % build_h100_files.tuner_sum(root), f.read())

    def test_only_what_git_has_is_built(self):
        """A build has the name of a commit, so a changed file is refused and named, and a folder without git too."""
        repro = self.tmp + "/repo/coral/tests/hardware/bench/repro"
        shutil.copytree(os.path.dirname(LIB), repro)

        def build():
            return subprocess.run(["bash", repro + "/lib/build_coral.sh", "mi210-llama31-8b", self.tmp + "/work"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  env=dict(os.environ, GIT_CEILING_DIRECTORIES=self.tmp))

        r = build()
        self.assertEqual(r.returncode, 1)
        self.assertIn("is no git checkout", r.stdout)
        for words in (("init", "-q"), ("add", "-A"), ("-c", "user.name=x", "-c", "user.email=x@x", "commit", "-q", "-m", "one")):
            subprocess.run(["git", "-C", self.tmp + "/repo", *words], check=True)
        self.write("repo/coral/tests/hardware/bench/repro/README.md", "changed")
        r = build()
        self.assertEqual(r.returncode, 1)
        self.assertRegex(r.stdout, "REFUSED: changed files that HEAD does not have.*\n.*README.md")
        self.assertFalse(os.path.exists(self.tmp + "/work"))

    def test_the_recipes_of_an_object(self):
        """An entry without a recipe is another one's object under a second name; an entry's recipe without a manifest gives nothing."""
        for name, sha in (("one", "1" * 64), ("same", "1" * 64), ("two", "2" * 64)):
            self.write("k/deep/manifests/%s.manifest" % name, "entry %s\ncode-sha256 %s\nprovenance compiler nvcc 13\n" % (name, sha))
        for name in ("one", "two", "bare"):
            self.write("k/deep/specs/%s.json" % name, "{}")
        found = build_kernels.recipes_of(self.tmp + "/k")
        self.assertEqual({sha: [r[1] for r in rs] for sha, rs in found.items()}, {"1" * 64: ["one"], "2" * 64: ["two"]})


if __name__ == "__main__":
    unittest.main()
