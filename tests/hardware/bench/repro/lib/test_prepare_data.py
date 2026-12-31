#!/usr/bin/env python3
"""CPU test of prepare_data.sh: what it refuses, by name, with small files in the public ones' places. No network. That it builds the pinned pools is
shown by building them: the last line of prepare_data.sh is that check."""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPRO = pathlib.Path(__file__).resolve().parent.parent


class Prepare(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = pathlib.Path(d.name)
        shutil.copytree(REPRO, self.dir / "repro", ignore=shutil.ignore_patterns("__pycache__"))
        self.data = self.dir / "repro/load/data.json"

    def run_it(self, *words, **env):
        env = {"PATH": os.environ["PATH"], "DATA_DIR": str(self.dir / "data")} | env
        return subprocess.run(["bash", str(self.dir / "repro/lib/prepare_data.sh"), *words], env={k: v for k, v in env.items() if v}, capture_output=True, text=True, timeout=60)

    def change(self, f):
        d = json.loads(self.data.read_text())
        f(d)
        self.data.write_text(json.dumps(d))

    def refused(self, r, words):
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(words, r.stderr)

    def test_no_data_dir(self):
        self.refused(self.run_it("llama31", DATA_DIR=""), "MISSING: the environment names no DATA_DIR")

    def test_no_such_model(self):
        self.refused(self.run_it("llama32"), "which load?")
        self.refused(self.run_it(), "which load?")

    def test_a_pool_that_is_there_and_right_is_not_made_again(self):
        pool = self.dir / "data/pool/gemma3.jsonl"
        pool.parent.mkdir(parents=True)
        pool.write_text("a pool")
        self.change(lambda d: d.update(pool_gemma3={"{DATA_DIR}/pool/gemma3.jsonl": hashlib.sha256(b"a pool").hexdigest()}))
        r = self.run_it("gemma3")
        self.assertEqual((r.returncode, r.stdout), (0, "gemma3: the pinned pool is there\n"))

    def test_a_public_file_with_another_sum(self):
        (self.dir / "other").write_text("not the tokenizer")
        self.change(lambda d: d["addresses"].update({p: (self.dir / "other").as_uri() for p in d["tokenizer_gemma3"]}))
        self.refused(self.run_it("gemma3"), "WRONG SUM: {DATA_DIR}/tokenizers/gemma3/tokenizer.json is not the pinned file")
        self.assertFalse((self.dir / "data/pool").exists())

    def test_an_address_that_gives_nothing(self):
        self.change(lambda d: d["addresses"].update({p: (self.dir / "nothing").as_uri() for p in d["tokenizer_gemma3"]}))
        self.refused(self.run_it("gemma3"), "could not be fetched")

    def test_every_file_has_an_address_and_a_sum(self):
        d = json.loads(self.data.read_text())
        for group in [g for g in d if g.startswith("tokenizer_")] + ["trajectories"]:
            for path, total in d[group].items():
                self.assertRegex(total, "^[0-9a-f]{64}$")
                self.assertRegex(d["addresses"][path], "/resolve/[0-9a-f]{40}/")


if __name__ == "__main__":
    unittest.main()
