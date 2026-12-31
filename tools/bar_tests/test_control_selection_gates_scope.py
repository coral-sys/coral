import subprocess

from bar_harness import HERE


class ControlSelectionGatesScope:
    PART_OF = "ControlSelection"

    def test_bad_mutate_shard_is_refused(self):  # negative control
        for arg in ("0/2", "3/2", "x", "1/0"):
            with self.subTest(arg=arg):
                out = subprocess.run(["python3", str(HERE / "mutate_shard.py"), arg], input="[]", capture_output=True,
                                     text=True, timeout=60)
                self.assertEqual(out.returncode, 2, out.stdout)

    def test_bad_shard_is_refused(self):  # negative control
        for args in (("0", "2"), ("3", "2"), ("x", "2")):
            with self.subTest(args=args):
                out = subprocess.run(["bash", str(HERE / "lint_controls.sh"), "--shard", "/".join(args), "--dry-run"],
                                     cwd=self.ROOT, capture_output=True, text=True, timeout=60)
                self.assertEqual(out.returncode, 2, out.stdout)
        out = self.shard_runs(1, 2, "--changed", "/dev/null")
        self.assertEqual(out.returncode, 2, out.stdout)
        for arg in ("0/2", "3/2", "x"):
            out = subprocess.run(["python3", str(HERE / "control_shards.py"), "--shard", arg, "ci/test_disk_guard.py"],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 2, out.stdout)
