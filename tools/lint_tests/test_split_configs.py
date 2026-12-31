"""Lint controls: class SplitConfigs (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import subprocess

from lint_harness import Base, tools, vla_cmd


class SplitConfigs(Base):
    """Each layer and each rule instance is defined once across the included files; a second copy is a config error
    (exit 2), never a silent override."""

    def test_layer_defined_in_two_files(self):
        first = sorted((self.t.root / "config/layers").glob("*.toml"))[0]
        self.t.write("config/layers/999-copy.toml", first.read_text())
        r = subprocess.run([tools()["STRATA"], "strata", "check", "--manifest-path", str(self.t.root / "Cargo.toml"),
                            "--config", str(self.t.root / "strata.toml")], capture_output=True, text=True)
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 2, out)
        self.assertIn("is defined twice", out)
        self.assertIn("config/layers/999-copy.toml", out)
        print(f"  [{self._testMethodName}] rejected as expected: {out.strip().splitlines()[-1]}")

    def test_rule_defined_in_two_files(self):
        self.t.write("config/lint-rules/zz-copy.toml", (self.t.root / "config/lint-rules/bytes.toml").read_text())
        r = subprocess.run([*vla_cmd(), "--config", str(self.t.root / "verus-lint.toml"),
                            "--workspace", str(self.t.root)], capture_output=True, text=True)
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 2, out)
        self.assertIn("rule instance `bytes` is defined twice", out)
        self.assertIn("zz-copy.toml", out)
        print(f"  [{self._testMethodName}] rejected as expected: {out.strip().splitlines()[-1]}")

    def test_planted_control_defined_twice(self):
        # A control's expected site lives only in its own file; a second copy in the main config is refused.
        first = sorted((self.t.root / "config/planted-faults").glob("*.toml"))[0]
        self.t.append(".verus-mutants.toml", "\n" + first.read_text())
        r = self.t.planted_sites()
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0, out)
        self.assertIn(f"control {first.stem} is defined twice", out)
        self.assertIn(f"config/planted-faults/{first.name}", out)
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_planted_control_file_named_after_another_id(self):
        first = sorted((self.t.root / "config/planted-faults").glob("*.toml"))[0]
        self.t.write("config/planted-faults/PF-misnamed.mut-copy.toml", first.read_text())
        r = self.t.planted_sites()
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0, out)
        self.assertIn(f"so it must be named {first.stem}.toml", out)
        print(f"  [{self._testMethodName}] rejected as expected")
