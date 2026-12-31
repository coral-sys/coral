"""Lint controls: class TrustAssumptionItemsControls (run by tools/test_lint.py; shared harness in lint_harness.py).

The trust-catalog rules (config/lint-rules/trust-catalog*.toml) refuse a `Trust assumption` tag on an item its assumption does not list:
the tagged function must be named in that file's `Items` or `Function` column, so a comment alone cannot trust a
new function. Each control plants one tagged item into a scratch workspace that holds a copy of the real ledger
(trust/assumptions), so the assumption exists and only the item check can refuse it.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from lint_harness import WS, ledger_dir, vla_cmd


class TrustAssumptionItemsControls(unittest.TestCase):
    def _run_rule(self, rule: str, crate_dir: str, code: str, file: str = "lib.rs") -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Cargo.toml").write_text(f'[workspace]\nmembers = ["{crate_dir}"]\nresolver = "2"\n', encoding="utf-8")
            (root / crate_dir / "src").mkdir(parents=True, exist_ok=True)
            (root / crate_dir / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8")
            (root / crate_dir / "src" / "lib.rs").write_text("mod io;\n" if file == "io.rs" else code, encoding="utf-8")
            if file != "lib.rs":
                (root / crate_dir / "src" / file).write_text(code, encoding="utf-8")
            shutil.copytree(WS / ledger_dir(), root / ledger_dir())
            out = subprocess.run([*vla_cmd(), "--config", str(WS / "verus-lint.toml"),
                                  "--workspace", td, "--rule", rule], capture_output=True, text=True)
            return [ln for ln in (out.stdout + out.stderr).splitlines() if f"[{rule}]" in ln]

    def test_unlisted_assume_new_is_refused(self):
        errs = self._run_rule("trust-catalog", "engines/demo",
                              "verus! {\n/// Trust assumption `pinned-code`.\n"
                              "pub fn grab() -> Tracked<P> { Tracked::assume_new() }\n}\n")
        self.assertEqual(len(errs), 1, f"expected one refusal of the unlisted grab: {errs}")
        self.assertIn("`grab` tagged with row `pinned-code`", errs[0])
