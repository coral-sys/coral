"""Lint controls: class TcbAndHardwareControls (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from lint_harness import WS, vla_cmd


class TcbAndHardwareControls(unittest.TestCase):
    def _run_rule(self, rule: str, crate_dir: str, code: str) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Cargo.toml").write_text(f'[workspace]\nmembers = ["{crate_dir}"]\nresolver = "2"\n', encoding="utf-8")
            (root / crate_dir / "src").mkdir(parents=True, exist_ok=True)
            (root / crate_dir / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8")
            (root / crate_dir / "src" / "lib.rs").write_text(code, encoding="utf-8")
            out = subprocess.run([*vla_cmd(), "--config", str(WS / "verus-lint.toml"),
                                  "--workspace", td, "--rule", rule], capture_output=True, text=True)
            return [ln for ln in (out.stdout + out.stderr).splitlines() if f"[{rule}]" in ln]

    def test_tcb_ptr_arg_deref_allow_is_refused(self):
        errs = self._run_rule("no-ptr-arg-deref-allow", "support/sha256/demo",
                              "#[allow(clippy::not_unsafe_ptr_arg_deref)]\npub fn f(_p: *const u8) {}\n")
        self.assertTrue(errs, "expected no-ptr-arg-deref-allow to reject #[allow(clippy::not_unsafe_ptr_arg_deref)]")

    def test_the_binding_of_a_tpus_library_allows_no_ptr_arg_deref(self):
        errs = self._run_rule("no-ptr-arg-deref-allow", "std/drivers/pjrt",
                              "#[allow(clippy::not_unsafe_ptr_arg_deref)]\npub fn f(_p: *const u8) {}\n")
        self.assertTrue(errs, "expected no-ptr-arg-deref-allow to reject the allow in std/drivers/pjrt")

    def test_tests_hardware_tcb_markers_is_refused(self):
        errs = self._run_rule("tcb-markers", "tests/hardware/demo",
                              "verus! {\nproof fn p() { assume(false); }\n}\n")
        self.assertTrue(errs, "expected tcb-markers to reject assume() in tests/hardware/")

    def test_facade_tcb_markers_is_refused(self):
        errs = self._run_rule("tcb-markers", "support/sha256",
                              "verus! {\nproof fn p() { assume(false); }\n}\n")
        self.assertTrue(errs, "expected tcb-markers to reject assume() in the coral-tcb facade (tcb/src)")

    def test_facade_untagged_assume_new_is_refused(self):
        errs = self._run_rule("trust-catalog", "support/sha256",
                              "verus! {\npub fn f() { let t = Tracked::assume_new(); }\n}\n")
        self.assertTrue(errs, "expected trust-catalog to reject an untagged Tracked::assume_new() in the coral-tcb facade")

    def test_facade_external_body_is_refused(self):
        errs = self._run_rule("tcb-external-body", "support/sha256",
                              "verus! {\n#[verifier::external_body]\npub fn f() {}\n}\n")
        self.assertTrue(errs, "expected tcb-external-body to reject external_body in the coral-tcb facade (tcb/src)")

    def _run_files(self, rule: str, crate_dir: str, files: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Cargo.toml").write_text(f'[workspace]\nmembers = ["{crate_dir}"]\nresolver = "2"\n', encoding="utf-8")
            (root / crate_dir).mkdir(parents=True, exist_ok=True)
            (root / crate_dir / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8")
            for rel, code in files.items():
                (root / crate_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / crate_dir / rel).write_text(code, encoding="utf-8")
            out = subprocess.run([*vla_cmd(), "--config", str(WS / "verus-lint.toml"),
                                  "--workspace", td, "--rule", rule], capture_output=True, text=True)
            return [ln for ln in (out.stdout + out.stderr).splitlines() if f"[{rule}]" in ln]

    def test_simt_external_body_only_in_the_raw_calls(self):
        """Assumption simt-vendor-calls: the SIMT backend's trusted calls stand in backend/vendor/raw.rs and its parts; `external_body` in
        any other file of the crate (the calls' records, the backend, the device calls, the root) is refused, and theirs is accepted."""
        body = "verus! {\n#[verifier::external_body]\nfn raw() {}\n}\n"
        files = {
            "src/lib.rs": "pub mod backend;\npub mod device;\n" + body,
            "src/backend.rs": "pub mod vendor;\n" + body,
            "src/device.rs": body,
            "src/backend/vendor.rs": "mod raw;\n" + body,
            "src/backend/vendor/raw.rs": "mod launch;\n" + body,
            "src/backend/vendor/raw/launch.rs": body,
        }
        errs = self._run_files("tcb-external-body", "std/backends/gpu", files)
        for rel in ("src/lib.rs", "src/backend.rs", "src/backend/vendor.rs", "src/device.rs"):
            self.assertTrue(any(f"std/backends/gpu/{rel}" in e for e in errs), f"expected a refusal in {rel}: {errs}")
        self.assertFalse(any("vendor/raw" in e for e in errs), f"the raw calls are the row's files: {errs}")
