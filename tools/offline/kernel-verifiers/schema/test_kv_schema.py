#!/usr/bin/env python3
"""Negative controls for kv_schema.py: each test plants one defect and checks it is refused for the intended reason;
the checked-in tree and a well-formed certificate pass. Run: python3 tools/offline/kernel-verifiers/schema/test_kv_schema.py
[Class[.test_name] ...]

Layout: this file is the runner and holds no test. Each control class is in a file kv_schema_tests/test_<name>.py,
found by glob (no list to edit), which also runs alone (`python3 kv_schema_tests/test_<name>.py`). The shared fixtures
are in kv_schema_tests/kv_schema_harness.py; a control file imports nothing from another one. layout_problems() in the
harness enforces this on every run.
"""
# The tree data the controls read (tools/bar.sh's py-tests runs this suite when the diff touches one: a changed
# pinned manifest can ask for new certs): the plugins' build manifests (adopted pins),
# this directory tree (certs, contracts.json, the clean receipts under evidence/), the trust assumptions and the receipt table.
# bar-reads: coral/tools/offline/kernel-verifiers coral/std/kernels coral/trust/README.md coral/trust/assumptions coral/tools/offline/kernel-verifiers/evidence/counts/cpu-ref-1.md coral/tools/offline/kernel-verifiers/evidence/counts/h100.md coral/tools/offline/kernel-verifiers/evidence/counts/mi210.md
# bar-reads: coral/std/kernels/receipts/receipt_keys.d

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "kv_schema_tests"))
import kv_schema_harness  # noqa: E402


def load_controls() -> None:
    """Import every control file and put its test classes in this module, so `Class[.test_name]` arguments and
    unittest's loader find them here."""
    problems = kv_schema_harness.layout_problems(Path(__file__).resolve())
    if problems:
        sys.exit("test_kv_schema: the suite's layout is broken:\n  " + "\n  ".join(problems))
    for path in kv_schema_harness.control_files():
        name = f"kv_schema_{path.stem}"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        for k, v in vars(mod).items():
            if isinstance(v, type) and issubclass(v, unittest.TestCase) and v.__module__ == name:
                globals()[k] = v


load_controls()

if __name__ == "__main__":
    unittest.main(verbosity=2)
