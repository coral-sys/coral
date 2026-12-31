"""kv_schema.py controls: class RealCleanTree (schema/test_kv_schema.py runs every control file; this one also runs
alone). Shared helpers: kv_schema_harness.py.

The receipt-table check, `kv_schema.py check --production`, over the checked-in tree reports no
problem: every sealed clean receipt under evidence/clean/ backs a row of the key table
(std/kernels/receipts/receipt_keys.d) at that row's own path, every row is backed by a passing receipt, and the
receipt table and the kernel-evidence counts are regenerated.
Negative controls, each planted in a copy of the tree's receipts: a sealed receipt whose key names an entry no row has
(refused by its path); a receipt edited without re-sealing (refused as not sealed, and its row as unbacked); a receipt
re-sealed with a failing verdict (its row refused as not backed); a receipt re-sealed with a passing verdict but other
bytes (the receipt table it regenerates differs from the planted tree's); a receipt backing no line whose (target, entry) is
not in the deployed receipt-key census (refused; one that is, is kept and counted stale). Class DeployedPairs: the
census from its three inputs, with its controls."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import ROOT, kv, planted_clean_tree

import kv_clean

KEYS = kv_clean.keys_path(ROOT)


class RealCleanTree(unittest.TestCase):
    def test_real_tree_checks_with_no_problem(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = kv.main(["check", "--production", "--root", str(ROOT), "--deployed", str(KEYS)])
        text = out.getvalue()
        problems = [ln for ln in text.splitlines() if not ln.startswith("kv_schema")]
        self.assertEqual((rc, problems), (0, []),
                         "kv_schema.py check reports problems on the checked-in tree; a receipt backing no key row is "
                         "deleted (its row was pruned) or re-recorded, the generated files regenerated:\n" + text)
        self.assertIn("kv_schema: 0 problem(s)", text)

    def test_a_planted_orphan_receipt_is_refused(self):  # negative control
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows, _ = planted_clean_tree(root)
            # The planted receipt backs its planted row: the accept half of the control.
            self.assertEqual(kv_clean.clean_check(rows, root, False), [])
            path = kv_clean.clean_receipt_path(root, rows[0])
            r = json.loads(path.read_text(encoding="utf-8"))
            r["key"]["entry"] = r["entry"] = "cpu_orphan_entry"
            (path.parent / "cpu_orphan_entry.litmus").write_text(json.dumps(kv.seal_receipt(r)), encoding="utf-8")
            errs = kv_clean.clean_check(rows, root, False)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn(f"{path.parent.name}/cpu_orphan_entry.litmus: backs no deployed line", errs[0])

    def test_a_stale_receipt_is_kept_not_refused(self):  # the accept half of the stale control below
        rows = kv_clean.clean_rows(KEYS)
        pairs = kv_clean.stale_pairs(ROOT)
        real = next(p for p in sorted((ROOT / "evidence" / "clean" / "cuda-sm_90-32").glob("*.litmus"))
                    if ("cuda:sm_90:32", json.loads(p.read_text(encoding="utf-8"))["entry"]) in pairs)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dst = root / "evidence" / "clean" / "cuda-sm_90-32"
            dst.mkdir(parents=True)
            shutil.copy(real, dst / real.name)
            self.assertEqual(kv_clean.clean_check(rows, root, False), [])
            self.assertEqual(kv_clean.stale_receipts(rows, root), {"cuda:sm_90:32": 1})

    def test_a_receipt_whose_entry_is_neither_unkeyed_nor_pending_is_refused(self):  # negative control
        rows = kv_clean.clean_rows(KEYS)
        real = sorted((ROOT / "evidence" / "clean" / "cuda-sm_90-32").glob("*.litmus"))[0]
        r = json.loads(real.read_text(encoding="utf-8"))
        r["key"]["entry"] = r["entry"] = "h100_orphan_entry"  # no census row, no pending key names it
        self.assertNotIn(("cuda:sm_90:32", "h100_orphan_entry"), kv_clean.stale_pairs(ROOT))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dst = root / "evidence" / "clean" / "cuda-sm_90-32"
            dst.mkdir(parents=True)
            (dst / "h100_orphan_entry.litmus").write_text(json.dumps(kv.seal_receipt(r)), encoding="utf-8")
            errs = kv_clean.clean_check(rows, root, False)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("evidence/clean/cuda-sm_90-32/h100_orphan_entry.litmus: backs no deployed line", errs[0])

    def tampered(self, edit) -> tuple[kv_clean.CleanRow, list[str], str, str]:
        """Plant a deployed line and its sealed receipt (planted_clean_tree: the canary's line, a seven-field key), apply `edit` to the receipt and return the row, the
        production check's findings, the receipt table the edited tree regenerates and the one the untouched planted
        tree regenerates."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows, _ = planted_clean_tree(root)
            untouched = kv.receipt_table_module(*kv_clean.receipt_table_clean(rows, root))
            row = rows[0]
            path = kv_clean.clean_receipt_path(root, row)
            path.write_text(json.dumps(edit(json.loads(path.read_text(encoding="utf-8")))), encoding="utf-8")
            table = kv.receipt_table_module(*kv_clean.receipt_table_clean(rows, root))
            return row, kv_clean.clean_check(rows, root, True), table, untouched

    def test_an_untouched_copy_regenerates_its_table(self):  # the accept half of the controls below
        # The planted tree, untouched, checks clean, keys its row in the table it regenerates, and regenerates that
        # table again.
        row, errs, table, untouched = self.tampered(lambda r: r)
        self.assertEqual(errs, [])
        self.assertEqual(table, untouched)
        self.assertIn(", ".join(f"0x{b:02x}" for b in bytes.fromhex(row.key_sha256)[:4]), table)

    def test_a_receipt_edited_without_resealing_is_refused(self):  # negative control
        row, errs, _, _ = self.tampered(lambda r: r | {"report_sha256": "ee" * 32})
        self.assertTrue(any("edited without re-sealing" in e for e in errs), errs)
        self.assertTrue(any(e.startswith(f"{row.target} {row.entry}: ") for e in errs), errs)

    def test_a_resealed_failing_verdict_is_refused(self):  # negative control
        def fail(r):
            r["obligations"]["rho_ok"]["status"] = "fail"
            return kv.seal_receipt(r)
        row, errs, _, _ = self.tampered(fail)
        self.assertTrue(any(e.startswith(f"{row.target} {row.entry}: not backed") for e in errs), errs)

    def test_a_resealed_receipt_with_other_bytes_makes_the_table_stale(self):  # negative control
        row, errs, table, untouched = self.tampered(lambda r: kv.seal_receipt(r | {"log_sha256": "ab" * 32}))
        self.assertEqual(errs, [])  # still a passing receipt of its row
        self.assertNotEqual(table, untouched)


class DeployedPairs(unittest.TestCase):
    """kv_clean.deployed_pairs: the deployed receipt-key census from source data alone (boot's key rows, the CPU
    device's manifests, the refused deployments' keys). Controls: a malformed key line is refused; a census input missing from both
    workspaces is refused, never read as no pair."""

    KEYS = ["# header", "hip:gfx90a:64 embed_gather_bf16 7b7d", "hip:gfx90a:64 head_rows_bf16 7b7d"]

    def test_the_union_of_the_inputs(self):
        got = kv_clean.deployed_pairs(self.KEYS, ["cpu_gemm.manifest", "README.md"], "# h\ncuda:sm_90:32 p\n")
        self.assertEqual(got, {("hip:gfx90a:64", "embed_gather_bf16"), ("hip:gfx90a:64", "head_rows_bf16"),
                               ("cpu:ref:1", "cpu_gemm"), ("cuda:sm_90:32", "p")})

    def test_a_malformed_key_line_is_refused(self):  # negative control
        with self.assertRaisesRegex(ValueError, "not `<target> <entry> <hex>`"):
            kv_clean.deployed_pairs(["hip:gfx90a:64 e"], [], "")

    def test_a_missing_input_is_refused(self):  # negative control
        with self.assertRaises(FileNotFoundError):
            kv_clean._workspace_path(ROOT, Path("std/kernels/receipts/no_such_census.txt"))

    def test_the_real_tree_has_every_kind(self):  # non-vacuity: key rows, CPU rows and pending keys each contribute
        targets = {t for t, _ in kv_clean.stale_pairs(ROOT)}
        self.assertTrue({"hip:gfx90a:64", "cpu:ref:1", "cuda:sm_90:32"} <= targets, targets)


if __name__ == "__main__":
    unittest.main(verbosity=2)
