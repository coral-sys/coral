"""kv_schema.py controls: class PackageReceipts (schema/test_kv_schema.py runs every control file; this one also runs
alone). Boot step 3's offline side: the deployed rows' key digest (kv-export's key_sha256), the receipt check against
it, the compiled receipt table a server's boot reads (`kv_schema.py receipt-table`) and the enforced-coverage check. Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import (
    CLEAN_KEY_LINE, HERE, KID, REPORT, ROOT, GateCase, kv,
)

# The two golden statements (the boot crate built the same two from their fields): a plain row, and a group row with
# two members.
GOLDEN = Path(__file__).resolve().parent / "statement.golden"
GOLDEN_PLAIN_SHA256 = "40d78ba81deef7c283daf460ecf3f4bb1d0ed24c891fe6ae0b984cfc6a98f6a2"
GOLDEN_GROUP_SHA256 = "48a646f90bcf696fa03242247cced6cd5cce7e4b23243dcc5aae7cb4db6f48e8"
class PackageReceipts(GateCase):
    """Each control plants one defect; the golden statements and an all-pass row give exactly the expected line."""

    def marked(self, key: dict) -> kv.Manifest:
        """The gate's one-row manifest (GateCase.manifest), its row carrying kv-export's key digest."""
        m = self.manifest(key)
        m.kernels[KID].row["deployed"]["key_sha256"] = kv.sha256_of(key)
        return m

    def table(self, m: kv.Manifest, recs: dict[str, dict]) -> tuple[list[tuple[str, str, str, str]], list[str]]:
        """receipt_table over a tree holding receipts `recs` (kernel id: receipt)."""
        with tempfile.TemporaryDirectory() as t:
            for kid, r in recs.items():
                p = kv.receipt_path(Path(t), kid)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(r))
            return kv.receipt_table(m, Path(t))

    def test_the_golden_statements(self):
        plain = kv.receipt_statement("1" * 64, "2" * 64, "cuda:sm_90:32", "3" * 64, "4" * 64)
        self.assertEqual(GOLDEN.read_bytes(), plain, "statement.golden is golden vector (a)'s bytes")
        self.assertEqual(hashlib.sha256(plain).hexdigest(), GOLDEN_PLAIN_SHA256)
        group = kv.receipt_statement("5" * 64, "0" * 64, "cuda:sm_90:32", "8" * 64, "9" * 64,
                                     members=("6" * 64, "7" * 64))
        self.assertEqual(hashlib.sha256(group).hexdigest(), GOLDEN_GROUP_SHA256)
        # Must differ: a member row's statement (rho_ok not_applicable, member-of) is not the plain row's.
        member = kv.receipt_statement("1" * 64, "2" * 64, "cuda:sm_90:32", "3" * 64, "4" * 64, member_of="5" * 64)
        self.assertNotEqual(hashlib.sha256(member).hexdigest(), GOLDEN_PLAIN_SHA256)
        self.assertIn(b"obligation rho_ok not_applicable\nmember-of " + b"5" * 64 + b"\n", member)

    def test_zero_entries_give_the_boot_sides_file(self):
        """The table with no entry is, byte for byte, the form a server's boot commits (sha256 c5c0e003..., the header naming
        the generator)."""
        empty = kv.receipt_table_module([], [])
        self.assertEqual(hashlib.sha256(empty.encode()).hexdigest(),
                         "c5c0e00362b36d6b541ac6212f11a543121827480814ee493dd3cfa5a16eb4cb")
        self.assertTrue(empty.endswith("#[rustfmt::skip]\npub const RECEIPTS: &[([u8; 32], [u8; 32], [u8; 32], [u8; 32])] "
                                       "= &[\n];\n"))
        one = kv.receipt_table_module([("1" * 64, "2" * 64, "3" * 64, "4" * 64)], [])
        self.assertIn("= &[\n    ([0x11, 0x11,", one)
        self.assertEqual(one.count("\n    (["), 1, "one entry, one line")

    def test_the_subcommand_needs_its_deployed_rows(self):
        p = subprocess.run([sys.executable, str(HERE / "kv_schema.py"), "receipt-table"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stderr)
        keys = ROOT.parent.parent.parent / "std" / "kernels" / "receipts" / "receipt_keys.d"
        p = subprocess.run([sys.executable, str(HERE / "kv_schema.py"), "receipt-table", "--deployed", str(keys)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        entries = p.stdout.count("\n    ([0x")
        self.assertGreater(entries, 0)
        self.assertLessEqual(entries, sum(len(f.read_text().splitlines()) for f in keys.glob("*.txt")))

    def test_every_deployed_key_is_of_the_current_tree(self):
        """Each `receipt_keys.d` line keys a build the tree still ships: its key names the line's target and entry,
        and a manifest of that entry under std/kernels or std/models (a model's live kernels, e.g. q_mtp_in) carries the
        key's code digest. A key carried over from a build the tree no longer has (a retired pick, a rebuilt code
        object) fails here, by name. The positive case: the canary's line (CLEAN_KEY_LINE) keyed to its entry's shipped manifest digest is kept, and the
        same line with another code digest is named."""
        coral = ROOT.parent.parent.parent
        manifests: dict[str, list[str]] = {}
        for root in ("kernels", "models"):
            for m in (coral / "std" / root).rglob("*.manifest"):
                manifests.setdefault(m.name[:-len(".manifest")], []).append(m.read_text(encoding="utf-8"))

        def stale_of(lines) -> list[str]:
            stale = []
            for target, entry, key_hex in lines:
                key = json.loads(bytes.fromhex(key_hex))
                self.assertEqual((key["target"], key["entry"]), (target, entry), f"{target} {entry}: the key's own row")
                if not any(key["code_sha256"] in m for m in manifests.get(entry, [])):
                    stale.append(f"{target} {entry}")
            return stale

        keys_dir = coral / "std" / "kernels" / "receipts" / "receipt_keys.d"
        lines = [ln.split() for f in sorted(keys_dir.glob("*.txt"))
                 for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        self.assertEqual(stale_of(lines), [], "keys of builds the tree no longer ships")
        target, entry, key_hex = CLEAN_KEY_LINE.split()
        pin = next(w.split()[1] for m in manifests[entry] for w in m.splitlines() if w.startswith("code-sha256 "))

        def rekeyed(code: str) -> list[str]:
            key = json.loads(bytes.fromhex(key_hex)) | {"code_sha256": code}
            return [target, entry, kv.canonical(key).hex()]

        self.assertEqual(stale_of([rekeyed(pin)]), [], f"a key of a build the tree ships ({entry}) is kept")
        self.assertEqual(stale_of([rekeyed("cd" * 32)]), [f"{target} {entry}"], "a key of a retired build is named")
        print(f"  [keys] {len(lines)} deployed keys, each of a build the tree ships; planted {entry} kept, moved named")

if __name__ == "__main__":
    unittest.main(verbosity=2)
