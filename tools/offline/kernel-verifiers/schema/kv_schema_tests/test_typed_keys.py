"""kv_schema.py controls: class TypedKeys (schema/test_kv_schema.py runs every control file; this one also runs alone).
The typed receipt key (`coral_receipt_key::ReceiptKey`, every deployed key) read by kv_clean.py: a real
deployed line parses as a typed row and is backed by its sealed records in std/kernels/receipts/receipts.d; the
whole real tree passes `check --production`. Controls: a typed key with a field dropped, of the wrong type, not
canonical, or naming another entry is refused with its line named."""

from __future__ import annotations

import contextlib
import io
import json
import unittest

from kv_schema_harness import kv

import kv_clean


def real_typed_line() -> str:
    """The first deployed line of the real tree (every one is typed)."""
    for f in sorted(kv_clean.keys_path(kv.ROOT).glob("*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                return line
    raise AssertionError("the real tree deploys no key")


def with_key(line: str, edit) -> str:
    """Line `line` with its key re-encoded after `edit(key)` (canonical unless `edit` returns raw bytes)."""
    target, entry, hx = line.split()
    key = json.loads(bytes.fromhex(hx))
    out = edit(key)
    b = out if isinstance(out, bytes) else kv.canonical(key)
    return f"{target} {entry} {b.hex()}"


class TypedKeys(unittest.TestCase):
    def test_a_real_deployed_typed_line_parses_and_is_backed(self):
        row = kv_clean.parse_line(7, real_typed_line())
        self.assertTrue(row.typed)
        self.assertEqual(row.group, "")
        backing = kv_clean.clean_backing([row], kv.ROOT)
        self.assertIn(row.key_sha256, backing, "its sealed record in receipts.d embeds the key byte for byte")
        self.assertEqual(backing[row.key_sha256][1], [], "every obligation and arm passes")

    def test_the_real_tree_passes_check_production(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = kv.main(["check", "--production"])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("0 problem(s)", out.getvalue())

    def test_negative_control_malformed_typed_keys_are_refused_with_their_line(self):
        line = real_typed_line()
        cases = {
            "a field dropped": (lambda k: k.pop("symbol"), "line 9"),
            "a digest of the wrong type": (lambda k: k.__setitem__("code_sha256", 7), "code_sha256"),
            "no case": (lambda k: k.__setitem__("cases", []), "cases"),
            "another entry": (lambda k: k.__setitem__("entry", "other_entry"), "names entry"),
            "not canonical": (lambda k: json.dumps(k, indent=1).encode(), "canonical"),
        }
        for what, (edit, why) in cases.items():
            with self.subTest(what):
                with self.assertRaises(ValueError) as e:
                    kv_clean.parse_line(9, with_key(line, edit))
                self.assertIn("line 9", str(e.exception))
                self.assertIn(why, str(e.exception))
        print("  [TypedKeys] malformed typed keys refused by name")


if __name__ == "__main__":
    unittest.main()
