"""kv_schema.py controls: class GridRules (schema/test_kv_schema.py runs every control file; this one also runs alone).
A key line whose launch_config.grid_rule boot's grid grammar cannot read (boot drops it as malformed, so its row has
no key at boot) is refused by `check`, `record` and `receipt-table`, naming the line and the atom; the grammar's
verdicts are the fixture list grid_rules.txt; and
every key line of the checked-in tree, and the canary's, passes."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import CLEAN_KEY_LINE, KV_TESTS, kv

import kv_clean

# The fixture list (ok / bad with the named atom).
FIXTURE = KV_TESTS / "grid_rules.txt"


def fixture() -> list[tuple[bool, str, str]]:
    out = []
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        w = line.split("\t")
        out.append((True, "", w[1]) if w[0] == "ok" else (False, w[1], w[2]))
    return out


def with_grid(line: str, rule: str) -> str:
    target, entry, hx = line.split()
    key = json.loads(bytes.fromhex(hx))
    key["launch_config"]["grid_rule"] = rule
    return f"{target} {entry} {kv.canonical(key).hex()}"


class GridRules(unittest.TestCase):
    def test_the_fixture_verdicts_and_named_atoms(self):
        cases = fixture()
        self.assertGreater(sum(ok for ok, _, _ in cases), 5)
        self.assertGreater(sum(not ok for ok, _, _ in cases), 5)
        for ok, atom, rule in cases:
            why = kv.grid_rule_why(rule)
            if ok:
                self.assertIsNone(why, rule)
            else:
                self.assertIsNotNone(why, f"{rule} must be refused")
                self.assertIn(atom, why.split("grammar:", 1)[1], rule)

    def test_the_canary_key_line_reads(self):
        self.assertEqual(kv.grid_rule_errors(kv_clean.parse_line(1, CLEAN_KEY_LINE).key), [])

    def test_negative_control_an_attr_word_in_the_grid_is_refused_by_check_and_receipt_table(self):
        t = Path(tempfile.mkdtemp(prefix="kv-grid."))
        self.addCleanup(shutil.rmtree, t)
        keys = t / "receipt_keys.txt"
        keys.write_text(with_grid(CLEAN_KEY_LINE, "[ceil(rows * K, 4096), 1, 1]") + "\n", encoding="utf-8")
        entry = CLEAN_KEY_LINE.split()[1]
        with self.assertRaises(ValueError) as e:
            kv_clean.clean_rows(keys)
        self.assertIn(entry, str(e.exception))
        self.assertIn("names `K`", str(e.exception))
        for cmd in ("check", "receipt-table"):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    rc = kv.main([cmd, "--deployed", str(keys), "--root", str(t)])
                except ValueError as x:
                    rc, err = 1, io.StringIO(str(x))
            self.assertNotEqual(rc, 0, cmd)
            self.assertIn("names `K`", out.getvalue() + err.getvalue(), cmd)

    def test_every_checked_in_key_line_reads(self):
        # Every checked-in key line (typed keys) and the canary's (CLEAN_KEY_LINE, a seven-field key) reads through the
        # deployed-line reader (parse_line: the key, then for a seven-field key the grid grammar); the canary with a grid
        # rule the grammar refuses is refused by the same reader.
        rows = kv_clean.clean_rows(kv_clean.keys_path(kv.ROOT)) + [kv_clean.parse_line(1, CLEAN_KEY_LINE)]
        self.assertGreater(len(rows), 0)
        self.assertEqual([(r.entry, kv.grid_rule_errors(r.key)) for r in rows if kv.grid_rule_errors(r.key)], [])
        with self.assertRaises(ValueError) as e:
            kv_clean.parse_line(1, with_grid(CLEAN_KEY_LINE, "[ceil(rows * K, 4096), 1, 1]"))
        self.assertIn("names `K`", str(e.exception))


if __name__ == "__main__":
    unittest.main()
