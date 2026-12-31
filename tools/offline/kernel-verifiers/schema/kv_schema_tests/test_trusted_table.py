"""kv_schema.py controls: class TrustedTable (schema/test_kv_schema.py runs every control file; this one
also runs alone). Shared helpers: kv_schema_harness.py.

The kernel-evidence counts are `summary --write`'s output over the clean deployed rows
(std/kernels/receipts/receipt_keys.d) and their sealed receipts (evidence/clean/<target>/), split by backend: one
generated file per backend (evidence/counts/<backend>.md) and, in trust/README.md's generated block, a count-free
index of those files. test_real_trusted_md_block_is_regenerated_not_edited checks the
checked-in tree. The controls run on a planted tree holding the canary's deployed
line and receipt (clean_canary.txt, as coral-clean-receipts writes them)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import CLEAN_KEY_LINE as KEY_LINE, CLEAN_RESULT, ROOT, kv, with_arms

import kv_clean

TRUSTED = ROOT.parent.parent.parent / "trust" / "README.md"
RESULT = with_arms(CLEAN_RESULT)  # every admissible arm passing: the form a receipt needs to back its row
H100 = "cuda:sm_90:32"


def block(index: str) -> str:
    """`index` inside the generated block's markers, as `summary --write` lays it out."""
    return f"{kv.TABLE_BEGIN}\n\n{index}\n{kv.TABLE_END}\n"


def h100_line(entry: str) -> str:
    """A deployed H100 line (no receipt: pending) for `entry`: the canary's key on H100 with its own code digest."""
    key = json.loads(RESULT[len(kv.RESULT_PREFIX):])["key"] | {"target": H100, "entry": entry,
                                                                "code_sha256": hashlib.sha256(entry.encode()).hexdigest()}
    return f"{H100} {entry} {kv.canonical(key).hex()}"


class TrustedTable(unittest.TestCase):
    def setUp(self) -> None:
        self.t = Path(tempfile.mkdtemp(prefix="kv-table."))
        self.addCleanup(shutil.rmtree, self.t)
        self.keys = self.t / "receipt_keys.txt"
        self.counts = self.t / kv.COUNTS_DIR

    def plant(self, keys: list[str], record: bool = True) -> str:
        """Plant `keys` as the deployed lines, the canary's receipt sealed when `record`, and write the counts files
        (`summary --write`'s): the trust/README.md block that indexes them."""
        self.keys.write_text("# planted\n" + "".join(f"{x}\n" for x in keys), encoding="utf-8")
        if record:
            done, refused = kv_clean.record_clean(kv_clean.clean_rows(self.keys), [RESULT], self.t,
                                                  log_sha256="0" * 64)
            self.assertEqual((len(done), refused), (1, []))
        kv.write_counts(self.t, self.keys)
        return block(kv.index_md(kv.backends(kv.summary(self.t, self.keys))))

    def files(self) -> dict[str, bytes]:
        """The planted counts files, byte for byte."""
        return {p.name: p.read_bytes() for p in sorted(self.counts.iterdir())} if self.counts.is_dir() else {}

    def edit(self, name: str, old: str, new: str) -> None:
        """Hand-edit counts file `name`: `old` replaced by `new` (which must occur)."""
        p = self.counts / name
        text = p.read_text(encoding="utf-8")
        self.assertIn(old, text)
        p.write_text(text.replace(old, new), encoding="utf-8")

    def errs(self, text: str) -> list[str]:
        return kv.summary_errors(text, self.t, where="README.md", keys=self.keys)

    def refused(self, text: str, needle: str) -> None:
        errs = self.errs(text)
        self.assertTrue(any(needle in e for e in errs), (needle, errs))
        print(f"  [{self._testMethodName}] refused as expected: {errs[0]}")

    def test_real_trusted_md_block_is_regenerated_not_edited(self):
        text = TRUSTED.read_text(encoding="utf-8")
        regen = "from coral/: python3 tools/offline/kernel-verifiers/schema/kv_schema.py summary --write"
        self.assertEqual(kv.write_table(text), text, f"trust/README.md's kernel-evidence index is stale or "
                                                     f"hand-edited; regenerate it {regen}")
        counts = ROOT / kv.COUNTS_DIR
        self.assertEqual({p.name: p.read_text(encoding="utf-8") for p in sorted(counts.iterdir())},
                         kv.counts_files(), f"{kv.COUNTS_DIR} is stale or hand-edited; regenerate it {regen}")
        self.assertEqual(kv.summary_errors(text), [])

    def test_a_backed_receipt_moves_its_four_obligations_from_pending_to_pass(self):
        self.plant([KEY_LINE], record=False)
        before = kv.summary(self.t, self.keys)
        self.assertEqual({k: v["pending"] for k, v in before.items()},
                         {("mi210", ob, "litmus"): 1 for ob in kv.OBLIGATIONS})
        self.plant([KEY_LINE])
        after = kv.summary(self.t, self.keys)
        self.assertEqual({k: (v["pass"], v["pending"]) for k, v in after.items()},
                         {("mi210", ob, "litmus"): (1, 0) for ob in kv.OBLIGATIONS})

    def test_a_keyed_line_without_its_receipt_makes_the_committed_counts_stale(self):
        # Planted control: the counts committed with the receipt sealed differ once the receipt is gone.
        index = self.plant([KEY_LINE])
        self.assertEqual(self.errs(index), [])
        for p in (self.t / "evidence").rglob("*.litmus"):
            p.unlink()
        self.refused(index, "evidence/counts/mi210.md says mi210 exec_ok litmus is test")

    def test_a_seal_for_one_backend_leaves_every_other_generated_file_byte_identical(self):
        # The property the split exists for: two pull requests sealing receipts for different backends regenerate
        # disjoint files, so neither conflicts with the other. On the single-table layout (every count inside
        # trust/README.md's block) the trust/README.md comparisons below fail.
        f = self.t / "README.md"
        f.write_text("# TCB\n\n" + block("stale\n") + "\nhand text\n", encoding="utf-8")

        def regen() -> tuple[bytes, dict[str, bytes]]:
            with contextlib.redirect_stdout(io.StringIO()):
                rc = kv.main(["summary", "--write", "--trusted", str(f), "--deployed", str(self.keys),
                              "--root", str(self.t)])
            self.assertEqual(rc, 0)
            return f.read_bytes(), self.files()

        self.plant([KEY_LINE, h100_line("h100_a")], record=False)
        trusted0, files0 = regen()
        self.assertEqual(sorted(files0), ["h100.md", "mi210.md"])
        # An MI210 seal: the canary's receipt recorded. Only mi210.md changes.
        self.plant([KEY_LINE, h100_line("h100_a")])
        trusted1, files1 = regen()
        self.assertEqual(trusted1, trusted0, "an MI210 seal changed the page")
        self.assertEqual(files1["h100.md"], files0["h100.md"], "an MI210 seal changed the H100 counts")
        self.assertNotEqual(files1["mi210.md"], files0["mi210.md"])
        # An H100 change: a second H100 row keyed. Only h100.md changes.
        self.plant([KEY_LINE, h100_line("h100_a"), h100_line("h100_b")], record=False)
        trusted2, files2 = regen()
        self.assertEqual(trusted2, trusted0, "an H100 change changed the page")
        self.assertEqual(files2["mi210.md"], files1["mi210.md"], "an H100 change changed the MI210 counts")
        self.assertNotEqual(files2["h100.md"], files1["h100.md"])
        self.assertEqual(self.errs(f.read_text(encoding="utf-8")), [])

    def test_summary_write_rewrites_only_the_block_and_the_counts_files(self):
        self.plant([KEY_LINE])
        want = self.files()
        (self.counts / "h100.md").write_text("a backend with no deployed row left\n", encoding="utf-8")
        (self.counts / "mi210.md").write_text("stale\n", encoding="utf-8")
        f = self.t / "README.md"
        f.write_text("# TCB\n\nhand text\n\n" + block("stale\n") + "\nmore hand text\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = kv.main(["summary", "--write", "--trusted", str(f), "--deployed", str(self.keys), "--root", str(self.t)])
        self.assertEqual(rc, 0, out.getvalue())
        index = kv.index_md(["mi210"])
        self.assertEqual(f.read_text(), "# TCB\n\nhand text\n\n" + block(index) + "\nmore hand text\n")
        self.assertEqual(self.files(), want)
        self.assertNotIn("| ", index, "the index holds no count")

    def test_summary_write_without_markers_refused(self):
        # Negative control: --write never guesses where the index goes in a file without its markers, and writes
        # nothing.
        self.plant([KEY_LINE])
        shutil.rmtree(self.counts)
        f = self.t / "README.md"
        f.write_text("# TCB\n\n")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = kv.main(["summary", "--write", "--trusted", str(f), "--deployed", str(self.keys), "--root", str(self.t)])
        self.assertEqual(rc, 1)
        self.assertIn("needs exactly one generated kernel-evidence block", err.getvalue())
        self.assertEqual(f.read_text(), "# TCB\n\n")
        self.assertFalse(self.counts.exists())

    def test_hand_edits_inside_a_counts_file_are_refused(self):
        index = self.plant([KEY_LINE])
        name = "mi210.md"
        text = (self.counts / name).read_text(encoding="utf-8")
        row = next(x for x in text.splitlines() if x.startswith("| mi210 | `rho_ok` |"))
        cells = row.split(" | ")
        cells[4] = str(int(cells[4]) + 1)
        cases = [
            (row, " | ".join(cells), "says mi210 rho_ok litmus is test"),
            ("| mi210 | `exec_ok` | litmus | test |", "| mi210 | `exec_ok` | litmus | proof |", "is proof"),
            (row + "\n", "", "no kernel-evidence row for mi210 rho_ok litmus"),
            (row + "\n", row + "\n| h100 | `frame_ok` | litmus | test | 0 | 0 | 0 | 0 |\n",
             "which no deployed row of its backend has"),
            ("# Kernel evidence: `mi210`", "# Kernel evidence", "evidence/counts/mi210.md is not the generator's output"),
        ]
        a, b = (next(x for x in text.splitlines() if x.startswith(f"| mi210 | `{ob}` |")) for ob in ("exec_ok", "frame_ok"))
        cases.append((a + "\n" + b, b + "\n" + a, "evidence/counts/mi210.md is not the generator's output"))
        for old, new, needle in cases:
            self.edit(name, old, new)
            self.refused(index, needle)
            (self.counts / name).write_text(text, encoding="utf-8")
        self.assertEqual(self.errs(index), [])

    def test_a_missing_extra_or_stale_file_or_index_is_refused(self):
        index = self.plant([KEY_LINE])
        # The index: hand-edited, missing, doubled.
        self.refused(index.replace("`mi210`", "`h100`"), "is not the generator's index of the counts files")
        self.refused(block("| Backend | Obligation | Discharger | Kind | pass | fail | pending | unsupported |\n"),
                     "is not the generator's index of the counts files")
        self.refused("no block here\n", "needs exactly one generated kernel-evidence block")
        self.refused(index + index, "found 2 begin and 2 end lines")
        # A counts file for a backend with no deployed row, and a stray file.
        for stray in ("h100.md", "notes.txt"):
            (self.counts / stray).write_text("x\n", encoding="utf-8")
            self.refused(index, f"evidence/counts/{stray} is not the counts file of a backend with deployed rows")
            (self.counts / stray).unlink()
        # A backend's file missing.
        (self.counts / "mi210.md").unlink()
        self.refused(index, "evidence/counts/mi210.md is missing: mi210 has deployed rows")

    def test_no_deployed_rows_file_is_an_empty_index_and_no_counts_file(self):
        missing = self.t / "absent.txt"
        self.assertEqual(kv.summary(self.t, missing), {})
        self.assertEqual(kv.counts_files(self.t, missing), {})
        self.assertIn("- no deployed rows", kv.table_block(self.t, missing))
        rows = [x for x in kv.summary_md(self.t, missing).splitlines() if x.startswith("| ")][2:]
        self.assertEqual(json.dumps(rows), "[]")


if __name__ == "__main__":
    unittest.main(verbosity=2)
