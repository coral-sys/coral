"""kv_schema.py controls: class CleanRows (schema/test_kv_schema.py runs every control file; this one also runs alone).
`record` and `receipt-table` over the clean deployed rows (`--deployed receipt_keys.txt`, kv_clean.py): the canary's
RESULT line (clean_canary.txt, written by coral-clean-receipts) records into one sealed receipt and regenerates one
RECEIPTS row; a line whose key differs in one field, or that has no deployed line, is refused; malformed key lines are
refused by name."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import CLEAN_KEY_LINE as KEY_LINE, CLEAN_RESULT, kv, with_arms

import kv_clean

# The canary's record as the runner wrote it (its admissible arms: locality_ok only), and with every admissible arm
# passing, the form a receipt needs to back its row.
RAW_RESULT = CLEAN_RESULT
RESULT = with_arms(CLEAN_RESULT)
ENTRY = "add_rms_bf16_h_n2048"
TARGET = "hip:gfx90a:64"


def key_of(line: str) -> dict:
    return json.loads(line[len(kv.RESULT_PREFIX):])["key"]


def key_line(key: dict, entry: str = ENTRY, target: str = TARGET) -> str:
    return f"{target} {entry} {kv.canonical(key).hex()}"


class CleanRows(unittest.TestCase):
    def setUp(self) -> None:
        self.t = Path(tempfile.mkdtemp(prefix="kv-clean."))
        self.addCleanup(shutil.rmtree, self.t)

    def run_kv(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = kv.main([*args, "--root", str(self.t)])
        return rc, out.getvalue(), err.getvalue()

    def files(self, keys: list[str], lines: list[str]) -> tuple[Path, Path]:
        k, log = self.t / "receipt_keys.txt", self.t / "run.log"
        k.write_text("# clean deployed rows\n" + "".join(f"{x}\n" for x in keys), encoding="utf-8")
        log.write_text("canary: start\n" + "".join(f"{x}\n" for x in lines), encoding="utf-8")
        return k, log

    def receipt(self) -> Path:
        return self.t / "evidence" / "clean" / "hip-gfx90a-64" / f"{ENTRY}.litmus"

    def test_the_runners_key_line_is_the_canonical_json_of_its_results_key(self):
        self.assertEqual(KEY_LINE, key_line(key_of(RAW_RESULT)), "Python's canonical JSON is the Rust key maker's")

    def test_the_canary_records_and_regenerates_one_receipts_row(self):
        keys, log = self.files([KEY_LINE], [RESULT])
        rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
        self.assertEqual(rc, 0, out)
        self.assertIn("recorded 1 receipt(s), refused 0", out)
        r = json.loads(self.receipt().read_text(encoding="utf-8"))
        self.assertEqual(r["log_sha256"], hashlib.sha256(log.read_bytes()).hexdigest())
        self.assertEqual(r["receipt_sha256"], kv.seal_receipt(r)["receipt_sha256"], "sealed")
        rows = kv_clean.clean_rows(keys)
        entries, refused = kv_clean.receipt_table_clean(rows, self.t)
        self.assertEqual(refused, [])
        ksha = hashlib.sha256(kv.canonical(key_of(RESULT))).hexdigest()
        st = kv.receipt_statement(ksha, key_of(RESULT)["code_sha256"], TARGET, r["receipt_sha256"], r["log_sha256"])
        self.assertEqual(entries, [(ksha, r["receipt_sha256"], r["log_sha256"], hashlib.sha256(st).hexdigest())])
        rc, table, err = self.run_kv("receipt-table", "--deployed", str(keys))
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(table, kv.receipt_table_module(entries, []))
        self.assertEqual(table.count("\n    ([0x"), 1, "one RECEIPTS row")

    def test_a_separate_run_log_is_the_receipts_log_digest(self):
        # `--receipt-out FILE` writes the RESULT line to FILE and the run's printed log to FILE.log
        keys, results = self.files([KEY_LINE], [RESULT])
        run_log = self.t / "canary.receipt.log"
        run_log.write_text("add_rms_bf16_h_n2048 (hip:gfx90a, add_rmsnorm offset 2): frame []\ncanary: GREEN\n",
                           encoding="utf-8")
        rc, out, _ = self.run_kv("record", str(results), "--deployed", str(keys), "--log", str(run_log))
        self.assertEqual(rc, 0, out)
        r = json.loads(self.receipt().read_text(encoding="utf-8"))
        self.assertEqual(r["log_sha256"], hashlib.sha256(run_log.read_bytes()).hexdigest())

    def test_a_result_with_no_tool_commit_is_refused(self):
        for commit in ("", None, "abc"):
            res = json.loads(RESULT[len(kv.RESULT_PREFIX):])
            if commit is None:
                del res["measured"]["run"]["tool_commit"]
            else:
                res["measured"]["run"]["tool_commit"] = commit
            keys, log = self.files([KEY_LINE], [kv.RESULT_PREFIX + json.dumps(res, sort_keys=True, separators=(",", ":"))])
            rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
            self.assertEqual(rc, 1, (commit, out))
            self.assertIn("is not a 40-hex commit", out)
            self.assertFalse(self.receipt().exists(), commit)
        print("  [tool commit empty, unset or short] refused as expected")

    def test_a_key_differing_in_one_field_is_refused(self):
        changed = dict(key_of(RESULT), code_sha256="cd" * 32)
        keys, log = self.files([key_line(changed)], [RESULT])
        rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
        self.assertEqual(rc, 1)
        self.assertIn(f"{TARGET} {ENTRY} differs in code_sha256", out)
        self.assertFalse(self.receipt().exists(), "nothing written")
        self.assertEqual(kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t), ([], []))
        print("  [one key field differs] refused as expected")

    def test_a_result_with_no_deployed_line_is_refused(self):
        keys, log = self.files([], [RESULT])
        rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
        self.assertEqual(rc, 1)
        self.assertIn(f"no deployed line for entry {ENTRY}", out)
        self.assertFalse(self.receipt().exists())
        print("  [no deployed line] refused as expected")

    def test_a_receipt_that_does_not_pass_records_but_gets_no_entry(self):
        res = json.loads(RESULT[len(kv.RESULT_PREFIX):])
        res["obligations"]["read_ok"] = {"status": "fail", "cases": [], "why": "a byte outside the read set was read"}
        keys, log = self.files([KEY_LINE], [kv.RESULT_PREFIX + json.dumps(res, sort_keys=True, separators=(",", ":"))])
        rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
        self.assertEqual(rc, 0, out)
        entries, refused = kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t)
        self.assertEqual(entries, [])
        self.assertTrue(any("read_ok is `fail`" in x for x in refused), refused)

    def test_malformed_key_lines_are_refused_by_name(self):
        key = key_of(RESULT)
        cases = {
            "another entry": key_line(key, entry="other"),
            "another target": key_line(key, target="cuda:sm_90:32"),
            "not canonical": f"{TARGET} {ENTRY} {json.dumps(key, indent=1).encode().hex()}",
            "not hex": f"{TARGET} {ENTRY} zz",
            "a field missing": key_line({f: v for f, v in key.items() if f != "vendor_config_bytes"}),
            "two words": f"{TARGET} {ENTRY}",
        }
        for name, line in cases.items():
            keys, _ = self.files([line], [])
            with self.assertRaises(ValueError, msg=name):
                kv_clean.clean_rows(keys)
        keys, _ = self.files([KEY_LINE, KEY_LINE], [])
        with self.assertRaisesRegex(ValueError, "keyed again"):
            kv_clean.clean_rows(keys)
        with self.assertRaisesRegex(ValueError, "missing"):
            kv_clean.clean_rows(self.t / "absent.txt")

    def test_every_admissible_arm_must_pass(self):
        # Negative controls: a record whose admissible arms did not all pass records, but backs nothing; named by arm.
        cases = {f"{arm} no_result": (with_arms(CLEAN_RESULT, {arm: "no_result"}), f"arm {arm} is 'no_result'")
                 for arm in kv.ADMISSIBLE_ARMS}
        cases["nonfinite_ok missing"] = (with_arms(CLEAN_RESULT, {"nonfinite_ok": None}), "arm nonfinite_ok is None")
        cases["no admissible record"] = (RAW_RESULT.replace('"admissible":', '"admissible_absent":', 1),
                                         "has no measured.admissible record")
        cases["the runner's own record (locality_ok only)"] = (RAW_RESULT, "arm controls is None")
        cases["an unowned operand"] = (with_arms(CLEAN_RESULT, uncovered={"unowned": ["x"]}), "operands x have no owner")
        cases["no unperturbed list"] = (with_arms(CLEAN_RESULT, uncovered={"unperturbed": None}),
                                        "does not record its unperturbed operands")
        for name, (line, why) in cases.items():
            keys, log = self.files([KEY_LINE], [line])
            rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
            self.assertEqual(rc, 0, (name, out))
            entries, refused = kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t)
            self.assertEqual(entries, [], name)
            self.assertTrue(any(why in x for x in refused), (name, refused))
            print(f"  [{name}] refused as expected: {why}")
        keys, log = self.files([KEY_LINE], [with_arms(CLEAN_RESULT)])
        self.run_kv("record", str(log), "--deployed", str(keys))
        entries, refused = kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t)
        self.assertEqual((len(entries), refused), (1, []), "all three arms pass: backed")

    def test_every_planted_numeric_control_must_be_refused(self):
        # The boot receipt table and the trust/README.md counts take one backing rule (kv_clean.clean_backing), which applies
        # numeric_control_gaps to every receipt, whatever its family. Negative controls: a receipt whose planted numeric
        # defect was accepted, one missing a judged output's plant, one whose plant gave no result, and one with no
        # plant record at all each record but back nothing (no table entry), and rho_ok counts no `pass` for them.
        def planted(edit) -> str:
            res = json.loads(RESULT[len(kv.RESULT_PREFIX):])
            edit(res["measured"])
            return kv.RESULT_PREFIX + json.dumps(res, sort_keys=True, separators=(",", ":"))

        def set_plant(plant: str, status: str):
            def edit(meas: dict) -> None:
                for c in meas["numeric_controls"]:
                    if c["plant"] == plant:
                        c["status"] = status
            return edit

        def drop_plant(plant: str):
            def edit(meas: dict) -> None:
                meas["numeric_controls"] = [c for c in meas["numeric_controls"] if c["plant"] != plant]
            return edit

        cases = {
            "one_off accepted": (set_plant("one_off", "accepted"), "plant `one_off` (shape rows4) was accepted"),
            "drift not run": (drop_plant("drift"), "no `drift` plant was run at shape rows4"),
            "one_off no_result": (set_plant("one_off", "no_result"), "no_result never counts"),
            "no plant record": (lambda meas: meas.pop("numeric_controls"), "records no planted numeric controls"),
        }
        rho_ok = ("mi210", "rho_ok", "litmus")
        for name, (edit, why) in cases.items():
            keys, log = self.files([KEY_LINE], [planted(edit)])
            rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
            self.assertEqual(rc, 0, (name, out))
            rows = kv_clean.clean_rows(keys)
            entries, refused = kv_clean.receipt_table_clean(rows, self.t)
            self.assertEqual(entries, [], name)
            self.assertTrue(any(why in x for x in refused), (name, refused))
            self.assertEqual(kv_clean.clean_summary(rows, self.t)[rho_ok]["pass"], 0, name)
            print(f"  [{name}] refused as expected: {why}")
        # Positive control: every required plant refused (the canary's own record): backed and counted.
        keys, log = self.files([KEY_LINE], [RESULT])
        self.run_kv("record", str(log), "--deployed", str(keys))
        rows = kv_clean.clean_rows(keys)
        self.assertEqual((len(kv_clean.receipt_table_clean(rows, self.t)[0]), kv_clean.clean_summary(rows, self.t)[rho_ok]["pass"]), (1, 1))

    def test_planted_and_file_input_lines_never_record_into_the_repository(self):
        # Negative controls: a planted RESULT line (a sabotage run under the deployed key) is refused when the root is
        # the repository's own evidence; a line run on file inputs (kernel-litmus --inputs) records no receipt anywhere.
        res = json.loads(RESULT[len(kv.RESULT_PREFIX):])
        planted = kv.RESULT_PREFIX + json.dumps(res | {"plant": "one_off"}, sort_keys=True, separators=(",", ":"))
        rows = kv_clean.clean_rows(self.files([KEY_LINE], [])[0])
        done, refused = kv_clean.record_clean(rows, [planted], kv.ROOT, log_sha256="ef" * 32)
        self.assertEqual(done, [])
        self.assertTrue(any("never records into the repository's evidence" in x for x in refused), refused)
        inputs = kv.RESULT_PREFIX + json.dumps(res | {"inputs": "x.bin"}, sort_keys=True, separators=(",", ":"))
        done, refused = kv_clean.record_clean(rows, [inputs], self.t, log_sha256="ef" * 32)
        self.assertEqual(done, [])
        self.assertTrue(any("records no receipt" in x for x in refused), refused)

    def test_check_backs_every_line_under_production_and_refuses_stale_receipts(self):
        # `kv_schema.py check` over the deployed lines: the recorded canary passes, with and without --production.
        # Negative controls: under --production a deployed line with no receipt is refused by name (without it, only
        # counted); a receipt that backs no deployed line (its key no longer deployed) is refused either way.
        other = key_of(RESULT) | {"code_sha256": "cd" * 32, "entry": ENTRY + "@b"}
        keys, log = self.files([KEY_LINE], [RESULT])
        self.run_kv("record", str(log), "--deployed", str(keys))
        trusted = self.t / "README.md"
        trusted.write_text(kv.table_block(self.t, keys) + "\n", encoding="utf-8")
        kv.write_counts(self.t, keys)
        for extra in ([], ["--production"]):
            rc, out, _ = self.run_kv("check", "--deployed", str(keys), "--trusted", str(trusted), *extra)
            self.assertEqual(rc, 0, out)
            self.assertIn("1 of 1 deployed lines backed", out)
        keys.write_text(f"{KEY_LINE}\n{key_line(other, entry=ENTRY + '@b')}\n", encoding="utf-8")
        trusted.write_text(kv.table_block(self.t, keys) + "\n", encoding="utf-8")
        kv.write_counts(self.t, keys)
        rc, out, _ = self.run_kv("check", "--deployed", str(keys), "--trusted", str(trusted))
        self.assertEqual(rc, 0, out)
        rc, out, _ = self.run_kv("check", "--deployed", str(keys), "--trusted", str(trusted), "--production")
        self.assertEqual(rc, 1, out)
        self.assertIn(f"{TARGET} {ENTRY}@b: no sealed receipt", out)
        keys.write_text(f"{key_line(other, entry=ENTRY + '@b')}\n", encoding="utf-8")
        trusted.write_text(kv.table_block(self.t, keys) + "\n", encoding="utf-8")
        kv.write_counts(self.t, keys)
        rc, out, _ = self.run_kv("check", "--deployed", str(keys), "--trusted", str(trusted))
        self.assertEqual(rc, 1, out)
        self.assertIn(f"{ENTRY}.litmus: backs no deployed line", out)
        print("  [check] refused as expected: an unreceipted line under --production, and a stale receipt")

    def test_single_row_locality_is_exempt_only_on_a_one_row_key(self):
        """locality_ok `not_applicable` (why `single_row`) backs a row only when its key admits exactly one row
        (launch_config.rows [0, 1]). Negative controls, each refused by name: a [1, 2] key, a key with no rows field, a
        null launch_config, another why, and `not_applicable` on controls or on nonfinite_ok even on a one-row key."""
        def case(launch: dict | None, arms: dict) -> tuple[str, str]:
            res = json.loads(with_arms(CLEAN_RESULT)[len(kv.RESULT_PREFIX):])
            res["key"]["launch_config"] = launch
            for arm, why in arms.items():
                res["measured"]["admissible"][arm] = {"status": "not_applicable", "cases": [], "why": why}
            line = kv.RESULT_PREFIX + json.dumps(res, sort_keys=True, separators=(",", ":"))
            return key_line(res["key"]), line

        single = {kv.SINGLE_ROW_ARM: kv.SINGLE_ROW_WHY}
        refusals = {
            "a [1, 2] key": (case({"rows": [1, 2]}, single), "admits rows [1, 2], not exactly one row"),
            "a key with no rows field": (case({}, single), "admits rows None"),
            "a null launch_config": (case(None, single), "admits rows None"),
            "another why": (case({"rows": [0, 1]}, {kv.SINGLE_ROW_ARM: "not run"}), "its why is 'not run'"),
            "controls not_applicable": (case({"rows": [0, 1]}, {"controls": kv.SINGLE_ROW_WHY}),
                                        "arm controls is 'not_applicable', not `pass`"),
            "nonfinite_ok not_applicable": (case({"rows": [0, 1]}, {"nonfinite_ok": kv.SINGLE_ROW_WHY}),
                                            "arm nonfinite_ok is 'not_applicable', not `pass`"),
        }
        for name, ((kl, line), why) in refusals.items():
            keys, log = self.files([kl], [line])
            rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
            self.assertEqual(rc, 0, (name, out))
            entries, refused = kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t)
            self.assertEqual(entries, [], name)
            self.assertTrue(any(why in x for x in refused), (name, refused))
            print(f"  [{name}] refused as expected: {why}")
        kl, line = case({"rows": [0, 1]}, single)
        keys, log = self.files([kl], [line])
        rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
        self.assertEqual(rc, 0, out)
        entries, refused = kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t)
        self.assertEqual((len(entries), refused), (1, []), "a one-row key with locality single_row: backed")

    def test_the_key_directory_holds_one_file_per_family_and_each_row_once(self):
        """`clean_rows` over a key directory reads every `*.txt` in sorted file-name order. Planted controls, each
        refused by name: a line in a file not named for its target and family, one (target, entry) keyed in two files,
        a stray non-`.txt` file, and a `.txt` file with no key line. The well-formed directory reads its one row."""
        d = self.t / "receipt_keys.d"
        d.mkdir()
        good = d / kv_clean.key_file_name(TARGET, ENTRY)
        self.assertEqual(good.name, "hip-gfx90a-64-add_rms_bf16_h_n2048.txt")
        self.assertEqual(kv_clean.family_of("lt_q36_head_m16_5cd9d979"), "lt_q36_head")
        good.write_text("# header\n" + KEY_LINE + "\n", encoding="utf-8")
        self.assertEqual([r.entry for r in kv_clean.clean_rows(d)], [ENTRY])
        controls = {
            "a misnamed file": (lambda: (good.rename(d / "hip-gfx90a-64-other.txt")), "belongs in"),
            "a row keyed twice": (lambda: (d / "hip-gfx90a-64-zz.txt").write_text(KEY_LINE + "\n"), "belongs in"),
            "a stray file": (lambda: (d / "notes.md").write_text("x\n"), "holds only"),
            "an empty key file": (lambda: (d / "hip-gfx90a-64-empty.txt").write_text("# nothing\n"), "no key line"),
        }
        for name, (plant, why) in controls.items():
            for f in d.iterdir():
                f.unlink()
            good.write_text("# header\n" + KEY_LINE + "\n", encoding="utf-8")
            plant()
            with self.assertRaisesRegex(ValueError, why, msg=name):
                kv_clean.clean_rows(d)
            print(f"  [{name}] refused as expected: {why}")
        # The same row in its own file twice over (two copies of its line) is refused as keyed again.
        for f in d.iterdir():
            f.unlink()
        good.write_text(KEY_LINE + "\n" + KEY_LINE + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "keyed again"):
            kv_clean.clean_rows(d)

    def test_single_row_locality_on_a_kernel_key_reads_its_declared_bucket(self):
        """A kernel row's key records its declaration's row bucket (launch_config.rows, the same (lo, hi] form as a
        library pick's; a declaration [1, 2) keys [0, 1]), so the single_row exemption applies to a kernel row exactly
        when its declaration admits one row. Negative controls, each refused by name: a 2-row kernel key ([1, 3])
        claiming single_row, a one-row kernel key with another why, and a kernel key with no rows field."""
        def case(rows, arms: dict) -> tuple[str, str]:
            res = json.loads(with_arms(CLEAN_RESULT)[len(kv.RESULT_PREFIX):])
            lc = res["key"]["launch_config"]
            self.assertIn("grid_rule", lc, "the canary's key is a kernel key")
            if rows is not None:
                lc["rows"] = rows
            for arm, why in arms.items():
                res["measured"]["admissible"][arm] = {"status": "not_applicable", "cases": [], "why": why}
            line = kv.RESULT_PREFIX + json.dumps(res, sort_keys=True, separators=(",", ":"))
            return key_line(res["key"]), line

        single = {kv.SINGLE_ROW_ARM: kv.SINGLE_ROW_WHY}
        refusals = {
            "a 2-row kernel key": (case([1, 3], single), "admits rows [1, 3], not exactly one row"),
            "a one-row kernel key, another why": (case([0, 1], {kv.SINGLE_ROW_ARM: "one row"}), "its why is 'one row'"),
            "a kernel key with no rows": (case(None, single), "admits rows None"),
        }
        for name, ((kl, line), why) in refusals.items():
            keys, log = self.files([kl], [line])
            rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
            self.assertEqual(rc, 0, (name, out))
            entries, refused = kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t)
            self.assertEqual(entries, [], name)
            self.assertTrue(any(why in x for x in refused), (name, refused))
            print(f"  [{name}] refused as expected: {why}")
        kl, line = case([0, 1], single)
        keys, log = self.files([kl], [line])
        rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
        self.assertEqual(rc, 0, out)
        entries, refused = kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t)
        self.assertEqual((len(entries), refused), (1, []), "a one-row kernel key with locality single_row: backed")

    def test_receipt_table_and_record_need_the_deployed_rows(self):
        for cmd in (["receipt-table"], ["record", "x.log"]):
            rc, _, err = self.run_kv(*cmd)
            self.assertEqual(rc, 2)
            self.assertIn("needs --deployed", err)

    def test_a_key_with_its_declaration_facts_records_and_a_differing_digest_is_refused(self):
        decl = {"decl_digest": "ab" * 32, "ops": ["add", "rms_norm"],
                "operands": [{"dtype": "Bf16", "layout": "Contiguous", "row": 0}, None]}
        keyed = {**key_of(RESULT), **decl}
        line = kv.RESULT_PREFIX + json.dumps({**json.loads(RESULT[len(kv.RESULT_PREFIX):]), "key": keyed})
        keys, log = self.files([key_line(keyed)], [line])
        rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
        self.assertEqual((rc, "recorded 1 receipt(s), refused 0" in out), (0, True), out)
        entries, refused = kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t)
        self.assertEqual((len(entries), refused), (1, []))
        # Control: the run's key names another declaration than the deployed line's.
        self.receipt().unlink()
        other = {**keyed, "decl_digest": "cd" * 32}
        line = kv.RESULT_PREFIX + json.dumps({**json.loads(RESULT[len(kv.RESULT_PREFIX):]), "key": other})
        keys, log = self.files([key_line(keyed)], [line])
        rc, out, _ = self.run_kv("record", str(log), "--deployed", str(keys))
        self.assertIn(f"{TARGET} {ENTRY} differs in decl_digest", out)
        self.assertFalse(self.receipt().exists())

    def test_a_key_line_with_some_declaration_facts_or_a_malformed_one_is_refused(self):
        base = key_of(RESULT)
        bad = [
            ({**base, "decl_digest": "ab" * 32}, "with or without"),
            ({**base, "decl_digest": "AB" * 32, "ops": [], "operands": []}, "decl_digest"),
            ({**base, "decl_digest": "ab" * 32, "ops": [1], "operands": []}, "key.ops"),
            ({**base, "decl_digest": "ab" * 32, "ops": [], "operands": [{"dtype": "Bf16"}]}, "key.operands"),
            ({**base, "view_digest": "ab" * 32}, "with or without"),
            ({**base, "decl_digest": "ab" * 32, "ops": [], "operands": [], "view_digest": "AB" * 32}, "view_digest"),
        ]
        # A keyed key with its view digest parses, and so does a group's judging key with its member order.
        ok = {**base, "decl_digest": "ab" * 32, "ops": [], "operands": [], "view_digest": "cd" * 32}
        self.assertEqual(kv_clean.parse_line(1, key_line(ok)).key["view_digest"], "cd" * 32)
        judged = {**ok, "group_members": ["member_a", "member_b"]}
        self.assertEqual(kv_clean.parse_line(1, key_line(judged)).key["group_members"], ["member_a", "member_b"])
        member = {**ok, "output_match_summary": {"mode": "member", "group": "judge_entry"}}
        bad += [
            ({**ok, "group_members": "member_a"}, "not a list of entries"),
            ({**member, "group_members": ["member_a"]}, "on a member key"),
            ({**ok, "group_member": ["member_a"]}, "with or without"),
        ]
        for key, why in bad:
            with self.subTest(why=why):
                with self.assertRaises(ValueError) as e:
                    kv_clean.parse_line(1, key_line(key))
                self.assertIn(why, str(e.exception))


if __name__ == "__main__":
    unittest.main()
