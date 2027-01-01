"""Lint controls: class DriverRunsControls (run by tools/test_lint.py): tools/driver_runs.py over small repositories.

A change that adds a sentence to a driver's page needs a run of driver_probe on the driver that servers open, at a commit with that sentence. Each control breaks one
clause of that and is refused by that clause's words; the good change of each vendor passes.
"""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

import driver_runs

OLD = "| row | a copy moves its bytes. |\n"
NEW = "| row | a copy moves its bytes. A call for many copies moves them all. |\n"
BUILD = "580.196.07"
FILES = "lib/libamdhip64.so.7 00\n"
ROCM = hashlib.sha256(FILES.encode()).hexdigest()


class DriverRunsControls(unittest.TestCase):
    def setUp(self) -> None:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.ws = Path(td.name)
        self.git("init", "-q", "-b", "main")
        for page in driver_runs.PAGES:
            self.put(f"trust/assumptions/{page}.md", OLD)
        self.put("trust/assumptions/other.md", OLD)
        self.put(driver_runs.WITNESSES, "")
        self.put(driver_runs.NVIDIA_DRIVER, f'build = "{BUILD}"\n')
        self.put(driver_runs.AMD_FILES, 'runtime_files = "rocm-files"\n')
        self.put("rocm-files", FILES)
        self.base = self.commit()

    def git(self, *args: str) -> str:
        who = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", "-C", str(self.ws), *who, *args], check=True, capture_output=True, text=True).stdout.strip()

    def put(self, path: str, text: str) -> None:
        at = self.ws / path
        at.parent.mkdir(parents=True, exist_ok=True)
        at.write_text(text, encoding="utf-8")

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "c")
        return self.git("rev-parse", "HEAD")

    def record(self, vendor: str, commit: str, **change: str) -> None:
        """A run on `vendor` and its entry, each line as it should be but for `change`."""
        said = {"cuda": f"NVIDIA {BUILD}, libcuda.so.1 sha256 11", "hip": f"ROCm's pinned files, digest {ROCM}"}[vendor]
        ln = {"commit": commit, "code": "driver_probe sha256:22", "driver": said, "verdict": "VERDICT PASS", **change}
        text = "coral witness record v1\n" + "".join(f"{k}: {v}\n" for k, v in ln.items())
        self.put(f"{driver_runs.RECORDS}/{vendor}-run-{vendor}.txt", text)
        with (self.ws / driver_runs.WITNESSES).open("a", encoding="utf-8") as f:
            f.write(f'[witness.{vendor}-run]\nvendor = "{vendor}"\nrun = "record sha256:{hashlib.sha256(text.encode()).hexdigest()}"\n')

    def judge(self, body: str | None) -> tuple[bool, str]:
        self.commit()
        ok, lines = driver_runs.verdict(self.ws, self.base, "HEAD", lambda: (body, "a test's body"))
        return ok, "\n".join(lines)

    def refused(self, body: str | None, why: str) -> None:
        ok, said = self.judge(body)
        self.assertFalse(ok, said)
        self.assertIn(why, said)

    def widen(self, page: str = "std/drivers/cuda") -> str:
        self.put(f"trust/assumptions/{page}.md", NEW)
        return self.commit()

    def test_a_run_on_the_served_driver_passes(self) -> None:
        self.record("cuda", self.widen())
        ok, said = self.judge(f"text\ndriver-run: {BUILD}, cuda-run\n")
        self.assertTrue(ok, said)
        self.assertIn("shown by cuda-run on 580.196.07", said)

    def test_the_shared_page_needs_a_run_of_each_vendor(self) -> None:
        at = self.widen("std/drivers/ffi")
        self.record("cuda", at)
        self.refused(f"driver-run: {BUILD}, cuda-run", "for std/drivers/ffi no run on hip shows it")
        self.record("hip", at)
        ok, said = self.judge(f"driver-run: {BUILD}, cuda-run\ndriver-run: {ROCM[:12]}, hip-run")
        self.assertTrue(ok, said)

    def test_a_widened_page_without_a_line_or_a_body_is_refused(self) -> None:
        self.widen()
        self.refused("Core lead: std/drivers/cuda WEAKER, signed at " + "0" * 40, "has no `driver-run:` line")
        self.refused(None, "body cannot be read")

    def test_an_entry_or_a_record_that_is_not_there_is_refused(self) -> None:
        at = self.widen()
        self.refused(f"driver-run: {BUILD}, cuda-run", "has no entry `cuda-run`")
        self.record("cuda", at)
        self.put(f"{driver_runs.RECORDS}/cuda-run-cuda.txt", "another text\n")
        self.refused(f"driver-run: {BUILD}, cuda-run", "is not the digest of")

    def test_a_run_of_another_program_or_one_that_failed_is_refused(self) -> None:
        for change, why in (({"code": "copies.py sha256:22"}, "is no run of driver_probe"), ({"verdict": "VERDICT FAIL"}, "did not pass")):
            with self.subTest(why):
                self.put(driver_runs.WITNESSES, "")
                self.record("cuda", self.widen() if why.startswith("is") else self.git("rev-parse", "HEAD"), **change)
                self.refused(f"driver-run: {BUILD}, cuda-run", why)

    def test_a_run_on_a_driver_that_no_server_opens_is_refused(self) -> None:
        self.record("cuda", self.widen(), driver="NVIDIA 590.48.01, libcuda.so.1 sha256 11")
        self.refused("driver-run: 590.48.01, cuda-run", "no server opens driver `590.48.01`")
        self.refused(f"driver-run: {BUILD}, cuda-run", "ran on another driver")

    def test_other_rocm_files_are_refused(self) -> None:
        self.record("hip", self.widen("std/drivers/hip"), driver=f"ROCm's pinned files, digest {'3' * 64}")
        self.refused(f"driver-run: {'3' * 12}, hip-run", "no server opens ROCm files")
        self.refused(f"driver-run: {ROCM[:12]}, hip-run", "ran on other ROCm files")

    def test_a_run_from_before_the_new_sentence_is_refused(self) -> None:
        self.record("cuda", self.base)
        self.widen()
        self.refused(f"driver-run: {BUILD}, cuda-run", "whose page does not say yet: `A call for many copies moves them all.`")

    def test_a_wording_says_why_it_is_no_wider_and_is_disclosed(self) -> None:
        self.widen()
        self.refused("driver-run: no wider, no", "says why")
        ok, said = self.judge("driver-run: no wider, the call was already trusted by the first sentence")
        self.assertTrue(ok, said)
        self.assertIn("DISCLOSE: driver-runs std/drivers/cuda", said)

    def test_another_page_and_a_sentence_taken_away_ask_nothing(self) -> None:
        self.put("trust/assumptions/other.md", NEW)
        self.put("trust/assumptions/std/drivers/cuda.md", "| row | |\n")
        ok, said = self.judge(None)
        self.assertFalse(ok, said)  # the line that is left is a new sentence
        self.put("trust/assumptions/std/drivers/cuda.md", "")
        ok, said = self.judge(None)
        self.assertTrue(ok, said)

    def test_a_record_is_made_of_a_whole_and_right_run_alone(self) -> None:
        self.put("coral/tests/hardware/simt-capture/a.rs", "x\n")
        at = self.commit()
        case = "CASE {}: PASS: 9 rounds, 80 copies, 700 bytes, every byte looked at in every round: 0 rounds wrong; planted faults named 20 of 20, 25.4 s\n".format
        driver = f"driver: NVIDIA {BUILD}, libcuda.so.1 sha256 11\n"
        good = f"driver_probe at {at}: 2 cases of 25 s, seed 1\n{driver}{case('up')}{driver}{case('down')}2 of 2 cases right; not right: []\nRESULT PASS\n"
        text, vendor = driver_runs.record(self.ws, good, "r", "2" * 64)
        self.assertEqual(vendor, "cuda")
        for ln in (f"commit: {at}", driver.strip(), "result: up: 9 rounds", "control: down: planted faults named as what they are 20 of 20 CAUGHT"):
            self.assertIn(ln, text)
        for was, now in ((case("down"), ""), ("20 of 20", "19 of 20"), ("0 rounds wrong", "1 rounds wrong"), (" 9 rounds", " 0 rounds"),
                         ("RESULT PASS", "RESULT FAIL"), (f"NVIDIA {BUILD}", "NVIDIA 590.48.01")):
            with self.subTest(now):
                self.assertIn(was, good)
                with self.assertRaises(RuntimeError):
                    driver_runs.record(self.ws, good.replace(was, now, 1), "r", "2" * 64)


if __name__ == "__main__":
    unittest.main()
