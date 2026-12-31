#!/usr/bin/env python3
"""Tests of .github/workflows/release.yml: its shell steps are taken out of the file and run as they stand, against a bare git folder for the public repository and a small server for crates.io
(test_release.py). Each condition of a publication is shown by a planted case. What GitHub itself holds, the environment and its reviewers, no test here can show.

Run: python3 coral/tools/test_release_workflow.py   (needs git and bash; no network)
"""
# bar-reads: coral/.github/workflows/release.yml coral/tools/release_run.py coral/tools/release_prepare.py coral/tools/release_manifest.py coral/tools/test_release.py

from __future__ import annotations

import os
import re
import subprocess
import sys
import tarfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_release as tr  # noqa: E402

TEXT = (HERE.parent / ".github/workflows/release.yml").read_text(encoding="utf-8")
# release_run.py in the made-up workspace: the real one, which takes that workspace for its own.
SHIM = f"import sys\nsys.dont_write_bytecode = True\nsys.path.insert(0, {str(HERE)!r})\nimport release_run as r\nr.HERE = r.Path(__file__).resolve().parent\nsys.exit(r.main(sys.argv[1:]))\n"


def job(name: str) -> str:
    return re.search(rf"(?ms)^  {name}:\n(.*?)(?=^  \w+:\n|\Z)", TEXT)[1]


def step(of: str, name: str) -> str:
    """The script of a step, as bash gets it."""
    at = re.search(rf"(?ms)^      - name: {re.escape(name)}\n(.*?)(?=^      - |\Z)", job(of))[1]
    if one := re.search(r"(?m)^        run: ([^|\s].*)$", at):
        return one[1] + "\n"
    lines = re.search(r"(?ms)^        run: \|\n(.*)", at)[1].splitlines()
    return "\n".join(ln[10:] for ln in lines) + "\n"


class Workflow(tr.Base):
    def setUp(self):
        super().setUp()
        (self.ws / "tools/release_run.py").write_text(SHIM)
        self.commit()
        c = self.prepare()["commit"]
        tr.git(self.out / "public.git", "push", "-q", str(self.public), f"{c['id']}:refs/heads/main")
        self.clone, self.temp = self.top / "clone", self.top / "temp"
        tr.git(self.top, "clone", "-q", str(self.public), str(self.clone))
        self.temp.mkdir()
        self.head, self.out = c["id"], self.temp / "staged"
        self.said_gh = ".github/workflows/release.yml workflow_dispatch main success"
        (self.top / "bin").mkdir()
        (self.top / "bin/gh").write_text('#!/bin/sh\necho "$SAID"\n')
        (self.top / "bin/gh").chmod(0o755)

    def staged(self) -> None:
        """What `publish` finds: the artifact of a dry run of the public head."""
        self.prepare(ws=self.clone, commit=self.head)
        with tarfile.open(self.temp / "staged.tar.gz", "w:gz") as tar:
            tar.add(self.out, "staged")
        subprocess.run(["rm", "-r", str(self.out)], check=True)

    def shell(self, of: str, name: str, **env: str) -> tuple[int, str]:
        base = {"PATH": f"{self.top / 'bin'}:{os.environ['PATH']}", "HOME": str(self.top), "SAID": self.said_gh, "RUNNER_TEMP": str(self.temp), "GITHUB_REF": "refs/heads/main", "GITHUB_SHA": self.head,
                "GITHUB_SERVER_URL": str(self.top), "GITHUB_REPOSITORY": "public"}
        p = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step(of, name)], cwd=self.clone, env={**base, **env}, capture_output=True, text=True, timeout=100)
        return p.returncode, p.stdout + p.stderr

    def asked(self, **env: str) -> tuple[int, str]:
        return self.shell("asked", "Main's head, and for publish the three typed words", **{"ACTION": "publish", "DRY_RUN": "17", "DIGEST": "a" * 64, "GO": f"release {tr.V}", **env})

    def upload(self, digest: str | None = None, go: str = f"release {tr.V}", **env: str) -> tuple[int, str]:
        rc, said = self.shell("upload", "What was staged is what was typed", DIGEST=digest or self.digest, GO=go)
        if rc:
            return rc, said
        return self.shell("upload", "Upload", **{"DIGEST": digest or self.digest, "CARGO_REGISTRY_TOKEN": "planted-token", "RELEASE_BY": "me", "MINUTES": "1", **env})

    def test_what_is_asked_before_anything_runs(self):
        self.assertEqual(self.asked(), (0, ""))
        self.assertEqual(self.asked(ACTION="dry", DRY_RUN="", DIGEST="", GO=""), (0, ""))
        moved = tr.git(self.clone, "rev-parse", "HEAD~1")
        for words, env in (("is started on main, not on refs/heads/x", {"GITHUB_REF": "refs/heads/x"}), ("is started on main, not on refs/tags/v1", {"GITHUB_REF": "refs/tags/v1", "ACTION": "dry"}), ("main moved on from", {"GITHUB_SHA": moved}),
                           ("the go was not given", {"GO": ""}), ("the go was not given", {"GO": "yes"}), ("the digest is not", {"DIGEST": "a" * 12}), ("the digest is not", {"DIGEST": ""}), ("no number of a run", {"DRY_RUN": "17/../18"}),
                           ("no green dry run of this workflow", {"SAID": ".github/workflows/ci.yml pull_request main success"}), ("no green dry run of this workflow", {"SAID": ".github/workflows/release.yml workflow_dispatch x success"}),
                           ("no green dry run of this workflow", {"SAID": ".github/workflows/release.yml workflow_dispatch main failure"})):
            with self.subTest(words, **env):
                rc, said = self.asked(**env)
                self.assertEqual(rc, 1, said)
                self.assertIn("::error::", said)
                self.assertIn(words, said)

    def test_a_publication(self):
        self.staged()
        rc, said = self.upload()
        self.assertEqual(rc, 0, said)
        self.assertEqual(self.io.sent, tr.ORDER)
        self.assertNotIn("planted-token", said + (self.out / "release.log").read_text())
        rc, said = self.upload()  # started again: all is there
        self.assertEqual((rc, len(self.io.sent)), (0, 6), said)

    def test_a_dry_run_that_stops_says_why_in_its_first_line(self):
        self.published("coral-spec", [])
        with self.assertRaises(tr.Stop) as e:
            self.prepare(ws=self.clone, commit=self.head)
        page = self.temp / "page"
        for said, first in ((f"prepare: STOPPED, nothing to release: {e.exception}\n", "**This version is on crates.io already"), ("prepare: STOPPED, nothing to release: hygiene: 1 finding(s)\n", "**Nothing was staged."), (None, "**Nothing was staged.")):
            with self.subTest(first):
                page.write_text("")
                (self.temp / "said").write_text(said) if said else (self.temp / "said").unlink()
                rc, out = self.shell("stage", "What stopped it", GITHUB_STEP_SUMMARY=str(page))
                self.assertEqual(rc, 0, out)
                self.assertTrue(page.read_text().startswith(first), page.read_text())
                self.assertIn((said or "").strip()[:60], page.read_text())

    def test_control_each_condition_of_a_publication(self):
        self.staged()
        for words, how in (("did NOT match", {"digest": "0" * 64}), ("the go was not given", {"go": "release 9.9.9"}), ("CARGO_REGISTRY_TOKEN is not set", {"CARGO_REGISTRY_TOKEN": ""}), ("owners are me", {"RELEASE_BY": "else"})):
            with self.subTest(words):
                rc, said = self.upload(**how)
                self.assertNotEqual(rc, 0, said)
                self.assertIn(words, said)
                self.assertEqual(self.io.sent, [])
        self.published("coral-spec", [])
        self.io.when["coral-spec", tr.V] = tr.run.time.strftime("%Y-%m-%dT%H:%M:%SZ", tr.run.time.gmtime())
        rc, said = self.upload()
        self.assertEqual((rc, self.io.sent), (1, []), said)
        self.assertIn("an upload may be under way elsewhere", said)

    def test_control_a_main_that_does_not_hold_what_was_staged(self):
        self.staged()
        tr.git(self.public, "update-ref", "refs/heads/main", tr.git(self.public, "rev-parse", "main~1"))
        tr.git(self.clone, "fetch", "-q")
        rc, said = self.upload()
        self.assertNotEqual(rc, 0, said)
        self.assertIn("is no commit of origin/main", said)
        self.assertEqual(self.io.sent, [])

    def test_the_end_before_githubs_limit_and_the_start_that_goes_on(self):
        with mock.patch.dict(tr.PACE, index_wait=60):
            self.staged()
        self.io.faults = ["ok", "late"]
        rc, said = self.upload(MINUTES="0.05")
        self.assertEqual(rc, 124, said)
        self.assertIn("it goes on where this one ended", said)
        self.assertEqual(self.io.sent, tr.ORDER[:2])
        self.io.hidden.clear()
        rc, said = self.upload()
        self.assertEqual((rc, self.io.sent), (0, tr.ORDER), said)

    def test_the_file(self):
        """Started by hand alone; one step has the token, in the job of the protected environment, which only `publish` on main starts; nothing but reading is allowed."""
        self.assertEqual(re.findall(r"(?m)^  (\w+):$", re.search(r"(?ms)^on:\n(.*?)^\S", TEXT)[1]), ["workflow_dispatch"])
        self.assertEqual(TEXT.count("secrets."), 1)
        self.assertIn("CARGO_REGISTRY_TOKEN: ${{ secrets.CARGO_REGISTRY_TOKEN }}", re.search(r"(?ms)^      - name: Upload\n(.*?)(?=^      - )", job("upload"))[1])
        self.assertRegex(job("upload"), r"(?m)^    needs: asked\n    if: inputs\.action == 'publish' && github\.ref == 'refs/heads/main'$")
        self.assertRegex(job("upload"), r"(?m)^    environment: crates-io$")
        for other in ("asked", "stage"):
            self.assertNotIn("environment:", job(other))
            self.assertNotIn("--live", job(other))
        self.assertNotIn("release_prepare.py", job("upload"))
        self.assertEqual(set(re.findall(r"(?m)^ +(?:contents|actions|id-token|packages|[a-z-]+): (?:read|write)\b", TEXT)), {"  contents: read", "      contents: read", "      actions: read"})
        self.assertNotIn("${{", "".join(step(*x) for x in (("asked", "Main's head, and for publish the three typed words"), ("stage", "Stage"), ("stage", "The steps of the upload, none done"), ("upload", "What was staged is what was typed"), ("upload", "Upload"))),
                         "an input reaches a script as a variable alone")


if __name__ == "__main__":
    unittest.main()
