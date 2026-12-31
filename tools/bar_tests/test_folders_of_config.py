"""The folders of the layers, the lint rules and the planted faults: each check whose path is not there would take it for "nothing changed", and a planted fault that only moved is
no new one. Run by tools/test_bar.py."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from bar_harness import HERE

import affected
import cap_delta
import claim_reach

TOP = HERE.parents[1]
sys.path.insert(0, str(TOP / "ci"))
import bar_verdict  # noqa: E402
import standing_faults  # noqa: E402

LAYERS, RULES, FAULTS = claim_reach.MOVED_FOLDERS
ROOTS = {LAYERS: "stra" + "ta.toml", RULES: "verus" + "-lint.toml", FAULTS: ".verus" + "-mutants.toml"}  # from parts: no edit of the real files runs this suite


class FaultsThatMoved(unittest.TestCase):
    def test_a_planted_fault_that_only_moved_is_no_new_one(self):
        name, text = "PF-bytes.mut-a.toml", '[planted_features.expect."PF-bytes.mut-a"]\nsite = "core/bytes/src/lib.rs::f"\n'
        at, was = f"{FAULTS}/{name}", f"{claim_reach.MOVED_FOLDERS[FAULTS]}/{name}"
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731

            def commit(path: str, text: str) -> str:
                git("rm", "-rqf", "--ignore-unmatch", ".")
                (Path(d) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / path).write_text(text)
                git("add", "-A", "-f")
                git("commit", "-qm", "c")
                return git("rev-parse", "HEAD")
            git("init", "-q")
            before, after, other = commit(was, text), commit(at, text), commit(at, text.replace("::f", "::g"))
            run = subprocess.run
            with mock.patch.object(subprocess, "run", lambda cmd, **k: run(cmd, **{"cwd": d, **k})):
                self.assertEqual([standing_faults.folder_at(x) for x in (before, after)], [claim_reach.MOVED_FOLDERS[FAULTS], FAULTS])
                for head, want in ((after, set()), (other, {"expect:PF-bytes.mut-a"})):  # one other byte, and its control is selected
                    left = sorted({at, was} - affected.moved_whole(before, head))
                    texts = lambda path, head=head: affected.root_manifest_texts(path, before, head)  # noqa: E731
                    self.assertEqual(affected.mutants_files_change("coral", left, texts)[0], want)


class RatchetsOverTheMove(unittest.TestCase):
    """The ratchets hold each key of a rule against the base. A key that names a folder which moved, or a file in it, says the same behind the move; another value there is a change."""

    PLAIN, CLASS = f"{cap_delta.HARD_DIR}/{cap_delta.PLAIN_RULE}.toml", f"{cap_delta.HARD_DIR}/{cap_delta.CLASS_RULE}.toml"

    def tree(self, classes: str, data: str):
        return {self.PLAIN: f'[ast.rules.{cap_delta.PLAIN_RULE}]\nlevel = "deny"\nclasses = "{classes}"\n',
                self.CLASS: f'[ast.rules.{cap_delta.CLASS_RULE}]\nlevel = "deny"\n[ast.rules.{cap_delta.CLASS_RULE}.tiers]\ndata = "{data}"\n'}.get

    def test_a_key_that_follows_its_folder_is_no_change_and_another_value_is(self):
        now, was = (x.removeprefix("coral/") for x in (RULES, claim_reach.MOVED_FOLDERS[RULES]))
        base = self.tree(f"{was}/classes.toml", f"{was}/data.toml")
        moved = self.tree(f"{now}/classes.toml", f"{now}/data.toml")
        self.assertEqual((cap_delta.plain_ratchet(moved, base), cap_delta.tier_ratchet(moved, base, {})[0]), ([], []))
        for what, head in (("another file", self.tree(f"{now}/other.toml", f"{now}/other.toml")), ("the old place, that nobody reads", base), ("no folder of ours", self.tree("x/classes.toml", "x/data.toml"))):
            with self.subTest(what):
                self.assertIn("`classes` changed", "".join(cap_delta.plain_ratchet(head, base)))
                self.assertIn("`tiers.data` changed", "".join(cap_delta.tier_ratchet(head, base, {})[0]))

    def test_the_folder_of_the_sites_follows_and_none_may_go(self):
        now, was = (x.removeprefix("coral/") for x in (FAULTS, claim_reach.MOVED_FOLDERS[FAULTS]))
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / "coral"
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a], capture_output=True, text=True, check=True)  # noqa: E731

            def lay(sites: str) -> dict:
                rule = ws / cap_delta.HARD_DIR / "planted-checks-run.toml"
                rule.parent.mkdir(parents=True, exist_ok=True)
                rule.write_text(f'[ast.rules.planted-checks-run]\nkind = "planted_controls_reached"\nsites = [{sites}]\n')
                (ws / ROOTS[RULES]).write_text(f'include = ["{cap_delta.HARD_DIR}"]\n')
                return cap_delta.ratchet_config_at(ws, None)
            git("init", "-q")
            lay(f'"{was}", "more"')
            git("add", "-A", "-f")
            git("commit", "-qm", "c")
            base = cap_delta.ratchet_config_at(ws, "HEAD")
            self.assertEqual(cap_delta.allow_ratchet(lay(f'"{now}", "more"'), base), [])
            self.assertIn("`sites` entry `more` is gone", "".join(cap_delta.allow_ratchet(lay(f'"{now}"'), base)))
            self.assertIn(f"`sites` entry `{now}` is gone", "".join(cap_delta.allow_ratchet(lay('"more"'), base)))
            head = lay(f'"{was}", "more"')  # the tree on the disk says the old place, which nobody reads: its own words are taken as they are
            self.assertEqual(head["instances"]["planted-checks-run"][1]["sites"], [was, "more"])
            self.assertIn(f"`sites` entry `{now}` is gone", "".join(cap_delta.allow_ratchet(head, base)))


class PathsOfTheChecks(unittest.TestCase):
    """What a check takes for "it did not change" when the path is not there."""

    def test_what_a_bar_is_judged_by_is_there(self):
        for path in bar_verdict.TOOL_PATHS:
            self.assertTrue((TOP / path).exists(), f"{path}: a bar would stay good whatever changes in it")

    def test_the_folders_that_the_tools_read_are_these_and_hold_entries(self):
        for folder, root in ROOTS.items():
            self.assertEqual(tomllib.loads((HERE.parent / root).read_text())["include"], [folder.removeprefix("coral/")])
            self.assertTrue(list((TOP / folder).glob("*.toml")), f"{folder} is empty: the tool would pass and judge nothing")

    def test_the_key_of_the_warm_lint_cache_reads_what_is_there(self):
        [read] = re.findall(r"^ *setup_rules=\$\((sed .*)\)  #", (HERE / "bar.sh").read_text(), re.M)
        said = subprocess.run(["bash", "-c", read], env={**os.environ, "ws": str(HERE.parent)}, capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(said, RULES.removeprefix("coral/"), "bar.sh, setup_rules: a change of the rules would leave the key as it is")
