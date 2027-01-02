#!/usr/bin/env python3
"""The files of .github keep the rules of ci_workflows.py, and each rule refuses a planted breach by its own words; ci_verdict.py and ci_times.py too."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_times  # noqa: E402
import ci_verdict  # noqa: E402
import ci_workflows as rules  # noqa: E402
from test_pr_title import Title  # noqa: E402,F401  the test of pr-title.yml, which runs with these

RELEASE = """name: Release
on:
  workflow_dispatch:
permissions:
  contents: read
jobs:
  upload:
    runs-on: ubuntu-24.04
    environment: crates-io
    timeout-minutes: 350
    steps:
      - name: Upload
        env:
          CARGO_REGISTRY_TOKEN: ${{ secrets.CARGO_REGISTRY_TOKEN }}
        run: python3 upload.py
"""


class Files(unittest.TestCase):
    def test_the_files_keep_the_rules(self):
        self.assertEqual(rules.faults(*rules.files(HERE.parents[1])), [])

    def test_every_program_here_can_be_read(self):
        """ci_play.py is run by hand alone, so no other test would see it."""
        for p in (every := sorted(HERE.glob("*.py"))):
            ast.parse(p.read_text(), p.name)
        self.assertIn(HERE / "ci_play.py", every)

    def test_the_release_form_is_allowed(self):
        self.assertEqual(rules.faults({"release.yml": RELEASE}, {}), [])

    def test_dev_post_merge_triggers_disjoint_concurrency_and_no_release_triggers(self):
        workflows, actions = rules.files(HERE.parents[1])
        parsed = {name: rules.read(text) for name, text in workflows.items()}
        push_dev = []
        for name, flow in parsed.items():
            on = flow.get("on")
            if isinstance(on, dict) and isinstance(on.get("push"), dict) and "dev" in (on["push"].get("branches") or []):
                push_dev.append(name)
        self.assertEqual(sorted(push_dev), ["main.yml", "verify.yml"])
        self.assertEqual(set(parsed["release.yml"]["on"]), {"workflow_dispatch"})
        self.assertNotIn("push", parsed["nightly.yml"]["on"])
        self.assertEqual(parsed["folder.yml"]["on"], {"push": {"branches": ["main"]}})
        self.assertEqual(set(parsed["ci.yml"]["on"]), {"pull_request"})
        self.assertEqual(set(parsed["pr-title.yml"]["on"]), {"pull_request"})
        self.assertEqual(set(parsed["verify-crates.yml"]["on"]), {"workflow_call"})

        main_c = parsed["main.yml"]["concurrency"]
        self.assertEqual(main_c["cancel-in-progress"], "false")
        self.assertEqual(main_c["group"], "main-${{ github.ref }}-${{ github.run_id }}")
        eval_main = lambda ref, run_id: main_c["group"].replace("${{ github.ref }}", ref).replace("${{ github.run_id }}", str(run_id))  # noqa: E731
        self.assertNotEqual(eval_main("refs/heads/main", 42), eval_main("refs/heads/dev", 42))

        verify_c = parsed["verify.yml"]["jobs"]["verify"]["concurrency"]
        self.assertEqual(verify_c["cancel-in-progress"], "false")
        self.assertEqual(verify_c, rules.VERIFY_GROUP)
        eval_verify = lambda code, ref, run_id: f"verify-pages-{ref}-{run_id}" if not code else f"verify-{ref}"  # noqa: E731
        self.assertNotEqual(eval_verify(True, "refs/heads/main", 42), eval_verify(True, "refs/heads/dev", 42))
        self.assertNotEqual(eval_verify(False, "refs/heads/main", 42), eval_verify(False, "refs/heads/dev", 42))
        self.assertNotEqual(eval_verify(False, "refs/heads/dev", 42), eval_verify(True, "refs/heads/dev", 42))

        self.assertEqual(set(parsed["main.yml"]["jobs"]), {"plan", "style", "build", "tests", "main"})
        self.assertEqual(parsed["verify-crates.yml"]["jobs"]["plan"]["steps"][0]["with"]["ref"], "${{ github.ref }}")
        self.assertIn(rules.ON_MAIN, actions["actions/setup/action.yml"])


class Planted(unittest.TestCase):
    """Each case: one text of ci.yml, the setup or the release changed, and the words of the refusal."""

    def setUp(self):
        workflows, self.actions = rules.files(HERE.parents[1])
        self.ci, self.main = workflows["ci.yml"], workflows["main.yml"]

    def refused(self, words: str, old: str = "", new: str = "", more: dict | None = None):
        self.assertIn(old, self.ci)
        bad = rules.faults({"ci.yml": self.ci.replace(old, new, 1), **(more or {})}, self.actions)
        self.assertTrue(any(words in b for b in bad), f"{words!r} not in {bad}")

    def refused_main(self, words: str, old: str, new: str):
        self.assertIn(old, self.main)
        bad = rules.faults({"ci.yml": self.ci, "main.yml": self.main.replace(old, new, 1)}, self.actions)
        self.assertTrue(any(words in b for b in bad), f"{words!r} not in {bad}")

    def test_main_runs_for_every_push_and_is_never_cancelled_or_dropped(self):
        self.refused_main("without any filter", "    branches: [main, dev]\n", "    branches: [main, dev]\n    paths: [core]\n")
        self.refused_main("without any filter", "    branches: [main, dev]\n", "    branches: [main]\n")
        self.refused_main("without any filter", "  workflow_dispatch:\n", "  workflow_dispatch:\n  pull_request:\n")
        self.refused_main("only ci.yml and the title's check do", "  workflow_dispatch:\n", "  workflow_dispatch:\n  pull_request:\n")
        self.refused_main("no run of main is cancelled or dropped", "cancel-in-progress: false", "cancel-in-progress: true")
        self.refused_main("no run of main is cancelled or dropped", "group: main-${{ github.ref }}-${{ github.run_id }}", "group: main")
        self.refused_main("no run of main is cancelled or dropped", "group: main-${{ github.ref }}-${{ github.run_id }}", "group: main-${{ github.run_id }}")
        self.refused_main("no run of main is cancelled or dropped", "group: main-${{ github.ref }}-${{ github.run_id }}", "group: main-${{ github.ref }}")
        self.refused_main("jobs run at once", "  style:\n    needs: [plan]\n", "  style:\n    needs: [plan]\n    strategy:\n      max-parallel: 2\n")
        self.refused_main("jobs run at once", "  style:\n    needs: [plan]\n", "  style:\n    needs: [plan]\n    strategy:\n      fail-fast: false\n")
        self.refused_main("does not hold the plan against the answers", "ci_stages.py verdict", "ci_stages.py plan")
        self.refused_main("does not need every", "needs: [plan, style, ", "needs: [plan, ")
        self.refused_main("a right to write", "      actions: read ", "      actions: write ")
        self.refused_main("the name Main is one job's", "  style:\n", "  style:\n    name: Main\n")

    def test_triggers(self):
        for new in ("  pull_request:\n    paths: [core]\n", "  pull_request:\n    paths-ignore:\n      - docs\n", "  pull_request:\n    types: [labeled]\n", ""):
            with self.subTest(new):
                self.refused("without any filter", "  pull_request:\n", new)
        self.refused("only ci.yml and the title's check do", more={"nightly.yml": RELEASE.replace("  workflow_dispatch:\n", "  workflow_dispatch:\n  pull_request:\n")})
        self.refused("main's rights", "  pull_request:\n", "  pull_request_target:\n")

    def test_names(self):
        self.refused("jobs with the name CI", "    name: CI\n", "    name: Checks done\n")
        self.refused("the name CI is one job's", "  check:\n", "  check:\n    name: CI\n")
        self.refused("the name CI is one job's", more={"nightly.yml": RELEASE.replace("  upload:\n", "  ci:\n")})
        self.refused("the name Main belongs to", more={"nightly.yml": RELEASE.replace("  upload:\n", "  main:\n")})
        self.refused("not known before", "  check:\n", "  check:\n    name: ${{ github.actor }}\n")

    def test_the_last_job(self):
        self.refused("does not need every", "needs: [quick, ", "needs: [")
        self.refused("is not `if: always()`", "    if: always()\n")
        self.refused("is not `if: always()`", "    if: always()\n    runs-on", "    if: success()\n    runs-on")
        self.refused("does not end by ci_verdict", "ci_verdict.py", "ci_verdict.py || true")
        self.refused("has an `if`", "  check:\n", "  check:\n    if: github.actor != 'x'\n")
        self.refused("lets a failure through", "  check:\n", "  check:\n    continue-on-error: true\n")
        self.refused("lets a failure through", "      - name: The edited crates\n", "      - name: The edited crates\n        continue-on-error: true\n")

    def test_what_a_push_starts_beside_main_runs_one_at_a_time(self):
        text = rules.files(HERE.parents[1])[0]["folder.yml"]
        for old, new in (("group: kept-folder", "group: kept-folder-${{ github.sha }}"), ("cancel-in-progress: false", "cancel-in-progress: true"), ("    branches: [main]\n", "    branches: [main, x]\n"), ("  group: kept-folder\n", "")):
            with self.subTest(new):
                self.assertIn(old, text)
                self.refused("with one concurrency group for all its runs", more={"folder.yml": text.replace(old, new, 1)})

    def test_rights_and_machines(self):
        self.refused("permissions at the top", "  contents: read\n", "  contents: write\n")
        self.refused("permissions at the top", "permissions:\n  contents: read\n")
        self.refused("a right to write", "  check:\n", "  check:\n    permissions:\n      contents: write\n")
        self.refused("a right to write", "  check:\n", "  check:\n    permissions: write-all\n")
        self.refused("runs-on is not", "runs-on: ubuntu-24.04", "runs-on: [self-hosted, x]")
        self.refused("no timeout", "    timeout-minutes: 10\n")
        self.refused("a request's older run ends", "cancel-in-progress: true", "cancel-in-progress: false")
        self.refused("a request's older run ends", "group: ci-${{ github.ref }}", "group: ci")
        self.refused("not for the public", "# What a pull", "# On self-hosted: what a pull")

    def test_actions(self):
        self.refused("by its full commit", "@3d3c42e5aac5ba805825da76410c181273ba90b1", "@v7")
        self.refused("by its full commit", "actions/checkout@", "somebody/checkout@")
        self.refused("no version behind", " # v7.0.1")
        self.refused("persist-credentials", "          persist-credentials: false\n", "")
        self.refused("in the text of a script", "run: tools/fmt_check.sh", "run: echo ${{ github.head_ref }}; tools/fmt_check.sh")

    def test_the_cache_is_saved_by_main_alone(self):
        name = "actions/setup/action.yml"
        text = self.actions[name]
        for old, new in ((" && github.ref == 'refs/heads/main'", ""), (rules.ON_MAIN, rules.ON_MAIN + " || github.event_name == 'pull_request'"), ("actions/cache/restore@", "actions/cache/save@")):
            with self.subTest(new):
                self.assertIn(old, text)
                bad = rules.faults({"ci.yml": self.ci}, {name: text.replace(old, new, 1)})
                self.assertTrue(any("it saves a cache" in b for b in bad), bad)

    def test_the_secret(self):
        line = "          CARGO_REGISTRY_TOKEN: ${{ secrets.CARGO_REGISTRY_TOKEN }}\n"
        for words, text in {
            "in the env of one step": RELEASE.replace("jobs:\n", "env:\n  CARGO_REGISTRY_TOKEN: ${{ secrets.CARGO_REGISTRY_TOKEN }}\njobs:\n"),
            "in the env of one step: jobs": RELEASE.replace("    steps:\n", "    env:\n      CARGO_REGISTRY_TOKEN: ${{ secrets.CARGO_REGISTRY_TOKEN }}\n    steps:\n"),
            "with the environment": RELEASE.replace("    environment: crates-io\n", ""),
            "stands in 2 steps": RELEASE + "      - name: Again\n        env:\n" + line + "        run: x\n",
            "is not CARGO_REGISTRY_TOKEN": RELEASE.replace("secrets.CARGO_REGISTRY_TOKEN", "toJSON(secrets)"),
            "started by hand": RELEASE.replace("  workflow_dispatch:\n", "  workflow_dispatch:\n  push:\n"),
        }.items():
            with self.subTest(words):
                self.refused(words, more={"release.yml": text})
        self.refused("in the env of one step", "NEEDS: ${{ toJSON(needs) }}", "NEEDS: ${{ secrets.X }}")
        self.refused("stands outside", "          NEEDS: ${{ toJSON(needs) }}\n", line)

    def test_a_form_that_is_not_read_is_refused(self):
        for new in ("  clippy: &x\n", "  check:\n    runs-on: ubuntu-24.04\n    runs-on: x\n", "  check:\n      \"runs-on\": x\n", "\tclippy:\n"):
            with self.subTest(new):
                self.refused("not read", "  check:\n", new)


class Verdict(unittest.TestCase):
    def ask(self, text: str) -> tuple[int, str]:
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"}
        p = subprocess.run([sys.executable, str(HERE / "ci_verdict.py")], env={**env, "NEEDS": text}, capture_output=True, text=True)
        return p.returncode, p.stdout

    def test_only_success_is_green(self):
        self.assertEqual(self.ask(json.dumps({"a": {"result": "success", "outputs": {}}, "b": {"result": "success"}}))[0], 0)
        for r in ("failure", "cancelled", "skipped", "", None):
            with self.subTest(r):
                code, said = self.ask(json.dumps({"a": {"result": "success"}, "b": {"result": r}}))
                self.assertEqual(code, 1)
                self.assertIn(f"b: {r}  <- RED", said)
                self.assertNotIn("a: success  <- RED", said)

    def test_nothing_asked_is_red(self):
        for text in ("", "{}", "[]", "null", '{"a": 1}'):
            with self.subTest(text):
                self.assertEqual(self.ask(text)[0], 1)


class Times(unittest.TestCase):
    def test_what_changed_is_newer_than_the_build(self):
        with tempfile.TemporaryDirectory() as d:
            root, target = Path(d, "tree"), Path(d, "target")
            root.mkdir(), target.mkdir()
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for n in ("same", "edited"):
                (root / n).write_text(n)
                os.utime(root / n, (1000, 1000))
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            self.assertEqual(ci_times.put_back(root, target), (0, 2))
            (root / "edited").write_text("new")
            for n in ("same", "edited"):  # a new clone
                os.utime(root / n, (2000, 2000))
            self.assertEqual(ci_times.put_back(root, target), (1, 2))
            self.assertEqual([(root / n).stat().st_mtime for n in ("same", "edited")], [1000, 2000])
            self.assertEqual(json.loads((target.parent / ci_times.CHANGED).read_text()), ["edited"])


if __name__ == "__main__":
    unittest.main()
