#!/usr/bin/env python3
"""ci_docs.py: which changes are pages alone, on this very tree and on small ones; and each fault of a page, planted, is named. (cargo, git, curl, npm.)"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_docs  # noqa: E402

WS = ci_docs.WS


def commit(ws: Path, files: dict[str, str | None], links: dict[str, str] | None = None) -> None:
    """Writes FILES (None: takes the file out) and LINKS into WS and commits them."""
    for name, text in files.items():
        if text is None:
            (ws / name).unlink()
            continue
        (ws / name).parent.mkdir(parents=True, exist_ok=True)
        (ws / name).write_text(text)
    for name, to in (links or {}).items():
        (ws / name).parent.mkdir(parents=True, exist_ok=True)
        (ws / name).symlink_to(to)
    if not (ws / ".git").exists():
        subprocess.run(["git", "init", "-q", str(ws)], check=True)
    subprocess.run(["git", "-C", str(ws), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(ws), "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", "commit", "-qm", "t"], check=True)


class Small(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.ws = Path(d.name).resolve()


class ThisTree(unittest.TestCase):
    def test_pages_alone(self):
        for paths in (["README.md"], ["docs/README.md", "docs/development.md"], ["std/README.md"], ["runtime/execution/README.md"], ["docs/a-new-page.md"], ["docs/assets/coral-pipeline.svg"],
                      [".agents/skills/commit/SKILL.md"]):
            with self.subTest(paths):
                self.assertEqual(ci_docs.why_code(paths), [])
                self.assertTrue(ci_docs.docs_only(paths))

    def test_more_than_pages(self):
        for path in ("core/spec/src/lib.rs", "Cargo.toml", ".github/workflows/ci.yml", "tools/public_ci/ci_docs.markdownlint-cli2.jsonc", ".claude/skills", "tests/fixtures/pictures/grey.png", "docs/../README.md", "LICENSE"):
            with self.subTest(path):
                self.assertFalse(ci_docs.docs_only([path]))
                self.assertFalse(ci_docs.docs_only(["README.md", path]))
        self.assertFalse(ci_docs.docs_only([]))

    def test_a_page_that_a_program_reads(self):
        for page, by in (("docs/guarantee/05-what-is-claimed.md", "cli/tests/target_pages.rs"), ("docs/guarantee/40-statement.md", "served_rules.rs"), ("trust/assumptions/kernel-contracts.md", "tests/plans/"),
                         ("docs/assets/pareto.svg", "declares"), ("tests/hardware/bench/repro/README.md", "declares"), ("tools/kernel-onboarding/README.md", "declares"),
                         ("tools/offline/kernel-verifiers/evidence/counts/h100.md", "declares")):
            with self.subTest(page):
                self.assertIn(by, " ".join(ci_docs.why_code([page, "README.md"])) + " ".join(ci_docs.readers(WS, [page]).values()))
                self.assertFalse(ci_docs.docs_only([page]))

    def test_no_page_that_the_crate_graph_reads_by_its_name_is_missed(self):
        """ci_plan.py's trees: a crate that compiles in or opens the very page. A whole folder that a crate names for its code says nothing of the pages in it."""
        import ci_plan
        import verify_plan
        meta = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=WS, capture_output=True, text=True, check=True).stdout)
        tree = ci_plan.for_tests(verify_plan.Tree(WS, meta), meta)
        exact = sorted({r for table in (tree.reads, tree.opens) for rs in table.values() for r in rs if ci_docs.PAGE.search(r)})
        self.assertGreater(len(exact), 2)
        self.assertEqual([p for p in exact if ci_docs.docs_only([p])], [])


class SmallTree(Small):
    CRATE = {"a/Cargo.toml": '[package]\nname = "a"\n', "a/README.md": "# A\n", "docs/x.md": "# X\n", "docs/y.md": "# Y\n"}

    def why(self, *paths):
        return " ".join(ci_docs.why_code(list(paths), self.ws))

    def test_a_readme_that_its_crate_compiles_in(self):
        commit(self.ws, {**self.CRATE, "a/src/lib.rs": '#![doc = include_str!("../README.md")]\n'})
        self.assertIn("a/src/lib.rs opens it", self.why("a/README.md"))
        self.assertEqual(self.why("docs/x.md"), "")

    def test_a_deleted_page_that_a_crate_still_reads(self):
        commit(self.ws, {**self.CRATE, "a/src/lib.rs": 'const X: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/x.md");\n'})
        self.assertEqual(self.why("docs/y.md"), "")
        commit(self.ws, {"docs/x.md": None, "docs/y.md": None})
        self.assertIn("a/src/lib.rs opens it", self.why("docs/x.md"))
        self.assertEqual(self.why("docs/y.md"), "")

    def test_a_comment_a_message_and_a_lint_read_nothing(self):
        commit(self.ws, {**self.CRATE, "a/src/lib.rs": '// see "../docs/x.md"\nconst S: &str = "the page docs/x.md says it; read it";\n', "tools/lint.py": 'PAGES = ["docs/x.md"]\n'})
        self.assertEqual(self.why("docs/x.md", "a/README.md"), "")

    def test_a_folder_whose_pages_a_test_takes(self):
        commit(self.ws, {**self.CRATE, "docs/in/z.md": "# Z\n", "a/tests/t.rs": 'const D: &str = "../docs";\nfn f(n: &str) -> bool { n.ends_with(".md") }\n'})
        self.assertIn("takes pages out of its folder", self.why("docs/x.md"))
        self.assertEqual(self.why("docs/in/z.md"), "")

    def test_a_page_by_the_name_of_a_link(self):
        commit(self.ws, {**self.CRATE, "a/src/lib.rs": 'const X: &str = include_str!("said.md");\n'}, {"a/src/said.md": "../../docs/x.md"})
        self.assertIn("a/src/lib.rs opens it", self.why("docs/x.md"))
        self.assertIn("no plain file", self.why("a/src/said.md"))

    def test_what_was_a_link_or_becomes_one(self):
        commit(self.ws, self.CRATE, {"docs/l.md": "x.md"})
        commit(self.ws, {"docs/l.md": None})
        self.assertIn("no plain file in HEAD^1", self.why("docs/l.md"))

    def test_a_declared_page_and_a_table_of_consumers(self):
        commit(self.ws, {**self.CRATE, "a/test_a.py": "# bar-reads: coral/docs/x.md coral/docs\n", "config/consumers/1.toml": '"coral/a/README.md" = ["a/t=t"]\n'})
        self.assertIn("declares", self.why("docs/x.md"))
        self.assertIn("declares", self.why("a/README.md"))
        self.assertEqual(self.why("docs/y.md"), "")

    def test_without_git_it_is_code(self):
        self.assertIn("not known", self.why("docs/x.md"))


@unittest.skipUnless(shutil.which("npm") or os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted", "NOT RUN: this machine has no npm; one that GitHub hosts has it, and there a missing one is red")
class Check(Small):
    """The real programs, fetched once, each fault by its own name."""
    TREE = {"README.md": "# Top\n\n[the guide](docs/guide.md#first-steps), [all](docs/)\n\n![the plan](docs/assets/plan.svg)\n", "docs/assets/plan.svg": "<svg/>\n", ".agents/skills/s/SKILL.md": "# S\n\n[top](../../../README.md)\n",
            "docs/guide.md": "# Guide\n\n## First steps\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n", "docs/other.md": "# Other\n\n[guide](guide.md)\n"}

    @classmethod
    def setUpClass(cls):
        cls.kept = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.kept.cleanup)
        cls.lychee, cls.markdownlint = ci_docs.fetch_lychee(Path(cls.kept.name)), ci_docs.fetch_markdownlint(Path(cls.kept.name))

    def said(self, change, links=None, tree=None):
        commit(self.ws, tree or self.TREE)
        commit(self.ws, change, links)
        with mock.patch.object(ci_docs, "fetch_lychee", lambda _: self.lychee), mock.patch.object(ci_docs, "fetch_markdownlint", lambda _: self.markdownlint):
            red, n = ci_docs.check(self.ws, self.ws)
        self.assertGreater(n, 1)
        return red

    def one(self, change, *words):
        red = self.said(change)
        self.assertEqual(len(red), 1, red)
        for w in words:
            self.assertIn(w, red[0])

    def test_a_change_of_words_and_a_new_linked_page(self):
        self.assertEqual(self.said({"docs/other.md": "# Other\n\n[guide](guide.md), and [new](new.md#a-part)\n", "docs/new.md": "# New\n\n## A part\n\n```sh\nls\n```\n"}), [])

    def test_a_page_goes_that_an_untouched_page_links(self):
        self.one({"docs/guide.md": None, "docs/other.md": "# Other\n"}, "README.md:3", "docs/guide.md")

    def test_a_heading_is_renamed(self):
        self.one({"docs/guide.md": self.TREE["docs/guide.md"].replace("First steps", "Begin")}, "README.md:3", "first-steps")

    def test_a_picture_is_missing(self):
        self.one({"docs/assets/plan.svg": None}, "README.md:5", "plan.svg")

    def test_a_link_of_a_skill(self):
        self.one({".agents/skills/s/SKILL.md": "# S\n\n[top](../../README.md)\n"}, ".agents/skills/s/SKILL.md:3")

    def test_a_table_is_broken(self):
        self.one({"docs/guide.md": self.TREE["docs/guide.md"] + "| 3 |\n"}, "docs/guide.md:8", "MD056")

    def test_white_space_at_a_lines_end(self):
        self.one({"docs/other.md": "# Other \n\n[guide](guide.md)\n"}, "docs/other.md:1", "trailing whitespace")

    def test_a_fence_that_is_not_closed(self):
        self.one({"docs/other.md": "# Other\n\n[guide](guide.md)\n\n```sh\nls\n"}, "docs/other.md:5", "never closed")

    def test_structure_is_asked_of_changed_pages_alone(self):
        self.assertEqual(self.said({"docs/other.md": "# Other\n\n[the guide](guide.md)\n"}, tree={**self.TREE, "docs/old.md": "# Old\n\n### Skips\n"}), [])

    def test_every_page_of_today_passes_and_the_list_of_odd_tables_is_not_too_long(self):
        self.assertEqual(ci_docs.structure(WS, self.markdownlint, ci_docs.pages_of(WS)), [])
        odd = set(ci_docs.ROWS_OVER_LINES)
        with mock.patch.object(ci_docs, "ROWS_OVER_LINES", ()):
            self.assertEqual({r.split(":")[0] for r in ci_docs.structure(WS, self.markdownlint, ci_docs.pages_of(WS))}, odd, "take a page that is mended out of the list")
        self.assertEqual(ci_docs.links(WS, self.lychee, ci_docs.pages_of(WS)), [])
        self.assertEqual([r for p in ci_docs.pages_of(WS) for r in ci_docs.fences(WS, p)], [])

    def test_a_page_of_somebody_else(self):
        self.assertEqual(self.said({"std/k/UPSTREAM.toml": "", "std/k/src/README.md": "# K\n\n[gone](gone.md)\n", "std/k/README.md": "# Ours\n"}), [])

    def test_a_dead_address_is_seen_by_the_nightly_alone(self):
        dead = "https://github.com/coral-sys/coral/blob/main/no-such-page.md"
        commit(self.ws, {"README.md": f"# Top\n\n[gone]({dead}), [there](https://github.com/coral-sys/coral)\n"})
        self.assertEqual(ci_docs.links(self.ws, self.lychee, ["README.md"]), [])
        red = ci_docs.links(self.ws, self.lychee, ["README.md"], ci_docs.OUTSIDE)
        self.assertEqual((len(red), dead in red[0]), (1, True), red)

    def test_a_tool_that_does_not_answer_is_red(self):
        with mock.patch.object(ci_docs, "LYCHEE", (ci_docs.LYCHEE[0], "0" * 64)), tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ci_docs.Fault, "another checksum"):
            ci_docs.fetch_lychee(Path(d))
        self.lychee, kept = Path("/bin/false"), self.lychee
        try:
            self.assertRegex(" ".join(self.said({"docs/other.md": "# Other\n"})), "lychee gave no answer")
        finally:
            self.lychee = kept

    def test_the_answer(self):
        commit(self.ws, self.TREE)
        commit(self.ws, {"docs/other.md": "# Other\n"})
        out = self.ws / "out" / "docs.json"
        begun = []

        def run(red, n):
            def check(ws, tools):
                begun.append(json.loads(out.read_text()))
                if red == "dead":
                    raise ci_docs.Fault("no page was found")
                return red, n
            with mock.patch.object(ci_docs, "WS", self.ws), mock.patch.object(ci_docs, "check", check), contextlib.redirect_stdout(io.StringIO()):
                return ci_docs.main(["check", "--answer", str(out)]), json.loads(out.read_text())
        head = subprocess.run(["git", "-C", str(self.ws), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(run([], 5), (0, {"job": "docs", "commit": head, "counts": {"suite docs": 5}, "wrong": []}))
        self.assertEqual(run(["a fault"], 5), (1, {"job": "docs", "commit": head, "counts": {"suite docs": 5}, "wrong": ["a fault"]}))
        self.assertEqual(run("dead", 0), (1, {"job": "docs", "commit": head, "counts": {}, "wrong": ["no page was found"]}))
        self.assertEqual({tuple(b["wrong"]) for b in begun}, {("it was cut before it ended",)})


if __name__ == "__main__":
    os.environ.pop("GIT_DIR", None)
    unittest.main()
