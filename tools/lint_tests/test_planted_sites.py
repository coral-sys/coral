"""Lint controls: classes PlantedSites and ManualAnchors (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from lint_harness import Base, Tree, crate_path, tools

LINT_SH = Path(__file__).resolve().parents[1] / "lint.sh"
MANUAL_SITES = Path(__file__).resolve().parents[1] / "manual_sites.py"

MEMORY = crate_path("coral-collections", "src/lib.rs")


MANIFEST = crate_path("coral-kernel-manifest", "src/lib.rs")


class PlantedSites(Base):
    """lint.sh's sites step (`cargo verus-mutants list --planted-only`): the controls in the source and the files of
    config/planted-faults/ are the same list, and each is written so that a control run compiles it. The refusals are asked for on a
    workspace of one crate ([`Tree.one_crate`]), and the last test asks for the whole tree."""

    def setUp(self):
        super().setUp()
        self.t = Tree.one_crate(Path(self._tmp.name) / "coral", MANIFEST)

    def plant(self, name: str, file: str = MANIFEST, cfg: str = 'all(feature = "mutant", coral_mut = "{}")') -> None:
        self.t.append(file, f"\n#[cfg({cfg.format(name)})]\nfn planted_here() {{}}\n")

    def entry(self, name: str) -> None:
        self.t.write(f"config/planted-faults/PF-coral-kernel-manifest.{name}.toml",
                     f'[planted_features.expect]\n"PF-coral-kernel-manifest.{name}" = "{MANIFEST}::planted_here"\n')

    def refused(self, *words: str) -> None:
        r = self.t.planted_sites()
        self.assertNotEqual(r.returncode, 0, r.stdout)
        for w in words:
            self.assertIn(w, r.stdout + r.stderr)
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_a_file_without_its_control_is_refused(self):
        # Negative control: the control's cfg is gone from the source, its file stayed.
        self.entry("mut-lint-planted-gone")
        self.refused("PF-coral-kernel-manifest.mut-lint-planted-gone names no planted control")

    def test_a_control_no_run_compiles_is_refused(self):
        # Negative controls: a control in a test file, and one in a crate without the feature `mutant`, as a serving root is,
        # which may have no feature at all. (A switch that turns on a dependency's is tools/test_publish.py's.)
        root = "engines/shared/planted-root/src/lib.rs"
        self.t.new_crate("engines/shared/planted-root", "coral-planted-root")
        self.entry("mut-lint-planted-in-test")
        self.t.write(crate_path("coral-kernel-manifest", "tests/planted_here.rs"), "")
        self.plant("mut-lint-planted-in-test", crate_path("coral-kernel-manifest", "tests/planted_here.rs"))
        self.plant("mut-lint-planted-no-switch", root)
        self.refused("tests/planted_here.rs", root, "mutant")

    def test_a_control_in_another_form_is_refused(self):
        # Negative control: the value alone, which Cargo does not see, would select the defect without `mutant`.
        self.entry("mut-lint-planted-alone")
        self.plant("mut-lint-planted-alone", cfg='coral_mut = "{}"')
        self.refused(MANIFEST)

    def test_a_control_outside_the_source_whose_place_changed_is_refused_by_name(self):
        # A control kept in its own file as an edit: found once, it needs nothing in the source. When the code that it edits
        # changes, it is refused by its name: it never does nothing in silence.
        name = "PF-coral-kernel-manifest.mut-lint-outside"
        table = f'planted_features.expect."{name}"'
        self.t.append(MANIFEST, "\nfn lint_outside(n: u64) -> bool {\n    n > 4\n}\n")
        self.t.write(f"config/planted-faults/{name}.toml",
                     f'[{table}]\nsite = "{MANIFEST}::lint_outside"\n[[{table}.edit]]\nfile = "{MANIFEST}"\n'
                     'fn = "lint_outside"\nreplace = "n > 4"\nwith = "true"\n')
        r = self.t.planted_sites()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.t.edit(MANIFEST, "\n    n > 4\n", "\n    4 < n\n")
        self.refused(f"control {name}", "found 0")

    def test_a_planted_control_without_a_site_is_refused(self):
        # Negative control: a control in the source with no `config/planted-faults/<control id>.toml` entry fails before any build.
        self.plant("mut-lint-planted-no-site")
        r = self.t.planted_sites()
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertIn("PF-coral-kernel-manifest.mut-lint-planted-no-site has no expect entry", r.stdout + r.stderr)
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_the_small_tree_is_sound(self):  # so each refusal above is the plant's
        r = self.t.planted_sites()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PF-coral-kernel-manifest.", r.stdout)

    def test_every_planted_control_has_a_site(self):
        r = Tree.shared().planted_sites()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class ManualAnchors(Base):
    # lint.sh's sites step also runs `cargo verus-mutants list --manual-only`: every manual mutant's replace text occurs
    # exactly once in its file (inside its `fn`, when it names one), compared as Rust tokens. A change that
    # splits such a line in two would turn main's manual gate red; this check refuses it before merge, in under a second.
    FILE = MEMORY
    LINE = "const LINT_PLANTED_ANCHOR: u8 = 1;"
    MUTANT = (f'\n[[manual_mutant]]\nid = "M-planted-anchor"\nfile = "{MEMORY}"\n'
              'replace = "LINT_PLANTED_ANCHOR: u8 = 1"\nwith = "LINT_PLANTED_ANCHOR: u8 = 2"\n'
              '[manual_mutant.oracle]\nkind = "test"\ncommand = ["true"]\n')
    SCOPED = "fn lint_scoped_a() {\n    let planted = 1;\n}\nfn lint_scoped_b() {}\n"

    def anchors_with(self, copies: int):
        """The anchor check on a planted manual mutant whose replace text is in its file `copies` times."""
        self.t.append(self.FILE, f"\n{self.LINE}\n" * copies)
        self.t.append(".verus-mutants.toml", self.MUTANT)
        return self.t.manual_anchors()

    def fn_scoped_anchors(self, function: str, replace: str):
        """The anchor check on a manual mutant scoped to `function`, whose text is in lint_scoped_a only."""
        self.t.append(self.FILE, "\n" + self.SCOPED)
        self.t.append(".verus-mutants.toml", (
            f'\n[[manual_mutant]]\nid = "M-planted-scoped"\nfile = "{self.FILE}"\nfn = "{function}"\n'
            f'replace = "{replace}"\nwith = "let planted = 2;"\n'
            '[manual_mutant.oracle]\nkind = "test"\ncommand = ["true"]\n'))
        return self.t.manual_anchors()

    def test_every_manual_mutant_finds_its_anchor_once(self):
        for r in (self.t.manual_anchors(), self.anchors_with(1)):
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_manual_mutant_whose_anchor_is_gone_or_duplicated_is_refused(self):
        # Negative control: the code under the mutant moved, or a second copy of its text makes the mutant ambiguous.
        for copies in self.cases((0, 2)):
            with self.subTest(copies=copies):
                r = self.anchors_with(copies)
                self.assertNotEqual(r.returncode, 0, r.stdout)
                self.assertIn(f"manual mutant M-planted-anchor expected 1 occurrence(s), found {copies}", r.stdout + r.stderr)
                print(f"  [{self._testMethodName}] rejected as expected")

    def sites_step(self):
        """lint.sh's own `sites_check`, on the planted tree and without a base."""
        text = LINT_SH.read_text()
        i = text.index("sites_check() {")
        script = text[i:text.index("\n}\n", i) + 3] + "sites_check\n"
        return subprocess.run(["bash", "-uo", "pipefail", "-c", script], capture_output=True, text=True,
                              env={**os.environ, "vm": tools()["VERUS_MUTANTS"], "here": str(MANUAL_SITES.parent), "ws": str(self.t.root), "base": ""})

    def test_the_step_names_every_manual_mutant_that_is_refused(self):
        # Three that the tool refuses, each for another reason, and a right one between them. The tool alone ends at the first.
        self.t.append(self.FILE, f"\n{self.LINE}\n{self.SCOPED}")
        entry = ('\n[[manual_mutant]]\nid = "M-planted-{}"\nfile = "{}"\n{}replace = "{}"\nwith = "x"\n'
                 '[manual_mutant.oracle]\nkind = "test"\ncommand = ["true"]\n')
        self.t.append(".verus-mutants.toml", entry.format("gone", self.FILE, "", "LINT_NOWHERE: u8 = 1") + entry.format("right", self.FILE, "", "LINT_PLANTED_ANCHOR: u8 = 1")
                      + entry.format("moved", self.FILE, 'fn = "lint_scoped_b"\n', "let planted = 1;") + entry.format("no-file", "core/lint_no_such_file.rs", "", "x"))
        alone = self.t.manual_anchors()
        self.assertNotEqual(alone.returncode, 0)
        self.assertEqual(len([x for x in ("gone", "moved", "no-file") if f"M-planted-{x}" in alone.stderr]), 1, alone.stderr)
        r = self.sites_step()
        self.assertEqual(r.returncode, alone.returncode, r.stdout + r.stderr)  # as red as the tool, whatever is told behind it
        for name, says in (("gone", "found 0"), ("moved", "in fn lint_scoped_b, found 0"), ("no-file", "lint_no_such_file.rs")):
            line = next((x for x in r.stderr.splitlines() if x.startswith(f"manual fault M-planted-{name}: ")), "")
            self.assertIn(says, line, r.stderr)
        self.assertNotIn("M-planted-right", r.stderr)
        self.assertIn("3 manual faults are refused", r.stderr)
        self.assertEqual(list(self.t.root.glob(".verus-mutants.asked-*")), [])
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_a_scoped_manual_mutant_matches_by_tokens_inside_its_fn(self):
        # Whitespace differs from the file (`let planted=1 ;`): the text still matches, as tokens.
        r = self.fn_scoped_anchors("lint_scoped_a", "let planted=1 ;")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_scoped_manual_mutant_whose_text_is_in_another_fn_is_refused(self):
        # Negative control: the text exists in the file, but not in the function the mutant names.
        r = self.fn_scoped_anchors("lint_scoped_b", "let planted = 1;")
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertIn("manual mutant M-planted-scoped expected 1 occurrence(s) in fn lint_scoped_b, found 0; outside it",
                      r.stdout + r.stderr)
        print(f"  [{self._testMethodName}] rejected as expected")
