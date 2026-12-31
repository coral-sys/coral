"""Lint controls: class ApiSafetyShapes (run by tools/test_lint.py; shared harness in lint_harness.py). What the crates that ask for check-api-safety
do not write, since Verus refuses it far from its cause: config/lint-rules/no-question-mark-under-api-safety.toml and derived-eq-under-api-safety.toml."""

from __future__ import annotations

import subprocess
import tomllib
from fnmatch import fnmatch

import hygiene
from lint_harness import WS, Base, crate_path

MARK, EQ = "no-question-mark-under-api-safety", "derived-eq-under-api-safety"
ROOT = "engines/planted/card-session"
SEAM = crate_path("coral-runtime-executor", "src/seam.rs")


class ApiSafetyShapes(Base):
    def test_a_question_mark_is_refused_in_each_crate_that_asks(self):
        for file in self.cases([crate_path(name, "src/lib.rs") for name in ("coral-runtime-executor", "coral-runtime-root-session", "coral-shared-mi210")]):
            with self.subTest(file):
                self.t.append(file, "fn planted(x: Option<u8>) -> Option<u8> { let y = x?; Some(y) }\n")
                self.only_vla(MARK, f"{file}:")

    def test_a_root_that_comes_later_is_judged_by_its_place(self):
        self.t.new_crate(ROOT, "coral-planted-session", files={"src/lib.rs": "fn planted(x: Option<u8>) -> Option<u8> { Some(x?) }\n"})
        self.only_vla(MARK, f"{ROOT}/src/lib.rs:1")

    def test_a_question_mark_elsewhere_and_in_a_word_passes(self):  # positive control
        self.t.append(crate_path("coral-runtime-serving", "src/lib.rs"), "fn planted(x: Option<u8>) -> Option<u8> { Some(x?) }\n")
        self.t.append(crate_path("coral-runtime-root-session", "src/lib.rs"), '// is it so?\nfn planted() -> &\'static str { "is it so?" }\n#[cfg(test)]\nmod planted { fn t(x: Option<u8>) -> Option<u8> { Some(x?) } }\n')
        self.assertEqual([e for e in self.new_findings((MARK,)) if MARK in e], [])

    def test_a_derived_partial_eq_is_refused(self):
        for file, text in self.cases([
            (crate_path("coral-runtime-root-session", "src/lib.rs"), "#[derive(Debug, PartialEq, Eq)]\npub struct Planted(u8);\n"),
            (f"{ROOT}/src/lib.rs", "vstd::prelude::verus! {\n#[derive(PartialEq)]\npub enum Planted { A }\n}\n"),
            (crate_path("coral-shared-mi210", "src/lib.rs"), "#[cfg_attr(debug_assertions, derive(core::cmp::PartialEq))]\nstruct Planted;\n"),
        ]):
            with self.subTest(file):
                self.t.append(file, text) if (self.t.root / file).exists() else self.t.new_crate(ROOT, "coral-planted-session", files={"src/lib.rs": text})
                self.only_vla(EQ, f"{file}:")

    def test_a_crate_that_names_ne_and_other_derives_pass(self):  # positive control: Verus takes a derive in any module of a crate that names `ne` once
        self.assertIn("PartialEq>::ne", (self.t.root / SEAM).read_text())
        self.t.append(SEAM, "#[derive(PartialEq)]\nstruct Planted;\nmod planted { #[derive(PartialEq)] struct Planted; }\n")
        self.t.append(crate_path("coral-runtime-root-session", "src/lib.rs"), "#[derive(Debug, Default)]\nstruct Planted;\n")
        self.t.append(crate_path("coral-runtime-serving", "src/lib.rs"), "#[derive(PartialEq)]\nstruct Planted;\n")
        self.assertEqual([e for e in self.new_findings((EQ,)) if EQ in e], [])

    def test_the_rules_hold_every_crate_that_asks(self):
        """The tool chooses by folder and reads no manifest: a crate that asks at another place would be judged by neither rule."""
        want = [f"{place}/**" for place in hygiene.PLAIN_CALLERS_MAY_USE]
        for rule in (MARK, EQ):
            self.assertEqual(tomllib.loads((WS / f"config/lint-rules/{rule}.toml").read_text())["ast"]["rules"][rule]["include"], want)
        manifests = subprocess.run(["git", "ls-files", "*Cargo.toml"], cwd=WS, capture_output=True, text=True, check=True).stdout.split()
        ask = [f.rpartition("/")[0] for f in manifests if tomllib.loads((WS / f).read_text()).get("package", {}).get("metadata", {}).get("coral", {}).get("check-api-safety")]
        self.assertGreaterEqual(len(ask), 6)
        self.assertEqual([d for d in ask if not any(fnmatch(f"{d}/x", g) for g in want)], [])
