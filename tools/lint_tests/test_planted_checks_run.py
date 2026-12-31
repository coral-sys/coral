"""Lint controls: class PlantedChecksRun (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

from lint_harness import Base, crate_path, link_files, module_of, pristine, pristine_all, rule_of, siblings, vla_cmd

RULE = "planted-checks-run"
CONFIG = "config/lint-rules/planted-checks-run.toml"
SIMULATED_RULE = "simulated-checks-run"  # the same of the three crates of tests/ that hold proofs or trusted code
TESTER_RULE = "tester-checks-run"  # the same of tools/tester-facts, with the programs of tests/ as entry points
ALLOW = f"// verus-lint: allow({RULE})"
PROGRAM = "tests/planted-program"  # a crate of the controls' own: the fake driver, which has such programs, depends on 88 crates
HOME = crate_path("coral-collections", "src/planted_check.rs")
# A check with a planted control in its body, verified like Coral's own checks.
CHECK = """
verus! {
/// A planted check: refuses `n <= 4`; its planted control accepts everything.
pub fn planted_orphan_ok(n: u64) -> (r: bool)
    ensures r == (n > 4),
{
    #[cfg(not(all(feature = "mutant", coral_mut = "mut-planted-orphan")))]
    let r = n > 4;
    #[cfg(all(feature = "mutant", coral_mut = "mut-planted-orphan"))]
    let r = true;
    r
}
}
"""


# Features a shipped build turns on (not planted, development or test code).
SHIPPED_FEATURES = ("release-claim",)

class PlantedChecksRun(Base):
    """config/lint-rules/planted-checks-run.toml (kind planted_controls_reached): an exec function that carries a planted
    control (a value of the cfg `coral_mut`, or an expected refusal site in config/planted-faults/) runs from an entry point through code
    outside tests; an allow comment that keeps a check out may only be removed (one that keeps out no finding is refused,
    and so is a new one against the base)."""

    def planted_run_findings(self) -> list[str]:
        return [e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e and e not in pristine_all()]

    def test_an_uncalled_check_is_refused(self):
        # Negative control: `window_region_ok`'s shape, a verified check with a planted control and no caller.
        self.t.write(HOME, CHECK)
        self.only_vla(RULE, "::planted_orphan_ok: exec function guarded by planted control `mut-planted-orphan` "
                            "never runs outside tests: nothing calls it")

    def test_a_control_kept_outside_the_source_guards_the_function_it_changes(self):
        # The same check with its control in the control's own file, and refused in a lemma: nothing in the source says that
        # the check is guarded, and no site names it.
        lemma = "/// What the check decides.\nproof fn lemma_planted_orphan(n: u64) { }\n"
        clean = re.sub(r"    #\[cfg\(not.*\n(.*\n)    #\[cfg\(all.*\n.*\n", r"\1", CHECK).replace("pub fn planted", lemma + "pub fn planted", 1)
        self.assertNotIn("coral_mut", clean)
        self.t.write(HOME, clean)
        self.assertEqual(self.planted_run_findings(), [])
        control = "PF-coral-collections.mut-planted-orphan"
        self.t.plants_only = True  # the new file names the planted check and nothing else
        table = f'planted_features.expect."{control}"'
        self.t.write(f"config/planted-faults/{control}.toml",
                     f'[{table}]\nsite = "{HOME}::lemma_planted_orphan"\n[[{table}.edit]]\nfile = "{HOME}"\n'
                     'fn = "planted_orphan_ok"\nreplace = "let r = n > 4;"\nwith = "let r = true;"\n')
        self.only_vla(RULE, f"::planted_orphan_ok: exec function guarded by planted control `{control}` "
                            "never runs outside tests: nothing calls it")

    def test_a_check_only_tests_call_is_refused(self):
        # Negative control: a test calling the check does not make the server run it.
        self.t.write(HOME, CHECK)
        self.t.write(crate_path("coral-collections", "tests/planted_check.rs"),
                     "#[test]\nfn planted_check_refuses() {\n"
                     "    assert!(!coral_collections::planted_check::planted_orphan_ok(3));\n}\n")
        self.only_vla(RULE, "::planted_orphan_ok: exec function guarded by planted control `mut-planted-orphan` "
                            "never runs outside tests: only test code calls it")

    def test_a_check_only_the_premise_checker_calls_is_refused(self):
        # Negative control: tests/premise-checker is test code in its `src/` too (verus-lint.toml, test_files), so its call
        # does not make the server run the check.
        self.t.write(HOME, CHECK)
        self.t.write(crate_path("coral-premise-checker", "src/bin/planted_check.rs"),
                     "fn main() {\n    let _ = coral_collections::planted_check::planted_orphan_ok(5);\n}\n")
        self.only_vla(RULE, "::planted_orphan_ok: exec function guarded by planted control `mut-planted-orphan` "
                            "never runs outside tests: only test code calls it")

    def test_a_check_only_a_program_of_tests_calls_is_refused(self):
        # Negative control: the `main` of a program under tests/ is no entry point of the server (`test_callers`).
        self.t.write(HOME, CHECK)
        self.t.new_crate(PROGRAM, "coral-planted-program", [crate_path("coral-collections")], {
            "src/main.rs": "fn main() {\n    let _ = coral_collections::planted_check::planted_orphan_ok(5);\n}\n"})
        self.only_vla(RULE, "::planted_orphan_ok: exec function guarded by planted control `mut-planted-orphan` "
                            "never runs outside tests: only test code calls it")

    def test_a_new_crate_of_tests_is_test_code_whatever_its_name(self):
        # Negative control: names that begin as those of the three crates which another rule judges.
        for name in self.cases(("simple-x", "blob", "simulated-disk")):
            with self.subTest(name):
                self.t.reset()
                self.t.write(HOME, CHECK)
                self.t.new_crate(f"tests/{name}", f"coral-{name}", [crate_path("coral-collections")], {
                    "src/main.rs": "fn main() {\n    let _ = coral_collections::planted_check::planted_orphan_ok(5);\n}\n"})
                self.only_vla(RULE, "never runs outside tests: only test code calls it")

    def test_a_check_in_a_crate_of_tests_that_holds_proofs_has_to_run(self):
        # Negative control: a check that nothing calls, and one that only a test calls.
        test = "\n#[cfg(test)]\nmod t {\n    #[test]\n    fn runs() {\n        assert!(super::planted_orphan_ok(5));\n    }\n}\n"
        for crate, more, why in self.cases([(c, *w) for c in ("coral-simulated-driver", "coral-simulated-backend", "coral-block-diffusion-plugins") for w in (("", "nothing calls it"), (test, "only test code calls it"))]):
            with self.subTest(crate, why=why):
                self.t.reset()
                self.t.write(crate_path(crate, "src/planted_check.rs"), CHECK + more)
                self.only_vla(SIMULATED_RULE, "::planted_orphan_ok: exec function guarded by planted control `mut-planted-orphan` never runs outside tests: " + why)

    def test_a_check_of_the_testers_facts_has_to_run_in_a_program(self):
        # No check of tools/tester-facts has a control, so the server's rule leaves none of it out (an `exclude` that spares nothing is a finding) and names one there
        # beside the tester's own rule. Negative control: a check there that nothing calls.
        said = "::planted_orphan_ok: exec function guarded by planted control `mut-planted-orphan` never runs outside tests: "
        found = lambda: [e for e in self.t.vla(rules=siblings(TESTER_RULE)) if e not in pristine_all()]  # noqa: E731
        self.t.write(crate_path("coral-tester-facts", "src/planted_check.rs"), CHECK)
        errs = found()
        self.assertEqual(sorted(rule_of(e) for e in errs), sorted((RULE, TESTER_RULE)), errs)
        self.assertTrue(all(said + "nothing calls it" in e for e in errs), errs)
        # The `main` of a program under tests/ calls it: the tester's rule is content, the server's is not.
        self.t.new_crate(PROGRAM, "coral-planted-program", [crate_path("coral-tester-facts")], {
            "src/main.rs": "fn main() {\n    let _ = coral_tester_facts::planted_check::planted_orphan_ok(5);\n}\n"})
        errs = found()
        self.assertEqual([rule_of(e) for e in errs], [RULE], errs)
        self.assertIn(said + "only test code calls it", errs[0])

    def test_a_check_run_only_through_an_uncalled_function_is_refused(self):
        # Negative control: `check_record_tables`'s shape, a planted twin whose one caller nothing calls.
        self.t.write(HOME, """
verus! {
#[cfg(not(all(feature = "mutant", coral_mut = "mut-planted-rows")))]
fn planted_rows_exec(n: u64) -> (r: bool)
    ensures r == (n > 4),
{
    n > 4
}

/// Planted control (`mut-planted-rows`): every row passes.
#[cfg(all(feature = "mutant", coral_mut = "mut-planted-rows"))]
fn planted_rows_exec(n: u64) -> (r: bool)
    ensures r == (n > 4),
{
    true
}

/// A planted table check nothing calls.
pub fn planted_record_tables(n: u64) -> (r: bool)
    ensures r == (n > 4),
{
    planted_rows_exec(n)
}
}
""")
        self.only_vla(RULE, "::planted_rows_exec: exec function guarded by planted control `mut-planted-rows` never "
                            "runs outside tests: its callers run only from `planted_record_tables`")

    def test_an_expected_site_is_judged(self):
        # Negative control: the control's defect is planted elsewhere; its expected refusal site is this check.
        self.t.write(HOME, "\nverus! {\n/// A planted check.\npub fn planted_site_ok(n: u64) -> (r: bool)\n"
                           "    ensures r == (n > 4),\n{\n    n > 4\n}\n}\n")
        self.t.plants_only = True  # the new file names the planted check and nothing else
        self.t.write("config/planted-faults/PF-coral-collections.mut-planted-site.toml",
                     '[planted_features.expect]\n"PF-coral-collections.mut-planted-site" = '
                     f'"{HOME}::planted_site_ok"\n')
        self.only_vla(RULE, "::planted_site_ok: exec function guarded by planted control "
                            "`PF-coral-collections.mut-planted-site` never runs outside tests: nothing calls it")

    def test_a_call_that_the_server_lost_is_refused(self):
        # The serving loop calls the MI210's session through the trait `BatchExecutor`. Its two calls that send a record are taken away: the
        # trait's implementations still name the session's own, and nothing that runs calls them.
        self.t.whole = True
        for call in ("h.submit_batch(", "h.wait_and_maybe_submit("):
            self.t.edit(module_of("coral-server-worker", call), call, "lost(")
        errs = "\n".join(self.planted_run_findings())
        # `submit_plan` has no planted control of its own: those of a record that is sent stand in `submit_rows`, which it alone calls.
        for check in ("ExecutionState::submit_rows", "RunningSession::submit_batched_requests"):
            self.assertIn(f"::{check}: exec function guarded by planted control", errs)

    def test_a_check_main_calls_passes(self):
        # Must pass: one shipped caller, a binary's `main`.
        self.t.write(HOME, CHECK)
        self.t.write(crate_path("coral-collections", "src/bin/planted_check.rs"),
                     "fn main() {\n    let _ = coral_collections::planted_check::planted_orphan_ok(5);\n}\n")
        self.assertEqual(self.planted_run_findings(), [])

    def test_a_method_call_reaches_inherent_methods_only_in_crates_it_depends_on(self):
        # `Emit::admit`'s shape: an inherent method with a planted control in one crate, and a same-named `.f` call in a
        # binary of coral-collections, which does not depend on it. The call cannot name that method.
        method_src = ("pub struct PlantedGate;\nimpl PlantedGate {\n    pub fn planted_admit(&self) -> bool {\n"
                      "        #[cfg(all(feature = \"mutant\", coral_mut = \"mut-planted-admit\"))]\n        return true;\n        false\n    }\n}\n")
        caller_src = "fn main() {\n    let g = Other;\n    let _ = g.planted_admit();\n}\n"
        self.t.write(crate_path("coral-kernel-manifest", "src/planted_gate.rs"), method_src)
        self.t.write(crate_path("coral-collections", "src/bin/planted_gate.rs"), caller_src)
        self.only_vla(RULE, "::PlantedGate::planted_admit: exec function guarded by planted control "
                            "`mut-planted-admit` never runs outside tests: nothing calls it")
        # Must pass: the same call from a binary of the method's own crate.
        self.t.write(crate_path("coral-kernel-manifest", "src/bin/planted_gate.rs"), caller_src)
        self.assertEqual(self.planted_run_findings(), [])

    def test_a_stale_allow_comment_is_refused(self):
        # Negative control: a comment above a function that has no planted control keeps out no finding.
        self.t.write(HOME, f"\n{ALLOW}: planted\npub fn planted_plain(n: u64) -> bool {{\n    n > 4\n}}\n")
        self.only_vla(RULE, "allow comment for `planted-checks-run` keeps out no finding")

    def allowed(self, root) -> list[dict]:
        """The findings of the rule that allow comments keep out in the tree at `root`."""
        r = subprocess.run([*vla_cmd(), "--config", str(root / "verus-lint.toml"), "--workspace", str(root),
                            "--format", "json", "--rule", RULE, "--allowed"], capture_output=True, text=True)
        self.assertIn(r.returncode, (0, 1), r.stderr)
        return json.loads(r.stdout)

    def allowed_in_part(self) -> tuple[list[dict], list[dict]]:
        """allowed() of the part of the tree that the plant reaches (Tree.part), before the plant and with it."""
        with tempfile.TemporaryDirectory(prefix="part-", dir=self.t.root.parent) as tmp:
            roots = [Path(tmp) / "before", Path(tmp) / "after"]
            part = self.t.part(siblings(RULE))
            link_files(pristine(), roots[0], part.files)
            link_files(self.t.root, roots[1], part.files | self.t.touched)
            return self.allowed(roots[0]), self.allowed(roots[1])

    def test_a_new_allow_comment_is_refused_against_the_base(self):
        # Negative control: on the real config, a comment that keeps out a check the base does not list, or a root it
        # does not have, is refused (cap_delta's closed-by-default allow ratchet, which lint.sh's ast gate runs with a
        # base); removing a comment passes.
        import cap_delta  # tools/cap_delta.py: test_lint.py runs from tools/, so it is on sys.path
        text = (self.t.root / CONFIG).read_text()
        top = (self.t.root / "verus-lint.toml").read_text()

        def cfg(rule: str, found: list[dict]) -> dict:
            return cap_delta.with_allowed(cap_delta.config_of(top, [(CONFIG, rule)]), found)

        self.t.write(HOME, CHECK.replace("pub fn planted_orphan_ok", f"{ALLOW}: planted\npub fn planted_orphan_ok"))
        self.assertEqual(self.planted_run_findings(), [])  # the comment keeps the finding out, so only the ratchet sees it
        before, after = self.allowed_in_part()
        base, grown = cfg(text, before), cfg(text, after)
        errs = cap_delta.allow_ratchet(grown, base)
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn(f"allow entry `planted_orphan_ok` in {HOME} is new", errs[0])
        self.assertEqual(cap_delta.allow_ratchet(base, grown), [])
        rooted = text.replace("dev_features = ", 'roots = ["*"]\ndev_features = ', 1)
        self.assertTrue(any("key `roots` changes" in e for e in cap_delta.allow_ratchet(cfg(rooted, before), base)))

    def test_the_rule_reads_the_controls_and_every_feature_is_classified(self):
        self.assert_planted_features_classified()

    def assert_planted_features_classified(self) -> None:
        # The rule reads the cfg that names the controls, and their switch as development code, so neither the controls'
        # code nor what only the switch gates is a shipped caller.
        import tomllib
        rule = tomllib.loads((self.t.root / CONFIG).read_text())["ast"]["rules"][RULE]
        ast = tomllib.loads((self.t.root / "verus-lint.toml").read_text())["ast"]
        self.assertEqual(rule["cfg_key"], "coral_mut")
        self.assertIn("mutant", rule["dev_features"])
        declared = set()
        for manifest in self.t.root.rglob("Cargo.toml"):
            if "target" in manifest.parts or manifest == self.t.root / crate_path("coral-std", "Cargo.toml"):
                continue  # the facade of the standard library holds no code that a feature could gate (hygiene.py, crate-features)
            declared |= set(tomllib.loads(manifest.read_text()).get("features", {})) - {"default"}

        def matches(f: str, globs) -> bool:
            return any(f == g or (g.endswith("*") and f.startswith(g[:-1])) for g in globs)

        # Every workspace feature is classified: development (dev_features), test ([ast]
        # test_features) or shipped (SHIPPED_FEATURES: the trusted FFI crates' strict mode, `release-claim`, which a
        # shipped build turns on). An unclassified feature's code would count as a shipped caller; classify it.
        known = [*rule["dev_features"], *ast.get("test_features", []), *SHIPPED_FEATURES]
        self.assertEqual(sorted(f for f in declared if not matches(f, known)), [])

    def unserved(self, features: list[str]) -> list[str]:
        """The features among these that a served build would take: tools/served_rustc.sh's one list does not refuse them."""
        text = (Path(__file__).resolve().parents[1] / "served_rustc.sh").read_text()
        refused = re.search(r"^PLANTED_FEATURES='([^']*)'$", text, re.M)[1].split()
        return [f for f in features if not any(f == r or (r.endswith("*") and f.startswith(r[:-1])) for r in refused)]

    def test_a_served_build_refuses_every_development_feature(self):
        # So a new feature that is for tests or proofs alone cannot be forgotten there: the test above makes its author classify it, and
        # this one asks for its name in the served build's list.
        import tomllib
        rule = tomllib.loads((self.t.root / CONFIG).read_text())["ast"]["rules"][RULE]
        self.assertEqual(self.unserved(rule["dev_features"]), [])
        self.assertEqual(self.unserved(["mutant", "peeks"]), ["peeks"])  # negative control: one that the list lacks

    def test_an_unclassified_feature_is_refused(self):
        # Negative control: a crate feature that no list classifies fails the classification above.
        self.t.write("std/planted-features/Cargo.toml",
                     '[package]\nname = "planted-features"\n\n[features]\nhidden-shipped = []\n')
        with self.assertRaises(AssertionError) as caught:
            self.assert_planted_features_classified()
        self.assertIn("hidden-shipped", str(caught.exception))
