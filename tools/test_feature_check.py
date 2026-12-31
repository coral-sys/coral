#!/usr/bin/env python3
"""Controls for tools/feature_check.py (the non-default feature build check), with real cargo on a tiny temporary
workspace (a few seconds; the first run compiles one small crate).

- The feature list is derived from cargo metadata: default and mutant are left out, oracle is kept (and so on
  the real workspace, the serving binary's coral-clean-serve:release-claim build is listed).
- --package picks the dependents' features that forward to a named crate (a serve edit picks a dependent's
  forwarding feature; an unrelated edit does not), limited by affected.py's selection with --base.
- Negative control: a crate whose `oracle` code does not compile, while its default build does, makes the script exit
  nonzero and name crate:feature; the same crate with the code fixed passes. Its feature `mutant`, under which a crate must
  fail to build, is not built.

Run: python3 coral/tools/test_feature_check.py
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feature_check  # noqa: E402

LIB = """pub fn plain() -> u32 { 1 }

#[cfg(feature = "oracle")]
pub fn oracle() -> u32 { BODY }

#[cfg(feature = "mutant")]
compile_error!("a planted control: never built by feature_check");
"""


class Derivation(unittest.TestCase):
    def test_excludes_default_and_mutant_and_keeps_oracle(self):
        feats = {"default": ["oracle"], "oracle": [], "mutant": [], "ring-word-control": [], "poison": []}
        self.assertEqual(feature_check.checked_features(feats), ["oracle", "poison", "ring-word-control"])

    def test_a_workspace_lists_its_release_claim_build(self):  # the build this check exists for
        ws = listing_workspace(self)
        listed = list_pairs(ws)
        self.assertIn("feat:release-claim", listed)
        self.assertIn("feat:oracle", listed)
        self.assertFalse([p for p in listed if p.split(":", 1)[1] in ("mutant", "default")], listed)

    def test_only_narrows_the_list(self):  # bar.sh's pre-merge run checks `--only release-claim`
        ws = listing_workspace(self)
        full, only = list_pairs(ws), list_pairs(ws, "--only", "release-claim")
        self.assertEqual(only, ["feat:release-claim"])
        self.assertEqual(only, [p for p in full if p.endswith(":release-claim")])
        self.assertLess(len(only), len(full))  # negative control: the filter drops the other features


def listing_workspace(case: unittest.TestCase) -> Path:
    """A one-crate workspace (a git repository, as affected.py needs) whose crate declares `release-claim`, another
    checked feature, a default and planted-control features: the listing tests' fixture, independent of which features
    the real workspace's crates happen to declare."""
    tmp = Path(tempfile.mkdtemp(prefix="test_feature_check.list."))
    case.addCleanup(shutil.rmtree, tmp)
    ws = tmp / "repo" / "coral"
    (ws / "tools").mkdir(parents=True)
    for name in ("feature_check.py", "affected.py"):
        shutil.copy(HERE / name, ws / "tools" / name)
    declared = "config/lint-rules/declared-reads.toml"  # affected.py reads WORKSPACE_WIDE from it
    (ws / declared).parent.mkdir(parents=True)
    shutil.copy(HERE.parent / declared, ws / declared)
    (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["feat"]\nresolver = "2"\n')
    (ws / "feat" / "src").mkdir(parents=True)
    (ws / "feat" / "src" / "lib.rs").write_text("pub fn plain() -> u32 { 1 }\n")
    (ws / "feat" / "Cargo.toml").write_text(
        '[package]\nname = "feat"\nversion = "0.1.0"\nedition = "2021"\npublish = false\n\n'
        '[features]\ndefault = []\noracle = []\nrelease-claim = []\nmutant = []\n')
    git = ["git", "-C", str(ws.parent), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(ws.parent)], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-qm", "base"], check=True)
    return ws


def list_pairs(ws: Path, *extra: str) -> list[str]:
    """`feature_check.py --all --list` on `ws`: its crate:feature pairs."""
    out = subprocess.run([sys.executable, str(ws / "tools" / "feature_check.py"), "--workspace", str(ws), "--all",
                          "--list", *extra], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return out.stdout.split()


def pkg(name: str, deps: list, features: dict) -> dict:
    return {"name": name, "features": features,
            "dependencies": [{"name": d, "rename": None} if isinstance(d, str) else {"name": d[0], "rename": d[1]}
                             for d in deps]}


class Forwarded(unittest.TestCase):
    """--package also picks each dependent feature that forwards to an edited crate, to a fixed point."""

    PKGS = [pkg("serve", [], {"dev-serve": [], "default": []}),
            pkg("toy", ["serve"], {"dev-serve": ["serve/dev-serve"], "plain": []}),
            pkg("weak", ["serve"], {"w": ["serve?/dev-serve"]}),
            pkg("opt", ["serve"], {"o": ["dep:serve"], "bare": ["serve"]}),
            pkg("ren", [("serve", "srv")], {"r": ["srv/dev-serve"], "mutant": ["srv/dev-serve"]}),
            pkg("chain", ["toy"], {"c": ["toy/dev-serve"], "own": ["c"], "p": ["toy/plain"]}),
            pkg("other", ["simt"], {"s": ["simt/x"]}),
            pkg("simt", [], {"x": []})]

    def test_forwards_in_every_form_and_through_dependents(self):
        self.assertEqual(feature_check.forwarded(self.PKGS, ["serve"]),
                         [("toy", "dev-serve"), ("weak", "w"), ("opt", "bare"), ("opt", "o"), ("ren", "r"),
                          ("chain", "c"), ("chain", "own")])

    def test_an_unrelated_edit_picks_nothing_of_serve(self):  # control
        self.assertEqual(feature_check.forwarded(self.PKGS, ["simt"]), [("other", "s")])

    def test_allowed_limits_the_dependents(self):  # --base: affected.py's selection (a parked crate stays out)
        self.assertEqual(feature_check.forwarded(self.PKGS, ["serve"], {"toy"}), [("toy", "dev-serve")])


class PackageOption(unittest.TestCase):
    """--package (tools/bar.sh's pre-merge features step): the named crates plus the dependent features forwarding to
    them; affected.py's selection only with --base, to limit those dependents."""

    def run_main(self, *args: str) -> tuple[int, list[str], bool]:
        got: dict = {"crates": None, "selected": False}

        def fake_selected(*_):
            got["selected"] = True
            return ["picked"]

        def fake_pairs(_ws, crates):
            got["crates"] = crates
            return []

        def fake_metadata(_ws):
            return [pkg("a", [], {"f": []}), pkg("b", [], {}), pkg("d", ["a"], {"g": ["a/f"]}),
                    pkg("picked", [], {})]

        orig = feature_check.selected, feature_check.pairs, feature_check.metadata
        feature_check.selected, feature_check.pairs = fake_selected, fake_pairs
        feature_check.metadata = fake_metadata
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                rc = feature_check.main(["--workspace", "/nonexistent", *args, "--list"])
        finally:
            feature_check.selected, feature_check.pairs, feature_check.metadata = orig
        got["listed"] = buf.getvalue().split()
        self.listed = got["listed"]
        return rc, got["crates"], got["selected"]

    def test_package_names_the_crates_and_skips_the_selection(self):
        rc, _, selected = self.run_main("--package", "a", "-p", "b", "--package", "a")
        self.assertEqual(rc, 0)
        self.assertEqual(self.listed, ["a:f", "d:g"])  # d's g forwards a/f
        self.assertFalse(selected)

    def test_package_with_base_keeps_only_the_selected_dependents(self):
        rc, _, selected = self.run_main("--package", "a", "--base", "HEAD~1")
        self.assertEqual(rc, 0)
        self.assertTrue(selected)  # affected.py's selection is ["picked"]: d is out
        self.assertEqual(self.listed, ["a:f"])

    def test_without_package_the_selection_runs(self):  # negative control: --base still selects edited plus dependents
        rc, crates, selected = self.run_main("--base", "HEAD~1")
        self.assertEqual(rc, 0)
        self.assertTrue(selected)
        self.assertEqual(crates, ["picked"])


class Batches(unittest.TestCase):
    """The cargo runs: every crate of one ALONE feature (release-claim) in one `cargo check`, so the shared crates under
    that configuration build once and cargo's build lock is taken once (separate runs would each first wait on
    the lock); every other feature alone."""

    def test_the_release_claim_crates_share_one_run_and_other_features_stay_alone(self):
        todo = [("boot", "release-claim"), ("boot", "oracle"), ("tests", "release-claim"), ("serve", "release-claim")]
        got = feature_check.batches(todo)
        self.assertEqual(got, [
            ([("boot", "release-claim"), ("tests", "release-claim"), ("serve", "release-claim")],
             ["-p", "boot", "-p", "tests", "-p", "serve", "--features",
              "boot/release-claim,tests/release-claim,serve/release-claim", "--all-targets", "--no-default-features"]),
            ([("boot", "oracle")], ["-p", "boot", "--features", "oracle", "--all-targets"])])

    def test_without_joint_every_pair_builds_alone(self):  # the full matrix (coral-main-tests' features job)
        got = feature_check.batches([("boot", "release-claim"), ("serve", "release-claim")], joint=False)
        self.assertEqual([g for g, _ in got], [[("boot", "release-claim")], [("serve", "release-claim")]])

    def test_one_crate_keeps_the_plain_form(self):  # negative control: no joint syntax for a single pair
        self.assertEqual(feature_check.batches([("serve", "release-claim")]),
                         [([("serve", "release-claim")],
                           ["-p", "serve", "--features", "release-claim", "--all-targets", "--no-default-features"])])

    def test_a_failed_joint_run_names_each_failing_pair_by_its_own_run(self):
        # negative control: a joint failure is attributed by running each pair alone; one that passes alone is not
        # named, and a joint failure no pair reproduces still fails, named as the joint run
        calls: list[list[str]] = []

        def fake_run(args: list[str]) -> int:
            calls.append(args)
            return 1 if ("tests/release-claim" in ",".join(args) or args[:2] == ["-p", "tests"]) else 0

        todo = [("boot", "release-claim"), ("tests", "release-claim")]
        self.assertEqual(feature_check.check(todo, fake_run), ["tests:release-claim"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(feature_check.check(todo, lambda a: 1 if len(a) > 6 else 0),
                         ["boot:release-claim+tests:release-claim (together only)"])


class Build(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="test_feature_check."))
        self.addCleanup(shutil.rmtree, self.tmp)
        ws = self.tmp / "repo" / "coral"
        (ws / "tools").mkdir(parents=True)
        for name in ("feature_check.py", "affected.py"):
            shutil.copy(HERE / name, ws / "tools" / name)
        declared = "config/lint-rules/declared-reads.toml"  # affected.py reads WORKSPACE_WIDE from it
        (ws / declared).parent.mkdir(parents=True)
        shutil.copy(HERE.parent / declared, ws / declared)
        (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["feat"]\nresolver = "2"\n')
        (ws / "feat" / "src").mkdir(parents=True)
        (ws / "feat" / "Cargo.toml").write_text(
            '[package]\nname = "feat"\nversion = "0.1.0"\nedition = "2021"\npublish = false\n\n'
            '[features]\ndefault = []\noracle = []\nmutant = []\n')
        self.ws = ws
        git = ["git", "-C", str(ws.parent), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(ws.parent)], check=True)
        self.write("missing_name")
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "base"], check=True)
        self.env = dict(os.environ, CARGO_TARGET_DIR=str(self.tmp / "target"))

    def write(self, body: str) -> None:
        (self.ws / "feat" / "src" / "lib.rs").write_text(LIB.replace("BODY", body))

    def run_check(self) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(self.ws / "tools" / "feature_check.py"), "--workspace",
                               str(self.ws), "--all"], capture_output=True, text=True, env=self.env, timeout=300)

    def test_broken_feature_code_fails_while_the_default_build_passes(self):  # negative control
        default = subprocess.run(["cargo", "check", "--manifest-path", str(self.ws / "Cargo.toml"), "-p", "feat",
                                  "--all-targets"], capture_output=True, text=True, env=self.env, timeout=300)
        self.assertEqual(default.returncode, 0, default.stderr)
        out = self.run_check()
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("FAILED: feat:oracle", out.stdout)
        self.assertIn("missing_name", out.stderr)  # the compiler's own error, not some other failure
        self.assertNotIn("feat:mutant", out.stdout + out.stderr)
        self.assertNotIn("planted control", out.stderr)

    def test_fixed_feature_code_passes(self):  # the positive twin
        self.write("2")
        out = self.run_check()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("result: 1 features of 1 crates", out.stdout)
        self.assertIn("all passed", out.stdout)


class GatedTargets(unittest.TestCase):
    """--required-features: every target with `required-features` is checked with exactly them on, one cargo run per
    crate and feature set (no other tier builds a target that needs two features, so it breaks unseen)."""

    PKGS = [
        {"name": "serve", "targets": [
            {"kind": ["lib"], "name": "serve"},
            {"kind": ["test"], "name": "cpu_toy", "required-features": ["dev-serve", "cpu-staged-device"]},
            {"kind": ["test"], "name": "e2e_http", "required-features": ["dev-e2e-session"]},
            {"kind": ["test"], "name": "plain"}, {"kind": ["test"], "name": "card", "required-features": ["only-by-run-sh"]},
            {"kind": ["test"], "name": "e2e_queue", "required-features": ["dev-e2e-session"]},
            {"kind": ["bin"], "name": "toy", "required-features": ["cpu-staged-device", "dev-serve"]}]},
        {"name": "oracle", "targets": [{"kind": ["test"], "name": "cpu_toy_oracle", "required-features": ["dev-serve"]}]},
        {"name": "quiet", "targets": [{"kind": ["lib"], "name": "quiet"}]},
    ]

    def test_groups_by_crate_and_feature_set(self):
        self.assertEqual(feature_check.gated_targets(self.PKGS), [
            ("serve", ["dev-serve", "cpu-staged-device"], [("test", "cpu_toy"), ("bin", "toy")]),
            ("serve", ["dev-e2e-session"], [("test", "e2e_http"), ("test", "e2e_queue")]),
            ("oracle", ["dev-serve"], [("test", "cpu_toy_oracle")])])

    def test_each_group_is_one_cargo_check_of_just_its_targets(self):
        args = [feature_check.gated_args(g) for g in feature_check.gated_targets(self.PKGS)]
        self.assertEqual(args[0], ["-p", "serve", "--features", "dev-serve,cpu-staged-device", "--test", "cpu_toy",
                                   "--bin", "toy"])
        self.assertEqual(args[2], ["-p", "oracle", "--features", "dev-serve", "--test", "cpu_toy_oracle"])

    def test_a_failing_group_fails_the_run_and_is_named(self):  # negative control
        calls = []
        with mock.patch.object(feature_check, "metadata", return_value=self.PKGS), \
                mock.patch.object(feature_check, "cargo_check",
                                  side_effect=lambda ws, a: calls.append(a) or (101 if "cpu_toy" in a else 0)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            rc = feature_check.main(["--workspace", ".", "--required-features"])
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), 3)
        self.assertIn("FAILED: serve[dev-serve,cpu-staged-device]", out.getvalue())
        self.assertIn("5 feature-gated targets in 3 runs", out.getvalue())

    def test_the_real_workspace_checks_every_target_with_required_features(self):
        pkgs = feature_check.metadata(HERE.parent)
        want = {(p["name"], t["name"], tuple(sorted(t["required-features"])))
                for p in pkgs for t in p["targets"] if t.get("required-features") and t["required-features"] != ["only-by-run-sh"]}
        got = {(c, n, tuple(sorted(f))) for c, f, ts in feature_check.gated_targets(pkgs) for _, n in ts}
        self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
