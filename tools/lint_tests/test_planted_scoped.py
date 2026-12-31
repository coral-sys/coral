"""Lint controls: class PlantedScoped (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

from lint_harness import WS, cargo_coral, real_cargo, tools

# A stand-in for `cargo verus` (every other cargo call, `cargo metadata`, is logged with its directory and goes to the
# real cargo): it logs
# "<subcommand> <module or whole> <control>" and prints what Verus would for each fixture control. The control is the
# value of `--cfg 'coral_mut=".."'`, read only beside `--features mutant`; without the feature the call is refused. A build that
# exits 0 leaves Cargo's record of it, the slot the runner forgets, where a real one does: under verus-partial/ for `focus`.
#   mut-in-a   refused in a.rs::fa, which module `a` holds
#   mut-trait  refused at the trait's ensures in b.rs::fb, but only while Verus verifies the impl in module `a`
#              (verifying `b` alone is clean): the refusal is in another module than its site's
#   mut-gone   refused nowhere (a dead control)
#   any other  fails with its output of UNREFUSED, which refuses nothing
STUB_CARGO = r"""#!/bin/bash
[ "$1" = verus ] || { echo "$PWD :: $*" >> "$CARGO_LOG_FILE"; exec "$REAL_CARGO" "$@"; }
sub=$2 on= f= m=whole prev=
for a in "$@"; do
  case "$prev" in --features) on=$a ;; --verify-module) m=$a ;; --cfg) f=${a#coral_mut=\"} f=${f%\"} ;; esac
  prev=$a
done
[ "$on" = mutant ] || { echo "error: --features mutant is missing: $*"; exit 1; }
echo "$sub $m ${f:-baseline}" >> "$STUB_LOG"
refuse() { echo "error: postcondition not satisfied"; echo "  --> $1:1:1"; echo "verification results:: 2 verified, 1 errors"; exit 1; }
clean() {
  slot=$CARGO_TARGET_DIR/verus-partial/debug/.fingerprint/app-0123456789abcdef
  [ "$sub" = focus ] || slot=$CARGO_TARGET_DIR/debug/.fingerprint/app-fedcba9876543210
  [ -n "${STUB_NO_SLOT:-}" ] || { mkdir -p "$slot"; echo '{"features":"[\"mutant\"]"}' > "$slot/lib-app.json"; }
  [ -n "${STUB_REPLAY:-}" ] || echo "verification results:: 3 verified, 0 errors"
  exit 0
}
[ -n "$f" ] || { [ -z "${STUB_SLOW:-}" ] || sleep 60; clean; }
case "$f" in
  mut-in-a) { [ "$m" = whole ] || [ "$m" = a ]; } && refuse app/src/a.rs; clean ;;
  mut-trait) { [ "$m" = whole ] || [ "$m" = a ]; } && refuse app/src/b.rs; clean ;;
  mut-gone) clean ;;
esac
cat "$STUB_OUT/$f"; exit 1
"""

# Failures that refuse nothing: what `cargo verus` prints, and how verus-mutants must report the control.
AT_SITE = "\n  --> app/src/a.rs:1:1\n"
UNREFUSED = {
    "mut-bad-argument": ("error: unexpected argument '--features' found\n", "infrastructure-failure"),
    "mut-ill-typed": (f"error[E0308]: mismatched types{AT_SITE}", "killed-elsewhere"),
    # Verus counts the limit among its errors; since 0.2026.12.27 it writes it with a small letter.
    "mut-solver-limit": (f"error: function body check: resource limit (rlimit) exceeded; consider rerunning with `--profile` for more details{AT_SITE}"
                         "verification results:: 2 verified, 1 errors\n", "timeout"),
    "mut-solver-limit-as-before": (f"error: function body check: Resource limit (rlimit) exceeded{AT_SITE}"
                                   "verification results:: 2 verified, 1 errors\n", "timeout"),
    # An error with words that the tool does not know, and a refusal that Verus did not live to count.
    "mut-unknown-words": (f"error: a sentence of tomorrow{AT_SITE}verification results:: 2 verified, 1 errors\n", "infrastructure-failure"),
    "mut-cut-off": (f"error: postcondition not satisfied{AT_SITE}", "infrastructure-failure"),
    "mut-nothing-ran": ("verification results:: 0 verified, 0 errors\n", "infrastructure-failure"),
    "mut-other-function": ("error: assertion failed\n  --> app/src/b.rs:1:1\n"
                           "verification results:: 2 verified, 1 errors\n", "killed-elsewhere"),
}
SITES = {"mut-in-a": "app/src/a.rs::fa", "mut-trait": "app/src/b.rs::fb", "mut-gone": "app/src/a.rs::fa",
         **{f: "app/src/a.rs::fa" for f in UNREFUSED}}


def planted_settings() -> str:
    """Coral's own [planted_features] table and its profiles, as .verus-mutants.toml has them (up to [verification]),
    so the fixture runs the commands the bar runs."""
    text = (WS / ".verus-mutants.toml").read_text()
    start = text.index("[planted_features]")
    return text[start:text.index("\n[verification]", start)] + "\n"


class PlantedScoped(unittest.TestCase):
    """The pre-merge controls step's `cargo coral mutate --planted-profile premerge` (tools/bar.sh) on a one-crate
    fixture with the pinned verus-mutants and a stand-in for `cargo verus` (about 2 s): the profile verifies the
    control's package with `cargo verus focus`, first only its expected site's module, and anything but a refusal at
    the site there verifies the whole package, whose verdict stands. A run that names no profile runs the
    same commands."""

    def fixture(self, features: list[str]) -> tuple[Path, Path, dict[str, str]]:
        """A directory with the one-crate workspace `fx` and the stand-in, and the environment that runs it."""
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fx, stub = tmp / "fx", tmp / "stub"
        files = {
            "Cargo.toml": '[workspace]\nmembers = ["app"]\nresolver = "2"\n',
            "app/Cargo.toml": '[package]\nname = "app"\nversion = "0.0.0"\nedition = "2021"\n\n[features]\nmutant = []\n',
            "app/src/lib.rs": "pub mod a;\npub mod b;\n",
            "app/src/a.rs": "pub fn fa() {}\n" + "".join(
                f'#[cfg(all(feature = "mutant", coral_mut = "{f}"))]\npub fn planted_{i}() {{}}\n'
                for i, f in enumerate(features)),
            "app/src/b.rs": "pub fn fb() {}\n",
            ".verus-mutants.toml": planted_settings() + "\n[planted_features.expect]\n"
                                   + "".join(f'"PF-app.{f}" = "{SITES[f]}"\n' for f in features),
        }
        for rel, text in files.items():
            (fx / rel).parent.mkdir(parents=True, exist_ok=True)
            (fx / rel).write_text(text)
        stub.mkdir()
        (stub / "cargo").write_text(STUB_CARGO)
        (stub / "cargo").chmod(0o755)
        for f, (text, _) in UNREFUSED.items():
            (stub / f).write_text(text)
        # CARGO_NET_OFFLINE: every cargo call verus-mutants makes resolves the dependency-free fixture alone.
        env = dict(os.environ, CARGO_TARGET_DIR=str(tmp / "target"), REAL_CARGO=real_cargo(),
                   STUB_LOG=str(tmp / "ran.log"), STUB_OUT=str(stub),
                   CARGO_LOG_FILE=str(tmp / "cargo.log"), CARGO_NET_OFFLINE="true",
                   PATH=os.pathsep.join([str(stub), os.path.dirname(tools()["VERUS_MUTANTS"]), os.environ["PATH"]]))
        env.pop("CARGO", None)
        return tmp, fx, env

    def run_controls(self, features: list[str], profile: bool, name: str = "premerge",
                     **stub: str) -> tuple[int, str, list[str]]:
        exe = cargo_coral()
        tmp, fx, env = self.fixture(features)
        env.update(stub)
        args = [exe, "coral", "--workspace", str(fx), "mutate"]
        if profile:
            args += ["--planted-profile", name]
        for f in features:
            args += ["--mutant", f"PF-app.{f}"]
        r = subprocess.run(args, capture_output=True, text=True, env=env, cwd=fx)
        out = r.stdout + r.stderr
        ran = (tmp / "ran.log").read_text().splitlines() if (tmp / "ran.log").exists() else []
        summary = fx / "target/verus-mutants/summary.json"
        results = json.loads(summary.read_text())["results"] if summary.exists() else []
        self.outcomes = {r["mutant"]["replacement"]: r["outcome"] for r in results}
        # Every other cargo call (at least `cargo verus-mutants`) ran in the fixture and named no path in coral: none
        # reads coral's workspace, whose resolution needs every dependency in the runner's registry cache.
        calls = (tmp / "cargo.log").read_text().splitlines() if (tmp / "cargo.log").exists() else []
        self.assertTrue(calls, out)
        for call in calls:
            cwd, _, argv = call.partition(" :: ")
            self.assertTrue(Path(cwd).resolve().is_relative_to(fx.resolve()), call)
            self.assertNotIn(str(WS), argv, call)
        return r.returncode, out, ran

    def test_a_refusal_in_the_sites_module_passes_on_that_module_alone(self):
        rc, out, ran = self.run_controls(["mut-in-a"], profile=True)
        self.assertEqual(rc, 0, out)
        self.assertEqual(ran, ["focus whole baseline", "focus a mut-in-a"], out)

    def test_a_refusal_checked_in_another_module_falls_back_to_the_whole_package(self):
        # The site is b.rs::fb, but Verus reports it only while verifying module a: scoped to b it is clean.
        rc, out, ran = self.run_controls(["mut-trait"], profile=True)
        self.assertEqual(rc, 0, out)
        self.assertEqual(ran, ["focus whole baseline", "focus b mut-trait", "focus whole mut-trait"], out)
        self.assertIn("verifying the whole package", out)

    def test_a_dead_control_fails_after_the_fallback(self):  # negative control: a scoped miss never passes
        rc, out, ran = self.run_controls(["mut-gone"], profile=True)
        self.assertNotEqual(rc, 0, out)
        self.assertEqual(ran, ["focus whole baseline", "focus a mut-gone", "focus whole mut-gone"], out)
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_a_run_that_refused_nothing_is_never_a_refusal(self):
        # Negative controls (a cargo argument in the wrong place, or the solver's limit at the site, may look like a
        # refusal): each fails the run and is reported as what happened.
        want = {f: outcome for f, (_, outcome) in UNREFUSED.items()}
        for profile in (True, False):
            rc, out, _ = self.run_controls([*UNREFUSED, "mut-in-a"], profile=profile)
            self.assertNotEqual(rc, 0, out)
            self.assertEqual(self.outcomes, {**want, "mut-in-a": "killed-by-proof"}, out)
        print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def test_a_build_the_runner_cannot_forget_is_no_verdict(self):
        # Negative controls: Cargo does not see the cfg, so a build that exits 0 answers for every later control of the
        # package. The run fails when it verified nothing (an old result replayed) and when its record is not found.
        for stub, why in (({"STUB_REPLAY": "1"}, "verification results"), ({"STUB_NO_SLOT": "1"}, "slot")):
            rc, out, ran = self.run_controls(["mut-in-a"], profile=True, **stub)
            self.assertNotEqual(rc, 0, out)
            self.assertIn(why, out)
            self.assertEqual(ran, ["focus whole baseline"], out)  # stopped at the baseline: no control ran
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_run_control_accepts_only_a_refusal_at_the_named_function(self):  # tools/run_control.sh, a worker's own run
        _, fx, env = self.fixture(["mut-in-a", "mut-gone", *UNREFUSED])
        env["VERUS_MUTANTS"] = tools()["VERUS_MUTANTS"]

        self.whole = ""

        def run(*pairs: str) -> tuple[int, list[str]]:
            r = subprocess.run(["bash", str(WS / "tools/run_control.sh"), "--workspace", str(fx), *pairs],
                               capture_output=True, text=True, env=env, cwd=fx)
            self.whole = r.stdout + r.stderr
            return r.returncode, [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("run_control: ")]

        rc, said = run("mut-in-a", "fa")
        self.assertEqual((rc, len(said)), (0, 2), said)
        self.assertIn("left to main: the proofs of the crates below", said[1])
        self.assertIn("mut-in-a: REFUSED (killed-by-proof)", said[0])
        # negative controls: a dead control, each failure that refuses nothing, and a function its entry does not name
        want = {f: f"{'NOT REFUSED THERE' if o == 'killed-elsewhere' else 'DID NOT RUN'} ({o})"
                for f, (_, o) in UNREFUSED.items()}
        want["mut-gone"] = "NOT REFUSED: it verifies (survived)"
        rc, said = run("mut-in-a", "fa", *(x for f in want for x in (f, "fa")))
        self.assertNotEqual(rc, 0, said)
        for f, why in want.items():
            self.assertTrue(any(f"PF-app.{f}: {why}" in ln for ln in said), (f, why, said))
        self.assertIn("\n  log: " + UNREFUSED["mut-bad-argument"][0], self.whole)  # one that did not run shows its log's end
        self.assertNotIn("  log: error: assertion failed", self.whole)  # one that ran does not
        rc, said = run("mut-in-a", "fb")
        self.assertEqual((rc, said), (2, ["run_control: mut-in-a at fb: its entry names ['app/src/a.rs::fa']"]))
        print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def test_run_control_takes_the_clean_proof_and_a_full_machine_is_not_judged(self):
        """A full machine did not end the clean proof in 540 s, twice on 29 December. No fault was judged, and the runs ended red like one that was not refused."""
        tmp, fx, env = self.fixture(["mut-in-a", "mut-gone"])
        (tmp / "ci").mkdir(), (tmp / "proofs").mkdir()
        (tmp / "ci/clean_proof.py").write_text("import os, sys\nopen(os.environ['STUB_ASKED'], 'w').write(' '.join(sys.argv[1:]))\nprint(os.environ['STUB_SAYS'])\nsys.exit(int(os.environ['STUB_RC']))\n")
        env |= {"VERUS_MUTANTS": tools()["VERUS_MUTANTS"], "STUB_ASKED": str(tmp / "asked")}
        proofs = {"CORAL_PROOFS": str(tmp / "proofs")}

        def run(*controls: str, **more: str) -> tuple[int, list[str], list[str]]:
            (tmp / "ran.log").write_text("")
            with open(tmp / "wrote", "w") as log:
                r = subprocess.run(["bash", "-c", 'echo first; bash "$@"', "-", str(WS / "tools/run_control.sh"), "--workspace", str(fx), *(x for c in controls for x in (c, "fa"))],
                                   stdout=log, stderr=subprocess.STDOUT, env={**{k: v for k, v in env.items() if k != "CORAL_PROOFS"}, **more}, cwd=fx)
            self.wrote = (tmp / "wrote").read_text()
            return r.returncode, [ln for ln in self.wrote.splitlines() if ln.startswith("run_control: ")], (tmp / "ran.log").read_text().splitlines()

        rc, said, ran = run("mut-in-a", **proofs, STUB_RC="0", STUB_SAYS="CLEAN app 2 kept from abc now")
        self.assertIn("\nCLEAN app 2 kept from abc now\n", self.wrote)  # in a file, as a run's log is one: `tee /dev/stderr` opened it anew there, and these lines were lost
        self.assertEqual((rc, said[0], ran), (0, "run_control: PF-app.mut-in-a: REFUSED (killed-by-proof) postcondition", ["focus a mut-in-a"]), said)
        self.assertEqual((tmp / "asked").read_text(), f"--store {tmp}/proofs --workspace {fx} --tool {env['VERUS_MUTANTS']} app")
        rc, said, ran = run("mut-in-a", "mut-gone", **proofs, STUB_RC="0", STUB_SAYS="CLEAN app 2 kept from abc now")
        self.assertEqual((rc, "focus whole baseline" in ran), (1, False), said)  # a kept clean proof makes no fault refused
        late = "run_control: PF-app.mut-in-a: NOT JUDGED: machine ({})".format
        rc, said, ran = run("mut-in-a", **proofs, STUB_RC="4", STUB_SAYS="NOT JUDGED app: machine: its clean proof did not end in 540 s")
        self.assertEqual((rc, said, ran), (4, [late("the clean proof of its crate did not end in its time")], []))  # nothing was planted
        rc, said, ran = run("mut-in-a", **proofs, STUB_RC="1", STUB_SAYS="BROKEN app: Verus did not accept the clean code")
        self.assertEqual((rc, ran, "NOT JUDGED" in " ".join(said)), (1, [], False))
        rc, said, ran = run("mut-in-a", **proofs, STUB_RC="3", STUB_SAYS="UNKNOWN app: no Verus")
        self.assertEqual((rc, ran), (0, ["focus whole baseline", "focus a mut-in-a"]), said)  # the tool proves it itself
        config = fx / ".verus-mutants.toml"
        config.write_text(config.read_text() + "\n[verification]\nbaseline_timeout_seconds = 2\n")
        rc, said, ran = run("mut-in-a", STUB_SLOW="1")  # no store: the tool's own clean proof, on a full machine
        self.assertEqual((rc, said, ran), (4, [late("the clean proof did not end in the tool's time for it")], ["focus whole baseline"]))
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_a_run_that_names_no_profile_is_as_fast(self):  # `verus build` also proves every dependency: 1,365 s for eleven controls that take 174 s so
        rc, out, ran = self.run_controls(["mut-in-a", "mut-trait"], profile=False)
        self.assertEqual(rc, 0, out)
        self.assertEqual(ran, ["focus whole baseline", "focus a mut-in-a", "focus b mut-trait", "focus whole mut-trait"], out)
        settings = tomllib.loads(planted_settings())["planted_features"]
        self.assertEqual({k: settings[k] for k in settings["profiles"]["premerge"]}, settings["profiles"]["premerge"])

    def test_the_verified_profile_runs_no_baseline(self):
        # tools/bar.sh's premerge-verified profile, for a package its Verus step verified in this run: the same
        # commands, and the baseline only echoes (no `cargo verus` run before the control)
        rc, out, ran = self.run_controls(["mut-in-a", "mut-trait"], profile=True, name="premerge-verified")
        self.assertEqual(rc, 0, out)
        self.assertEqual(ran, ["focus a mut-in-a", "focus b mut-trait", "focus whole mut-trait"], out)
        self.assertIn("verified by the bar's Verus step in this run", out)

    def test_the_verified_profile_still_fails_a_dead_control(self):  # negative control: no baseline, same verdict
        rc, out, ran = self.run_controls(["mut-gone"], profile=True, name="premerge-verified")
        self.assertNotEqual(rc, 0, out)
        self.assertEqual(ran, ["focus a mut-gone", "focus whole mut-gone"], out)
        print(f"  [{self._testMethodName}] rejected as expected")
