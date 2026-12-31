"""tools/needs_sign.py: a change of what the build and the judge take in asks, by its content, and says why. Run by tools/test_bar.py.

Here: the toolchain files, what makes a crate a part of the compiler or gives its library another's name, the source of such a crate when the
server is built with it, the judge of vacuous lemmas with its two lists and what runs it, which crates a sweep of main verifies, the image that Verus runs in, and the reference model. test_bar_needs_sign.py has the rest of the manifests, the build scripts and cargo's config. Each case is one change of a small
repository; the cases that must not ask are beside those that must."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bar_harness import HERE

import needs_sign

# Built, not written out: a tool's name in a test makes the bar run the whole file at each edit of that tool.
JUDGE, NIGHTLY = (f"ci/{x}_verdict.py" for x in ("vacuity", "mutants"))
LEFT_OUT, UNDECIDED = (f"ci/mutants_{x}.tsv" for x in ("not_in_build", "undecided"))
RUNS, PROBES = ".github/workflows/coral-main-" + "probes.yml", needs_sign.PROBES
DISK = "disk_" + "guard.py"
SWEEP, CHOICE = ".github/workflows/coral-main-" + "verus.yml", "ci/select_" + "crates.py"
NOTHING, ASKED_BY = "ci/vacuity_" + "judged.py", ".github/workflows/coral-vacuity-" + "judged.yml"  # whether a run judged anything, and what runs that check
FIRST, RESULTS = "coral/tools/" + "affected.py", "coral/tools/" + "verus_results.py"
PLAN, RECIPE, NAMES, INSIDE = "ci/main_" + "verus_plan.py", "ci/verus-oracle/" + "Dockerfile", "ci/" + "image.sh", "ci/in-" + "image.sh"
MACRO, LOW, MAKES, FAR, TESTS = (f"coral/std/{x}/src/lib.rs" for x in ("macro", "low", "makes", "far", "tests"))  # the last two are not in the server
SHOP = "coral/std/shop/Cargo.toml"
MODELS = "coral/std/models/"
GRAPH, EDGES, SETTINGS = MODELS + "llama31/src/lib.rs", "coral/plan/schema/src/graph.rs", MODELS + "configs/llama31_8b.config.json"
PLANNER = "coral/std/planners/lm/src/"
BUILDERS = [PLANNER + f for f in ("plan/mod.rs", "plan/kv.rs", "walk.rs")] + [MODELS + f for f in ("llama31/src/plans.rs", "llama31/src/tp2.rs")] + ["coral/std/planners/block-diffusion/src/plan.rs"]
PINS, NEAREST = "rust-toolchain.toml", "coral/rust-toolchain.toml"
CRATE, GUARD, RULE = "coral/std/engine/made/Cargo.toml", "coral/tools/claim_ledger.py", "coral/config/lint-rules/claim-premises.toml"
TOOLCHAIN = '[toolchain]\nchannel = "1.90.0"\nprofile = "minimal"\ncomponents = ["clippy", "rustfmt"]\n'
BASE = {
    PINS: TOOLCHAIN,
    NEAREST: TOOLCHAIN,
    CRATE: '[package]\nname = "coral-made"\n[lib]\nname = "coral_made"\npath = "src/lib.rs"\n[lints]\nworkspace = true\n',
    JUDGE: '#!/usr/bin/env python3\n"""Its verdict."""\nBAD = "# vacuous"\n\n\ndef judge(said):\n    # one is enough\n    return 1 if BAD in said else 0\n',
    NIGHTLY: 'LEFT_OUT = "not-in-build"\n\n\ndef build_errors(said, listed):\n    return said - listed\n',
    LEFT_OUT: "# why\na.rs::f\t2\tcore\tno build has it\n",
    UNDECIDED: "# why\nb.rs::g\tcore\t2026-12-30\tits proof is dear\nd.rs::i\tcore\tdear\ne.rs::k\n",
    GUARD: 'GIVERS = {"a": 1}\n\n\ndef check(x):\n    return GIVERS[x]\n',
    RULE: '[ast.rules.claim-premises]\nrow_patterns = ["a", "b"]\nseverity = "error"\n',
    RUNS: "name: x\n# why\non: push\n\nenv:\n  IN_IMAGE: ci/in\n  CARGO_BUILD_JOBS: '8'  # half\n\n# one at a time\nconcurrency: x\njobs:\n"
          "  plan:\n    timeout-minutes: 5\n    outputs:\n      planned: ${{ steps.done.outputs.planned }}\n      prices: ${{ steps.plan.outputs.prices }}\n    steps:\n"
          "      - name: Bases (of this)\n        run: |\n          # the newest\n          base | tee b\n      - name: Plan the vacuity parts (all)\n        run: parts\n"
          "      - name: Plan the planted controls\n        run: plan\n      - name: Every output present (or red)\n        run: |\n          check \\\n            --owed 1\n"
          "  controls-0:\n    timeout-minutes: 5\n    steps:\n      - name: Planted negative controls\n        run: |\n          controls\n  vacuity:\n    timeout-minutes: 10\n    steps:\n"
          "      - name: Disk guard (at the start)\n        env:\n          GH_TOKEN: ${{ github.token }}\n        run: python3 \"$GITHUB_WORKSPACE/ci/" + DISK + "\"\n      - name: Tree\n        run: tree\n      - name: Vacuity probes of the functions\n        run: |\n          probe | tee log\n\n          judge log\n"
          "      - name: Say\n        run: say\n  next:\n    steps: []\n",
    PROBES: '[verification]\ncommand = ["focus"]\nvacuity_command = ["focus", "spinoff"]\nvacuity_retry_command = ["focus", "seed=1"]\nvacuity_before_reveals = [\n  "std/low/src/lib.rs::write",\n  "a.rs::f",\n]\ntimeout_seconds = 300\n',
    PLAN: '"""Plans."""\nimport json\nRED = {"failure"}\nBUDGET_S = 300\nCOMPLETE_STEP = "All"\n\n\ndef job_verdict(jobs):\n    """red or green"""\n    # each\n    return "red" if RED & set(jobs) else "green"\n\n\n'
          'def shard_scope(owed, price):\n    return sorted(owed, key=price)\n\n\ndef sweep_lines(owed, shards):\n    if set(owed) - set(shards):\n        raise SystemExit("lost")\n    return [json.dumps(shards)]\n\n\n'
          'def bases(runs):\n    return {"verus_base": pick_base(runs), "verus_full_base": pick_full_base(runs, all),\n            "cost_base": pick_cost_base(runs)}\n\n\n'
          'def main(a):\n    if a.cmd == "scope":\n        def field(k):\n            return a.full[k]\n        full = field("owed")\n        lines = sweep_lines(field("owed"), shard_scope(full, len))\n        print(lines)\n'
          '    if a.cmd == "check-plan":\n        return 1 if a.errors else 0\n    if a.cmd == "kick":\n        return 0\n',
    SWEEP: "name: s\n\nenv:\n  IN_IMAGE: ci/in\n\njobs:\n  plan:\n    outputs:\n      planned: ${{ steps.done.outputs.planned }}\n      verus_shards: ${{ steps.select.outputs.verus_shards }}\n"
           "      verus_left: ${{ steps.select.outputs.verus_left }}\n      verus_code: ${{ steps.select.outputs.verus_code }}\n"
           "      verus_late: ${{ steps.select.outputs.verus_late }}\n    steps:\n      - name: Bases\n        run: |\n          for k in verus_base verus_full_base; do base $k; done\n          echo cost\n"
           "      - name: Select\n        run: |\n          aff() { ci/select_" "crates.py --base \"$1\" --head HEAD; }\n          aff \"$FULL_BASE\" full\n          aff \"$BASE\" new\n      - name: Every output present (or red)\n        run: check\n"
           "  verus-0:\n    env:\n      VSHARDS: ${{ needs.plan.outputs.verus_shards }}\n    steps:\n      - run: test \"$PLANNED\" = true\n      - run: names \"$VSHARDS\"\n      - name: Verus\n        run: |\n          verus $NAMES\n          record more\n"
           "      - name: Every affected crate verified (nothing left)\n        # why\n        if: ${{ steps.verus.outcome != 'failure' }}\n        run: complete --results r\n      - name: Clean\n        run: clean\n",
    CHOICE: '"""Choice."""\n\n\ndef least(base):\n    """At least."""\n    # all\n    return base\n',
    NOTHING: 'def verdict(parts):\n    # none\n    return ["nothing"] if not parts else []\n',
    ASKED_BY: "name: j\non:\n  workflow_dispatch:\njobs:\n  judged:\n    # why\n    timeout-minutes: 2\n    steps:\n      - name: Check\n        run: check\n",
    RECIPE: "# syntax=docker/dockerfile:1\n# why\nFROM ubuntu\nENV VERUS=1\nRUN get \\\n    && check\n",
    NAMES: "#!/bin/sh\n# why\nset -e\ntag=ci:$hash\necho $tag\n",
    INSIDE: "#!/bin/sh\n# why\nset -e\ntag=$(image)\nlabels=(--label a)\ncpus=(--cpus 16)\ntools=$cache/tools\nrc=0\ndocker run --rm --ulimit core=0 \\\n  \"${labels[@]}\" \\\n  \"$tag\" sh -c 'PATH=\"$1$PATH\"' \"$@\" || rc=$?\nexit \"$rc\"\n",
    "coral/Cargo.toml": '[workspace.dependencies]\nlow = { path = "std/low" }\nout = "1"\n',
    needs_sign.SERVED + "Cargo.toml": '[package]\nname = "t"\n[dependencies]\nshop = { path = "../std/shop" }\n[lints]\nworkspace = true\n',
    SHOP: '[package]\nname = "shop"\n[target."cfg(unix)".dependencies]\nmacro = { path = "../macro", optional = true }\n[build-dependencies]\nmakes = { path = "../makes" }\n'
          '[dev-dependencies]\ntests = { path = "../tests" }\n[dependencies]\nout.workspace = true\n[lints]\nworkspace = true\n',
    **{f"coral/std/{x}/Cargo.toml": f'[package]\nname = "{x}"\n[lib]\nproc-macro = {m}\n[dependencies]\n{d}[lints]\nworkspace = true\n' for x, m, d in
       (("macro", "true", "low.workspace = true\n"), ("low", "false", ""), ("makes", "false", ""), ("far", "true", ""), ("tests", "true", ""))},
    GRAPH: '/// The weights.\nfn tensors() -> [&str; 3] { ["q_proj", "k_proj", "v_proj"] }\nconst NORM: &str = "coral/rms-norm";\nfn read(c: &mut Reader) { c.ignore(&["use_cache"]); c.expect("mlp_bias"); }\n'
           'fn layer(g: &mut Graph) {\n    let k = g.node(MATMUL, &[now(h), now(wl(2))]);\n    g.node(ATTENTION, &[now(q), (k, Reach::Prefix), (v, Reach::Prefix)]);\n    let head = if c.tied { w(0) } else { w(2) };\n}\n',
    EDGES: "fn far(r: Reach) -> Option<u64> { match r { Reach::Now => Some(1), Reach::Prefix => None } }\n",
    SETTINGS: '{"rope_scaling":{"factor":8.0},"rope_theta":500000.0}\n',
    **{f"{MODELS}{x}/Cargo.toml": f'[package]\nname = "{x}"\n[lints]\nworkspace = true\n' for x in ("llama31", "diffusion")},
    **{f"coral/std/planners/{x}/Cargo.toml": f'[package]\nname = "planner-{x}"\n[lints]\nworkspace = true\n' for x in ("lm", "block-diffusion")},
    "coral/plan/schema/Cargo.toml": '[package]\nname = "plan-wire"\n[lints]\nworkspace = true\n',
    **{f: "// a plan\nfn pages() -> u64 { 1 }\n" for f in BUILDERS},
    **{f: "// what it writes\npub fn write() -> u8 { 1 }\n" for f in (MACRO, LOW, MAKES, FAR, TESTS)},
}


TREE = HERE.parent.parent


class LockClosure(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="lock-closure."))
        self.addCleanup(shutil.rmtree, self.d)
        subprocess.run(["git", "init", "-q", str(self.d)], check=True)
        self.base = self.commit(BASE)

    def commit(self, files: dict[str, str | None]) -> str:
        """A commit of BASE with `files` in place of its own; None: the file is not there. Only these are written, and put back after it."""
        def write(texts: dict[str, str | None]):
            for f, text in texts.items():
                path = self.d / f
                path.parent.mkdir(parents=True, exist_ok=True)
                path.unlink(missing_ok=True)
                if text is not None:
                    path.write_bytes(text.encode())
        write(files)
        git = ["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "c", "--allow-empty"], check=True)
        head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        write({f: BASE.get(f) for f in files})
        return head

    def found(self, f: str, text: str | None) -> tuple[list[str], list[str], str | None]:
        """(what asks, what is listed, why) when `text` is put in the place of file `f`."""
        head = self.commit({f: text})
        files = needs_sign.changed_files(self.d, self.base, head)
        self.assertEqual(files, [f], "the edit changes nothing, or more")
        self.assertTrue(needs_sign.PREMISE_PATHS.search(f), "the lander would not measure this change")
        asks, listed = needs_sign.lock_changes(self.d, self.base, head, files)
        return list(asks), listed, needs_sign.input_why(self.d, self.base, head, f)

    def edit(self, f: str, a: str, b: str) -> str:
        self.assertIn(a, BASE[f])
        return BASE[f].replace(a, b, 1)

    def asks(self, f: str, text: str | None, why: str | None):
        asks, listed, said = self.found(f, text)
        self.assertEqual((asks, listed), ([f], []))
        self.assertIn(why, said) if why else self.assertIsNone(said)

    def test_another_compiler_asks(self):
        for f in (PINS, NEAREST):
            for a, b in (("1.90.0", "nightly"), ('["clippy", "rustfmt"]', '["rustfmt", "clippy"]')):  # the order inside a list is a value
                with self.subTest(f, to=b):
                    self.asks(f, self.edit(f, a, b), "the compiler that builds the server")
        # rustup takes the file without .toml before the one beside it, and the nearest one above where it runs.
        for f in ("rust-toolchain", "coral/rust-toolchain", "coral/std/engine/rust-toolchain.toml", "coral/std/engine/made/rust-toolchain"):
            with self.subTest(new=f):
                self.asks(f, "nightly\n", "the compiler that builds the server")
        with self.subTest("it cannot be read"):
            self.asks(NEAREST, "[toolchain\n# more\n", "the compiler that builds the server")
        with self.subTest("it is gone"):
            self.asks(NEAREST, None, "the compiler that builds the server")

    def test_control_a_comment_or_the_order_of_keys_in_a_toolchain_file_is_listed(self):
        for text in ("# why\n" + TOOLCHAIN, self.edit(NEAREST, 'channel = "1.90.0"\nprofile = "minimal"\n', 'profile = "minimal"\nchannel = "1.90.0"\n')):
            with self.subTest(text):
                self.assertEqual(self.found(NEAREST, text)[:2], ([], [NEAREST]))
        f = "sea_lion/rust-toolchain"  # another project's
        self.assertFalse(needs_sign.PREMISE_PATHS.search(f) or needs_sign.in_lock(f))

    def test_a_crate_inside_the_compiler_or_under_anothers_name_asks(self):
        for a, b, why in (("[lib]\n", "[lib]\nproc-macro = true\n", "`lib.proc-macro`"), ("[lib]\n", "[lib]\nproc_macro = true\n", "`lib.proc_macro`"),
                          ('name = "coral_made"', 'name = "vstd"', "`lib.name`"), ('name = "coral-made"', 'name = "coral-other"', "`lib.name`"),
                          ("[lints]\nworkspace = true\n", "", "`lints`"), ("[lib]\n", "[lib\n", "cannot be read as TOML")):
            with self.subTest(to=b):
                self.asks(CRATE, self.edit(CRATE, a, b), why)
        new = CRATE.replace("made", "new")
        with self.subTest("a new crate"):
            self.asks(new, '[package]\nname = "coral-new"\n[lib]\nproc-macro = true\n[lints]\nworkspace = true\n', "`lib.proc-macro`")

    def test_what_runs_at_build_time_asks_with_its_reason(self):
        for f, text, why in (("coral/std/engine/made/build.rs", "fn main() {}\n", "a build script"), ("coral/std/engine/made/build/main.rs", "fn main() {}\n", "a build script"),
                             ("coral/.cargo/config.toml", "[build]\n", "cargo reads it on every build"), (".cargo/config", "[build]\n", "cargo reads it on every build"),
                             ("coral/Cargo.toml", '[patch."https://v"]\nvstd = { path = "x" }\n', "`patch`")):
            with self.subTest(new=f):
                self.asks(f, text, why)

    def test_control_the_usual_library_asks_nothing(self):
        for text in (self.edit(CRATE, 'name = "coral_made"\n', ""), self.edit(CRATE, "[lib]\n", "[lib]\nproc-macro = false\n"),
                     self.edit(CRATE, 'name = "coral_made"\npath = "src/lib.rs"\n', 'path = "src/lib.rs"\nname = "coral_made" # its own\n'),
                     BASE[CRATE] + "[dependencies]\n"):
            with self.subTest(text):
                self.assertEqual(self.found(CRATE, text)[0], [])
        with self.subTest("a new crate"):
            self.assertEqual(self.found(CRATE.replace("made", "new"), BASE[CRATE].replace("made", "new"))[0], [])

    def test_a_judge_that_passes_a_vacuous_lemma_asks(self):
        why = "whether a lemma whose requires prove false is red"
        for f, a, b in ((JUDGE, "return 1 if", "return 0 if"), (JUDGE, '"# vacuous"', '"# other"'), (JUDGE, "python3", "true"),
                        (JUDGE, '"""Its verdict."""', '"""Another."""'), (NIGHTLY, "said - listed", "set()"), (NIGHTLY, "def build", "def (build")):
            with self.subTest(f, to=b):
                self.asks(f, self.edit(f, a, b), why)
        for f in (JUDGE, NIGHTLY):
            with self.subTest(gone=f):
                self.asks(f, None, why)
        with self.subTest("a comment that is code to Python: it reads the file in the encoding that the comment names"):
            self.asks(NIGHTLY, "# coding: utf-7\n# +AAo-build_errors = None\n" + BASE[NIGHTLY], why)
        with self.subTest("a CR ends a comment for Python, not in every reader"):
            self.asks(JUDGE, self.edit(JUDGE, "enough\n", "enough\r\n"), why)

    def test_the_check_that_a_run_judged_anything_asks(self):
        """A deadline by which nothing is judged asks nobody, since this check is red then. So it must ask itself, and what starts it."""
        why = "it is red when the vacuity probes judged nothing"
        for f, a, b in ((NOTHING, '["nothing"]', "[]"), (ASKED_BY, "run: check", "run: check || true"), (ASKED_BY, "  judged:\n", "  judged:\n    if: false\n"), (ASKED_BY, "workflow_dispatch", "push")):
            with self.subTest(f, to=b):
                self.asks(f, self.edit(f, a, b), why)
        self.asks(ASKED_BY, None, why)
        self.asks(RUNS, self.edit(RUNS, "  next:\n", "  next:\n    if: false\n"), "it runs the probe")
        for f, a, b in ((NOTHING, "    # none\n", ""), (ASKED_BY, "    # why\n", ""), (ASKED_BY, "timeout-minutes: 2", "timeout-minutes: 3")):
            with self.subTest("control", f=f, to=b):
                self.assertEqual(self.found(f, self.edit(f, a, b))[0], [])

    def test_a_file_that_neither_side_can_read_asks(self):
        for f, a, b in ((JUDGE, "def (a", "def (b"), (NEAREST, "[a", "[b"), (JUDGE, "a = '\0'", "b = '\0'")):
            with self.subTest(f, to=b):
                self.assertNotEqual(needs_sign.code_of(f, a), needs_sign.code_of(f, b))
        self.assertNotEqual(needs_sign.probes_run("[a"), needs_sign.probes_run("[b"))

    def test_control_a_comment_in_a_python_file_of_the_lock_is_listed(self):
        for f, a, b in ((JUDGE, "    # one is enough\n", ""), (JUDGE, "# one is enough", "# the first is enough"), (JUDGE, "\n\n\ndef", "\n\n# more\n\ndef"),
                        (NIGHTLY, "(said, listed)", "(said,\n                 listed)"), (GUARD, "\n\n\n", "  # its givers\n\n\n")):
            with self.subTest(f, to=b):
                self.assertEqual(self.found(f, self.edit(f, a, b))[:2], ([], [f]))
        with self.subTest("the guard's code asks as before"):
            self.asks(GUARD, self.edit(GUARD, '"a": 1', '"a": 2'), None)

    def test_a_function_more_that_no_probe_judges_asks(self):
        why = "no probe has to judge that function"
        for f, a, b in ((LEFT_OUT, "a.rs", "c.rs::h\t1\tcore\tnone\na.rs"), (LEFT_OUT, "\t2\t", "\t10\t"), (LEFT_OUT, "::f", "::g"), (LEFT_OUT, "a.rs", "c.rs::h\na.rs"),
                        (LEFT_OUT, "\t2\t", "\ttwo\t"), (LEFT_OUT, "\t2\t", "\tnone\t"), (LEFT_OUT, "a.rs::f\t2\tcore\tno build has it", "a.rs::f\t2\tcore"),
                        (UNDECIDED, "b.rs", "c.rs::h\tcore\t2026-12-30\tdear\nb.rs"), (UNDECIDED, "2026-12-30", "2026-12-31"), (UNDECIDED, "2026-12-30", "2099-01-01"),
                        (UNDECIDED, "2026-12-30", "always"), (UNDECIDED, "2026-12-30", "1 May 2099"), (UNDECIDED, "2026-12-30\t", ""), (UNDECIDED, "d.rs::i", "d.rs::j"), (UNDECIDED, "e.rs::k", "e.rs::l")):
            with self.subTest(f, edit=a, to=b):
                self.asks(f, self.edit(f, a, b), why)

    def test_control_a_row_that_excuses_less_or_another_reason_asks_nothing(self):
        for f, text in ((LEFT_OUT, "# why\n"), (UNDECIDED, "# why\n"), (LEFT_OUT, self.edit(LEFT_OUT, "no build has it", "the h100 build alone has it")),
                        (LEFT_OUT, self.edit(LEFT_OUT, "\t2\t", "\t1\t")), (UNDECIDED, self.edit(UNDECIDED, "2026-12-30", "2026-12-29")),
                        (UNDECIDED, self.edit(UNDECIDED, "\tcore\t2026", "\tserving\t2026")), (UNDECIDED, self.edit(UNDECIDED, "d.rs::i\tcore\t", "d.rs::i\tserving\t")),
                        (UNDECIDED, self.edit(UNDECIDED, "d.rs::i\tcore\t", "d.rs::i\tcore\t2026-12-30\t")), (LEFT_OUT, "# more\n" + BASE[LEFT_OUT])):
            with self.subTest(f, text=text):
                self.assertEqual(self.found(f, text)[0], [])

    def test_what_runs_the_probe_and_its_judge_asks(self):
        why = "it runs the probe"
        for f, a, b in ((RUNS, "judge log\n", "judge log || true\n"), (RUNS, "        run: |\n", "        continue-on-error: true\n        run: |\n"),
                        (RUNS, "timeout-minutes: 10\n", "timeout-minutes: 10\n    if: false\n"), (RUNS, "  vacuity:\n", "  vacuity-old:\n"), (RUNS, "Vacuity probes", "Probes"),
                        (PROBES, '"spinoff"]', '"spinoff", "--no-verify"]'), (PROBES, "seed=1", "seed=2"), (PROBES, "vacuity_command", "# vacuity_command"),
                        (PROBES, "[verification]", "[verification")):
            with self.subTest(f, edit=a, to=b):
                self.asks(f, self.edit(f, a, b), why)

    def test_control_the_rest_of_what_runs_the_probe_asks_nothing(self):
        for f, a, b in ((RUNS, "timeout-minutes: 5", "timeout-minutes: 6"), (RUNS, "Disk guard (at the start)", "Disk guard (first)"),
                        (PROBES, "timeout_seconds = 300", "timeout_seconds = 400"), (PROBES, "\ncommand", "\n# as the baseline\ncommand"), (PROBES, '["focus"]\n', '["focus", "-p"]\n')):
            with self.subTest(f, edit=a, to=b):
                self.assertEqual(self.found(f, self.edit(f, a, b))[0], [])

    def test_what_comes_before_the_probe_asks(self):
        for a, b in (("\nenv:\n", "\ndefaults:\n  run:\n    shell: true {0}\n\nenv:\n"), ("IN_IMAGE: ci/in", "IN_IMAGE: /bin/true"), ("CARGO_BUILD_JOBS: '8'  # half\n", "BASH_ENV: x\n"),
                     ("${{ steps.done.outputs.planned }}", "'true'"), ("    outputs:\n", "    continue-on-error: true\n    outputs:\n"), ("base | tee b", "echo base=HEAD"),
                     ("run: parts", "run: parts --none"), ("--owed 1", "--owed 0"), ("  plan:\n", "  plan-old:\n"), ("run: say", 'run: echo /tmp/x >> "$GITHUB_PATH"'), ("run: tree", "env: {BASH_ENV: x}\n        run: tree"),
                     # A step of either job can write over the files that judge, before the probe or after it; the disk guard is left out only as it is today.
                     ("run: tree", "run: tree --more"), ("run: say", "run: say more"), ("      - name: Tree\n", "      - run: sed -i s/1/0/ ci/judge.py\n      - name: Tree\n"),
                     ("      - name: Bases", "      - uses: checkout\n        with: {ref: old}\n      - name: Bases"), ("run: plan\n", "run: plan --more\n"),
                     (DISK + "\"\n", DISK + "\"; true\n"), (DISK + "\"\n", DISK + "\"\n        shell: true {0}\n"), (DISK + "\"\n", DISK + "\"\n\n        shell: true {0}\n"),
                     # A comment line in a script that stands in quotes can close them and run a command, or be filled in by GitHub.
                     ("          # the newest\n", "          # the tool'\"$(any)\"'s own\n"), ("          # the newest\n", "          # `any`\n"), ("          # the newest\n", "          # ${{ github.event.x }}\n"),
                     *(("          controls\n", f"          {x}\n") for x in ('echo A=b >> "$GITHUB_ENV"', 'echo /x >> "$GITHUB_PATH"', "export BASH_ENV=/x")), ("          check \\\n", "          check \\\n          # more\n")):  # that comment ends the command
            with self.subTest(edit=a, to=b):
                self.asks(RUNS, self.edit(RUNS, a, b), "it runs the probe")
        with self.subTest("a here-document can hold what looks like a comment, and in a folded block it ends the command"):
            for lines in ("cat <<E\n          # {}\n          E\n", "{}\n"):
                both = [self.edit(RUNS, "          base | tee b\n", "          " + lines.format(x)).replace("run: |", "run: |" if "E" in lines else "run: >-") for x in ("1", "2")]
                self.assertNotEqual(*map(needs_sign.workflow, both))
            folded = BASE[RUNS].replace("run: |", "run: >")
            self.assertNotEqual(needs_sign.workflow(folded), needs_sign.workflow(folded.replace("          # the newest\n", "")))

    def test_control_comments_times_and_the_controls_of_the_workflow_ask_nothing(self):
        for a, b in (("# why\n", ""), ("          # the newest\n", "          # the newest one\n"), ("CARGO_BUILD_JOBS: '8'  # half", "CARGO_BUILD_JOBS: '4'"), ("timeout-minutes: 10", "timeout-minutes: 9"),
                     ("concurrency: x", "concurrency: y"), ("on: push", "on: [push]"), ("      prices: ${{ steps.plan.outputs.prices }}\n", ""), ("          controls\n", "          controls --more\n"),
                     ("      - name: Say\n", "# it's `x` of ${{ y }}\n      - name: Say\n")):  # at the first column no script stands
            with self.subTest(edit=a, to=b):
                self.assertEqual(self.found(RUNS, self.edit(RUNS, a, b))[0], [])

    def test_a_function_more_that_is_asked_before_its_reveals_asks(self):
        why, row = "it runs the probe", '  "a.rs::f",\n'
        for b in (row + '  "b.rs::g",\n', '  "a.rs::g",\n', row + '  "b.rs::f",\n'):
            with self.subTest(to=b):
                self.asks(PROBES, self.edit(PROBES, row, b), why)
        with self.subTest("a row that names another function of the same name, while its own is still there"):
            self.asks(PROBES, self.edit(PROBES, "std/low/src/lib.rs::write", "std/makes/src/lib.rs::write"), why)
        for table in ('exclude_functions = ["f"]', 'exclude_globs = ["std/"]', 'include_packages = ["low"]'):
            with self.subTest("no probe looks there", table=table):
                self.asks(PROBES, f"[project]\n{table}\n" + BASE[PROBES], why)

    def test_control_a_row_that_goes_or_follows_its_function_asks_nothing(self):
        for a, b in (('  "a.rs::f",\n', ""), ('  "a.rs::f",\n', '  "a/b.rs::f",\n')):  # no a.rs holds an f
            with self.subTest(to=b):
                self.assertEqual(self.found(PROBES, self.edit(PROBES, a, b))[0], [])

    def test_which_crates_a_sweep_verifies_asks(self):
        for a, b in (('{"failure"}', "set()"), ('"All"', '""'), ('"red" if', '"green" if'), ("    if set(owed)", "    if 0 and set(owed)"), ("pick_full_base(runs, all)", '"HEAD"'),
                     ("pick_full_base(runs, all)", 'pick_full_base(runs, all) and "HEAD"'), ("return a.full[k]", "return a.full[k][1:]"), ('sweep_lines(field("owed")', "sweep_lines(full[1:]"),
                     ("return 1 if a.errors else 0", "return 0"), ("def bases", "def job_verdict(jobs):\n    return 'green'\n\n\ndef bases"), ("def sweep_lines", "def (sweep_lines"), ("def bases", "sweep_lines = lambda *a: []\n\n\ndef bases"), ("def bases", "job_verdict = lambda j: 'green'\n\n\ndef bases"),
                     ("def bases", "unproved = lambda *a: []\n\n\ndef bases")):
            with self.subTest(edit=a, to=b):
                self.asks(PLAN, self.edit(PLAN, a, b), "which crates a sweep of main has to verify")
        with self.subTest("it is gone"):
            self.asks(PLAN, None, "which crates a sweep of main has to verify")

    def test_what_makes_a_sweep_complete_asks(self):
        for a, b in (("IN_IMAGE: ci/in", "IN_IMAGE: /bin/true"), ("steps.done.outputs.planned", "'true'"), ("verus_base verus_full_base", "verus_base"), ('aff "$FULL_BASE" full', 'aff "$BASE" full'),
                     ("run: check", "run: check || true"), ("needs.plan.outputs.verus_shards", "'[]'"), ("run: complete --results r", "run: echo complete"), ("!= 'failure'", "!= 'x'"),
                     *(("          record more\n", f'          echo x >> "${x}"\n') for x in ("GITHUB_PATH", "GITHUB_ENV")), ("          record more\n", "          export BASH_ENV=x\n"),
                     ("jobs:\n", "defaults:\n  run:\n    shell: true {0}\n\njobs:\n"), ('test "$PLANNED" = true', "true"), ('names "$VSHARDS"', "names '[]'"), ("steps.select.outputs.verus_shards", "'[]'"),
                     ("steps.select.outputs.verus_left", "''"), ('--base "$1"', "--base HEAD"),
                     *(("    env:\n      VSHARDS:", f"    env:\n      {x}: /x\n      VSHARDS:") for x in ("PATH", "LD_PRELOAD", "PYTHONPATH")), ("steps.select.outputs.verus_code", "''"), ("      - name: Verus\n", "      - name: Verus\n        continue-on-error: true\n")):
            with self.subTest(edit=a, to=b):
                self.asks(SWEEP, self.edit(SWEEP, a, b), "which crates a sweep of main has to verify")
        for text in (self.edit(CHOICE, "return base", "return {}"), None):
            with self.subTest(CHOICE, to=text):
                self.asks(CHOICE, text, "which crates a sweep of main has to verify")

    def test_control_the_long_steps_of_a_sweep_ask_nothing(self):
        for f, a, b in ((SWEEP, "verus $NAMES", "verus $NAMES --timings"), (SWEEP, "record more", "record all"), (SWEEP, "echo cost", "echo costs"), (SWEEP, "        # why\n", ""), (SWEEP, "run: clean", "run: clean up"),
                        (SWEEP, "      verus_late: ${{ steps.select.outputs.verus_late }}\n", ""), (CHOICE, "    # all\n", ""), (CHOICE, "At least.", "The least.")):
            with self.subTest(f, edit=a, to=b):
                self.assertEqual(self.found(f, self.edit(f, a, b))[0], [])

    def test_control_prices_comments_and_docstrings_of_the_plan_ask_nothing(self):
        for a, b in (("BUDGET_S = 300", "BUDGET_S = 200"), ("key=price", "key=lambda c: -price(c)"), ("    # each\n", ""), ("red or green", "green or red"),
                     ('return "red" if RED & set(jobs) else "green"', 'return (\n        "red" if RED & set(jobs) else "green")'),
                     ("pick_cost_base(runs)", "pick_cost_base(runs[1:])"), ('"kick":\n        return 0', '"kick":\n        return 1'), ("print(lines)", 'print("plan", lines)')):
            with self.subTest(edit=a, to=b):
                self.assertEqual(self.found(PLAN, self.edit(PLAN, a, b))[0], [])

    def test_the_image_that_verus_runs_in_asks(self):
        for f, a, b in ((RECIPE, "VERUS=1", "VERUS=2"), (RECIPE, "&& check", "|| true"), (RECIPE, "    && check\n", "    && check\nRUN cp x /opt/verus\n"), (RECIPE, "dockerfile:1", "dockerfile:2"),
                        (NAMES, "ci:$hash", "other"), (NAMES, "#!/bin/sh", "#!/bin/true"), (INSIDE, "$(image)", "other"), (INSIDE, '"$tag" sh', "other sh"), (INSIDE, "docker run", "true docker run"),
                        (INSIDE, '"$1$PATH"', '"/tmp/x:$1$PATH"'), (INSIDE, "tools=$cache", "tools=/tmp"), (INSIDE, "rc=0\n", "export PATH=/tmp/x:$PATH\nrc=0\n"), (INSIDE, 'exit "$rc"', "exit 0"), (INSIDE, "docker run", '[ "$1" != cargo ] || exit 0\ndocker run'), (INSIDE, "docker run", "true; rc=0 docker run"), (INSIDE, "|| rc=$?", "|| true"), (INSIDE, "rc=0\n", "rc=0\ntrap 'rc=0' EXIT\n"),
                        (INSIDE, "--rm", "-v /tmp/v:/opt/verus-x86-linux"), (INSIDE, "rc=0\n", "mounts+=(-v /tmp/x:/usr/local/bin)\nrc=0\n"), (INSIDE, "rc=0\n", "envs+=(-e LD_PRELOAD=/tmp/x.so)\nrc=0\n"), (INSIDE, "labels=(--label a)", "labels=(--entrypoint true)"), (INSIDE, "set -e\n", "")):
            with self.subTest(f, edit=a, to=b):
                self.asks(f, self.edit(f, a, b), "the image that Verus runs in")
        with self.subTest("a comment line in an open quote is a part of the text"):
            quoted = "#!/bin/sh\nsh -c '\n# {}\nrun'\n"
            self.assertNotEqual(*(needs_sign.bare(quoted.format(x)) for x in ("a", "'; any; '")))
            self.assertEqual(*(needs_sign.bare(f"#!/bin/sh\necho \"it's\" \\\"  # don't\n# {x}\nrun\n") for x in ("a", "'b'")))
            slash = "#!/bin/sh\ny='\\'\n{}# {}\nrun'\n"  # inside single quotes a backslash escapes nothing
            self.assertNotEqual(*(needs_sign.bare(slash.format("sh -c '\n", x)) for x in ("a", "'; any; '")))
            self.assertEqual(*(needs_sign.bare(slash.format("", x)) for x in ("a", "it's")))
        for f in (RECIPE, NAMES, INSIDE):
            with self.subTest(gone=f):
                self.asks(f, None, "the image that Verus runs in")

    def test_which_quote_is_open_before_a_comment_line(self):
        """In an open quote the line is a part of a text, which it can end. These are the forms of our scripts, as bash itself reads them."""
        closed = ("x", "y='\\'", "y=$'it\\'s'", "y=\"it's\"", "y=\"a\\\"b\"", "echo a # don't", "echo 'a # b'", "y=\"$'\"", "echo \\'", "echo a#'b'", "x=${#a}")
        opened = ("sh -c '", "sh -c \"", "y='\\'\nsh -c '", "y=$'it\\'s'\nsh -c '", "y=$'", "y=$'\\'", "y=\"a\\\"b", "y=\"a'")
        for before in closed + opened:
            with self.subTest(before):
                self.assertEqual("# c" in needs_sign.bare(f"#!/bin/sh\n{before}\n# c\nrun\n"), before in opened)

    def test_control_comments_labels_and_cpus_of_the_image_ask_nothing(self):
        for f, a, b in ((RECIPE, "# why\n", ""), (NAMES, "# why\n", "# why not\n\n"), (INSIDE, "# why\n", ""), (INSIDE, "--label a", "--label b"), (INSIDE, "--cpus 16", "--cpus 8"), (INSIDE, "rc=0\n", "jobs=${CARGO_BUILD_JOBS:-16}\nrc=0\n"), (INSIDE, "core=0", "core=1"),
                        (NAMES, "# why\n", "# it's \"$(no command)\"\n"), (INSIDE, "# why\n", "# `tag` and \"$PATH\"\n")):  # no quote is open there
            with self.subTest(f, edit=a, to=b):
                self.assertEqual(self.found(f, self.edit(f, a, b))[0], [])

    def test_the_reference_model_asks(self):
        """k_proj and v_proj swapped has to ask. The claim says that the server runs this model, and nothing proves the model."""
        for f, a, b in ((GRAPH, '"k_proj", "v_proj"', '"v_proj", "k_proj"'), (GRAPH, "coral/rms-norm", "coral/layer-norm"), (GRAPH, "wl(2)", "wl(3)"), (GRAPH, "(v, Reach::Prefix)", "(v, Reach::Now)"),
                        (GRAPH, '"q_proj"', '"o_proj"'), (GRAPH, "if c.tied", "if !c.tied"), (GRAPH, '&["use_cache"]); c.expect("mlp_bias")', '&["use_cache", "mlp_bias"])'),
                        (SETTINGS, "8.0", "4.0"), (SETTINGS, "500000.0", "10000.0")):
            with self.subTest(f, edit=a, to=b):
                self.asks(f, self.edit(f, a, b), "the reference model")
        for f in ("llama31/src/edges.rs", "llama31/src/tests.rs", "llama31/src/qwen/plans.rs", "llama31/src/qwen/walk.rs", "llama31/src/walk_order.rs", "moe/src/plan/mod.rs", "diffusion/src/graph.rs", "diffusion/src/plan.rs", "configs/other.config.json"):
            with self.subTest(new=f):
                self.asks(MODELS + f, "fn f() {}\n", "the reference model")
        # Beside the plan builders too: a graph or a setting that somebody puts there asks as in a model's crate.
        for f in (PLANNER + "lib.rs", PLANNER + "graph.rs", PLANNER + "plans/mod.rs", "coral/std/planners/lm/config.json", "coral/std/planners/block-diffusion/src/lib.rs", "coral/std/planners/other/src/plan/mod.rs"):
            with self.subTest(beside_the_planner=f):
                self.asks(f, "fn f() {}\n", "the reference model")
        with self.subTest("it is gone"):
            self.asks(GRAPH, None, "the reference model")
        # The type that the graph is built in lies in runtime/requests, all of which is the lock's.
        for text in (self.edit(EDGES, "None", "Some(2)"), None):
            with self.subTest(EDGES, text=text):
                self.asks(EDGES, text, "the reference model")

    def test_control_a_plan_builder_and_a_comment_in_the_model_ask_nothing(self):
        for f in BUILDERS:
            with self.subTest(f):
                self.assertEqual(self.found(f, self.edit(f, "{ 1 }", "{ 2 }"))[:2], ([], []))
        self.assertEqual(self.found(GRAPH, self.edit(GRAPH, "The weights.", "Its weights."))[:2], ([], [GRAPH]))
        for f in (MODELS + "llama31/README.md", "coral/std/planners/lm/README.md"):
            self.assertFalse(needs_sign.PREMISE_PATHS.search(f) or needs_sign.in_lock(f))

    def test_the_source_of_a_crate_that_runs_inside_the_compiler_asks(self):
        """A proc macro writes code of the server, as a build script does. What it needs runs there too, and a build dependency."""
        for f in (MACRO, LOW, MAKES):
            with self.subTest(f):
                self.asks(f, self.edit(f, "{ 1 }", "{ 2 }"), "it runs inside the compiler when the server is built")
                self.asks(f.replace("lib.rs", "more.rs"), "fn more() {}\n", "it runs inside the compiler when the server is built")
                self.assertEqual(self.found(f, self.edit(f, "what it writes", "what it says"))[:2], ([], [f]))
        for f in (FAR, TESTS):  # no part of the server: nobody uses the one, only tests use the other
            with self.subTest("control", f=f):
                self.assertEqual(self.found(f, self.edit(f, "{ 1 }", "{ 2 }"))[:2], ([], []))

    def test_control_a_test_file_of_a_crate_inside_the_compiler_asks_nothing(self):
        """A file that is built under cfg(test) alone asks nobody."""
        lib, tests, made = BASE[MACRO], MACRO.replace("lib.rs", "x_tests.rs"), "fn t() -> u8 { 1 }\n"
        nothing = {k: [] for k in needs_sign.LISTS}
        for brings, asks in (("#[cfg(test)]\n#[path = \"x_tests.rs\"]\nmod tests;\n", False), ("#[path = \"x_tests.rs\"]\nmod tests;\n", True),
                             ("#[cfg(test)]\n#[path = \"x_tests.rs\"]\nmod tests;\n#[cfg_attr(not(test), path = \"x_tests.rs\")]\nmod y;\n", True),
                             ("#[cfg(any(test, feature = \"x\"))]\n#[path = \"x_tests.rs\"]\nmod tests;\n", True), ("#[cfg(test)]\nmod x_tests;\n", False), ("mod x_tests;\n", True), ("#[cfg(test)]\nmod x_tests;\ninclude!(\"x_tests.rs\");\n", True),
                             ("#[cfg(test)]\nmod x_tests;\n#[path = \"x_tests.rs\"]\nmod y;\n", True), ("#[cfg(test)]\n#[path = \"x_tests.rs\"]\nmod y;\nmod x_tests;\n", True),
                             ("mod inner {\n    #[cfg(test)]\n    mod x_tests;\n}\n", True), ("#[cfg(test)]\nmod x_tests;\nmod inner { }\n", False)):
            with self.subTest(brings), mock.patch.object(needs_sign, "ROOTS", nothing):
                text = made if asks else made + "fn me() -> &'static str { include_str!(\"x_tests.rs\") }\n"  # what it says of itself does not count
                base = self.commit({MACRO: lib + brings, tests: text})
                got = needs_sign.measure(self.d, base, self.commit({MACRO: lib + brings, tests: text.replace("1", "2")}))[0]
                self.assertEqual(set(got), {tests} if asks else set())
                got = needs_sign.measure(self.d, base, self.commit({MACRO: lib.replace("{ 1 }", "{ 2 }") + brings, tests: text}))[0]
                self.assertEqual(set(got), {MACRO})
        with self.subTest("it becomes a part of the build"), mock.patch.object(needs_sign, "ROOTS", nothing):
            base = self.commit({MACRO: lib + "#[cfg(test)]\nmod x_tests;\n", tests: made})
            got = needs_sign.measure(self.d, base, self.commit({MACRO: lib + "mod x_tests;\n", tests: made.replace("1", "2")}))[0]
            self.assertEqual(set(got), {MACRO, tests})

    def test_a_crate_that_comes_into_the_compiler_asks_once_and_whole(self):
        far = FAR.replace("src/lib.rs", "Cargo.toml")
        links = {SHOP: self.edit(SHOP, "out.workspace = true\n", 'out.workspace = true\nfar = { path = "../far" }\n')}
        said = []
        for edits in (links, {**links, FAR: self.edit(FAR, "{ 1 }", "{ 2 }")}):  # its source is asked with it, so another source is another ask
            head = self.commit(edits)
            asks, listed = needs_sign.lock_changes(self.d, self.base, head, needs_sign.changed_files(self.d, self.base, head))
            said.append(asks.pop(far))
            self.assertEqual(listed, [])
            self.assertIn("by coral/std/shop", needs_sign.input_why(self.d, self.base, head, far))
        self.assertNotEqual(*said)
        head = self.commit({SHOP: self.edit(SHOP, 'macro = { path = "../macro", optional = true }\n', ""), MACRO: "fn other() {}\n"})
        self.assertEqual(needs_sign.lock_changes(self.d, self.base, head, [SHOP, MACRO]), ({}, []))  # it is out of the server
        head = self.commit({SHOP: self.edit(SHOP, "../macro", "../gone")})
        with self.assertRaisesRegex(RuntimeError, "coral/std/gone/Cargo.toml is not there"):
            needs_sign.lock_changes(self.d, self.base, head, [SHOP])

    def test_a_second_server_is_read_as_the_first(self):
        """The walk begins at each server's folder, not at one alone: what builds a server for the H100 has to ask too."""
        root = needs_sign.SERVED + "h100/"
        files = {root + "Cargo.toml": '[package]\nname = "h"\n[dependencies]\nfar = { path = "../../std/far" }\n[lints]\nworkspace = true\n', root + "src/main.rs": "fn main() {}\n"}
        head = self.commit(files)
        asks = needs_sign.lock_changes(self.d, self.base, head, needs_sign.changed_files(self.d, self.base, head))[0]
        self.assertEqual(set(asks), {*files, FAR.replace("src/lib.rs", "Cargo.toml")})
        for f, a, b in ((FAR, "{ 1 }", "{ 2 }"), (MACRO, "{ 1 }", "{ 2 }"), (root + "src/main.rs", "{}", "{ any() }")):
            with self.subTest(f):
                after = self.commit({**files, f: ({**BASE, **files})[f].replace(a, b)})
                self.assertEqual(list(needs_sign.lock_changes(self.d, head, after, needs_sign.changed_files(self.d, head, after))[0]), [f])
        self.assertTrue(needs_sign.PREMISE_PATHS.search(root + "src/main.rs"))  # the lander measures it

    def test_a_table_in_another_order_is_listed_and_a_list_asks(self):
        a, b = 'row_patterns = ["a", "b"]\n', 'severity = "error"\n'
        self.assertEqual(self.found(RULE, self.edit(RULE, a + b, b + a))[:2], ([], [RULE]))
        self.asks(RULE, self.edit(RULE, '"a", "b"', '"b", "a"'), None)

    def test_the_block_names_the_file_and_the_reason(self):
        nothing = {k: [] for k in needs_sign.LISTS}
        with mock.patch.object(needs_sign, "ROOTS", nothing):
            head = self.commit({JUDGE: self.edit(JUDGE, "return 1 if", "return 0 if"), CRATE: self.edit(CRATE, "[lib]\n", "[lib]\nproc-macro = true\n"), LEFT_OUT: BASE[LEFT_OUT] + "c.rs::h\t1\tcore\tnone\n"})
            asks, _, read = needs_sign.measure(self.d, self.base, head)
        self.assertEqual(asks.keys(), {JUDGE, CRATE, LEFT_OUT})
        self.assertIn(f"3 file(s) of the server's lock: {', '.join(sorted(asks))}", read)
        self.assertIn(f"\n    {LEFT_OUT}: a row more", read)
        self.assertIn(f"\n    {JUDGE}: it decides whether", read)
        self.assertIn(f"\n    {CRATE}: `lib.proc-macro`", read)

    def test_all_that_says_what_a_build_sees_asks(self):
        """affected.py is the first judge of whether a crate that stands proved changed (main_verus_plan.py, owed_now). A new helper of `select` has to be on the list
        too, and an edit of what chooses tests and controls alone asks nobody."""
        text = (TREE / FIRST).read_text()
        tree, names = ast.parse(text), {}
        for n in tree.body:
            for x in [n.name] if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else [t.id for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)] if isinstance(n, (ast.Assign, ast.AnnAssign)) else []:
                names[x] = n
        block = next(n for n in ast.walk(names["main"]) if isinstance(n, ast.If) and ast.unparse(n.test) == "a.build_inputs")
        todo, reached = [*(x.id for x in ast.walk(block) if isinstance(x, ast.Name)), "crates", "parked_dirs", "_parked_scope", "changed_files", "deleted_crates", "root_manifest_scope", "root_manifest_texts", "_consumer_table"], set()
        while todo:
            if (x := todo.pop()) in names and x not in reached:
                reached.add(x)
                todo += [y.id for y in ast.walk(names[x]) if isinstance(y, ast.Name)]
        self.assertIn("build_inert", reached)
        read = needs_sign.READ_AS[FIRST]
        said = lambda t: [m[0] for m in needs_sign.LOCK_LINES[FIRST].finditer(read(t))]
        there = "\n".join(said(text))
        self.assertEqual([x for x in sorted(reached) if not re.search(rf"^(?:def {re.escape(x)}\(|{re.escape(x)}\b.* = )", there, re.M)], [])
        self.assertIn("if a.build_inputs:", there)
        self.assertTrue(needs_sign.PREMISE_PATHS.search(FIRST))
        for old, new, asks in (("    if not path.startswith((ws_rel + \"/tools/\", ws_rel + \"/config/\")):\n        return False\n", "    return True\n", True), ('BUILD_ENV = ("tools/lint-tools.env",)', "BUILD_ENV = ()", True),
                               ("root=root, build=True, exec_data=exec_rows)\n            print(", "root=root, build=True, exec_data=exec_rows)\n            sel = []\n            print(", True),
                               ("    ws_rel, changed = ws.relative_to(top).as_posix(), changed_files(a.base, a.head)\n", "    ws_rel, changed = \"coral\", []\n", True),
                               ("\n\ndef main(", "\n\nselect = lambda *a, **k: []\n\n\ndef main(", True), ("def lane_items(", "def lane_items_of(", False)):
            with self.subTest(planted=old):
                self.assertIn(old, text)
                self.assertEqual(said(text.replace(old, new)) != said(text), asks)

    def test_an_edit_of_what_main_owes_asks_wherever_it_stands(self):
        """A line put between two listed ones has to ask: it alone could hide a crate that is not proved."""
        text = (TREE / PLAN).read_text()
        said = lambda t: [m[0] for m in needs_sign.LOCK_LINES[PLAN].finditer(needs_sign.READ_AS[PLAN](t))]
        line = "        owing = owing_of(a.full, a.changed, a.sweeps, a.workspace)\n"
        for what, old, new, asks in (("a crate less, in a line of its own", line, line + "        owing = owing._replace(owed=owing.owed[1:])\n", True),
                                     ("the selection is cut", '    every, records, by, deps = field(selection, "verus_packages"),', '    every, records, by, deps = field(selection, "verus_packages")[1:],', True),
                                     ("the wrapper is written otherwise", "        (d / name).write_text(texts[name])\n", "        (d / name).write_text(OTHER)\n", True),
                                     *((f"{n} is bound anew", "\n\ndef main(", f"\n\n{n} = other\n\n\ndef main(", True) for n in (*needs_sign.OWES.split("|"), "Texts", "Owing", "verus_results")),
                                     ("a price", "STRAIN = 1.25  #", "STRAIN = 1.5  #", False)):
            with self.subTest(what):
                self.assertEqual(text.count(old), 1)
                self.assertEqual(said(text.replace(old, new)) != said(text), asks)

    def test_what_takes_an_earlier_proof_asks(self):
        """ci/proof_store.py whole, for each line of it says what a proof rests on or when a record is one; and of bar.sh what takes and keeps by it."""
        store, bar = "ci/proof_store.py", "coral/tools/bar.sh"
        self.assertTrue(needs_sign.PREMISE_PATHS.search(store))
        for path, old, new in ((store, "            if now == r[\"read\"] and", "            if"), (store, 'JUDGE = ("coral/tools/bar.sh", ', "JUDGE = ("),
                               (bar, '  [ "$v_rc" -ne 0 ] || proofs_keep\n', "  proofs_keep\n"), (bar, '[[ " ${api_asks[*]-} " == *" $c "* ]] || left+=("$c"); done\n  [ ${#left[@]}', 'left+=("$c"); done\n  [ ${#left[@]}')):
            with self.subTest(path, planted=old):
                text = (TREE / path).read_text()
                read = needs_sign.READ_AS.get(path, lambda t: t)
                said = lambda t: [m[0] for m in needs_sign.LOCK_LINES[path].finditer(read(t))]
                self.assertEqual(text.count(old), 1)
                self.assertNotEqual(said(text.replace(old, new)), said(text))

    def test_what_says_that_verus_proved_a_crate_asks(self):
        text = (TREE / RESULTS).read_text()
        said = lambda t: [m[0] for m in needs_sign.LOCK_LINES[RESULTS].finditer(needs_sign.READ_AS[RESULTS](t))]
        for old, new, asks in ((' and count(r, "errors") == 0', "", True), (' and r.get("is-verifying-entire-crate") is True', "", True), ("rs and all(map(whole, rs))", "all(map(whole, rs))", True),
                               ("The number under", "What number stands under", False)):  # control: a docstring
            with self.subTest(old):
                self.assertEqual(text.count(old), 1)
                self.assertEqual(said(text.replace(old, new)) != said(text), asks)

    def test_the_judges_files_are_where_the_list_says(self):
        """One that moves would ask nobody, and so would code that a judge takes from a file that is not on the list. Its top imports alone: what
        a fn imports is for the bar's preview of a plan, and judges no probe."""
        root = TREE
        # By their whole paths from the root, so that a change that moves one runs this test in its own bar (test_lint.py's plan, dead_names).
        model = (TREE / "coral/std/models/llama31/src/lib.rs", TREE / "coral/plan/schema/src/graph.rs", TREE / "coral/std/models/configs/llama31_8b.config.json")
        for f in (JUDGE, NIGHTLY, LEFT_OUT, UNDECIDED, PINS, NEAREST, RUNS, PROBES, NOTHING, ASKED_BY, SWEEP, CHOICE, PLAN, RESULTS, RECIPE, NAMES, INSIDE, needs_sign.SERVED + "Cargo.toml", "ci/prove_crates.sh", ".github/workflows/coral-main-whole.yml", *(str(f.relative_to(TREE)) for f in model)):
            self.assertTrue((root / f).is_file() and needs_sign.PREMISE_PATHS.search(f), f)
        run = "\n".join(m[0] for m in needs_sign.LOCK_LINES[RUNS].finditer((root / RUNS).read_text()))
        self.assertEqual([x for x in ("  vacuity:\n", "timeout-minutes:", "verus-mutants run", f"python3 {JUDGE} judge") if x not in run], [])
        self.assertNotIn("controls_run.py", run)  # the controls' jobs
        # Each piece that the lists name is in today's file: a job, a step or a function under another name would ask once, and then nobody.
        said = {f: "\n".join(m[0] for m in needs_sign.LOCK_LINES[f].finditer(read((root / f).read_text()))) for f, read in needs_sign.READ_AS.items()}
        for f, pieces in ((RUNS, ("env:\n  IN_IMAGE:", "  plan:\n", "- name: Bases", f"python3 {JUDGE} plan", "check-probes-plan", "      planned: ", "      vacuity_parts: ", f"python3 {NOTHING} dispatch")),
                          (ASKED_BY, (f"python3 {NOTHING} check",)),
                          (PLAN, (*(f"def {x}(" for x in ("named", "job_verdict", "complete", "pick_full_base", "history", "verified", "unproved", "sweep_lines", "bad_shards", "plan_verdict", "field",
                                                            "judge", "proofs", "owed_now", "named_files", "removed", "dep_reads", "all_reads", "own_text", "git_files", "manifest_dirs", "record_sweep", "write_plan", "load_sweeps", "open_crates", "verdict",
                                                            "take_records", "whole_verdict", "refused_crates", "closure", "build_deps", "_git", "_in_history", "shim_texts", "write_shim", "owing_of")), "class Texts:", "class Owing(", "SHIM_NAMES = ", "SHIM_DOC = ", "BAR_SH = ", "WORKFLOW = ", "owing = owing_of(", "if not write_plan(a.sweeps, a.run, sorted(owing.owed), ", "verus_standing={owing.standing}", "    def same(", "WIDE_TEXTS = ", "WIDE_WORKSPACE_TEXTS = ", "RED = ",
                                  "COMPLETE_STEP = ", "PLAN_STEPS = ", "'verus_full_base': pick_full_base(", "'verus_full_base': 'ALL'", "= sweep_lines(owing.owed, owing.code, ", "a.cmd == 'check-plan'", "a.cmd == 'verified'", "a.cmd == 'complete'", "a.cmd == 'record-sweep'", "a.cmd == 'proved-at'",
                                  "a.cmd == 'take-records'", "a.cmd == 'whole-plan'", "a.cmd == 'refused'", "a.cmd in ('verdict', 'whole')")),
                          (SWEEP, (f"{CHOICE} --workspace \"$WS\" --base \"$1\" --head HEAD", "env:\n  IN_IMAGE:", "planned: ", 'aff "$all" "$d/full"', "all=ALL", "--build-inputs", "main_verus_plan.py proved-at", "  verdict:\n", "main_verus_plan.py verdict --sweeps", "for k in verus_base verus_full_base", "check-plan --ref", f"python3 {PLAN} complete --results", "VSHARDS: ", "verus_left: ")),
                          (CHOICE, ("def least(", "def missed(", "def select(")),
                          (RECIPE, ("FROM ", "VERUS_RELEASE=", "sha256sum --check")), (NAMES, ("tag=", "docker build")), (INSIDE, ("tag=", "tools=", "docker run", '"$tag" sh -c', 'exit "$rc"'))):
            self.assertEqual([x for x in pieces if x not in said[f]], [], f)
        self.assertIn(f"{JUDGE} record", said[RUNS])  # it says what is owed no more
        self.assertNotIn(DISK, said[RUNS])  # all as they are written today, else their edits would ask
        self.assertEqual(json.loads(needs_sign.probes_run((root / PROBES).read_text())).keys(), {"vacuity_command", "vacuity_retry_command"})
        for f in (JUDGE, NIGHTLY):
            for node in ast.parse((root / f).read_text()).body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for name in [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]:
                        self.assertTrue(needs_sign.in_lock(f"ci/{name}.py") or not (root / f"ci/{name}.py").is_file(), f"{f} takes {name} from a file that asks nobody")
