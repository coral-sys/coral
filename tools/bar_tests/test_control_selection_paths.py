import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from unittest import mock

import bar_harness
from bar_harness import HERE, clean_env, dry_run


class ControlSelectionPaths:
    PART_OF = "ControlSelection"

    def test_no_list_runs_the_full_list(self):  # coral-next's job and bar.sh --full
        self.assertEqual(self.select()[0], self.FULL)

    def test_a_base_gives_the_selection_the_bar_makes(self):  # lint_controls.sh --base, CLAUDE.md's pre-arm line
        """On a repository of two commits whose test_lint.py says what it is asked. On the real tree the three selections had 60 s each, and one
        took longer in a CI job; what the real test_lint.py selects is the other tests' subject."""
        asked = ("import os, sys\nfrom pathlib import Path\n"
                 "words = [Path(a).read_text() if a.startswith('/') else a for a in sys.argv[1:]]  # the list of changed paths\n"
                 "with open(os.environ['ASKED'], 'a') as f:\n"
                 "    print(words, os.environ.get('CORAL_PLAN_BASE'), file=f)\n"
                 "changed = Path(sys.argv[2]).read_text() if sys.argv[1] == '--plan' else ''\n"
                 "if sys.argv[1] == '--list': print('T.free')\n"
                 "elif not changed: print('none\\tnothing changed')\n"
                 "else: print('coral/tools/test_lint.py\\tT.free\\tT.lints'); print('ci/test_disk_guard.py\\tD.test_x')\n")
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d) / "repo"
            (repo / "coral/tools").mkdir(parents=True)
            shutil.copy(HERE / "lint_controls.sh", repo / "coral/tools/lint_controls.sh")
            (repo / "coral/tools/test_lint.py").write_text(asked)
            git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True,
                                            text=True, check=True).stdout.strip()
            git("init", "-q")
            for text in ("one\n", "two\n"):
                (repo / "coral/a.rs").write_text(text)
                git("add", "-A")
                git("commit", "-qm", text)

            def run(*args: str, **env: str) -> tuple[int, str, str]:
                (log := Path(d) / "asked").write_text("")
                r = subprocess.run(["bash", str(repo / "coral/tools/lint_controls.sh"), *args, "--dry-run"], cwd=repo, capture_output=True,
                                   text=True, env=clean_env(ASKED=str(log), **env))
                return r.returncode, re.sub(r"--promote \S+", "--promote", r.stdout), log.read_text()  # each run's own temporary file

            base = git("rev-parse", "HEAD~1")
            (changed := Path(d) / "changed").write_text(git("diff", "--name-only", "--no-renames", base, "HEAD") + "\n")
            self.assertEqual(changed.read_text(), "coral/a.rs\n")
            bar = run("--changed", str(changed), LINT_CONTROLS_NO_LINT="1", CORAL_PLAN_BASE=base, CORAL_CONTROLS_BASE=base)
            self.assertEqual(run("--base", "HEAD~1"), bar)
            self.assertEqual(bar[0], 0)
            self.assertIn("-j 4 --lint-free --promote T.free\n", bar[1])
            self.assertEqual(bar[2].count(f" {base}\n"), 2, bar[2])  # the plan, and the list of what runs no lint tool
            # A ref that went on beside HEAD: HEAD's own changes since they parted, not the difference of the two.
            git("checkout", "-q", "-b", "side", base)
            (repo / "coral/b.rs").write_text("side\n")
            git("add", "-A")
            git("commit", "-qm", "side")
            git("checkout", "-q", "-")
            self.assertEqual(run("--base", "side"), bar)
            self.assertIn("selected: none", run("--base", "HEAD")[1])  # nothing changed
            self.assertEqual(run("--base", "no-such-ref")[0], 2)  # negative control: never an empty selection

    def test_a_dry_run_over_its_time_says_what_it_did(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "lint_controls.sh").write_text("echo the first step\n: > said\nexec sleep 300\n")

            class Late(subprocess.Popen):
                def communicate(self, input=None, timeout=None):
                    if timeout is None:
                        return super().communicate(input)
                    while not (Path(d) / "said").exists():  # its time is over once it has said its line, however long that took
                        time.sleep(0.02)
                    raise subprocess.TimeoutExpired(self.args, timeout)
            with mock.patch.object(bar_harness, "HERE", Path(d)), mock.patch.object(subprocess, "Popen", Late), self.assertRaises(AssertionError) as red:
                dry_run(["--shard", "1/2"], Path(d), clean_env())
        self.assertRegex(str(red.exception), r"^lint_controls\.sh --shard 1/2 --dry-run: not done in 60 s; load \d+ \d+ \d+, \d+ CPUs\n +PID .*\n"
                                             r" *\d+ .* (?:sleep 300|bash .*lint_controls\.sh --shard 1/2 --dry-run)\nits last lines:\nthe first step$")

    def test_a_premise_row_selects_the_ledger_controls(self):
        runs, _ = self.select("coral/core/spec/premises/device_ok.toml")
        self.assertTrue(any(r.startswith("coral/tools/test_hygiene.py") for r in runs), runs)

    def test_plans_parse_cache_is_keyed_by_content(self):
        # plan()'s parse results are kept on disk (test_lint.py _plan_cached): a second run hits, an edited file misses
        # (negative control: never a stale name set), a corrupt entry recomputes, and "" turns the cache off.
        prog = ("import sys; sys.path.insert(0, sys.argv[1]); import test_lint; from pathlib import Path; "
                "print(sorted(test_lint._names(Path(sys.argv[2]))))")
        with tempfile.TemporaryDirectory() as d:
            src, cache = os.path.join(d, "suite.py"), os.path.join(d, "cache")

            def names(cache_dir: str = cache) -> str:
                out = subprocess.run(["python3", "-c", prog, str(HERE), src], capture_output=True, text=True,
                                     env=clean_env(CORAL_PLAN_CACHE=cache_dir), timeout=60)
                self.assertEqual(out.returncode, 0, out.stderr)
                return out.stdout.strip()

            with open(src, "w") as f:
                f.write('import alpha\nX = "planted"\n')
            self.assertEqual(names(), "['alpha', 'planted']")
            entries = os.listdir(cache)
            self.assertEqual(len([e for e in entries if e.startswith("names-")]), 1)
            self.assertEqual(names(), "['alpha', 'planted']")  # the hit
            with open(src, "w") as f:
                f.write('import beta\n')
            self.assertEqual(names(), "['beta']")
            for e in os.listdir(cache):
                with open(os.path.join(cache, e), "wb") as f:
                    f.write(b"not a pickle")
            self.assertEqual(names(), "['beta']")
            self.assertEqual(names(""), "['beta']")

    def test_the_callers_pool_settings_do_not_reach_the_controls(self):
        # The pool exports BAR_TOOLS_FROM_MAIN_APPLIED=1 for a bar run that uses main's tooling; test_bar.py run next in
        # the same slot inherited it, and every selection skipped test_bar.py (32 failures). clean_env drops it.
        with mock.patch.dict(os.environ, {"BAR_TOOLS_FROM_MAIN_APPLIED": "1", "CORAL_PLAN_BASE": "HEAD"}):
            self.assertEqual(self.select()[0], self.FULL)
            self.assertNotIn("BAR_TOOLS_FROM_MAIN_APPLIED", clean_env())
            # negative control: the caller's environment as is would skip test_bar.py
            out = subprocess.run(["bash", str(HERE / "lint_controls.sh"), "--dry-run"], cwd=self.ROOT,
                                 capture_output=True, text=True, timeout=60)
            self.assertIn("skip coral/tools/test_bar.py", out.stdout)

    def test_planted_control_file_selects_a_few_lint_tests(self):
        runs, summary = self.select("coral/config/planted-faults/PF-coral-kernel-manifest.mut-manifest-no-header.toml")
        self.assertEqual(len(runs), 1, runs)
        self.assertTrue(runs[0].startswith("coral/tools/test_lint.py -j 4 "), runs)
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertIn("SplitConfigs.test_planted_control_file_named_after_another_id", runs[0])
        self.assertTrue(summary.startswith("selected: test_lint["), summary)

    def test_a_config_file_runs_its_lint_free_readers_before_merge(self):
        # The bar's LINT_CONTROLS_NO_LINT=1 does not drop all of test_lint.py: pre-merge, the selected tests that start no lint tool still run, and only those.
        no_lint = {"LINT_CONTROLS_NO_LINT": "1"}
        runs, _ = self.select("coral/config/lint-rules/type-invariant-construction.toml", env=no_lint)
        lint = [r for r in runs if r.startswith("coral/tools/test_lint.py")]
        self.assertEqual(len(lint), 1, runs)
        self.assertIn(" --lint-free ", lint[0] + " ")
        self.assertIn("TypeInvariantConstruction.test_only_the_trusted_base_is_excluded", lint[0])
        # the controls naming the edited rule's id run too, with verus-lint (test_lint.py --promote, promoted())
        self.assertIn("TypeInvariantConstruction.test_default_derive_is_refused", lint[0])
        # negative control: Clean (bar.sh's lint step lints the tree) and controls of other rules stay post-merge
        self.assertNotIn("Clean.test_clean_tree_passes_both", lint[0])
        self.assertNotIn("CollCallCallsite.", lint[0])
        # an edited control file: only its tests that start no lint tool (the planted ones run verus-lint),
        # plus the suite-wide scans of every control file (lint-free)
        # and the suite that checks each rule still has its controls
        runs, _ = self.select("coral/tools/lint_tests/test_type_invariant_construction.py", env=no_lint)
        self.assertEqual(runs[1:], ["coral/tools/test_rule_controls.py"])
        ids = set(runs[0].split()[4:])
        self.assertTrue(runs[0].startswith("coral/tools/test_lint.py -j 4 --lint-free "), runs)
        self.assertIn("TypeInvariantConstruction.test_only_the_trusted_base_is_excluded", ids)
        self.assertNotIn("TypeInvariantConstruction.test_default_derive_is_refused", ids)
        self.assertIn("PlantedNames.test_every_planted_pub_type_is_reserved_or_intentional", ids)

    def test_controls_planting_against_an_edited_file_or_rule_run_before_merge(self):
        # Such controls run verus-lint, and the bar's LINT_CONTROLS_NO_LINT=1 leaves those to main. All the same the
        # selected controls holding an edited file anchor, or naming an edited rule's id, run before the merge.
        import test_lint  # noqa: PLC0415
        no_lint = {"LINT_CONTROLS_NO_LINT": "1"}
        spec = "coral/" + test_lint.lint_harness.module_of("coral-collections", "spec fn")  # Quarantine plants into it
        runs, _ = self.select(spec, "coral/config/lint-rules/coll-call-callsite.toml",
                              env=no_lint)
        lint = [r for r in runs if r.startswith("coral/tools/test_lint.py")]
        self.assertEqual(len(lint), 1, runs)
        ids = set(lint[0].split())
        self.assertIn("--promote", ids)
        self.assertIn("Quarantine.test_seq_u8_return_type", ids)
        self.assertIn("CollCallCallsite.test_a_collective_call_outside_the_bindings_is_refused", ids)
        self.assertNotIn("Clean.test_clean_tree_passes_both", ids)
        # negative control: a control of the same crate that neither names the edited file nor the rule stays post-merge
        self.assertNotIn("DocLinks.test_a_link_to_a_proof_fn_is_refused", ids)
        # negative control: without LINT_CONTROLS_NO_LINT (coral-next, --full) nothing is filtered, so no --promote
        runs, _ = self.select(spec)
        self.assertNotIn("--promote", " ".join(runs))

    def test_a_control_naming_a_deleted_file_runs_before_merge(self):
        # A control can name the file by its path or in an f-string. Such controls start verus-lint, so
        # the bar would leave them to main. Replayed on a file each control names.
        import test_lint  # noqa: PLC0415
        rel = test_lint.lint_harness.module_of("coral-collections")  # FmtEveryFile plants into it
        want = "FmtEveryFile.test_clean_crate_passes"
        gone = lambda r: r == rel  # noqa: E731
        sites = test_lint.anchor_sites()
        cut = {k: v for k, v in sites.items() if k != rel}  # as anchor_sites() answers once the file is deleted
        with mock.patch.object(test_lint, "anchor_sites", lambda *a: dict(cut)):
            self.assertNotIn(want, test_lint.promoted([f"coral/{rel}"]))  # negative control: the file is there
            with mock.patch.object(test_lint, "is_deleted", gone):
                self.assertIn(want, test_lint.promoted([f"coral/{rel}"]))
                why, sel = test_lint.plan([f"coral/{rel}"], ["coral/tools/test_lint.py"])
                self.assertIsNone(why)
                self.assertIn(want, sel["coral/tools/test_lint.py"])
                # negative control: a deleted file no control names promotes nothing
                self.assertEqual(test_lint.promoted(["coral/support/collections/src/no_such_file.rs"]), set())

    def test_a_control_that_makes_the_name_of_a_crate_from_pieces_runs_when_that_name_goes(self):  # planted: three crates of plan/ got other names, and main was the first to run PlanVerifierLayer
        import test_lint  # noqa: PLC0415
        name, layer = "coral-plan-devices", "PlanVerifierLayer.test_a_part_never_depends_on_one_beside_or_above_it"  # f"coral-plan-{src}"
        real = test_lint.lint_harness.crates_by_name()
        path = f"coral/{real[name]}/Cargo.toml"
        self.assertNotIn(layer, test_lint.promoted([path]))  # negative control: the crate has its name
        self.assertEqual(test_lint.crate_name_sites([path]), set())
        with mock.patch.object(test_lint.lint_harness, "crates_by_name", lambda: {("coral-plan-cards" if k == name else k): v for k, v in real.items()}):
            tests = test_lint.promoted([path])
            self.assertIn(layer, tests)
            self.assertNotIn("PlanVerifierLayer.test_never_depends_on_http", tests)  # it says coral-plan-verifier alone
            why, sel = test_lint.plan([path], ["coral/tools/test_lint.py"])
            self.assertIn(layer, sel["coral/tools/test_lint.py"], why)
            self.assertEqual(test_lint.crate_name_sites(["coral/plan/none/Cargo.toml", "coral/plan/devices/src/lib.rs"]), set())

    def test_the_sites_of_a_deleted_file(self):
        import test_lint  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "test_x.py"
            f.write_text('A = "a/src/gone.rs"\n'
                         'B = f"{SRC}/gone.rs"\n'
                         'C = f"{SRC}/src/lib.rs"\n'
                         't.append("a/src/gone.rs", "x")\n'
                         'D = "b/src/gone.rs"\n'
                         'E = WS / "a" / "src" / "gone.rs"\n'
                         'F = f"{SRC}/not_gone.rs"\n'
                         't.write("a/src/gone.rs", "x")\n')  # makes the file: line 4's append reads it
            with mock.patch.object(test_lint, "sources", lambda: [f]):
                self.assertEqual([n for _, n in test_lint.deleted_sites("a/src/gone.rs")], [1, 2, 4, 6])
                self.assertEqual(test_lint.deleted_sites("a/src/lib.rs"), [])  # a name every crate has

    def test_a_path_that_is_gone_selects_the_tests_that_name_it(self):
        """A moved file that a test of the bar's suite named in two pieces. In every other suite and in the lint
        controls: the one test that holds the name, or all of the file when its shared code does."""
        import test_lint  # noqa: PLC0415
        old, text = "coral/std/made/up/here.rs", ("import unittest\n%s\n\n\nclass Planted(unittest.TestCase):\n    def test_a(self): %s\n"
                                                  "    def test_b(self): pass\n")
        suites, bar = ["coral/tools/test_lint.py", "coral/tools/test_bar.py"], "coral/tools/test_bar.py"
        self.assertEqual(test_lint.lost_paths([old], self.ROOT), set())  # neither the base nor the tree has it
        lost = {old, "coral/std/made/up", "coral/std/made"}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(test_lint, "lost_paths", lambda paths, root: lost if old in paths else set()):
            f = Path(d) / "test_planted.py"
            for shared, own, want in (('A = "coral/std/" + "made/up/here.rs"', "pass", ["Planted.test_a", "Planted.test_b"]),
                                      ("", 'open("std/made/up/here.rs")', ["Planted.test_a"]), ("", 'open("coral/std/made/up")', ["Planted.test_a"]),
                                      ('# "coral/std/made/up/here.rs"', "pass", None), ("", 'open("coral/std/made/up/there.rs")', None)):
                f.write_text(text % (shared, own))
                with self.subTest(shared=shared, own=own), mock.patch.object(test_lint, "_split_files", lambda p, f=f: [f] if p.name == "test_bar.py" else []):
                    why, sel = test_lint.plan([old], suites)
                    self.assertIsNone(why)
                    self.assertEqual(sel.get(bar), want)
        # A lint control, chosen and promoted, so that it runs before the merge with the tool it starts.
        control = Path(test_lint.__file__).parent / "lint_tests" / "test_mints.py"
        first = next(n for n, ln in enumerate(control.read_text().splitlines(), 1) if ln.lstrip().startswith("def test"))
        want = test_lint._Source().tests_for_lines({(str(control), first)})
        with mock.patch.object(test_lint, "lost_paths", lambda paths, root: lost if old in paths else set()), \
                mock.patch.object(test_lint.named_paths, "sites", lambda text, lost: [(old, first)] if text == control.read_text() and lost else []):
            self.assertLessEqual(want, set(test_lint.plan([old], suites)[1][suites[0]]))
            self.assertLessEqual(want, test_lint.promoted([old]))
            self.assertEqual(test_lint.promoted(["coral/README.md"]), set())  # it is there

    def test_a_source_or_a_manifest_selects_the_tests_that_read_every_one_of_them(self):
        """A new file with a form that the contract reader does not know, and a generator that takes a new crate, each break a
        test that reads the whole tree: unless the bar runs it, main turns red."""
        import test_lint  # noqa: PLC0415
        suites = ["coral/tools/test_affected.py", "coral/tools/test_contract_items.py"]
        source = "Live.test_every_tracked_source_parses_but_known_exceptions"
        enums = "coral/tools/test_rust_items.py", "Words.test_every_enum_of_the_real_tree_is_seen"
        self.assertIn(enums[1], test_lint.plan(["coral/runtime/execution/src/a_new_file.rs"], [enums[0]])[1][enums[0]])
        crates = {"KernelFilesTests.test_a_kernel_edit_picks_what_is_made_from_its_files", "WholeCrateRows.test_the_real_plan_tests_are_selected_by_a_rule_edit_and_not_by_another",
                  "PremergeNamedTests.test_the_committed_table_names_only_existing_tests"}
        pick = lambda *paths: {s: set(ids) for s, ids in test_lint.plan(list(paths), suites)[1].items()}
        for p in ("coral/std/backends/hip/src/rccl.rs", "coral/std/backends/hip/src/a_new_file.rs", "coral/tests/plans/src/lib.rs"):
            with self.subTest(p):
                got = pick(p)
                self.assertIn(source, got[suites[1]])
                self.assertFalse(crates & got.get(suites[0], set()))
        got = pick("coral/std/backends/hip/Cargo.toml")
        self.assertLessEqual(crates, got[suites[0]])
        self.assertNotIn(source, got[suites[1]])
        for p in ("coral/README.md", "coral/std/backends/hip/README.md", "ci/a.rs"):  # controls: no Rust of the workspace
            self.assertNotIn(source, {i for ids in pick(p).values() for i in ids}, p)

    def test_the_tests_that_read_the_whole_tree_are_known_by_their_code(self):
        import test_lint  # noqa: PLC0415
        text = ("import unittest\n\n\nclass T(unittest.TestCase):\n    def test_all(self):\n        run([\"git\", \"ls-files\", " + "\"*.rs\"])\n"
                "    def test_crates(self):\n        affected.crates" + "(HERE.parent)\n    def test_made_up(self):\n        affected.crates(self.tmp)\n")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "test_x.py"
            f.write_text(text)
            self.assertEqual(test_lint.real_tree_tests(f, test_lint.READS_EVERY_SOURCE), {"T.test_all"})
            self.assertEqual(test_lint.real_tree_tests(f, test_lint.READS_EVERY_CRATE), {"T.test_crates"})

    def test_a_large_diff_reads_the_controls_once(self):
        # plan() parsed every control again for each changed file (0.2 s) and each deleted one (0.4 s), so a diff of
        # 250 files outran this suite's 60 s. The engine's split moves more.
        import test_lint  # noqa: PLC0415
        there = [str(f.relative_to(self.ROOT)) for f in sorted((self.ROOT / "coral/core").glob("*/src/*.rs"))][:8]
        gone = [f"coral/support/collections/src/gone_{i}.rs" for i in range(8)]
        self.assertEqual(len(there), 8)
        with mock.patch.object(test_lint, "found_sites", side_effect=test_lint.found_sites) as reads:
            why, _ = test_lint.plan(there + gone, ["coral/tools/test_lint.py"])
            self.assertIsNone(why)
            self.assertLessEqual(reads.call_count, 2)  # anchor_sites() and suite_names()
            reads.reset_mock()
            test_lint.promoted(there + gone)
            self.assertLessEqual(reads.call_count, 2)
            reads.reset_mock()
            test_lint.dead_names(gone)
            self.assertLessEqual(reads.call_count, 1)

    def test_the_dead_names_of_a_tree_that_joins_changes(self):
        # dead_names(), which the lander's train calls: what deleted_sites() finds in the lint controls, and in any other tool
        # test a path joined to the real tree's root. A literal or a variable's child is a scratch tree's file there.
        import test_lint  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            control, tool = Path(d) / "test_control.py", Path(d) / "ci/test_x.py"
            tool.parent.mkdir()
            control.write_text('A = "a/gone.rs"\n'
                               '# "a/gone.rs"\n'
                               'def g():\n    """plants into\n    "a/gone.rs" too"""\n    return 1  # not "a/gone.rs"\n')
            tool.write_text('A = ROOT / "coral/a/gone.rs"\n'
                            'B = WS / "a" / "gone.rs"\n'
                            'C = Path(__file__).resolve().parents[2] / "coral" / "a/gone.rs"\n'
                            'D = HERE.parent / ".github/x.yml"\n'
                            'E = "coral/a/gone.rs"\n'
                            'F = self.root / "coral/a/gone.rs"\n'
                            'G = ws / "a" / "gone.rs"\n'
                            'H = ROOT / "coral/a/gone.rs.txt"  # ROOT / "coral/a/gone.rs"\n')
            with mock.patch.object(test_lint, "sources", lambda: [control]):
                got = [(g, Path(f).name, n) for g, f, n in
                       test_lint.dead_names(["coral/a/gone.rs", ".github/x.yml", "coral/b/gone.rs"], Path(d))]
        self.assertEqual(got, [("coral/a/gone.rs", "test_control.py", 1), *(("coral/a/gone.rs", "test_x.py", n) for n in (1, 2, 3)),
                               (".github/x.yml", "test_x.py", 4)])

    def test_a_file_that_goes_asks_the_tool_tests_that_name_it(self):  # a lint control plants in session/held.rs by its path: once the file had moved, main was the first to run it
        import test_lint  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            for f, text in (("ci/test_x.py", 'A = ROOT / "coral/a/gone.rs"\nclass X(T):\n    def test_a(self):\n        f(A)\n    def test_b(self):\n        f(1)\n'
                                             '    def test_c(self):\n        f(ROOT / "coral/a/gone.rs")\n    def test_d(self):\n        f(ROOT / "coral/a/here.rs")\n'),
                            ("coral/tools/test_y.py", ""), ("coral/tools/y_tests/test_part.py", 'class P:\n    PART_OF = "Y"\n    def test_e(self):\n        f(WS / "a/gone.rs")\n'), ("coral/a/here.rs", "")):
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / f).write_text(text)
            self.assertEqual(test_lint.tests_of_gone(["coral/a/gone.rs", "coral/a/here.rs"], Path(d)), {"ci/test_x.py": ["X.test_a", "X.test_c"], "coral/tools/test_y.py": ["Y.test_e"]})
            self.assertEqual(test_lint.tests_of_gone(["coral/a/here.rs", "coral/a/other.rs"], Path(d)), {})
        held = "runtime/execution/src/session/held.rs"
        want = "TableSend.test_a_step_sent_or_settled_outside_the_submission_is_refused"
        crate = test_lint.lint_harness.crate_path
        with mock.patch.object(test_lint.lint_harness, "crate_path", lambda name, file="": held if file.startswith("src/session/control/deliver") else crate(name, file)):
            self.assertIn(want, test_lint.asked_by([f"coral/{held}"])["coral/tools/test_lint.py"])
        self.assertEqual(test_lint.asked_by(["coral/a/no_such_file_named_by_a_control.rs"]), {})

    def test_a_rule_that_comes_or_changes_asks_the_tests_that_read_the_real_rules(self):  # a new rule had a key that the sign guard did not know: its test was named by no check, and main was red
        import control_shards  # noqa: PLC0415
        import test_lint  # noqa: PLC0415
        rules = "/".join(("coral", "config", "lint-rules"))
        got = test_lint.asked_by([f"{rules}/a-rule-of-tomorrow.toml"])
        self.assertLessEqual({"RulesOfThisTree.test_the_rules_of_this_tree_are_read", "RulesOfThisTree.test_a_key_that_the_guard_does_not_know_is_named"}, {*got["coral/tools/test_bar.py"]})
        self.assertFalse([i for i in got["coral/tools/test_bar.py"] if i.startswith(("ControlSelection.", "Bar."))])
        for other in (f"{rules}/README.md", "coral/crates/a/src/lib.rs", "coral/config/layers/x.toml"):  # controls: no rule
            self.assertEqual(test_lint.readers_of_rules([other]), {}, other)
        # The cheapest first, and no more than there is room for. By seconds of its own, a test without any being told as 1 s: how many tests read the rules, and what they take, changes with the tree.
        bar, known, read = "coral/tools/test_bar.py", "RulesOfThisTree.test_a_key_that_the_guard_does_not_know_is_named", "RulesOfThisTree.test_the_rules_of_this_tree_are_read"
        with mock.patch.object(control_shards, "read_table", lambda: {(bar, known): 0.5, (bar, read): 0.4}):
            for room, asked in ((0.9, {bar: [read, known]}), (0.8, {bar: [read]}), (0.3, {})):
                with mock.patch.object(test_lint, "RULE_READERS_S", room):
                    self.assertEqual(test_lint.readers_of_rules([f"{rules}/a-rule-of-tomorrow.toml"]), asked, room)

    def test_lint_control_file_selects_its_tests_and_the_suite_wide_scans(self):
        # a control file of test_lint.py (lint_tests/test_*.py): the tests of its classes, plus the scans that read
        # every control file (PlantedNames refuses a file that plants a real type name). Found by the harness's glob names
        # (test_lint.SUITE_SCAN_NAMES), not a list of tests.
        import test_lint  # noqa: PLC0415
        scans = {"PlantedNames.test_every_planted_pub_type_is_reserved_or_intentional", "SuiteLayout.test_real_layout_passes"}
        for path, own in (("coral/tools/lint_tests/test_coll_call_callsite.py", {"CollCallCallsite.test_a_collective_call_outside_the_bindings_is_refused"}),
                          ("coral/tools/lint_tests/test_claim_premises.py", set(test_lint._Source().tests_in_file(
                              str(HERE / "lint_tests" / "test_claim_premises.py"))))):
            with self.subTest(path=path):
                runs, summary = self.select(path)
                self.assertEqual(runs[1:], ["coral/tools/test_rule_controls.py"])
                ids = set(runs[0].split()[3:])
                self.assertTrue(own and own <= ids, (own, ids))
                self.assertTrue(scans <= ids, ids)
                # negative control: no other control file's own tests (the selection stays seconds)
                self.assertNotIn("Clean.test_clean_tree_passes_both", ids)
                self.assertTrue(summary.startswith("selected: test_lint["), summary)

    def test_a_control_files_helper_reaches_only_that_files_tests(self):
        # Names such as `lines`, `named` and `crate`, followed into every other control file, would make an edit of
        # plain-exec-fns.toml run hundreds of controls before the merge instead of some 26. No control file imports another
        # (layout_problems()), so a name one defines is run by its own classes only.
        import test_lint  # noqa: PLC0415
        src = test_lint._Source()
        controls = {str(f) for f in test_lint.lint_harness.control_files()}
        homes: dict[str, dict[str, int]] = {}
        for f, first, _, kind, name in src.units:
            if kind == "name" and f in controls:
                homes.setdefault(name, {})[f] = first
        shared = {n: at for n, at in homes.items() if len(at) > 1}
        self.assertIn("lines", shared)  # not vacuous: a name that several control files define
        for name, at in shared.items():
            for f, first in at.items():
                got = src.tests_for_lines({(f, first)})
                self.assertLessEqual(got, src.tests_in_file(f), (name, f))
        f = str(HERE / "lint_tests" / "test_plain_exec_fns.py")
        self.assertTrue(src.tests_for_lines({(f, shared["lines"][f])}))  # its own tests still run
        # negative control: a name of the shared harness is followed into every control file
        harness = str(HERE / "lint_tests" / "lint_harness.py")
        at = next(first for g, first, _, kind, name in src.units if g == harness and (kind, name) == ("name", "crate_path"))
        users = {src.file_of[t.split(".")[0]] for t in src.tests_for_lines({(harness, at)})}
        self.assertGreater(len(users & controls), 10)

    def test_a_new_control_class_selects_the_real_tree_selection_tests(self):
        # A new class that reads tools/ by pattern joins every tools/ edit's picks, and these tests pin those. A control file whose edit adds or removes a class (or a
        # new one), and a new bar_tests/ file or class, now also run ControlSelection; an edit within its classes not.
        path = "coral/tools/lint_tests/test_lint_default_base.py"
        renamed = self.root_base(lambda live: live.replace("class LintDefaultBase(", "class LintDefaultBaseOld("), path)
        runs, _ = self.select(path, env=renamed)
        bar = [r for r in runs if r.startswith("coral/tools/test_bar.py")]
        self.assertEqual(len(bar), 1, runs)
        self.assertTrue(bar[0].split()[1:] and all(i.startswith("ControlSelection.") for i in bar[0].split()[1:]), bar)
        same = self.root_base(lambda live: live + "\n# an edit within its classes\n", path)
        runs, _ = self.select(path, env=same)
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_rule_controls.py"], runs)
        part = "coral/tools/bar_tests/test_lint_threads.py"
        renamed = self.root_base(lambda live: live.replace("class ", "class Old", 1), part)
        runs, _ = self.select(part, env=renamed)
        self.assertEqual(len(runs), 1, runs)
        self.assertIn("ControlSelection.", runs[0])
        self.assertIn("LintThreads.test_budget_split_over_workers", runs[0])

    def test_the_files_the_premise_ledger_controls_plant_in_select_them(self):
        # test_hygiene.py plants a condition in the claim, `release_claim`, and copies the crate that states it and that its rows name (core/spec)
        # and the one whose `serves` gives it (the checked execution). An edit of a file that it copies selects it.
        hygiene = lambda p: any(r.startswith("coral/tools/test_hygiene.py") for r in self.select(p)[0])
        self.assertTrue(hygiene("coral/runtime/session/src/execution_state/theorem.rs"))
        self.assertTrue(hygiene("coral/core/spec/src/execution/session.rs"))
        self.assertTrue(hygiene("coral/core/spec/src/execution/run/device_assumptions.rs"))
        self.assertFalse(hygiene("coral/runtime/execution/src/session/producer.rs"))  # control: the ledger reads no statement of the engine's

    def test_a_renamed_test_id_selects_every_test_that_names_it(self):
        # Files here name lint controls by their ids, so a renamed one breaks them. The merge base's coll-call file defines an id that only this file's string below names.
        path, old = "coral/tools/lint_tests/test_coll_call_callsite.py", "CollCallCallsite.test_planted_old_name_of_a_control"
        live = "def test_a_collective_call_outside_the_bindings_is_refused("
        bar = lambda edit: [t for r in self.select(path, env=self.root_base(edit, path))[0] for t in r.split()
                            if r.startswith("coral/tools/test_bar.py")]
        self.assertIn("ControlSelection.test_a_renamed_test_id_selects_every_test_that_names_it",
                      bar(lambda t: t.replace(live, f"def {old.split('.')[1]}(", 1)))
        self.assertEqual(bar(lambda t: t + "# planted comment\n"), [])  # control: an edit that renames nothing

    def test_lint_harness_selects_the_whole_lint_suite(self):  # negative control: the shared harness runs everything
        runs, _ = self.select("coral/tools/lint_tests/lint_harness.py")
        self.assertEqual(runs, ["coral/tools/test_lint.py -j 6"])

    def test_the_lint_suites_own_file_and_the_tool_pins_select_it_whole(self):  # the bar runs what this selects
        for path in ("coral/tools/test_lint.py", "coral/tools/lint-tools.env"):
            with self.subTest(path):
                self.assertIn("coral/tools/test_lint.py -j 6", self.select(path)[0])

    def test_a_rust_crate_under_tools_is_placed_like_any_crate(self):
        # an edit of a tool that tests kernels or of the plan command ran the full list, 150 s of its bar.
        parses = "coral/tools/test_contract_items.py Live.test_every_tracked_source_parses_but_known_exceptions"  # any source
        enums = "coral/tools/test_rust_items.py Words.test_every_enum_of_the_real_tree_is_seen"  # any source too
        self.assertEqual(self.select("coral/tools/plan-cli/tests/cli.rs")[0], [parses, enums])
        # Files of the oracle are under the lock of the sign guard, whose tests name them: those tests run too, and no other of test_bar.py.
        guard, *rest = self.select("coral/tools/coral-oracle/src/lib.rs")[0]
        self.assertEqual(rest, [parses, enums])
        suite, *ids = guard.split()
        self.assertEqual(suite, "coral/tools/test_bar.py")
        self.assertIn("PremiseAsk.test_an_edit_of_the_lock_asks", ids)
        guards = ("Bar.test_needs_sign_", "NeedsSignBlock.", "NeedsSignInTime.", "PremiseAsk.")
        self.assertEqual([x for x in ids if not x.startswith(guards)], [])
        # Its manifest is under that lock too: the guard's tests again, by name, and no other of test_bar.py.
        runs, _ = self.select("coral/tools/coral-oracle/Cargo.toml")
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_hygiene.py", "coral/tools/test_bar.py",
                                                        "coral/tools/test_feature_check.py", "coral/tools/test_affected.py", parses.split()[0]])
        ids = runs[2].split()[1:]
        self.assertTrue(ids)
        self.assertEqual([x for x in ids if not x.startswith(guards)], [])
        # negative controls: cargo-coral, which lint.sh runs, and a directory under tools/ that is no crate
        self.assertIn("coral/tools/test_bar.py", self.select("coral/tools/cli/src/main.rs")[0])
        self.assertEqual(self.select("coral/tools/not-a-crate/src/lib.rs")[0], self.FULL)

    def test_a_root_doc_selects_the_suites_that_read_markdown(self):
        # an edit of coral/README.md ran the full list, 135 s of its bar.
        suites = lambda path: {r.split()[0].rsplit("/", 1)[1] for r in self.select(path)[0]}
        self.assertEqual(suites("coral/CLAUDE.md"), {"test_hygiene.py"})
        self.assertEqual(suites("coral/README.md"), {"test_hygiene.py", "test_fresh_main_check.py"})  # names that path
        # A doc in a directory: the suites naming it or its directory, not those naming the doc beside it.
        self.assertEqual(suites("coral/docs/guarantee/10-requirements.md"), {"test_cap_delta.py"})
        for path in ("coral/planted.py", "coral/planted.toml"):  # negative controls: code and data keep the full list
            with self.subTest(path):
                self.assertEqual(self.select(path)[0], self.FULL)

    def test_deleted_control_file_is_still_attributed(self):  # the file is gone; its directory still names it
        runs, _ = self.select("coral/config/planted-faults/PF-gone.mut-deleted.toml")
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py"])

    def test_rule_file_selects_the_tests_naming_its_rule_and_the_suites_reading_its_directory(self):
        runs, _ = self.select("coral/config/lint-rules/bytes.toml")
        self.assertIn("Quarantine.test_seq_u8_return_type", runs[0])  # only_vla("bytes", ...)
        self.assertNotIn("LayersVendorFfi.test_core_runtime_never_imports_vendor_ffi", runs[0])  # a strata control
        self.assertIn("coral/tools/test_cap_delta.py", runs)  # ClosedList reads every file in config/lint-rules/
        self.assertNotIn("coral/tools/test_bar.py", runs)

    def test_rule_file_named_by_its_path_selects_its_users_only(self):
        # test_lint's tree copy edits one-name-one-type.toml (unreserve) by its full path: an edit to that file runs
        # every test on the copy, and an edit to another rule file does not.
        runs, _ = self.select("coral/config/lint-rules/one-name-one-type.toml")
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertIn("LayersVendorFfi.test_core_runtime_never_imports_vendor_ffi", runs[0])
        runs, _ = self.select("coral/config/lint-rules/bytes.toml")
        self.assertNotIn("LayersVendorFfi.test_core_runtime_never_imports_vendor_ffi", runs[0])

    def test_rule_file_named_by_its_path_selects_the_other_suites_tests_that_name_it(self):
        # test_sign_homes.py reads tcb-inventory.toml and names it by its path alone. Unless the bar runs the class for a line
        # taken out of the list, main turns red.
        runs, _ = self.select("coral/config/lint-rules/tcb-inventory.toml")
        bar = [r.split()[1:] for r in runs if r.startswith("coral/tools/test_bar.py")]
        self.assertEqual(len(bar), 1, runs)
        self.assertIn("SignHomes.test_trusted_code_asks_at_its_new_place", bar[0])
        self.assertEqual([i for i in bar[0] if i.startswith("ControlSelection.")], [])  # it names paths as what it asks about, and reads none

    def base_with(self, d: str, path: str, text: str) -> dict[str, str]:
        """The environment of a selection read against a synthetic merge base whose only file is `path` holding
        `text`: its objects go to `d`, the real repository's stay readable (nothing is written into the checkout)."""
        git = ["git", "-C", str(self.ROOT)]
        common = subprocess.run(git + ["rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True,
                                text=True, check=True).stdout.strip()
        env = clean_env(GIT_OBJECT_DIRECTORY=d, GIT_ALTERNATE_OBJECT_DIRECTORIES=f"{common}/objects",
                        GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_NAME="t",
                        GIT_COMMITTER_EMAIL="t@example.invalid")  # a CI host has no git identity

        def run(*a: str, inp: str | None = None) -> str:
            return subprocess.run(git + list(a), input=inp, capture_output=True, text=True, check=True,
                                  env=env).stdout.strip()
        tree = ""
        parts = path.split("/")
        obj, mode = run("hash-object", "-w", "--stdin", inp=text), "100644 blob"
        for i in range(len(parts) - 1, -1, -1):
            tree = run("mktree", inp=f"{mode} {obj}\t{parts[i]}\n")
            obj, mode = tree, "040000 tree"
        commit = run("commit-tree", tree, "-m", "base")
        return {"GIT_OBJECT_DIRECTORY": d, "GIT_ALTERNATE_OBJECT_DIRECTORIES": f"{common}/objects",
                "CORAL_PLAN_BASE": commit}

    def test_rule_file_selects_the_tests_of_an_id_it_defined_at_the_merge_base(self):
        # An edit that renames or removes an id: the tests exercising the old id still run (they fail on a removed
        # rule). The merge base's bytes.toml defined the id coll-call-callsite.
        old, tagged = '[ast.rules.coll-call-callsite]\nkind = "forbid"\n', "CollCallCallsite.test_a_collective_call_outside_the_bindings_is_refused"
        with tempfile.TemporaryDirectory() as d:
            runs, _ = self.select("coral/config/lint-rules/bytes.toml",
                                  env=self.base_with(d, "coral/config/lint-rules/bytes.toml", old))
        self.assertIn(tagged, runs[0])
        self.assertIn("Quarantine.test_seq_u8_return_type", runs[0])  # this tree's id too
        # negative control: read without the base, the old id's test is not selected
        runs, _ = self.select("coral/config/lint-rules/bytes.toml")
        self.assertNotIn(tagged, runs[0])

    def test_rule_file_that_does_not_parse_selects_the_full_list(self):  # negative control: its ids are unknown
        with tempfile.TemporaryDirectory() as d:
            runs, summary = self.select("coral/config/lint-rules/bytes.toml",
                                        env=self.base_with(d, "coral/config/lint-rules/bytes.toml", "[ast.rules.\n"))
        self.assertEqual(runs, self.FULL)
        self.assertTrue(summary.startswith("full list (coral/config/lint-rules/bytes.toml changed: it does not parse at "
                                           "the merge base"), summary)

    def test_every_rule_files_id_tests_are_selected(self):  # negative control: no test of an edited rule is dropped
        # For a spread of rule files: every test method in lint_tests/ whose own body holds one of the file's ids as a
        # string literal is in the file's selection. Read with ast here, independently of plan().
        import ast
        import test_lint
        named: dict[str, set[str]] = {}  # string literal -> Class.test names whose body holds it
        for c in sorted((HERE / "lint_tests").glob("test_*.py")):
            for cls in ast.parse(c.read_text()).body:
                if not isinstance(cls, ast.ClassDef):
                    continue
                for fn in cls.body:
                    if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_"):
                        for n in ast.walk(fn):
                            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                                named.setdefault(n.value, set()).add(f"{cls.name}.{fn.name}")
        # The directory by one file's path: naming the directory would select this suite for every rule edit.
        rules = sorted((self.ROOT / "coral/config/lint-rules/bytes.toml").parent.glob("*.toml"))
        picked = [f for f in rules if (test_lint._toml_ids(f) | {f.stem}) & named.keys()]
        self.assertGreater(len(picked), 10, "few rule ids are named by a test: the check reads the wrong files")
        for f in picked[:: max(1, len(picked) // 10)]:  # each costs one plan() run
            expect = set().union(*(named.get(i, set()) for i in test_lint._toml_ids(f) | {f.stem}))
            with self.subTest(rule=f.name):
                runs, _ = self.select(f"coral/config/lint-rules/{f.name}")
                self.assertTrue(runs and runs[0].startswith("coral/tools/test_lint.py"), runs)
                self.assertEqual(expect - set(runs[0].split()[3:]), set())

    def test_crate_manifest_selects_its_anchored_tests_and_clean(self):
        runs, summary = self.select("coral/std/kernels/manifest/Cargo.toml")  # a strata control plants edges into it
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_hygiene.py",
                                                        "coral/tools/test_feature_check.py", "coral/tools/test_affected.py", "coral/tools/test_contract_items.py"])
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertIn("LayersVendorFfi.test_core_runtime_never_imports_vendor_ffi", runs[0])
        self.assertNotIn("CollCallCallsite.test_a_collective_call_outside_the_bindings_is_refused", runs[0])
        self.assertTrue(summary.startswith("selected: test_lint["), summary)
        # a manifest no control names, beside its layer file: Clean plus the layer's tests, not the full list; and
        # test_hygiene.py, whose crate-table controls read config/layers/ layer files (a crate's layer is a table column);
        # and the suites whose real-workspace test reads every manifest (hygiene.py's manifest checks, feature_check.py)
        runs, _ = self.select("coral/config/layers/004-tests-control-evidence.toml", "coral/tests/control-evidence/Cargo.toml")
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_hygiene.py",
                                                        "coral/tools/test_feature_check.py", "coral/tools/test_affected.py", "coral/tools/test_contract_items.py"])
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])

    def test_a_changed_dependency_line_runs_the_boundary_controls_before_merge(self):
        # A new dependency of a crate can break a BoundaryLayers control that plants a crate beside it.
        import test_lint  # noqa: PLC0415
        want = test_lint._Source().dependency_controls()
        self.assertIn("BoundaryLayers.test_no_plain_crate_uses_coral_runtime_serving", want)
        self.assertIn("Boundaries.test_a_shipped_crate_never_depends_on_the_test_plans", want)  # else a new crate below an application is red in it on main alone
        self.assertNotIn("Boundaries.test_a_device_opener_in_plain_rust_is_refused", want)  # that one test of its class
        with mock.patch.object(test_lint, "DEPENDENCY_CONTROLS", ("Boundaries.test_gone",)), self.assertRaises(AssertionError):  # planted: a test that was renamed is no empty choice
            test_lint._Source().dependency_controls()

        def picked(path: str, edit) -> set[str]:
            runs, _ = self.select(path, env={"LINT_CONTROLS_NO_LINT": "1", **self.root_base(edit, path)})
            return {i for r in runs if r.startswith("coral/tools/test_lint.py") for i in r.split()} & want

        def one_less(text: str) -> str:  # the base has one dependency line less, so the edit adds it
            line = next(ln for ln in text.splitlines(True) if " = { path = " in ln)
            return text.replace(line, "", 1)

        manifests = ("coral/server/worker/Cargo.toml",  # a dependency line
                     "coral/runtime/submission/Cargo.toml")
        for path in manifests:
            with self.subTest(path=path):
                self.assertEqual(picked(path, one_less), want)
                # negative control: an edit of the same manifest outside its dependency tables runs none of them
                self.assertEqual(picked(path, lambda t: t.replace("[package]\n", "[package]\n# planted\n", 1)), set())
                self.assertEqual(picked(path, lambda t: re.sub(r'(?m)^description = "', 'description = "Planted ', t, count=1)), set())

    def test_a_new_feature_runs_the_control_that_classifies_features_before_merge(self):
        # A new feature breaks the control that wants every feature in one list.
        path, control = "coral/server/command/Cargo.toml", "PlantedChecksRun.test_the_rule_reads_the_controls_and_every_feature_is_classified"

        def picked(edit) -> bool:
            runs, _ = self.select(path, env={"LINT_CONTROLS_NO_LINT": "1", **self.root_base(edit, path)})
            return any(control in r.split() for r in runs if r.startswith("coral/tools/test_lint.py"))
        text = (self.ROOT / path).read_text()
        self.assertIn("\n[features]\n", text)
        self.assertTrue(picked(lambda t: t.replace("\n[features]\n", "\n[metadata-was]\n", 1)))  # the base has none: the edit adds them
        self.assertTrue(picked(lambda t: t.replace("\n[features]\n", "\n[features]\nplanted = []\n", 1)))  # and here one goes
        self.assertFalse(picked(lambda t: t.replace("[package]\n", "[package]\n# planted\n", 1)))

    def test_a_crate_that_comes_to_a_folder_runs_the_controls_that_read_the_folder(self):
        """tests/external: two classes read every manifest below it, and none names a new crate there. The second starts a process, which a check leaves to main unless the change touches what the control reads."""
        new, other = "/".join(("coral", "tests", "external", "restarted-round", "Cargo.toml")), "/".join(("coral", "graph", "ir", "Cargo.toml"))
        manifests, jobs = "OutsideClients.test_only_the_probes_name_the_held_session", "ExternalVerus.test_the_jobs_are_eight_at_most_and_the_long_parts_stand_apart"
        planted = lambda t: t + "# planted\n"  # noqa: E731

        def runs(path: str, base: str) -> set[str]:
            got, _ = self.select(path, env={"LINT_CONTROLS_NO_LINT": "1", **self.root_base(planted, base)})
            return {manifests, jobs} & {i for r in got if r.startswith("coral/tools/test_lint.py") for i in r.split()}
        self.assertEqual(runs(new, other), {manifests, jobs})  # the base has no such file
        self.assertEqual(runs(new, new), {manifests})  # control: a comment in one that is there
        self.assertEqual(runs(other, new), set())  # control: a crate that comes elsewhere

    def test_the_manifests_that_a_check_hands_on_are_those_that_come_or_go_there(self):
        import test_lint  # noqa: PLC0415
        new, other = "/".join(("coral", "tests", "external", "restarted-round", "Cargo.toml")), "/".join(("coral", "graph", "ir", "Cargo.toml"))
        sites = {"tests/external/": [("a.py", 1)], "graph/ir/Cargo.toml": [("b.py", 2)]}
        gone = new.replace("restarted-round", "planted-gone")

        def asked(paths: list[str], base: str) -> list[str]:
            with mock.patch.dict(os.environ, self.root_base(lambda t: t + "# planted\n", base)):
                return sorted(test_lint.folder_readers(self.ROOT, paths, sites))
        self.assertEqual(asked([new, other, "README.md", new.replace("Cargo.toml", "src/lib.rs"), gone, ""], other), [new])
        self.assertEqual(asked([new, other], new), [])  # both are there, or no control reads the folder

    def test_a_crate_that_comes_where_another_suite_lists_the_crates_asks_that_test(self):
        """test_hygiene.py takes every crate two folders below engines/ for an application. A policy that came there turned main red, and no check had named the test."""
        import test_lint  # noqa: PLC0415
        at = lambda *x: "/".join(("coral", *x, "Cargo.toml"))  # noqa: E731
        there, deeper, other = at("engines", "gemma3", "mi210"), at("engines", "shared", "mi210", "x"), at("graph", "ir")
        suite, test = "/".join(("coral", "tools", "test_hygiene.py")), "HygieneControls.test_every_real_card_and_application_is_asked_for_its_vendor"
        planted = lambda t: t + "# planted\n"  # noqa: E731

        def asked(paths: list[str], base: str) -> dict:
            with mock.patch.dict(os.environ, self.root_base(planted, base)):
                return test_lint.crate_listers(self.ROOT, paths, [suite])
        self.assertEqual(asked([there, deeper, other, there.replace("Cargo.toml", "src/lib.rs"), ""], other), {there: {suite: {test}}})  # the base has it not
        self.assertEqual(asked([there, other], there), {})  # control: a comment in one that is there; and one that comes elsewhere

    def test_an_edit_near_a_proc_macro_crate_runs_its_reach_control_before_merge(self):
        # A `macro_rules!` in std/kernels/contract-forms changes the answer of the control that says what it reaches. It can also change with a crate that depends on the macros, however far up.
        import test_lint  # noqa: PLC0415
        suite, control = "coral/" + test_lint.PROC_MACRO_CONTROL[0], test_lint.PROC_MACRO_CONTROL[1]
        self.assertIn(f"def {control.split('.')[1]}(", (self.ROOT / suite).read_text())

        def picked(*paths: str) -> list[str]:
            runs, _ = self.select(*paths, env={"LINT_CONTROLS_NO_LINT": "1"})
            return [r for r in runs if r.startswith(suite)]
        parses = "Live.test_every_tracked_source_parses_but_known_exceptions"  # any source
        for path in ("coral/std/kernels/contract-forms/src/forms.rs", "coral/std/kernels/contract-forms/Cargo.toml",  # the macros
                     "coral/std/kernels/mi210/src/binaries/code.rs", "coral/cli/Cargo.toml"):  # a dependent, and one three steps up
            with self.subTest(path=path):
                self.assertEqual(picked(path), [f"{suite} {parses} {control}" if path.endswith(".rs") else f"{suite} {control}"])
        # negative controls: a crate that depends on none, and a file of the macros that is no source
        self.assertEqual(picked("coral/server/scheduling-policy/src/lib.rs", "coral/std/kernels/contract-forms/README.md"), [f"{suite} {parses}"])

    def test_the_crates_near_a_proc_macro_are_read_from_the_manifests(self):
        import test_lint  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["m", "a", "b", "c"]\n')
            for name, more in (("m", "[lib]\nproc-macro = true\n"), ("a", '[dependencies]\nm = { path = "../m" }\n'),
                               ("b", '[dev-dependencies]\na = { path = "../a" }\n'), ("c", "")):
                (ws / name / "src").mkdir(parents=True)
                (ws / name / "src/lib.rs").write_text("")
                (ws / name / "Cargo.toml").write_text(f'[package]\nname = "{name}"\n{more}')
            self.assertEqual(test_lint.proc_macro_dirs(ws), {"m", "a", "b"})
            self.assertFalse(test_lint.renames_a_crate(ws / "Cargo.toml"))  # nor does main's: an edit of it alone does not run the control
            (ws / "Cargo.toml").write_text('[workspace.dependencies]\nother = { package = "m", path = "m" }\n')
            self.assertTrue(test_lint.renames_a_crate(ws / "Cargo.toml"))
            (ws / "m/Cargo.toml").write_text('[package]\nname = "m"\n')  # negative control: no proc-macro crate, nothing near one
            self.assertEqual(test_lint.proc_macro_dirs(ws), set())
        with mock.patch.object(test_lint, "_affected", return_value="affected.py did not load"):
            self.assertIsNone(test_lint.proc_macro_dirs(self.ROOT / "coral"))  # then the control runs for any source
        stops = mock.Mock(crates=mock.Mock(side_effect=SystemExit("affected: cargo metadata failed")))
        with mock.patch.object(test_lint, "_affected", return_value=stops):
            self.assertIsNone(test_lint.proc_macro_dirs(self.ROOT / "coral"))

    def test_a_dependency_change_is_read_from_every_dependency_table(self):
        import test_lint  # noqa: PLC0415
        path = "coral/runtime/submission/Cargo.toml"

        def changes(old: str, new: str) -> bool:
            with tempfile.TemporaryDirectory() as d:
                git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                                check=True, capture_output=True)
                f = Path(d) / path
                f.parent.mkdir(parents=True)
                f.write_text(old)
                git("init", "-q"), git("add", "."), git("commit", "-qm", "base")
                f.write_text(new)
                with mock.patch.dict(os.environ, {"CORAL_PLAN_BASE": "HEAD"}):
                    return test_lint.dependencies_change(Path(d), path)

        plain = '[package]\nname = "a"\n[dependencies]\nb = "1"\n'
        unix, win = ("[target.'cfg(%s)'.dependencies]\nc = \"1\"\n" % k for k in ("unix", "windows"))
        for new in (plain + 'c = "1"\n', plain.replace('"1"', '"2"'), plain + '[dev-dependencies]\nc = "1"\n',
                    plain + '[build-dependencies]\nc = "1"\n', plain + unix, "not toml ["):
            with self.subTest(new=new):
                self.assertTrue(changes(plain, new))
        self.assertTrue(changes(plain + unix, plain + win))  # moved to another target
        self.assertFalse(changes(plain, plain.replace("[dependencies]", "# a comment\n[lints]\nworkspace = true\n[dependencies]")))
        # fail closed: no merge base to read the edit against
        with mock.patch.dict(os.environ, {"CORAL_PLAN_BASE": ""}):
            self.assertTrue(test_lint.dependencies_change(self.ROOT, path))

    def test_a_crate_source_named_in_a_tuple_assignment_selects_its_users(self):
        # A control file naming a crate source in `BASE_FILE, BASE_ITEM = ...`: each target is a name. Read as
        # module-level code, that site makes every edit of the source run the full list.
        import test_lint  # noqa: PLC0415 (the plan's own source reader)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "test_planted.py"
            f.write_text('A, (B, C) = "x/src/lib.rs", ("y", "z")\n[D, E] = 1, 2\nfor _ in ():\n    F = "w"\n')
            with mock.patch.object(test_lint, "sources", return_value=[f]):
                src = test_lint._Source._parsed(object.__new__(test_lint._Source))
            names = {name for uf, _, _, kind, name in src.units if uf == str(f) and kind == "name"}
            self.assertEqual(names, {"A", "B", "C", "D", "E"})
            # negative control: other module-level code (a loop's body) is still unattributable, so plan() fails closed
            self.assertIsNone(src.unit_at((str(f), 4)))

    def test_a_tool_that_a_control_file_imports_at_its_head_selects_that_files_tests(self):
        # `import driver_runs` in one control file made each edit of that tool, and of the gate that runs it, run the full list.
        import test_lint  # noqa: PLC0415 (the plan's own source reader)
        runs, summary = self.select("coral/tools/driver_runs.py")
        self.assertTrue(summary.startswith("selected: "), summary)
        self.assertIn("DriverRunsControls.", runs[0])
        # negative control: the harness's own imports are every file's, and stay unattributable
        src = test_lint._Source()
        harness = next(f for f in src.text if f.endswith("/lint_harness.py"))
        line = next(n for n, t in enumerate(src.text[harness], 1) if t.startswith("import "))
        self.assertIsNone(src.tests_for_lines({(harness, line)}))

    def test_crate_manifest_selects_the_tests_naming_its_crate(self):
        runs, _ = self.select("coral/std/drivers/cuda/Cargo.toml")  # a control edits its manifest
        self.assertIn("LayersVendorFfi.test_ffi_fakes_never_a_normal_dependency", runs[0])
        self.assertIn("coral/tools/test_hygiene.py", runs)
        # negative control: the root manifest and a crate under tools/ are not crate manifests here
        for path in ("coral/Cargo.toml", "coral/tools/cli/Cargo.toml"):
            with self.subTest(path=path):
                self.assertEqual(self.select(path)[0], self.FULL)

    def test_doc_beside_tools_data_selects_only_the_suites_reading_its_directory(self):
        # config/consumers/README.md changes no lint verdict (lint.sh's hygiene gate checks its paths): only the suites that
        # read the directory run (test_bar.py's files naming it; test_affected.py, which tests config/consumers as lint data
        # affected.py's build scope skips); no Clean, no other suite
        runs, summary = self.select("coral/config/consumers/README.md")
        self.assertEqual(sorted(r.split()[0] for r in runs), ["coral/tools/test_affected.py", "coral/tools/test_bar.py"])
        self.assertIn("ConsumerTable.test_directory_files_are_read_in_name_order", " ".join(runs))
        self.assertTrue(summary.startswith("selected: test_bar["), summary)

    def test_doc_in_a_directory_no_suite_reads_selects_nothing(self):  # a doc changes no lint verdict
        runs, summary = self.select("coral/tools/unnamed/README.md")
        self.assertEqual(runs, [])
        self.assertTrue(summary.startswith("selected: none"), summary)

    def test_split_suite_file_selects_only_its_tests(self):
        # tools/bar_tests/ (this suite's own files): a part file selects the ids it defines, the harness the suite
        runs, _ = self.select("coral/tools/bar_tests/test_lint_threads.py")
        self.assertEqual(runs, ["coral/tools/test_bar.py LintThreads.test_budget_split_over_workers "
                                "LintThreads.test_control_no_quota_is_the_affinity_count "
                                "LintThreads.test_default_jobs_follow_the_cgroup_cpu_quota "
                                "LintThreads.test_never_above_budget_or_cap"])
        runs, _ = self.select("coral/tools/bar_tests/test_bar_four_lanes.py")
        self.assertEqual(len(runs), 1, runs)
        self.assertTrue(runs[0].startswith("coral/tools/test_bar.py Bar.test_"), runs)
        self.assertNotIn("ControlSelection.", runs[0])
        self.assertEqual(self.select("coral/tools/bar_tests/bar_harness.py")[0], ["coral/tools/test_bar.py"])

    def test_a_tool_one_split_file_names_selects_only_that_files_tests(self):
        # trust_sign.py: of tools/bar_tests/ only test_bar_needs_sign.py, test_folders_that_moved.py and test_bar_api_safety.py name it (the harness copies it
        # into no fixture; those tests copy it into their own, or import it): their tests, not test_bar.py whole.
        runs, summary = self.select("coral/tools/trust_sign.py")
        bar = [r for r in runs if r.startswith("coral/tools/test_bar.py")]
        self.assertEqual(len(bar), 1, runs)
        ids = set(bar[0].split()[1:])
        import test_lint  # noqa: PLC0415 (the plan's own reader of a split file)
        own = {i for f in ("test_bar_needs_sign.py", "test_folders_that_moved.py", "test_bar_api_safety.py") for i in test_lint._split_file_ids(HERE / "bar_tests" / f)}
        here = set(test_lint._split_file_ids(HERE / "bar_tests" / "test_control_selection_paths.py"))
        first = set(test_lint._split_file_ids(HERE / "bar_tests" / "test_bar_needs_sign.py"))
        self.assertTrue(first <= ids <= own | here, ids - own - here)
        self.assertIn("test_bar[", summary)
        # negative control: a tool the harness copies into every fixture (feature_check.py) still runs the suite whole
        runs, _ = self.select("coral/tools/feature_check.py")
        self.assertIn("coral/tools/test_bar.py", runs)

    def test_tool_lint_sh_runs_outside_the_controls_selects_its_suite(self):
        runs, _ = self.select("coral/tools/hygiene.py")
        # the bar's own tests read its list of gates from bar.sh (LINT_GATES) and name none of them, so an edit of the hygiene gate's tool selects none
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_hygiene.py"])
        self.assertIn("LintGateSelection.test_only_runs_the_named_gate_and_names_the_rest", runs[0])  # its gate
        runs, _ = self.select("coral/tools/affected.py")
        self.assertEqual(sorted(r.split()[0] for r in runs),
                         ["coral/tools/test_affected.py", "coral/tools/test_bar.py", "coral/tools/test_contract_items.py",
                          "coral/tools/test_feature_check.py", "coral/tools/test_lint.py"])  # these copy or import it
        self.assertIn("LintGateSelection.test_only_runs_the_named_gate_and_names_the_rest", runs[0])  # "complete"
        self.assertIn("NoRustInPython.test_named_exception_tests_docs_and_whole_tree_scans_pass", runs[0])
        self.assertNotIn("Clean.test_clean_tree_passes_both", runs[0])
        runs, _ = self.select("coral/tools/contract_items.py")  # affected.py's contract reader: test_bar copies it
        self.assertTrue({"coral/tools/test_contract_items.py", "coral/tools/test_bar.py"}
                        <= {r.split()[0] for r in runs}, runs)
