import tempfile
from pathlib import Path


class ControlSelectionWorkflow:
    PART_OF = "ControlSelection"

    def test_a_file_of_a_tools_dir_with_its_own_job_selects_only_what_names_it(self):  # not the full list
        # tools/trace/'s suites run in their own job; no control reads these files, so an edit there selects none.
        # Names built from parts: a literal would make this file their reader.
        trace = "/".join(("coral", "tools", "trace"))
        for name in (("trace_check", "py"), ("test_trace_check", "py")):
            runs, summary = self.select(f"{trace}/{'.'.join(name)}")
            self.assertEqual(runs, [], name)
            self.assertTrue(summary.startswith("selected: none ("), (name, summary))
        # control: a tool in tools/ itself (lint tool code) still selects the controls that read it
        runs, summary = self.select("/".join(("coral", "tools", "gone")) + ".py")
        self.assertTrue(runs and summary.startswith("selected: test_lint["), summary)

    def test_workflow_selects_only_what_names_it(self):  # not the full list
        wf = ".github/workflows/sea-lion-cpu" + ".yml"  # unnamed here
        runs, summary = self.select(wf)
        self.assertEqual(runs, [])
        self.assertTrue(summary.startswith("selected: none ("), summary)
        # The fast main watcher splits lint.sh's gates: the one lint control that reads the split.
        # Of test_bar.py, the three tests reading its lint-mutate and lint-manual jobs
        # (bar_tests/test_control_selection_mutate_matrix.py
        # names it literally: a name built from parts is not selected).
        # test_cap_delta.py whole (about 20 s): its MergedSigns reads the workflow's signs step (merged_signs.py).
        runs, _ = self.select(".github/workflows/coral-main-quick" + ".yml")
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_cap_delta.py",
                                                        "coral/tools/test_bar.py"])
        self.assertEqual(runs[0].split()[3:], ["LintGateSelection.test_ci_split_covers_every_gate"])
        self.assertEqual(runs[1].split()[1:], [])
        self.assertEqual(runs[2].split()[1:], ["ControlSelection.test_main_asks_first_what_a_check_had_no_answer_for",
                                               "ControlSelection.test_manual_matrix_matches_the_shard_count",
                                               "ControlSelection.test_mutate_matrix_matches_the_shard_count"])
        runs, _ = self.select(".github/workflows/coral-next.yml")  # the suites that read it (it runs no lint gate)
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_bar.py", "coral/tools/test_affected.py",
                                                        "ci/test_fresh_main_check.py"])

    def test_a_suite_that_starts_to_read_a_file_selects_these_tests(self):
        suite = "coral/tools/test_cap_" + "delta.py"
        pinned = "ControlSelection.test_workflow_selects_only_what_names_it"

        def bar(edit) -> list[str]:
            runs = self.select(suite, env=self.root_base(edit, suite))[0]
            return next((r.split()[1:] for r in runs if r.startswith("coral/tools/test_bar.py")), [])
        # the merge base names a workflow this tree's suite does not (read the other way: the suite stops naming it)
        self.assertIn(pinned, bar(lambda t: t + '\nPLANTED = ".github/workflows/sea-lion-cpu' + '.yml"\n'))
        self.assertIn(pinned, bar(lambda t: t + "\nimport publish\n"))
        # negative controls: a string that names no file, and a docstring
        self.assertEqual(bar(lambda t: t + '\nPLANTED = "no_such_file.yml"\n'), [])
        self.assertEqual(bar(lambda t: t + '\ndef planted():\n    "coral-next.yml"\n'), [])
        # a workflow the merge base does not have
        gone = ".github/workflows/coral-main-quick" + ".yml"
        runs = self.select(gone, env=self.root_base(lambda t: t + "x", "README.md"))[0]  # that base holds README.md alone
        self.assertIn(pinned, " ".join(runs))

    def test_ci_script_selects_only_what_reads_it(self):  # not the full list
        # a ci/ suite: no gate tool reads it, and its runners (run_ci_tests.py, py_suites.py, which bar.sh's test lane
        # runs) name it only to run it; the bar runs the edited suite itself
        for f in ("ci/test_premerge_" + "check.py", "ci/test_release_" + "burndown.py"):  # built from parts: unnamed here
            with self.subTest(f=f):
                runs, summary = self.select(f)
                self.assertEqual(runs, [])
                self.assertTrue(summary.startswith("selected: none ("), summary)
        # negative control: a runner bar.sh's test lane runs (run_ci_tests.py) selects test_bar.py by name
        runs = [r.split()[0] for r in self.select("ci/run_ci_" + "tests.py")[0]]
        self.assertIn("coral/tools/test_bar.py", runs)
        # pr_size.py and cap_delta.py (lint.sh gates) import it: what an edit of both selects, their suites and the
        # gates' tests (cap_delta.py's readers: test_bar.py), nothing else
        runs, _ = self.select("ci/generated_" + "refresh.py")
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_cap_delta.py",
                                                        "coral/tools/test_bar.py", "coral/tools/test_pr_size.py"])
        self.assertEqual(runs, self.select("coral/tools/pr_" + "size.py", "coral/tools/cap_" + "delta.py")[0])
        # negative control: bar.sh imports freshness.py (its py-tests step), so test_bar.py is selected
        runs = [r.split()[0] for r in self.select("ci/fresh" + "ness.py")[0]]
        self.assertIn("coral/tools/test_bar.py", runs)
        self.assertNotIn("ci/test_disk_guard.py", runs)

    def test_ci_file_bar_sh_reads_selects_test_bar_by_name_only(self):  # not test_bar.py whole
        # bar.sh reads the table and runs the script, and an edit of bar.sh selects test_bar.py whole; but each bar test
        # runs bar.sh in a repository it builds (FIXTURE_SUITES), so only the tests naming the file read it there, and
        # for a CI script the ControlSelection tests (plan() reads its code here, on the real tree).
        def bar_ids(path: str) -> list[str]:
            runs = [r.split() for r in self.select(path)[0]]
            bar = [r[1:] for r in runs if r[0] == "coral/tools/test_bar.py"]
            self.assertEqual(len(bar), 1, runs)
            return bar[0]

        table = bar_ids("ci/main_verus_" + "costs.tsv")  # built from parts: unnamed here
        self.assertTrue(table, "test_bar.py ran whole for a data file no bar test reads from the real tree")
        self.assertFalse([i for i in table if i.startswith("ControlSelection.")], table)  # data: plan() reads none
        # ci/main_tests_plan.py reads the table, and the heavy-tests fixtures copy that script by name
        self.assertIn("Bar.test_a_test_recorded_over_60_s_is_skipped_by_exact_name", table)
        script = bar_ids("ci/main_tests_" + "plan.py")
        self.assertTrue(script, "test_bar.py ran whole for a CI script")
        self.assertIn("ControlSelection.test_ci_script_selects_only_what_reads_it", script)
        self.assertNotIn("Bar.test_ordinary_pr_runs_only_localized_steps", script)
        # negative control: an edit of bar.sh itself still runs every bar test
        self.assertEqual(bar_ids("coral/tools/bar" + ".sh"), [])

    def test_ci_entry_selects_its_readers_and_the_clean_baseline(self):  # not the full list
        runs, summary = self.select("ci/in-image.sh")
        self.assertNotEqual(runs, self.FULL)
        self.assertTrue(summary.startswith("selected: "), summary)
        suites = [r.split()[0] for r in runs]
        self.assertEqual(suites[0], "coral/tools/test_lint.py")
        # both lint tools on the unchanged tree, inside the edited entry
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0].split()[3:])
        self.assertIn("ci/test_fresh_main_check.py", suites)  # a suite that runs the entry
        self.assertNotIn("coral/tools/test_hygiene.py", suites)
        # negative control: an edit of the image itself still runs every control
        runs, summary = self.select("ci/image.sh")
        self.assertEqual(runs, self.FULL)
        self.assertTrue(summary.startswith("full list (ci/image.sh changed: every control runs inside it"), summary)

    def test_ci_readers_are_code_not_prose(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "ci").mkdir()
            (root / "ws" / "tools").mkdir(parents=True)
            files = {
                "ci/target.py": "X = 1\n",
                "ci/importer.py": "import target  # noqa\n",
                "ci/via_importer.sh": "python3 ci/importer.py\n",
                "ws/tools/inline.sh": "python3 -c 'import sys; sys.path.insert(0, \"ci\"); import target'\n",
                "ws/tools/commented.sh": "# runs ci/target.py\necho ok  # target.py too\n",
                "ws/tools/doc.py": '"""Reads ci/target.py."""\nX = 1\n',
                "ws/tools/prefix.py": 'X = "ci/target.pyc"\nY = "my_target.py"\n',
                "ws/tools/notes.md": "ci/target.py\n",  # prose, not a script
                "ws/tools/test_target.py": 'X = "ci/target.py"\n',  # a suite: matched by _names
            }
            for f, text in files.items():
                (root / f).write_text(text)
            import test_lint
            self.assertEqual(sorted(test_lint._ci_readers("ci/target.py", root, "ws/")),
                             ["ci/importer.py", "ci/via_importer.sh", "ws/tools/inline.sh"])

    def test_a_plan_asked_in_this_process_is_the_programs(self):
        """select() asks plan() in this process, one question after another with a merge base each. The program, started anew, says the same."""
        manifest = self.root_base(lambda t: t + "\n# planted\n")
        for paths, env in ((("coral/Cargo.toml",), manifest), (("coral/tools/cap_delta.py",), None), (("coral/Cargo.toml",), None),
                           (("coral/config/lint-rules/bytes.toml", "ci/run_ci_" + "tests.py"), None)):
            with self.subTest(paths=paths, base=env is not None):
                self.assertEqual(self.select(*paths, env=env), self.select(*paths, env=env, anew=True))

    def test_plain_tool_selects_its_readers(self):  # not the full list
        runs, summary = self.select("coral/tools/cap_delta.py")  # lint.sh runs it; a control imports it
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_cap_delta.py",
                                                        "coral/tools/test_bar.py"])
        lint = set(runs[0].split()[3:])
        self.assertIn("Clean.test_clean_tree_passes_both", lint)
        self.assertTrue(self.tools_dir_readers() <= lint)
        self.assertNotIn("GhostImpl.test_the_real_traits_parse", lint)
        self.assertTrue(summary.startswith("selected: "), summary)
        self.assertGreaterEqual(len(lint), 150)
        self.assertEqual(runs[0].split()[1:3], ["-j", "6"])  # as many workers as the whole suite gets
        runs, _ = self.select("coral/tools/cargo_test_basediff" + ".py")  # no suite or lint.sh names it: the tree,
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py"])  # the pattern readers
        self.assertEqual(set(runs[0].split()[3:]), self.tools_dir_readers() | {"Clean.test_clean_tree_passes_both"})
        self.assertEqual(runs[0].split()[1:3], ["-j", "4"])  # control: a few tests
        runs, _ = self.select("coral/tools/export_release" + ".py")  # lint.sh's scan step runs it: its readers too
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py"])
        self.assertIn("LintShGates.test_shared_code_selects_every_gate", runs[0].split()[3:])

    def test_strata_config_selects_the_tests_running_cargo_strata(self):  # not the full list
        runs, summary = self.select("/".join(("coral", "strata" + ".toml")))  # built from parts: this suite reads none
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_hygiene.py"])
        lint = set(runs[0].split()[3:])
        self.assertIn("Clean.test_clean_tree_passes_both", lint)
        self.assertIn("SplitConfigs.test_layer_defined_in_two_files", lint)  # runs cargo-strata with its own call
        self.assertTrue(any(t.startswith("Layers") for t in lint), lint)  # Tree.strata and only_strata users
        self.assertNotIn("GhostImpl.test_the_real_traits_parse", lint)  # verus-lint only
        self.assertTrue(summary.startswith("selected: "), summary)

    def test_suite_file_selects_that_suite(self):
        self.assertEqual(self.select("ci/test_pre_push_fmt.py")[0], ["ci/test_pre_push_fmt.py"])

    def test_git_hook_edit_selects_its_own_suites_only(self):  # not the full list
        for f in ("ci/hooks/pre-" + "commit", "ci/hooks/size_" + "freeze.py", "ci/hooks/pre-" + "push"):
            with self.subTest(f=f):
                runs, summary = self.select(f)
                self.assertEqual(sorted(r.split()[0] for r in runs),
                                 ["ci/test_hooks_size_freeze.py", "ci/test_pre_push_fmt.py"], summary)
                self.assertFalse(summary.startswith("full list"), summary)

    def test_a_file_no_control_reads_selects_nothing(self):  # a design doc's edit
        # A folder that no test has as a word: "unknown" is a value too, and a test that says it would read as a reader.
        nowhere = "/".join(("coral", "no_such" + "_folder_of_coral", "notes.txt"))
        for paths in (["coral/docs/designs/layered-architecture/20-ci-gates.md"], [nowhere],
                      ["paper/notes.md"]):
            with self.subTest(paths=paths):
                runs, summary = self.select(*paths)
                self.assertEqual(runs, [])
                self.assertTrue(summary.startswith("selected: none"), summary)
                self.assertIn("coral-next gates-lint-controls runs the full list", summary)

    def test_the_lock_of_the_crates_from_outside_selects_what_names_it(self):  # not the full list. Its own two suites are the test lane's (ci/py_suites.py)
        runs, summary = self.select("coral/outside.lock")
        self.assertNotEqual(runs, self.FULL)
        self.assertFalse(summary.startswith("full list"), summary)
        self.assertTrue(any("NeedsSignBlock." in r for r in runs), runs)  # it names the file
        self.assertFalse(any("test_hygiene.py" in r or "test_cap_delta.py" in r for r in runs), runs)

    def test_a_page_about_ci_does_not_run_the_full_list(self):  # not the full list
        runs, summary = self.select("ci/README.md")
        self.assertNotEqual(runs, self.FULL)
        self.assertFalse(summary.startswith("full list"), summary)

    def test_a_root_file_that_nothing_names_still_runs_the_full_list(self):  # negative control: fail closed
        self.assertEqual(self.select("coral/another.lock")[0], self.FULL)

    def test_a_file_no_control_reads_beside_an_attributed_one_keeps_its_selection(self):  # control
        runs, summary = self.select("coral/docs/designs/layered-architecture/20-ci-gates.md",
                                    "coral/tools/lint_tests/test_planted_names.py")
        self.assertNotEqual(runs, self.FULL)
        self.assertTrue(any("PlantedNames.test_every_planted_pub_type_is_reserved_or_intentional" in r for r in runs),
                        runs)

    def test_an_offline_crates_own_file_selects_only_what_names_it(self):  # not the full list
        for p in ("coral/tools/offline/kernel-tree/src/lib.rs", "coral/tools/offline/compile/planted.toml"):
            with self.subTest(path=p):
                runs, summary = self.select(p)
                self.assertNotEqual(runs, self.FULL)
                self.assertFalse(summary.startswith("full list"), summary)

    def test_an_offline_crates_manifest_still_selects_the_manifest_suites(self):  # control
        runs, summary = self.select("coral/tools/offline/kernel-tree/Cargo.toml")
        self.assertTrue(runs, summary)
        self.assertNotEqual(runs, self.FULL)

    def test_a_file_below_a_tools_directory_selects_what_names_it(self):  # not the full list
        # No control or gate tool names either file.
        for p, want in (("coral/tools/hardware/lease-kit/models.tsv", None),
                        ("coral/tools/hardware/lease-kit/pinned-libs.tsv", None)):
            with self.subTest(path=p):
                runs, summary = self.select(p)
                self.assertNotEqual(runs, self.FULL)
                if want is None:
                    self.assertTrue(summary.startswith("selected: none"), summary)
                else:
                    self.assertTrue(any(want in r for r in runs), runs)
        # control: a root configuration beside it still runs the full list
        runs, _ = self.select("coral/tools/hardware/lease-kit/pinned-libs.tsv", "coral/verus-lint.toml")
        self.assertEqual(runs, self.FULL)

    def test_a_suite_that_lint_sh_runs_selects_the_tests_of_its_gates(self):  # not the full list
        # lint.sh's kbuild step runs these suites themselves, and the controls run that step with a stand-in.
        runs, summary = self.select("coral/tools/kbuild/test_" + "cuda_rebuild.py")
        self.assertTrue(summary.startswith("selected: test_lint["), summary)
        self.assertIn("LintGateSelection.test_only_runs_the_named_gate_and_names_the_rest", runs[0])
        self.assertNotIn("Clean.test_clean_tree_passes_both", runs[0])
        # negative control: a script below a tools/ directory that lint.sh runs and that is no suite
        runs, summary = self.select("coral/tools/trace/ceilings_" + "check.py")
        self.assertEqual(runs, self.FULL)
        self.assertIn("code lint.sh runs", summary)

    def test_unattributable_path_selects_the_full_list(self):  # negative control: fail closed
        for paths in (["coral/tools/lint.sh"], ["coral/tools/lint-tools.env"], ["coral/verus-lint.toml"],
                      ["coral/Cargo.toml"], ["coral/Cargo.lock"], ["coral/tools/cli/Cargo.toml"], ["ci/image.sh"],
                      ["coral/tools/lint_controls.sh"], ["coral/tools/control_shards.py"],  # the list's own runner
                      ["coral/config/lint-rules/bytes.toml", "coral/tools/lint.sh"],  # one unattributed path
                      ["coral/config/consumers/41-manifest-image-test.toml", "coral/tools/lint-tools.env"],
                      ["coral/tools/affected.py", "coral/tools/lint.sh"],
                      ["coral/support/collections/src/lib.rs", "coral/verus-lint.toml"],  # an anchor with a config root
                      ["coral/tools/offline/litmus-isa/Cargo.toml", "coral/tools/lint.sh"],  # an offline tool with lint.sh
                      ["coral/tools/cli/src/cost.rs", "coral/tools/lint.sh"],  # a cargo-coral edit with a lint tool
                      ["coral/tests/planted-outside/Cargo.lock", "coral/Cargo.toml"]):
            with self.subTest(paths=paths):
                runs, summary = self.select(*paths)
                self.assertEqual(runs, self.FULL)
                self.assertTrue(summary.startswith(f"full list ({paths[-1]} changed"), summary)
