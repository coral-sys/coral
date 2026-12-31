import re


class ControlSelectionRootManifest:
    PART_OF = "ControlSelection"

    @staticmethod
    def without_line(needle: str):
        return lambda t: t.replace(needle + "\n", "", 1) if needle + "\n" in t else t

    @staticmethod
    def after_line(prefix: str, line: str):
        def edit(t: str) -> str:
            i = t.index("\n", t.index(prefix)) + 1
            return t[:i] + line + "\n" + t[i:]
        return edit

    # A base whose manifest names one crate on a line of its own.
    CONTAINERS_ENTRY = staticmethod(after_line.__func__(
        "[workspace.dependencies]", 'coral-collections = { path = "support/collections", version = "0.1.0" }'))

    def test_scoped_root_manifest_selects_hygiene_and_the_named_crates(self):
        # The live manifest drops a line naming a crate: the tests anchored on that crate, Clean, the dependency-line check.
        runs, summary = self.select(self.ROOT_MANIFEST, env=self.root_base(self.CONTAINERS_ENTRY))
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_hygiene.py",
                                                        "coral/tools/test_feature_check.py", "coral/tools/test_affected.py", "coral/tools/test_contract_items.py"])
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertIn("DocLinks.test_a_link_to_a_proof_fn_is_refused", runs[0])  # anchored on support/collections
        self.assertNotIn("GhostImpl.test_the_real_traits_parse", runs[0])
        self.assertTrue(summary.startswith("selected: test_lint["), summary)
        # The live manifest drops a workspace-crate dependency line (a deleted crate): no crate left to name.
        runs, _ = self.select(self.ROOT_MANIFEST, env=self.root_base(self.after_line(
            "[workspace.dependencies]", 'coral-planted-gone = { path = "spikes/planted-gone", version = "0.1.0" }')))
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_hygiene.py",
                                                        "coral/tools/test_feature_check.py", "coral/tools/test_affected.py", "coral/tools/test_contract_items.py"])
        self.assertNotIn("GhostImpl.test_the_real_traits_parse", runs[0])

    def suites_naming(self, *keys: str) -> list[str]:
        """The list's suites other than test_lint.py with a string literal or import holding one of `keys`."""
        import test_lint  # its _suite_names: what plan() reads a suite (and its split files) to name
        return [s for s in (f.split()[0] for f in self.FULL[1:])
                if any(test_lint._names_key(k, n) for k in keys for n in test_lint._suite_names(self.ROOT / s))]

    def test_offline_tool_crate_in_the_root_manifest_is_scoped(self):  # not the full list
        # An offline tool's crate (tools/offline/) is attributed like any crate, so its dependency line is too.
        runs, summary = self.select(self.ROOT_MANIFEST, env=self.root_base(self.after_line(
            "[workspace.dependencies]", 'coral-offline-kernel-tree = { path = "tools/offline/kernel-tree", version = "0.1.0" }')))
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_hygiene.py",
                                                        "coral/tools/test_feature_check.py", "coral/tools/test_affected.py", "coral/tools/test_contract_items.py"])
        self.assertTrue(summary.startswith("selected: test_lint["), summary)

    def test_profile_edit_selects_what_reads_profiles(self):  # not the full list
        runs, summary = self.select(self.ROOT_MANIFEST, env=self.root_base(
            lambda t: t + "\n[profile.dev.package.coral-planted]\nopt-level = 3\n"))
        # Clean (the manifest still loads), the tests naming a profile, the manifest suites, the suites naming one
        want = ["coral/tools/test_lint.py", *sorted({"coral/tools/test_hygiene.py", "coral/tools/test_feature_check.py",
                                                     "coral/tools/test_affected.py", "coral/tools/test_contract_items.py",
                                                     *self.suites_naming("profile")}, key=self.full_order)]
        self.assertEqual([r.split()[0] for r in runs], want)
        self.assertIn("coral/tools/test_bar.py", want)  # negative control: this suite reads "[profile." below
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertNotIn("GhostImpl.test_the_real_traits_parse", runs[0])
        self.assertNotIn("ci/test_pre_push_fmt.py", want)
        self.assertTrue(summary.startswith("selected: test_lint["), summary)

    def test_a_profile_table_beside_equal_lines_is_a_profile_edit(self):  # not the full list
        # The comment and blank lines below an added table, and a repeated line such as `opt-level = 1` below a renamed
        # one, are unchanged text that now sits in another table.
        new = "\n[profile.dev.package.coral-planted]\nopt-level = 1\n"
        for what, edit in {"added": lambda t: t.replace("\n# Release builds", new + "\n# Release builds", 1),
                           "renamed": lambda t: re.sub(r"(?m)^\[profile\.(dev|test)\.package", "[profile.planted.package", t)
                           }.items():
            with self.subTest(what=what):
                runs, summary = self.select(self.ROOT_MANIFEST, env=self.root_base(edit))
                self.assertTrue(summary.startswith("selected: test_lint["), summary)
                self.assertNotIn("GhostImpl.test_the_real_traits_parse", runs[0])
                bar = next(r for r in runs if r.split()[0] == "coral/tools/test_bar.py")
                self.assertIn("ControlSelection.test_profile_edit_selects_what_reads_profiles", bar)
                self.assertNotIn(" Bar.test_cache", bar)  # only the files that name a profile, not the whole suite

    def test_a_new_member_reruns_no_control_that_only_plants_one(self):  # one added line must not run the whole list
        runs, _ = self.select(self.ROOT_MANIFEST, env=self.root_base(self.without_line('    "tests/plans",')))
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertNotIn("Tiers.test_core_never_depends_on_a_block", runs[0])

    def test_members_glob_runs_test_lint_whole_and_the_member_list_readers(self):  # not the full list
        runs, _ = self.select(self.ROOT_MANIFEST, env=self.root_base(self.after_line("members = [", '    "planted/*",')))
        want = sorted({"coral/tools/test_hygiene.py", "coral/tools/test_feature_check.py", "coral/tools/test_affected.py", "coral/tools/test_contract_items.py",
                       *self.suites_naming("members", "exclude")}, key=self.full_order)
        self.assertEqual(runs, ["coral/tools/test_lint.py -j 6", *want])  # controls plant crates under the globs
        self.assertIn("coral/tools/test_affected.py", want)  # negative control: it reads the member list
        self.assertNotIn("ci/test_pre_push_fmt.py", want)

    def test_a_members_glob_listed_twice_changes_no_member(self):  # which asks for no tool suite
        runs, summary = self.select(self.ROOT_MANIFEST, env=self.root_base(
            self.after_line("members = [", '    "tests/witness/*",')))
        self.assertTrue(summary.startswith("selected: test_lint["), summary)
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertNotIn("coral/tools/test_bar.py", [r.split()[0] for r in runs])

    def test_a_removed_members_glob_is_never_narrowed(self):  # negative control: even over a directory neither side has
        runs, _ = self.select(self.ROOT_MANIFEST, env=self.root_base(self.after_line("members = [", '    "gone/*",')))
        self.assertEqual(runs[0], "coral/tools/test_lint.py -j 6")

    def test_external_dependency_edit_selects_what_names_it(self):  # not the full list
        runs, _ = self.select(self.ROOT_MANIFEST, env=self.root_base(
            lambda t: re.sub(r'(?m)^serde_json = "[^"]+"', 'serde_json = "0.0.1"', t, 1)))
        want = sorted({"coral/tools/test_hygiene.py", "coral/tools/test_feature_check.py", "coral/tools/test_affected.py", "coral/tools/test_contract_items.py",
                       *self.suites_naming("serde_json", "workspace.dependencies")}, key=self.full_order)
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", *want])
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertNotIn("ci/test_pre_push_fmt.py", want)

    def full_order(self, suite: str) -> int:
        return [f.split()[0] for f in self.FULL].index(suite)

    def test_wide_root_manifest_edit_selects_the_full_list(self):  # negative controls: fail closed
        cases = {
            "a crate under tools/": self.without_line('    "tools/cli",'),
            "a lints change": self.after_line("[workspace.lints.rust]", 'planted_lint = "allow"'),
            "a workspace.package change": lambda t: t.replace('edition = "2021"', 'edition = "2024"', 1),
            "a header moving lines": self.after_line("[workspace.dependencies]", "[planted]"),
            "a resolver change": lambda t: t.replace('resolver = "2"', 'resolver = "3"', 1),
            "a profile beside a lints change": lambda t: self.after_line(
                "[workspace.lints.rust]", 'planted_lint = "allow"')(t + "\n[profile.planted]\nopt-level = 1\n"),
        }
        for what, edit in cases.items():
            with self.subTest(what=what):
                runs, summary = self.select(self.ROOT_MANIFEST, env=self.root_base(edit))
                self.assertEqual(runs, self.FULL)
                self.assertTrue(summary.startswith("full list (coral/Cargo.toml changed"), summary)
        # a scoped root edit beside an unattributable path still runs the full list
        runs, _ = self.select(self.ROOT_MANIFEST, "coral/tools/lint.sh",
                              env=self.root_base(self.CONTAINERS_ENTRY))
        self.assertEqual(runs, self.FULL)
