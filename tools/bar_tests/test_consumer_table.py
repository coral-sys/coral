import tempfile
import unittest
from pathlib import Path

from bar_harness import HERE, affected


class ConsumerTable(unittest.TestCase):
    """The repository's config/consumers/: its [consumers] rows select what they claim. Its [derived] rows are computed
    from the tree, and its whole-tree checks (stale crate, stale glob) run on every affected.py run; test_affected.py's
    Derived has their controls."""

    ROWS = affected.parse_consumer_files([(f.name, f.read_text()) for f in sorted((HERE.parent / "config/consumers").glob("*.toml"))])

    def test_unrelated_edit_selects_neither(self):  # negative control
        got = affected.consumer_tests(self.ROWS, ["coral/core/runtime/device/src/stream/mod.rs",
                                                  "coral/core/spec/src/lib.rs"])
        self.assertEqual(got, {})

    def test_glob_over_a_moved_directory_is_named(self):  # negative control: a fully moved directory
        files = ["coral/core/runtime/device/src/kernels/family.rs", "coral/std/kernels/cpu/src/lib.rs"]
        self.assertEqual(affected.stale_globs(self.ROWS, files),
                         [g for g, _ in self.ROWS if not g.startswith("coral/std/kernels/cpu/")])

    def test_reader_refuses_other_forms(self):  # negative control: a skipped line would drop a consumer silently
        for text in ('[consumers]\npaths = "x"\n', '[consumers]\n"x" = "crate"\n', '[other]\n"x" = ["c"]\n',
                     '[consumers]\n"x" = []\n'):
            with self.subTest(text=text), self.assertRaises(SystemExit):
                affected.parse_consumers(text)

    def test_a_device_initialization_picks_the_test_of_the_root_that_opens_by_it(self):
        # an edit of the first of these files can break the root's test, which no edited crate runs
        rows = affected._consumer_table()["[premerge]"]
        roots = lambda f: {i for i in affected.premerge_tests(rows, [f], set(), set()) if i.split("/")[0].startswith("coral-shared-")}
        self.assertEqual(roots("coral/std/devices/h100/src/pins.rs"), {"coral-shared-h100/*=*"})
        self.assertEqual(roots("coral/std/devices/mi210/src/lib.rs"), {"coral-shared-mi210/*=*"})
        self.assertEqual(roots("coral/tests/block-diffusion-plugins/src/lib.rs"), set())  # negative control

    def test_a_row_may_name_a_test_inside_an_examples_module(self):
        # the tests of a program can stand in a module of an example that a test file takes in: a name without that module finds none
        item = "a-tool/program=catalog::receipt::tests::a_dry_run_passes"
        crate = self.table_dir({"Cargo.toml": '[package]\nname = "a-tool"\n', "tests/program.rs": '#[path = "../examples/program.rs"]\nmod catalog;\n',
                                "examples/program.rs": '#[path = "program/receipt.rs"]\nmod receipt;\n',
                                "examples/program/receipt.rs": "#[cfg(test)]\nmod tests {\n    #[test]\n    fn a_dry_run_passes() {}\n}\n"})
        dirs, crates = {"a-tool": crate}, {"a-tool": {"dir": crate}}
        self.assertEqual(affected.premerge_item_errors([("", [item])], dirs, crates), [])
        gone = affected.premerge_item_errors([("", [item.replace("catalog::receipt", "receipt")])], dirs, crates)
        self.assertRegex(" ".join(gone), "has no #.test. fn receipt::tests")  # negative control: the name without the example's module

    def test_an_edit_of_a_kernel_crate_picks_the_test_of_its_launch_digests(self):
        # an edit of the H100's kernel crate alone can break the test in another crate that reads its list
        rows = affected._consumer_table()["[premerge]"]
        item = "coral-contract-scaffold=launch_table::tests::every_row_of_both_lists_is_the_openings_digest"
        picked = lambda f: item in affected.premerge_tests(rows, [f], set(), set())
        for f in ("h100/src/launch_digests.rs", "mi210/src/binaries/code.rs", "h100/kernels/attention/manifests/x.manifest"):
            self.assertTrue(picked(f"coral/std/kernels/{f}"), f)
        self.assertFalse(picked("coral/runtime/execution/src/lib.rs"))  # negative control
        crate = {"dir": HERE / "contract-scaffold"}
        self.assertEqual(affected.premerge_item_errors([("", [item])], {"coral-contract-scaffold": crate["dir"]}, {"coral-contract-scaffold": crate}), [])

    def table_dir(self, files: dict[str, str]) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        tools = Path(td.name)
        for name, text in files.items():
            (tools / name).parent.mkdir(parents=True, exist_ok=True)
            (tools / name).write_text(text)
        return tools

    def table(self, tools: Path, main_files=lambda d: None):
        return affected._consumer_table(tools / "config/consumers", tools / "consumers.toml", from_main=lambda p: None,
                                        main_files=main_files)

    def read(self, tools: Path):
        return self.table(tools)["[consumers]"]

    def test_directory_files_are_read_in_name_order(self):
        tools = self.table_dir({"config/consumers/20-b.toml": '[consumers]\n"coral/b/**" = ["cb"]\n',
                                "config/consumers/10-a.toml": '[consumers]\n# why\n"coral/a/**" = ["ca", "cc"]\n',
                                "config/consumers/README.md": "not a table\n"})
        self.assertEqual(self.read(tools), [("coral/a/**", ["ca", "cc"]), ("coral/b/**", ["cb"])])

    def test_rows_in_the_retired_single_file_are_refused(self):  # negative control: the leftover monolith
        tools = self.table_dir({"config/consumers/10-a.toml": '[consumers]\n"coral/a/**" = ["ca"]\n',
                                "consumers.toml": '[consumers]\n"coral/new/**" = ["cn"]\n'})
        with self.assertRaises(SystemExit) as e:
            self.read(tools)
        self.assertIn("tools/consumers.toml is retired", str(e.exception))

    def test_an_empty_directory_and_a_bad_file_fail_closed(self):  # negative controls
        tools = self.table_dir({"config/consumers/README.md": "x\n"})
        with self.assertRaises(SystemExit):
            self.read(tools)
        tools = self.table_dir({"config/consumers/10-a.toml": '[consumers]\npaths = "x"\n'})
        with self.assertRaises(SystemExit) as e:
            self.read(tools)
        self.assertIn("config/consumers/10-a.toml:2", str(e.exception))

    def test_a_tree_before_the_directory_reads_its_single_file(self):  # older pull request trees
        tools = self.table_dir({"consumers.toml": '[consumers]\n"coral/a/**" = ["ca"]\n'})
        self.assertEqual(self.read(tools), [("coral/a/**", ["ca"])])

    def test_derived_sections_are_joined_across_files(self):
        tools = self.table_dir({"config/consumers/00-skip.toml": '[derived_skip]\n"layers" = ["cl"]\n',
                                "config/consumers/10-a.toml": '[consumers]\n"coral/a/**" = ["ca"]\n'
                                                         '[derived]\n"coral/a/**" = ["a::"]\n',
                                "config/consumers/20-b.toml": '[derived]\n"coral/b/**" = ["b::"]\n'})
        got = self.table(tools)
        self.assertEqual(got["[consumers]"], [("coral/a/**", ["ca"])])
        self.assertEqual(got["[derived]"], [("coral/a/**", ["a::"]), ("coral/b/**", ["b::"])])
        self.assertEqual(got["[derived_skip]"], [("layers", ["cl"])])
        self.assertFalse(affected.CONSUMERS_FROM_MAIN)

    def test_main_fallback_is_marked_so_nothing_is_derived_from_this_tree(self):  # main's table describes main's tree
        self.addCleanup(setattr, affected, "CONSUMERS_FROM_MAIN", False)
        tools = self.table_dir({})
        got = self.table(tools, main_files=lambda d: [("10-a.toml", '[derived]\n"coral/a/**" = ["a::"]\n')])
        self.assertEqual(got["[derived]"], [("coral/a/**", ["a::"])])
        self.assertTrue(affected.CONSUMERS_FROM_MAIN)
