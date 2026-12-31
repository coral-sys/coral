import shutil
import subprocess

from bar_harness import HERE

# A real diff as `git diff --name-status --relative=coral` prints it: it deletes gfx90a/src/fused_moe.py, which
# specs and manifests still name, so coral-main-quick's kbuild test_cuda_rebuild fails with FileNotFoundError.
DELETED_KERNEL_SOURCE_DIFF = """
M	engines/clean/serve/src/grid_expr_tests.rs
M	std/kernels/gfx90a/src/parts.rs
D	std/kernels/gfx90a/src/parts/moe.rs
M	std/kernels/mi210/kernels/gfx90a/README.md
M	std/kernels/mi210/kernels/gfx90a/decl/contracts.txt
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_align_c256_e256_k8_m128.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_align_c256_e256_k8_m16.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_align_c256_e256_k8_m32.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_align_c256_e256_k8_m64.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_down_bf16_c256_h2048_i256_k8_m128_n128_k64.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_down_bf16_c256_h2048_i256_k8_m16_n64_k128.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_down_bf16_c256_h2048_i256_k8_m16_n64_k128_naive.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_down_bf16_c256_h2048_i256_k8_m32_n128_k64.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_down_bf16_c256_h2048_i256_k8_m32_n64_k128.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_down_bf16_c256_h2048_i256_k8_m64_n128_k128.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_silu_bf16_c256_i256_k8_e256.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_sum_reference_bf16_c256_h2048_k8_e256.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_up_bf16_c256_h2048_i256_k8_m128_n128_k64.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_up_bf16_c256_h2048_i256_k8_m16_n64_k128.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_up_bf16_c256_h2048_i256_k8_m16_n64_k128_naive.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_up_bf16_c256_h2048_i256_k8_m32_n128_k64.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_up_bf16_c256_h2048_i256_k8_m32_n64_k128.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/fmoe_up_bf16_c256_h2048_i256_k8_m64_n128_k128.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/moe_slots.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/vllm_moe_align_e257_i32.manifest
D	std/kernels/mi210/kernels/gfx90a/manifests/vllm_moe_sort_e257_i32.manifest
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_align_c256_e256_k8_m128.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_align_c256_e256_k8_m16.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_align_c256_e256_k8_m32.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_align_c256_e256_k8_m64.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_down_bf16_c256_h2048_i256_k8_m128_n128_k64.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_down_bf16_c256_h2048_i256_k8_m16_n64_k128.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_down_bf16_c256_h2048_i256_k8_m16_n64_k128_naive.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_down_bf16_c256_h2048_i256_k8_m32_n128_k64.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_down_bf16_c256_h2048_i256_k8_m32_n64_k128.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_down_bf16_c256_h2048_i256_k8_m64_n128_k128.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_silu_bf16_c256_i256_k8_e256.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_sum_reference_bf16_c256_h2048_k8_e256.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_up_bf16_c256_h2048_i256_k8_m128_n128_k64.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_up_bf16_c256_h2048_i256_k8_m16_n64_k128.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_up_bf16_c256_h2048_i256_k8_m16_n64_k128_naive.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_up_bf16_c256_h2048_i256_k8_m32_n128_k64.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_up_bf16_c256_h2048_i256_k8_m32_n64_k128.json
D	std/kernels/mi210/kernels/gfx90a/specs/fmoe_up_bf16_c256_h2048_i256_k8_m64_n128_k128.json
D	std/kernels/mi210/kernels/gfx90a/specs/moe_slots.json
D	std/kernels/mi210/kernels/gfx90a/specs/vllm_moe_align_e257_i32.json
D	std/kernels/mi210/kernels/gfx90a/specs/vllm_moe_sort_e257_i32.json
D	std/kernels/mi210/kernels/gfx90a/src/fused_moe.py
D	std/kernels/mi210/kernels/gfx90a/src/fused_moe_reference.py
D	std/kernels/mi210/kernels/gfx90a/src/moe_slots.hip
D	std/kernels/mi210/kernels/gfx90a/src/vllm_moe_align.hip
M	tests/verify/kernel-contracts/src/gfx90a/parts.layouts.txt
M	tests/verify/kernel-contracts/src/gfx90a/parts_docs.rs
"""

# The files that a real diff deleted, with engines/clean/lower/src/mla.rs, where manual controls of .verus-mutants.toml
# were anchored (coral-main-tests lint-controls, test_every_manual_mutant_finds_its_anchor_once).
DELETED_ANCHOR_FILES = """
engines/clean/boot-tests/src/colview_census_tests.rs
engines/clean/boot-tests/src/matrix_tests/weight_slice.rs
engines/clean/boot-tests/src/optional_null_tests.rs
engines/clean/lower-tests/src/mla/flash_tests.rs
engines/clean/lower-tests/src/mla_fa3_tests.rs
engines/clean/lower-tests/src/mla_prompt_tests.rs
engines/clean/lower-tests/src/mla_tests.rs
engines/clean/lower/src/mla.rs
engines/clean/lower/src/mla/fa3.rs
engines/clean/lower/src/mla/flash.rs
engines/clean/lower/src/mla/prompt.rs
tests/hardware/bench/engagement/fixtures/cuda-ds-tp1-pass.expect
tests/hardware/bench/engagement/fixtures/cuda-ds-tp1-pass.log
"""

# A real diff: tests/premise-checker/tests/recorder.rs reads with-server.sh with include_str!, which affected.py
# refuses for the whole tree. Unless the bar asks, main's plan jobs end there and no crate is checked.
SHELL_FILE_READ_BY_A_TEST_DIFF = """
M	tests/fake-driver/README.md
M	tests/fake-driver/tests/recorded_replays.rs
M	tests/fake-driver/tests/support/two_gpus/run.rs
M	tests/premise-checker/Cargo.toml
M	tests/premise-checker/README.md
M	tests/premise-checker/src/judge.rs
M	tests/premise-checker/src/mirrors.rs
M	tests/premise-checker/src/recording.rs
M	tests/premise-checker/tests/recorder.rs
M	tests/premise-checker/tests/support/recorder.rs
"""


class BarLintScope:
    """bar.sh's scoped lint gates (its "Scoped lint gates"): kbuild joins the lint lane's lint.sh run when the diff
    touches kernel sources, specs, manifests or scripts, deletes or moves a file under std/kernels/, or edits
    tools/kbuild/; sites and complete for every diff that is not documents alone. The real escapes replay their merged diff."""
    PART_OF = "Bar"

    def gates(self) -> list[str]:
        lint = [ln for ln in self.args("lint.sh").splitlines() if " --only " in ln]
        self.assertEqual(len(lint), 1, lint)
        return lint[0].split(" --only ", 1)[1].split()[0].split(",")

    def scoped(self) -> list[str]:
        """The gates of the last run beside those that every bar runs."""
        return self.gates()[len(self.LINT_GATES.split(",")):]

    def replay(self, name_status: str) -> None:
        """Commit every path of `name_status` (status TAB path), then a head that deletes the D paths and edits the
        others: the PR's diff as bar.sh's git diff sees it."""
        rows = [ln.split("\t") for ln in name_status.strip().splitlines()]
        for _, rel in rows:
            p = self.ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("base\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "base"], check=True)
        for st, rel in rows:
            if st == "D":
                (self.ws / rel).unlink()
            else:
                (self.ws / rel).write_text("head\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "head"], check=True)

    def test_an_ordinary_pr_runs_sites_and_complete_of_the_scoped_gates(self):
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.gates(), [*self.LINT_GATES.split(","), "sites", "complete"])
        self.assertRegex(out, r"scoped lint gates this diff can break: sites \([^()]*\), complete \([^()]*\)(?!,)")

    def test_a_markdown_or_skill_lint_edit_runs_the_skill_lints(self):
        for rel in ("../.claude/skills/a/SKILL.md", "docs/planted.md", "../tools/skill_lint.py"):  # a skill may require it
            with self.subTest(rel):
                self.commit(rel, "edit\n")
                rc, out = self.bar()
                self.assertIn("skills", self.scoped(), out)
                (self.stub / "lint.sh.args").unlink()
        self.commit("alpha/src/lib.rs", "// edit\n")  # control: no Markdown file, no skill lint
        self.bar()
        self.assertNotIn("skills", self.gates())

    def test_a_consumer_row_or_cost_table_edit_runs_the_completeness_gate(self):  # a refreshed table can make a listed test heavy
        for rel in ("../ci/main_test_costs.tsv", "../ci/bar_test_costs.tsv", "config/consumers/44-kernel-files.toml"):
            with self.subTest(rel):
                self.commit(rel, "# edit\n")
                rc, out = self.bar()
                self.assertIn("complete", self.scoped(), out)
                (self.stub / "lint.sh.args").unlink()

    def test_a_test_that_reads_a_shell_file_runs_the_completeness_gate(self):  # else main's plans check no crate
        self.replay(SHELL_FILE_READ_BY_A_TEST_DIFF)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.scoped(), ["sites", "skills", "complete"], out)
        self.assertIn("complete (coral/tests/fake-driver/tests/recorded_replays.rs)", out)

    def test_a_deleted_kernel_source_that_specs_name_runs_kbuild(self):
        self.replay(DELETED_KERNEL_SOURCE_DIFF)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("kbuild", self.gates())
        self.assertIn("sites", self.gates())
        self.assertIn("scoped lint gates this diff can break: kbuild (std/kernels/", out)

    def test_a_deleted_file_that_manual_controls_name_runs_sites_not_kbuild(self):
        self.replay("".join(f"D\t{p}\n" for p in DELETED_ANCHOR_FILES.split()))
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("sites", self.gates())
        self.assertNotIn("kbuild", self.gates())
        self.assertIn("sites (coral/engines/clean/boot-tests/src/colview_census_tests.rs)", out)

    def test_each_kernel_input_runs_kbuild(self):
        for rel in ("std/kernels/h100/kernels/sm90-qwen/specs/a.json",
                    "std/kernels/h100/kernels/sm90-qwen/manifests/a.manifest",
                    "std/kernels/mi210/kernels/gfx90a/src/a.hip", "std/kernels/mi210/kernels/gfx90a/scripts/a.sh",
                    "tools/kbuild/cuda_rebuild.py"):
            with self.subTest(rel=rel):
                self.setUp()
                self.commit(rel, "x\n", f"edit {rel}")
                rc, out = self.bar()
                self.assertEqual(rc, 0, out)
                self.assertEqual(self.scoped(), ["kbuild", "sites", "complete"], out)

    def test_a_kernel_doc_or_a_controls_list_edit(self):  # controls: no kbuild for a doc; sites for the lists
        for rel, want in (("std/kernels/mi210/kernels/gfx90a/README.md", ["skills"]), (".verus-mutants.toml", ["sites", "complete"]),
                          ("config/planted-faults/a.toml", ["sites", "complete"])):
            with self.subTest(rel=rel):
                self.setUp()
                self.commit(rel, "x\n", f"edit {rel}")
                rc, out = self.bar()
                self.assertEqual(rc, 0, out)
                self.assertEqual(self.scoped(), want, out)

    PLANTED = '#[cfg(all(feature = "mutant", coral_mut = "mut-walk"))]\nfn walk() {}\n'

    def planted_source(self, first: str, msg: str) -> None:
        """A commit whose planted.rs has `first` far from the end of a large file, where `git diff | grep -q` misses it."""
        path = self.ws / "alpha/src/planted.rs"
        path.write_text(first + "".join(f"// line {i}\n" for i in range(60000)))
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", msg], check=True)

    def assert_sites_run(self, base: str) -> None:
        rc, out = self.bar(base=base)
        self.assertEqual(rc, 0, out)
        self.assertIn("sites", self.gates(), out)
        self.assertIn("sites (coral/alpha/src/planted.rs)", out)

    def test_a_source_adding_a_control_runs_sites(self):  # two controls with no expect entry would turn main red
        self.planted_source(self.PLANTED, "plant a control")
        self.assert_sites_run("HEAD~1")

    def test_a_source_removing_a_controls_cfg_runs_sites(self):  # its file then names nothing
        self.planted_source(self.PLANTED, "plant a control")
        self.planted_source("fn walk() {}\n", "drop its cfg line")
        self.assert_sites_run("HEAD~1")

    def test_a_split_that_keeps_the_old_file_runs_sites(self):  # two lemmas a list names, moved; no file deleted, no list edited
        self.commit("alpha/src/loop_proof.rs", "fn stays() {}\nfn lemma_moved() {}\n", "both in one file")
        (self.ws / "alpha/src/loop_end.rs").write_text("fn lemma_moved() {}\n")
        (self.ws / "alpha/src/loop_proof.rs").write_text("mod loop_end;\nfn stays() {}\n")
        self.commit("alpha/src/loop_end.rs", "", "move one")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.scoped(), ["sites", "complete"], out)

    def test_documents_alone_run_neither_sites_nor_complete(self):  # negative control: with one other file beside them they do
        for beside, want in ((False, ["skills"]), (True, ["sites", "skills", "complete"])):
            with self.subTest(beside=beside):
                self.setUp()
                if beside:
                    (self.ws / "alpha/notes.txt").write_text("x\n")
                self.commit("alpha/README.md", "x\n", "a document")
                rc, out = self.bar()
                self.assertEqual(rc, 0, out)
                self.assertEqual(self.scoped(), want, out)

    def test_a_move_out_of_std_kernels_runs_kbuild_and_sites(self):
        self.commit("std/kernels/x/kernels/y/decl/a.txt", "x\n", "add")
        subprocess.run(self.git + ["mv", "coral/std/kernels/x/kernels/y/decl/a.txt", "coral/a.txt"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "move"], check=True)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.scoped(), ["kbuild", "sites", "complete"], out)

    def test_a_tools_script_edit_runs_the_rust_in_python_gate(self):  # a tools script that names `.rs` turns main red
        rc, out = self.bar()  # the fixture's head edits two crates, no tools script
        self.assertEqual(rc, 0, out)
        self.assertNotIn("rust-in-python", self.row(out, "lint"))
        self.setUp()
        self.commit("tools/hygiene.py", 'KINDS = {".json": "json"}\n', "a tools script edit that names no Rust source")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("rust-in-python", self.row(out, "lint"))
        self.setUp()
        self.commit("tools/hygiene.py", 'KINDS = {".rs": "rs"}\n', "a tools script that names Rust source")
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED: rust-in-python", self.row(out, "lint"))

    def test_a_red_part_is_said_while_the_others_run_on(self):  # else the word of a red test of 2 s comes behind many minutes of other suites
        self.commit("tools/hygiene.py", 'KINDS = {".rs": "rs"}\n', "a tools script that names Rust source")
        rc, out = self.bar(STUB_LINT_SLEEP="3")
        self.assertEqual(rc, 1, out)
        said = [ln for ln in out.splitlines() if ln.startswith("RED-NOW: ")]
        self.assertEqual(len(said), 1, out)
        self.assertRegex(said[0], r"^RED-NOW: lint: rust-in-python \(\d+ s\): .*test_no_rust_in_python")
        self.assertLess(out.index("RED-NOW: "), out.index("== lane lint: ended"))
        self.assertIn("lint-gates 3 s", self.row(out, "lint"))  # it ran to its end
        self.setUp()
        self.assertNotIn("RED-NOW", self.bar()[1])

    def test_a_gate_that_ends_red_is_told_before_anybody_has_judged_it(self):  # the run on the merge base and the other gates took 70 to 130 s more
        shutil.copy(HERE / "lint_basediff.py", self.ws / "tools/lint_basediff.py")
        shutil.copy(HERE / "main_red.py", self.ws / "tools/main_red.py")
        self.commit("alpha/src/lib.rs", "// edit\n")
        found = "error[x]: alpha/src/lib.rs:1: planted\\n   step hygiene: rc=1 in 1 s\\n"
        rc, out = self.bar(STUB_LINT_SLEEP="3", STUB_LINT_SEEN=found)
        said = "SEEN-NOW: lint: hygiene: in files that you change: error[x]: alpha/src/lib.rs:1: planted; not judged yet: whether main has it too is still asked"
        self.assertEqual((rc, out.count("SEEN-NOW"), f"\n{said}\n" in out), (0, 1, True), out)  # it judges nothing: the gates ended green, as with main's own finding
        self.assertLess(out.index("SEEN-NOW: "), out.index("== lane lint: ended"))
        self.assertNotIn("RED-NOW", out)
        self.assertNotIn("SEEN-NOW", self.bar()[1])  # control
        for end, times in ((found.replace("in 1 s", "in 9 s"), 1), (found.replace("planted", "another"), 2)):  # told early by the gate itself, and at its end again: once, unless it says more
            out = self.bar(STUB_LINT_SLEEP="3", STUB_LINT_SEEN=found, STUB_LINT_SEEN_END=end)[1]
            self.assertEqual(out.count("SEEN-NOW: lint: hygiene: "), times, out)

    def test_a_red_test_of_the_tool_suites_is_told_when_it_fails(self):  # its name came when the last suite had ended, 74 to 199 s after the first had begun
        def suites(first: str, rest: str, rc: int) -> tuple[int, str]:
            """The check of a request whose tool suites print `first`, one part of them `rest`, two seconds later their last line, and end with `rc`."""
            self.setUp()
            (self.ws / "tools/lint_controls.sh").write_text(f"[ -z \"$LINT_CONTROLS_LIVE\" ] || mkdir -p \"$LINT_CONTROLS_LIVE\"\ncat <<'E'\n{first}\nE\ncat > \"$LINT_CONTROLS_LIVE/part3.log\" <<'E'\n{rest}\nE\nsleep 2\n"
                                                            f"echo selected: test_lint > \"$4\"\ncat \"$LINT_CONTROLS_LIVE\"/part3.log\nrm -r \"$LINT_CONTROLS_LIVE\"\nexit {rc}\n")
            subprocess.run([*self.git, "add", "-A"], check=True)
            subprocess.run([*self.git, "commit", "-qm", "stand-ins"], check=True)
            self.commit("tools/planted.py", "# edit\n")
            return self.bar(base="HEAD~2")
        rc, out = suites("Lint.test_a [case 2] ... FAIL (0.8 s)\nLint.test_c ... CUT (60.0 s)\nLint.test_d ... ok (0.1 s)", "test_b (bar_tests.Bar.test_b)\nWhat it holds. ... a word of its own\nFAIL\ntest_e (bar_tests.Bar.test_e) ... ok", 1)
        said = [ln for ln in out.splitlines() if ln.startswith("SEEN-NOW: lint: tool-suites: ")]
        self.assertEqual(sorted(w for ln in said for w in ln.removeprefix("SEEN-NOW: lint: tool-suites: red tests: ").split(";")[0].split()), ["Bar.test_b", "Lint.test_a"], out)  # each once, though the part is read twice
        self.assertLess(out.index("SEEN-NOW: "), out.index("RED-NOW: lint: tool-suites ("))
        self.assertEqual(rc, 1)
        rc, out = suites("Lint.test_a ... FAIL (0.8 s)", "", 0)
        self.assertEqual((rc, out.count("SEEN-NOW: ")), (0, 1), out)  # it judges nothing
        self.assertNotIn("SEEN-NOW", suites("Lint.test_a ... ok (0.8 s)", "a line that says FAIL: and no test", 0)[1])  # control

    def test_what_the_requests_text_lacks_is_said_at_once_and_judges_nothing(self):  # a check of 135 s was red for one line that nobody had written
        for tool, says in (("print('driver-runs: no `driver-run:` line || sites: x', end='')", True), ("", False), ("print('half'); raise ValueError('planted')", False)):
            with self.subTest(tool=tool):
                self.setUp()
                (self.ws / "tools/text_lines.py").write_text(tool + "\n")
                self.commit("alpha/src/lib.rs", "// edit\n")
                rc, out = self.bar(STUB_LINT_SLEEP="3")
                self.assertEqual((rc, "\nTEXT-NOW: the request's text lacks: driver-runs: no `driver-run:` line || sites: x\n" in out, "TEXT-NOW" in out), (0, says, says), out)
                if says:
                    self.assertLess(out.index("TEXT-NOW: "), out.index("== lane lint: ended"))

    def probes_stub(self, rc: int) -> None:
        """A commit adding a stub ci/vacuity_verdict.py that records its arguments and exits `rc`, outside the diff."""
        repo = self.ws.parent
        (repo / "ci" / "vacuity_verdict.py").write_text(
            "import os, pathlib, sys\n"
            "open(pathlib.Path(os.environ['STUB_DIR']) / 'probes_plan.args', 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
            f"raise SystemExit({rc})\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "probes plan stub"], check=True)

    def test_a_rust_edit_runs_the_probes_plan_and_its_failure_fails_the_bar(self):
        for want in (0, 1):
            with self.subTest(rc=want):
                self.setUp()
                self.probes_stub(want)
                self.commit("engines/x/src/lib.rs", "pub fn planted() {}\n", "a Rust edit")
                rc, out = self.bar()
                self.assertEqual(rc, want, out)
                self.assertRegex(self.args("probes_plan"), r"^preview --base [0-9a-f]{40}")
                self.assertIn("FAILED: probes-plan" if want else "probes-plan", self.row(out, "lint"))

    def test_a_change_without_rust_runs_no_probes_plan(self):  # control
        self.probes_stub(1)
        self.commit("engines/x/src/notes.txt", "rows 3\n", "a text file")
        rc, out = self.bar()
        self.assertEqual((rc, self.args("probes_plan")), (0, ""), out)

    # The golden registry's table test (bar.sh lint part golden-table). Here a stub of ci/test_golden_guard.py with the
    # real rule's core: every committed non-Rust, non-Markdown file under coral/ that names a bless variable has its
    # variable in ci/golden_tests.tsv. The bless convention's names are spelled in pieces so this file names none.
    BLESS = "CORAL_" + "BLESS_"
    TABLE_STUB = (
        "import collections, os, pathlib, re, subprocess, sys\n"
        "root = pathlib.Path(__file__).resolve().parent.parent\n"
        "open(pathlib.Path(os.environ['STUB_DIR']) / 'golden_table.args', 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "git = lambda *a: subprocess.run(['git', '-C', str(root), *a], capture_output=True, text=True).stdout\n"
        "rx = re.compile('CORAL_' + 'BLESS_[A-Z0-9_]+')\n"
        "def errors(rev):\n"
        "    rows = git('show', rev + ':ci/golden_tests.tsv')\n"
        "    return collections.Counter(f'{f}: {v} has no row' for f in git('ls-tree', '-r', '--name-only', rev, 'coral').split()\n"
        "        if not f.endswith(('.rs', '.md')) for v in rx.findall(git('show', f'{rev}:{f}')) if v not in rows)\n"
        "head = errors('HEAD')\n"
        "base = errors(sys.argv[2]) if sys.argv[1:2] == ['--new-since'] else collections.Counter()\n"
        "new = sorted((head - base).elements())\n"
        "print('\\n'.join(\"main's: \" + e for e in sorted((head & base).elements())))\n"
        "print('\\n'.join('NEW: ' + e for e in new) or 'table ok')\n"
        "raise SystemExit(1 if new else 0)\n")

    def table_fixture(self, row: bool) -> None:
        """A commit adding the stub table test and the registry (with or without the census's row), outside the diff."""
        repo = self.ws.parent
        (repo / "ci" / "test_golden_guard.py").write_text(self.TABLE_STUB)
        (repo / "ci" / "golden_tests.tsv").write_text(
            f"coral-x\tlib\tcensus\tsrc/census.txt\t{self.BLESS}X_CENSUS:src/census.txt\n" if row else "# no rows\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "registry"], check=True)

    def test_a_census_added_without_its_row_fails_the_golden_table(self):  # a census and its variable with no row
        census = "# Regenerated, " + f"never edited: {self.BLESS}X_CENSUS=1 cargo test -p coral-x\nrows 3\n"
        self.table_fixture(row=False)
        self.commit("engines/x/src/census.txt", census, "a census and its bless variable, no registry row")
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED: golden-table", self.row(out, "lint"))
        self.assertIn("X_CENSUS has no row", out)
        self.setUp()  # the same diff with its row in the registry passes, and the table test still runs
        self.table_fixture(row=True)
        self.commit("engines/x/src/census.txt", census, "a census and its bless variable, with its row")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("golden-table", self.row(out, "lint"))
        self.assertIn("--new-since", self.args("golden_table"))

    def test_an_ordinary_pr_runs_no_golden_table(self):  # control: the table test stays off a diff naming no variable
        self.table_fixture(row=False)
        self.commit("engines/x/src/notes.txt", "rows 3\n", "a text file naming no bless variable")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("golden-table", self.row(out, "lint"))
        self.assertEqual(self.args("golden_table"), "")

    def test_a_gap_main_already_has_never_fails_an_unrelated_pr(self):  # else one row missing on main fails every bar
        gap = "# Regenerated, " + f"never edited: {self.BLESS}OLD_CENSUS=1 cargo test -p coral-x\nrows 1\n"
        self.table_fixture(row=True)
        self.commit("engines/x/src/old_census.txt", gap, "main: a census with no row (the gap is main's)")
        census = "# Regenerated, " + f"never edited: {self.BLESS}X_CENSUS=1 cargo test -p coral-x\nrows 3\n"
        self.commit("engines/x/src/census.txt", census, "an unrelated PR: a census with its row")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("golden-table", self.row(out, "lint"))
        self.assertIn("--new-since", self.args("golden_table"))
        self.assertIn("main's: coral/engines/x/src/old_census.txt", out)
