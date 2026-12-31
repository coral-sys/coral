import os
import shutil
import subprocess

from bar_harness import HERE


class BarNotRun:  # bar.sh header, "No answer is no pass"
    PART_OF = "Bar"

    # A second check of the same head asks the tests alone that a limit cut in the first, and only their `ok` is a pass.

    ASKED = "a::fast: test\na::slow: test\nb::slow: test\n"

    def again(self, items: str, gate: str = "", other_head: bool = False, **env: str):
        """The check of a head whose first check named `items` as not run; the base has all of these tests but added::late."""
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        for f in ("joined_files.py", "bar_verdict.py"):
            shutil.copy(HERE.parent.parent / "ci" / f, ci / f)
        (ci / "bar_gate_tests.tsv").write_text(f"gamma\tgamma\t{gate}\twhy\n" if gate else "")
        self.commit("gamma/src/lib.rs", "mod a {\n    fn fast() {}\n    fn slow() {}\n}\nmod b {}\n", "main")
        git = lambda *a: subprocess.run([*self.git, *a], capture_output=True, text=True, check=True).stdout.strip()
        main = git("rev-parse", "HEAD")
        self.commit("gamma/src/lib.rs", "// mine\n")
        green = git("rev-parse", "HEAD")
        if other_head:
            self.commit("gamma/src/lib.rs", "// more\n")
        self.name_targets()
        return self.bar(base=main, **{"BAR_ALL_TESTS": "", "CORAL_PR_GREEN": green, "CORAL_PR_NOT_RUN": items, "STUB_TEST_LIST": self.ASKED, "STUB_TEST_BY_NAME": "1", **env})

    def test_the_named_tests_run_and_no_other_and_the_check_passes(self):
        rc, out = self.again("gamma=a::slow+gamma=b::slow")
        self.assertEqual((rc, self.ran_binaries()), (0, ["gamma/gamma --exact a::slow b::slow"]), out)
        self.assertIn("ASKED AGAIN: 2 tests that an earlier check of this head did not end: 2 passed;", self.row(out, "test"))
        self.assertIn("RESULT: PASS", out)
        self.assertNotIn("NOT RUN: ", out)
        self.assertIn("== select: this very head has NOT passed: nothing was red in its last check, but a limit cut 2 tests", out)
        self.assertNotIn("which passed", out)  # an author read there that a head counts as passed that never did

    def test_a_gate_test_and_a_new_one_run_apart(self):
        rc, out = self.again("gamma=a::fast+gamma=a::slow+gamma=added::late", gate="a::slow")
        self.assertEqual((rc, self.ran_binaries()), (0, [f"gamma/gamma --exact {n}" for n in ("a::fast", "a::slow", "added::late")]), out)

    def test_a_limit_that_makes_the_check_red_is_by_the_programs_own_time_and_the_common_one_by_the_clock(self):
        rc, out = self.again("gamma=a::fast+gamma=a::slow+gamma=added::late", gate="a::slow")
        self.assertEqual(rc, 0, out)
        limits = sorted((ln.split()[0], ln.split()[-1]) for ln in (self.stub / "fair_limit.args").read_text().splitlines())
        self.assertEqual(limits, [("120", "a::fast"), ("60", "a::slow"), ("60", "added::late")])
        self.setUp()
        rc, out = self.again("gamma=a::slow", other_head=True, BAR_ALL_TESTS="1")
        self.assertEqual((rc, self.ran_binaries()), (0, ["gamma/gamma"]), out)
        self.assertFalse((self.stub / "fair_limit.args").exists())  # control: a cut there leaves tests to main and is no red

    def test_one_that_fails_is_red_by_its_name(self):  # must fail
        rc, out = self.again("gamma=a::slow+gamma=b::slow", STUB_TEST_FAIL_NAMES="a::slow")
        self.assertEqual(rc, 1, out)
        self.assertIn("test a::slow ... FAILED", out)
        self.assertRegex(out, r"\nFAILURES:\n  test: asked again: a::slow \(gamma, failed\)\n")
        self.assertNotIn("NOT RUN: ", out)

    def test_one_that_is_cut_again_is_red_with_its_seconds(self):  # must fail
        rc, out = self.again("gamma=a::slow+gamma=b::slow", STUB_TEST_SLOW_NAMES="b::slow", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="no binary", BAR_OWN_TEST_S="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("CUT AT ITS LIMIT, SO RED; nothing else failed: CUT AGAIN", self.row(out, "test"))
        self.assertRegex(out, r"\n  CUT AGAIN: gamma: b::slow: .* stopped at the limit of 1 s after \d+ s, \d+ of them on a processor; load ")
        self.assertIn("\nNOT RUN: gamma=b::slow\n", out)

    def test_a_name_that_no_program_has_is_red(self):  # must fail: --exact passes on it
        rc, out = self.again("gamma=a::slow+gamma=b::slow", STUB_TEST_GONE_NAMES="b::slow")
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"  test: asked again: b::slow \(gamma, no result, rc 0\)\n")

    def test_names_of_another_head_ask_the_whole_check(self):
        rc, out = self.again("gamma=a::slow", other_head=True, BAR_ALL_TESTS="1")
        self.assertEqual((rc, self.ran_binaries()), (0, ["gamma/gamma"]), out)
        self.assertIn("the whole change, for what the join changed is not known: the tests to ask again are of another head", out)

    def after_main_moved(self, renames: str, told: bool = True, items: str = "gamma=a::slow", **env: str):
        """The second check of a head that uses alpha's `early` and `late`. Main changed `early` before the first check, and between the two what `renames` says."""
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        for f in ("joined_files.py", "bar_verdict.py"):
            shutil.copy(HERE.parent.parent / "ci" / f, ci / f)
        (ci / "bar_gate_tests.tsv").write_text("")
        git = lambda *a: subprocess.run([*self.git, *a], capture_output=True, text=True, check=True).stdout.strip()
        text = "pub fn early(a: u8) {}\npub fn late(a: u8) {}\n"
        self.commit("alpha/src/lib.rs", text, "main")
        self.commit("gamma/src/lib.rs", "mod a {\n    fn fast() {}\n    fn slow() {}\n}\nmod b {}\n", "main")
        at = git("rev-parse", "HEAD")
        self.commit("gamma/src/lib.rs", "fn mine() { early(1); late(1); }\n")
        head = git("rev-parse", "HEAD")
        git("checkout", "-q", "--detach", at)
        write = lambda text: (self.ws / "alpha/src/lib.rs").write_text(text)
        text = (self.ws / "alpha/src/lib.rs").read_text().replace("early(a: u8)", "early(a: u16)")
        write(text)
        git("commit", "-qam", "main, before the first check")
        judged = git("rev-parse", "HEAD")
        write(text.replace(f"{renames}(a: u8)", f"{renames}(a: u16)") + "// theirs\n")
        git("commit", "-qam", "main, between the two")
        main = git("rev-parse", "HEAD")
        git("checkout", "-q", "--detach", head)
        git("merge", "-q", "--no-ff", "-m", "pool bar: head in main", main)
        self.name_targets()
        return self.bar(base=main, **{"CORAL_PR_GREEN": head, "CORAL_PR_NOT_RUN": items, "STUB_TEST_LIST": self.ASKED, "STUB_TEST_BY_NAME": "1", **({"CORAL_PR_GREEN_MAIN": judged} if told else {}), **env})

    def test_what_main_changed_before_the_first_check_asks_nothing_more(self):  # else ten cut tests ask for the whole check, 26 minutes
        rc, out = self.after_main_moved("nothing")
        self.assertEqual((rc, self.ran_binaries()), (0, ["gamma/gamma --exact a::slow"]), out)
        self.assertNotIn("for main has changed since", out)
        self.setUp()
        rc, out = self.after_main_moved("nothing", told=False)  # control: from where the request left main, that change counts
        self.assertIn("; and Verus, clippy and tests of 1 files, for main has changed since what they use", out)

    def test_what_main_changed_between_the_two_is_asked_beside_them(self):
        rc, out = self.after_main_moved("late", BAR_ALL_TESTS="1")
        ran = self.ran_binaries()
        self.assertEqual((rc, len(ran), "gamma/gamma --exact a::slow" in ran), (0, 2, True), out)
        self.assertIn("--skip a::slow", next(x for x in ran if x != "gamma/gamma --exact a::slow"))  # once, in a run that has to end
        self.assertIn("ASKED AGAIN: 1 tests that an earlier check of this head did not end: 1 passed", self.row(out, "test"))
        self.assertNotIn("the whole change", out)

    def test_beside_others_one_that_fails_or_is_cut_again_is_red_too(self):  # must fail
        for env, said in (({"STUB_TEST_FAIL_NAMES": "a::slow"}, r"\n  test: asked again: a::slow \(gamma, failed\)\n"),
                          ({"STUB_TEST_SLOW_NAMES": "a::slow", "STUB_TEST_SLEEP": "20", "STUB_TEST_SLEEP_ON": "no binary", "BAR_OWN_TEST_S": "1"}, r"\nNOT RUN: gamma=a::slow\n"),
                          ({"STUB_TEST_GONE_NAMES": "a::slow"}, r"\n  test: asked again: a::slow \(gamma, no result, rc 0\)\n")):
            with self.subTest(said):
                self.setUp()
                rc, out = self.after_main_moved("late", BAR_ALL_TESTS="1", **env)
                self.assertEqual(rc, 1, out)
                self.assertRegex(out, said)

    # Whether N runs are let in together is asked by a meeting: each waits until N have begun. Overlap by the clock would say how fast the host starts them. A meeting that the lane never lets happen fails however long it waits.
    MET, NEVER = "{} 45", "{} 2"

    def test_runs_of_one_test_fill_the_slot(self):  # else 22 gate tests go three at a time through 16 processors
        names = [f"added::n{i}" for i in range(6)]  # new ones: each in a process of its own
        def together(meet: str, **env: str) -> bool:
            self.setUp()
            rc, out = self.again("+".join(f"gamma={n}" for n in names), STUB_TEST_LIST="".join(f"{n}: test\n" for n in names), STUB_TEST_MEET=meet, **env)
            self.assertIn("ASKED AGAIN: 6 tests", self.row(out, "test"))
            return rc == 0
        self.assertTrue(together(self.MET.format(6), CARGO_BUILD_JOBS="8"))
        self.assertTrue(together(self.MET.format(4), CARGO_BUILD_JOBS="2"))  # a small slot: twice as many as it has jobs
        self.assertFalse(together(self.NEVER.format(5), CARGO_BUILD_JOBS="2"))
        self.assertFalse(together(self.NEVER.format(2), CARGO_BUILD_JOBS="8", BAR_TEST_PARALLEL="1"))

    def test_a_program_counts_by_the_tests_that_it_lists(self):  # else programs of two tests go three at a time as well
        def together(meet: str, tests: int) -> bool:
            self.setUp()
            self.commit("gamma/src/lib.rs", "// mine\n")
            rc, out = self.bar(STUB_TEST_TARGETS=" ".join(f"gamma:p{i}" for i in range(9)), STUB_TEST_LIST="".join(f"a::t{i}: test\n" for i in range(tests)), STUB_TEST_MEET=meet, CARGO_BUILD_JOBS="8")
            self.assertGreaterEqual(len(self.ran_binaries()), 9, out)
            return rc == 0
        self.assertTrue(together(self.MET.format(9), 1))
        self.assertTrue(together(self.MET.format(8), 12))  # a quarter of the slot each, of twice the slot
        self.assertTrue(together(self.MET.format(8), 0))  # and one that lists nothing: as the whole slot, it was alone in it
        self.assertFalse(together(self.NEVER.format(9), 12))

    def shell(self, script: str, *names: str, **env: str) -> str:
        """What `script` prints with these functions of bar.sh."""
        text = (HERE / "bar.sh").read_text()
        body = "\n".join(text[text.index(f"\n{n}() {{"):].split("\n}\n", 1)[0] + "\n}" for n in names)
        return subprocess.run(["bash", "-c", f"{body}\n{script}"], env={**os.environ, **env}, capture_output=True, text=True, check=True).stdout

    def test_the_test_programs_get_as_many_processors_as_the_slot_has_jobs(self):
        """Each program had as many threads as the machine has processors, and a dozen of them 130 at work in a slot of 16: what each asks the machine is the slot's number now."""
        before, after = self.tmp / "before", self.tmp / "after"
        before.write_text("cpu 9\n" + "".join(f"cpu{c} 0 0 0 10 0\n" for c in range(8)))
        after.write_text("cpu 9\n" + "".join(f"cpu{c} 0 0 0 {10 + idle} 0\n" for c, idle in enumerate((1, 90, 2, 80, 3, 70, 4, 60))))
        share = lambda jobs, allowed, *files: self.shell(f"share_of {' '.join(map(str, (allowed, *files)))}", "share_of", jobs=jobs).split()  # noqa: E731
        self.assertEqual(share("3", "0-7", before, after), ["1,3,5"])  # the idlest
        self.assertEqual(share("3", "0,2,4-7", before, after), ["5,7,6"])  # of those that the container may use
        self.assertEqual(share("2", "0-7"), ["0,1"])  # without a reading
        self.assertEqual(share("8", "0-7", before, after), [])  # no more than the slot has: nothing to bound
        self.assertEqual(self.shell("test_threads", "test_threads", jobs="1"), "1\n")

    def test_each_program_begins_on_the_processors_that_are_idle_then(self):
        """Chosen once for the lane, six processors gave a program two to three: other checks had come to them."""
        text = (HERE / "bar.sh").read_text()
        run = text[text.index("\n  run_bins() {"):].split("\n  }\n", 1)[0]
        self.assertLess(run.index("-ge 1000 ]"), run.index('share=$(share_of "$may"'))
        self.assertLess(run.index('mv "$logs/stat.after" "$logs/stat.before"'), run.index('${pin[@]+"${pin[@]}"} "${exes[$i]}"'))

    def test_the_threads_at_work_are_counted_below_the_programs_alone(self):
        said = self.shell("(while :; do :; done) & x=$!; (while :; do :; done) & y=$!; sleep 30 & b=$!; sleep 1; at_work $x $y $b; at_work $b; kill $x $y $b", "at_work").split()
        self.assertEqual(said, ["2", "0"])

    def test_no_program_begins_while_the_threads_of_the_others_fill_the_slot(self):
        """Two programs with twice as many threads at work as the slot has jobs run one after the other, two of one thread side by side."""
        for threads, together in ((8, False), (1, True)):
            with self.subTest(threads=threads):
                self.setUp()
                exe = self.stub / "bin" / "stub-test-binary"
                # The second program (gamma's; alpha's is the first) lists its tests, by which it is weighed, when each thread of the first is at work, and all of them are until the first has said its end: a clock of whole seconds let each end by itself, up to a second
                # apart, and then the slot had room. `timeout`: a program that is stopped leaves none of them behind.
                work = ('case "$PWD $* " in */gamma*" --list "*) until [ "$(cat "$STUB_DIR/up" 2> /dev/null | wc -l)" -ge %d ]; do sleep 0.05; done ;; *" --list "*) ;; ' % threads +
                        '*) echo "begin $$ $(date +%s%N)" >> "$STUB_DIR/spans"; '
                        f'for _ in $(seq {threads}); do timeout 30 bash -c "echo up >> $STUB_DIR/up; while :; do :; done" & done; sleep {2 if threads > 1 else 4}; '
                        'echo "end $$ $(date +%s%N)" >> "$STUB_DIR/spans"; kill $(jobs -p); wait ;; esac\n')
                exe.write_text(exe.read_text().replace("shift 2\n", "shift 2\n" + work, 1))
                rc, out = self.bar(CARGO_BUILD_JOBS="4", BAR_TEST_PARALLEL="", STUB_TEST_LIST="a::one: test\n")
                self.assertEqual(rc, 0, out)
                spans = {}
                for word, pid, at in (ln.split() for ln in (self.stub / "spans").read_text().splitlines()):
                    spans.setdefault(pid, {})[word] = int(at)
                first, second = sorted(spans.values(), key=lambda x: x["begin"])[:2]  # behind them each new test runs once more, for its cost
                self.assertEqual(second["begin"] < first["end"], together, spans)

    def test_a_later_run_counts_by_the_processors_that_the_first_had(self):  # else 19 runs of edited tests go three at a time, each at work on two processors
        text = (HERE / "bar.sh").read_text()
        fn = text[text.index("  weight() {"):]
        fn = fn[:fn.index("\n  }\n") + 5]
        logs = self.tmp / "weights"
        logs.mkdir()
        def weigh(first: str, cpu: str, names: int = 17) -> int:
            (logs / "test-bin.0.rc").write_text(first)
            (logs / "test-bin.0.cpu").write_text(cpu)
            args = " ".join(["--exact", *(f"t{i}" for i in range(names))])
            r = subprocess.run(["bash", "-c", f'logs={logs} threads=16 fill=16 jobs=16 of=([1]=0) argsq=("" "{args}")\n{fn}\nweight 1'], capture_output=True, text=True)
            self.assertEqual((r.returncode, r.stderr), (0, ""))
            return int(r.stdout)
        self.assertEqual(weigh("124 30", "71"), 3)
        self.assertEqual(weigh("124 30", "900"), 16)  # it does use its threads
        self.assertEqual((weigh("124 30", "71", names=1), weigh("124 30", "9")), (2, 2))  # an eighth of the slot at the least: a full host gives few processors, and each holds its memory all the same
        self.assertEqual(weigh("", "", names=1), 1)  # a gate test, before its program has run
        self.assertEqual(weigh("0 2", "1"), 16)  # too short to tell
        self.assertEqual(weigh("", ""), 16)  # it has not ended
