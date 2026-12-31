"""The planted faults whose text a request edits are compiled in its check: a rename can write a call there that no type has, and nothing else before main's own run reads it as code."""

import shutil

from bar_harness import HERE

ONE, SAID = "PF-coral-alpha.mut-one", "[planted_features.expect.\"{0}\"]\nsite = \"alpha/src/lib.rs::f\"\n{1}"
EDIT = "[[planted_features.expect.\"{0}\".edit]]\nfile = \"alpha/src/lib.rs\"\nfn = \"f\"\nreplace = 'a'\nwith = '{1}'\n"


class BarPlantedEdits:
    """`cargo verus-mutants compile` is a stand-in that notes what it was asked and says `said` with exit `rc`."""

    PART_OF = "Bar"

    def fault(self, name: str, writes: str | None) -> None:
        self.commit(f"config/planted-faults/{name}.toml", SAID.format(name, EDIT.format(name, writes) if writes else ""), "a planted fault")

    # The stand-in's own arguments: `$file` is that of --answered, which gets the names of the faults that have an answer; the others are noted.
    READS = """file=/dev/null args=()
while [ $# -gt 0 ]; do if [ "$1" = --answered ]; then file=$2; shift 2; else args+=("$1"); shift; fi; done
set -- "${args[@]}"
echo "$*" >> "$STUB_DIR/planted.args"
"""

    def compiler(self, said: str, rc: int) -> None:
        tool = self.stub / "bin" / "cargo-verus-mutants"
        tool.write_text(f'#!/bin/bash\n{self.READS}printf "%b\\n" "{said}"\nexit {rc}\n')
        tool.chmod(0o755)

    def test_an_edited_fault_that_does_not_compile_is_red_by_its_name(self):
        for crate in (True, False):  # beside an edited crate, and alone
            for said, rc, want in ((f"ok      {ONE}", 0, 0), (f"ok      PF-x.mut-y\\nBROKEN  {ONE}\\n\\n{ONE}: the compiler refuses it", 1, 1)):
                with self.subTest(crate=crate, rc=rc):
                    self.setUp()
                    self.compiler(said, rc)
                    self.fault(ONE, "batch.requests()")
                    if crate:
                        self.commit("alpha/src/lib.rs", "// edit\n")
                    code, out = self.bar(base="HEAD~2" if crate else "HEAD~1")
                    self.assertEqual(code, want, out)
                    self.assertEqual(self.args("planted"), f"verus-mutants compile --manifest-path {self.ws} --mutant {ONE}\n")
                    self.assertIn("planted faults it edits: FAILED in" if want else "planted faults it edits: 1 compile in", self.row(out, "clippy"))
                    self.assertEqual(f"clippy: planted faults that do not compile: {ONE}\n" in out, bool(want), out)

    def test_a_fault_that_says_what_the_request_changes_is_asked_too(self):  # a changed return type broke one that calls the function, and the request had not edited a word of it
        two = "PF-coral-beta.mut-two"
        for said, rc, want in ((f"ok      {two}", 0, r"planted faults it edits, or that say what it changes \(1\): 2 compile in \d+ s"), (f"BROKEN  {two}", 1, r"planted faults it edits, or that say what it changes \(1\): FAILED in")):
            with self.subTest(rc=rc):
                self.setUp()
                self.compiler(said, rc)
                (self.ws / "tools/callers.py").write_text(f"print('names begin\\nfault {two}\\nfault {ONE}')\n")
                self.fault(ONE, "x")
                self.commit("alpha/src/lib.rs", "// edit\n")
                code, out = self.bar(base="HEAD~2", BAR_ALL_TESTS="")
                self.assertEqual(code, rc, out)
                self.assertEqual(self.args("planted"), "".join(f"verus-mutants compile --manifest-path {self.ws} --mutant {x}\n" for x in (ONE, two)))  # one that is edited too is asked once
                self.assertRegex(self.row(out, "clippy"), want)

    def test_those_that_only_stand_in_an_edited_file_come_last(self):
        two, three = "PF-coral-beta.mut-two", "PF-coral-beta.mut-three"
        left = rf"2 compile with 1 in files that it edits in \d+ s \(1 NOT ANSWERED, main asks them first: {three}\)"
        for said, rc, want, row in (("true", 0, 0, r"3 compile with 1 in files that it edits in \d+ s"), (f'echo {two} >> "$file"', 124, 0, left), (f'echo "BROKEN  {three}"', 1, 1, "FAILED in")):
            with self.subTest(said=said):
                self.setUp()
                self.compiler("ok", 0)
                tool = self.stub / "bin" / "cargo-verus-mutants"
                tool.write_text(tool.read_text().replace('printf "%b', f'[[ "$*" != *{three}* ]] || {{ {said}\nexit {rc}; }}\nprintf "%b'))
                (self.ws / "tools/callers.py").write_text(f"print('fault {two}\\nbeside {three}\\nbeside {ONE}')\n")
                self.fault(ONE, "x")
                self.commit("alpha/src/lib.rs", "// edit\n")
                code, out = self.bar(base="HEAD~2", BAR_ALL_TESTS="")
                self.assertEqual(code, want, out)
                self.assertEqual([x.split(" --mutant ", 1)[1] for x in self.args("planted").splitlines()], [ONE, f"{two} --mutant {three}"] + [three] * (rc == 124))
                self.assertRegex(self.row(out, "clippy"), row)

    def test_what_is_not_asked(self):
        self.compiler("", 1)
        self.fault("PF-coral-alpha.mut-in-the-source", None)  # behind a cfg: main's run compiles it
        self.commit("alpha/src/lib.rs", "// edit\n")
        code, out = self.bar(base="HEAD~2")
        self.assertEqual((code, (self.stub / "planted.args").exists()), (0, False), out)

    def in_time(self, answers: str, *edited: str) -> tuple[int, str]:
        """The check of a request that edits these faults, with one more that only says what it changes; `answers` is the text of a shell that has the arguments."""
        self.setUp()
        self.compiler("ok", 0)
        tool = self.stub / "bin" / "cargo-verus-mutants"
        tool.write_text(tool.read_text().replace('printf "%b', answers + '\nprintf "%b'))
        (self.ws / "tools/callers.py").write_text("print('fault PF-coral-beta.mut-two')\n")
        for name in edited:
            self.fault(name, "x")
        self.commit("alpha/src/lib.rs", "// edit\n")
        return self.bar(base=f"HEAD~{1 + len(edited)}", BAR_ALL_TESTS="")

    def asked(self) -> list[str]:
        return [x.split(" --mutant ", 1)[1].replace(" --mutant ", " ") for x in self.args("planted").splitlines()]

    def test_those_that_only_say_what_it_changes_are_named_when_their_time_is_over(self):  # five were cut by the clock, the check passed without their names, and one of them did not compile
        two = "PF-coral-beta.mut-two"
        for said, want, says in (("split   beta", 0, f"\nPLANTED FAULTS NOT ANSWERED, 1 of 2 that the request edits or can break, main asks them first: {two}\n"), (f"BROKEN  {two}", 1, f"planted faults that do not compile: {two}\n")):
            with self.subTest(said=said):
                code, out = self.in_time(f'[[ "$*" != *{two}* ]] || {{ echo "{said}"; exit 124; }}', ONE)  # 124: as `timeout` ends it
                self.assertEqual((code, self.asked()), (want, [ONE, two, two]), out)  # each by itself, and what the clock cut once more
                self.assertIn(says, out)
                self.assertRegex(self.row(out, "clippy"), rf"^clippy +{want} ")  # never 124: that reads as a cut, and a layout tool took it for one

    def test_those_that_it_edits_are_asked_twice_and_then_named(self):
        """38 that a request had edited stood in one build with 68 others, no answer came in time, and all were left to main without a word, two broken ones among them."""
        a, b, other = "PF-coral-alpha.mut-a", "PF-coral-alpha.mut-b", "PF-coral-gamma.mut-c"
        never = f'[[ "$*" != *alpha* ]] || {{ [[ "$*" != *{a}* ]] || printf "%s\\n" {other} {a} >> "$file"; exit 124; }}'
        code, out = self.in_time(never, a, b, other)
        self.assertEqual((code, self.asked()), (0, [f"{other} {a} {b}", b, "PF-coral-beta.mut-two"]), out)  # the smallest crate first; then b alone
        self.assertIn(f"\nPLANTED FAULTS NOT ANSWERED, 1 of 4 that the request edits or can break, main asks them first: {b}\n", out)
        self.assertIn(f"(1 NOT ANSWERED, main asks them first: {b})", self.row(out, "clippy"))
        once = f'[[ "$*" != *alpha* ]] || [ -e "$STUB_DIR/second" ] || {{ touch "$STUB_DIR/second"; exit 124; }}'  # a slow machine, and the second time is quick
        code, out = self.in_time(once, a, b)
        self.assertEqual((code, self.asked()), (0, [f"{a} {b}", f"{a} {b}", "PF-coral-beta.mut-two"]), out)
        self.assertNotIn("NOT ANSWERED", out)
        code, out = self.in_time(f'[[ "$*" != *alpha* ]] || {{ echo "BROKEN  {b}"; exit 124; }}', a, b)  # must fail: one has its answer, whatever the clock did to the other
        self.assertEqual((code, self.asked()[:2]), (1, [f"{a} {b}", f"{a} {b}"]), out)
        self.assertIn(f"clippy: planted faults that do not compile: {b}\n", out)

    def test_each_broken_fault_is_said_while_the_others_are_still_built(self):
        why, two = "error[E0425]: cannot find function \\`gone\\` in this scope (alpha/src/lib.rs:4:9)", "PF-coral-alpha.mut-two"
        self.compiler(f"BROKEN  {ONE}\\n        {why}\\nBROKEN  {two}\\nagain   alpha: 3 controls without them", 1)
        tool = self.stub / "bin" / "cargo-verus-mutants"
        tool.write_text(tool.read_text().replace("exit 1", "sleep 5\nexit 1"))
        self.fault(ONE, "x")
        self.commit("alpha/src/lib.rs", "// edit\n")
        code, out = self.bar(base="HEAD~2")
        self.assertEqual(code, 1, out)
        said = [ln for ln in out.splitlines() if ln.startswith("RED-NOW: ")]
        self.assertEqual(said, [f"RED-NOW: clippy: a planted fault does not compile: {ONE}: {why.replace(chr(92), '')}", f"RED-NOW: clippy: a planted fault does not compile: {two}"])
        self.assertLess(out.index(said[1]), out.index("== lane clippy: ended"))
        self.assertRegex(self.row(out, "test"), r"^test +0 ")  # it stops nothing

    def test_the_manual_faults_that_it_can_break_are_given_to_their_tests(self):  # their text is no planted fault's: a field that went left two of them that did not compile, and main said it
        mine, theirs = "error[E0609]: no field `size` on type `&mut Ring`\n  --> alpha/src/lib.rs:1:1", "error[E0425]: cannot find function `gone` in this scope\n  --> beta/src/lib.rs:1:1"
        for rc, why, want, says in ((0, "", 0, "2 caught by their tests in"), (1, mine, 1, "FAILED in"), (1, theirs, 0, "MAIN'S OWN, broken there already: M-one in"), (1, "", 1, "FAILED in"), (124, "", 0, "CUT AT THEIR LIMIT of")):
            with self.subTest(rc=rc, why=why):
                self.setUp()
                self.compiler("  manual alpha/src/lib.rs::f [M-one] a -> b", rc)
                (self.ws / "tools/callers.py").write_text("import sys\nif '--manual' in sys.argv:\n    print('manual M-one\\nmanual M-two')\n")
                shutil.copy(HERE / "lost_names_of_main.py", self.ws / "tools")
                self.commit(".verus-mutants.toml", "# the list\n")
                self.commit("alpha/src/lib.rs", "// size\n")
                log = self.ws / "target/verus-mutants/logs/M-one.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text(why + "\n")
                code, out = self.bar(base="HEAD~1", BAR_ALL_TESTS="")
                self.assertEqual(code, want, out)
                self.assertRegex(self.args("planted"), r"^verus-mutants run --manual-only --manifest-path \S+ --worker-root \S+/manual --mutant M-one --mutant M-two\n$")
                self.assertIn(says, self.row(out, "clippy"))
                self.assertEqual("clippy: manual faults that do not compile, or that no test catches: M-one (" in out, bool(want), out)

    def test_no_manual_fault_is_asked_where_none_can_break(self):
        self.compiler("", 1)
        (self.ws / "tools/callers.py").write_text("")
        self.commit(".verus-mutants.toml", "# the list\n")
        self.commit("alpha/src/lib.rs", "// edit\n")
        code, out = self.bar(base="HEAD~1", BAR_ALL_TESTS="")
        self.assertEqual((code, (self.stub / "planted.args").exists()), (0, False), out)
