"""Verus reads the planted faults that a request can break, ghost code too, in its check: a rename can take away a name that only a fault's proof block says, and plain cargo does not see it."""

import os
import re
import shutil
import subprocess
from pathlib import Path

ONE, TWO, FAR = "PF-alpha.mut-one", "PF-alpha.mut-two", "PF-gamma.mut-far"
ENTRY = "[planted_features.expect.\"{0}\"]\nsite = \"alpha/src/lib.rs::f\"\n[[planted_features.expect.\"{0}\".edit]]\nfile = \"alpha/src/lib.rs\"\nfn = \"f\"\nreplace = 'a'\nwith = '{1}'\n"
CARGO = Path(__file__).resolve().parent.parent / "ghost_cargo.sh"


def broken(fault: str) -> str:
    """The shell that says it as the tool does: the compiler's first error stands below the name."""
    return f"printf '%s\\n' 'BROKEN  {fault}' '        error[E0425]: cannot find function `gone` in this scope (alpha/src/lib.rs:4:9)'"


class BarPlantedGhost:
    """`cargo verus-mutants compile --ghost` is a stand-in that notes what it was asked, and answers with `says`, a piece of shell."""

    PART_OF = "Bar"

    def look(self, says: str, *edited: str, can_break: str = "", mains: bool = False, clocks: str = "", plan: dict[str, str] | None = None, crates: tuple[str, ...] = ("alpha",),
             **env: str) -> tuple[int, str]:
        self.setUp()
        shutil.copy(CARGO, self.ws / "tools/ghost_cargo.sh")
        (self.ws / "tools/callers.py").write_text(f"import sys\nif sys.argv[4:] == ['--ghost']: print({can_break!r})\n")
        (self.ws / "tools/lost_names_of_main.py").write_text(f"import shutil, sys\nshutil.copy(sys.argv[1], {str(self.stub / 'lost.log')!r})\nsys.exit({int(not mains)})\n")
        tool = self.stub / "bin" / "cargo-verus-mutants"
        tool.write_text(f'''#!/bin/bash
file=/dev/null args=()
while [ $# -gt 0 ]; do if [ "$1" = --answered ]; then file=$2; shift 2; else args+=("$1"); shift; fi; done
set -- "${{args[@]}}"
[[ "$*" == *" --ghost "* ]] || exit 0
all="$*"
echo "$*" >> "$STUB_DIR/ghost.whole"
echo "${{all#*--mutant }}" >> "$STUB_DIR/ghost.args"
echo "$CARGO_TARGET_DIR|$GHOST_FROM|$GHOST_TO|$GHOST_WS|$(command -v cargo)" >> "$STUB_DIR/ghost.env"
{says}
''')
        tool.chmod(0o755)
        for name in edited:
            self.commit(f"config/planted-faults/{name}.toml", ENTRY.format(name, "x"), "a planted fault")
        for c in crates:
            self.commit(f"{c}/src/lib.rs", "// edit\n")
        if clocks:  # GHOST_S and GHOST_ALONE_S
            bar = self.ws / "tools/bar.sh"
            text = bar.read_text()
            self.assertEqual(text.count("\nGHOST_S=150 GHOST_ALONE_S=60\n"), 1)
            bar.write_text(text.replace("GHOST_S=150 GHOST_ALONE_S=60", clocks))
        return self.bar(plan=plan, base=f"HEAD~{len(crates) + len(edited)}", **{k: v.replace("STUB", str(self.stub)) for k, v in env.items()})

    def ended(self, seconds: str) -> None:
        """The stand-in's sleep of so many seconds was cut, not waited for, and nothing of it runs on."""
        self.assertFalse((self.stub / "slept").exists())
        self.assertEqual(subprocess.run(["pgrep", "-fx", f"sleep {seconds}"], capture_output=True, text=True).stdout, "")

    def ghost(self, what: str = "args") -> list[str]:
        f = self.stub / f"ghost.{what}"
        return [x.replace(" --mutant ", " ") for x in f.read_text().splitlines()] if f.exists() else []

    def test_one_that_verus_does_not_take_is_red_by_its_name(self):
        code, out = self.look(f"{broken(TWO)}; exit 1", ONE, can_break=f"fault {TWO}\nfault {ONE}")
        self.assertEqual((code, self.ghost()), (1, [f"{ONE} {TWO}"]), out)
        self.assertIn(f"verus: planted faults that Verus does not take: {TWO}\n", out)
        self.assertRegex(self.row(out, "verus"), r"^verus +1 .*planted faults, ghost code: FAILED in")
        target = os.environ.get("CARGO_TARGET_DIR", "")
        [(own, was, to, ws, cargo)] = [x.split("|") for x in self.ghost("env")]
        self.assertEqual((own, to, ws, cargo), (f"{was}/ghost", own, str(self.ws), f"{own}/bin/cargo"), target)

    def test_a_good_one_is_green_and_said(self):
        code, out = self.look('echo "PF-alpha.mut-one" >> "$file"', ONE)
        self.assertEqual((code, self.ghost()), (0, [ONE]), out)
        self.assertRegex(self.row(out, "verus"), r"^verus +0 .*planted faults, ghost code: 1 compile in \d+ s")
        self.assertRegex(out, r"\nGHOST-LOOK: \d+ s for 1 planted faults, 0 not read; the check waited \d+ s for it alone\n")
        code, out = self.look('sleep 6; echo "$2" > /dev/null', ONE)  # the last thing in this check
        waited = re.search(r"GHOST-LOOK: (\d+) s .* waited (\d+) s for it alone", out)
        self.assertTrue(waited and 6 <= int(waited[1]) and 3 <= int(waited[2]) <= int(waited[1]), out)

    def test_the_clock_is_never_red(self):
        code, out = self.look(f'echo {ONE} >> "$file"; exit 124', ONE, TWO)
        self.assertEqual(code, 0, out)
        self.assertRegex(self.row(out, "verus"), rf"^verus +0 .*ghost code: 1 of 2 compile, 1 NOT READ in \d+ s, main asks them: {TWO}")
        code, out = self.look(f"{broken(TWO)}; exit 124", ONE, TWO)  # must fail: that one has its answer
        self.assertEqual(code, 1, out)

    def test_what_is_broken_on_main_already_is_red_for_nobody_else(self):  # each request that edits the file of such a fault would be red for it
        for ends in ("exit 1", "exit 124"):
            for lost, own, want in ((True, (), 0), (False, (), 1), (True, (TWO,), 1)):  # the text settles it; it does not; the request edits that fault itself
                with self.subTest(ends=ends, lost=lost, own=own):
                    says = f"{broken(TWO)}\necho {TWO} >> \"$file\"\n{ends}"
                    code, out = self.look(says, *own, can_break=f"beside {TWO}", mains=lost)
                    self.assertEqual(code, want, out)
                    self.assertEqual(f"(MAIN'S OWN, broken there already: {TWO})" in self.row(out, "verus"), not want, out)
                    if not own:
                        self.assertEqual((self.stub / "lost.log").read_text(), "error[E0425]: cannot find function `gone` in this scope\n  --> alpha/src/lib.rs:4:9\n")

    def test_no_answer_is_never_red(self):  # killed, no room on the disk, an earlier build taken for this one: the name stands there, and no compiler's error
        for says in (f"echo 'BROKEN  {ONE}'; echo {ONE} >> \"$file\"; exit 1", "exit 101", "exit 137"):
            with self.subTest(says):
                code, out = self.look(says, ONE)
                self.assertEqual(code, 0, out)
                self.assertRegex(self.row(out, "verus"), rf"^verus +0 .*ghost code: 0 of 1 compile, 1 NOT READ in \d+ s, main asks them: {ONE}")
        code, out = self.look(f"echo '{ONE}: it compiles in alpha, and Verus takes it too, so nothing refuses it'; exit 1", ONE)  # must fail: that is an answer
        self.assertEqual(code, 1, out)

    def test_it_runs_beside_the_proof(self):  # behind it a check waited 151 s for coral-runtime-execution's faults alone
        code, out = self.look('sleep 1; echo "PF-alpha.mut-one" >> "$file"', ONE, STUB_PROOF_WAITS="alpha:STUB/ghost.args")
        self.assertIn(" --build-seconds 1800 ", self.ghost("whole")[0])  # the look's own clocks end it, no limit of the tool's
        self.assertEqual((code, (self.stub / "proof-waited").read_text()), (0, "came\n"), out)
        self.assertIn("ghost code: 1 compile", self.row(out, "verus"))

    def test_a_crate_is_asked_when_its_own_proof_has_begun_and_not_before(self):  # before, what stands below it can be old or half written
        up = "PF-beta.mut-up"
        says = 'c=${all#*--mutant PF-}; c=${c%%.*}; compgen -G "$GHOST_FROM/bar/*/verus-results*/$c.*" > /dev/null && echo "$c begun" >> "$STUB_DIR/seen" || echo "$c TOO EARLY" >> "$STUB_DIR/seen"\necho "${all#*--mutant }" >> "$file"'
        code, out = self.look(says, can_break=f"beside {up}\nbeside {ONE}", crates=("alpha", "beta"), STUB_PROOF_WAITS="alpha:STUB/ghost.args")
        self.assertEqual((code, sorted((self.stub / "seen").read_text().splitlines())), (0, ["alpha begun", "beta begun"]), out)
        self.assertEqual(self.ghost(), [ONE, up])  # the upper crate is named first, and waits

    def test_a_red_proof_ends_it_and_is_the_answer(self):
        code, out = self.look(f"{broken(ONE)}; sleep 77; touch \"$STUB_DIR/slept\"", ONE, plan={"alpha": "verification results:: 3 verified, 1 errors"}, STUB_PROOF_WAITS="alpha:STUB/ghost.args")
        self.assertEqual(code, 1, out)
        self.assertRegex(self.row(out, "verus"), r"^verus +1 .*ghost code: not judged, the proofs are red")
        self.assertNotIn("planted faults that Verus does not take", out)
        self.ended("77")

    def test_a_check_that_is_stopped_leaves_nothing_of_it(self):
        # The stand-in stops the check that began it: the highest of its own parents that is this bar.sh.
        up = 'p=$$; while [ "$p" -gt 1 ]; do ! tr "\\0" " " < "/proc/$p/cmdline" | grep -qF "${STUB_DIR%/*}/repo/coral/tools/bar.sh" || check=$p; p=$(sed "s/.*) . //; s/ .*//" "/proc/$p/stat"); done; kill -TERM "$check"'
        code, out = self.look(f'{up}; sleep 76; touch "$STUB_DIR/slept"', ONE, STUB_PROOF_WAITS="alpha:STUB/ghost.args")
        self.assertEqual((code, self.ghost()), (143, [ONE]), out)
        self.ended("76")

    def test_its_clock_ends_it(self):
        for clocks, crates in (("GHOST_S=3 GHOST_ALONE_S=99", ("alpha",)), ("GHOST_S=99 GHOST_ALONE_S=2", ())):  # behind the proofs; and a request with no proof, from when it is alone
            with self.subTest(clocks):
                code, out = self.look("sleep 78; touch \"$STUB_DIR/slept\"", ONE, clocks=clocks, crates=crates)
                self.assertEqual(code, 0, out)
                self.assertRegex(self.row(out, "verus"), rf"ghost code: 0 of 1 compile, 1 NOT READ in \d+ s, main asks them: {ONE}")
                self.ended("78")

    def test_each_look_begins_with_an_empty_folder(self):  # a build with a fault in it is told from a clean one by times alone
        code, out = self.look('[ ! -e "$GHOST_TO/left" ] || exit 9; touch "$GHOST_TO/left"; echo "PF-alpha.mut-one" >> "$file"', ONE)
        self.assertIn("ghost code: 1 compile", self.row(out, "verus"))
        self.assertFalse(Path(self.ghost("env")[0].split("|")[0]).exists())  # and leaves nothing
        code, out = self.bar(base="HEAD~2")
        self.assertIn("ghost code: 1 compile", self.row(out, "verus"))

    def test_what_no_crate_of_this_check_holds(self):
        code, out = self.look("true", FAR, ONE, can_break="beside PF-gamma.mut-other")
        self.assertEqual((code, self.ghost()), (0, [ONE, FAR]), out)  # one that it edits is asked behind the others, by itself
        self.assertIn("(1 more in crates that this check does not build, main's)", self.row(out, "verus"))
        code, out = self.look("exit 1", can_break="fault PF-gamma.mut-other")
        self.assertEqual((code, self.ghost()), (0, []), out)
        self.assertNotIn("ghost-look", out)  # no look, no word of its file

    def test_a_request_of_faults_alone_is_read_too(self):
        self.look("true")
        self.commit(f"config/planted-faults/{ONE}.toml", ENTRY.format(ONE, "x"), "a planted fault")
        code, out = self.bar(base="HEAD~1")
        self.assertEqual((code, self.ghost()), (0, [ONE]), out)

    # --- the stand-in for cargo: a crate is taken from the folder of the Verus step when nothing about it differs.

    def crate(self, name: str, *below: str, planted: bool = False) -> str:
        """Compiles crate `name` in the copy by the stand-in, as cargo would call it: what lies in its place then."""
        d = self.top
        if planted:
            (d / "copy" / name / "lib.rs").write_text("// planted\n")
        out = d / "ghost/verus-partial/debug/deps"
        ext = [x for b in below for x in ("--extern", f"{b}={out}/lib{b}-1.rmeta")]
        env = os.environ | dict(GHOST_CARGO="/bin/false", GHOST_FROM=str(d / "target"), GHOST_WS=str(d / "ws"), GHOST_TO=str(d / "ghost"), GHOST_DRIVER=str(d / "driver"))
        subprocess.run([CARGO, "rustc", "--crate-name", name, f"{name}/lib.rs", *ext, "-C", "extra-filename=-1", "--out-dir", str(out)], cwd=d / "copy", env=env, check=True)
        return (out / f"lib{name}-1.rmeta").read_text().strip()

    def places(self) -> None:
        self.top = d = Path(self.stub) / "ghost-places"
        shutil.rmtree(d, ignore_errors=True)
        (d / "ghost/verus-partial/debug/deps").mkdir(parents=True)
        step = d / "target/verus-partial/debug/deps"
        step.mkdir(parents=True)
        (d / "driver").write_text('''#!/bin/bash
while [ $# -gt 0 ]; do case "$1" in --crate-name) n=$2 ;; --out-dir) o=$2 ;; esac; shift; done
echo built > "$o/lib$n-1.rmeta"
''')
        (d / "driver").chmod(0o755)
        for at, n in enumerate(("low", "mid", "top")):
            for w in ("ws", "copy"):
                (d / w / n).mkdir(parents=True)
                (d / w / n / "lib.rs").write_text(f"// {n}\n")
                os.utime(d / w / n / "lib.rs", (1000, 1000))
            for f, text in ((f"lib{n}-1.rmeta", "of the step"), (f"lib{n}-1.vir", "v"), (f"{n}-1.d", f"{step}/{n}-1.d: {n}/lib.rs\n\n{n}/lib.rs:\n")):
                (step / f).write_text(text)
                os.utime(step / f, (2000 + at, 2000 + at))

    def test_what_the_step_has_built_is_taken_and_what_holds_a_fault_is_built(self):
        self.places()
        self.assertEqual([self.crate("low"), self.crate("mid", "low"), self.crate("top", "mid")], ["of the step"] * 3)
        self.assertTrue((self.top / "ghost/verus-partial/debug/deps/libtop-1.vir").exists())
        self.assertEqual([self.crate("mid", "low", planted=True), self.crate("top", "mid")], ["built"] * 2)  # and what stands on it
        shutil.copy2(self.top / "ws/mid/lib.rs", self.top / "copy/mid/lib.rs")
        self.assertEqual([self.crate("mid", "low"), self.crate("top", "mid")], ["of the step"] * 2)

    def test_an_old_build_of_the_step_is_not_taken(self):
        self.places()
        for w in ("ws", "copy"):  # its source has changed since
            os.utime(self.top / w / "low/lib.rs", (3000, 3000))
        self.assertEqual([self.crate("low"), self.crate("mid", "low")], ["built"] * 2)
        self.places()
        os.utime(self.top / "target/verus-partial/debug/deps/liblow-1.rmeta", (3000, 3000))  # the crate below it was built again
        self.assertEqual([self.crate("low"), self.crate("mid", "low")], ["of the step", "built"])
        self.places()
        (self.top / "target/verus-partial/debug/deps/low-1.d").unlink()
        self.assertEqual(self.crate("low"), "built")
