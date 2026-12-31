import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from bar_harness import HERE


class BarEditedTargets:
    """Every test target a pull request adds or edits runs in its bar: the target list is read anew by every bar, and the
    test lane fails when an edited target is not among the binaries that ran, or an edited file with tests is in none of them
    (bar.sh edited_targets_py)."""
    PART_OF = "Bar"

    def shared_build(self) -> None:
        """alpha edited, beta with a named test: two commands, so the one build picks the targets. One
        bar runs before the new target exists: what it keeps must not name the next bar's targets."""
        self.let_named_run()
        d = self.ws / "config/consumers"
        d.mkdir(parents=True, exist_ok=True)
        (d / "90-t.toml").write_text('[premerge]\n"coral/alpha/src/**" = ["beta=tests::first"]\n')
        self.commit("alpha/tests/old.rs", "#[test]\nfn old() {}\n")
        self.name_targets()
        self.list_target("alpha", "test", "old", "tests/old.rs")
        self.commit("alpha/src/lib.rs", "// edit\n")
        rc, out = self.bar(STUB_TEST_TARGETS="alpha:old")
        self.assertEqual(rc, 0, out)
        self.assertIn("one build for 2 of 2 commands", self.row(out, "test"))
        (self.stub / "bins.args").unlink()

    def test_the_tests_of_an_edited_module_that_did_not_run_are_named(self):  # one of them can turn main red, and then its author has read in the check that it was not asked
        (self.ws.parent / "ci").mkdir(exist_ok=True)
        shutil.copy(HERE.parent.parent / "ci" / ("unasked_" + "tests.py"), self.ws.parent / "ci")
        self.commit("alpha/src/lib.rs", "mod sizes;\n", "a module")
        self.commit("alpha/src/sizes.rs", "#[test]\nfn first() {}\n#[test]\nfn second() {}\n", "its tests")
        self.commit("alpha/src/sizes.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~1", STUB_TEST_LIST="sizes::first: test\n")
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"\nNOT ASKED, left to coral-main-tests, though their module is edited: \S*alpha: alpha/src/sizes.rs: .*sizes::second")

    def test_a_new_target_of_each_kind_runs_though_no_manifest_changed(self):
        self.shared_build()
        for crate, kind, name, src in (("alpha", "test", "added", "tests/added.rs"), ("alpha", "test", "dir", "tests/dir/main.rs"),
                                       ("alpha", "bin", "tool", "src/bin/tool.rs")):
            self.commit(f"{crate}/{src}", "#[test]\nfn t() {}\n")
            self.list_target(crate, kind, name, src)
        self.commit("alpha/src/lib.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~4", STUB_TEST_TARGETS="alpha:old alpha:added alpha:dir alpha:bin/tool")
        self.assertEqual(rc, 0, out)
        self.assertIn("one build for 2 of 2 commands", self.row(out, "test"))
        ran = {b.split()[0] for b in self.ran_binaries()}
        self.assertLessEqual({"alpha/added", "alpha/dir", "alpha/tool", "alpha/old"}, ran)
        self.assertNotIn("DID NOT RUN", out)

    def test_a_renamed_test_file_runs_under_its_new_name(self):
        self.shared_build()
        subprocess.run(self.git + ["mv", "coral/alpha/tests/old.rs", "coral/alpha/tests/fresh.rs"], check=True)
        self.commit("alpha/src/lib.rs", "// edit\n")
        p = self.stub / "metadata.json"
        p.write_text(p.read_text().replace("tests/old.rs", "tests/fresh.rs").replace('"old"', '"fresh"'))
        rc, out = self.bar(STUB_TEST_TARGETS="alpha:fresh")
        self.assertEqual(rc, 0, out)
        self.assertIn("alpha/fresh", {b.split()[0] for b in self.ran_binaries()})

    def test_control_a_new_test_file_missing_from_the_target_list_fails_the_bar(self):
        self.shared_build()
        self.commit("alpha/tests/added.rs", "#[test]\nfn t() {}\n")  # the list still names `old` alone, as a kept copy did
        self.commit("alpha/src/lib.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2", STUB_TEST_TARGETS="alpha:old alpha:added")
        self.assertEqual(rc, 1, out)
        self.assertNotIn("alpha/added", {b.split()[0] for b in self.ran_binaries()})
        self.assertIn("EDITED TESTS THAT DID NOT RUN: alpha/added (alpha/tests/added.rs), which cargo metadata does not list",
                      self.row(out, "test"))
        self.assertRegex(out.split("FAILURES", 1)[1], r"test: edited tests did not run: alpha/added")

    def test_control_a_listed_target_that_no_binary_ran_for_fails_the_bar(self):
        self.commit("alpha/tests/added.rs", "#[test]\nfn t() {}\n")
        self.name_targets()
        self.list_target("alpha", "test", "added", "tests/added.rs")
        rc, out = self.bar()  # one command, cargo's own choice, and the stub builds no such target
        self.assertEqual(rc, 1, out)
        self.assertIn("THAT DID NOT RUN: alpha/added (alpha/tests/added.rs)", self.row(out, "test"))

    def edits(self, src: str, text: str, **env):
        """A bar of alpha with one new file: its exit code, its test row and the output."""
        self.name_targets()
        self.commit(f"alpha/{src}", text)
        rc, out = self.bar(**env)
        return rc, self.row(out, "test"), out

    def test_an_edited_file_with_tests_in_a_binary_that_ran_passes(self):
        rc, row, out = self.edits("src/x_tests.rs", "#[test]\nfn one() {}\n")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("ignored tests", row)

    def test_control_a_test_file_that_no_mod_line_names_fails_the_bar(self):
        rc, row, out = self.edits("src/x_tests.rs", "#[test]\nfn one() {}\n", STUB_NOT_IN_D="alpha/src/x_tests.rs")
        self.assertEqual(rc, 1, out)
        self.assertIn("EDITED TESTS THAT DID NOT RUN: alpha/src/x_tests.rs: it holds tests, and no test binary that ran has it", row)
        self.assertRegex(out.split("FAILURES", 1)[1], r"test: edited tests did not run: alpha/src/x_tests\.rs")

    def test_a_file_that_no_mod_line_names_and_holds_no_test_is_not_asked_for(self):
        rc, _, out = self.edits("src/x.rs", '// #[test]\nconst T: &str = "#[test]";\n', STUB_NOT_IN_D="alpha/src/x.rs")
        self.assertEqual(rc, 0, out)

    def test_control_a_file_under_a_cfg_that_is_off_fails_the_bar(self):
        rc, row, out = self.edits("src/x_tests.rs", "#![cfg(verus_keep_ghost)]\n#[test]\nfn one() {}\n")
        self.assertEqual(rc, 1, out)
        self.assertIn("DID NOT RUN: alpha/src/x_tests.rs: it compiles to none of its 1 tests here (a cfg leaves them out)", row)

    def test_the_row_names_the_ignored_tests_of_edited_files(self):
        self.commit("alpha/src/old_tests.rs", "#[test]\n#[ignore]\nfn old() {}\n")  # not of an edited file: not named
        rc, row, out = self.edits("src/x_tests.rs", "#[test]\nfn one() {}\n#[test]\n#[ignore]\nfn slow() {}\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("; 1 ignored tests in edited files, run by nothing here: alpha/src/x_tests.rs: slow", row)

    def test_a_file_that_ran_nothing_fails_the_bar_until_the_text_names_its_run_at_the_requests_head(self):
        git = lambda *a: subprocess.run([*self.git, *a], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
        self.name_targets()
        self.commit("alpha/tests/it.rs", "#![cfg(coral_fake_driver)]\n#[test]\nfn t() {}\n")
        self.list_target("alpha", "test", "it", "tests/it.rs")
        own, base = git("rev-parse", "HEAD"), git("rev-parse", "HEAD~1")

        def bar(named=None):
            body = f"edited-tests-ran: coral/alpha/tests/it.rs at {named}, log it.log\n" if named else ""
            rc, out = self.bar(base=base, STUB_TEST_TARGETS="alpha:it", CORAL_PR_BODY=body)
            return rc, "THAT DID NOT RUN: alpha/it (alpha/tests/it.rs): NOT RUN" in self.row(out, "test"), out
        rc, said, out = bar()
        self.assertEqual((rc, said), (1, True), out)
        rc, said, out = bar(own)
        self.assertEqual((rc, said), (0, False), out)
        # The pool checks a request on a join with main; the author knows its own head alone.
        for subject, named, want in (("pool bar: merge main 1 into 2", own, (0, False)), ("pool bar: merge main 1 into 2", None, (1, True)), ("Merge main", own, (1, True))):
            with self.subTest(subject, named=named):
                git("checkout", "-q", "--detach", git("commit-tree", f"{own}^{{tree}}", "-p", own, "-p", base, "-m", subject))
                rc, said, out = bar(named)
                self.assertEqual((rc, said), want, out)

    # edited_targets_py alone

    def edited(self, targets, changed, ran=(), left=(), scoped=(), text="", binary=(), own="", toml="", fake="", body="", beside=None) -> list[str]:
        """The lines for crate `a` with `targets` (kind, name, root file, more keys) when `changed` files (made here, holding
        `text`) are edited. `binary`: the source files of the one binary that ran, which lists the test `t`; `own`: why
        that binary is left to main instead; `fake`: the output of the fake driver's run.sh, `@D@` this directory; `body`: the
        request's text, at the head HEAD; `beside`: {file: its text}, not edited."""
        d = Path(tempfile.mkdtemp(dir=self.tmp))
        for f in changed:
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        for f, t in (beside or {}).items():
            (d / f).write_text(t)
        (d / "cap").mkdir()
        (d / "cap" / "cwd").write_text(f"{d}\n")
        (d / "cap" / "env").write_text("ONLY=here\0")
        (d / "exe").write_text('#!/bin/sh\n[ "$ONLY" = here ] && case "$*" in *--ignored*) ;; *) echo "m::t: test" ;; esac\n')
        (d / "exe").chmod(0o755)
        (d / "exe.d").write_text(f"{d}/exe: {' '.join(binary)}\n\n" + "".join(f"{f}:\n" for f in binary) + "# env-dep:X\n")
        (d / "fake-exe.d").write_text(f"{d}/fake-exe: \n\n" + "".join(f"{f}:\n" for f in changed))
        (d / "fake").write_text(fake.replace("@D@", str(d)))
        (d / "bins").write_text(f"{d}/exe\t{d}/cap{own and chr(9) + own}\n" if binary else "")
        (d / "a").mkdir(exist_ok=True)
        (d / "a" / "Cargo.toml").write_text(toml)
        (d / "meta").write_text(json.dumps({"packages": [{"name": "a", "manifest_path": str(d / "a" / "Cargo.toml"), "targets": [
            {"kind": [k], "name": n, "src_path": str(d / "a" / s), "test": True, **more} for k, n, s, more in targets]}]}))
        for name, rows in (("ran", ran), ("left", left), ("scoped", [(c,) for c in scoped])):
            (d / name).write_text("".join("\t".join(r) + "\n" for r in rows))
        prog = (HERE / "bar.sh").read_text().split("edited_targets_py='", 1)[1].split("\n'\n", 1)[0]
        (d / "changed").write_text("".join(f"coral/{f}\n" for f in [*changed, "a/tests/gone.rs"]))
        r = subprocess.run([sys.executable, "-c", prog, str(d / "meta"), str(d), "coral/", *(str(d / n) for n in ("ran", "left", "scoped")),
                            str(HERE), str(d / "bins"), str(d / "fake")],
                           capture_output=True, text=True, env={**os.environ, "BAR_CHANGED_FILE": str(d / "changed"), "BAR_HEAD": self.HEAD, "CORAL_PR_BODY": body})
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        return r.stdout.splitlines()

    LIB = ("lib", "a", "src/lib.rs", {})
    HEAD = "c0ffee" + "0" * 34

    def test_each_kind_of_edited_target_is_asked_for_and_accepted_once_it_ran(self):
        for target, f in ((self.LIB, "a/src/deep/unit.rs"), (("bin", "a", "src/main.rs", {}), "a/src/part.rs"),
                          (("bin", "tool", "src/bin/tool.rs", {}), "a/src/bin/tool.rs"),
                          (("bin", "tool", "src/bin/tool/main.rs", {}), "a/src/bin/tool/part.rs"),
                          (("test", "it", "tests/it.rs", {}), "a/tests/it.rs"),
                          (("test", "dir", "tests/dir/main.rs", {}), "a/tests/dir/part.rs"),
                          (("test", "row", "checks/row.rs", {}), "a/checks/row.rs")):  # a [[test]] row with its own path
            with self.subTest(f=f):
                k, n = target[:2]
                self.assertEqual(self.edited([target], [f]), [f"missing\ta/{n} ({f})"])
                self.assertEqual(self.edited([target], [f], ran=[("a", k, n)]), [])

    def test_a_file_cargo_would_find_is_asked_for_when_the_metadata_misses_it(self):
        lost = ", which cargo metadata does not list"
        self.assertEqual(self.edited([self.LIB], ["a/tests/it.rs"]), [f"missing\ta/it (a/tests/it.rs){lost}"])
        self.assertEqual(self.edited([self.LIB], ["a/tests/dir/main.rs", "a/tests/dir/part.rs"]), [f"missing\ta/dir (a/tests/dir/main.rs){lost}"])
        self.assertEqual(self.edited([self.LIB], ["a/src/bin/tool.rs"], ran=[("a", "lib", "a")]), [f"missing\ta/tool (a/src/bin/tool.rs){lost}"])

    def test_what_holds_no_test_target_is_not_asked_for(self):
        self.assertEqual(self.edited([self.LIB], ["a/tests/common/mod.rs", "a/build.rs", "a/tests/data.txt", "b/tests/it.rs"]), [])
        self.assertEqual(self.edited([("test", "it", "tests/it.rs", {"test": False}), ("example", "e", "examples/e.rs", {"test": False})],
                                     ["a/tests/it.rs", "a/examples/e.rs"]), [])

    def test_a_target_left_to_main_is_named_with_its_reason(self):
        it = ("test", "it", "tests/it.rs", {})
        self.assertEqual(self.edited([it], ["a/tests/it.rs"], left=[("a", "test", "it", "its own job")]), ["left\ta/it (a/tests/it.rs): its own job"])
        self.assertEqual(self.edited([(*it[:3], {"required-features": ["x"]})], ["a/tests/it.rs"]), ["left\ta/it (a/tests/it.rs): needs features x"])
        self.assertEqual(self.edited([self.LIB], ["a/src/x.rs"], scoped=["a"]), ["left\ta/a (a/src/x.rs): its crate runs in part here"])
        self.assertEqual(self.edited([it], ["a/tests/it.rs"], scoped=["a"]), ["missing\ta/it (a/tests/it.rs)"])  # its edited tests do run here
        own_main = ("test", "walk", "tests/walk/main.rs", {})  # the fake driver's walks have a main of their own
        for toml, says in (('[[test]]\nname = "walk"\nharness = false\n', "left\ta/walk (a/tests/walk/drive.rs): a program with a main of its own, which its job on main starts"),
                           ('[[test]]\nname = "walk"\n', "missing\ta/walk (a/tests/walk/drive.rs)")):  # control: with the harness it runs here
            self.assertEqual(self.edited([own_main], ["a/tests/walk/drive.rs"], scoped=["a"], toml=toml), [says])

    T = "#[test]\nfn t() {}\n"

    def test_a_shared_module_with_tests_is_asked_for_by_file(self):
        f = "a/tests/common/mod.rs"
        self.assertEqual(self.edited([self.LIB], [f], text=self.T, binary=["a/tests/it.rs", f]), [])
        self.assertRegex(" ".join(self.edited([self.LIB], [f], text=self.T, binary=["a/tests/it.rs"])), "^missing\ta/tests/common/mod.rs: it holds tests")

    def test_a_file_under_the_fake_driver_cfg_that_did_not_run_is_refused(self):  # else a new file says ok of 0 tests
        it, f = ("test", "it", "tests/it.rs", {}), "a/tests/it.rs"
        text = "#![cfg(coral_fake_driver)]\n#[test]\nfn faked() {}\n"  # the binary of the plain build lists `t` alone
        run = dict(ran=[("a", "test", "it")], text=text, binary=[f])
        for fake in ("", "fake-driver: left: edited themselves, and over 120 s with the others by their own times: it\n"):
            got = self.edited([it], [f], fake=fake, **run)
            self.assertEqual((len(got), got[0].split(",")[0]), (1, f"missing\ta/it ({f}): NOT RUN"))
            self.assertIn(f"`bash coral/tests/fake-driver/run.sh --edited coral/{f}`", got[0])
        for red in ("FAILED: the build", "CUT: the build was stopped"):  # that step makes the lane red itself
            self.assertEqual(self.edited([it], [f], fake=f"fake-driver: {red}\n", **run),
                             [f"left\ta/it ({f}): it needs cfg(coral_fake_driver), and that step did not come to its end"])
        self.assertEqual(self.edited([it], [f], fake=f"     Running {f} (@D@/fake-exe)\ntest faked ... ok\n", **run), [])  # it ran in the lane's fake-driver step
        got = self.edited([it], [f], fake=f"     Running {f} (@D@/fake-exe)\ntest faked ... ignored\n", **{**run, "text": text.replace("fn", "#[ignore]\nfn")})
        self.assertEqual(got, [f"ignored\t{f}: faked"])

    def test_a_run_in_the_pool_that_the_text_names_counts_at_this_head_alone(self):
        it, f = ("test", "it", "tests/it.rs", {}), "a/tests/it.rs"
        run = dict(ran=[("a", "test", "it")], text="#![cfg(coral_fake_driver)]\n#[test]\nfn faked() {}\n", binary=[f])
        line = f"edited-tests-ran: coral/a/tests/other.rs coral/{f} at {self.HEAD}, log run-7.log"
        self.assertEqual(self.edited([it], [f], body=f"Why.\n\n{line}\r\nbar: now\n", **run),
                         [f"left\ta/it ({f}): it needs cfg(coral_fake_driver); by the text of the request it ran in the pool at this head (log run-7.log)"])
        for body in (line.replace(self.HEAD, "d" * 40), line.replace(self.HEAD, self.HEAD[:12]), line.replace(f, "a/tests/it2.rs"),
                     line.split(", log")[0], f"> {line}"):
            with self.subTest(body):
                self.assertRegex(self.edited([it], [f], body=body, **run)[0], "^missing\t.*NOT RUN")

    def test_a_program_of_the_fake_driver_with_its_own_main_is_asked_for(self):
        """Its crate runs in part, so the plain build starts none of its programs, so the row must not say that main does."""
        it, f = ("test", "serve", "tests/serve.rs", {}), "a/tests/serve.rs"
        toml = '[[test]]\nname = "serve"\nharness = false\n'
        text = "#[cfg(coral_fake_driver)]\nfn main() { drive() }\n#[cfg(not(coral_fake_driver))]\nfn main() {}\n"
        run = dict(scoped=["a"], text=text, toml=toml)
        self.assertRegex(" ".join(self.edited([it], [f], **run)), rf"^missing\ta/serve \({f}\): NOT RUN")
        self.assertEqual(self.edited([it], [f], fake=f"     Running {f} (@D@/fake-exe)\nrunning 1 test\n", **run), [])
        # The walk of a step on a card: no job starts it, and an edit of it is not refused.
        walk = ("test", "walk", "tests/walk/main.rs", {})
        text = "#[cfg(all(coral_graph_probe, coral_fake_driver))]\nmod cases;\n#[cfg(not(coral_graph_probe))]\nfn main() {}\n"
        got = self.edited([walk], ["a/tests/walk/main.rs"], scoped=["a"], text=text, toml=toml.replace("serve", "walk"))
        self.assertEqual(got, ["left\ta/walk (a/tests/walk/main.rs): only compiled; run by hand on a card (coral_graph_probe), no job starts it"])

    def test_a_file_in_the_folder_of_a_test_file_counts_as_that_target(self):
        root, f = ("test", "it", "tests/it.rs", {}), "a/tests/it/cases.rs"
        gate, plain = "#![cfg(coral_fake_driver)]\nmod cases;\n", "//! Not under coral_fake_driver.\nmod cases;\n"
        toml = '[[test]]\nname = "it"\nharness = false\n'
        own_main = '#[cfg(coral_fake_driver)]\n#[path = "it/cases.rs"]\nmod cases;\n#[cfg(not(coral_fake_driver))]\nfn main() {}\n'
        ran, fake = [("a", "test", "it")], "     Running a/tests/it.rs (@D@/fake-exe)\ntest t ... ok\n"
        body = f"edited-tests-ran: coral/{f} at {self.HEAD}, log run-7.log"
        for name, text, toml, more in (("no test inside, own main", "fn drive() {}\n", toml, {"text_of": own_main}), ("tests inside, its crate runs in part", self.T, "", {"text_of": gate, "scoped": ["a"]}),
                                       ("tests inside, its crate runs whole", self.T, "", {"text_of": gate})):
            with self.subTest(name):
                run = dict(ran=ran, text=text, toml=toml, binary=["a/tests/it.rs"], beside={"a/tests/it.rs": more.pop("text_of")}, **more)
                got = self.edited([root], [f], **run)
                self.assertRegex(" ".join(got), rf"^missing\ta/it \({f}\): NOT RUN")
                self.assertEqual(self.edited([root], [f], fake=fake, **run), [])
                self.assertRegex(" ".join(self.edited([root], [f], body=body, **run)), r"^left\t.*\(log run-7.log\)$")
        # controls: a target that needs no flag, though its text has the word, ran as it is
        self.assertEqual(self.edited([root], [f], ran=ran, text=self.T, binary=["a/tests/it.rs", f], beside={"a/tests/it.rs": plain}), [])
        self.assertEqual(self.edited([root], [f], text=self.T, beside={"a/tests/it.rs": plain}), [f"missing\ta/it ({f})"])

    def test_an_empty_main_without_the_fake_driver_cfg_is_no_run(self):
        it, f = ("test", "it", "tests/it.rs", {}), "a/tests/it.rs"
        toml = '[[test]]\nname = "it"\nharness = false\n'
        text = "#[cfg(coral_fake_driver)]\nfn main() { drive() }\n#[cfg(not(coral_fake_driver))]\nfn main() {}\n"
        run = dict(ran=[("a", "test", "it")], binary=[f])
        self.assertRegex(" ".join(self.edited([it], [f], text=text, toml=toml, **run)), rf"^missing\ta/it \({f}\): NOT RUN")
        self.assertEqual(self.edited([it], [f], text="fn main() { drive() }\n", toml=toml, **run), [])  # control: a program that runs here
        self.assertEqual(self.edited([it], [f], text=text, toml=toml, fake=f"     Running {f} (@D@/fake-exe)\nrunning 1 test\n", **run), [])  # and one that ran under the cfg
        lib = dict(ran=[("a", "lib", "a")], binary=["a/src/lib.rs"], text=self.T)
        self.assertEqual(self.edited([self.LIB], ["a/src/lib.rs"], scoped=["a"], **lib), ["left\ta/src/lib.rs: its crate runs in part here"])
        self.assertEqual(self.edited([self.LIB], ["a/src/lib.rs"], **lib), [])  # control: its crate runs whole

    def test_tests_that_a_macro_names_are_asked_for_by_file_alone(self):
        text = "macro_rules! m { ($f:ident) => { #[test] fn $f() {} } }\nm!(x);\n"
        self.assertEqual(self.edited([self.LIB], ["a/src/x.rs"], ran=[("a", "lib", "a")], text=text, binary=["a/src/x.rs"]), [])
        self.assertEqual(len(self.edited([self.LIB], ["a/src/x.rs"], ran=[("a", "lib", "a")], text=text)), 1)

    def test_a_file_that_only_a_binary_left_to_main_holds_is_named_and_not_refused(self):
        f, eg = "a/examples/eg/served_tests.rs", ("example", "eg", "examples/eg.rs", {"test": False})
        why = {"own": "its own job"}
        self.assertEqual(self.edited([eg], [f], text=self.T, binary=[f], **why), [f"left\t{f}: its own job"])
        self.assertEqual(self.edited([eg], [f], text=self.T, binary=[f]), [])  # it ran
        self.assertEqual(self.edited([eg], [f], text=self.T, scoped=["a"]), [f"left\t{f}: its crate runs in part here"])
        gated = ("test", "it", "tests/it.rs", {"required-features": ["x"]})
        self.assertEqual(self.edited([eg, gated], [f], text=self.T), [f"left\t{f}: a target of its crate needs features"])
        self.assertRegex(self.edited([eg], [f], text=self.T, binary=["a/tests/it.rs"], **why)[0], "^missing")  # control: it holds other files
