#!/usr/bin/env python3
"""replay_sources.py: a list of compared replays is refused for other code than it was compared with, until a line of judged/ says it of each changed file; a comment changes nothing."""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay_sources as r  # noqa: E402

GRAPH, DEVICE, ROCM = "std/drivers/hip/src/graph.rs", "std/backends/gpu/src/device.rs", "std/kernels/mi210/kernels/rocm/closure-files"
AT = "release/replays/mi210/"
CUDA, CLOSURE, AT2 = "std/drivers/cuda/src/graph.rs", "std/kernels/h100/kernels/cuda/closure-files", "release/replays/h100/"
A, B = "a" * 40, "b" * 40


def plan(size: int, commit: str, job: str = "5") -> str:
    """A list's line of a plan of `size` requests."""
    return f"{size} {size} 9 {size:064x} compared {job} {commit}\n"


SAYS, SAYS2 = "std/devices/mi210/vendor.toml", "std/devices/h100/vendor.toml"
OPENS, OPENS2 = AT + "runtime-files.toml", AT2 + "runtime-files.toml"


def vendor(name: str) -> str:
    return f'# words\nvendor = "{name}"\n'


def opens(runtime: str) -> str:
    return f'# words\nruntime_files = "{runtime}"\n'


class ReplaySources(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.files = {GRAPH: "fn end() { hip_end() } // ends it\n", DEVICE: "fn go() {\n    launch()\n}\n", ROCM: "libamdhip64.so 0a\n",
                      SAYS: vendor("hip"), SAYS2: vendor("cuda"), OPENS: opens(ROCM), OPENS2: opens(CLOSURE),
                      AT + "one.txt": "# one\ngpus 1\n" + plan(1, A) + plan(8, A, "6")}
        self.was, self.runtime = self.now(self.files)
        self.files[AT + "programs.txt"] = f"# words\nprogram {A} sources {self.was} runtime {self.runtime}\n"
        self.kept = AT + f"compared/{self.was}.txt"
        self.files[self.kept] = self.lines(self.files)

    @staticmethod
    def now(files: dict[str, str], target: str = "mi210") -> tuple[str, str]:
        return ReplaySources.read(files, target)[:2]

    @staticmethod
    def lines(files: dict[str, str], target: str = "mi210") -> str:
        """What compared/ holds of `files`."""
        return "".join(x + "\n" for x in ReplaySources.read(files, target)[2])

    @staticmethod
    def read(files: dict[str, str], target: str) -> tuple[str, str, list[str]]:
        both = {t: r.Vendor(v, tuple(h.format(v) for h in r.HOMES), "coral/" + f) for t, v, f in (("mi210", "hip", ROCM), ("h100", "cuda", CLOSURE))}
        return r.digests(target, (("coral/" + f, t) for f, t in files.items() if r.is_asked("coral/" + f)), both)

    def judged(self, files: dict[str, str], *paths: str, by: str = "core-m1: #1: the name alone") -> str:
        """The lines that say of each of `paths` that this one of `files` is as good as the compared one."""
        now, was = (dict(x.split(" ") for x in self.lines(f).splitlines()) for f in (files, self.files))
        return "".join(f"judged coral/{p} {now.get('coral/' + p, 'none')} as {was.get('coral/' + p, 'none')} by {by}\n" for p in paths)

    def file(self, files: dict[str, str], *paths: str) -> dict[str, str]:
        """The files of judged/ with those lines."""
        return {AT + "judged/" + r.file_of(p): r.NOTE + "\n" + self.judged(files, p) for p in paths}

    def check(self, files: dict[str, str]) -> list[str]:
        for f, text in files.items():
            (self.d / f).parent.mkdir(parents=True, exist_ok=True)
            (self.d / f).write_text(text)
        return r.check_replay_sources((f, self.d / f) for f in files)

    def changed(self, more: dict[str, str], programs: str = "") -> list[str]:
        """What is found with the files `more`, and the lines `programs` behind the list of programs."""
        return self.check({**self.files, **more, AT + "programs.txt": self.files[AT + "programs.txt"] + programs})

    def test_compared_crate_names(self):
        self.files[GRAPH] = 'fn end() { coral_old::end("coral_new", coral_newer) }'
        del self.files[self.kept]
        digest, runtime = self.now(self.files)
        self.files[AT + "programs.txt"] = f"program {A} sources {digest} runtime {runtime}\n"
        self.files[AT + f"compared/{digest}.txt"] = self.lines(self.files)
        table = "compared coral_old\nrenamed coral_old coral_new\n"
        now = self.files[GRAPH].replace("coral_old::", "coral_new::")
        self.assertEqual(self.changed({GRAPH: now, r.RENAMES: table}), [])
        for code, change, reason in [
            (now.replace("::end", "::start"), "", "compare the plans again"),
            (now.replace('"coral_new"', '"coral_old"'), "", "compare the plans again"),
            (self.files[GRAPH], "", "old identifier coral_old remains"),
            (now, "renamed coral_new coral_old", "both an old and a new name"),
            (now, "renamed coral_other coral_new", "not one to one"),
            (now, "renamed coral_old coral_another", "not one to one"),
            (now, "compared coral_new", "already occurred in compared sources"),
        ]:
            with self.subTest(reason=reason):
                self.assertIn(reason, "\n".join(self.changed({GRAPH: code, r.RENAMES: table + change})))

    def test_the_compared_tree_passes_and_so_does_another_comment_or_layout(self):
        self.assertEqual(self.check(self.files), [])
        self.assertEqual(self.changed({GRAPH: "// other words\nfn end() {\n    hip_end()\n}\n"}), [])
        # A test file, and one that is on no list, are no part of what makes a graph.
        for f in ("std/drivers/hip/src/hipblaslt/tests.rs", "std/backends/gpu/src/device/tests.rs", "std/backends/gpu/src/capture.rs"):
            self.assertEqual(self.changed({f: "fn more() {}\n"}), [], f)

    def test_control_a_new_file_of_the_drivers_common_part_is_refused_until_a_list_names_it(self):
        """Code that moves into a new file there would leave the list of what is compared, and nothing would say so."""
        home = "std/drivers/ffi/src/"
        for new in ("fresh.rs", "checks/fresh.rs", "mem/fresh.rs", "contests.rs"):
            found = self.changed({home + new: "fn call() {}\n"})
            self.assertEqual(len(found), 1, found)
            self.assertTrue(found[0].startswith(f"{home}{new}: replay-sources: a file of the drivers' common part that is on no list."), found)
            with unittest.mock.patch.dict(r.NOT_COMPARED, {new.removesuffix(".rs"): "a reason"}):
                self.assertEqual(self.changed({home + new: "fn call() {}\n"}), [])
        for test in ("tests.rs", "blob_tests.rs", "tests/fresh.rs", "mem/tests.rs"):
            self.assertEqual(self.changed({home + test: "fn call() {}\n"}), [], test)

    def test_each_file_of_the_drivers_common_part_is_on_one_list(self):
        """In this tree: each is compared or named with a reason, never both, and no reason is of a file that is gone."""
        ws = HERE.parent
        there = {p.relative_to(ws).as_posix() for p in (ws / "std/drivers/ffi/src").rglob("*.rs")}
        self.assertGreater(len(there), 40)
        self.assertEqual(r.on_no_list(there), [])
        named = {f"std/drivers/ffi/src/{f}.rs" for f in r.NOT_COMPARED}
        self.assertEqual(named - there, set(), "gone")
        self.assertEqual([f for f in sorted(named) if r.needs_sign.REPLAY_PATHS.search("coral/" + f)], [], "compared too")
        self.assertEqual([f for f, why in r.NOT_COMPARED.items() if len(why.split()) < 5], [], "no reason")

    def test_control_a_changed_line_a_new_file_and_a_gone_file_are_refused_by_list_file_and_digests(self):
        more = "std/backends/gpu/src/device/more.rs"
        launch = "std/drivers/ffi/src/runtime/cluster.rs"  # a part of a split file, of which the list names runtime.rs alone
        for name, files, path in (("a line", {**self.files, GRAPH: "fn end() { hip_end_other() }\n"}, GRAPH), ("a part of runtime.rs", {**self.files, launch: "fn launch_attrs() {}\n"}, launch),
                                  ("gone", {f: t for f, t in self.files.items() if f != DEVICE}, DEVICE),
                                  ("new", {**self.files, more: "fn more() {}\n"}, more)):
            with self.subTest(name):
                got, (_, _, now, _, was, *_) = self.check(files), self.judged(files, path).split()[:7] + [""]
                self.assertEqual(len(got), 1, got)
                self.assertTrue(got[0].startswith(f"{AT}one.txt: replay-sources: compared (by {A}) with coral/{path} {was}, and this tree's is {now}: "), got)
                self.assertEqual(self.check({**files, **self.file(files, path)}), [])

    def test_a_changed_file_has_a_file_of_its_own_for_its_line(self):
        both = {**self.files, GRAPH: "fn end() { hip_end_other() }\n", DEVICE: "fn go() {\n    launch_other()\n}\n"}
        one, two = self.file(both, GRAPH), self.file(both, DEVICE)
        self.assertEqual(list(one), [AT + "judged/std__drivers__hip__src__graph.rs.txt"])
        self.assertEqual(self.check({**both, **one, **two}), [])
        for left, missing in ((one, DEVICE), (two, GRAPH)):
            got = self.check({**both, **left})
            self.assertEqual([missing in g for g in got], [True], got)

    def test_control_a_line_holds_for_that_file_alone_and_from_the_compared_one(self):
        new, other = ({**self.files, GRAPH: f"fn end() {{ hip_end_{x}() }}\n"} for x in ("other", "third"))
        line, third = self.judged(new, GRAPH), self.judged(other, GRAPH)
        step = f"judged coral/{GRAPH} {third.split()[2]} as {line.split()[2]} by core-m1: #2: a small step more\n"
        stale, bare = "say it of this tree, from the compared file on", f"{AT}one.txt: replay-sources: compared (by {A}) with coral/{GRAPH} "
        name = AT + "judged/" + r.file_of(GRAPH)
        for case, files, lines, why in (
            ("another change of the file", other, line, [stale, bare]),
            ("a tree that was compared", self.files, line, [f"coral/{GRAPH} is the compared file again: take the line out"]),
            ("a chain, whose last step rests on a judged one", other, line + step, [stale, stale, bare]),
            ("from a digest that nobody compared", new, line.replace(" as ", " as 0").replace(line.split()[4], line.split()[4][1:]), [stale, bare]),
            ("of another file", new, line.replace(GRAPH, DEVICE), ["whose file is " + r.file_of(DEVICE), "is the compared file again", bare]),
            ("without a reason", new, line.split(" by ")[0] + " by core-m1:\n", ["a line of another form", bare]),
            ("without the pull request's number", new, line.replace("#1", "one"), ["a line of another form", bare]),
            ("twice", new, line + line.replace("alone", "again"), [f"coral/{GRAPH} has the same line twice"]),
            ("the form for a whole tree", new, f"judged {self.now(new)[0]} as {self.was} by core-m1: #1: all of it\n", ["a line of another form", bare]),
        ):
            with self.subTest(case):
                got = self.check({**files, name: r.NOTE + "\n" + lines})
                self.assertEqual(len(got), len(why), got)
                for g, w in zip(got, why):
                    self.assertIn(w, g)

    def test_control_a_file_of_lines_begins_with_what_nobody_signs(self):
        new = {**self.files, GRAPH: "fn end() { hip_end_other() }\n"}
        for text in (self.judged(new, GRAPH), "# words\n" + self.judged(new, GRAPH), self.judged(new, GRAPH) + r.NOTE + "\n"):
            got = self.check({**new, AT + "judged/" + r.file_of(GRAPH): text})
            self.assertEqual(["its first line is not" in g for g in got], [True], got)
        got = self.check({**self.files, AT + "judged/" + r.file_of(GRAPH): r.NOTE + "\n"})
        self.assertEqual(["it judges nothing: take the file out" in g for g in got], [True], got)

    def test_a_move_needs_its_line_and_no_reader(self):
        """Two compared files at another place, which is on the list of such files too; one of them changed as well."""
        to = "std/drivers/hip/src/graph/end.rs"
        moved = {f if f != GRAPH else to: t for f, t in self.files.items()}
        was = self.judged(self.files, GRAPH).split()[2]
        line, name = f"moved coral/{GRAPH} coral/{to} {was}\n", AT + "judged/" + r.file_of(GRAPH)
        got = self.check({**moved, AT + "judged/" + r.file_of(to): r.NOTE + "\n" + line})
        self.assertEqual(["whose file is " + r.file_of(GRAPH) in g for g in got], [True], got)
        (self.d / AT / "judged" / r.file_of(to)).unlink()
        self.assertEqual(len(self.check(moved)), 2)  # one file gone, one new
        self.assertEqual(self.check({**moved, name: r.NOTE + "\n" + line}), [])
        changed = {**moved, to: "fn end() { hip_end_other() }\n"}
        now = self.judged(changed, to).split()[2]
        judged = f"judged coral/{to} {now} as {was} by core-m1: #1: the name alone\n"
        got = self.check({**changed, name: r.NOTE + "\n" + line})
        self.assertEqual([f"with coral/{to} {was}, and this tree's is {now}" in g for g in got], [True], got)
        self.assertEqual(self.check({**changed, name: r.NOTE + "\n" + line + judged}), [])
        # To a place that the list of such files does not see, a file would leave the check for good.
        hidden = "std/backends/gpu/src/capture.rs"
        got = self.check({**{f if f != GRAPH else hidden: t for f, t in self.files.items()}, name: r.NOTE + "\n" + line.replace(to, hidden)})
        self.assertEqual(len(got), 3, got)
        self.assertIn("no file that is compared (REPLAY_PATHS of needs_sign.py) is of the vendor hip", got[0])  # it was the driver's only one here
        self.assertIn(f"went to coral/{hidden} in this tree: take the line out", got[1])
        self.assertIn(f"with coral/{GRAPH} {was}, and this tree's is none", got[2])
        for case, files, text, n in (("the old place is still there", {**moved, GRAPH: self.files[GRAPH]}, line, 2), ("other bytes were compared", moved, line.replace(was, "0" * 64), 3),
                                     ("from a file that was never there", moved, line.replace(GRAPH, "std/drivers/hip/src/lib.rs"), 4)):
            with self.subTest(case):
                got = self.check({**files, name: r.NOTE + "\n" + text})
                self.assertEqual(len(got), n, got)
                self.assertTrue(any("take the line out" in g for g in got), got)

    def test_control_too_many_changed_files_ask_for_a_card_and_moves_do_not_count(self):
        def tree(n: int) -> dict[str, str]:
            files = {**self.files, **{f"std/backends/gpu/src/device/m{i:02}.rs": f"fn m{i}() {{}}\n" for i in range(n)}}
            return files | self.file(files, *(f for f in files if "/device/m" in f))
        said = " ".join((HERE.parent / AT / "README.md").read_text().split())
        self.assertIn(f"At most {r.MOST_CHANGED} changed files behind one comparison are judged; the others are owed", said)
        row = (HERE.parent / "trust/assumptions/graph-faithful-replay.md").read_text()
        self.assertIn(f"at most {r.MOST_CHANGED} files may be judged behind one comparison; the others are owed", row)
        self.assertEqual(self.check(tree(r.MOST_CHANGED)), [])
        got = self.check(tree(r.MOST_CHANGED + 1))
        self.assertEqual(len(got), 1, got)
        self.assertIn(f"{r.MOST_CHANGED + 1} files changed since {A} compared, and at most {r.MOST_CHANGED} may be judged by reading: compare the plans again on a card", got[0])
        to = "std/drivers/hip/src/graph/end.rs"
        full = {f if f != GRAPH else to: t for f, t in tree(r.MOST_CHANGED).items()}
        full[AT + "judged/" + r.file_of(GRAPH)] = r.NOTE + f"\nmoved coral/{GRAPH} coral/{to} {self.judged(self.files, GRAPH).split()[2]}\n"
        self.assertEqual(self.check(full), [])

    def test_the_collectives_count_for_a_list_of_more_gpus_and_for_none_of_one(self):
        coll, bands = "std/backends/cuda/src/nccl.rs", "std/drivers/cuda/src/nccl/env.rs"
        base = {GRAPH: "fn hip() {}\n", CUDA: "fn end() {}\n", coll: "const TWO: u8 = 2;\n", bands: "const ENV: u8 = 0;\n", ROCM: "libamdhip64.so 0a\n", CLOSURE: "libcuda.so 0b\n",
                SAYS: vendor("hip"), SAYS2: vendor("cuda"), OPENS: opens(ROCM), OPENS2: opens(CLOSURE)}
        sources, runtime = self.now(base, "h100")
        rows, two_gpus = "gpus 1\n" + plan(1, A), "gpus 2\n" + plan(1, A)
        kept = {AT2 + "programs.txt": f"program {A} sources {sources} runtime {runtime}\n", AT2 + f"compared/{sources}.txt": self.lines(base, "h100")}
        changed = {coll: "const TWO: u8 = 2;\nconst FOUR: u8 = 4;\n", bands: "const ENV: u8 = 1;\n"}
        alone = {**base, **kept, AT2 + "one-gpu.txt": rows, AT2 + "deepseek-one-gpu.txt": rows}
        self.assertEqual(self.check(alone), [])
        self.assertEqual(self.check({**alone, **changed}), [])
        # controls: another file of the same driver is asked, and a list of two GPUs asks for the collectives of both crates
        self.assertIn("std/drivers/cuda/src/graph.rs", " ".join(self.check({**alone, **changed, CUDA: "fn end() { other() }\n"})))
        # the number of GPUs is the list's own word, whatever its file is called
        two = " ".join(self.check({**alone, **changed, AT2 + "more-one-gpu.txt": two_gpus}))
        self.assertTrue(coll in two and bands in two, two)

    def test_control_a_list_without_its_gpus_or_with_a_line_that_names_no_comparison_is_refused(self):
        self.assertEqual(self.changed({}), [])
        one, form = AT + "one.txt", "a line that names no plan compared by a job of a card: "
        for text, says in (("# one\n" + plan(1, A), "a list says `gpus <n>` first"), ("gpus 1\n", "one at least"), ("gpus 0\n" + plan(1, A), "a list says `gpus <n>` first"),
                           ("gpus 1\n" + plan(1, A) + f"garbage {A}\n", form + f"`garbage {A}`"), ("gpus 1\n" + plan(1, A, "made-up-5"), form),
                           ("gpus 1\n" + plan(1, A) + plan(1, A, "6"), "is there twice")):
            with self.subTest(text):
                got = self.changed({one: text})
                self.assertTrue(any(g.startswith(one) and says in g for g in got), got)

    def test_control_the_list_of_the_compared_files_can_say_nothing_else(self):
        new = {**self.files, GRAPH: "fn end() { hip_end_other() }\n"}
        forged = {**new, self.kept: self.lines(new)}
        got = self.check(forged)
        self.assertEqual(len(got), 2, got)
        self.assertIn(f"{self.kept}: replay-sources: its SHA-256 is {self.now(new)[0]}, not its name", got[0])
        self.assertIn("does not say which files those were", got[1])
        self.assertIn("does not say which files those were", self.check({f: t for f, t in new.items() if f != self.kept})[0])
        text = "words\n"
        got = self.check({**self.files, AT + f"compared/{r.sha(text)}.txt": text})
        self.assertEqual(["no program of" in g for g in got], [True], got)

    def repository(self) -> Path:
        """The files of this test in a repository of their own, committed."""
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        root = Path(t.name)
        self.write(root, self.files)
        self.git(root, "init", "-q", "-b", "main")
        self.commit(root)
        return root

    @staticmethod
    def write(root: Path, files: dict[str, str]) -> None:
        for f, text in files.items():
            (root / "coral" / f).parent.mkdir(parents=True, exist_ok=True)
            (root / "coral" / f).write_text(text)

    @staticmethod
    def git(root: Path, *args: str) -> int:
        return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com", *args], capture_output=True).returncode

    def commit(self, root: Path) -> None:
        self.assertEqual((self.git(root, "add", "-A"), self.git(root, "commit", "-qm", "x")), (0, 0))

    def found(self, root: Path) -> list[str]:
        return r.check_replay_sources((str(p.relative_to(root / "coral")), p) for p in (root / "coral").rglob("*") if p.is_file())

    def test_the_command_writes_the_lines_that_the_check_asks_for(self):
        root = self.repository()
        folder = root / "coral" / AT / "judged"
        judge = lambda why: r.write_judged(root / "coral", "mi210", "core-m1", why)  # noqa: E731
        self.write(root, {GRAPH: "fn end() { hip_end_other() }\n", DEVICE: "fn go() { launch_other() }\n"})
        self.assertEqual(len(self.found(root)), 2)
        self.assertEqual(judge("#1: the names alone"), ["coral/" + DEVICE, "coral/" + GRAPH])
        self.assertEqual(self.found(root), [])
        # The next change of one of them: its line is written anew, the other's stays.
        kept = (folder / r.file_of(DEVICE)).read_text()
        self.write(root, {GRAPH: "fn end() { hip_end_third() }\n"})
        self.assertEqual(judge("#1, #2: both names of the end"), ["coral/" + GRAPH])
        self.assertEqual((self.found(root), (folder / r.file_of(DEVICE)).read_text()), ([], kept))
        self.assertEqual((folder / r.file_of(GRAPH)).read_text().count("\njudged "), 1)
        # A move: its own command, no reader. Then the file as it was: its line goes.
        to = "std/backends/gpu/src/device/go.rs"
        self.write(root, {GRAPH: self.files[GRAPH], DEVICE: self.files[DEVICE]})
        (root / "coral" / to).parent.mkdir(parents=True)
        (root / "coral" / DEVICE).rename(root / "coral" / to)
        self.assertEqual(r.write_judged(root / "coral", "mi210"), ["coral/" + to])
        self.assertEqual((self.found(root), [p.name for p in folder.iterdir()]), ([], [r.file_of(DEVICE)]))
        self.write(root, {to: "fn go() { launch_other() }\n"})
        self.assertEqual(judge("#3: the name alone"), ["coral/" + to])
        self.assertEqual(self.found(root), [])
        self.assertEqual([x.split(" ")[0] for x in (folder / r.file_of(DEVICE)).read_text().splitlines()], ["#", "moved", "judged"])
        for bad in (("a b", "#1"), ("a", "no number")):
            with self.assertRaises(SystemExit):
                r.write_judged(root / "coral", "mi210", *bad)

    def owed(self, *paths: str, why: str = "#5") -> dict[str, str]:
        """The files of judged/ that say of each of `paths` that a card owes a comparison."""
        was = dict(x.split(" ") for x in self.lines(self.files).splitlines())
        return {AT + "judged/" + r.file_of(p): r.NOTE + f"\nowed coral/{p} as {was.get('coral/' + p, 'none')} since {B}: {why}\n" for p in paths}

    def test_a_file_that_a_card_owes_lands_and_is_said_aloud(self):
        new, more = {**self.files, GRAPH: "fn end() { hip_end_other() }\n"}, "std/backends/gpu/src/device/more.rs"
        self.assertEqual(self.check({**new, **self.owed(GRAPH)}), [])
        with unittest.mock.patch("builtins.print") as told:
            # the same line stands for each later change of the file, for one that is gone and for one that is new
            self.assertEqual(self.check({**self.files, GRAPH: "fn end() { hip_end_third() }\n", more: "fn more() {}\n", **self.owed(GRAPH, more)}), [])
        said = " ".join(str(c.args[0]) for c in told.call_args_list)
        for x in ("is OWED for 2 files", B[:12], "coral/" + GRAPH, "coral/" + more, "no reader judged it"):
            self.assertIn(x, said)
        (self.d / DEVICE).unlink()
        self.assertEqual(self.check({**{f: t for f, t in self.files.items() if f != DEVICE}, **self.owed(DEVICE)}), [])

    def test_control_nothing_is_owed_in_silence_or_for_nothing(self):
        new, name = {**self.files, GRAPH: "fn end() { hip_end_other() }\n"}, AT + "judged/" + r.file_of(GRAPH)
        line = self.owed(GRAPH)[name]
        bare = f"{AT}one.txt: replay-sources: compared (by {A}) with coral/{GRAPH} "
        for case, files, text, why in (
            ("a changed file without a line", new, None, [bare]),
            ("the compared file", self.files, line, ["nothing is owed for coral/" + GRAPH]),
            ("another file than was compared", new, line.replace(" as ", " as 0").replace(line.split(" as ")[1][:64], line.split(" as ")[1][1:64]), ["nothing is owed for", bare]),
            ("of another file", new, line.replace(GRAPH, DEVICE), ["whose file is", "nothing is owed for coral/" + DEVICE, bare]),
            ("judged and owed", new, line + self.judged(new, GRAPH), ["is judged and owed"]),
            ("without the pull request's number", new, line.replace("#5", "five"), ["a line of another form", bare]),
            ("without the commit", new, line.replace(f" since {B}", ""), ["a line of another form", bare]),
            ("twice", new, line + line.split("\n")[1] + " again\n", ["has the same line twice"]),
        ):
            with self.subTest(case):
                (self.d / name).unlink(missing_ok=True)
                got = self.check({**files, **({name: text} if text else {})})
                self.assertEqual(len(got), len(why), got)
                for g, w in zip(got, why):
                    self.assertIn(w, g)

    def test_what_is_owed_does_not_count_among_the_judged(self):
        more = [f"std/backends/gpu/src/device/m{i:02}.rs" for i in range(r.MOST_CHANGED + 3)]
        files = {**self.files, **{f: f"fn m{i}() {{}}\n" for i, f in enumerate(more)}}
        judged, owed = more[:r.MOST_CHANGED], more[r.MOST_CHANGED:]
        self.assertEqual(self.check({**files, **self.file(files, *judged), **self.owed(*owed)}), [])
        got = self.check({**files, **self.file(files, *judged, owed[0]), **self.owed(*owed[1:])})
        self.assertEqual([f"{r.MOST_CHANGED + 1} files changed since" in g and "--owe" in g for g in got], [True], got)

    def test_the_command_writes_what_is_owed(self):
        root = self.repository()
        folder, owe = root / "coral" / AT / "judged", lambda: r.write_owed(root / "coral", "mi210", "#7: two ways of the end", B)
        owed = lambda: [(p, c) for (p, *_), c in r.judged_now(root / "coral", "mi210").owed.items()]  # noqa: E731
        self.assertEqual((owe(), owed()), ([], []))
        self.write(root, {GRAPH: "fn end() { hip_end_other() }\n", DEVICE: "fn go() { launch_other() }\n"})
        r.write_judged(root / "coral", "mi210", "core-m1", "#1: the names alone")
        self.assertEqual(owed(), [])  # judged is not owed
        self.write(root, {GRAPH: "fn end() { hip_end_third() }\n"})  # its reader's line is of another text now
        self.assertEqual(owe(), ["coral/" + GRAPH])
        self.assertEqual(self.found(root), [])
        self.assertEqual([x.split(" ")[0] for x in (folder / r.file_of(GRAPH)).read_text().splitlines()], ["#", "owed"])
        self.assertEqual(owed(), [("coral/" + GRAPH, B)])
        # No reader's line takes the place of what is owed by itself, and a further change needs none.
        self.assertEqual(r.write_judged(root / "coral", "mi210", "core-m1", "#8: all of it"), [])
        self.write(root, {GRAPH: "fn end() { hip_end_fourth() }\n"})
        self.assertEqual((owe(), self.found(root)), ([], []))
        # More judged than may be: all of them are owed, and each is.
        more = {f"std/backends/gpu/src/device/m{i:02}.rs": f"fn m{i}() {{}}\n" for i in range(r.MOST_CHANGED)}
        self.write(root, more)
        r.write_judged(root / "coral", "mi210", "core-m1", "#9: new")
        self.assertEqual(len(self.found(root)), 1)
        self.assertEqual(len(owe()), r.MOST_CHANGED + 1)
        self.assertEqual(self.found(root), [])
        with self.assertRaises(SystemExit):
            r.write_owed(root / "coral", "mi210", "no number", B)

    def test_the_coverage_counts_each_changed_file_once_and_never_says_more_than_was_compared(self):
        root, new = self.repository(), {GRAPH: "fn end() { hip_end_other() }\n", DEVICE: "fn go() { launch_other() }\n"}
        none = "h100: no comparison is on record. This version was not compared on this GPU"
        same = f"mi210: 0 of the files that decide what a captured graph does changed since the comparison (by the program of {A[:12]}): 0 judged by reading, 0 that nobody compared or read"
        got = r.coverage(root / "coral")
        self.assertEqual(got[0], none)
        self.assertTrue(got[1].startswith(same + ". The code that captures and launches is the compared one"), got[1])
        self.assertIn("no other part of this version was tried on this GPU", got[1])
        self.write(root, {**new, **self.file({**self.files, **new}, DEVICE)})
        whole = ". This version as a whole was not compared on this GPU"
        said = same.replace("mi210: 0", "mi210: 2").replace("): 0 judged by reading, 0", "): 1 judged by reading, 1")
        self.assertEqual(r.coverage(root / "coral")[1], said + "; of 1 no line says since when" + whole, "a changed file without a line counts as unread")
        self.write(root, self.owed(GRAPH))
        self.assertEqual(r.coverage(root / "coral")[1], f"{said}, the oldest since one of {B[:12]} (this clone lacks one of them, so their order is not known){whole}")
        self.commit(root)
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        self.write(root, {f: x.replace(B, head) for f, x in self.owed(GRAPH).items()})
        self.assertRegex(r.coverage(root / "coral")[1], re.escape(said) + rf", the oldest since {head[:7]}\w* 20\S+T\S+{re.escape(whole)}$")
        self.write(root, {ROCM: "libamdhip64.so 0b\n"})
        self.assertTrue(r.coverage(root / "coral")[1].endswith(". The vendor's runtime files are others than then" + whole))

    def test_a_workspace_that_is_the_top_of_its_repository_is_read_alike(self):
        """The public repository, in a folder of any name: the same count, the same lines written, as where the workspace is the folder coral/ of a larger one."""
        changed, got = {GRAPH: "fn end() { hip_end_other() }\n", DEVICE: "fn go() { launch_other() }\n"}, []
        for alone in (False, True):
            root = self.repository()
            ws = root / "coral"
            if alone:
                ws = ws.rename(root / "any-name")
                self.assertEqual((self.git(ws, "init", "-q", "-b", "main"), self.git(ws, "add", "-A"), self.git(ws, "commit", "-qm", "x")), (0, 0, 0))
            for f, text in changed.items():
                (ws / f).write_text(text)
            first = r.coverage(ws)
            wrote = r.write_judged(ws, "mi210", "core-m1", "#1: the names alone")
            got.append((first, wrote, r.coverage(ws), {q.name: q.read_text() for q in (ws / AT / "judged").iterdir()}, r.since_compared(ws, "mi210")))
        self.assertEqual(got[0], got[1])
        self.assertIn("2 of the files", got[1][0][1])
        self.assertEqual(len(got[1][1]), 2)

    def test_control_a_record_that_cannot_be_read_gives_no_count(self):
        gone, words, name = None, self.files, AT + "judged/" + r.file_of(GRAPH)
        for case, more, why in (
            ("no list", {AT + "one.txt": gone}, "no list says which plans were compared"),
            ("an empty list", {AT + "one.txt": "# one\ngpus 1\n"}, "one at least"),
            ("a list of another form", {AT + "one.txt": words[AT + "one.txt"] + "1 1\n"}, "names no plan compared by a job"),
            ("no programs", {AT + "programs.txt": gone}, "has no line for it"),
            ("a program of another form", {AT + "programs.txt": "program x\n"}, "a line of another form"),
            ("no compared files", {self.kept: gone, GRAPH: "fn other() {}\n"}, "does not say which files those were"),
            ("other compared files", {self.kept: "coral/x " + "0" * 64 + "\n"}, "not its name"),
            ("a line that nobody can read", {name: r.NOTE + "\nowed something\n"}, "a line of another form"),
            ("not text", {AT + "one.txt": b"\xff"}, "utf-8"),
            ("no vendor", {SAYS: gone}, "no std/devices/mi210/vendor.toml that can be read"),
            ("no list of runtime files", {OPENS: gone}, "or no runtime-files.toml beside its lists"),
            ("a vendor of another form", {SAYS: "vendor = 1\n"}, "it has one line, `vendor`"),
            ("a list of runtime files of another form", {OPENS: "runtime_files = 1\n"}, "it has one line, `runtime_files`"),
            ("no record at all", {f: gone for f in (SAYS, SAYS2, OPENS, OPENS2, AT + "one.txt", AT + "programs.txt", self.kept)}, "no card has a record"),
        ):
            with self.subTest(case):
                root = self.repository()
                for f, text in more.items():
                    (root / "coral" / f).parent.mkdir(exist_ok=True)
                    (root / "coral" / f).unlink() if text is None else (root / "coral" / f).write_bytes(text if isinstance(text, bytes) else text.encode())
                with self.assertRaises(r.Unreadable) as e:
                    r.coverage(root / "coral")
                self.assertIn(why, str(e.exception))
        with tempfile.TemporaryDirectory() as d, self.assertRaises(r.Unreadable):  # no checkout
            r.coverage(Path(d))

    def test_two_changes_of_one_file_conflict_in_git_and_of_two_files_do_not(self):
        """What keeps main green: each change passes alone, and git itself stops the second one of the same file, though the code merges."""
        root = self.repository()
        long = "".join(f"fn f{i}() {{ call{i}() }}\n" for i in range(30))
        self.write(root, {GRAPH: long})
        r.write_judged(root / "coral", "mi210", "core-m1", "#1: a longer file")
        self.commit(root)
        for branch, path, text in (("top", GRAPH, long.replace("call1()", "other()")), ("end", GRAPH, long.replace("call28()", "other()")), ("device", DEVICE, "fn go() { launch_other() }\n")):
            self.git(root, "switch", "-qc", branch, "main")
            self.write(root, {path: text})
            r.write_judged(root / "coral", "mi210", "core-m1", f"#2: {branch}")
            self.commit(root)
            self.assertEqual(self.found(root), [], branch)
        self.git(root, "switch", "-q", "top")
        self.assertEqual((self.git(root, "merge", "-q", "device"), self.found(root)), (0, []))
        self.assertNotEqual(self.git(root, "merge", "-q", "end"), 0)
        self.assertEqual(self.unmerged(root), ["coral/" + AT + "judged/" + r.file_of(GRAPH)])

    def test_a_judged_file_that_moves_keeps_what_its_reader_said(self):
        root = self.repository()
        path = lambda f: root / "coral" / f  # noqa: E731
        self.write(root, {GRAPH: "fn end() { hip_end_other() }\n"})
        r.write_judged(root / "coral", "mi210", "core-m1", "#1: the name alone")
        line = path(AT + "judged/" + r.file_of(GRAPH))
        said, at = line.read_text().splitlines()[-1], GRAPH
        # twice, one place after the other; the second time beside a file that asks for its own line
        for to in ("std/drivers/hip/src/graph/end.rs", "std/drivers/hip/src/moved/graph.rs"):
            path(to).parent.mkdir(parents=True, exist_ok=True)
            path(at).rename(path(to))
            self.assertEqual(r.write_judged(root / "coral", "mi210"), ["coral/" + to])
            self.assertEqual(self.found(root), [])
            now = line.read_text().splitlines()
            self.assertEqual(now[1:], [f"moved coral/{GRAPH} coral/{to} {said.split(' ')[4]}", said.replace(GRAPH, to)])
            at = to
        # Another change on the way is one that nobody read: its line does not go along.
        path(GRAPH).parent.mkdir(parents=True, exist_ok=True)
        path(at).rename(path("std/drivers/hip/src/moved/end.rs"))
        self.write(root, {"std/drivers/hip/src/moved/end.rs": "fn end() { hip_end_third() }\n"})
        self.assertEqual(r.write_judged(root / "coral", "mi210"), [])
        self.assertNotEqual(self.found(root), [])

    def test_a_file_that_was_compared_in_two_versions_keeps_both_judgements_when_it_moves(self):
        root, to = self.repository(), "std/drivers/hip/src/graph/end.rs"
        second = {**{f: t for f, t in self.files.items() if not f.startswith(AT) or f == OPENS}, GRAPH: "fn end() { hip_end_second() }\n"}
        sources, _ = self.now(second)
        self.write(root, {AT + "two.txt": "gpus 2\n" + plan(1, "b" * 40), AT + f"compared/{sources}.txt": self.lines(second), GRAPH: "fn end() { hip_end_other() }\n",
                          AT + "programs.txt": self.files[AT + "programs.txt"] + f"program {'b' * 40} sources {sources} runtime {self.runtime}\n"})
        r.write_judged(root / "coral", "mi210", "core-m1", "#1: the name alone")
        self.assertEqual(self.found(root), [])
        name = root / "coral" / (AT + "judged/" + r.file_of(GRAPH))
        said = [x for x in name.read_text().splitlines() if x.startswith("judged ")]
        self.assertEqual(len(said), 2, said)
        (root / "coral" / to).parent.mkdir(parents=True, exist_ok=True)
        (root / "coral" / GRAPH).rename(root / "coral" / to)
        self.assertTrue(self.found(root))
        self.assertEqual(r.write_judged(root / "coral", "mi210"), ["coral/" + to])
        self.assertEqual(self.found(root), [])
        self.assertEqual([x for x in name.read_text().splitlines() if x.startswith("judged ")], [x.replace(GRAPH, to) for x in said])  # word for word
        self.assertEqual(name.read_text().count("moved "), 2)

    def test_a_judged_file_that_is_new_since_the_comparison_moves_with_its_line(self):
        root = self.repository()
        old, new = "std/drivers/hip/src/closure.rs", "std/drivers/hip/src/moved/closure.rs"
        folder = root / "coral" / AT / "judged"
        self.write(root, {old: "fn closed() {}\n"})
        r.write_judged(root / "coral", "mi210", "core-m1", "#1: a check before the calls")
        said = (folder / r.file_of(old)).read_text()
        self.assertIn(" as none by core-m1: ", said)
        (root / "coral" / new).parent.mkdir(parents=True)
        (root / "coral" / old).rename(root / "coral" / new)
        self.assertEqual(r.write_judged(root / "coral", "mi210"), ["coral/" + new])
        self.assertEqual((self.found(root), [p.name for p in folder.iterdir()]), ([], [r.file_of(new)]))
        self.assertEqual((folder / r.file_of(new)).read_text(), said.replace(old, new))
        # A copy is another file, which nobody read at its place.
        self.write(root, {old: "fn closed() {}\n"})
        self.assertEqual(r.write_judged(root / "coral", "mi210"), [])
        self.assertEqual([f"with coral/{old} none, " in g for g in self.found(root)], [True])

    def unmerged(self, root: Path) -> list[str]:
        return subprocess.run(["git", "-C", str(root), "diff", "--name-only", "--diff-filter=U"], capture_output=True, text=True, check=True).stdout.split()

    def test_a_change_of_a_file_and_a_move_of_it_conflict_in_git(self):
        """git follows the move and merges the code without a word, so the two lines have to meet: with a line from before, and without one."""
        long = "".join(f"fn f{i}() {{ call{i}() }}\n" for i in range(30))
        to = "std/drivers/hip/src/graph/end.rs"
        for judged_before in (False, True):
            with self.subTest(judged_before):
                self.files = {**self.files, GRAPH: long}
                self.files = {f: t for f, t in self.files.items() if not f.startswith(AT + "compared/")}
                was, runtime = self.now(self.files)
                self.files |= {AT + "programs.txt": f"program {A} sources {was} runtime {runtime}\n", AT + f"compared/{was}.txt": self.lines(self.files)}
                root = self.repository()
                if judged_before:
                    self.write(root, {GRAPH: long.replace("call15()", "other()")})
                    r.write_judged(root / "coral", "mi210", "core-m1", "#1: one call")
                    self.commit(root)
                self.git(root, "switch", "-qc", "change", "main")
                self.write(root, {GRAPH: (root / "coral" / GRAPH).read_text().replace("call1()", "other()")})
                r.write_judged(root / "coral", "mi210", "core-m1", "#2: another call")
                self.commit(root)
                self.git(root, "switch", "-qc", "move", "main")
                (root / "coral" / to).parent.mkdir(parents=True)
                (root / "coral" / GRAPH).rename(root / "coral" / to)
                r.write_judged(root / "coral", "mi210")
                self.commit(root)
                self.assertEqual(self.found(root), [])
                self.assertNotEqual(self.git(root, "merge", "-q", "change"), 0)
                self.assertEqual(self.unmerged(root), ["coral/" + AT + "judged/" + r.file_of(GRAPH)])

    def test_control_other_rocm_files_are_refused_whatever_is_judged(self):
        other = {ROCM: "libamdhip64.so 0b\n"}
        now = self.now({**self.files, **other})
        self.assertEqual(now[0], self.was)  # of the sources they are no part
        got = self.changed(other)
        self.assertEqual(got, [f"{AT}one.txt: replay-sources: compared with the runtime files {self.runtime} (by {A}), and this tree's are {now[1]}: compare the plans again"])

    def test_a_targets_lists_are_held_to_its_own_vendor_alone(self):
        """Two cards' lists in one tree: a change of one vendor's calls or runtime files refuses that card's list, a change of what both share refuses both."""
        both = {**self.files, CUDA: "fn end() { cuda_end() }\n", CLOSURE: "libcudart.so.13 0c\n"}
        self.assertEqual(self.now(both), (self.was, self.runtime))  # the other vendor's files are no part of the MI210's digests
        sources, runtime = self.now(both, "h100")
        both |= {AT2 + "one.txt": "gpus 1\n" + plan(1, B), AT2 + "programs.txt": f"program {B} sources {sources} runtime {runtime}\n",
                 AT2 + f"compared/{sources}.txt": self.lines(both, "h100")}
        self.assertEqual(self.check(both), [])
        for f, text, refused in ((CUDA, "fn end() { cuda_end_other() }\n", [AT2]), (CLOSURE, "libcudart.so.13 0d\n", [AT2]), (GRAPH, "fn end() { hip_end_other() }\n", [AT]),
                                 (ROCM, "libamdhip64.so 0b\n", [AT]), (DEVICE, "fn go() {\n    launch_other()\n}\n", [AT2, AT])):
            with self.subTest(f):
                self.assertEqual([g.split("one.txt: ")[0] for g in self.check({**both, f: text})], refused)

    def test_a_vendors_crate_is_its_targets_alone_at_its_new_place_too(self):
        """The drivers and backends of both vendors at the places that they move to: a change of one refuses that card's list alone."""
        hip, cuda = {"std/drivers/hip/src/moved/graph.rs": "fn end() { hip_end() }\n", "std/backends/hip/src/open.rs": "fn open() {}\n"}, {"std/drivers/cuda/src/graph.rs": "fn end() { cuda_end() }\n", "std/backends/cuda/src/open.rs": "fn open() {}\n"}
        files = {DEVICE: self.files[DEVICE], ROCM: self.files[ROCM], CLOSURE: "libcudart.so.13 0c\n", **hip, **cuda}
        for target, own, others in (("mi210", hip, cuda), ("h100", cuda, hip)):
            now = self.now(files, target)
            for f in own:
                self.assertNotEqual(self.now({**files, f: "fn other() {}\n"}, target)[0], now[0], f)
            for f in others:
                self.assertEqual(self.now({**files, f: "fn other() {}\n"}, target), now, f)

    def vendor_faults(self, files: dict[str, str]) -> list[str]:
        """What is found of a vendor.toml or a runtime-files.toml, without its own path."""
        return [g.split("replay-sources: ", 1)[1] for g in self.check(files) if "/vendor.toml: " in g or "/runtime-files.toml: " in g]

    def test_control_lists_without_a_vendor_toml_are_refused(self):
        without = {f: t for f, t in self.files.items() if f != SAYS}
        self.assertEqual(self.check(without), [f"{AT[:-1]}: replay-sources: no std/devices/mi210/vendor.toml says which vendor's GPU the target mi210 is"])

    def test_control_lists_without_their_list_of_runtime_files_are_refused(self):
        self.assertEqual(self.check(self.files), [])  # pass control
        (self.d / OPENS).unlink()
        without = {f: t for f, t in self.files.items() if f != OPENS}
        self.assertEqual(self.check(without), [f"{AT[:-1]}: replay-sources: no runtime-files.toml beside the lists says which runtime files the target mi210 opens"])

    def test_a_card_without_compared_replays_is_asked_for_none_and_claims_nothing(self):
        """A TPU has no captured graph, so its vendor.toml stands alone. Its form is read all the same."""
        third, driver = "std/devices/tpu/vendor.toml", "std/backends/pjrt/src/lib.rs"
        self.assertEqual(self.check({**self.files, third: vendor("tpu")}), [])
        self.assertEqual(self.check({**self.files, third: vendor("pjrt")}), [f"{third}: replay-sources: `pjrt` is no vendor"])
        got = self.check({**self.files, third: vendor("tpu"), driver: "fn open() {}\n"})
        self.assertEqual([f"with coral/{driver} none, " in g for g in got], [True], got)

    def test_control_a_vendor_toml_that_names_what_nobody_compares_is_refused(self):
        """Another vendor or list than the device initialization's own is that crate's test (std/devices/mi210/tests/pins.rs)."""
        second = "std/kernels/mi210/closure-files"
        self.assertEqual(self.vendor_faults({**self.files, SAYS: vendor("sycl")}), ["no file that is compared (REPLAY_PATHS of needs_sign.py) is of the vendor sycl"])
        self.assertEqual(self.vendor_faults({**self.files, second: self.files[ROCM], OPENS: opens(second)}),
                         [f"coral/{second} is not there, or on no list of what is compared (REPLAY_PATHS of needs_sign.py)"])

    def test_control_a_vendor_toml_takes_nothing_out_of_another_targets_digests_but_a_vendors_own(self):
        """The H100's file, which stands without lists: with the shared backend as its vendor, or a shared source as its list, a change of them would be seen by nobody."""
        other = {DEVICE: "fn go() {\n    launch_other()\n}\n"}
        for case, at, text, why in (("the shared backend", SAYS2, vendor("gpu"), "`gpu` is no vendor"), ("the shared driver", SAYS2, vendor("ffi"), "`ffi` is no vendor"),
                                    ("a way out of the folder", SAYS2, vendor("../simt"), "`../simt` is no vendor"), ("a source", OPENS2, opens(DEVICE), f"`{DEVICE}` is no list of runtime files"),
                                    ("another target's list", OPENS2, opens(ROCM), f"`{ROCM}` is no list of runtime files of this card"),
                                    ("a list by a way round", OPENS2, opens("std/kernels/h100/../mi210/closure-files"), "is no list of runtime files of this card"),
                                    ("no line", SAYS2, "# words\n", "it has one line, `vendor`, a word"), ("both in one file", SAYS2, vendor("cuda") + opens(CLOSURE), "it has one line, `vendor`, a word"),
                                    ("a line more", OPENS2, opens(CLOSURE) + 'also = "x"\n', "it has one line, `runtime_files`, a path"),
                                    ("no text", SAYS2, "vendor = 1\n", "it has one line, `vendor`, a word"), ("no TOML", SAYS2, "vendor cuda\n", "no TOML")):
            with self.subTest(case):
                got = self.vendor_faults({**self.files, at: text})
                self.assertEqual([why in g for g in got], [True], got)
                self.assertTrue(any(f"with coral/{DEVICE} " in g for g in self.check({**self.files, **other, at: text})))

    def test_control_replays_stand_with_their_card_and_nowhere_else(self):
        """An application has none of its own: its evidence is its card's. Files that no rule would read are refused by their place, at the old places too."""
        old, older = "server/devices/mi210/replays/", "std/" + "targets/mi210/replays/"
        for case, more in (("an application's runtime files", {"engines/qwen36/h100-fp8/replays/runtime-files.toml": opens(CLOSURE)}), ("an application's list", {"engines/llama31/mi210/replays/one.txt": "gpus 1\n" + plan(1, A)}),
                           ("the old place", {old + "runtime-files.toml": opens(ROCM)}), ("a judged line at the old place", {old + "judged.d/x.txt": r.NOTE + "\n"}),
                           ("a list at the old place", {old + "one.txt": self.files[AT + "one.txt"]}), ("the place before", {older + "runtime-files.toml": opens(ROCM)}), ("no card", {"release/replays/one.txt": self.files[AT + "one.txt"]})):
            with self.subTest(case):
                (rel, _), = more.items()
                got = self.check({**self.files, **more})
                self.assertEqual(got, [f"{rel}: replay-sources: compared replays stand with their card, release/replays/<card>: no rule reads them here"])
        for rel in ("engines/qwen36/h100-fp8/replays/vendor.toml", old + "vendor.toml", AT + "vendor.toml"):
            with self.subTest(rel):
                self.assertEqual(self.check({**self.files, rel: vendor("hip")}), [f"{rel}: replay-sources: a card's vendor stands with its startup, std/devices/<card>/vendor.toml: no rule reads it here"])

    def test_control_a_tree_where_no_card_has_its_replays_is_refused(self):
        """After a move of the replays alone the rule would read nothing, and find nothing."""
        got = self.check({f: t for f, t in self.files.items() if not f.startswith((AT, AT2))})
        self.assertEqual(got, [f"release/replays: replay-sources: no release/replays/<card>/runtime-files.toml, though {ROCM} is there: nothing was held against the compared replays"])

    # The comparisons of each card, by name. A new one takes its name here; one that goes takes it out, in the reader's sight.
    COMPARED = {"h100": ("four-gpus", "one-gpu"), "mi210": ("drafter-two-gpus", "gemma3-pictures-two-gpus", "gemma3-two-gpus", "one-gpu", "two-gpus")}

    def named_comparisons(self, given: dict[str, Path]) -> list[str]:
        """What of COMPARED the rule would not read in `given`, or would read as empty; and each card or list there without a name in COMPARED."""
        out = [f"card {c}: named here or in the tree, not in both" for c in sorted(self.COMPARED.keys() ^ r.vendors_of(given)[0].keys())]
        for card, names in self.COMPARED.items():
            at = f"release/replays/{card}/"
            count = {n: len(r.said(given[f].read_text())) - 1 if (f := f"{at}{n}.txt") in given else 0 for n in names}  # without its line `gpus <n>`
            count |= {"programs": len(r.said(given[f].read_text())) if (f := f"{at}programs.txt") in given else 0, "compared": sum(f.startswith(at + "compared/") for f in given)}
            out += [f"{card}/{n}: {k} entries" for n, k in count.items() if k < 1]
            out += [f"{f}: a list without its name here" for f in sorted(given) if (m := r.LISTS.match(f)) and f.startswith(at) and not m[2] and Path(f).stem not in count]
        return out

    def test_the_real_tree_has_every_comparison_of_each_card_by_name_and_none_is_empty(self):
        self.assertEqual(self.named_comparisons(r.on_disk(HERE.parent)), [])

    def test_control_a_card_or_a_list_that_goes_or_is_empty_is_named(self):
        """The check itself holds only what is there: with one card's folder gone it finds nothing."""
        given = r.on_disk(HERE.parent)
        empty = self.d / "empty.txt"
        empty.write_text("# words\ngpus 2\n")
        lone = lambda at: {f: p for f, p in given.items() if not f.startswith("release/replays/" + at)}  # noqa: E731
        for case, tree, want in (("a card", lone("h100/"), "card h100: named here or in the tree, not in both"), ("a list", lone("mi210/two-gpus.txt"), "mi210/two-gpus: 0 entries"),
                                 ("an empty list", {**given, "release/replays/mi210/two-gpus.txt": empty}, "mi210/two-gpus: 0 entries"), ("the compared files", lone("h100/compared/"), "h100/compared: 0 entries"),
                                 ("the programs", lone("mi210/programs.txt"), "mi210/programs: 0 entries"),
                                 ("a list more", {**given, "release/replays/h100/new.txt": empty}, "release/replays/h100/new.txt: a list without its name here")):
            with self.subTest(case):
                self.assertIn(want, self.named_comparisons(tree))

    def test_the_real_tree_judges_each_card_by_plans_and_files(self):
        """Each card has plans that a card compared, and files that they rest on, its vendor's and the shared ones: a list or a pattern that a move emptied would find nothing, and pass."""
        given = r.on_disk(HERE.parent)

        def judged(files: dict[str, Path]) -> dict[str, tuple[int, int, bool]]:
            vendors, out = r.vendors_of(files)[0], {}
            for card in ("h100", "mi210"):
                plans = [x for f, p in files.items() if f"/replays/{card}/" in f and (m := r.LISTS.match(f)) and not m[2] and not f.endswith("/programs.txt") for x in r.said(p.read_text())[1:]]
                lines = r.digests(card, [("coral/" + f, p.read_bytes().decode()) for f, p in files.items() if r.is_asked("coral/" + f)], vendors)[2] if card in vendors else []
                out[card] = (len(plans), len(lines), any("/drivers/ffi/" in x for x in lines) and any("/backends/gpu/" in x for x in lines))
            return out
        now = judged(given)
        for card, (plans, files, shared) in now.items():
            self.assertTrue(plans > 0 and files > 30 and shared, (card, now[card]))
        self.assertEqual(self.of_other_cards(given), {"h100": [], "mi210": []})
        # planted: with no manifest nobody knows what a card is built with, and each file counts for both
        blind = self.of_other_cards({f: p for f, p in given.items() if not f.endswith("/Cargo.toml")})
        self.assertTrue(all(any("/backends/compiled/" in x for x in lines) for lines in blind.values()), blind)
        none = judged({f: p for f, p in given.items() if "/replays/" not in f})  # planted: the lists went elsewhere
        self.assertEqual(none, {"h100": (0, 0, False), "mi210": (0, 0, False)})
        with unittest.mock.patch.object(r.needs_sign, "REPLAY_PATHS", r.re.compile(r.needs_sign.REPLAY_PATHS.pattern.replace("std/drivers/ffi/", "std/drivers/ffi-old/"))):
            self.assertEqual([shared for *_, shared in judged(given).values()], [False, False])  # planted: the pattern kept an old place

    @staticmethod
    def of_other_cards(given: dict[str, Path]) -> dict[str, list[str]]:
        """What the digest of each GPU has of the parts that only devices of compiled programs are built with."""
        vendors = r.vendors_of(given)[0]
        texts = [("coral/" + f, p.read_bytes().decode()) for f, p in given.items() if r.is_asked("coral/" + f)]
        return {card: [x for x in r.digests(card, texts, vendors)[2] if re.match(r"coral/std/(backends/(compiled|tpu)|drivers/pjrt)/", x)] for card in ("h100", "mi210")}

    @staticmethod
    def crates(more: dict[str, str] | None = None) -> dict[str, str]:
        """The manifests of a small tree: each crate, by the last folder of its path, and what it is built with; `-x` is for its tests alone."""
        on = {"std/devices/mi210": "hip", "std/backends/hip": "gpu hip-ffi", "std/drivers/hip": "", "std/backends/gpu": "", "std/backends/compiled": "", "std/devices/tpu": "compiled", "engines/shared/mi210": "mi210",
              "engines/one/mi210-session": "", **(more or {})}
        name = lambda at: at.rsplit("/", 1)[1] + ("-ffi" if "/drivers/" in at else "-root" if at.startswith("engines/") else "")  # noqa: E731
        dep = lambda x: f'[dev-dependencies.{x[1:]}]\npath = "x"\n' if x[0] == "-" else f'[dependencies.{x}]\npath = "x"\n'  # noqa: E731
        return {f"{at}/Cargo.toml": f'[package]\nname = "{name(at)}"\n' + "".join(map(dep, names.split())) for at, names in on.items()}

    def test_a_card_rests_on_the_crates_that_it_is_built_with_and_on_no_other(self):
        """The GPU's driver and the shared backend are asked for when they change; a backend that nothing of the card is built with is not, until something is."""
        other, gpu, crates = "std/backends/compiled/src/driver.rs", "std/backends/gpu", self.crates
        tree = {**self.files, **crates(), other: "fn load() {}\n"}
        self.assertEqual(self.check(tree), [])
        self.assertEqual(self.check({**tree, **crates({gpu: "-compiled"})}), [])  # for its tests alone
        for f in (GRAPH, DEVICE):  # planted: a changed file of the GPU's driver, and one of the shared backend
            with self.subTest(f):
                got = self.check({**tree, f: "fn other() {}\n"})
                self.assertEqual([f"with coral/{f} " in g for g in got], [True], got)
        root, two = "engines/one/mi210-session/Cargo.toml", '[package]\nname = "two"\n'
        for case, manifests in (("through the shared backend", crates({gpu: "compiled"})),
                                ("a session's root, as it is built", {**crates(), root: '[package]\nname = "s"\n[build-dependencies]\ncompiled = {}\n'}),
                                ("under another name, on one system", {**crates(), root: '[package]\nname = "s"\n[target.\'cfg(unix)\'.dependencies]\nx = { package = "compiled" }\n'}),
                                ("by one of two crates of a name", {**crates({"std/devices/mi210": "hip two"}), "std/ops/two/Cargo.toml": two, "tests/two/Cargo.toml": two + "[dependencies]\ncompiled = {}\n"}),
                                ("no crate of the card", {f: t for f, t in crates().items() if "mi210" not in f}), ("a file of no crate", {f: t for f, t in crates().items() if "/compiled/" not in f}),
                                ("a manifest that nobody can read", {**crates(), "std/ops/x/Cargo.toml": "[package\n"})):
            with self.subTest(case):
                got = self.check({**self.files, **manifests, other: "fn load() {}\n"})
                self.assertEqual([f"with coral/{other} none, " in g for g in got], [True], got)

    def test_a_driver_that_no_target_claims_counts_for_every_target(self):
        both = {**{f: t for f, t in self.files.items() if f not in (SAYS2, OPENS2)}, CUDA: "fn end() { cuda_end() }\n"}
        got = self.check(both)
        self.assertEqual([f"with coral/{CUDA} none, " in g for g in got], [True], got)

    def test_two_targets_of_one_vendor_share_its_driver(self):
        """A second AMD GPU: its file edits no tool, and a change of the driver asks for the MI210's lists as before."""
        second = {**self.files, "std/devices/mi300/vendor.toml": vendor("hip"), "release/replays/mi300/runtime-files.toml": opens("std/kernels/mi300/kernels/rocm/closure-files")}
        self.assertEqual(self.check(second), [])
        got = self.check({**second, GRAPH: "fn end() { hip_end_other() }\n"})
        self.assertEqual([f"with coral/{GRAPH} " in g for g in got], [True], got)

    def test_control_each_program_has_its_one_line(self):
        two = self.files[AT + "one.txt"] + plan(9, B, "7")
        got = self.changed({AT + "one.txt": two})
        self.assertEqual(got, [f"{AT}one.txt: replay-sources: it names the program {B}, and {AT}programs.txt has no line for it"])
        self.assertEqual(self.changed({AT + "one.txt": two}, f"program {B} sources {self.was} runtime {self.runtime}\n"), [])
        # One of two programs with other sources is refused alone.
        got = self.changed({AT + "one.txt": two}, f"program {B} sources {'0' * 64} runtime {self.runtime}\n")
        self.assertEqual([f"(by {B})" in g for g in got], [True], got)
        # With its files beside it, the one that was another is named.
        old = self.lines({**self.files, GRAPH: "fn end() { hip_end_old() }\n"})
        got = self.changed({AT + "one.txt": two, AT + f"compared/{r.sha(old)}.txt": old}, f"program {B} sources {r.sha(old)} runtime {self.runtime}\n")
        self.assertEqual([f"(by {B}) with coral/{GRAPH}" in g for g in got], [True], got)
        self.assertIn("is there twice", self.changed({}, f"program {A} sources {self.was} runtime {self.runtime}\n")[0])
        self.assertIn("a line of another form: `program x`", self.changed({}, "program x\n")[0])
        del self.files[AT + "programs.txt"]
        self.assertTrue(any("has no line for it" in g for g in self.check(self.files)))

    def test_this_trees_digest_is_the_same_from_git_and_from_the_files(self):
        """The command prints what the check compares; of a commit it needs no checkout."""
        def out(*args: str) -> str:
            return subprocess.run([sys.executable, str(HERE / "replay_sources.py"), *args], capture_output=True, text=True, check=True).stdout
        here, head = out(), out("--at", "HEAD")
        here, since = here.rstrip("\n").rsplit("\n", 1)
        said = re.fullmatch(r"since the comparison: (\d+) files changed, (\d+) of them judged by reading, (\d+) owed, \d+ moved; at most \d+ may be judged before a card compares again", since)
        self.assertIsNotNone(said, since)
        self.assertEqual(int(said[1]), int(said[2]) + int(said[3]), "each changed file is judged or owed")
        here += "\n"
        self.assertRegex(here.splitlines()[-1], r"\Asources [0-9a-f]{64} runtime [0-9a-f]{64}\Z")
        self.assertIn("coral/" + GRAPH + " ", here)
        if not subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", *(":/coral/" + p for p in ("core", "std"))], capture_output=True, text=True, check=True).stdout:
            self.assertEqual(here, head)


if __name__ == "__main__":
    unittest.main()
