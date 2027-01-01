"""Lint controls: class ExternalVerus (run by tools/test_lint.py; shared harness in lint_harness.py).

`tools/external_build.sh --verus` takes only a printed result as a verdict, and fails on what either tool finds in an impl that Verus skipped. Cargo and the tools
are stand-ins here, so the runs take no build; the real Verus and tools run in .github/workflows/coral-main-external.yml. That the script fails on a
plugin that names a private item is class ExternalBuild's (test_zone_rules.py).

No list names the outside crates: script, workflow and these tests read them from their folders (test_a_folder_alone_adds_an_example). The workflow gives each part a job
(test_the_workflow_proves_each_crate_and_cuts_no_run), and each planted fault one (test_todays_jobs_plant_each_fault_once). A run builds Coral's crates from a copy at one path that
keeps the times of the files that did not change (test_the_second_run_finds_what_did_not_change): each runner has its checkout at another path, and
with that path in the build every change of runner built all of them again."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

from lint_harness import Cases, HERE, WS, crate_path, pristine, real_cargo, tools


GOOD = "verification results:: 7 verified, 0 errors"
CARGO = """#!/bin/sh
grep -h 'path = ' plugin/Cargo.toml > "$SAW"
case "$*" in verus*) echo "$*" >> "$CALLS"; [ -n "$NO_NAMES" ] || printf '{"reason":"compiler-artifact","of":"%s"}\\n' "$4" ;; esac
case "$*" in metadata*) exec python3 "$METADATA" "$@" ;; test*) printf '%s\\n' "$TESTS_SAY" ;; *external-claim*) echo "$CLAIM_SAYS" ;; *external-plugin*) printf '%s\\n' "$PLUGIN_SAYS" ;; *external-engine*) echo "$ENGINE_SAYS" ;; *) echo "$OTHERS_SAY" ;; esac
exit "$CARGO_EXIT"
"""


# `cargo metadata` by the manifests alone, as far as cargo-strata reads it. The copy of Coral that the script builds against has no crates here, so theirs are read in the checkout.
METADATA = """
import json, os, sys, tomllib
from pathlib import Path
root = Path(sys.argv[sys.argv.index("--manifest-path") + 1]).resolve().parent if "--manifest-path" in sys.argv else Path.cwd().resolve()
checkout = Path(os.environ["CHECKOUT"])
coral = root if root.name == "coral" else root.parent / "coral"
def read(at):
    at = checkout / at.relative_to(coral) if at.is_relative_to(coral) else at
    return tomllib.loads((at / "Cargo.toml").read_text()) if (at / "Cargo.toml").exists() else {"package": {"name": at.name}}
if root == coral:
    globs = tomllib.loads((checkout / "Cargo.toml").read_text())["workspace"]["members"]
    at = [coral / f.parent.relative_to(checkout) for g in globs for f in checkout.glob(g + "/Cargo.toml") if "workspace" not in read(coral / f.parent.relative_to(checkout))]
else:
    at = [root / m for m in read(root)["workspace"]["members"]]
left, packages, nodes = list(at), {}, []
while left:
    folder = Path(os.path.normpath(left.pop()))
    if str(folder) in packages:
        continue
    m = read(folder)
    kinds = [["proc-macro" if m.get("lib", {}).get("proc-macro") else "lib"]] + [["custom-build"]] * ("build" in m["package"])
    packages[str(folder)] = {"id": str(folder), "name": m["package"]["name"], "version": "0.0.0", "source": None, "dependencies": [], "features": {}, "manifest_path": str(folder / "Cargo.toml"),
                             "metadata": m["package"].get("metadata"), "targets": [{"name": m["package"]["name"], "kind": k, "crate_types": k, "src_path": str(folder / "src/lib.rs")} for k in kinds]}
    of = [folder / d["path"] for d in m.get("dependencies", {}).values() if isinstance(d, dict) and "path" in d]
    nodes.append({"id": str(folder), "dependencies": [os.path.normpath(f) for f in of], "deps": [{"name": "", "pkg": os.path.normpath(f), "dep_kinds": [{"kind": None, "target": None}]} for f in of]})
    left += of
print(json.dumps({"packages": list(packages.values()), "workspace_members": [os.path.normpath(f) for f in at], "resolve": {"nodes": nodes, "root": None}, "workspace_root": str(root),
                  "target_directory": str(root / "target"), "version": 1}))
"""


# In pieces: these are of tests/external. An edit of the workspace's own config or planted faults, which have the same names, runs no test of this class (test_lint.py's plan).
CONFIG = ".verus-" + "mutants.toml"
FAULTS = "planted-" + "faults"


def outside(tree: Path = WS / "tests" / "external") -> dict[str, dict]:
    """The manifest of each crate below TREE, by its folder. It reads what the script does: a crate that the script would refuse to see is an error here too."""
    unseen = [p for p in tree.rglob("*") if p.is_symlink() or "target" in p.relative_to(tree).parts[:-1] and p.name == "Cargo.toml"
              or p.is_dir() and p.name.startswith(".")]
    assert not unseen, f"a link, a hidden folder or a manifest below target: {unseen}"
    read = {f.parent.relative_to(tree).as_posix(): tomllib.loads(f.read_text()) for f in sorted(tree.rglob("Cargo.toml")) if f.parent != tree}
    wrong = [at for at, m in read.items() if not re.fullmatch(r"[a-z0-9_-]+(/[a-z0-9_-]+)*", at) or "package" not in m or "workspace" in m]
    assert not wrong, f"a folder's name, or a manifest that is no crate of this workspace: {wrong}"
    return read


def asks(manifest: dict) -> bool:
    """The crate asks for Verus. One that does not, Verus skips without a word."""
    return manifest["package"].get("metadata", {}).get("verus", {}).get("verify") is True


class ExternalVerus(Cases):
    def run_script(self, *only: str, part: str = "--verus", tests: str = "", plugin: str = GOOD, engine: str = GOOD, cargo: int = 0, text: int = 0, impls: int = 0,
                   says: tuple[int, str] = (0, ""), crates: dict[str, str] | None = None, tmp: Path | None = None, runner: str = "runner1", files: dict[str, str] | None = None, mutants: Path | None = None, faults: Path | None = None, names: bool = True, gone: tuple[str, ...] = (), links: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        """The script in the checkout of RUNNER below TMP, whose build folder all runners share. FILES are written over the checkout first.
        SAYS: what the rules over the text answer; the manifest that they got is TMP/asked.members. CRATES: what is added to a manifest of tests/external, by its folder, behind its `[package]`. GONE: folders of tests/external that are not there. LINKS: links there, each with what it names."""
        if tmp is None:
            tmp = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, tmp)
        ws = tmp / runner / "coral"
        (ws / "tools").mkdir(parents=True)
        shutil.copy(HERE / "external_build.sh", ws / "tools")  # by their names: a test that reads tools/ by a variable runs at each edit there
        shutil.copy(HERE / "sync_tree.py", ws / "tools")
        shutil.copy(HERE / "rust_items.py", ws / "tools")
        shutil.copy(HERE / "external_times.tsv", ws / "tools")
        shutil.copytree(WS / "config/lint-rules", ws / "config/lint-rules")
        shutil.copy(WS / "Cargo.toml", ws)
        shutil.copytree(WS / "sdk", ws / "sdk")  # the check of the paths through the two facades reads them
        for f in ("Cargo.toml", "src/lib.rs"):
            (ws / "std" / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(WS / crate_path("coral-std", f), ws / "std" / f)
        shutil.copytree(WS / "tests" / "external", ws / "tests" / "external")
        if faults:  # these in place of the crates' own
            shutil.rmtree(ws / "tests" / "external" / FAULTS)
            shutil.copytree(faults, ws / "tests" / "external" / FAULTS)
        for at in gone:
            shutil.rmtree(ws / "tests" / "external" / at)
        for name, body in (files or {}).items():
            (ws / name).parent.mkdir(parents=True, exist_ok=True)
            (ws / name).write_text(body)
        for at, to in (links or {}).items():
            (ws / "tests" / "external" / at).symlink_to(to)
        for at, more in (crates or {}).items():
            m = ws / "tests" / "external" / at / "Cargo.toml"
            m.write_text(m.read_text().replace("[package]\n", f"[package]\n{more}" if "[" not in more else "[package]\n") + (more if "[" in more else ""))
        strata = tools()["STRATA"]
        skipped = "error[ghost-trait-impls]: external/plugin/src/lib.rs:1:1: skipped" if text == 1 else ""
        for path, body in ((ws / "tools" / "lint.sh", f'#!/bin/sh\necho "STRATA={strata}"\necho "VERUS_LINT_AST={tmp}/text"\necho "VERUS_LINT_IMPLS={tmp}/impls"\necho "VERUS_MUTANTS={mutants}"\n'),
                           (tmp / "text", f"#!/bin/sh\ncase \"$*\" in *ghost-trait-impls*) echo '{skipped}'; exit {text} ;; esac\necho \"$*\" > \"$ASKED\"\ncp \"$4/Cargo.toml\" \"$ASKED.members\"\ncat <<'END'\n{says[1]}\nEND\nexit {says[0]}\n"),
                           (tmp / "impls", f"#!/bin/sh\ncp \"$4\" \"$ASKED.built\"\nexit {impls}\n"), (tmp / "metadata.py", METADATA),
                           (tmp / "bin" / "cargo", CARGO)):
            path.parent.mkdir(exist_ok=True)
            path.write_text(body)
            path.chmod(0o755)
        env = {**os.environ, "PATH": f"{tmp / 'bin'}{os.pathsep}{os.environ['PATH']}", "CARGO_TARGET_DIR": str(tmp / "target"),
               "CLAIM_SAYS": GOOD, "PLUGIN_SAYS": plugin, "ENGINE_SAYS": engine, "OTHERS_SAY": GOOD, "TESTS_SAY": tests, "CARGO_EXIT": str(cargo), "SAW": str(tmp / "saw"), "CALLS": str(tmp / "calls"), "NO_NAMES": "" if names else "1", "ASKED": str(tmp / "asked"), "METADATA": str(tmp / "metadata.py"), "CHECKOUT": str(WS)}
        return subprocess.run(["bash", str(ws / "tools" / "external_build.sh"), part, *only], capture_output=True, text=True, env=env,
                              stdin=subprocess.DEVNULL)

    def test_two_results_and_two_silent_tools_pass(self):  # positive control
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        crates = outside()
        proved = [m["package"]["name"] for m in crates.values() if asks(m)]
        self.assertGreaterEqual((len(crates) >= 17, len(proved) >= 10), (True, True))  # a floor, so that a crate that goes is seen, a plain one too
        self.assertEqual(sorted(re.findall(r"external: (\S+) is proved", r.stdout)), sorted(proved))
        for said in (f"{len(crates)} of {len(crates)} folders with a manifest are crates of the workspace", "Verus judged every impl", "no rule finds anything in an outside crate", "strata: ok"):
            self.assertIn(said, r.stdout)

    def test_a_folder_alone_adds_an_example(self):
        """One folder with two crates, and no other file: both are built, the one that asks is proved, and its folder is a part."""
        new = {"tests/external/new/Cargo.toml": '[package]\nname = "external-new"\n', "tests/external/new/src/lib.rs": "pub fn plain() {}\n", "tests/external/new/reference/words.json": "{}",
               "tests/external/new/deep/check/Cargo.toml": '[package]\nname = "external-new-check"\nmetadata.verus.verify = true\n', "tests/external/new/deep/check/src/lib.rs": "verus! { }\n"}
        n, parts = len(outside()) + 2, {at.split("/")[0] for at, m in outside().items() if asks(m)}
        r = self.run_script("new", files=new)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"{n} of {n} folders with a manifest are crates of the workspace", r.stdout)
        self.assertEqual(re.findall(r"external: (\S+) is proved", r.stdout), ["external-new-check"])
        room = "".join(f"{p}\t10\n" for p in parts)  # there is room in some job; without it the script asks for the folder's own line
        r = self.run_script(part="--parts", files={**new, "tools/external_times.tsv": room})
        self.assertEqual((r.returncode, sorted(" ".join(json.loads(r.stdout or "[]")).split())), (0, sorted(parts | {"new"})), r.stderr)

    def test_a_list_that_is_empty_or_short_is_refused(self):
        everything = tuple({at.split("/")[0] for at in outside()})
        plain = tuple({at.split("/")[0] for at, m in outside().items() if asks(m)})
        code = {"tests/external/new/Cargo.toml": '[package]\nname = "external-new"\n', "tests/external/new/src/lib.rs": "verus! { }\n"}
        manifest = (WS / "tests" / "external" / "Cargo.toml").read_text()
        self.assertIn("\nmembers = []\n", manifest)
        short = {"tests/external/Cargo.toml": manifest.replace("members = []", 'members = ["plugin"]')}  # a list by hand, which the script does not fill
        for name, want, code_of, said in (("no folder", "holds a manifest", 2, {"part": "--parts", "gone": everything}), ("no folder, before the proofs", "holds a manifest", 2, {"gone": everything}),
                                          ("no crate to prove", "no crate here is to be proved", 2, {"part": "--parts", "gone": plain}),
                                          ("checked code that does not ask", "checked code, and no `verify = true`, so Verus skips it: ['new']", 1, {"part": "--parts", "files": code}),
                                          ("cargo has fewer crates than there are folders", f"cargo has 1 of {len(outside())} folders with a manifest", 1, {"files": short})):
            with self.subTest(name):
                self.refused(want, code_of, **said)

    def test_nothing_in_the_folders_goes_unseen(self):
        """Each of these hides a crate from every list, so it must be refused."""
        crate = '[package]\nname = "external-new"\nmetadata.verus.verify = true\n'
        at = lambda folder: {f"tests/external/{folder}/Cargo.toml": crate, f"tests/external/{folder}/src/lib.rs": "verus! { }\n"}
        for name, want, files in (("a hidden folder", "hidden folders, where a crate would go unseen: ['.new']", at(".new")), ("a hidden folder below an example", "hidden folders, where a crate would go unseen: ['plugin/.new']", at("plugin/.new")),
                                  ("a build folder", "manifests below a build folder, where a crate would go unseen: ['target/new/Cargo.toml']", at("target/new")),
                                  ("a name that --verus cannot take", "names of folders are of a-z, 0-9, - and _ alone: ['New.1/check']", at("New.1/check")), ("a name that sed reads", "alone: ['a&b|c']", at("a&b|c"))):
            for part in ("--parts", "--verus"):
                with self.subTest(name, part=part):
                    self.refused(want, 2, part=part, files=files)
        for link, to in (("new", "plugin"), ("plugin/src/more.rs", "lib.rs"), (f"{FAULTS}/more.toml", "none.toml")):
            for part in ("--parts", "--verus"):
                with self.subTest("a link", link=link, part=part):
                    self.refused(f"links, which neither cargo nor this list follows: ['{link}']", 2, part=part, links={link: to})
        tree = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tree)
        (tree / "a").mkdir()
        self.assertEqual(outside(tree), {})
        (tree / "b").symlink_to("a")
        with self.assertRaisesRegex(AssertionError, "a link, a hidden folder"):  # the tests' own reading
            outside(tree)
        for folder, manifest in (("New.1", '[package]\nname = "a"\n'), ("new", '[package]\nname = "a"\n[workspace]\n'), ("new", "[dependencies]\n")):
            with self.subTest("the tests' own reading", folder=folder, manifest=manifest):
                tree = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, tree)
                (tree / folder).mkdir()
                (tree / folder / "Cargo.toml").write_text(manifest)
                with self.assertRaisesRegex(AssertionError, "a folder's name, or a manifest that is no crate"):
                    outside(tree)

    def test_checked_code_beside_src_asks_for_verus_too(self):
        plain = '[package]\nname = "external-new"\n'
        for where in ("tests/words.rs", "examples/words.rs", "code/lib.rs"):
            files = {"tests/external/new/Cargo.toml": plain, "tests/external/new/src/lib.rs": "pub fn plain() {}\n", f"tests/external/new/{where}": "verus! { }\n"}
            for only, part in (((), "--parts"), ((), "--verus"), (("new",), "--verus")):
                with self.subTest(where, part=part, only=only):
                    self.refused("checked code, and no `verify = true`, so Verus skips it: ['new']", 1, only=only, part=part, files=files)
        # A crate below another's folder has its own code: here the inner one asks, and the outer one has none.
        inner = {"tests/external/new/Cargo.toml": plain, "tests/external/new/src/lib.rs": "pub fn plain() {}\n", "tests/external/new/check/Cargo.toml": '[package]\nname = "external-new-check"\nmetadata.verus.verify = true\n',
                 "tests/external/new/check/src/lib.rs": "verus! { }\n"}
        r = self.run_script("new", files=inner)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def jobs(self, times: str, **files: str) -> subprocess.CompletedProcess:
        """--parts with these TIMES and, of FILES' names, one more example each."""
        new = {f"tests/external/{n}/{at}": body for n in files for at, body in (("Cargo.toml", f'[package]\nname = "external-{n}"\nmetadata.verus.verify = true\n'), ("src/lib.rs", "verus! { }\n"))}
        return self.run_script(part="--parts", files={**new, "tools/external_times.tsv": times})

    def test_the_jobs_are_eight_at_most_and_the_long_parts_stand_apart(self):
        old = sorted({at.split("/")[0] for at, m in outside().items() if asks(m)})
        short = "".join(f"{p}\t10\n" for p in old)
        r = self.jobs(short + "new1\t608\nnew2\t200\nnew3\t100\nnot-here-yet\t9\n", new1="", new2="", new3="", new4="")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        jobs = [job.split() for job in json.loads(r.stdout)]
        self.assertEqual(len(jobs), 8)
        self.assertEqual(sorted(p for job in jobs for p in job), sorted([*old, "new1", "new2", "new3", "new4"]))  # each in one job
        for p in ("new1", "new2", "new3", "new4"):
            self.assertIn([p], jobs)
        self.assertIn("new1 alone takes 608 s, and a job ends at 600", r.stderr)
        for name, times, want, code in (("no part has a line, so each counts as 300, and some share a job", "# none\n", " s, over 480: ['", 1),
                                        ("seconds that are no number", short + "new1\tlong\n", "no line of one part and its seconds in the file of times: [['new1', 'long']]", 2),
                                        ("a part twice", short + "new1\t9\nnew1\t10\n", "no line of one part and its seconds in the file of times: [['new1', '9'], ['new1', '10']]", 2)):
            with self.subTest(name):
                r = self.jobs(times, new1="", new2="")
                self.assertEqual(r.returncode, code, r.stdout + r.stderr)
                self.assertIn(want, r.stderr)
                print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def test_a_part_behind_another_is_in_its_job_and_counts_with_it(self):
        short = "".join(f"{p}\t10\n" for p in sorted({at.split("/")[0] for at, m in outside().items() if asks(m)}))
        r = self.jobs(short + "new1\t17\tnew2\nnew2\t471\nnot-here-yet\t9\tnor-this\n", new1="", new2="")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("new2 new1", json.loads(r.stdout))  # the one that builds is first: the job's folder has its name
        self.assertIn("new2 with new1 alone takes 488 s, and a job ends at 600", r.stderr)
        # The clock has the same job, though one of the two holds no fault.
        whose = self.faults_by_part()
        file = Path(tempfile.mkdtemp()) / "times.tsv"
        self.addCleanup(shutil.rmtree, file.parent)
        one = min(p for p in whose if whose[p])
        other = min((p for p in whose if p != one), key=lambda p: (len(whose[p]), p))  # one without a fault, while there is any
        for first, second in ((one, other), (other, one)):
            with self.subTest(first=first, second=second):
                file.write_text("".join(f"{p}\t{400 if p == first else 10}{chr(9) + first if p == second else ''}\n" for p in whose))
                for clock in ((), ("faults",)):
                    self.assertIn(f"{first} {second}", self.jobs_of(file, *clock))

    def test_a_part_that_is_said_twice_keeps_no_fault_from_the_clock(self):
        """Once behind one part and once after another: red for a push, and the clock takes the part as one without a line."""
        whose = self.faults_by_part()
        one, two, three = sorted(whose, key=lambda p: (-len(whose[p]), p))[:3]
        file = Path(tempfile.mkdtemp()) / "times.tsv"
        self.addCleanup(shutil.rmtree, file.parent)
        for lines in (f"{one}\t9\t{two}\n{one}\t9\tafter {three}\n", f"{one}\t9\tafter {three}\n{one}\t9\n", f"{one}\t9\t{two}\n{one}\t9\n"):
            with self.subTest(lines):
                file.write_text("".join(f"{p}\t10\n" for p in whose if p != one) + lines)
                self.assertEqual(self.planted_by(self.jobs_of(file, "faults")), self.faults_there())
                self.assertLessEqual(set(self.jobs_of(file, "faults")), set(self.jobs_of(file, "folders")))

    def test_a_part_that_cannot_stand_behind_another_is_refused(self):
        short = "".join(f"{p}\t10\n" for p in sorted({at.split("/")[0] for at, m in outside().items() if asks(m)}))
        for name, times, want, code in self.cases((
                ("one that does not exist", "new1\t9\nnew2\t9\tno-such\n", "new2 behind no-such, which is no part here", 2),
                ("itself", "new1\t9\nnew2\t9\tnew2\n", "new2 behind itself", 2),
                ("a chain of two", "new1\t9\nnew2\t9\tnew1\nnew3\t9\tnew2\n", "new3 behind new2, which stands behind another", 2),
                ("each behind the other", "new1\t9\tnew2\nnew2\t9\tnew1\n", "new1 behind new2, which stands behind another", 2),
                ("a fourth column", "new1\t9\nnew2\t9\tnew1\tmore\n", "no line of one part and its seconds in the file of times: [['new2', '9', 'new1', 'more']]", 2),
                ("over the limit", "new1\t530\nnew2\t11\tnew1\n", "new1 with ['new2'] behind it takes 541 s, over 540", 1))):
            with self.subTest(name):
                r = self.jobs(short + times, new1="", new2="", new3="")
                self.assertEqual(r.returncode, code, r.stdout + r.stderr)
                self.assertIn(want, r.stderr)
                print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def test_a_part_of_the_second_round_goes_on_in_the_folder_of_the_first(self):
        """The part has a job of its own in the list `after` alone, its faults too, and all of them the build folder of the job that builds for it."""
        whose = self.faults_by_part()
        one = min(p for p in whose if whose[p])
        file = Path(tempfile.mkdtemp()) / "times.tsv"
        self.addCleanup(shutil.rmtree, file.parent)
        for base in [p for p in sorted(whose) if p != one][-3:]:
            with self.subTest(base):
                file.write_text("".join(f"{p}\t{400 if p == one else 10}{chr(9) + 'after ' + base if p == one else ''}\n" for p in whose) + "not-here-yet\t9\tafter nor-this\n")
                self.assertEqual(self.jobs_of(file, "base"), [base])  # alone: a second part in its job would make the chain longer
                first, after = [base, *self.jobs_of(file)], self.jobs_of(file, "after")
                folders = json.loads(self.folders("parts", str(file), "folders"))
                self.assertEqual((after, sorted(" ".join(first).split())), ([one], sorted(set(whose) - {one})))
                self.assertLessEqual(len(first + after), 8)
                self.assertEqual(sorted(folders), sorted(first + after))
                self.assertEqual({folders[job] for job in first}, {job.split()[0] for job in first})  # no two of the first round in one folder
                self.assertEqual([folders[one]], [job.split()[0] for job in first if base in job.split()])
                self.assertIn(one, self.jobs_of(file, "faults"))
                self.assertEqual(self.jobs_of(file, "last"), [])
        # A third round: one after the second's, in the folder of the first.
        two, base = [p for p in sorted(whose) if p != one][-2:]
        file.write_text("".join(f"{p}\t10{dict([(one, chr(9) + 'after ' + two), (two, chr(9) + 'after ' + base)]).get(p, '')}\n" for p in whose))
        self.assertEqual(self.jobs_of(file, "base"), [base])
        first, after, last = (self.jobs_of(file, *w) for w in ((), ("after",), ("last",)))
        first.append(base)
        self.assertEqual((after, last, sorted(" ".join(first).split())), ([two], [one], sorted(set(whose) - {one, two})))
        folders = json.loads(self.folders("parts", str(file), "folders"))
        self.assertEqual(sorted(folders), sorted(first + after + last))
        self.assertEqual({folders[one], folders[two]}, {job.split()[0] for job in first if base in job.split()})
        self.assertIn(one, self.jobs_of(file, "faults"))

    def test_a_second_round_that_finds_no_build_is_refused(self):
        short = "".join(f"{p}\t10\n" for p in sorted({at.split("/")[0] for at, m in outside().items() if asks(m)}))
        for name, times, want, code in self.cases((
                ("after one that is not here", "new1\t9\nnew2\t9\tafter no-such\n", "first round or the second: ['new2 after no-such']", 2),
                ("after itself", "new1\t9\nnew2\t9\tafter new2\n", "first round or the second: ['new2 after new2']", 2),
                ("a fourth round", "new1\t9\tafter new2\nnew2\t9\tafter new3\nnew3\t9\tafter plugin\n", "first round or the second: ['new1 after new2']", 2),
                ("each after the other", "new1\t9\tafter new2\nnew2\t9\tafter new1\n", "first round or the second: ['new1 after new2', 'new2 after new1']", 2),
                ("too long for the third round", "new1\t9\nnew2\t9\tafter new1\nnew3\t481\tafter new2\n", "a job of 481 s, over 480: ['new3']", 1),
                ("another word in the third column", "new1\t9\nnew2\t9\tfollows new1\n", "new2 behind follows new1, which is no part here", 2),
                ("after one that stands behind another", "new1\t9\nnew2\t9\tnew1\nnew3\t9\tafter new2\n", "first round or the second: ['new3 after new2']", 2),
                ("too long for the second round too", "new1\t9\nnew2\t481\tafter new1\n", "a job of 481 s, over 480: ['new2']", 1))):
            with self.subTest(name):
                r = self.jobs(short + times, new1="", new2="", new3="")
                self.assertEqual(r.returncode, code, r.stdout + r.stderr)
                self.assertIn(want, r.stderr)
                print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def test_a_fault_is_planted_in_a_crate_wherever_its_folder_is(self):
        """The crate `external-new-client` in new/client: its fault's name says no folder."""
        new = {"tests/external/new/client/Cargo.toml": '[package]\nname = "external-new-client"\nmetadata.verus.verify = true\n\n[features]\nmutant = []\n', "tests/external/new/client/src/lib.rs": "verus! { }\n",
               "tests/external/new/plain/Cargo.toml": '[package]\nname = "external-new-plain"\n', "tests/external/new/plain/src/lib.rs": "pub fn plain() {}\n"}
        def planted(crate: str) -> dict:
            tmp = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, tmp)
            fault = f"PF-{crate}.mut-false"
            (tmp / "faults").mkdir()
            (tmp / "faults" / f"{fault}.toml").write_text(f'# refused with: error: postcondition not satisfied\n[planted_features.expect."{fault}"]\nsite = "x"\n')
            tool = tmp / "mutants"  # it refuses the fault, in its log's words
            tool.write_text(f"#!/bin/sh\nmkdir -p target/verus-mutants/logs\necho 'error: postcondition not satisfied' > 'target/verus-mutants/logs/{fault}.log'\n")
            tool.chmod(0o755)
            return {"part": "--mutants", "files": new, "faults": tmp / "faults", "mutants": tool}
        r = self.run_script("new", **planted("external-new-client"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(re.findall(r"external: (\S+) is proved", r.stdout), ["external-new-client"])  # clean, before the fault
        self.assertIn("1 of 1 planted faults are refused with their own words", r.stdout)
        for name, crate in (("no such crate", "external-client"), ("a crate that Verus skips", "external-new-plain")):
            with self.subTest(name):
                self.refused(f"a fault is planted in a crate that is not here, or that does not ask for Verus: ['{crate}']", 2, **planted(crate))

    def planter(self) -> tuple[Path, Path]:
        """A stand-in for verus-mutants that refuses each fault it is given, in the words of the fault's own file, and the list where it writes them: a line `ALL` for a run that names none."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        tool, given = tmp / "mutants", tmp / "given"
        given.write_text("")
        tool.write_text(f"""#!/usr/bin/env python3
import re, sys
from pathlib import Path
if sys.argv[2] == "list":
    sys.exit()
ids = [a.removeprefix("--mutant=") for a in sys.argv if a.startswith("--mutant=")]
with open({str(given)!r}, "a") as f:
    f.write("".join(i + "\\n" for i in ids or ["ALL"]))
logs = Path("target/verus-mutants/logs")
logs.mkdir(parents=True, exist_ok=True)
for i in ids:
    if (at := Path("{FAULTS}", i + ".toml")).exists():
        (logs / (i + ".log")).write_text("error " + " ".join(re.findall(r"(?m)^# refused with: (.+)$", at.read_text())))
""")
        tool.chmod(0o755)
        return tool, given

    def faults_there(self) -> list[str]:
        """Every planted fault by the files alone: those of planted-faults by their names, and the edits of mutants.toml."""
        tree = WS / "tests" / "external"
        return sorted([f.stem for f in (tree / FAULTS).glob("*.toml")] + [m["id"] for m in tomllib.loads((tree / "mutants.toml").read_text())["manual_mutant"]])

    def faults_by_part(self) -> dict[str, list[str]]:
        """The same by the files alone, for each part that is proved: a planted fault names its crate, and an edit its file. A part without a fault has an empty list."""
        part_of = {m["package"]["name"]: at.split("/")[0] for at, m in outside().items() if asks(m)}
        by: dict[str, list[str]] = {p: [] for p in part_of.values()}
        edits = tomllib.loads((WS / "tests" / "external" / "mutants.toml").read_text())["manual_mutant"]
        for i in self.faults_there():
            edit = [m["file"].split("/")[0] for m in edits if m["id"] == i]
            by[edit[0] if edit else part_of[i.removeprefix("PF-").rsplit(".", 1)[0]]].append(i)
        return by

    def folders(self, *words: str) -> str:
        """What the script's own list says of the folders of this checkout: `folders` alone, without a copy of the crates and without a proof, so it takes a tenth of a run of the script."""
        [code] = re.findall(r"(?ms)^folders\(\) \{\n.*?^\}\n", (HERE / "external_build.sh").read_text())
        r = subprocess.run(["bash", "-c", f'set -euo pipefail\n{code}folders "$@"', "folders", str(WS / "tests" / "external"), *words], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout

    def planted_by(self, jobs: list[str]) -> list[str]:
        """The faults that `--mutants` plants with the parts of each of these JOBS, all together. That it plants what the list says is test_a_part_plants_its_own_faults_and_no_other's."""
        return sorted(line.split("\t")[1] for job in jobs for line in self.folders("faults", *job.split()).splitlines())

    def jobs_of(self, times: Path, *clock: str) -> list[str]:
        return json.loads(self.folders("parts", str(times), *clock))

    def test_todays_jobs_plant_each_fault_once(self):
        there = self.faults_there()
        self.assertTrue(there)
        r = self.run_script("faults", part="--parts")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        jobs, times = json.loads(r.stdout), HERE / "external_times.tsv"
        self.assertEqual(jobs, self.jobs_of(times, "faults"))
        proofs = self.jobs_of(times, "base") + self.jobs_of(times) + self.jobs_of(times, "after") + self.jobs_of(times, "last")
        self.assertEqual([j for j in jobs if j not in proofs], [], "a job of its own finds nothing built")
        self.assertEqual(self.planted_by(jobs), there)
        self.assertEqual(self.planted_by([""]), there)  # no part: all of them
        self.assertEqual({p: self.planted_by([p]) for p in self.faults_by_part()}, self.faults_by_part())

    def test_the_count_sees_a_fault_that_no_job_plants_and_one_that_two_do(self):
        there, jobs = self.faults_there(), self.jobs_of(HERE / "external_times.tsv", "faults")
        one = min(p for p, ids in self.faults_by_part().items() if ids)
        self.assertEqual(self.planted_by(jobs), there)
        self.assertNotEqual(self.planted_by([job for job in jobs if one not in job.split()]), there)
        self.assertNotEqual(self.planted_by([*jobs, one]), there)

    def test_the_jobs_plant_each_fault_once_whatever_the_times_are(self):
        whose = self.faults_by_part()
        parts, holding = sorted(whose), {p for p in whose if whose[p]}
        short, one = {p: 10 for p in parts}, min(holding)
        file = Path(tempfile.mkdtemp()) / "times.tsv"
        self.addCleanup(shutil.rmtree, file.parent)
        for name, times in (("all equal", short), ("one very long", {**short, one: 599}), ("the others very long", {**short, **{p: 599 for p in parts if not whose[p]}}), ("no line at all", {})):
            with self.subTest(name):
                file.write_text("".join(f"{p}\t{s}\n" for p, s in times.items()))
                jobs = self.jobs_of(file, "faults")
                self.assertEqual(sorted(i for job in jobs for p in job.split() for i in whose[p]), self.faults_there())
                self.assertEqual([job for job in jobs if not holding & set(job.split())], [], "a job with nothing to plant")
                if times:  # without a line the list of the proofs is red, by its seconds
                    proofs = self.jobs_of(file)
                    self.assertEqual([job for job in jobs if job not in proofs], [], "a job of its own finds nothing built")

    def test_a_part_plants_its_own_faults_and_no_other(self):
        """The script itself hands the names of the list to verus-mutants: here for a job of two parts, one with edits of mutants.toml and one without."""
        own = self.faults_by_part()
        holding = [p for p in sorted(own) if own[p]]
        edited = [p for p in holding if any(not i.startswith("PF-") for i in own[p])]
        self.assertTrue(edited)
        parts = edited[:1] + [p for p in holding if p not in edited][:1]
        tool, given = self.planter()
        r = self.run_script(*parts, part="--mutants", mutants=tool)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        mine = sorted(i for p in parts for i in own[p])
        self.assertEqual(sorted(given.read_text().splitlines()), mine)
        self.assertEqual(sorted(re.findall(r"external: (\S+) is proved", r.stdout)), sorted(m["package"]["name"] for at, m in outside().items() if asks(m) and at.split("/")[0] in parts))
        self.assertIn(f"every planted fault is refused: {len(mine)} in {' '.join(sorted(parts))}\n", r.stdout)
        # A part without a fault: one made up, for every folder may hold one, and one of the folders if there is any.
        new = {"tests/external/new/Cargo.toml": '[package]\nname = "external-new"\nmetadata.verus.verify = true\n', "tests/external/new/src/lib.rs": "verus! { }\n"}
        for part in ["new"] + [p for p in sorted(own) if not own[p]][:1]:
            with self.subTest("no fault", part=part):
                tool, given = self.planter()
                r = self.run_script(part, part="--mutants", mutants=tool, files=new)
                self.assertEqual((r.returncode, given.read_text()), (0, ""), r.stdout + r.stderr)
                self.assertIn(f"no fault is planted below {part}, so there is none to refuse", r.stdout)
                self.assertNotIn("every planted fault is refused", r.stdout)

    def test_a_check_of_named_crates_compiles_every_planted_fault(self):
        """29 December: a field of `OpenConfig` got another name, two planted faults said the old one, and only the run every three hours showed it."""
        tool, given = self.planter()
        files = sorted(f.stem for f in (WS / "tests" / "external" / FAULTS).glob("*.toml"))
        r = self.run_script("external-session", part="--check", mutants=tool)
        self.assertEqual((r.returncode, sorted(given.read_text().split())), (0, files), r.stdout + r.stderr)
        self.assertIn(f"external: {len(files)} planted faults compile\n", r.stdout)
        given.write_text("")
        r = self.run_script(part="--check", mutants=tool)  # the plugin and the engine alone, as lint asks: no fault
        self.assertEqual((r.returncode, given.read_text()), (0, ""), r.stdout + r.stderr)
        for says, code, want in ((f"{files[0]}: the compiler refuses it in x.rs::start, where a proof must", 1, f"error: planted faults of tests/external do not compile any more, so they ask Verus nothing: {files[0]}\n"),
                                 ("Error: no space left", 2, "external: verus-mutants gave no answer on the planted faults")):
            with self.subTest(says):
                tool.write_text(f"#!/bin/sh\necho '{says}'\nexit 1\n")
                r = self.run_script("external-session", part="--check", mutants=tool)
                self.assertEqual(r.returncode, code, r.stdout + r.stderr)
                self.assertIn(want, r.stdout + r.stderr)
                print(f"  [{self._testMethodName}] rejected as expected: {want.strip()}")

    def test_a_fault_that_no_job_would_plant_is_refused(self):
        # The crate of the first planted fault, whichever it is, and a part beside its own.
        crate = min(i for i in self.faults_there() if i.startswith("PF-")).removeprefix("PF-").rsplit(".", 1)[0]
        [folder] = [at for at, m in outside().items() if m["package"]["name"] == crate]
        beside = min(p for p in self.faults_by_part() if p != folder.split("/")[0])
        at, fault = f"tests/external/{FAULTS}", f'[planted_features.expect."PF-{crate}.mut-{{0}}"]\nsite = "x"\n'
        edits = (WS / "tests" / "external" / "mutants.toml").read_text()
        first, second = tomllib.loads(edits)["manual_mutant"][:2]
        away = edits.replace(f'file = "{first["file"]}"', 'file = "no-such/Cargo.toml"', 1)
        twice = edits.replace(f'id = "{second["id"]}"', f'id = "{first["id"]}"', 1)
        self.assertTrue(edits != away and edits != twice)
        for name, want, files in (
                ("a file that names no fault", "holds the one fault that it is called by", {f"{at}/PF-{crate}.mut-a.toml": "# nothing\n"}),
                ("a second fault in a file", "holds the one fault that it is called by", {f"{at}/PF-{crate}.mut-a.toml": fault.format("a") + fault.format("b")}),
                ("a file with another name", "holds the one fault that it is called by", {f"{at}/PF-{crate}.mut-a.toml": fault.format("b")}),
                ("a file that verus-mutants does not read", "beside the planted faults: ['more.txt']", {f"{at}/more.txt": ""}),
                ("a fault in the list of the edits", "no other place has one", {"tests/external/mutants.toml": edits + "\n" + fault.format("a")}),
                ("an edit in a crate that no job proves", f"faults that no part holds, so no job would plant them: ['{first['id']}']", {"tests/external/mutants.toml": away}),
                ("one name for two", "two planted faults have one name", {"tests/external/mutants.toml": twice})):
            for only, part in ((("faults",), "--parts"), ((), "--mutants"), ((beside,), "--mutants")):
                with self.subTest(name, part=part, only=only):
                    self.refused(want, 2, only=only, part=part, files=files)
        # Without the feature that a fault's build turns on it can never run, and verus-mutants says so only behind all clean proofs.
        manifest = (WS / "tests" / "external" / folder / "Cargo.toml").read_text()
        self.assertEqual(manifest.count("\nmutant = []\n"), 1)
        for only, part in ((("faults",), "--parts"), ((folder.split("/")[0],), "--mutants")):
            with self.subTest("no feature `mutant`", part=part):
                self.refused(f"so it could never run: ['{crate}']", 2, only=only, part=part, files={f"tests/external/{folder}/Cargo.toml": manifest.replace("\nmutant = []\n", "\n")})
        plain = [(at,) for at in outside() if at.split("/")[0] not in self.faults_by_part() and "/" not in at][:1]
        for wrong in (*plain, (beside, "no-such")):
            with self.subTest(wrong):
                self.refused(f"no crate here is to be proved: ['{wrong[-1]}']", 2, only=wrong, part="--mutants")
        for part, only in (("--mutants", ("",)), ("--mutants", (beside.upper(),)), ("--parts", (beside,))):
            with self.subTest(part, only=only):
                self.assertEqual(self.run_script(*only, part=part).returncode, 2)

    def test_what_is_red_of_the_proofs_alone_keeps_no_fault_from_the_clock(self):
        plain = {"tests/external/new/Cargo.toml": '[package]\nname = "external-new"\n', "tests/external/new/src/lib.rs": "verus! { }\n"}
        holding = {p for p, ids in self.faults_by_part().items() if ids}
        one = min(holding)
        for name, want, files in (("no part has a line", "over 480", {"tools/external_times.tsv": "# none\n"}), ("seconds that are no number", "no line of one part", {"tools/external_times.tsv": f"{one}\tlong\n"}),
                                  ("a part behind itself", f"{one} behind itself", {"tools/external_times.tsv": f"{one}\t9\t{one}\n"}),
                                  ("a second round after nothing", f"first round or the second: ['{one} after no-such']", {"tools/external_times.tsv": f"{one}\t9\tafter no-such\n"}),
                                  ("checked code that does not ask", "so Verus skips it", plain)):
            with self.subTest(name):
                r = self.run_script(part="--parts", files=files)
                self.assertNotEqual(r.returncode, 0, r.stdout)
                self.assertIn(want, r.stderr)
                r = self.run_script("faults", part="--parts", files=files)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertLessEqual(holding, set(" ".join(json.loads(r.stdout)).split()))

    def test_verus_is_asked_once_for_each_crate(self):
        """A second call would compile nothing: the build pool then says that the crate was not verified, and ends a green run as red."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        r = self.run_script(tmp=tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        proved = sorted(re.findall(r"external: (\S+) is proved", r.stdout))
        self.assertGreater(len(proved), 5)
        self.assertEqual(sorted(line.split()[3] for line in (tmp / "calls").read_text().splitlines()), proved)
        self.assertEqual(sorted(json.loads(line)["of"] for line in (tmp / "asked.built").read_text().splitlines()), proved)  # the tool over the build reads the files of each
        self.assertNotIn("compiler-artifact", r.stdout)
        r = self.run_script(names=False)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("cargo named no built file of ", r.stderr)
        print(f"  [{self._testMethodName}] rejected as expected: cargo named no built file")

    def test_what_is_no_verdict_fails(self):
        none, both = "has no verified result in this run", "has a result with errors"
        skipped = "an impl it skipped is refused by:"
        for name, said, want in self.cases((
                ("nothing verified, exit 0", {"plugin": "verification results:: 0 verified, 0 errors"}, f"external-plugin {none}"),
                ("no result, exit 0: a crate cargo takes for unchanged", {"engine": "    Finished"}, f"external-engine {none}"),
                ("an error line beside a good one, exit 0", {"plugin": f"{GOOD}\nverification results:: 6 verified, 1 errors"}, f"external-plugin {both}"),
                ("a good line and a failed cargo", {"cargo": 101}, "Verus does not prove external-"),  # the first one, whichever it is
                ("the rule over the text finds an impl", {"text": 1}, f"{skipped} verus-lint\n"),
                ("the rule over the text could not check", {"text": 2}, "verus-lint did not check (exit 2)"),
                ("the tool over the build finds an impl", {"impls": 1}, f"{skipped} verus-lint-impls\n"),
                ("the tool over the build could not check", {"impls": 2}, "verus-lint-impls did not check (exit 2)"))):
            with self.subTest(name):
                r = self.run_script(**said)
                self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn(want, r.stderr)
                if "did not check" in want:  # a broken tool is no refusal: the planted fault's oracle reads that word
                    self.assertNotIn("refused by", r.stderr)
                print(f"  [{self._testMethodName}] rejected as expected: {want.strip()}")

    def refused(self, want: str, code: int, **said) -> None:
        r = self.run_script(*said.pop("only", ()), **said)
        self.assertEqual(r.returncode, code, r.stdout + r.stderr)
        self.assertIn(want, r.stdout + r.stderr)
        self.assertNotIn("is proved, in", r.stdout)  # before any proof
        print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def test_a_rule_of_the_workspace_is_asked_of_an_outside_crate(self):
        """Which findings are an outside crate's, and what the list of rules left out has to say, is verus-lint's own (its tests/within.rs): here, that it is asked so and that its word counts."""
        found = "error[a-rule-of-tomorrow]: external/plugin/src/half.rs:3:7: m\n  help: read the rule"
        self.refused(found, 1, says=(1, found))
        self.refused("an outside crate breaks a rule of the workspace", 1, says=(1, ""))
        self.refused("verus-lint did not check (exit 2)", 2, says=(2, ""))
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        r = self.run_script(tmp=tmp, says=(0, "warning[size]: external/plugin/src/half.rs:3:7: m"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex((tmp / "asked").read_text(), r"^--config \S+ --workspace \S+ --within external --not-asked \S+/not-asked\.toml\n$")

    def test_no_rule_on_what_is_taken_on_faith_is_left_out(self):
        left = tomllib.loads((WS / "tests" / "external" / "not-asked.toml").read_text())
        self.assertGreater(len(left), 1)
        for rule in ("axioms-at-home", "cfg-on-ghost-stmt", "cfg-select", "ends", "ghost-cfg", "no-assume-new", "no-self-trust", "no-verifier-external", "one-solver", "tcb-external-body",
                     "tcb-markers", "tcb-type-specs", "tcb-unsafe", "test-gate", "type-invariant-construction", "uninterp-outside-tcb", "unread-mod"):
            with self.subTest(rule):
                self.assertTrue((WS / "config/lint-rules" / f"{rule}.toml").exists())
                self.assertNotIn(rule, left, "a rule on what is taken on faith is asked of every outside crate")

    def test_code_that_no_rule_reads_is_refused(self):
        uses = lambda name, path: f'[dependencies.{name}]\npath = "{path}"\n'
        plants = [("unseen-build-script]: external-plugin has a build script", {"plugin": 'build = "build.rs"\n'}),
                  ("unseen-macro]: external-plugin is a macro crate", {"plugin": "[lib]\nproc-macro = true\n"}),
                  ("unseen-promise]: mamba2-ops is proved, and uses rwkv7-model, which is not proved", {"mamba2/ops": uses("rwkv7-model", "../../rwkv7/model")}),
                  ("unseen-path]: helper, in /nowhere/helper, is a member of neither workspace", {"plugin": uses("helper", "/nowhere/helper")}),
                  # Below Coral's folder, and no member of its workspace: a rule reads neither.
                  ("unseen-path]: mamba2-model, in ", {"plugin": uses("mamba2-model", "CORAL_ROOT/tests/external/mamba2/model")})]
        for crate, path, why in (("coral-tcb", "support/sha256", "trusted"), ("coral-fake-driver", "tests/fake-driver", "shell"), ("coral-kernel-h100", "std/kernels/h100", "trusted"), ("coral-planner-lm", "std/planners/lm", "proposer"),
                                 ("coral-device-h100", "std/devices/h100", "an assembly of trusted ones")):
            plants.append((f"unseen-promise]: external-plugin is proved, and uses {crate}, which is {why}", {"plugin": uses(crate, f"CORAL_ROOT/{path}")}))
        for want, crates in self.cases(plants):
            with self.subTest(want):
                self.refused(want, 1, crates=crates)

    def test_a_proved_crate_reaches_no_plain_code_through_the_sdk(self):
        """The SDK holds names of proved and of plain crates. Which of them a proved crate names is asked of each path, in every form that Rust has for one."""
        at, sdk = "tests/external/session/src/lib.rs", "sdk/src/lib.rs"
        code, surface = (WS / at).read_text(), (WS / sdk).read_text()
        named = "error[through-sdk]: external-session is proved, and session/src/lib.rs names coral"
        plants = [(f"{named}::plan::plans_on_gpus, of std/planners/lm, which is proposer", {at: code + "use coral::plan::{plans_on_gpus, Placement};\n"}),
                  (f"{named}::author::session::Clients::default, of server/worker, which is shell", {at: code + "fn planted() { let _ = ::coral::author::session::Clients::default(); }\n"}),
                  (f"{named}::author::device::record_op, of runtime/submission, which is trusted", {at: code + "use coral::author::{device::record_op as r, library};\n"}),
                  (f"{named}::plan, of std/planners/lm, which is proposer", {at: code + "use coral::plan;\n"}),  # a module: all that is below it
                  (f"{named}, of ", {at: code + "use coral as c;\n"}), (f"{named}, of ", {at: code + "use coral::*;\n"}),
                  ("external: the SDK holds modules and re-exports alone", {sdk: surface + "pub fn planted() {}\n"}),
                  ("external: a re-export of the SDK that this check does not read", {sdk: surface + "pub use coral_planner_lm::*;\n"}),
                  ("gives the SDK the name ['c']", {"tests/external/session/Cargo.toml": (WS / "tests/external/session/Cargo.toml").read_text().replace("coral = { package", "c = { package")})]
        for want, files in self.cases(plants):
            with self.subTest(want):
                self.refused(want, 1, files=files)
        plain = code + "// coral::plan::plans_on_gpus\nuse coral::plan::Placement;\n"  # positive control: a text, and plain data
        r = self.run_script("session", files={at: plain})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout, "external: [1-9][0-9]* paths through the SDK, each to a proved crate")

    def test_a_proved_crate_reaches_no_plain_code_through_the_standard_library(self):
        """The same of coral-std, whose names stand behind features: a name counts as there whatever the crate turns on."""
        at, std = "tests/external/std-rewrite/src/lib.rs", crate_path("coral-std", "src/lib.rs")
        code, surface = (WS / at).read_text(), (WS / std).read_text()
        named = "error[through-std]: external-std-rewrite is proved, and std-rewrite/src/lib.rs names coral_std"
        plants = [(f"{named}::models::llama31::Llama31, of std/models/llama31, which is proposer", {at: code + "use coral_std::models::llama31::Llama31;\n"}),
                  (f"{named}::drivers::cuda::LiveCudaFfi::open_on_device, of std/drivers/cuda, which is trusted", {at: code + "fn planted() { let _ = ::coral_std::drivers::cuda::LiveCudaFfi::open_on_device(0); }\n"}),
                  (f"{named}::drivers, of std/drivers/cuda, which is trusted", {at: code + "use coral_std::drivers;\n"}),  # a module: all that is below it
                  (f"{named}, of ", {at: code + "use coral_std as c;\n"}), (f"{named}, of ", {at: code + "use coral_std::*;\n"}),
                  (f"{named}::gone, of nothing that the standard library has", {at: code + "use coral_std::gone;\n"}),
                  (f"{named}::drivers, of std/drivers/cuda", {at: code + "const Q: char = '\"'; use coral_std::drivers; const R: char = '\"';\n"}),  # a quote as a character begins no text
                  (f"{named}::models, of ", {at: code + "use r#coral_std::r#models;\n"}), (f"{named}::models, of ", {at: code + "/* a /* b */ \" */ use coral_std::models; /* \" */\n"}),
                  ("error[through-sdk]: external-std-rewrite is proved, and std-rewrite/src/lib.rs names coral::plan", {at: code + "use coral::plan;\n"}),  # the SDK is asked beside it
                  ("external: the standard library holds modules and re-exports alone", {std: surface + "pub fn planted() {}\n"}),
                  ("gives the standard library the name ['c']", {"tests/external/std-rewrite/Cargo.toml": (WS / "tests/external/std-rewrite/Cargo.toml").read_text().replace("coral_std = { package", "c = { package")})]
        for want, files in self.cases(plants):
            with self.subTest(want):
                self.refused(want, 1, files=files)
        r = self.run_script("std-rewrite")  # positive control: the crate as it is
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for called in ("the SDK", "the standard library"):
            self.assertRegex(r.stdout, f"external: [1-9][0-9]* paths through {called}, each to a proved crate")

    def test_each_planted_fault_names_the_words_of_its_rejection(self):
        faults = sorted((WS / "tests" / "external" / FAULTS).glob("*.toml"))
        self.assertGreater(len(faults), 3)
        self.assertEqual([f.name for f in faults if not re.search(r"(?m)^# refused with: error", f.read_text())], [], "name the error, and the line of code that it quotes")

    def test_each_planted_fault_stands_at_code_that_is_there_once(self):
        """`--sites`, which lint.sh asks before a merge. A fault whose text or place is gone, in a file of its own or in the list, is refused by its name, and nothing is built."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        # The checkout by links, with outside crates of its own: a fault may stand in a crate of Coral's (CORAL_ROOT), and cargo reads the manifests of all.
        ws = tmp / "coral"
        outer = ws / "tests" / "external"
        outer.parent.mkdir(parents=True)
        tree = pristine()  # the harness's copy of this checkout: a listing of the checkout itself would have every edit of a test crate run this test
        for at in (at for top in (tree, tree / outer.parent.name) for at in top.iterdir()):
            if at not in (tree / outer.parent.name, tree / outer.relative_to(ws)):
                (ws / at.relative_to(tree)).symlink_to(at)
        shutil.copytree(WS / "tests" / "external", outer)
        in_file, in_list, below = f"{FAULTS}/PF-external-planner-check.mut-refusal-taken-for-a-yes.toml", "mutants.toml", f"{FAULTS}/PF-external-plugin.mut-op-other-length.toml"
        stale = f"{FAULTS}/PF-external-state.mut-ring-takes-stale.toml"
        n = len(list((outer / FAULTS).glob("*.toml"))) + len(tomllib.loads((outer / in_list).read_text())["manual_mutant"])
        env = {**os.environ, "PATH": f"{os.path.dirname(real_cargo())}{os.pathsep}{os.environ['PATH']}"}
        for name, at, old, new, want in ((None, None, "", "", f"each of the {n} planted faults finds its place"),  # positive control
                                         ("the text of a fault with its own file", in_file, "replace = 'Err(", "replace = 'Gone(", "mut-refusal-taken-for-a-yes: edit of planner/check/src/lib.rs: expected 1"),
                                         ("its place", in_file, 'lib.rs::check"', 'lib.rs::gone"', "mut-refusal-taken-for-a-yes"),
                                         ("a place below CORAL_ROOT", below, 'op.rs::OpSpec::out_len"', 'op.rs::OpSpec::gone"', "mut-op-other-length"),
                                         ("the text of a fault in the list", in_list, 'replace = "use vstd::prelude::*;"', 'replace = "use vstd::gone::*;"', "M-outside-op-verus-skips"),
                                         ("a line that it quotes", stale, "with: forgets_and_links(", "with: forgets_and_gone(", "mut-ring-takes-stale quotes a line that is in no source any more: forgets_and_gone(")):
            with self.subTest(name):
                clean = (outer / at).read_text() if at else ""
                if at:
                    self.assertIn(old, clean)
                    (outer / at).write_text(clean.replace(old, new, 1))
                r = subprocess.run(["bash", str(ws / "tools" / "external_build.sh"), "--sites"], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
                if at:
                    (outer / at).write_text(clean)
                self.assertEqual(r.returncode, 2 if at else 0, r.stdout + r.stderr)
                self.assertIn(want, r.stderr if at else r.stdout)
                if at:
                    self.assertEqual("does not take the list of the planted faults" in r.stderr, at != stale, r.stderr)
                    print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def test_a_planted_fault_expects_the_words_of_a_rule_that_is_asked(self):
        """The long run compares them with what verus-lint prints, `error[<rule>]: <file>:..`."""
        planted = tomllib.loads((WS / "tests" / "external" / "mutants.toml").read_text())["manual_mutant"]
        rules = {m["id"]: r[1] for m in planted if (r := re.fullmatch(r"error\[([\w-]+)\]: external/plugin/src/", m["oracle"]["expected_pattern"]))}
        others = [m["oracle"]["expected_pattern"] for m in planted if m["id"] not in rules]
        self.assertGreaterEqual(len(rules), 7)
        self.assertEqual([x for x in others if not re.match(r"unseen-[\w-]+\]: external-plugin|external: Verus says 0 errors", x)], [])
        left = tomllib.loads((WS / "tests" / "external" / "not-asked.toml").read_text())
        for fault, rule in rules.items():
            with self.subTest(fault):
                self.assertTrue((WS / "config/lint-rules" / f"{rule}.toml").exists())
                self.assertNotIn(rule, left)

    def test_the_table_of_what_a_proved_crate_may_use(self):
        """A package from elsewhere, and all else that cargo-strata refuses here, is planted in its own tests (tests/outside.rs): there is none to fetch."""
        at, table = "tests/external/strata.toml", (WS / "tests" / "external" / "strata.toml").read_text()
        cut = table[:table.index("[[outside.may_use]]")]
        self.refused("unseen-promise]: external-engine is proved, and uses coral-server-worker, which is shell", 1, files={at: cut})
        self.refused("unseen-table]: external-plugin uses support/sha256 with nothing to allow", 1, files={at: table + '\n[[outside.may_use]]\ncrate = "external-plugin"\nuses = "support/sha256"\nreason = "why"\n'})
        self.refused("cargo-strata did not check (exit 2)", 2, files={at: re.sub('reason = ".*"', 'reason = " "', table)})

    def test_a_crate_that_asks_for_verus_is_proved_and_no_crate_is_an_error(self):
        r = self.run_script("server", crates={"server": "metadata.verus.verify = true\n"})
        self.assertIn("outside", r.stdout + r.stderr)
        self.assertIn("external-server is proved", r.stdout)
        self.refused("no crate here is to be proved", 2, only=("server",))

    def test_one_crate_alone(self):
        for crate, other in (("plugin", "engine"), ("engine", "plugin")):
            with self.subTest(crate):
                r = self.run_script(crate)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn(f"external-{crate} is proved", r.stdout)
                self.assertIn("Verus judged every impl", r.stdout)
                self.assertNotIn(f"external-{other} is proved", r.stdout)
        for wrong in (("server",), ("plugin", "no-such"), ("",)):
            with self.subTest(wrong):
                self.assertEqual(self.run_script(*wrong).returncode, 2)
        r = self.run_script("claim", "graph")  # a job of two parts
        self.assertEqual((r.returncode, sorted(re.findall(r"external: (\S+) is proved", r.stdout))), (0, ["external-claim", "external-graph"]), r.stderr)
        self.refused("no crate here is to be proved: server", 2, only=("claim", "server"))  # the second is not lost behind the first

    def test_an_outside_model_is_a_part_of_two_crates(self):
        for model, other in (("rwkv7", "mamba2"), ("mamba2", "rwkv7")):
            with self.subTest(model):
                r = self.run_script(model)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                for said in (f"{model}-ops is proved", f"{model}-library is proved", "Verus judged every impl"):
                    self.assertIn(said, r.stdout)
                self.assertNotIn("external-", r.stdout)
                self.assertNotIn(f"{other}-", r.stdout)

    def left_out(self, tree: Path, proved: str) -> list[str]:
        """The outside crates below TREE that hold checked code, or say that Verus reads them, and whose name PROVED (what `--verus` printed) does not have, or that Verus skips."""
        bad = []
        for toml in sorted(tree.rglob("Cargo.toml")):
            crate = tomllib.loads(toml.read_text())
            if "package" not in crate:
                continue
            name, says = crate["package"]["name"], crate["package"].get("metadata", {}).get("verus", {}).get("verify") is True
            own = lambda f: next(p for p in f.parents if (p / "Cargo.toml").exists()) == toml.parent  # the innermost crate that the file lies in
            holds = any(re.search(r"\bverus(_proof_expr|_spec)?!|#\[verus", f.read_text()) for f in toml.parent.rglob("*.rs") if own(f) and "target" not in f.relative_to(tree).parts)
            if holds and not says:
                bad.append(f"{name}: checked code, and no `verify = true`: Verus skips it")
            elif says and f"{name} is proved" not in proved:
                bad.append(f"{name}: `--verus` does not name it")
        return bad

    def test_every_outside_crate_with_checked_code_is_proved(self):
        proved = self.run_script().stdout
        self.assertGreaterEqual(proved.count(" is proved"), 6)
        self.assertEqual(self.left_out(WS / "tests" / "external", proved), [], "say `verify = true` in its manifest")
        for name, verus, body, want in (("a crate that nobody lists", "[package.metadata.verus]\nverify = true\n", "", "new-ops: `--verus` does not name it"),
                                        ("a crate that Verus skips", "", "verus! { }", "new-ops: checked code, and no `verify = true`: Verus skips it"),
                                        ("plain code", "", "fn plain() {}", None)):
            with self.subTest(name):
                tree = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, tree)
                (tree / "new" / "src").mkdir(parents=True)
                (tree / "new" / "Cargo.toml").write_text(f'[package]\nname = "new-ops"\n{verus}')
                (tree / "new" / "src" / "lib.rs").write_text(body)
                self.assertEqual(self.left_out(tree, proved), [want] if want else [])

    def test_the_tests_pass_only_if_each_file_of_them_ran_some(self):
        ok, none = "test result: ok. 7 passed; 0 failed", "test result: ok. 0 passed; 0 failed"
        files = len(list((WS / "tests" / "external").glob("**/tests/*.rs")))
        self.assertGreater(files, 1)
        r = self.run_script(part="--test", tests="\n".join([none] + [ok] * files))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for name, said, want in (("a failed test", {"tests": "\n".join([ok] * files), "cargo": 101}, "a test of the outside crates fails"),
                                 ("no test, exit 0", {"tests": none}, "tests ran in 0 places"),
                                 ("one file without a test, exit 0", {"tests": "\n".join([ok] * (files - 1) + [none])}, f"tests ran in {files - 1} places")):
            with self.subTest(name):
                r = self.run_script(part="--test", **said)
                self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn(want, r.stderr)

    def planted_run(self, *controls: str, unlisted: str = "") -> subprocess.CompletedProcess:
        """`--mutants` with the pinned verus-mutants itself, with the words that the script gives it, on a package of its own with these faults. A shell command stands in for Verus and says what a build of each would.
        UNLISTED: a fault in the source that has no file."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        fx = tmp / "planted"
        build = r"""case {control} in
  mut-refused) echo 'error: postcondition not satisfied'; echo ' --> app/src/lib.rs:1:1'; echo 'verification results:: 2 verified, 1 errors'; exit 1 ;;
  mut-other-reason) echo 'error: assertion failed'; echo ' --> app/src/lib.rs:1:1'; echo 'verification results:: 2 verified, 1 errors'; exit 1 ;;
  mut-no-words) echo 'error: postcondition not satisfied'; echo ' --> app/src/lib.rs:1:1'; echo 'verification results:: 2 verified, 1 errors'; exit 1 ;;
  mut-slow) sleep 60 ;;
  mut-no-build) echo 'error: failed to load source for dependency `vstd`'; exit 101 ;;
  mut-accepted) d=$CARGO_TARGET_DIR/debug/.fingerprint/external-plugin-0123456789abcdef; mkdir -p $d; printf '%s' '{"features":"[\"mutant\"]"}' > $d/lib-external_plugin.json
    echo 'verification results:: 3 verified, 0 errors' ;;
esac"""
        files = {"Cargo.toml": '[workspace]\nmembers = ["app"]\nresolver = "2"\n',
                 "app/Cargo.toml": '[package]\nname = "external-plugin"\nversion = "0.0.0"\nedition = "2021"\n\n[features]\nmutant = []\n',
                 "app/src/lib.rs": "pub fn f() {}\n" + "".join(f'#[cfg(all(feature = "mutant", verus_mutant = "{c}"))]\nconst C{i}: () = ();\n' for i, c in enumerate([*controls, unlisted][:len(controls) + bool(unlisted)])),
                 CONFIG: f"include = [\"{FAULTS}\"]\n\n[planted_features]\nprefix = \"mut-\"\nrequire_sites = true\ncommand = [\"sh\", \"-c\", '''{build}''']\nbaseline_command = [\"true\"]\n\n[verification]\ntimeout_seconds = 2\n"}
        for c in controls:
            words = "" if c == "mut-no-words" else "# refused with: error: postcondition not satisfied\n"
            files[f"{FAULTS}/PF-external-plugin.{c}.toml"] = f'{words}[planted_features.expect."PF-external-plugin.{c}"]\nsite = "app/src/lib.rs::f"\n'
        for name, body in files.items():
            (fx / name).parent.mkdir(parents=True, exist_ok=True)
            (fx / name).write_text(body)
        # The faults of mutants.toml need the real Verus, so --manual-only is left out here.
        tool = tmp / "mutants"
        tool.write_text(f"""#!/usr/bin/env bash
case "$*" in *--manual-only*) exit 0 ;; esac
flags=("${{@:1:$#-2}}")  # but for `--manifest-path` and the copy, which has other crates
cd "{fx}" && PATH="{os.path.dirname(real_cargo())}:$PATH" CARGO_TARGET_DIR="{tmp}/planted-target" "{tools()["VERUS_MUTANTS"]}" "${{flags[@]}}" --manifest-path "{fx}"
rc=$?
cd "$OLDPWD"
case "$*" in *" run "*) mkdir -p target && cp -R "{fx}/target/verus-mutants" target/ ;; esac
exit $rc
""")
        tool.chmod(0o755)
        return self.run_script(part="--mutants", tmp=tmp, mutants=tool, faults=fx / FAULTS)

    def test_a_planted_fault_counts_only_when_its_own_check_refuses_it(self):
        for control, code, want in self.cases((
                                    (None, 0, "every planted fault is refused"),  # positive control
                                    ("mut-slow", 2, "no verdict on a planted fault: Error: one or more mutants timed out"),
                                    ("mut-no-build", 2, "no verdict on a planted fault: Error: one or more mutation oracles failed for infrastructure reasons"),
                                    ("mut-accepted", 1, "a planted fault is not refused by its own check"),
                                    ("mut-other-reason", 1, "PF-external-plugin.mut-other-reason is not refused with its own words"),
                                    ("mut-no-words", 1, "PF-external-plugin.mut-no-words is not refused with its own words: its file names none"))):
            with self.subTest(control):
                r = self.planted_run("mut-refused", *([control] if control else []))  # beside one that is refused, which hides nothing
                self.assertEqual(r.returncode, code, r.stdout + r.stderr)
                if control is None:
                    self.assertIn(want, r.stdout)
                    continue
                self.assertIn(want, r.stderr)
                self.assertNotIn("every planted fault is refused", r.stdout)
                print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def test_a_fault_in_the_source_without_a_file_is_refused(self):
        r = self.planted_run("mut-refused", unlisted="mut-in-the-source-alone")  # the run would name the first and say nothing of this one
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("planted control PF-external-plugin.mut-in-the-source-alone has no expect entry", r.stderr)
        self.assertIn("verus-mutants does not take the list of the planted faults", r.stderr)
        self.assertNotIn("is proved, in", r.stdout)

    def test_the_second_run_finds_what_did_not_change(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        built = tmp / "target" / "external-verus" / "coral"
        r = self.run_script(tmp=tmp, files={"a.rs": "a", "b.rs": "b", "gone.rs": "g", "target/x": "x"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse((built / "target").exists())
        saw = (tmp / "saw").read_text()
        self.assertIn(f'"{built}/core/spec"', saw)  # the crates cargo builds are the copy's, not the checkout's
        self.assertNotIn("runner1", saw)
        old = 1_000_000_000
        for f in ("a.rs", "b.rs"):
            os.utime(built / f, (old, old))
        # Another runner's checkout, whose files are all newer; one differs, and one is gone.
        r = self.run_script(tmp=tmp, runner="runner2", files={"a.rs": "a", "b.rs": "changed"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((tmp / "saw").read_text(), saw)
        self.assertEqual((built / "a.rs").stat().st_mtime, old)
        self.assertEqual((built / "b.rs").read_text(), "changed")
        self.assertGreater((built / "b.rs").stat().st_mtime, old)
        self.assertFalse((built / "gone.rs").exists())

    def test_a_changed_file_is_new_though_its_checkout_is_old(self):
        # Another runner checked the file out long ago: with the time it has there, cargo would take the last build for one of these bytes.
        src, dst = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        for d in (src, dst):
            self.addCleanup(shutil.rmtree, d)
        (src / "a.rs").write_text("new")
        (dst / "a.rs").write_text("old")
        os.utime(src / "a.rs", (1_000_000_000, 1_000_000_000))
        before = (dst / "a.rs").stat().st_mtime
        subprocess.run(["python3", str(HERE / "sync_tree.py"), str(src), str(dst)], check=True)
        self.assertEqual((dst / "a.rs").read_text(), "new")
        self.assertGreaterEqual((dst / "a.rs").stat().st_mtime, before)

    def test_no_cache_folder_of_python_is_copied(self):
        # Another step's python renames its files there meanwhile: one can be gone before it is read, which stops the copy.
        src, dst = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        for d in (src, dst):
            self.addCleanup(shutil.rmtree, d)
        (src / "tools" / "__pycache__").mkdir(parents=True)
        (src / "tools" / "a.py").write_text("a")
        (src / "tools" / "__pycache__" / "a.pyc.1").symlink_to(src / "gone")
        subprocess.run(["python3", str(HERE / "sync_tree.py"), str(src), str(dst)], check=True)
        self.assertEqual(sorted(p.name for p in (dst / "tools").iterdir()), ["a.py"])

    def test_the_rule_by_names_reads_no_crate_that_the_outside_one_does_not_use(self):
        """A trait of std/ops/shaped has the name of one in rwkv7/ops, which knows nothing of that crate."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        r = self.run_script("rwkv7", tmp=tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        got = tomllib.loads((tmp / "asked.members").read_text())["workspace"]["members"]
        for m in ("external/rwkv7/ops", "external/rwkv7/library", "plan/ir", "core/spec"):
            self.assertIn(m, got)
        self.assertEqual([m for m in got if m == "std/ops/shaped" or m.startswith(("external/mamba2", "external/plugin", "/"))], [])
        # The manifest that the rule gets: these members and no glob of the workspace's own list.
        sed = next(ln for ln in (HERE / "external_build.sh").read_text().splitlines() if "/^members" in ln).split(' "$ws')[0].strip()
        made = subprocess.run(["bash", "-c", f'members=\'"plan/ir"\'; {sed} "$1"', "_", str(WS / "Cargo.toml")], capture_output=True, text=True, check=True).stdout
        self.assertEqual(tomllib.loads(made)["workspace"]["members"], ["plan/ir"])

    def without_a_job(self, workflow: str, jobs: list[str]) -> list[str]:
        """The folders with a crate to prove that are not in one job and no other, by the JOBS that the script printed; and what of the way from there to Verus the text of the WORKFLOW does not have."""
        way = ("    outputs:\n      base: ${{ steps.parts.outputs.base }}\n      early: ${{ steps.parts.outputs.early }}\n      parts: ${{ steps.parts.outputs.parts }}\n      after: ${{ steps.parts.outputs.after }}\n      last: ${{ steps.parts.outputs.last }}\n",
               "        id: parts\n        continue-on-error: ${{ github.event_name == 'schedule' }}  # a fault of the list never keeps the clock's `faults` from their run: without a list `verus` is left out, and the next push is red by it\n        run: |\n          base=$($IN_IMAGE bash coral/tools/external_build.sh --parts base)\n          early=$($IN_IMAGE bash coral/tools/external_build.sh --parts early)\n          parts=$($IN_IMAGE bash coral/tools/external_build.sh --parts late)\n          after=$($IN_IMAGE bash coral/tools/external_build.sh --parts after)\n          last=$($IN_IMAGE bash coral/tools/external_build.sh --parts last)\n          echo \"base=$base\" >> \"$GITHUB_OUTPUT\"\n          echo \"early=$early\" >> \"$GITHUB_OUTPUT\"\n          echo \"parts=$parts\" >> \"$GITHUB_OUTPUT\"\n          echo \"after=$after\" >> \"$GITHUB_OUTPUT\"\n          echo \"last=$last\" >> \"$GITHUB_OUTPUT\"\n",
               "\n  verus_base:\n    needs: tools\n    if: ${{ needs.tools.outputs.base != '' && needs.tools.outputs.base != '[]' }}\n", "\n        parts: ${{ fromJSON(needs.tools.outputs.base) }}\n",
               "\n  verus_early:\n    needs: [tools, chain_first]\n    if: ${{ needs.tools.outputs.early != '' && needs.tools.outputs.early != '[]' }}\n", "\n        parts: ${{ fromJSON(needs.tools.outputs.early) }}\n",
               "\n  verus:\n    needs: [tools, chain_next]\n    if: ${{ !cancelled() && needs.tools.outputs.parts != '' && needs.tools.outputs.parts != '[]' }}\n", "\n        parts: ${{ fromJSON(needs.tools.outputs.parts) }}\n",
               "\n  verus_after:\n    needs: [tools, verus_base]\n    if: ${{ !cancelled() && needs.tools.outputs.after != '' && needs.tools.outputs.after != '[]' }}\n", "\n        parts: ${{ fromJSON(needs.tools.outputs.after) }}\n", "\n    steps: &proofs\n",
               "\n  verus_last:\n    needs: [tools, verus_after]\n    if: ${{ !cancelled() && needs.tools.outputs.last != '' && needs.tools.outputs.last != '[]' }}\n", "\n        parts: ${{ fromJSON(needs.tools.outputs.last) }}\n", "\n          PARTS: ${{ matrix.parts }}\n", " $IN_IMAGE bash coral/tools/external_build.sh --verus $PARTS\n")
        has = " ".join(jobs).split()
        return [f"not in the workflow: {line.strip()}" for line in way if workflow.count(line) != 1] + (["a later round has steps of its own"] if workflow.count("\n    steps: *proofs\n") != 4 else []) + sorted(p for p in {at.split("/")[0] for at, m in outside().items() if asks(m)} if has.count(p) != 1)

    def test_the_workflow_proves_each_crate_and_cuts_no_run(self):
        text = (WS.parent / ".github" / "workflows" / "coral-main-external.yml").read_text()
        jobs = []
        for later in ("base", "early", "late", "after", "last"):
            r = self.run_script(later, part="--parts")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            jobs += json.loads(r.stdout)
        self.assertGreaterEqual(len(jobs), 8)
        self.assertEqual(self.without_a_job(text, jobs), [])  # each part with a crate to prove is in one job
        self.assertEqual(sorted(" ".join(jobs).split()), sorted({at.split("/")[0] for at, m in outside().items() if asks(m)}))  # and none without
        self.assertEqual(self.without_a_job(text, [" ".join(p for p in job.split() if p != "graph") for job in jobs]), ["graph"])
        self.assertEqual(self.without_a_job(text, [*jobs, "graph"]), ["graph"])
        fixed = text.replace("${{ fromJSON(needs.tools.outputs.parts) }}", "[plugin, engine]")
        self.assertEqual(len(self.without_a_job(fixed, jobs)), 1, "a list by hand goes unseen")
        for name, planted in (("no list of the second round", text.replace("          after=$($IN_IMAGE", "          # after=$($IN_IMAGE")), ("the second round is left out with a red first one", text.replace("!cancelled() && needs.tools.outputs.after", "needs.tools.outputs.after")),
                              ("beside the first round", text.replace("    needs: [tools, verus_base]\n", "    needs: tools\n")), ("no list of the base", text.replace("          base=$($IN_IMAGE", "          # base=$($IN_IMAGE")), ("the second round proves the first one's parts", text.replace("fromJSON(needs.tools.outputs.after)", "fromJSON(needs.tools.outputs.parts)")),
                              ("the second round has steps of its own", text.replace("    steps: *proofs\n", "    steps:\n      - run: 'true'\n", 1)),
                              ("no list of the third round", text.replace("          last=$($IN_IMAGE", "          # last=$($IN_IMAGE")), ("the third round beside the second", text.replace("    needs: [tools, verus_after]\n", "    needs: [tools, verus_base]\n")),
                              ("the third round proves the second one's parts", text.replace("fromJSON(needs.tools.outputs.last)", "fromJSON(needs.tools.outputs.after)"))):
            with self.subTest(name):
                self.assertNotEqual(planted, text)
                self.assertNotEqual(self.without_a_job(planted, jobs), [])
        self.assertIn("external_build.sh --test\n", text)
        self.assertIn("  cancel-in-progress: false\n", text)

    def out_of_step(self, text: str) -> list[str]:
        """What keeps the job `faults` of the workflow TEXT from its run by the clock, from the build folder of its proofs, or in a wait for them on its own ten minutes."""
        jobs = {name: body for name, body in re.findall(r"(?ms)^  (\w+):\n(.*?)(?=^  \w+:$|\Z)", text.split("\njobs:\n")[1])}
        turn = "    concurrency:\n      group: coral-main-external-folder ${{ github.event_name }} ${{ fromJSON(needs.tools.outputs.folders)[matrix.parts] }}\n      cancel-in-progress: false\n      queue: max\n"
        folder = '          FOLDER: ${{ fromJSON(needs.tools.outputs.folders)[matrix.parts] }}\n', 'env CARGO_TARGET_DIR="$CARGO_TARGET_DIR/${FOLDER:?of no job}"'
        need = {"the list is not asked for by the clock": ("tools", "        id: faults\n        if: ${{ github.event_name != 'push' }}\n        run: |\n          faults=$($IN_IMAGE bash coral/tools/external_build.sh --parts faults)\n          echo \"faults=$faults\" >> \"$GITHUB_OUTPUT\"\n"),
                "the folders are not asked for in each run": ("tools", "        id: folders\n        run: |\n          folders=$($IN_IMAGE bash coral/tools/external_build.sh --parts folders)\n          echo \"folders=$folders\" >> \"$GITHUB_OUTPUT\"\n"),
                "the folders do not come out": ("tools", "      folders: ${{ steps.folders.outputs.folders }}\n"),
                "the second round has no turn with the first": ("verus_after", turn), "the third round has no turn with the first": ("verus_last", turn),
                "the list does not come out": ("tools", "      faults: ${{ steps.faults.outputs.faults }}\n"),
                "no proofs before the faults of the clock": ("verus", "    needs: [tools, chain_next]\n    if: ${{ !cancelled() && needs.tools.outputs.parts != '' && needs.tools.outputs.parts != '[]' }}\n"),
                "a red list of the proofs keeps the clock from the faults": ("tools", "        id: parts\n        continue-on-error: ${{ github.event_name == 'schedule' }}  #"),
                "not the jobs of the list": ("faults", "        parts: ${{ fromJSON(needs.tools.outputs.faults) }}\n"),
                "beside the proofs, or not without them": ("faults", "    needs: [tools, verus_base, verus_early, verus, verus_after, verus_last]\n    if: ${{ !cancelled() && needs.tools.result == 'success' && github.event_name != 'push' }}\n"),
                "the faults have no turn of their own kind of run with the proofs": ("faults", turn), "the proofs have no turn of their own kind of run with the faults": ("verus", turn),
                "the proofs have another folder": ("verus_base", folder[1]), "the faults have another folder": ("faults", folder[1]),
                "the proofs do not ask for their folder": ("verus_base", folder[0]), "the faults do not ask for their folder": ("faults", folder[0]),
                "not the parts of the job": ("faults", "          FAULTS_OF: ${{ matrix.parts }}\n"), "all faults in each job": ("faults", " $IN_IMAGE bash coral/tools/external_build.sh --mutants $FAULTS_OF\n")}
        return [why for why, (job, line) in need.items() if jobs.get(job, "").count(line) != 1] + \
            [f"{name}: another limit than ten minutes" for name, body in jobs.items() if re.findall(r"timeout-minutes: (.*)", body) != ["10"]]

    def test_the_faults_find_what_the_proofs_built_and_wait_off_the_clock(self):
        text = (WS.parent / ".github" / "workflows" / "coral-main-external.yml").read_text()
        self.assertEqual(self.out_of_step(text), [])
        head, tail = text.split("\n  faults:\n    #")
        turn = "      group: coral-main-external-folder ${{ github.event_name }} ${{ fromJSON(needs.tools.outputs.folders)[matrix.parts] }}\n"
        front, second = head.split("\n  verus_after:\n")
        for name, planted, want in (
                ("only after a push", text.replace("id: faults\n        if: ${{ github.event_name != 'push' }}", "id: faults\n        if: ${{ github.event_name == 'push' }}"), "the list is not asked for by the clock"),
                ("a list by hand", text.replace("${{ fromJSON(needs.tools.outputs.faults) }}", "[plugin]"), "not the jobs of the list"),
                ("skipped with the proofs", f"{head}\n  faults:\n    #" + tail.replace("!cancelled() && ", ""), "beside the proofs, or not without them"),
                ("the clock without proofs", text.replace("if: ${{ !cancelled() && needs.tools.outputs.parts != '' && needs.tools.outputs.parts != '[]' }}", "if: ${{ github.event_name != 'schedule' }}"), "no proofs before the faults of the clock"),
                ("a red list ends the clock's run", text.replace("continue-on-error: ${{ github.event_name == 'schedule' }}", "continue-on-error: false"), "a red list of the proofs keeps the clock from the faults"),
                ("a third job cancels the proofs that wait", front.replace("      queue: max\n", "") + "\n  verus_after:\n" + second + f"\n  faults:\n    #{tail}", "the proofs have no turn of their own kind of run with the faults"),
                ("a third job cancels the faults that wait", f"{head}\n  faults:\n    #" + tail.replace("      queue: max\n", ""), "the faults have no turn of their own kind of run with the proofs"),
                ("a third job cancels the second round", f"{front}\n  verus_after:\n" + second.replace("      queue: max\n", "", 1) + f"\n  faults:\n    #{tail}", "the second round has no turn with the first"),
                ("faults before the second round", text.replace("needs: [tools, verus_base, verus_early, verus, verus_after, verus_last]", "needs: [tools, verus_base, verus_early, verus, verus_last]"), "beside the proofs, or not without them"),
                ("faults before the third round", text.replace("needs: [tools, verus_base, verus_early, verus, verus_after, verus_last]", "needs: [tools, verus_base, verus_early, verus, verus_after]"), "beside the proofs, or not without them"),
                ("the third round waits on its clock", f"{front}\n  verus_after:\n" + second.replace(turn, "      group: last\n").replace("      group: last\n", turn, 1) + f"\n  faults:\n    #{tail}", "the third round has no turn with the first"),
                ("folders for the clock alone", text.replace("        id: folders\n", "        id: folders\n        if: ${{ github.event_name == 'schedule' }}\n"), "the folders are not asked for in each run"),
                ("no folder for the faults", f"{head}\n  faults:\n    #" + tail.replace("          FOLDER: ", "          PLACE: "), "the faults do not ask for their folder"),
                ("no turn for the faults", f"{head}\n  faults:\n    #" + tail.replace(turn, "      group: faults\n"), "the faults have no turn of their own kind of run with the proofs"),
                ("no turn for the proofs", front.replace(turn, "      group: verus\n") + "\n  verus_after:\n" + second + f"\n  faults:\n    #{tail}", "the proofs have no turn of their own kind of run with the faults"),
                ("the clock waits for a push", front.replace(turn, "      group: coral-main-external-folder ${{ matrix.parts }}\n") + "\n  verus_after:\n" + second + f"\n  faults:\n    #{tail}", "the proofs have no turn of their own kind of run with the faults"),
                ("a folder that nobody warmed", f"{head}\n  faults:\n    #" + tail.replace("${FOLDER:?of no job}", "faults"), "the faults have another folder"),
                ("every job plants all", text.replace("--mutants $FAULTS_OF", "--mutants"), "all faults in each job"),
                ("a longer limit", f"{head}\n  faults:\n    #" + tail.replace("timeout-minutes: 10", "timeout-minutes: 20"), "faults: another limit than ten minutes")):
            with self.subTest(name):
                self.assertNotEqual(planted, text, "nothing is planted")
                self.assertEqual(self.out_of_step(planted), [want])
                print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def astray_tests(self, text: str) -> list[str]:
        """What in the workflow TEXT and the script keeps a test from its run, the tests from the crate that was built for them, or makes them wait on their own ten minutes."""
        jobs = {name: body for name, body in re.findall(r"(?ms)^  (\w+):\n(.*?)(?=^  \w+:$|\Z)", text.split("\njobs:\n")[1])}
        turn = "    concurrency:\n      group: coral-main-external-folder ${{ github.event_name }} tests\n      cancel-in-progress: false\n      queue: max\n"
        run = '          flock -s "$CARGO_TARGET_DIR.lock" env CARGO_TARGET_DIR="$CARGO_TARGET_DIR/tests" \\\n            $IN_IMAGE bash coral/tools/external_build.sh --test'
        need = {"the crate is not built first, or elsewhere": ("tests_first", f"{run} first\n"), "not all the tests, or elsewhere": ("tests", f"{run}\n"),
                "the build is there before the cap is asked": ("tests_first", "    needs: [tools, chain_first]  #"),
                "beside the build, or not without it": ("tests", "    needs: tests_first\n    if: ${{ !cancelled() }}\n"),
                "the build has no turn": ("tests_first", turn), "the tests have no turn": ("tests", turn)}
        return [why for why, (job, line) in need.items() if jobs.get(job, "").count(line) != 1] + \
            [f"{name}: its failure fails no run" for name in ("tests_first", "tests") if "continue-on-error" in jobs.get(name, "")] + \
            [f"{name}: another condition" for name, ifs in (("tests_first", 0), ("tests", 1)) if len(re.findall(r"^ +if: ", jobs.get(name, ""), re.M)) != ifs]

    def test_the_run_of_the_clock_holds_one_runner(self):
        """12-29: beside the three-hourly run, on the same runners, a run of a push took 32 and 50 minutes in place of 14 to 22, and main had no answer for that long."""
        text = (WS.parent / ".github" / "workflows" / "coral-main-external.yml").read_text()
        jobs = re.findall(r"(?m)^  [a-z_]+:$", text.split("\njobs:\n")[1])
        runs = dict(re.findall(r"(?m)^  ([a-z_]+):\n(?:(?:    .*)?\n)*?    runs-on: (.*)$", text.split("\njobs:\n")[1]))
        clock = """github.event_name == 'schedule' && '["self-hosted", "external-clock"]' || '["self-hosted", "external"]'"""
        # The longest chain of a push's run has a runner on a machine that is not full, one for the three: they go on in one folder.
        chain = dict.fromkeys(("verus_base", "verus_after", "verus_last"), f"""${{{{ fromJSON(github.event_name == 'push' && '["self-hosted", "external-chain"]' || {clock}) }}}}""")
        self.assertEqual(runs, dict.fromkeys((j.strip(" :") for j in jobs), f"${{{{ fromJSON({clock}) }}}}") | chain)

    def test_all_the_tests_run_behind_the_crate_that_takes_longest(self):
        text = (WS.parent / ".github" / "workflows" / "coral-main-external.yml").read_text()
        self.assertEqual(self.astray_tests(text), [])
        turn = "      group: coral-main-external-folder ${{ github.event_name }} tests\n      cancel-in-progress: false\n      queue: max\n"
        front, back = text.split("\n  tests:\n")
        both = lambda a, b: f"{a}\n  tests:\n{b}"
        for name, planted, want in (
                ("no build first", text.replace("--test first\n", "--check\n"), "the crate is not built first, or elsewhere"),
                ("the crate in another folder", both(front.replace("$CARGO_TARGET_DIR/tests", "$CARGO_TARGET_DIR/first"), back), "the crate is not built first, or elsewhere"),
                ("the build in place of the tests", both(front, back.replace("--test\n", "--test first\n")), "not all the tests, or elsewhere"),
                ("the build beside the tools", both(front.replace("    needs: [tools, chain_first]  #", "    #"), back), "the build is there before the cap is asked"),
                ("beside the build", both(front, back.replace("    needs: tests_first\n", "")), "beside the build, or not without it"),
                ("no tests after a red build", both(front, back.replace("!cancelled()", "success()", 1)), "beside the build, or not without it"),
                ("the build waits on its clock", both(front.replace(turn, "      group: first\n"), back), "the build has no turn"),
                ("the tests wait on their clock", both(front, back.replace(turn, "      group: tests\n")), "the tests have no turn"),
                ("a job that waits is cancelled", both(front, back.replace("      queue: max\n", "", 1)), "the tests have no turn"),
                ("a red test fails no run", both(front, "    continue-on-error: true\n" + back), "tests: its failure fails no run"),
                ("a step of the tests by a condition", both(front, back.replace("      - name: Tests of the outside crates\n", "      - name: Tests of the outside crates\n        if: ${{ github.event_name == 'push' }}\n")), "tests: another condition")):
            with self.subTest(name):
                self.assertNotEqual(planted, text)
                self.assertEqual(self.astray_tests(planted), [want])
                print(f"  [{self._testMethodName}] rejected as expected: {want}")
        script = (HERE / "external_build.sh").read_text()
        self.assertEqual(script.count("    cargo test --workspace --no-fail-fast "), 1, "the tests of each crate that the folders hold, by no list")
        [crate] = re.findall(r"cargo build --profile test -p (\S+)", script)
        self.assertIn(crate, [tomllib.loads(f.read_text())["package"]["name"] for f in WS.glob("std/kernels/*/Cargo.toml")])

    def test_the_build_before_the_tests_is_no_run_of_them(self):
        r = self.run_script("first", part="--test")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("is built, and no test ran", r.stdout)
        self.assertNotIn("the tests of the outside crates pass", r.stdout)
        self.refused("the crate that the tests wait for longest does not build", 1, only=("first",), part="--test", cargo=1)
        self.assertEqual(self.run_script("last", part="--test").returncode, 2)

    def late_chain(self, text: str) -> list[str]:
        """What in the workflow TEXT makes the longest chain of proofs wait for more than itself. GitHub promises no order in which jobs that wait get a runner, so the others are asked for behind a job that does nothing."""
        jobs = {name: job for name, job in re.findall(r"(?ms)^  (\w+):\n(.*?)(?=^  \w+:$|\Z)", text.split("\njobs:\n")[1])}
        needs = {name: set(re.findall(r"\w+", (re.findall(r"^    needs: ([^#\n]*)", job, re.M) or [""])[0])) for name, job in jobs.items()}
        chain = {"verus_base": {"tools"}, "verus_after": {"tools", "verus_base"}, "verus_last": {"tools", "verus_after"}, "chain_first": {"tools"}, "chain_next": {"verus_base"}}
        out = [f"{name} waits for {sorted(needs[name])}" for name, wants in chain.items() if needs[name] != wants]
        turn = "    concurrency:\n      group: coral-main-external-folder ${{ github.event_name }} ${{ fromJSON(needs.tools.outputs.folders)[matrix.parts] }}\n      cancel-in-progress: false\n      queue: max\n"
        out += [f"{name} has no turn with the faults" for name in ("verus_base", "verus_early") if jobs[name].count(turn) != 1]
        out += [f"{name} holds a runner" for name in ("chain_first", "chain_next") if "    steps:\n      - run: 'true'\n" not in jobs[name] or len(re.findall(r"^ +- ", jobs[name], re.M)) != 1]
        out += [] if "chain_first" not in needs["verus"] else ["verus is asked for before the second round"]
        behind = lambda name: {"chain_first", "chain_next"} & needs[name] or any(behind(n) for n in needs[name])
        return out + [f"{name} is asked for beside the chain" for name in sorted(set(jobs) - set(chain) - {"tools"}) if not behind(name)]

    def test_the_chain_waits_for_nothing_but_itself(self):
        text = (WS.parent / ".github" / "workflows" / "coral-main-external.yml").read_text()
        self.assertEqual(self.late_chain(text), [])
        front, base = text.split("\n  verus_base:\n")
        for name, planted, want in (
                ("the second round waits for the whole first one", text.replace("    needs: [tools, verus_base]\n", "    needs: [tools, verus_base, verus]\n"), ["verus_after waits for ['tools', 'verus', 'verus_base']"]),
                ("the third round too", text.replace("    needs: [tools, verus_after]\n", "    needs: [tools, verus, verus_after]\n"), ["verus_last waits for ['tools', 'verus', 'verus_after']"]),
                ("the base behind the others' job", f"{front}\n  verus_base:\n" + base.replace("    needs: tools\n", "    needs: [tools, chain_first]\n", 1), ["verus_base waits for ['chain_first', 'tools']"]),
                ("the proofs beside it", text.replace("  verus:\n    needs: [tools, chain_next]\n", "  verus:\n    needs: tools\n"), ["verus is asked for beside the chain"]),
                ("the longest of them beside it", text.replace("  verus_early:\n    needs: [tools, chain_first]\n", "  verus_early:\n    needs: tools\n"), ["verus_early is asked for beside the chain"]),
                ("all of them in front of the second round", text.replace("  verus:\n    needs: [tools, chain_next]\n", "  verus:\n    needs: [tools, chain_first]\n"), ["verus is asked for before the second round"]),
                ("the tests beside it", text.replace("  tests_first:\n    needs: [tools, chain_first]  #", "  tests_first:\n    needs: tools  #"), ["tests is asked for beside the chain", "tests_first is asked for beside the chain"]),
                ("the archives beside it", text.replace("  packaged:\n    needs: [tools, chain_first]\n", "  packaged:\n    needs: tools\n"), ["packaged is asked for beside the chain"]),
                ("work before the others", text.replace("      - run: 'true'\n", "      - *checkout\n      - run: 'true'\n"), ["chain_first holds a runner", "chain_next holds a runner"]),
                ("no turn", f"{front}\n  verus_base:\n" + base.replace("      queue: max\n", "", 1), ["verus_base has no turn with the faults"])):
            with self.subTest(name):
                self.assertNotEqual(planted, text)
                self.assertEqual(self.late_chain(planted), want)
                print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def spoilt_builds(self, text: str) -> list[str]:
        """What in the workflow TEXT lets something else write into, or delete, what a job of a run has built for a later one."""
        head, body = text.split("\njobs:\n")
        jobs = {name: job for name, job in re.findall(r"(?ms)^  (\w+):\n(.*?)(?=^  \w+:$|\Z)", body)}
        needs = {name: set(re.findall(r"\w+", (re.findall(r"^    needs: ([^#\n]*)", job, re.M) or [""])[0])) for name, job in jobs.items()}
        ask, grows = '        run: bash ci/self_hosted_target_dir.sh "$TARGET_KEY" --host\n', "        env:\n          TARGET_DIR_CAP_KB: '104857600'\n"
        behind = lambda name: "tools" in needs[name] or any(behind(n) for n in needs[name])
        out = [] if head.count("  TARGET_KEY: coral-main-external${{ github.event_name != 'push' && format('-{0}', github.event_name) || '' }}\n") == 1 else ["one target for a push and the clock"]
        out += [] if "\nconcurrency:\n  group: coral-main-external-${{ github.event_name }}\n  cancel-in-progress: false\n" in head else ["two runs of a kind at a time"]
        out += [] if body.count("bash ci/self_hosted_target_dir.sh") == body.count(ask) == 2 and body.count(f"      - &kept\n        name: Persistent cargo target directory, with what this run has built\n{grows}{ask}") == 1 else ["another target, or a cap in each job"]
        out += [] if jobs["tools"].count(ask) == 1 and "TARGET_DIR_CAP_KB" not in jobs["tools"] else ["no cap at all"]
        for name in sorted(set(jobs) - {"tools"} - {n for n, job in jobs.items() if "external_build.sh" not in job and "*proofs" not in job}):  # who builds
            out += [] if len(re.findall(r"      - [&*]kept\n", jobs[name])) + jobs[name].count("    steps: *proofs\n") == 1 else [f"{name}: not the run's own target"]
            out += [] if behind(name) else [f"{name}: beside the job that asks for the cap"]
        return out

    def test_nothing_spoils_what_a_run_has_built_for_its_later_jobs(self):
        """An older commit's sources written into a build folder between the two rounds of a push make every crate of Coral build again, which can take the job's whole time."""
        text = (WS.parent / ".github" / "workflows" / "coral-main-external.yml").read_text()
        self.assertEqual(self.spoilt_builds(text), [])
        key = "${{ github.event_name != 'push' && format('-{0}', github.event_name) || '' }}"
        for name, planted, want in (
                ("the clock builds in the target of a push", text.replace(f"coral-main-external{key}", "coral-main-external"), ["one target for a push and the clock"]),
                ("a run for each push at once", text.replace("group: coral-main-external-${{ github.event_name }}", "group: coral-main-external-${{ github.run_id }}"), ["two runs of a kind at a time"]),
                ("a place for each branch, and one folder", text.replace("  group: coral-main-external-${{ github.event_name }}\n", "  group: coral-main-external-${{ github.event_name }}-${{ github.ref_name }}\n"), ["two runs of a kind at a time"]),
                ("the cap in each job", text.replace("          TARGET_DIR_CAP_KB: '104857600'\n", "          TARGET_DIR_CAP_KB: '26214400'\n"), ["another target, or a cap in each job"]),
                ("a job with a target by name", text.replace("      - *kept\n", "      - run: bash ci/self_hosted_target_dir.sh coral-main-external --host\n"), None),
                ("the tests' build beside the cap", text.replace("  tests_first:\n    needs: [tools, chain_first]  #", "  tests_first:\n    #"), ["tests: beside the job that asks for the cap", "tests_first: beside the job that asks for the cap"]),
                ("no cap", text.replace('        run: bash ci/self_hosted_target_dir.sh "$TARGET_KEY" --host\n', '        env:\n          TARGET_DIR_CAP_KB: 104857600\n        run: bash ci/self_hosted_target_dir.sh "$TARGET_KEY" --host\n', 1), ["no cap at all"])):
            with self.subTest(name):
                self.assertNotEqual(planted, text)
                got = self.spoilt_builds(planted)
                self.assertEqual(got, want) if want else self.assertIn("another target, or a cap in each job", got)
                print(f"  [{self._testMethodName}] rejected as expected: {got}")

    def unheard(self, text: str) -> list[str]:
        """Why a failure of the job `packaged` in the workflow TEXT would reach nobody. Main's watcher knows a workflow by its name and hears of every job that fails its run, so
        the job has to be one of coral-main-external, has to run after a push, and has to fail the run when the script fails."""
        job = re.search(r"(?ms)^  packaged:\n(.*?)(?=^  \S|\Z)", text)
        if job is None:
            return ["no job `packaged`"]
        cond, run = re.search(r"^    if: (.*)$", job[1], re.M), re.search(r"^        run: (.*)$", job[1], re.M)
        return ([] if re.search(r"^name: coral-main-external$", text, re.M) else ["another workflow name"]) + \
            ([] if cond and cond[1] == "${{ github.event_name != 'schedule' }}" else ["not after each push"]) + \
            ([] if run and run[1].endswith("$IN_IMAGE bash coral/tools/external_build.sh --packaged") else ["the script's exit code is not the step's"]) + \
            (["its failure fails no run"] if "continue-on-error" in job[1] else [])

    def test_a_tool_is_installed_with_the_network_also_beside_the_archives(self):
        """`--packaged` works in a folder whose cargo config says offline. A tool that it lacks, asked for there, is one that cargo refuses to fetch."""
        text = (HERE / "external_build.sh").read_text()
        ask = re.search(r"(?ms)^tool\(\) \{\n.*?^\}\n", text)[0]
        tmp = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, tmp)
        for folder in ("tools", "archives/.cargo"):
            (tmp / folder).mkdir(parents=True)
        (tmp / "archives" / ".cargo" / "config.toml").write_text("[net]\noffline = true\n")
        # As cargo does: a config of the folder it starts in, or of one above, and the variable.
        (tmp / "tools" / "lint.sh").write_text('at=$PWD\nwhile [ "$at" != / ]; do [ ! -e "$at/.cargo/config.toml" ] || { echo "offline by $at" >&2; exit 1; }; at=$(dirname "$at"); done\n'
                                               '[ -z "${CARGO_NET_OFFLINE:-}" ] || { echo "offline by the variable" >&2; exit 1; }\necho THE_TOOL=/bin/sh\n')
        asked = lambda how: subprocess.run(["bash", "-c", f"here={tmp}/tools\n{how}\ntool some-tool THE_TOOL"], capture_output=True, text=True, cwd=tmp / "archives", env={**os.environ, "CARGO_NET_OFFLINE": "true"})
        r = asked(ask)
        self.assertEqual((r.returncode, r.stdout), (0, "/bin/sh\n"), r.stderr)
        for left_out, said in (('cd "$here" && ', "offline by "), ("env -u CARGO_NET_OFFLINE ", "offline by the variable")):  # negative controls
            with self.subTest(left_out):
                self.assertIn(left_out, ask)
                r = asked(ask.replace(left_out, ""))
                self.assertEqual((r.returncode, r.stdout), (1, ""))
                self.assertIn(said, r.stderr)
                print(f"  [{self._testMethodName}] rejected as expected: {said}")

    def test_the_packaged_job_asks_for_its_tool_before_it_stages_the_archives(self):
        """Without the tool the job ends in its first second, by the tool's name, and not behind the archives and a proof."""
        staged = {"tools/publish.py": "print('archives are staged')\n"}
        self.refused("external: lint.sh gave no program cargo-verus-mutants", 1, part="--packaged", files=staged)
        self.assertNotIn("archives are staged", self.run_script(part="--packaged", files=staged).stdout)
        self.assertIn("archives are staged", self.run_script(part="--packaged", files=staged, mutants=Path("/bin/true")).stdout)  # control: with the tool it goes on to them

    def test_each_run_renews_the_time_of_its_build_folder(self):
        """ci/self_hosted_target_dir.sh deletes the folder first whose lock file is the oldest."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        lock = tmp / "target" / "external-verus" / "lock"
        lock.parent.mkdir(parents=True)
        lock.touch()
        os.utime(lock, (1000, 1000))
        self.run_script(tmp=tmp)
        self.assertGreater(lock.stat().st_mtime, 1000)
        self.assertIn('"/*/external-verus/lock', (WS.parent / "ci" / "self_hosted_target_dir.sh").read_text())

    def test_a_failure_of_the_packaged_job_is_heard(self):
        text = (WS.parent / ".github" / "workflows" / "coral-main-external.yml").read_text()
        self.assertEqual(self.unheard(text), [])
        run = "external_build.sh --packaged\n"
        self.assertEqual(text.count(run), 1)
        head, tail = text.split("\n  packaged:\n")
        for name, planted, want in (("the job is renamed", f"{head}\n  archives:\n{tail}", "no job `packaged`"),
                                    ("the workflow is renamed", text.replace("name: coral-main-external\n", "name: coral-external\n", 1), "another workflow name"),
                                    ("only by the clock", f"{head}\n  packaged:\n" + tail.replace("!= 'schedule'", "== 'schedule'", 1), "not after each push"),
                                    ("a failure is swallowed", text.replace(run, run.replace("\n", " || true\n")), "the script's exit code is not the step's"),
                                    ("the job may fail", f"{head}\n  packaged:\n    continue-on-error: true\n{tail}", "its failure fails no run")):
            with self.subTest(name):
                self.assertNotEqual(planted, text, "nothing is planted")
                self.assertEqual(self.unheard(planted), [want])

    # What a check of a graph alone must not build on: plans, their types too, the runtime, the server, a card or a vendor.
    WITH_PLANS = ("plan/", "runtime/", "server/", "engines/", "cli", "engines/shared/", "std/open/", "std/drivers/", "std/backends/", "std/kernels/", "std/devices/",
                  "std/sessions/")

    def stands_on(self, dependencies: dict) -> list[str]:
        """The folders of Coral's crates that DEPENDENCIES lead to, straight or through another."""
        left = [WS / d["path"].removeprefix("CORAL_ROOT/") for d in dependencies.values() if isinstance(d, dict) and d.get("path", "").startswith("CORAL_ROOT/")]
        seen: set[Path] = set()
        while left:
            folder = left.pop().resolve()
            if folder not in seen:
                seen.add(folder)
                m = tomllib.loads((folder / "Cargo.toml").read_text())
                left += [folder / d["path"] for k in ("dependencies", "build-dependencies") for d in m.get(k, {}).values() if isinstance(d, dict) and "path" in d]
        return sorted(f.relative_to(WS.resolve()).as_posix() for f in seen)

    def test_a_graph_is_checked_with_no_plan(self):
        plans = lambda d: [f for f in self.stands_on(d) if f"{f}/".startswith(self.WITH_PLANS)]
        for example in ("optimizer", "graph"):
            of = tomllib.loads((WS / "tests" / "external" / example / "Cargo.toml").read_text())["dependencies"]
            self.assertIn("graph/ir", self.stands_on(of))
            self.assertEqual(plans(of), [])
        through = {"coral-plan-ir": {"path": "CORAL_ROOT/plan/ir"},  # the types of a plan alone, named themselves
                   "coral-rewrite-deepseek4": {"path": "CORAL_ROOT/std/rewrites/deepseek4"},  # a law that reads a number format, and so those types
                   "coral-decode-rules": {"path": "CORAL_ROOT/std/decode/rules"}}  # in none of these folders, and it stands on a crate of the runtime
        for name, more in through.items():
            with self.subTest(name):
                self.assertNotEqual(plans({**of, name: more}), [], "a planted crate goes unseen")

    def test_a_push_to_any_crate_that_an_outside_one_stands_on_starts_the_workflow(self):
        """All of coral/ does, so no request has to write a line for a crate that it brings below an outside one."""
        workflow = (WS.parent / ".github" / "workflows" / "coral-main-external.yml").read_text()

        def paths(text: str) -> list[str]:
            return re.findall(r"paths-ignore", text) + [ln.strip().removeprefix("- ") for ln in text.split("\n    paths:\n")[1].split("\n  schedule:\n")[0].splitlines()]
        whole = ["coral/**", ".github/workflows/coral-main-external.yml"]
        self.assertEqual(paths(workflow), whole)
        for name, planted in (("a list again", workflow.replace("      - coral/**\n", "      - coral/std/**\n      - coral/plan/**\n")),
                              ("a folder taken away", workflow.replace("      - coral/**\n", "      - coral/**\n      - '!coral/std/models/**'\n")),
                              ("the other key", workflow.replace("    paths:\n", "    paths-ignore:\n      - coral/std/**\n    paths:\n"))):
            with self.subTest(name):
                self.assertNotEqual(paths(planted), whole)
                print(f"  [{self._testMethodName}] rejected as expected: {name}")
