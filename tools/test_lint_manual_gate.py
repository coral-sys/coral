#!/usr/bin/env python3
"""lint.sh's manual-mutant step runs a package's controls only when its sources or its entries of the mutant list changed
(with a base), and always without a base; every step reports its seconds. Runs lint.sh's manual_check, with the
manual_rows table and manual_packages helper it reads, against fakes."""
# bar-reads: coral/tools/lint.sh coral/.verus-mutants.toml
import json, os, re, subprocess, tempfile, unittest
from pathlib import Path
HERE = Path(__file__).resolve().parent
LINT = HERE / "lint.sh"


def extract(name):
    """lint.sh's shell function `name`, or (`name=(` ...) its array assignment, as text."""
    text = LINT.read_text()
    if name.endswith("=("):
        i = text.index(f"\n{name}") + 1
        return text[i:text.index("\n)\n", i) + 3]
    i = text.index(f"{name}() {{")
    j = text.index("\n}\n", i) + 3
    return text[i:j]


def not_once(rows, mutants, package_of):
    """A line for each manual mutant (id, file) that is not under exactly one row (package, path) of the package that holds its file: that is how the step runs it (`-p`, and
    `--file` where the path is one file), so one under no row runs nowhere, in silence."""
    out = []
    for i, file in mutants:
        under = [p for p, path in rows if file == path or file.startswith(path + "/")]
        if under != [package_of(file)]:
            out.append(f"{i} ({file}, of {package_of(file)}) is under {len(under)} rows of manual_rows: {under}")
    return out


class EveryManualMutantHasItsRow(unittest.TestCase):
    ROWS = [tuple(r.split()) for r in re.findall(r'(?m)^  "(\S+ \S+)"$', extract("manual_rows=("))]

    @staticmethod
    def package_of(file):
        d = next(d for d in (HERE.parent / file).parents if (d / "Cargo.toml").is_file())
        return re.search(r'(?m)^name = "(\S+)"$', (d / "Cargo.toml").read_text())[1]

    def mutants(self):
        text = (HERE.parent / ".verus-mutants.toml").read_text()
        got = re.findall(r'(?m)^\[\[manual_mutant\]\]\nid = "(\S+)"\nfile = "(\S+)"$', text)
        self.assertEqual(len(got), len(re.findall(r"(?m)^\s*\[\[\s*manual_mutant\s*\]\]", text)), "an entry begins with its id, then its file")
        self.assertGreater(len(got), 60)
        return got

    def test_each_is_under_exactly_one_row(self):
        self.assertEqual(not_once(self.ROWS, self.mutants(), self.package_of), [])

    def test_control_the_rows_of_24_to_27_december_left_three_out(self):
        # Beside the two rows of that time, `device` has one here: its mutants are newer, and the three are what the control is about.
        simt = [("coral-backend-gpu", f"std/backends/gpu/src/{f}") for f in ("backend/vendor.rs", "backend/vendor", "device")]
        old = [r for p, path in self.ROWS for r in (simt if p == "coral-backend-gpu" else [(p, path)])]
        self.assertEqual([x.split()[0] for x in not_once(old, self.mutants(), self.package_of)],
                         ["M-simt-pick-run-weight-input-swapped", "M-simt-coll-words-send-receive-swapped", "M-simt-coll-words-count-halved"])

    def test_control_two_rows_or_another_packages_row_are_refused(self):
        of = lambda file: "a"
        self.assertEqual(not_once([("a", "x")], [("M", "x/f.rs"), ("N", "x")], of), [])
        for rows in ([("a", "x"), ("a", "x/f.rs")], [("b", "x")], [("a", "x/f")], []):
            with self.subTest(rows):
                self.assertEqual(len(not_once(rows, [("M", "x/f.rs")], of)), 1)


class ManualGate(unittest.TestCase):
    def run_check(self, changed, base=True, shard=None, mutants=()):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            subprocess.run(["git", "init", "-q", str(ws)], check=True)
            env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
            (ws / "a").write_text("x")
            subprocess.run(["git", "-C", str(ws), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(ws), "commit", "-qm", "base"], check=True, env=env)
            b = subprocess.run(["git", "-C", str(ws), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            for f in changed:
                (ws / f).parent.mkdir(parents=True, exist_ok=True)
                (ws / f).write_text(changed[f] if isinstance(changed, dict) else "y")
            subprocess.run(["git", "-C", str(ws), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(ws), "commit", "-qm", "head", "--allow-empty"], check=True, env=env)
            log = ws / "vm.log"
            vm = ws / "vm"
            (ws / "list.json").write_text(json.dumps([{"package": p, "id": i} for p, i in mutants]))
            vm.write_text(f"#!/bin/sh\ncase \"$2\" in list) cat {ws}/list.json ;; *) echo \"$@\" >> {log} ;; esac\n")
            (ws / "tools").mkdir(exist_ok=True)
            (ws / "tools/mutate_shard.py").write_text((HERE / "mutate_shard.py").read_text())
            env |= {"CORAL_LINT_MANUAL_SHARD": shard} if shard else {}
            vm.chmod(0o755)
            script = "".join(extract(n) for n in ("manual_rows=(", "manual_packages", "manual_check")) + "\nmanual_check\n"
            subprocess.run(["bash", "-uo", "pipefail", "-c", script], check=True, env=dict(env, vm=str(vm), ws=str(ws), base=b if base else ""),
                           capture_output=True, text=True)
            return log.read_text() if log.exists() else ""

    def test_unrelated_edit_skips_ffi_common(self):
        self.assertNotIn("coral-driver-ffi", self.run_check(["engines/coralserve/codec/src/x.rs"]))

    def test_ffi_common_edit_runs_it(self):  # negative control
        self.assertIn("coral-driver-ffi", self.run_check(["std/drivers/ffi/src/lib.rs"]))

    def test_mutant_list_edit_runs_it(self):
        entry = ('[[manual_mutant]]\nid = "M-x"\nfile = "std/drivers/ffi/src/runtime.rs"\nreplace = "a"\nwith = "b"\n'
                 '[manual_mutant.oracle]\nkind = "test"\ncommand = ["cargo", "test", "-p", "coral-driver-ffi"]\n')
        self.assertIn("coral-driver-ffi", self.run_check({".verus-mutants.toml": entry}))

    def test_another_packages_mutant_edit_skips_ffi_common(self):
        # Only the packages whose entries changed run: an edit of the CUDA driver's mutants is not ffi-common's.
        entry = ('[[manual_mutant]]\nid = "M-y"\nfile = "std/drivers/cuda/src/lib.rs"\nreplace = "a"\nwith = "b"\n'
                 '[manual_mutant.oracle]\nkind = "test"\ncommand = ["cargo", "test", "-p", "coral-driver-cuda"]\n')
        ran = self.run_check({".verus-mutants.toml": entry})
        self.assertNotIn("coral-driver-ffi", ran)
        self.assertIn("coral-driver-cuda", ran)

    def test_a_diff_larger_than_a_pipe_still_runs_it(self):  # a first match that ends git early must not read as "no match" under pipefail
        names = {f"std/drivers/ffi/src/{'n' * 200}{i}.rs": "y" for i in range(900)}
        self.assertIn("coral-driver-ffi", self.run_check(names))
        entry = '[[manual_mutant]]\nid = "M-x"\nfile = "std/drivers/ffi/src/runtime.rs"\nreplace = "a"\nwith = "b"\n'
        self.assertIn("coral-driver-ffi", self.run_check({".verus-mutants.toml": entry + "# a long line of the list\n" * 9000}))

    def test_no_base_runs_it(self):  # main / post-merge: always
        self.assertIn("coral-driver-ffi", self.run_check([], base=False))

    def test_the_parts_of_a_long_package_run_each_mutant_once(self):
        long = "coral-lowering-stablehlo"
        mutants = [(long, f"M-{i}") for i in range(7)] + [("coral-driver-ffi", "M-ffi")]
        runs = [ln.split() for k in (1, 2, 3) for ln in self.run_check([], base=False, shard=f"{k}/3", mutants=mutants).splitlines()]
        mine = [r for r in runs if long in r]
        self.assertEqual(len(mine), 3)
        self.assertEqual(sorted(w for r in mine for w in r if w.startswith("M-")), sorted(i for p, i in mutants if p == long))
        self.assertTrue(all(r[r.index(w) - 1] == "--mutant" for r in mine for w in r if w.startswith("M-")))
        self.assertEqual(len([r for r in runs if "coral-driver-ffi" in r]), 1)  # a package that is not cut runs whole, with no mutant named
        self.assertFalse(any("M-ffi" in r for r in runs))
        whole = [r for r in map(str.split, self.run_check([], base=False, mutants=mutants).splitlines()) if long in r]  # no shard: not cut
        self.assertEqual([[w for w in r if w.startswith("M-")] for r in whole], [[]])

    def test_steps_report_seconds(self):
        self.assertIn('echo "   step $name: rc=$s in $((SECONDS - t0)) s"', extract("step"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
