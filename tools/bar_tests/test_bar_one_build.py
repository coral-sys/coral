import json
import subprocess
import sys
import tempfile
from pathlib import Path

from bar_harness import HERE


class BarOneBuild:
    """The test lane's one build (bar.sh one_build_py): its `cargo test` commands share one build of all their targets, and
    each runs the binaries and filters it ran when cargo built them one command at a time."""
    PART_OF = "Bar"

    def two_commands(self) -> None:
        """alpha and gamma edited, beta with a named test: two commands without the one build."""
        self.let_named_run()
        d = self.ws / "config/consumers"
        d.mkdir(parents=True, exist_ok=True)
        (d / "90-t.toml").write_text('[premerge]\n"coral/gamma/src/**" = ["beta=tests::first"]\n')
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "a named test of beta"], check=True)
        self.commit("gamma/src/lib.rs", "// edit\n")
        self.commit("alpha/src/lib.rs", "// edit\n")

    def run_test_lane(self, **env):
        for f in ("test.args", "bins.args"):
            (self.stub / f).unlink(missing_ok=True)
        rc, out = self.bar(base="HEAD~2", **env)
        return rc, out, self.args("test").splitlines(), self.ran_binaries()

    def test_one_command_builds_and_the_same_binaries_run(self):
        self.two_commands()
        rc, out, cmds, ran = self.run_test_lane()  # control: no plan, cargo once a command
        self.assertEqual((rc, len(cmds)), (0, 2), out)
        self.assertNotIn("one build for", self.row(out, "test"))
        self.name_targets()
        rc, out, cmds, ran1 = self.run_test_lane()
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(cmds), 1, cmds)
        self.assertIn("-p alpha -p gamma -p beta --lib", cmds[0])
        self.assertEqual([b.split()[0] for b in ran1], [b.split()[0] for b in ran])
        self.assertIn("beta/beta --exact tests::first", ran1)  # with its filter, which the stub cargo drops
        self.assertTrue(ran)
        self.assertIn("one build for 2 of 2 commands", self.row(out, "test"))

    def test_a_failed_one_build_leaves_each_command_to_cargo(self):
        self.two_commands()
        self.name_targets()
        rc, out, cmds, ran = self.run_test_lane(STUB_TEST_FAIL_ON="-p gamma -p beta")  # only the one command selects both
        self.assertEqual((rc, len(cmds)), (0, 3), out)
        self.assertTrue([b for b in ran if b.startswith("beta/")], ran)
        self.assertIn("one build for 0 of 2 commands", self.row(out, "test"))

    def test_control_a_crate_that_does_not_build_fails_the_lane(self):
        self.two_commands()
        self.name_targets()
        rc, out, _, _ = self.run_test_lane(STUB_TEST_FAIL_ON="-p beta")
        self.assertEqual(rc, 1, out)
        self.assertIn("the test build failed", self.row(out, "test"))

    def test_only_the_test_lane_builds_without_debug_info(self):
        self.two_commands()
        rc, out, _, _ = self.run_test_lane(BAR_LANES="0")  # one after another, in one shell: it must not leak
        self.assertEqual(rc, 0, out)
        self.assertEqual(set(self.args("debug").splitlines()), {"test 0", "clippy unset"})

    # plan and pick alone

    ONE_PKGS = {"a": [("lib", "a", True, None), ("test", "it", True, None), ("test", "off", False, None), ("bin", "a", True, None),
                  ("custom-build", "build-script-build", False, None)],
            "b": [("lib", "b", True, None), ("test", "it", True, None), ("test", "gated", True, ["x"])],
            "c": [("test", "only", True, None)],
            "fake": [("lib", "fake", True, None), ("test", "it", True, ["only-by-run-sh"])]}

    def one_build(self, *args: str):
        text = (HERE / "bar.sh").read_text()
        prog = text.split("one_build_py='", 1)[1].split("\n'\n", 1)[0]
        meta = self.build_dir / "meta.json"
        meta.write_text(json.dumps({"packages": [
            {"name": p, "manifest_path": f"/w/{p}/Cargo.toml", "targets": [
                dict({"kind": [k], "name": n, "test": t}, **({"required-features": f} if f else {})) for k, n, t, f in ts]}
            for p, ts in self.ONE_PKGS.items()]}))
        return subprocess.run([sys.executable, "-c", prog, args[0], str(meta), *args[1:]], capture_output=True, text=True)

    def plan_of(self, *cmds: str) -> str:
        self.build_dir = Path(tempfile.mkdtemp(dir=self.tmp))
        (self.build_dir / "plan").write_text("".join(" ".join(a.encode().hex() for a in c.split()) + "\n" for c in cmds))
        return " ".join(self.one_build("plan", str(self.build_dir / "plan")).stdout.split())

    def picked(self, cmd: str, built, features=()) -> list[str] | None:
        """The binaries (`PKG/KIND/NAME ARGS`) a command gets from a build of `built`, None when cargo has to run it."""
        self.build_dir = Path(tempfile.mkdtemp(dir=self.tmp))
        cap, dst = self.build_dir / "cap", self.build_dir / "dst"
        cap.mkdir()
        dst.mkdir()
        lines = [{"reason": "compiler-artifact", "manifest_path": f"/w/{p}/Cargo.toml", "features": list(features),
                  "target": {"kind": [k], "name": n}, "profile": {"test": True}, "executable": f"/t/{p}/{k}/{n}"} for p, k, n in built]
        (self.build_dir / "j").write_text("".join(json.dumps(x) + "\n" for x in lines))
        for i, x in enumerate(lines):
            d = cap / f"run.{i}"
            d.mkdir()
            (d / "cwd").write_text("/w\n")
            (d / "env").write_text("A=1\0")
            (d / "argv").write_text(x["executable"] + "\0")
        r = self.one_build("pick", str(self.build_dir / "j"), str(cap), str(dst), *cmd.split())
        if r.returncode:
            self.assertEqual(list(dst.iterdir()), [], r.stderr)
            return None
        self.assertTrue(all((d / "env").read_text() == "A=1\0" and (d / "cwd").exists() for d in dst.iterdir()))
        return sorted((d / "argv").read_text().rstrip("\0").replace("\0", " ").removeprefix("/t/") for d in dst.iterdir())

    ONE_ALL = [("a", "lib", "a"), ("a", "test", "it"), ("a", "bin", "a"), ("b", "lib", "b"), ("b", "test", "it"), ("c", "test", "only")]

    def test_plan_names_each_target_and_leaves_what_it_cannot_read(self):
        self.assertEqual(self.plan_of("-p a --tests", "-p b --lib -- --exact m::t"), "-p a -p b --lib --bin a --test it")
        self.assertEqual(self.plan_of("-p a --tests"), "")  # one command: nothing to share
        self.assertEqual(self.plan_of("-p a --tests", "-p b --features x --lib"), "")  # features: cargo's
        self.assertEqual(self.plan_of("-p a --tests", "-p b --test gated"), "")
        self.assertEqual(self.plan_of("-p a --tests", "-p gone --lib"), "")
        self.assertEqual(self.plan_of("-p c --tests", "-p b --tests"), "-p c -p b --lib --test only --test it")

    def test_a_package_whose_gated_program_has_a_wanted_name_is_built_by_itself(self):
        # cargo reads `--test it` for every `-p` and refuses the build for fake's `it`
        self.assertEqual(self.plan_of("-p a --tests", "-p fake --lib", "-p c --tests"), "-p a -p c --lib --bin a --test it --test only")
        self.assertEqual(self.plan_of("-p c --tests", "-p fake --lib"), "-p c -p fake --lib --test only")  # no such name: together
        self.assertIsNone(self.picked("-p fake --lib", self.ONE_ALL))  # its own cargo call

    def test_pick_gives_a_command_its_own_binaries_and_filters(self):
        self.assertEqual(self.picked("-p a --tests", self.ONE_ALL), ["a/bin/a", "a/lib/a", "a/test/it"])  # not b's `it`, not `off`
        self.assertEqual(self.picked("-p a -p b --lib -- --exact m::t n::u", self.ONE_ALL), ["a/lib/a --exact m::t n::u", "b/lib/b --exact m::t n::u"])
        self.assertEqual(self.picked("-p b --lib --test it", self.ONE_ALL), ["b/lib/b", "b/test/it"])

    def test_control_a_target_without_exactly_one_binary_is_cargos(self):
        self.assertIsNone(self.picked("-p a --tests", [x for x in self.ONE_ALL if x != ("a", "test", "it")]))
        self.assertIsNone(self.picked("-p a --tests", self.ONE_ALL + [("a", "test", "it")]))
        self.assertIsNone(self.picked("-p a --test gone", self.ONE_ALL))

    def test_a_target_that_needs_features_is_left_out_only_when_they_are_off(self):
        self.assertEqual(self.picked("-p b --tests", self.ONE_ALL, features=["y"]), ["b/lib/b", "b/test/it"])
        self.assertIsNone(self.picked("-p b --tests", self.ONE_ALL, features=["x", "y"]))  # cargo might run it
        self.assertIsNone(self.picked("-p b --tests", [x for x in self.ONE_ALL if x[0] != "b"]))
