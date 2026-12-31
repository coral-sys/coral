#!/usr/bin/env python3
"""tools/served_rustc.sh and node-build.sh, on real builds: what goes into a served build beside its cfgs. The compiler is the pinned one and takes nothing
unstable, no other wrapper or rustc stands around ours, each crate from outside is the one of coral/outside.lock, the source is the stage's own, and
nothing of an older build is taken. Each case is built once more with what refuses it taken out."""
# bar-reads: coral/tools/test_served_rustc.py coral/rust-toolchain.toml
# bar-reads: coral/tools/served_rustc.sh coral/tools/served_build_guard.sh
# bar-reads: coral/tools/hardware/lease-kit/node-build.sh coral/tools/hardware/lease-kit/lease-lib.sh
# bar-reads: coral/outside.lock coral/tools/outside_lock.py

import hashlib
import re
import shutil
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from test_served_rustc import (
    ADDS, CHANNEL, COMMIT, CONTROL, GHOST, HONEST, KIT, MANIFEST, Node, OnNode, TOOLS, TREE, UNPACK, UNPACK_ONCE, config, cut, host,
)


class Inputs(OnNode):
    def test_a_crate_from_outside_is_the_one_of_the_tracked_file(self):
        """One real crate from outside, with its entry in coral/outside.lock."""
        name = "cfg-if"
        head, *found = (TOOLS.parent / "outside.lock").read_text().split("[[package]]\n")
        entry = next(e for e in found if e.startswith(f'name = "{name}"\n')).strip() + "\n"
        version, checksum = (re.search(rf'^{k} = "(.*)"$', entry, re.M)[1] for k in ("version", "checksum"))

        def node(lock: str | None, needs: str = "1", **how) -> Node:
            tree = {"math/Cargo.toml": TREE["math/Cargo.toml"] + f'\n[dependencies]\n{name} = "{needs}"\n'}
            if lock is None:
                how["script"] = lambda s: cut(s, "  rm -f Cargo.lock\n", "  rm -f Cargo.lock outside.lock\n")
            return self.node({"tree": {**tree, "outside.lock": lock or ""}, **how})
        file = f"{head}[[package]]\n{entry}"
        spare = '\n[[package]]\nname = "spare"\nversion = "1.0.0"\nsource = "registry+https://github.com/rust-lang/crates.io-index"\n' + f'checksum = "{"0" * 64}"\n'
        older = cut(file, f'version = "{version}"', 'version = "1.0.0"')
        asks = ' &&\n    said=$("$PY" tools/outside_lock.py judge outside.lock Cargo.lock 2>> "$R/logs/lock.log")'

        def gone(s: str) -> str:  # the lock goes between the question and the build
            return cut(s, '  rm -f "$R"/target/release/coral{,.served}', '  rm -f Cargo.lock "$R"/target/release/coral{,.served}')
        lock, server = "STATUS FAIL lock ", "STATUS FAIL server "
        cases = {
            "the file's own": (node(file), HONEST, ""),
            "an entry that no crate uses": (node(file + spare), HONEST, ""),
            "an extra crate": (node(head), lock, f"outside_lock: refused: {name} {version} is not in outside.lock"),
            "a raised version": (node(older, f"={version}"), lock, f"outside_lock: refused: {name} {version} is not in outside.lock, which has 1.0.0"),
            "a changed checksum": (node(cut(file, checksum, "0" * 64)), lock, f"error: checksum for `{name} v{version}` changed between lock files"),
            "no file": (node(None), lock, "outside.lock"),
            "a lock that is gone at the build": (node(file, script=gone), server, "--locked"),
            # Planted controls: without the question the extra crate is in the server; without --locked cargo makes a lock of its own.
            "an extra crate, not asked": (node(head, script=lambda s: cut(s, asks, " && said=")), HONEST, ""),
            "a lock that is gone, without --locked": (node(file, script=lambda s: cut(gone(s), " --locked")), HONEST, ""),
        }
        with ThreadPoolExecutor(6) as ex:
            got = dict(zip(cases, ex.map(lambda c: c[0].build(), cases.values())))
        for what, (n, start, why) in cases.items():
            with self.subTest(what):
                self.assertTrue(got[what].startswith(start) and why in got[what], got[what])
                self.assertEqual((n.build_dir / "target/release/coral").exists(), start == HONEST)
        self.assertIn("not used: spare 1.0.0", (cases["an entry that no crate uses"][0].build_dir / "STATUS").read_text())
        # The whole lock is kept beside the binary, with its digest.
        own = cases["the file's own"][0].build_dir
        kept = own / "bin" / f"coral-server-{COMMIT[:12]}.Cargo.lock"
        self.assertTrue(entry in kept.read_text() and 'name = "coral-math"' in kept.read_text())
        self.assertIn(f"{hashlib.sha256(kept.read_bytes()).hexdigest()}  bin/{kept.name}\n", (own / "SHA256SUMS").read_text())

    def test_nothing_unstable_is_in_a_served_build(self):
        """A crate with a feature of nightly Rust, which a stable rustc takes when RUSTC_BOOTSTRAP is set, and rustc's own unstable switches."""
        nightly = {"math/src/lib.rs": "#![feature(never_type)]\n" + TREE["math/src/lib.rs"]}
        boot, script = {"RUSTC_BOOTSTRAP": "1"}, "math/build.rs"
        sets = {script: 'fn main() {\n    println!("cargo::rustc-env=RUSTC_BOOTSTRAP=1");\n}\n'}
        both = ("bootstrap", "unstable")
        asks = {**nightly, ".cargo/config.toml": '[env]\nRUSTC_BOOTSTRAP = "1"\n'}
        refused, unstable = "served_rustc: a served build refuses ", "served_rustc: a served build refuses the unstable argument "
        cases = {  # what differs from the honest build, the refusals taken out, the environment, and what the build says
            "nightly alone": ({"tree": nightly}, both, {}, "`#![feature]` may not be used on the stable release channel"),  # so the crate needs it
            "the environment": ({"tree": nightly}, (), boot, refused + "RUSTC_BOOTSTRAP"),
            "the environment, set to nothing": ({}, (), {"RUSTC_BOOTSTRAP": ""}, refused + "RUSTC_BOOTSTRAP"),
            "the environment, cargo's variable for its tests": ({}, (), {CHANNEL: "nightly"}, refused + CHANNEL),
            "a cargo config": ({"tree": asks}, (), {}, refused + "RUSTC_BOOTSTRAP"),
            "a build script, which cargo refuses": ({"tree": {**nightly, **sets}}, both, {}, "error: cannot set `RUSTC_BOOTSTRAP=1` from build script of `coral-math"),
            "-Z": ({}, ("bootstrap",), {**boot, "RUSTFLAGS": "-Zthreads=2"}, unstable + "-Zthreads=2"),
            "-Z, two words": ({}, ("bootstrap",), {**boot, "RUSTFLAGS": "-Z threads=2"}, unstable + "-Z"),
            "-Z behind another flag": ({}, ("bootstrap",), {**boot, "RUSTFLAGS": "-gZthreads=2"}, unstable + "-gZthreads=2"),
            # Planted controls: each is real, without the refusal it is in the server that is kept.
            "cargo's variable, not refused": ({}, ("channel",), {CHANNEL: "nightly"}, HONEST),
            "nightly, not refused": ({"tree": nightly}, both, boot, HONEST),
            "a cargo config, not refused": ({"tree": asks}, both, {}, HONEST),
            "-Z, not refused": ({}, both, {**boot, "RUSTFLAGS": "-Zthreads=2"}, HONEST),
            "-Z behind another flag, not refused": ({}, both, {**boot, "RUSTFLAGS": "-gZthreads=2"}, HONEST),
        }
        with ThreadPoolExecutor(6) as ex:
            got = dict(zip(cases, ex.map(lambda c: self.node(c[0], arms=c[1]).build(c[2]), cases.values())))
        for what, (_, _, _, want) in cases.items():
            with self.subTest(what):
                self.assertTrue(got[what] == want if want == HONEST else got[what].startswith("STATUS FAIL server ") and want in got[what], got[what])

    def test_no_other_toolchain_compiles_a_served_build(self):
        """`rustc` as rustup's program, which runs the toolchain that RUSTUP_TOOLCHAIN names. This one stands in for it, with a nightly beside the pinned
        one. `cargo` is the toolchain's own, so that no real rustup looks for a nightly."""
        own = Path(subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True, check=True).stdout.strip()) / "bin"
        proxy = f'#!/bin/sh\ncase ${{RUSTUP_TOOLCHAIN-}} in nightly*) export RUSTC_BOOTSTRAP=1 ;; esac\nexec {own}/rustc "$@"\n'
        nightly = {"math/src/lib.rs": "#![feature(never_type)]\n" + TREE["math/src/lib.rs"]}
        asks = {**nightly, ".cargo/config.toml": '[env]\nRUSTUP_TOOLCHAIN = { value = "nightly", force = true }\n'}
        pinned = re.search(r'^channel = "(.*)"$', TREE["rust-toolchain.toml"], re.M)[1]
        env, keeps = {"RUSTUP_TOOLCHAIN": "nightly"}, lambda s: cut(s, "  unset RUSTUP_TOOLCHAIN ")
        stable = "`#![feature]` may not be used on the stable release channel"
        cases = {
            "the environment, which node-build.sh clears": ({"tree": nightly}, ("toolchain",), env, stable),
            "the environment, not cleared": ({"tree": nightly, "script": keeps}, (), env,
                                             f"served_rustc: a served build refuses RUSTUP_TOOLCHAIN=nightly: the pinned toolchain is {pinned}"),
            "a cargo config, which cargo refuses": ({"tree": asks}, ("toolchain",), {}, "error: setting the `RUSTUP_TOOLCHAIN` environment variable is not supported"),
            "the pinned one, as rustup sets it": ({"tree": {}, "script": keeps}, (), {"RUSTUP_TOOLCHAIN": f"{pinned}-{host()}"}, HONEST),
            # Planted control: neither cleared nor refused, the nightly compiles what the pinned toolchain does not.
            "the environment, neither cleared nor refused": ({"tree": nightly, "script": keeps}, ("toolchain",), env, HONEST),
        }
        nodes = []
        for how, arms, given, _ in cases.values():
            n = self.node(how, arms=arms)
            (n.root / "bin").mkdir(exist_ok=True)
            (n.root / "bin/rustc").write_text(proxy)
            (n.root / "bin/rustc").chmod(0o755)
            (n.root / "bin/cargo").symlink_to(own / "cargo")
            nodes.append((n, given))
        with ThreadPoolExecutor(6) as ex:
            got = dict(zip(cases, ex.map(lambda x: x[0].build(x[1]), nodes)))
        for what, (_, _, _, want) in cases.items():
            with self.subTest(what):
                self.assertTrue(got[what] == want if want == HONEST else got[what].startswith("STATUS FAIL ") and want in got[what], got[what])

    def defective(self, n: Node) -> None:
        """Leaves a server with the defect in `n`'s target dir, built there by hand without the wrapper."""
        n.build(None, "--no-cargo")
        shutil.rmtree(n.build_dir / "src/coral/.cargo", ignore_errors=True)  # node-build.sh unpacks it again
        env = n.env({"RUSTFLAGS": f"--cfg {CONTROL} --cfg {GHOST}", "CARGO_TARGET_DIR": str(n.build_dir / "target"),
                     "RUSTUP_HOME": str(n.root / "rustup")})
        if not (n.root / "rustup").exists():
            del env["RUSTUP_HOME"]
        subprocess.run(["cargo", "build", "--release", "-p", "coral-cli", "--bin", "coral", "--features", "planted"],
                       cwd=n.build_dir / "src/coral", env=env, check=True, capture_output=True)
        out = subprocess.run([str(n.build_dir / "target/release/coral")], capture_output=True, text=True, check=True).stdout
        self.assertIn("DEFECT", out)

    def test_an_older_binary_with_the_defect_is_not_kept(self):
        n = self.node()
        self.defective(n)
        # Built past the wrapper, with nothing in the environment now: the guard finds no record and refuses it.
        guard = ["bash", str(n.build_dir / "src/coral/tools/served_build_guard.sh"), "binary", str(n.build_dir / "target/release/coral"), COMMIT]
        r = subprocess.run(guard, capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("has no record", r.stderr)
        self.assertEqual(n.build(), HONEST)
        # cargo writes elsewhere (`build.target`): the build fails, and the old binary is not taken for the new one.
        elsewhere = config(f'[build]\ntarget = "{host()}"\n')
        old = 'rm -f "$R"/target/release/coral{,.served}'
        for script, want in ((lambda s: s, "STATUS FAIL server"), (lambda s: cut(s, old, "true"), "DEFECT")):
            n = self.node({"script": script, "tree": elsewhere["tree"]})
            self.defective(n)
            self.assertIn(want, n.build())

    def adds(self, name: str, drop: str = "") -> str:
        """A program that runs its arguments with the control's cfg added for coral-math, past any wrapper matching `drop`."""
        p = Path(self.tmp) / name
        first = f"case $1 in {drop}) shift ;; esac" if drop else 'set -- rustc "$@"'
        p.write_text(f"#!/bin/sh\n{first}\n{ADDS}")
        p.chmod(0o755)
        return str(p)

    def around(self, cases: tuple, part: str) -> None:
        """Each of `cases` changes nothing in the server, and without `part` of node-build.sh's build line it does."""
        for how in cases:
            self.assertEqual(self.node(how).build(how.get("env")), HONEST)
            bare = {**how, "script": lambda s: cut(s, part)}  # planted control
            self.assertIn("control=true", self.node(bare).build(how.get("env")))

    def test_no_other_wrapper_runs_around_it(self):
        outer = self.adds("outer.sh", "*served_rustc.sh")
        self.around(({"env": {"RUSTC_WRAPPER": outer}}, config(f'[build]\nrustc-wrapper = "{outer}"\n')), 'RUSTC_WRAPPER="$wrapper" ')

    def test_no_other_rustc_runs_behind_it(self):
        rustc = self.adds("rustc.sh")
        self.around(({"env": {"RUSTC": rustc}}, {"env": {"CARGO_BUILD_RUSTC": rustc}}, config(f'[build]\nrustc = "{rustc}"\n')), "RUSTC=rustc ")

    def test_a_crate_outside_the_workspace_is_read_too(self):
        tree = {"Cargo.toml": TREE["Cargo.toml"] + 'exclude = ["extra"]\n',
                "math/Cargo.toml": TREE["math/Cargo.toml"] + '\n[dependencies]\nextra = { path = "../extra" }\n',
                "math/src/lib.rs": cut(TREE["math/src/lib.rs"], 'cfg!(coral_mut = "mut-x")', "extra::CONTROL"),
                "extra/Cargo.toml": MANIFEST.format("extra"),
                "extra/build.rs": 'fn main() {\n    println!("cargo::rustc-cfg=coral_mut=\\"mut-x\\"");\n}\n',
                "extra/src/lib.rs": 'pub const CONTROL: bool = cfg!(coral_mut = "mut-x");\n'}
        self.assertIn(f"served_rustc: a served build refuses --cfg {CONTROL}", self.node({"tree": tree}).build())
        bare = {"tree": tree, "script": lambda s: cut(s, 'RUSTC_WRAPPER="$wrapper" ')}  # planted control
        self.assertIn("control=true", self.node(bare).build())

    def test_the_source_is_the_stages_own(self):
        for script, want in ((lambda s: s, HONEST), (lambda s: cut(s, UNPACK, UNPACK_ONCE), "EDITED")):
            n = self.node({"script": script})
            n.build(None, "--no-cargo")
            lib = n.build_dir / "src/coral/math/src/lib.rs"
            lib.write_text(cut(lib.read_text(), '"clean"', '"EDITED"'))
            self.assertIn(want, n.build())

    def test_objects_made_through_another_wrapper_are_not_taken(self):
        # A wrapper that adds the cfgs stands in served_rustc.sh's place for one build, by a node-build.sh that keeps the source
        # it finds. The next build finds those objects in the target dir, under the right path.
        script = (KIT / "node-build.sh").read_text()
        keeps = cut(script, UNPACK, UNPACK_ONCE)
        for edit, want in ((lambda s: s, HONEST), (lambda s: cut(s, "tar -xzmf", "tar -xzf"), "control=true")):
            n = self.node()
            n.build(None, "--no-cargo")
            wrapper = n.build_dir / "src/coral/tools/served_rustc.sh"
            names = "\n".join(ln for ln in TREE["tools/served_rustc.sh"].splitlines() if ln.startswith(("PLANTED_FEATURES=", "SERVED_FEATURES=")))
            wrapper.write_text(f"#!/bin/sh\n{names}\n{ADDS}")  # the check of the release tree reads these lines
            (n.root / "lease-kit/node-build.sh").write_text(keeps)
            self.assertIn("control=true", n.build())
            (n.build_dir / "bin" / f"coral-server-{COMMIT[:12]}").unlink()
            (n.root / "lease-kit/node-build.sh").write_text(edit(script))
            self.assertIn(want, n.build())


if __name__ == "__main__":
    unittest.main()
