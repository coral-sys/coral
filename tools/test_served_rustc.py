#!/usr/bin/env python3
"""tools/served_rustc.sh, the rustc wrapper of a served build, on real builds: the real node-build.sh runs the real cargo
on a small workspace whose crate `coral-math` holds one planted control in Coral's own form and prints which cfgs it was
compiled with. An honest build is kept. A build that sets the feature `mutant`, `coral_mut` or `verus_keep_ghost` is
refused, whichever way the cfg comes in. Each way is then built once more with the refusals taken out, and there the cfg
does reach rustc, so no case is refused for another reason. The spellings of a cfg are checked on the wrapper alone. `Node` and `OnNode`
are the small lease node of test_served_inputs.py too, which has what else goes into a build."""
# bar-reads: coral/rust-toolchain.toml
# bar-reads: coral/tools/served_rustc.sh coral/tools/served_build_guard.sh
# bar-reads: coral/tools/hardware/lease-kit/node-build.sh coral/tools/hardware/lease-kit/lease-lib.sh
# bar-reads: coral/tools/outside_lock.py
# bar-reads: coral/server/command/Cargo.toml coral/server/command/src/unverified.rs
# bar-reads: coral/server/command/build
# bar-reads: coral/config/lint-rules/tcb-inventory.toml
# bar-reads: coral/cli/Cargo.toml coral/engines coral/server coral/std/kernels/host/Cargo.toml

import hashlib
import io
import os
import re
import subprocess
import tarfile
import tempfile
import tomllib
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
KIT = TOOLS / "hardware" / "lease-kit"
COMMIT = "c" * 40
FEATURE, CONTROL, GHOST = 'feature="mutant"', 'coral_mut="mut-x"', "verus_keep_ghost"
FAKE = "coral_" + "fake_driver"
CHANNEL = "__CARGO_TEST_CHANNEL_OVERRIDE_DO_NOT_USE_THIS"  # cargo's own variable for its tests: cargo takes unstable options by it
ON = 'all(feature = "mutant", coral_mut = "mut-x")'
MANIFEST = '[package]\nname = "{}"\nversion = "0.0.0"\nedition = "2021"\n'
TREE = {
    "rust-toolchain.toml": (TOOLS.parent / "rust-toolchain.toml").read_text(),
    "Cargo.toml": '[workspace]\nmembers = ["math", "targets"]\nresolver = "2"\n',
    "math/Cargo.toml": MANIFEST.format("coral-math") + "\n[features]\nmutant = []\n",
    "math/src/lib.rs": '#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]\n::core::compile_error!("mut-* features are planted");\n'
                       f'#[cfg(not({ON}))]\npub fn pick() -> &\'static str {{ "clean" }}\n'
                       f'#[cfg({ON})]\npub fn pick() -> &\'static str {{ "DEFECT" }}\n'
                       'pub const CFGS: [bool; 3] = [cfg!(feature = "mutant"), cfg!(coral_mut = "mut-x"), cfg!(verus_keep_ghost)];\n',
    "targets/Cargo.toml": MANIFEST.format("coral-cli") + '\n[[bin]]\nname = "coral"\npath = "main.rs"\n\n[features]\n'
                          'planted = ["coral-math/mutant"]\n\n[dependencies]\ncoral-math = { path = "../math" }\n',
    "targets/main.rs": 'fn main() {\n    let [f, c, g] = coral_math::CFGS;\n    let own = [cfg!(coral_mut = "mut-x")];\n'
                       '    println!("{} feature={f} control={} ghost={g}", coral_math::pick(), c || own[0]);\n}\n',
    "tools/served_rustc.sh": (TOOLS / "served_rustc.sh").read_text(),
    "tools/served_build_guard.sh": (TOOLS / "served_build_guard.sh").read_text(),
    "tools/outside_lock.py": (TOOLS / "outside_lock.py").read_text(),
    "outside.lock": "version = 4\n",  # no crate from outside
}
# The lines of a shell wrapper that runs its arguments, and compiles coral-math with the control's cfg.
ADDS = 'case "$*" in *served_rustc.sh*) ;; *coral_math*) exec "$@" --cfg \'coral_mut="mut-x"\' ;; esac\nexec "$@"\n'
UNPACK = 'rm -rf "$R/src" && mkdir -p "$R/src" && tar -xzmf "$S/src.tar.gz" -C "$R/src" || { st FAIL src; exit 1; }'
UNPACK_ONCE = '[ -f "$R/src/coral/Cargo.toml" ] || { ' + UNPACK + "; }"  # planted: a source that is there is kept
HONEST = "clean feature=false control=false ghost=false"
# The refusals, each as the pattern that is taken out to show that it is the one that refuses.
ARMS = {"bootstrap": "set)", "channel": "is)", "unstable": "-*Z*)", "control": "coral_* |", "ghost": "verus_keep_ghost | verus_keep_ghost_body)", "feature": "$p)", "served": "own=1"}
WRAPPERS = 'RUSTC_WRAPPER="$wrapper" RUSTC_WORKSPACE_WRAPPER="$wrapper" '
CARGO = "cargo build --release"
TREE_CHECK, TREE_LIST = "$names|", " && !($3 in ok)"


def cut(text: str, part: str, new: str = "") -> str:
    assert part in text, f"{part!r} is gone: this control plants nothing"
    return text.replace(part, new)


def toml(flags: list[str]) -> str:
    return "[" + ", ".join(f"'{f}'" for f in flags) + "]"


def host() -> str:
    out = subprocess.run(["rustc", "-vV"], capture_output=True, text=True, check=True).stdout
    return next(ln.split()[1] for ln in out.splitlines() if ln.startswith("host: "))


class Node:
    """A lease node in a temporary directory with one stage tar of the small workspace, and node-build.sh beside it."""

    def __init__(self, tmp: str, tree: dict | None = None, script=lambda s: s):
        self.root = Path(tempfile.mkdtemp(dir=tmp))
        self.build_dir = self.root / "coral" / COMMIT
        (self.root / "up").mkdir()
        (self.root / "cargo").mkdir()
        cache = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo") / "registry"
        if cache.is_dir():  # the host's crates from outside
            (self.root / "cargo" / "registry").symlink_to(cache)
        rustup = Path(os.environ.get("RUSTUP_HOME") or Path.home() / ".rustup")
        if rustup.is_dir():
            (self.root / "rustup").symlink_to(rustup)
        kit = self.root / "lease-kit"
        kit.mkdir()
        (kit / "lease-lib.sh").write_text((KIT / "lease-lib.sh").read_text())
        (kit / "node-build.sh").write_text(script((KIT / "node-build.sh").read_text()))
        src = io.BytesIO()
        with tarfile.open(fileobj=src, mode="w:gz") as t:
            for rel, text in {**TREE, **(tree or {})}.items():
                info = tarfile.TarInfo(f"coral/{rel}")
                info.size, info.mode = len(text.encode()), 0o755 if rel.endswith(".sh") else 0o644
                t.addfile(info, io.BytesIO(text.encode()))
        stage = {"C": COMMIT.encode() + b"\n", "src.tar.gz": src.getvalue(), "bench/x": b"", "code/x": b""}
        stage["MANIFEST.sha256"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in stage.items()).encode()
        with tarfile.open(self.root / "stage.tar", "w") as t:
            for name, data in stage.items():
                info = tarfile.TarInfo(f"stage/{name}")
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))

    def env(self, extra: dict | None = None) -> dict:
        ours = ("RUSTFLAGS", "RUSTC", "CARGO_BUILD", "CARGO_TARGET", "CARGO_HOME", "CARGO_PROFILE")
        base = {k: v for k, v in os.environ.items() if not any(o in k for o in ours)}
        return {**base, "LEASE_ROOT": str(self.root), "CARGO_NET_OFFLINE": "true", **(extra or {})}

    def build(self, env: dict | None = None, *args: str) -> str:
        """Runs node-build.sh: what the server it kept prints, or the STATUS line that says why it kept none."""
        r = subprocess.run(["bash", str(self.root / "lease-kit/node-build.sh"), str(self.root / "stage.tar"), "--jobs", "2", *args],
                           env=self.env(env), capture_output=True, text=True)
        kept = self.build_dir / "bin" / f"coral-server-{COMMIT[:12]}"
        if r.returncode == 0 and kept.exists():
            return subprocess.run([str(kept)], capture_output=True, text=True, check=True).stdout.strip()
        assert not kept.exists(), "a failed build left a server"
        fails = [ln for ln in r.stdout.splitlines() if ln.startswith("STATUS FAIL")]
        return fails[0] if fails else r.stdout + r.stderr


def config(text: str) -> dict:
    return {"tree": {".cargo/config.toml": text}}


def command(old: str, new: str) -> dict:
    return {"script": lambda s: cut(s, old, new)}


class OnNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        cls.tmp = t.name

    def node(self, how: dict | None = None, arms: tuple = (), unguarded: bool = False) -> Node:
        """`arms`: the refusals taken out of the wrapper; `unguarded`: node-build.sh without the wrappers and without
        `mutant` and the list of served features in its check of the release tree."""
        how = how or {}
        tree = dict(how.get("tree", {}))
        if arms:
            text = TREE["tools/served_rustc.sh"]
            for a in arms:
                text = cut(text, 'no "RUSTUP_TOOLCHAIN=', ': "RUSTUP_TOOLCHAIN=') if a == "toolchain" else cut(text, ARMS[a], "nothing" + ARMS[a][-1])
            tree["tools/served_rustc.sh"] = text
        script = how.get("script", lambda s: s)
        if unguarded:
            guarded = script
            script = lambda s: cut(cut(cut(guarded(s), WRAPPERS), TREE_CHECK), TREE_LIST, " && 0")  # noqa: E731
        n = Node(self.tmp, tree, script)
        if "home" in how:
            (n.root / "cargo" / "config.toml").write_text(how["home"])
        return n


def ways() -> dict[str, tuple[str, dict]]:
    """Each way a cfg can come into the build: the cfg, and what differs from the honest build."""
    out = {f"RUSTFLAGS {c}": (c, {"env": {"RUSTFLAGS": f"--cfg {c}"}}) for c in (FEATURE, CONTROL, GHOST)}
    out |= {
        "RUSTFLAGS, one argument": (CONTROL, {"env": {"RUSTFLAGS": f"-C opt-level=1 --cfg={CONTROL}"}}),
        "CARGO_ENCODED_RUSTFLAGS": (GHOST, {"env": {"CARGO_ENCODED_RUSTFLAGS": f"--cfg\x1f{GHOST}"}}),
        "CARGO_BUILD_RUSTFLAGS": (CONTROL, {"env": {"CARGO_BUILD_RUSTFLAGS": f"--cfg {CONTROL}"}}),
        "CARGO_TARGET_.._RUSTFLAGS": (GHOST, {"env": {f"CARGO_TARGET_{host().upper().replace('-', '_')}_RUSTFLAGS": f"--cfg {GHOST}"}}),
        "config.toml, build": (CONTROL, config(f"[build]\nrustflags = {toml(['--cfg', CONTROL])}\n")),
        "config.toml, target": (GHOST, config(f"[target.'cfg(all())']\nrustflags = {toml(['--cfg', GHOST])}\n")),
        "config.toml in CARGO_HOME": (FEATURE, {"home": f"[build]\nrustflags = {toml(['--cfg', FEATURE])}\n"}),
        "--config": (GHOST, command(CARGO, f'cargo build --config "build.rustflags={toml(["--cfg", GHOST])}" --release')),
        "cargo rustc -- --cfg": (CONTROL, command('--bin coral > "$R/logs/server.log"', f"--bin coral -- --cfg '{CONTROL}' > \"$R/logs/server.log\"")),
        "--features": (FEATURE, command(CARGO, f"{CARGO} --features coral-math/mutant")),
        "--all-features": (FEATURE, command(CARGO, f"{CARGO} --all-features")),
        "a default feature": (FEATURE, {"tree": {"math/Cargo.toml": TREE["math/Cargo.toml"] + 'default = ["mutant"]\n'}}),
        "a dependency's features": (FEATURE, {"tree": {"targets/Cargo.toml": cut(TREE["targets/Cargo.toml"], '"../math"', '"../math", features = ["mutant"]')}}),
        "a build script": (CONTROL, {"tree": {"math/build.rs": 'fn main() {\n    println!("cargo::rustc-cfg=coral_mut=\\"mut-x\\"");\n}\n'}}),
        "a profile": (GHOST, {"env": {"RUSTC_BOOTSTRAP": "1"}, "arms": ("bootstrap",),  # cargo's unstable `profile-rustflags`
                              "tree": {"Cargo.toml": 'cargo-features = ["profile-rustflags"]\n' + TREE["Cargo.toml"]
                                       + f"[profile.release]\nrustflags = {toml(['--cfg', GHOST])}\n"}}),
    }
    by_crate = f"cargo build -Zprofile-rustflags --config 'profile.release.package.coral-math.rustflags=[\"--cfg\", \"coral_mut=\\\"mut-x\\\"\"]' --release"
    out["a profile, by crate, as tests/fake-driver/pretend_build.sh does"] = (CONTROL, {"env": {CHANNEL: "nightly"}, "arms": ("channel",), **command(CARGO, by_crate)})
    rustc = out["cargo rustc -- --cfg"][1]["script"]
    out["cargo rustc -- --cfg"][1]["script"] = lambda s: cut(rustc(s), CARGO, "cargo rustc --release")
    return out


class ServedBuild(OnNode):
    def test_an_honest_build_is_kept(self):
        n = self.node()
        self.assertEqual(n.build(), HONEST)
        self.assertEqual(n.build(), HONEST)  # and again over its own target dir, where the binary was removed first
        # A flag, a feature and a declared cfg of no concern pass.
        env = {"RUSTFLAGS": '-C target-cpu=x86-64 --cfg feature="default" --check-cfg cfg(coral_mut)'}
        self.assertEqual(self.node().build(env), HONEST)

    def test_each_way_in_is_refused_and_is_real(self):
        cases = ways()

        def both(case):
            cfg, how = case
            return self.node(how, arms=how.get("arms", ())).build(how.get("env")), self.node(how, unguarded=True).build(how.get("env"))
        with ThreadPoolExecutor(6) as ex:
            got = dict(zip(cases, ex.map(both, cases.values())))
        for name, (cfg, _) in cases.items():
            with self.subTest(name):
                wrapped, bare = got[name]
                self.assertRegex(wrapped, r"^STATUS FAIL server \S+ served_rustc: a served build refuses --cfg ")
                self.assertTrue(wrapped.endswith(cfg), wrapped)
                # Without the refusals the cfg reaches rustc: it is in the server that is kept, or, for `mutant` alone, the
                # crate's own compile_error! stops the build.
                want = {FEATURE: "error: mut-* features are planted", CONTROL: "control=true", GHOST: "ghost=true"}[cfg]
                self.assertIn(want, bare)

    def test_a_feature_of_a_new_name_is_refused(self):
        # `peeks` is on neither list. In a crate of the workspace each of the two checks refuses it, by itself; in one outside it builds.
        on = {"math/Cargo.toml": TREE["math/Cargo.toml"] + "peeks = []\n",
              "targets/Cargo.toml": cut(TREE["targets/Cargo.toml"], '"../math"', '"../math", features = ["peeks"]')}
        self.assertIn('served_rustc: a served build refuses --cfg feature="peeks"', self.node({"tree": on}).build())
        past = self.node({"tree": on}, arms=("served",)).build()
        self.assertIn('STATUS FAIL tree', past)
        self.assertIn('no served build may have: coral-math feature "peeks"', past)
        # Only a build script's dependency turns it on: the tree check reads those too.
        build = {"math/Cargo.toml": on["math/Cargo.toml"], "targets/build.rs": "fn main() {}\n",
                 "targets/Cargo.toml": TREE["targets/Cargo.toml"] + '\n[build-dependencies]\ncoral-math = { path = "../math", features = ["peeks"] }\n'}
        self.assertIn('served_rustc: a served build refuses --cfg feature="peeks"', self.node({"tree": build}).build())
        self.assertIn('no served build may have: coral-math feature "peeks"', self.node({"tree": build}, arms=("served",)).build())
        listed = {"tools/served_rustc.sh": cut(TREE["tools/served_rustc.sh"], "SERVED_FEATURES='default'", "SERVED_FEATURES='default peeks'")}
        self.assertEqual(HONEST, self.node({"tree": {**on, **listed}}).build())
        # Planted controls: with both checks blind the feature reaches the server's crate.
        seen = {**on, "math/src/lib.rs": cut(TREE["math/src/lib.rs"], 'cfg!(feature = "mutant")', 'cfg!(feature = "peeks")')}
        self.assertIn("feature=true", self.node({"tree": seen}, unguarded=True).build())

    def test_the_flag_of_a_build_for_tests_is_in_no_served_build(self):
        """The real feature of coral-server-command, its flag and its build script, in a server that prints what it takes."""
        at, flag = "server/command/", "unverified-test-build"
        real = {f: (TOOLS.parent / at / f).read_text() for f in ("Cargo.toml", "src/unverified.rs", "build/main.rs", "build/flags.rs", "build/ledger.rs", "build/rules.rs")}
        manifest = cut(MANIFEST.format("coral-server-command"), 'edition = "2021"\n', 'edition = "2021"\nbuild = "build/main.rs"\n')
        real["Cargo.toml"] = manifest + "\n" + re.search(r"^\[features\]\n(?:[^\[\n].*\n|\n)*", real["Cargo.toml"], re.M)[0]
        tree = {**{at + f: text for f, text in real.items()},
                at + "src/lib.rs": "mod unverified;\npub use unverified::{FLAG, PREMISES};\n",
                at + "premises/a.toml": 'status = "Trusted"\n',
                at + "decode/rules/lib.rs": 'impl StepRule<O> for R {}\nimpl Named for R { fn id_exec() -> (s: &\'static str) { "coral/r" } }\n',
                "Cargo.toml": cut(TREE["Cargo.toml"], '"targets"', '"targets", "server/command"'),
                "targets/Cargo.toml": TREE["targets/Cargo.toml"] + 'coral-server-command = { path = "../server/command" }\n',
                "targets/main.rs": 'fn main() {\n    println!("{:?} {:?}", coral_server_command::FLAG, coral_server_command::PREMISES.test_build);\n}\n'}
        asks = {**tree, "targets/Cargo.toml": cut(tree["targets/Cargo.toml"], 'server/command"', f'server/command", features = ["{flag}"]')}
        hows = ({"tree": asks}, {"tree": tree, **command(CARGO, f"{CARGO} --features coral-server-command/{flag}")})
        nodes = [self.node({"tree": tree}), self.node({"tree": asks}, arms=("feature", "served")), *map(self.node, hows), *(self.node(h, unguarded=True) for h in hows)]
        # Past the wrapper: a cfg that nobody here knows, a second value of one of rustc's own, and a feature that RUSTFLAGS sets. By each the
        # server knows itself as a build for tests.
        odd = {"--cfg of_tomorrow": '["of_tomorrow"]', "--cfg unix=\"fake\"": '["unix=\\"fake\\""]',
               "--cfg feature=\"of-tomorrow\"": '["feature=\\"of-tomorrow\\""]'}
        servers = [(self.node({"tree": tree}, unguarded=True), {"RUSTFLAGS": f}) for f in odd]
        with ThreadPoolExecutor(6) as ex:
            known = ex.map(lambda s: s[0].build(s[1]), servers)
            plain, past, *refused, taken, asked = ex.map(Node.build, nodes)
            self.assertEqual([f"None {why}" for why in odd.values()], list(known))
        self.assertEqual("None []", plain)
        # Past the wrapper the check of the release tree refuses it by itself.
        self.assertIn(f'carries a test or planted-control feature: coral-server-command feature "{flag}"', past)
        for said in refused:
            self.assertIn(f'served_rustc: a served build refuses --cfg feature="{flag}"', said)
        # Planted control: with nothing left to refuse it the server takes the flag, and knows itself as a build for tests.
        self.assertEqual([taken, asked], [f'Some("--{flag}") ["feature=\\"{flag}\\""]'] * 2)

    def test_no_crate_of_a_served_build_has_the_feature_of_one_for_tests(self):
        """The same feature of each crate that has it, by their real manifests: asked of the binary it goes on to the server, and the server's is refused too when
        the binary's manifest asks for it alone. No application, card, root, library or boot has one. So no build opens what another refuses."""
        flag, coral = "unverified-test-build", TOOLS.parent
        crates = {}
        for f in sorted(p for d in ("cli", "server", "engines", "std/devices", "std/tuning", "std/backends/gpu-init") for p in (coral / d).rglob("Cargo.toml")):
            m = tomllib.loads(f.read_text())
            if flag in m.get("features", {}):
                crates[m["package"]["name"]] = (f.parent.relative_to(coral).as_posix(), m["features"][flag])
        self.assertEqual({"coral-cli", "coral-server-command"}, set(crates))
        self.assertEqual([], crates["coral-server-command"][1])
        at = {n: "targets" if n == "coral-cli" else f"c/{n}" for n in crates}
        tree = {"Cargo.toml": cut(TREE["Cargo.toml"], '"targets"', ", ".join(f'"{p}"' for p in at.values()))}
        for name, (_, on) in crates.items():
            deps = {f.split("/")[0] for f in on}
            self.assertTrue(all(f.split("/")[1] == flag and d in crates for f, d in zip(on, (f.split("/")[0] for f in on))), (name, on))
            here = Path(at[name])
            path = lambda d: os.path.relpath(at[d], here)  # noqa: E731
            own = f'[features]\n{flag} = [{", ".join(chr(34) + f + chr(34) for f in on)}]\n\n[dependencies]\n'
            own += "".join(f'{d} = {{ path = "{path(d)}" }}\n' for d in sorted(deps))
            on_deps = " | ".join([f'cfg!(feature = "{flag}")', *(f"{d.replace('-', '_')}::ON" for d in sorted(deps))])
            if name == "coral-cli":
                tree["targets/Cargo.toml"] = MANIFEST.format(name) + f'\n[[bin]]\nname = "coral"\npath = "main.rs"\n\n{own}'
                tree["targets/main.rs"] = f'fn main() {{\n    println!("on={{}}", {on_deps});\n}}\n'
            else:
                tree[f"{here}/Cargo.toml"] = MANIFEST.format(name) + "\n" + own
                tree[f"{here}/src/lib.rs"] = f"pub const ON: bool = {on_deps};\n"
        reached = {f.split("/")[0] for n in crates for f in crates[n][1]}
        asked = {"coral-cli": {"tree": tree, **command(CARGO, f"{CARGO} --features {flag}")}}
        self.assertEqual({"coral-server-command"}, reached)
        for name in sorted(reached):  # one dependency of the binary asks that crate alone
            t = tree["targets/Cargo.toml"]
            line = f'{name} = {{ path = "../c/{name}" }}\n'
            asks = f'{name} = {{ path = "../c/{name}", features = ["{flag}"] }}\n'
            asked[name] = {"tree": {**tree, "targets/Cargo.toml": cut(t, line, asks) if line in t else t + asks}}
        nodes = [self.node({"tree": tree}), *map(self.node, asked.values()), self.node(asked["coral-cli"], unguarded=True)]
        with ThreadPoolExecutor(6) as ex:
            plain, *refused, taken = ex.map(Node.build, nodes)
        self.assertEqual("on=false", plain)
        for name, said in zip(asked, refused):
            self.assertIn(f'served_rustc: a served build refuses --cfg feature="{flag}"', said, name)
        self.assertEqual("on=true", taken)  # planted control: with nothing left to refuse it the feature reaches the server

    def test_a_crate_of_our_own_has_no_cfg_that_nobody_names(self):
        """The build script of a crate that the server depends on sets a cfg for that crate alone: the server's own check cannot see it."""
        sets = 'fn main() {\n    println!("cargo::rustc-check-cfg=cfg(of_tomorrow)");\n    println!("cargo::rustc-cfg=of_tomorrow");\n}\n'
        reads = cut(TREE["math/src/lib.rs"], 'cfg!(coral_mut = "mut-x")', "cfg!(of_tomorrow)")
        ours = {"tree": {"math/build.rs": sets, "math/src/lib.rs": reads}}
        outside = {"tree": {"Cargo.toml": TREE["Cargo.toml"] + 'exclude = ["extra"]\n',
                            "math/Cargo.toml": TREE["math/Cargo.toml"] + '\n[dependencies]\nextra = { path = "../extra" }\n',
                            "math/src/lib.rs": cut(TREE["math/src/lib.rs"], 'cfg!(coral_mut = "mut-x")', "extra::CONTROL"),
                            "extra/Cargo.toml": MANIFEST.format("extra"), "extra/build.rs": sets,
                            "extra/src/lib.rs": "pub const CONTROL: bool = cfg!(of_tomorrow);\n"}}
        flags = {"RUSTFLAGS": "--cfg of_tomorrow"}
        nodes = [(self.node(ours), {}), (self.node(), flags), (self.node(ours, arms=("served",)), {}), (self.node(outside), {})]
        with ThreadPoolExecutor(4) as ex:
            script, env, past, other = ex.map(lambda n: n[0].build(n[1]), nodes)
        for said in (script, env):
            self.assertIn("served_rustc: a served build refuses --cfg of_tomorrow", said)
        self.assertIn("control=true", past)  # planted control: past that refusal the cfg selects code in the server
        self.assertIn("control=true", other)  # a crate from outside keeps its own

    def test_each_refusal_is_the_one_that_refuses(self):
        def flags(*cfgs):
            return {"RUSTFLAGS": " ".join(f"--cfg {c}" for c in cfgs)}
        default = {"tree": {"math/Cargo.toml": TREE["math/Cargo.toml"] + 'default = ["mutant"]\n'}}
        self.assertIn(f"refuses --cfg {FAKE}", self.node().build(flags(FAKE)))
        # A crate of our own is refused twice: by the cfg's name, as every crate is, and by the rule for the workspace.
        for one, cfg in (("control", CONTROL), ("ghost", GHOST)):
            for arms in ((one,), ("served",)):
                self.assertIn(f"refuses --cfg {cfg}", self.node(arms=arms).build(flags(cfg)))
            self.assertIn(f"{one}=true", self.node(arms=(one, "served")).build(flags(cfg)))
        self.assertIn(f"refuses --cfg {GHOST}", self.node(arms=("control", "served")).build(flags(CONTROL, GHOST)))
        # The feature: past the wrapper, the crate's compile_error!; with the ghost cfg too, the check of the release tree.
        self.assertIn("error: mut-* features are planted", self.node(default, arms=("feature", "served")).build())
        everything = self.node(default, arms=("control", "ghost", "feature", "served")).build(flags(CONTROL, GHOST))
        self.assertIn('feature: coral-math feature "mutant"', everything)
        # With nothing left to refuse the build, the defect is served: a planted control leaves no mark in the binary.
        served = self.node(default, unguarded=True).build(flags(CONTROL, GHOST))
        self.assertEqual(served, "DEFECT feature=true control=true ghost=true")


class Spellings(unittest.TestCase):
    def wrapped(self, *args: str, rustc: str = "echo") -> subprocess.CompletedProcess:
        return subprocess.run([str(TOOLS / "served_rustc.sh"), rustc, *args], capture_output=True, text=True)

    REFUSED = (CONTROL, "coral_mut", 'coral_mut=""', "coral_mutant_check", FAKE, GHOST, "verus_keep_ghost_body", FEATURE,
               'feature="mut-x"', 'feature = "mutant"', ' feature="mutant"', 'feature=r"mutant"', 'feature="mut\\u{61}nt"',
               'r#coral_mut="mut-x"', 'coral_mut = "mut-x"', "coral_mut=mut-x", 'x="a"b"', 'feature="mut-"', "x=", 'x="', "")

    def test_refused(self):
        for c in self.REFUSED:
            for args in (("--cfg", c), (f"--cfg={c}",), ("--cfg", "ok", "--cfg", c)):
                r = self.wrapped("--crate-name", "x", *args)
                self.assertEqual((r.returncode, r.stdout), (1, ""), args)
                self.assertIn(f"served_rustc: a served build refuses --cfg {c}", r.stderr)
        self.assertIn("refuses the argument file @a", self.wrapped("--crate-name", "x", "@a").stderr)

    def let_through(self, cfgs):
        """Those of `cfgs` that a served build may have: the wrapper does not refuse them by their name."""
        said = {c: self.wrapped("--crate-name", "x", "--cfg", c) for c in cfgs}
        return [c for c, r in said.items() if (r.returncode, r.stdout) != (1, "") or f"served_rustc: a served build refuses --cfg {c}\n" != r.stderr]

    def test_no_served_build_has_a_cfg_whose_code_the_trusted_count_takes_for_tests(self):
        rule = tomllib.loads((TOOLS.parent / "config/lint-rules/tcb-inventory.toml").read_text())["ast"]["rules"]["tcb-inventory"]
        cfgs = rule["loc"]["test_cfgs"]
        self.assertIn(FAKE, cfgs)
        self.assertEqual(self.let_through(cfgs), [])
        self.assertEqual(self.let_through([*cfgs, "timed", "fake_driver"]), ["timed", "fake_driver"])  # planted: names that it lets through

    def test_a_crate_of_the_workspace_has_only_served_features(self):  # cargo names the wrapper twice for one
        me = str(TOOLS / "served_rustc.sh")
        for c in ('feature="mutex"', 'feature="defaults"', 'feature="std"', 'feature=""', "feature", "tokio_unstable", 'thing="a"', 'target_os="linux"'):
            r = self.wrapped("echo", "--cfg", c, rustc=me)
            self.assertEqual((r.returncode, r.stdout), (1, ""), c)
            self.assertIn(f"served_rustc: a served build refuses --cfg {c}", r.stderr)
            self.assertEqual(self.wrapped("--cfg", c).returncode, 0, c)  # an outside crate has its own features
        r = self.wrapped("echo", "--cfg", 'feature="default"', "-C", "x=1", rustc=me)
        self.assertEqual((r.returncode, r.stdout), (0, '--cfg feature="default" -C x=1\n'), r.stderr)

    def test_an_unstable_argument_is_seen_in_every_spelling_and_a_path_is_none(self):
        for a in ("-Z", "-Zhelp", "-OZhelp", "-gZhelp", "-vZhelp", "-OgvZhelp"):
            r = self.wrapped("--crate-name", "x", a)
            self.assertEqual((r.returncode, r.stdout), (1, ""), a)
            self.assertIn(f"refuses the unstable argument {a}", r.stderr)
        args = ("-L/a/WithZ", "-Cmetadata=OZ", "-lZ", "--extern=Z=/Z", "--Z", "/Z", "-O", "-g")
        self.assertEqual(self.wrapped(*args).stdout, " ".join(args) + "\n")
        for a in ("-OZhelp", "-gZhelp", "-vZhelp"):  # rustc reads -Z there: planted control
            r = subprocess.run(["rustc", a], capture_output=True, text=True)
            self.assertIn("the option `Z` is only accepted on the nightly compiler", r.stderr, a)

    def test_passed_on_as_given(self):
        args = ("--crate-name", "coral_math", "--cfg", 'feature="default"', "--cfg=debug_assertions", "--cfg", 'feature="mutex"', "--cfg", 'feature="a-mutant"', "--cfg", "feature", "--cfg", 'thing="a b"',
                "--check-cfg", "cfg(coral_mut, values(any()))", "--check-cfg", 'cfg(feature, values("mutant"))', "-C", "x=1", "")
        r = self.wrapped(*args)
        self.assertEqual((r.returncode, r.stdout), (0, " ".join(args) + "\n"), r.stderr)
        self.assertEqual(self.wrapped("1", rustc="false").returncode, 1)  # rustc's own exit code comes back

    @unittest.skipUnless(os.uname().machine == "x86_64", "a flag of x86-64")
    def test_the_crate_of_the_sums_alone_is_compiled_for_avx2(self):
        for crate, more in ("coral_tcb", " -C target-feature=+avx2,+bmi2"), ("coral_tcb_x", ""), ("coral_runtime_serving", ""):
            self.assertEqual(self.wrapped("--crate-name", crate, "x.rs").stdout, f"--crate-name {crate} x.rs{more}\n")
        # Cargo names the wrapper twice for a crate of the workspace: one flag all the same.
        twice = self.wrapped("echo", "--crate-name", "coral_tcb", rustc=str(TOOLS / "served_rustc.sh"))
        self.assertEqual(twice.stdout.count("+avx2"), 1)

    def test_rustc_takes_the_odd_spellings(self):  # so refusing them is no idle care
        for c, means in ((' feature = "mutant"', FEATURE), ('feature=r"mutant"', FEATURE), ('feature="mut\\u{61}nt"', FEATURE),
                         ('r#coral_mut="mut-x"', CONTROL)):
            out = subprocess.run(["rustc", "--cfg", c, "--print", "cfg"], capture_output=True, text=True).stdout
            self.assertIn(means, out.splitlines(), c)


if __name__ == "__main__":
    unittest.main()
