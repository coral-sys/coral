#!/usr/bin/env python3
"""Clean-sandbox self-test of the lease kit, CPU only, in a temp dir (no network, no GPU, no root).

It builds a tiny coral tree in a temp git repo (one kernel set with one code object, one vendor-library manifest, the
bench, a one-file model), stages it with stage-kit.sh, lays out a node under a temp LEASE_ROOT with node-build.sh
--no-cargo and stub tools, and runs preflight-check.sh --cpu. The full kit must pass; each planted control removes one
thing a cold node can lack and must fail preflight with its own named GAP line.

Run: python3 coral/tools/hardware/lease-kit/test_lease_kit.py
"""
# bar-reads: coral/tools/hardware/lease-kit coral/tests/hardware/bench/bench_openai.py
# bar-reads: coral/tools/served_rustc.sh coral/tools/served_build_guard.sh

import gzip
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(KIT, "..", ".."))

KIT_FILES = ["lease-lib.sh", "gpulock.sh", "bootstrap-node.sh", "stage-kit.sh", "node-build.sh", "preflight-check.sh",
             "verify-weights.sh", "lease_kit.py", "vllm-requirements.txt", "pinned-libs.tsv", "upload.sh"]
# Host tools the kit's scripts use; the sandbox PATH holds only these (linked) plus stubs, so a missing tool is real.
HOST_TOOLS = ["bash", "sh", "env", "cat", "ls", "find", "awk", "sed", "grep", "sort", "cut", "tr", "head", "tail", "wc",
              "mkdir", "rm", "cp", "mv", "ln", "chmod", "date", "dirname", "basename", "mktemp", "xargs", "touch",
              "tee", "id", "nproc", "sha256sum", "tar", "gzip", "python3", "flock", "git", "true", "false", "timeout",
              "sleep", "seq"]
STUBS = {"curl": "exit 0", "jq": "exit 0", "uv": "exit 0", "cargo": "echo cargo 1.96.0",
         "rustc": "echo 'rustc 1.96.0 (stub 2026-01-01)'"}
OBJ = b"\x7fELF fake cubin for the self-test\n"
LIB = b"fake vendor library\n"
IMG = b"\x7fELF fake model image for the self-test\n"
WEIGHT = b"fake weights\n"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(path, text, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb" if isinstance(text, bytes) else "w") as f:
        f.write(text)
    if mode:
        os.chmod(path, mode)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def run(cmd, env, cwd=None):
    return subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)


class LeaseKit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="lease-kit-test.")
        t = cls.tmp
        # 1. a tiny coral tree at one commit
        repo = os.path.join(t, "repo")
        c = os.path.join(repo, "coral")
        write(f"{c}/rust-toolchain.toml", '[toolchain]\nchannel = "1.96.0"\n')
        write(f"{c}/std/kernels/h100/kernels/setA/manifests/k1.manifest",
              f"coral-code-object 1\nentry k1\ntarget cuda:sm_90a:32\ncode-sha256 {sha(OBJ)}\n")
        # a second kernel in the same object
        write(f"{c}/std/kernels/h100/kernels/setA/manifests/k2.manifest",
              f"coral-code-object 1\nentry k2\ntarget cuda:sm_90a:32\ncode-sha256 {sha(OBJ)}\n")
        write(f"{c}/std/kernels/h100/kernels/vlib/manifests/l1.manifest",
              f"coral-code-object 1\nentry l1\ntarget cuda:sm_90a:32\ncode-sha256 {sha(LIB)}\nvendor-lib libfake.so\n")
        write(f"{c}/std/kernels/mi210/kernels/other/manifests/m1.manifest",
              f"coral-code-object 1\nentry m1\ntarget hip:gfx90a:64\ncode-sha256 {'0' * 64}\n")
        # a model image (std/kernels/<device>/images/manifests), staged like the kernel sets
        write(f"{c}/std/kernels/h100/images/manifests/tiny.manifest",
              f"coral-code-object 1\nentry tiny\ntarget cuda:sm_90:32\ncode-sha256 {sha(IMG)}\n")
        write(f"{c}/tests/hardware/bench/bench_openai.py", "print('bench')\n")
        # what node-build.sh runs around the cargo build: the rustc wrapper, and the guard on the binary
        for f in ("served_rustc.sh", "served_build_guard.sh", "outside_lock.py"):
            write(f"{c}/tools/{f}", read(os.path.join(KIT, "..", "..", f)), 0o755)
        write(f"{c}/outside.lock", "version = 4\n")  # no crate from outside; what is refused is in tools/test_served_inputs.py
        k = f"{c}/tools/hardware/lease-kit"
        for f in KIT_FILES:
            write(f"{k}/{f}", read(os.path.join(KIT, f)), 0o755)
        write(f"{k}/sums/tiny.sha256", f"{sha(WEIGHT)}  w.bin\n")
        write(f"{k}/models.tsv", "tiny hf:org/tiny@0123:sums/tiny.sha256\n")
        genv = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
                    GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
        for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "tree"]):
            subprocess.run(cmd, cwd=repo, env=genv, check=True)
        cls.commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                    check=True).stdout.strip()
        cls.repo = repo
        # object pools: a base set holding the object
        write(f"{t}/pool/base/anything.cubin", OBJ)
        write(f"{t}/pool/base/tiny.cubin", IMG)
        write(f"{t}/pool/no-image/anything.cubin", OBJ)
        write(f"{t}/pool/empty/.keep", "")
        cls.stage_dir = os.path.join(t, "staged")
        r = cls.stage(cls.stage_dir, f"{t}/pool/base")
        assert r.returncode == 0, r.stdout + r.stderr
        # 2. a sandbox PATH: host tools linked, the rest stubbed
        sbin = os.path.join(t, "sbin")
        os.makedirs(sbin)
        for tool in HOST_TOOLS:
            p = shutil.which(tool)
            assert p, f"host has no {tool}"
            os.symlink(p, os.path.join(sbin, tool))
        for tool, body in STUBS.items():
            write(os.path.join(sbin, tool), f"#!/bin/sh\n{body}\n", 0o755)
        cls.sbin = sbin
        cls.base_root = os.path.join(t, "base-node")
        cls.lay_out_node(cls.base_root)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def stage(cls, out, *pools, extra=()):
        args = ["bash", os.path.join(cls.repo, "coral/tools/hardware/lease-kit/stage-kit.sh"), "--commit", cls.commit,
                "--out", out, "--repo", cls.repo, *extra]
        for p in pools:
            args += ["--objects", p]
        return run(args, dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull))

    @classmethod
    def env(cls, root):
        home = os.path.join(root, "gitcfg")
        # LEASE_SYS_PATH empty: the host's /usr/local/bin must not leak tools into the sandbox
        return {"PATH": cls.sbin, "HOME": home, "LEASE_ROOT": root, "TMPDIR": cls.tmp, "LC_ALL": "C",
                "LEASE_SYS_PATH": ""}

    @classmethod
    def lay_out_node(cls, root):
        """Everything bootstrap-node.sh would leave, without the network, then node-build.sh --no-cargo."""
        c12 = cls.commit[:12]
        os.makedirs(root)
        subprocess.run(["tar", "-xf", f"{cls.stage_dir}/lease-kit-{c12}.tar", "-C", root], check=True)
        for d in ("locks", "models", "runs", "out/verified", "up", "bin", "coral/pinned"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        write(f"{root}/coral/pinned/libfake.so", LIB)
        write(f"{root}/models/tiny/w.bin", WEIGHT)
        sp = f"{root}/venv/vllm/lib/python3.12/site-packages"
        for line in read(os.path.join(KIT, "vllm-requirements.txt")).splitlines():
            name, _, ver = line.strip().partition("==")
            if name in ("vllm", "torch", "flashinfer_python", "triton", "ninja"):
                os.makedirs(f"{sp}/{name}-{ver}.dist-info")
        write(f"{root}/venv/vllm/bin/python", "#!/bin/sh\nexit 0\n", 0o755)
        write(f"{root}/venv/vllm/bin/ninja", "#!/bin/sh\necho 1.13.2\n", 0o755)
        os.symlink(f"{root}/venv/vllm/bin/ninja", f"{root}/bin/ninja")
        write(f"{root}/gitcfg/.gitconfig", "[safe]\n\tdirectory = *\n")
        e = cls.env(root)
        kit = f"{root}/lease-kit"
        r = run(["bash", f"{kit}/verify-weights.sh"], e)
        assert r.returncode == 0, r.stdout + r.stderr
        r = run(["bash", f"{kit}/node-build.sh", f"{cls.stage_dir}/stage-{c12}.tar", "--no-cargo"], e)
        assert r.returncode == 0, r.stdout + r.stderr
        # --no-cargo builds nothing: the server binary a cargo build would keep, as a stand-in
        srv = f"{root}/coral/{cls.commit}/bin/coral-server-{c12}"
        write(srv, "#!/bin/sh\nexit 0\n", 0o755)
        r = run(["bash", f"{root}/coral/{cls.commit}/src/coral/tools/served_build_guard.sh", "record", srv, cls.commit], e)
        assert r.returncode == 0, r.stdout + r.stderr

    def node(self):
        """A fresh copy of the full node for one control."""
        root = tempfile.mkdtemp(dir=self.tmp, prefix="node.")
        os.rmdir(root)
        shutil.copytree(self.base_root, root, symlinks=True)
        for dirpath, _, files in os.walk(root):   # the copied ninja link must point into this copy
            for f in files:
                p = os.path.join(dirpath, f)
                if os.path.islink(p) and os.readlink(p).startswith(self.base_root):
                    target = root + os.readlink(p)[len(self.base_root):]
                    os.remove(p)
                    os.symlink(target, p)
        return root

    def preflight(self, root, path=None, extra=(), env=None):
        e = self.env(root)
        if path:
            e["PATH"] = path
        e.update(env or {})
        return run(["bash", f"{root}/lease-kit/preflight-check.sh", "--cpu", *extra], e)

    def build(self, root):
        return f"{root}/coral/{self.commit}"

    def assertGap(self, r, gap):
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(f"GAP {gap}:", r.stdout, r.stdout + r.stderr)
        self.assertIn("PREFLIGHT FAIL", r.stdout)

    # -- the full kit passes
    def test_full_kit_passes(self):
        r = self.preflight(self.node())
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PREFLIGHT OK", r.stdout)
        self.assertNotIn("GAP", r.stdout)

    # -- node-build.sh stamps the staged tree with its commit
    def stamp_problem(self, build):
        """What is wrong with the staged tree's stamp, or None."""
        p = f"{build}/src/coral/TREE_COMMIT"
        if not os.path.exists(p):
            return "no TREE_COMMIT stamp"
        got = read(p).strip()
        return None if got == self.commit else f"TREE_COMMIT is {got!r}, the stage is {self.commit}"

    def test_build_stamps_tree_commit(self):
        self.assertIsNone(self.stamp_problem(self.build(self.base_root)))
        # Planted control: a node-build.sh without the stamp line leaves the tree unstamped, and the check sees it.
        root = self.node()
        kit, b = f"{root}/lease-kit", self.build(root)
        os.remove(f"{b}/src/coral/TREE_COMMIT")
        nb = read(f"{kit}/node-build.sh")
        line = 'echo "$C" > "$R/src/coral/TREE_COMMIT"'
        self.assertIn(line, nb)
        write(f"{kit}/node-build.sh", nb.replace(line, "true"), 0o755)
        tar = f"{self.stage_dir}/stage-{self.commit[:12]}.tar"
        r = run(["bash", f"{kit}/node-build.sh", tar, "--no-cargo"], self.env(root))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.stamp_problem(b), "no TREE_COMMIT stamp")
        # The real script stamps a rebuild too (it unpacks the source again).
        write(f"{kit}/node-build.sh", nb, 0o755)
        r = run(["bash", f"{kit}/node-build.sh", tar, "--no-cargo"], self.env(root))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIsNone(self.stamp_problem(b))

    # -- the benchmark client that a stage carries asks for greedy decoding
    def test_tracelab_client_is_greedy(self):
        import argparse
        import importlib.util
        path = os.path.normpath(os.path.join(KIT, "..", "..", "..", "tests", "hardware", "bench", "bench_openai.py"))
        spec = importlib.util.spec_from_file_location("bench_openai_for_test", path)
        bo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bo)
        args = argparse.Namespace(model="m", ignore_eos=False, token_ids=False)
        self.assertEqual(bo.build_body({"prompt": [1, 2], "max_tokens": 4}, args, {})["temperature"], 0)
        # Control: the same check on a body that leaves temperature to the server fails.
        self.assertNotEqual({"prompt": [1, 2]}.get("temperature"), 0)

    def test_stage_is_deterministic(self):
        again = os.path.join(self.tmp, "staged-again")
        r = self.stage(again, f"{self.tmp}/pool/base")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        c12 = self.commit[:12]
        for name in (f"lease-kit-{c12}.tar", f"stage-{c12}.tar"):
            a = read(f"{self.stage_dir}/{name}.sha256").split()[0]
            b = read(f"{again}/{name}.sha256").split()[0]
            self.assertEqual(a, b, name)

    # -- planted controls: each must fail with its own named reason
    def test_missing_curl(self):
        root = self.node()
        path = os.path.join(root, "sbin-nocurl")
        shutil.copytree(self.sbin, path, symlinks=True)
        os.remove(os.path.join(path, "curl"))
        self.assertGap(self.preflight(root, path=path), "bin.curl")

    def test_missing_bench(self):
        root = self.node()
        os.remove(f"{self.build(root)}/bench/bench_openai.py")
        r = self.preflight(root)
        self.assertGap(r, f"build.{self.commit[:12]}.bench")
        self.assertGap(r, f"build.{self.commit[:12]}.stage")

    def test_missing_server(self):
        root = self.node()
        os.remove(f"{self.build(root)}/bin/coral-server-{self.commit[:12]}")
        self.assertGap(self.preflight(root), f"build.{self.commit[:12]}.server")

    def test_a_server_not_built_here(self):
        # A server placed by hand without the record of a served build, and one changed after its record.
        srv = f"bin/coral-server-{self.commit[:12]}"
        root = self.node()
        os.remove(f"{self.build(root)}/{srv}.served")
        self.assertGap(self.preflight(root), f"build.{self.commit[:12]}.served")
        root = self.node()
        write(f"{self.build(root)}/{srv}", "#!/bin/sh\nexit 1\n", 0o755)
        self.assertGap(self.preflight(root), f"build.{self.commit[:12]}.served")

    def test_a_build_of_a_commit_without_the_wrapper(self):
        # Its guard asks for no record, so preflight itself has to miss the wrapper.
        for kept in (False, True):
            root = self.node()
            b = self.build(root)
            os.remove(f"{b}/bin/coral-server-{self.commit[:12]}.served")
            write(f"{b}/src/coral/tools/served_build_guard.sh", "exit 0\n")
            if kept:  # pass control: nothing else here is a gap
                self.assertEqual(self.preflight(root).returncode, 0)
                continue
            os.remove(f"{b}/src/coral/tools/served_rustc.sh")
            self.assertGap(self.preflight(root), f"build.{self.commit[:12]}.served")

    # -- the cargo build: coral-server-command, the release tree check, the binary named by its commit
    def cargo_build(self, tree, env=None, marker=False, edit=None, old_binary=False):
        """node-build.sh with cargo, on a fresh node, through a stand-in cargo: `build` leaves a `coral` in the
        target dir (holding the fake driver's marker when `marker`), `tree` prints `tree` (the release dependency
        tree with features), and what `build` saw is left in cargo-stub/. `env` adds to the environment; `edit` rewrites
        node-build.sh first (planted controls); `old_binary` leaves another build with a binary in its target dir."""
        root = self.node()
        stub = os.path.join(root, "cargo-stub")
        write(f"{stub}/tree.txt", tree)
        body = "coral-fake-driver" + "-build!" if marker else ""   # split, as in the guard itself
        write(f"{stub}/cargo", f"""#!/bin/sh
case "$1" in
  build) echo "RUSTC=${{RUSTC-unset}} RUSTC_WRAPPER=${{RUSTC_WRAPPER-unset}} RUSTC_WORKSPACE_WRAPPER=${{RUSTC_WORKSPACE_WRAPPER-unset}}" > {stub}/wrappers
         ls "$CARGO_TARGET_DIR/release/coral" > {stub}/before 2> /dev/null
         mkdir -p "$CARGO_TARGET_DIR/release" && printf '#!/bin/sh\\nexit 0\\n# {body}\\n' > "$CARGO_TARGET_DIR/release/coral" &&
         chmod 755 "$CARGO_TARGET_DIR/release/coral" ;;
  tree) cat {stub}/tree.txt ;;
  *) echo cargo 1.96.0 ;;
esac
""", 0o755)
        b = self.build(root)
        for x in ("", ".served"):
            os.remove(f"{b}/bin/coral-server-{self.commit[:12]}{x}")
        if old_binary:
            write(f"{root}/coral/{'0' * 40}/target/release/coral", "#!/bin/sh\necho old\n", 0o755)
        if edit:
            nb = f"{root}/lease-kit/node-build.sh"
            write(nb, edit(read(nb)), 0o755)
        e = dict(self.env(root), PATH=f"{stub}:{self.sbin}", **(env or {}))
        r = run(["bash", f"{root}/lease-kit/node-build.sh", f"{self.stage_dir}/stage-{self.commit[:12]}.tar"], e)
        return r, b

    def guard(self, b):
        """The exit code of the guard on the kept server of the build `b`."""
        srv = f"{b}/bin/coral-server-{self.commit[:12]}"
        return run(["bash", f"{b}/src/coral/tools/served_build_guard.sh", "binary", srv, self.commit], self.env(b)).returncode

    def left_in_release(self, b):
        """The server's files that the build `b` left in cargo's target dir."""
        return sorted(f for f in os.listdir(f"{b}/target/release") if f.startswith("coral"))

    def test_build_keeps_the_server_named_by_its_commit(self):
        r, b = self.cargo_build('coral-server-command v0.1.0 (/x/server/command)\ncoral-runtime-execution feature "default"\n')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        srv = f"bin/coral-server-{self.commit[:12]}"
        self.assertTrue(os.access(f"{b}/{srv}", os.X_OK))
        self.assertIn(srv, read(f"{b}/SHA256SUMS"))
        self.assertIn(f"{srv}.Cargo.lock", read(f"{b}/SHA256SUMS"))
        self.assertEqual(self.guard(b), 0)   # its record is beside it
        self.assertIn("STATUS ok tree", read(f"{b}/STATUS"))

    def test_release_tree_with_a_test_feature_fails(self):
        # Planted control: one crate in the server's release tree built with test-support refuses the build.
        r, b = self.cargo_build('coral-server-command v0.1.0 (/x/server/command)\ncoral-device feature "test-support"\n')
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn('STATUS FAIL tree', read(f"{b}/STATUS"))
        self.assertIn('feature "test-support"', read(f"{b}/STATUS"))
        self.assertFalse(os.path.exists(f"{b}/bin/coral-server-{self.commit[:12]}"))
        # nor may the refused binary have a record: with one, the guard would let it be served
        self.assertEqual(self.left_in_release(b), ["coral"])
        # Planted control: a node-build.sh that writes the record right after the build leaves one.
        line = 'then st ok server\n'
        early = '\n    bash tools/served_build_guard.sh record "$R/target/release/coral" "$C"\n'
        self.assertIn(line, read(os.path.join(KIT, "node-build.sh")))
        r, b = self.cargo_build('coral-device feature "test-support"\n', edit=lambda nb: nb.replace(line, line[:-1] + early))
        self.assertEqual((r.returncode, self.left_in_release(b)), (1, ["coral", "coral.served"]), r.stdout + r.stderr)

    def test_release_tree_with_a_feature_on_no_list_fails(self):
        tree = ('coral-server-command v0.1.0 (/x/server/command)\ncoral-macros v0.1.0 (proc-macro) (/x/std/macros)\nserde v1.0.0\n'
                'coral-server-command feature "default" (*)\nserde feature "peeks"\n')
        r, b = self.cargo_build(tree)  # an outside crate has its own features
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for crate in ("coral-server-command", "coral-macros"):
            r, b = self.cargo_build(f'{tree}{crate} feature "peeks"\n')
            self.assertEqual((r.returncode, self.left_in_release(b)), (1, ["coral"]), r.stdout + r.stderr)
            self.assertIn(f'no served build may have: {crate} feature "peeks"', read(f"{b}/STATUS"))
        # Fail closed: a tree without a crate of our own, and a damaged list.
        r, b = self.cargo_build('serde v1.0.0\nserde feature "default"\n')
        self.assertIn("names no crate of our own", read(f"{b}/STATUS"))
        at = "  wrapper=$PWD/tools/served_rustc.sh\n"
        for name, damage in (("gone", "sed -i '/^SERVED_FEATURES=/d'"), ("twice", "sed -i '/^SERVED_FEATURES=/p'"),
                             ("a pattern", "sed -i 's/^SERVED_FEATURES=.*/SERVED_FEATURES='\"'*'\"'/'")):
            with self.subTest(name):
                r, b = self.cargo_build(tree, edit=lambda nb, d=damage: nb.replace(at, f'{at}  {d} "$wrapper"\n'))
                self.assertIn("has no one line of served features", read(f"{b}/STATUS"))
                self.assertEqual((r.returncode, self.left_in_release(b)), (1, ["coral"]))

    def test_release_tree_with_a_planted_controls_feature_fails(self):
        # The names are read from served_rustc.sh: `mutant`, and one feature for one control (mut-..).
        for name in ("mutant", "mut-emit-swap"):
            with self.subTest(name):
                r, b = self.cargo_build(f'coral-server-command v0.1.0 (/x/server/command)\ncoral-math feature "{name}"\n')
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn(f'feature: coral-math feature "{name}"', read(f"{b}/STATUS"))
                self.assertFalse(os.path.exists(f"{b}/bin/coral-server-{self.commit[:12]}"))
        # Negative control: a name that only begins like one of them builds.
        tree = 'coral-server-command v0.1.0 (/x/server/command)\ncoral-math feature "mutex"\n'
        r, b = self.cargo_build(tree)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # Fail closed on this same tree: the wrapper's line is gone, is there twice, or would give grep a broken pattern.
        at = "  wrapper=$PWD/tools/served_rustc.sh\n"
        self.assertIn(at, read(os.path.join(KIT, "node-build.sh")))
        for name, damage in (("gone", "sed -i '/^PLANTED_FEATURES=/d'"), ("twice", "sed -i '/^PLANTED_FEATURES=/p'"),
                             ("a bracket", "sed -i 's/^PLANTED_FEATURES=.*/PLANTED_FEATURES='\"'mutant (mut'\"'/'"),
                             ("empty", "sed -i 's/^PLANTED_FEATURES=.*/PLANTED_FEATURES='\"''\"'/'")):
            with self.subTest(name):
                r, b = self.cargo_build(tree, edit=lambda nb, d=damage: nb.replace(at, f'{at}  {d} "$wrapper"\n'))
                self.assertIn("has no one line of planted controls' features", read(f"{b}/STATUS"))
                self.assertEqual((r.returncode, self.left_in_release(b)), (1, ["coral"]))

    # -- the served build: the rustc wrapper (tools/served_rustc.sh) during cargo, the guard on the binary after it. What
    # -- the wrapper refuses is shown with the real cargo in tools/test_served_rustc.py.
    TREE = 'coral-server-command v0.1.0 (/x/server/command)\ncoral-runtime-execution feature "default"\n'
    WRAPPED = ('RUSTC=rustc ', 'RUSTC_WRAPPER="$wrapper" ', 'RUSTC_WORKSPACE_WRAPPER="$wrapper" ')

    def wrappers(self, b):
        """What is wrong with the wrappers node-build.sh gave cargo for the build `b`, or None."""
        got = read(os.path.join(os.path.dirname(os.path.dirname(b)), "cargo-stub", "wrappers")).strip()
        wrapper = f"{b}/src/coral/tools/served_rustc.sh"
        ok = got == f"RUSTC=rustc RUSTC_WRAPPER={wrapper} RUSTC_WORKSPACE_WRAPPER={wrapper}" and os.access(wrapper, os.X_OK)
        return None if ok else got

    def test_the_server_is_built_through_the_rustc_wrapper(self):
        ambient = {"RUSTC": "/x/rustc", "RUSTC_WRAPPER": "/x/sccache", "RUSTC_WORKSPACE_WRAPPER": "/x/other"}
        r, b = self.cargo_build(self.TREE, env=ambient)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIsNone(self.wrappers(b))
        # Planted controls: node-build.sh without one of the three.
        for cut in self.WRAPPED:
            self.assertIn(cut, read(os.path.join(KIT, "node-build.sh")))
            r, b = self.cargo_build(self.TREE, env=ambient, edit=lambda nb: nb.replace(cut, ""))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("/x/", self.wrappers(b) or "", cut)

    def test_the_binary_of_an_older_build_is_not_kept(self):
        # The target dir is seeded from another build. A cargo that leaves no binary in release/ (a config file's
        # `build.target` moves it) must not get that build's binary kept under this commit's name.
        def seeded(edit=None):
            r, b = self.cargo_build(self.TREE, edit=edit, old_binary=True)
            before = read(os.path.join(os.path.dirname(os.path.dirname(b)), "cargo-stub", "before"))
            self.assertIn("STATUS ok seed", read(f"{b}/STATUS"), r.stdout + r.stderr)
            return before
        self.assertEqual(seeded(), "")
        line = '  rm -f "$R"/target/release/coral{,.served} "$R/logs/guard.log"\n'
        self.assertIn(line, read(os.path.join(KIT, "node-build.sh")))
        self.assertIn("/release/coral", seeded(edit=lambda nb: nb.replace(line, "")))  # planted control

    def test_a_server_without_its_record_is_not_kept(self):
        # Planted control: a node-build.sh that writes no record after the build: its own guard refuses the binary.
        line = '  for x in record binary; do\n'
        self.assertIn(line, read(os.path.join(KIT, "node-build.sh")))
        r, b = self.cargo_build(self.TREE, edit=lambda nb: nb.replace(line, "  for x in binary; do\n"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("binary: served_build_guard:", read(f"{b}/STATUS"))
        self.assertFalse(os.path.exists(f"{b}/bin/coral-server-{self.commit[:12]}"))

    def test_guard_refuses_a_fake_driver_binary(self):
        # Planted control: a built binary that holds the fake driver's marker is refused and never kept.
        r, b = self.cargo_build(self.TREE, marker=True)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        status = read(f"{b}/STATUS")
        self.assertIn("STATUS FAIL guard", status)
        self.assertIn("binary: served_build_guard:", status)
        self.assertFalse(os.path.exists(f"{b}/bin/coral-server-{self.commit[:12]}"))
        self.assertEqual(self.left_in_release(b), ["coral"])   # its record goes with the refusal
        # and the refusal is the guard's: a node-build.sh without the binary call keeps that same binary
        line = '  for x in record binary; do\n'
        self.assertIn(line, read(os.path.join(KIT, "node-build.sh")))
        r, b = self.cargo_build(self.TREE, marker=True, edit=lambda nb: nb.replace(line, "  for x in record; do\n"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(os.path.exists(f"{b}/bin/coral-server-{self.commit[:12]}"))

    def test_missing_cubin(self):
        root = self.node()
        for dirpath, _, files in os.walk(f"{self.build(root)}/code"):
            for f in files:
                os.remove(os.path.join(dirpath, f))
        r = self.preflight(root)
        self.assertGap(r, f"build.{self.commit[:12]}.code")
        self.assertIn("setA/manifests/k1.manifest", r.stdout)

    def test_no_locks_dir(self):
        root = self.node()
        shutil.rmtree(f"{root}/locks")
        self.assertGap(self.preflight(root), "dir.locks")
        # and gpulock refuses to run anything unlocked
        e = self.env(root)
        e["WHO"] = "selftest"
        r = run(["bash", f"{root}/lease-kit/gpulock.sh", "0", "--", "true"], e)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("refusing to run unlocked", r.stderr)
        self.assertIn("LEASE_LOCKS=", r.stderr)  # the error names the fix
        # A shared node with no LEASE_ROOT/locks: LEASE_LOCKS names an existing lock dir, and the job runs locked there.
        locks = tempfile.mkdtemp(dir=self.tmp, prefix="shared-locks.")
        e.update(LEASE_LOCKS=locks, GPULOCK_IGNORE_APPS="1")
        r = run(["bash", f"{root}/lease-kit/gpulock.sh", "0", "--", "true"], e)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(read(f"{locks}/gpu0.who").startswith("released by selftest "))  # released on exit
        self.assertGap(self.preflight(root, env={"LEASE_LOCKS": f"{locks}/missing"}), "dir.locks")
        self.assertNotIn("GAP dir.locks", self.preflight(root, env={"LEASE_LOCKS": locks}).stdout)
        # Control: a LEASE_LOCKS that does not exist is refused, never created, and nothing runs unlocked.
        e["LEASE_LOCKS"] = f"{locks}/missing"
        r = run(["bash", f"{root}/lease-kit/gpulock.sh", "0", "--", "touch", f"{locks}/ran"], e)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertFalse(os.path.exists(f"{locks}/missing") or os.path.exists(f"{locks}/ran"))

    # -- further controls on gaps a cold node can have
    def test_wrong_pinned_library(self):
        root = self.node()
        write(f"{root}/coral/pinned/libfake.so", b"other bytes\n")
        self.assertGap(self.preflight(root), "pinned.libfake.so")

    def test_no_safe_directory(self):
        root = self.node()
        os.remove(f"{root}/gitcfg/.gitconfig")
        self.assertGap(self.preflight(root), "git.safe")

    def test_venv_without_ninja(self):
        root = self.node()
        os.remove(f"{root}/venv/vllm/bin/ninja")
        r = self.preflight(root)
        self.assertGap(r, "vllm.ninja")
        self.assertGap(r, "bin.ninja")

    def test_unverified_weights(self):
        root = self.node()
        os.remove(f"{root}/out/verified/tiny.ok")
        self.assertGap(self.preflight(root), "weights.tiny")

    def test_failing_dry_run(self):
        r = self.preflight(self.node(), extra=["--dry-run", "test -x \"$BUILD/bin-tools/nonexistent\""])
        self.assertGap(r, "dry-run")

    # -- a node laid out by other scripts: what a non-login shell and another layout look like
    def test_tool_found_in_sys_path(self):
        root = self.node()
        path = os.path.join(root, "sbin-nouv")
        shutil.copytree(self.sbin, path, symlinks=True)
        os.remove(os.path.join(path, "uv"))
        write(f"{root}/sysbin/uv", "#!/bin/sh\nexit 0\n", 0o755)
        self.assertGap(self.preflight(root, path=path), "bin.uv")
        r = self.preflight(root, path=path, env={"LEASE_SYS_PATH": f"{root}/sysbin"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_ninja_from_venv_bin_reaches_jobs(self):
        root = self.node()
        os.remove(f"{root}/bin/ninja")
        r = self.preflight(root)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # a job started through gpulock sees the same ninja
        e = dict(self.env(root), WHO="selftest", GPULOCK_IGNORE_APPS="1")
        r = run(["bash", f"{root}/lease-kit/gpulock.sh", "0", "--", "sh", "-c", "command -v ninja"], e)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.strip(), f"{root}/venv/vllm/bin/ninja")

    def test_pins_from_build_source(self):
        root = self.node()
        shutil.rmtree(f"{root}/lease-kit/pins")
        r = self.preflight(root)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        shutil.rmtree(f"{self.build(root)}/src")
        self.assertGap(self.preflight(root), "kit.pins")

    def test_other_layout_needs_flags(self):
        root = self.node()
        os.rename(self.build(root), f"{root}/coral/main-{self.commit}")
        os.rename(f"{root}/venv/vllm", f"{root}/venv/vllm034")
        r = self.preflight(root)
        self.assertGap(r, "build")
        self.assertGap(r, "vllm.venv")
        r = self.preflight(root, extra=["--build", f"{root}/coral/main-{self.commit}"],
                           env={"LEASE_VENV": f"{root}/venv/vllm034"})
        self.assertNotIn("GAP build", r.stdout)
        self.assertNotIn("GAP vllm.venv", r.stdout)

    def test_stage_refuses_missing_object(self):
        r = self.stage(os.path.join(self.tmp, "staged-bad"), f"{self.tmp}/pool/empty")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("NOCODE", r.stderr)
        self.assertIn("setA/manifests/k1.manifest", r.stderr)
        self.assertNotIn("m1.manifest", r.stderr)  # other targets are not staged

    def test_stage_includes_model_images(self):
        self.assertEqual(read(f"{self.build(self.base_root)}/code/images/tiny.cubin"), IMG.decode())
        # Planted control: a pool without the model's image is refused, naming the image's manifest.
        r = self.stage(os.path.join(self.tmp, "staged-no-image"), f"{self.tmp}/pool/no-image")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("NOCODE std/kernels/h100/images/manifests/tiny.manifest", r.stderr)
        self.assertNotIn("k1.manifest", r.stderr)

    def stage_served(self, name, text, pool):
        """A stage in dir `name` for the served list `text` (None: the file is not there), and its stage-kit.sh result."""
        served = os.path.join(self.tmp, name + ".list")
        if text is not None:
            write(served, text)
        out = os.path.join(self.tmp, name)
        return out, self.stage(out, f"{self.tmp}/pool/{pool}", extra=("--served", served))

    def test_served_stage_names_the_absent_and_refuses_a_served_one(self):
        tiny = "std/kernels/h100/images/manifests/tiny.manifest"
        # The image is in no pool and no served plan names it: packed around, and named on stdout.
        out, r = self.stage_served("served", sha(OBJ) + "\n", "no-image")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"ABSENT {tiny} code-sha256 {sha(IMG)}\n", r.stdout)
        self.assertIn("(2 code objects)", r.stdout)
        # On the node: each kernel has the object under its own name, the list came with it, and preflight takes the build.
        root, tar = self.node(), f"{out}/stage-{self.commit[:12]}.tar"
        b = run(["bash", f"{root}/lease-kit/node-build.sh", tar, "--no-cargo"], self.env(root))
        self.assertEqual(b.returncode, 0, b.stdout + b.stderr)
        code = f"{self.build(root)}/code"
        self.assertEqual(sorted(os.listdir(f"{code}/setA")), ["k1.cubin", "k2.cubin"])
        self.assertEqual(read(f"{code}/SERVED"), f"served {sha(OBJ)}\nabsent {sha(IMG)} {tiny}\n")
        self.assertIn("  ./code/SERVED\n", read(f"{self.build(root)}/STAGE.sha256"))
        r = self.preflight(root)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"INFO build.{self.commit[:12]}.code: 1 manifest(s)", r.stdout)
        # Controls: a list with another line is refused; a served object that is gone is a gap, even when listed as absent.
        listed = read(f"{code}/SERVED")
        write(f"{code}/SERVED", listed + "absent all\n")
        r = self.preflight(root)
        self.assertGap(r, f"build.{self.commit[:12]}.code")
        self.assertIn("SERVED:3: 'absent all' is neither", r.stdout)
        write(f"{code}/SERVED", listed + f"absent {sha(OBJ)} k1\n")
        shutil.rmtree(f"{code}/setA")
        r = self.preflight(root)
        self.assertGap(r, f"build.{self.commit[:12]}.code")
        self.assertIn("setA/manifests/k1.manifest", r.stdout)
        self.assertNotIn(tiny, r.stdout)
        # Control: the same pool with the image served is refused by the image's name, and no stage is left.
        out, r = self.stage_served("served-gone", f"{sha(OBJ)}\n{sha(IMG)}\n", "no-image")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(f"NOCODE {tiny} code-sha256 {sha(IMG)}", r.stderr)
        self.assertNotIn("k1.manifest", r.stderr)
        self.assertFalse(os.path.exists(f"{out}/stage-{self.commit[:12]}.tar"))

    def test_two_manifests_of_one_object_each_get_it_by_name(self):
        """The server reads an object as <entry>.hsaco. Control: without --served the pool's one file is there once,
        under its name in the pool."""
        coral, d = os.path.join(self.tmp, "one-object"), sha(OBJ)
        for entry in ("embed", "head"):
            write(f"{coral}/std/kernels/mi210/kernels/gfx90a/manifests/{entry}.manifest",
                  f"coral-code-object 1\nentry {entry}\ntarget hip:gfx90a:64\ncode-sha256 {d}\n")
        write(f"{coral}/served", d + "\n")
        for more, want in ((["--served", f"{coral}/served"], ["embed.hsaco", "head.hsaco"]), ([], ["anything.cubin"])):
            code = f"{coral}/code{len(more)}"
            r = run(["python3", "-I", os.path.join(KIT, "lease_kit.py"), "stage-code", coral, code, "--target", "hip:gfx90a",
                     "--objects", f"{self.tmp}/pool/no-image", *more], dict(os.environ))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(sorted(os.listdir(f"{code}/gfx90a")), want)
            self.assertEqual({read(f"{code}/gfx90a/{f}") for f in want}, {OBJ.decode()})

    def test_a_wrong_served_list_is_refused(self):
        for name, text, why in (
                ("no-file", None, "No such file"), ("empty", "", "names no digest"),
                ("no-digest", sha(OBJ) + "\nk1\n", "no-digest.list:2: 'k1' is no SHA-256"),
                ("blank-line", sha(OBJ) + "\n\n", "blank-line.list:2: '' is no SHA-256"),
                ("unknown", f"{sha(OBJ)}\n{'1' * 64}\n", f"NOMANIFEST served digest {'1' * 64}"),
                # the MI210's manifest, and a vendor library's: neither is a code object of this target
                ("other-target", "0" * 64 + "\n", f"NOMANIFEST served digest {'0' * 64}"),
                ("vendor-lib", sha(LIB) + "\n", f"NOMANIFEST served digest {sha(LIB)}")):
            with self.subTest(name):
                out, r = self.stage_served(name, text, "base")
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn(why, r.stderr)
                self.assertFalse(os.path.exists(f"{out}/stage-{self.commit[:12]}.tar"))

    # -- the host upload step: a capped number of copies at once, and a failed copy fails the step
    def upload(self, root, put_body, files, jobs):
        put = os.path.join(root, "put.sh")
        write(put, "#!/bin/sh\n" + put_body, 0o755)
        e = dict(self.env(root), UP=os.path.join(root, "upcount"))
        os.makedirs(e["UP"], exist_ok=True)
        return run(["bash", f"{root}/lease-kit/upload.sh", "--put", f"sh {put}", "--dest", "/node/up",
                    "--jobs", str(jobs), "--locks", f"{root}/uplocks", *files], e)

    def test_upload_caps_concurrency_and_fails_loudly(self):
        root = self.node()
        files = []
        for i in range(8):
            files.append(f"{root}/f{i}.tar")
            write(files[-1], f"file {i}\n")
        # A copy goes on once two were there at once: with a cap of 3 the second always comes, however slowly. One after the other, none does.
        count = ('touch "$UP/$$"\nfor _ in $(seq 100); do\n  ls "$UP" | grep -v max | wc -l >> "$UP/max"\n'
                 '  [ "$(sort -n "$UP/max" | tail -n 1)" -lt 2 ] || break\n  sleep 0.1\ndone\nsleep 0.3\nrm "$UP/$$"\n')
        r = self.upload(root, count, files, 3)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("UPLOAD OK 8 file(s)", r.stdout)
        peak = max(int(x) for x in read(f"{root}/upcount/max").split())
        self.assertLessEqual(peak, 3)
        self.assertGreaterEqual(peak, 2)   # the cap is a cap, not a serialization
        busy = 'case "$1" in *f5.tar) echo "Error: database busy" >&2; exit 1;; esac\n'
        r = self.upload(root, busy, files, 3)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(f"UPLOAD FAIL {root}/f5.tar rc 1: Error: database busy", r.stdout)
        self.assertIn("UPLOAD FAIL 1 of 8", r.stdout)


if __name__ == "__main__":
    unittest.main()
