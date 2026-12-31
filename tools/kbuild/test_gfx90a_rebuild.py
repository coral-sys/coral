"""Controls for gfx90a_rebuild.py with a stand-in hipcc (a script that reports the pinned version and writes fixed
bytes) and a stand-in Triton interpreter: a matching object passes; a planted byte flip, a wrong pinned digest and a
changed source are refused; --abi appends a matching object's abi lines to its committed manifest and refuses
a mismatched object or param list; --write writes a new entry's manifest from its spec (hipcc and Triton) and refuses a hipcc
spec without params; a Triton install is accepted by its wheel's file list (cuda_rebuild's check), so a venv-specific
launcher script does not matter, and an install file that differs from its RECORD row is refused."""
# bar-reads: coral/std/kernels/mi210/kernels/gfx90a
# bar-reads: coral/tests/planted/gfx90a-qualify
# bar-reads: coral/tests/planted/gfx90a-qualify
import hashlib
import io
import json
import os
import subprocess
import tempfile
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cuda_rebuild  # noqa: E402
import gfx90a_rebuild  # noqa: E402

# The fixture objects are stand-ins, not code objects: the `abi` line reader (family.abi_lines, tested on real cubin
# and hsaco fixtures in test_family) is stubbed to no lines here; Write.test_abi_lines_end_the_manifest checks the wiring.
cuda_rebuild.abi_lines = lambda binary, symbol, what='': []
gfx90a_rebuild.abi_lines = lambda binary, symbol, what='': []

# The fixture repos are not the checkout a pool run's CORAL_MAIN_SHA names: no test inherits it.
os.environ.pop('CORAL_MAIN_SHA', None)


def git(root: Path, *args: str) -> str:
    """Run git in `root` with a fixed identity and no signing (the fixture repos)."""
    return subprocess.run(['git', '-C', str(root), '-c', 'user.name=fixture', '-c', 'user.email=fixture@test',
                           '-c', 'commit.gpgsign=false', *args], check=True, capture_output=True, text=True).stdout


def git_checkout(root: Path) -> None:
    """Make `root` a git checkout whose `origin` is itself, so origin/main is HEAD and the behind-main guard passes
    (every tool run builds from a checkout); a no-op once it is one."""
    if (root / '.git').exists():
        return
    git(root, 'init', '-q', '-b', 'main')
    git(root, 'add', '-A')
    git(root, 'commit', '-q', '--allow-empty', '-m', 'fixture')
    git(root, 'remote', 'add', 'origin', str(root))


def main_ahead(root: Path, rel: str, text: str) -> str:
    """Give `root` an origin whose main has one commit HEAD lacks, writing `text` to `rel`; its short sha."""
    git_checkout(root)
    origin = root / '.fixture-origin'
    subprocess.run(['git', 'clone', '-q', str(root), str(origin)], check=True, capture_output=True)
    (origin / rel).parent.mkdir(parents=True, exist_ok=True)
    (origin / rel).write_text(text)
    git(origin, 'add', '-A')
    git(origin, 'commit', '-q', '-m', f'main fixes {rel}')
    git(root, 'remote', 'set-url', 'origin', str(origin))
    return git(origin, 'rev-parse', '--short', 'HEAD').strip()


def fetch_main_sha(root: Path) -> str:
    """Fetch `root`'s origin main into refs/remotes/origin/main (as the build pool does before a run); its full sha."""
    git(root, 'fetch', '-q', 'origin', '+refs/heads/main:refs/remotes/origin/main')
    return git(root, 'rev-parse', 'refs/remotes/origin/main').strip()


def read_only_git(test: unittest.TestCase, root: Path) -> None:
    """Make `root`'s .git read-only, as the build pool mounts it into the CI image, so `git fetch` fails (restored at
    cleanup, if the fixture's own cleanup has not removed it already). As root a mode bit does not stop a write, so origin then also points at a missing path."""
    if os.geteuid() == 0:
        git(root, 'remote', 'set-url', 'origin', str(root / 'no-such-remote'))
    dot = root / '.git'
    modes = {q: q.stat().st_mode for q in [dot, *dot.rglob('*')] if not q.is_symlink()}
    test.addCleanup(lambda: [q.chmod(m) for q, m in modes.items() if q.exists()])
    for q, m in modes.items():
        q.chmod(m & ~0o222)


def elf(text: bytes, debug: bytes) -> bytes:
    """A minimal 64-bit little-endian ELF object with sections .text and .debug_str (and the section name table)."""
    names = b'\0.text\0.debug_str\0.shstrtab\0'
    body = text + debug + names
    shoff = 64 + len(body)
    head = bytearray(64)
    head[0:6] = b'\x7fELF\x02\x01'
    head[0x28:0x30] = shoff.to_bytes(8, 'little')
    head[0x3A:0x3C] = (64).to_bytes(2, 'little')
    head[0x3C:0x3E] = (4).to_bytes(2, 'little')
    head[0x3E:0x40] = (3).to_bytes(2, 'little')

    def sh(name, off, size):
        h = bytearray(64)
        h[0:4] = name.to_bytes(4, 'little')
        h[0x18:0x20] = off.to_bytes(8, 'little')
        h[0x20:0x28] = size.to_bytes(8, 'little')
        return bytes(h)

    shdrs = (sh(0, 0, 0) + sh(1, 64, len(text)) + sh(7, 64 + len(text), len(debug))
             + sh(18, 64 + len(text) + len(debug), len(names)))
    return bytes(head) + body + shdrs


OBJ = elf(b'\x01\x02\x03\x04 the instruction stream', b'/build/vllm/ops.py')

SRC = b'// kernel source\n'


class RebuildFixture(unittest.TestCase):
    """One hipcc entry with a stand-in compiler, built from a git checkout of the fixture tree."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        hipcc = t / 'rocm/bin/hipcc'
        hipcc.parent.mkdir(parents=True)
        hipcc.write_text('#!/bin/sh\n[ "$1" = --version ] && { echo "HIP version: 6.4.43483-a187df25c"; exit 0; }\n'
                         'while [ $# -gt 1 ]; do [ "$1" = -o ] && cat "$(dirname "$0")/../../obj" > "$2"; shift; done\n')
        os.chmod(hipcc, 0o755)
        (t / 'obj').write_bytes(OBJ)
        self.rocm, self.k = str(t / 'rocm'), t / 'kernels'
        for d in ('specs', 'manifests', 'src'):
            (self.k / d).mkdir(parents=True)
        (self.k / 'toolchains.json').write_text('{"triton": {}}')
        (self.k / 'src/k.hip').write_bytes(SRC)
        self.write(hashlib.sha256(SRC).hexdigest(), hashlib.sha256(OBJ).hexdigest())

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, src_sha, code_sha, text_sha=None):
        spec = {'entry': 'k', 'compiler': 'hipcc', 'file': 'src/k.hip', 'source_sha256': src_sha}
        (self.k / 'specs/k.json').write_text(json.dumps(spec))
        (self.k / 'manifests/k.manifest').write_text(
            f'coral-code-object 1\nentry k\nsymbol k\ncode-sha256 {code_sha}\n'
            + (f'code-text-sha256 {text_sha}\n' if text_sha else '') +
            'provenance compiler hipcc 6.4.43483-a187df25c --genco --offload-arch=gfx90a -O3\n')

    def run_tool(self, *extra):
        git_checkout(Path(self.tmp.name))
        out = Path(self.tmp.name) / 'out'
        with redirect_stdout(io.StringIO()) as s:
            rc = gfx90a_rebuild.main([str(out), '--kernels', str(self.k), '--hipcc', self.rocm, *extra])
        return rc, s.getvalue()


class Rebuild(RebuildFixture):
    def test_match(self):
        rc, text = self.run_tool()
        self.assertEqual(rc, 0, text)
        self.assertIn('1 match, 0 refused', text)

    def test_planted_byte_refused(self):
        rc, text = self.run_tool('--plant', 'k')
        self.assertEqual(rc, 1)
        self.assertIn('is not the pinned', text)

    def test_wrong_pin_refused(self):
        self.write(hashlib.sha256(SRC).hexdigest(), '0' * 64)
        self.assertEqual(self.run_tool()[0], 1)

    def test_changed_source_refused(self):
        (self.k / 'src/k.hip').write_bytes(SRC + b'// edit\n')
        rc, text = self.run_tool()
        self.assertEqual(rc, 1)
        self.assertIn('digest is not the spec', text)

    def text_pin(self):
        return gfx90a_rebuild.sha(b'\x01\x02\x03\x04 the instruction stream')

    def test_text_pin_ignores_bytes_outside_text(self):
        # the file pin names another build (vLLM's debug path), the .text pin is this code: it matches, with a note
        self.write(hashlib.sha256(SRC).hexdigest(), '1' * 64, self.text_pin())
        rc, text = self.run_tool()
        self.assertEqual(rc, 0, text)
        self.assertIn('differs from', text)

    def test_text_pin_refuses_changed_code(self):
        self.write(hashlib.sha256(SRC).hexdigest(), hashlib.sha256(OBJ).hexdigest(), '0' * 64)
        rc, text = self.run_tool()
        self.assertEqual(rc, 1)
        self.assertIn('.text sha256', text)

    def test_planted_text_byte_refused(self):
        self.write(hashlib.sha256(SRC).hexdigest(), hashlib.sha256(OBJ).hexdigest(), self.text_pin())
        rc, text = self.run_tool('--plant', 'k')
        self.assertEqual(rc, 1)
        self.assertIn('.text sha256', text)

    def test_entries_from_another_folder(self):
        # specs and manifests of the other folder, the source and toolchains of --kernels
        far = Path(self.tmp.name) / 'planted'
        far.mkdir()
        for d in ('specs', 'manifests'):
            (self.k / d).rename(far / d)
        rc, text = self.run_tool('--entries', str(far))
        self.assertEqual((rc, '1 match, 0 refused' in text), (0, True), text)
        # controls: another source is refused, and without the option no entry is found
        (self.k / 'src/k.hip').write_bytes(SRC + b'// edit\n')
        rc, text = self.run_tool('--entries', str(far))
        self.assertEqual(rc, 1)
        self.assertIn('digest is not the spec', text)
        self.assertIn('0 match, 0 refused', self.run_tool()[1])

    def test_text_of(self):
        o = Path(self.tmp.name) / 'obj'
        with redirect_stdout(io.StringIO()) as s:
            rc = gfx90a_rebuild.main(['--text-of', str(o)])
        self.assertEqual(rc, 0)
        self.assertIn(self.text_pin(), s.getvalue())


class AbiMode(RebuildFixture):
    """`--abi`: a committed manifest gains its binary's `abi` lines, every other line kept, only when its object
    matches the pin and its `param` lines pack to the binary's parameters."""

    PARAMS = 'param a ptr 16\nparam n i32 1\nprovenance triton-cache-key 7027505a\n'

    def setUp(self):
        super().setUp()
        self.m = self.k / 'manifests/k.manifest'
        self.m.write_text(self.m.read_text() + self.PARAMS)
        self.before = self.m.read_text()

    def run_abi(self, abi, *extra):
        with mock.patch.object(gfx90a_rebuild, 'abi_lines', return_value=abi):
            return self.run_tool('--abi', *extra)

    def test_abi_lines_appended_every_line_kept(self):
        rc, text = self.run_abi(['abi 0 8', 'abi 8 4'])
        self.assertEqual(rc, 0, text)
        self.assertIn('(abi lines added)', text)
        self.assertEqual(self.m.read_text(), self.before + 'abi 0 8\nabi 8 4\n')

    def test_second_run_leaves_it(self):
        self.run_abi(['abi 0 8', 'abi 8 4'])
        rc, text = self.run_abi(['abi 0 8', 'abi 8 4'])
        self.assertEqual(rc, 0, text)
        self.assertIn('(abi lines already stated)', text)
        self.assertEqual(self.m.read_text(), self.before + 'abi 0 8\nabi 8 4\n')

    def test_planted_byte_writes_nothing(self):  # negctl: an object that is not the pinned one gives no abi lines
        rc, text = self.run_abi(['abi 0 8', 'abi 8 4'], '--plant', 'k')
        self.assertEqual(rc, 1)
        self.assertIn('is not the pinned', text)
        self.assertEqual(self.m.read_text(), self.before)

    def test_wrong_pin_writes_nothing(self):  # negctl
        self.m.write_text(self.before.replace(hashlib.sha256(OBJ).hexdigest(), '0' * 64))
        rc, _ = self.run_abi(['abi 0 8', 'abi 8 4'])
        self.assertEqual(rc, 1)
        self.assertNotIn('abi ', self.m.read_text())

    def test_params_not_the_binarys_refused(self):  # negctl: a 32-bit param over an 8-byte binary parameter
        rc, text = self.run_abi(['abi 0 8', 'abi 8 8'])
        self.assertEqual(rc, 1)
        self.assertIn('do not pack to the binary', text)
        self.assertEqual(self.m.read_text(), self.before)

    def test_param_count_not_the_binarys_refused(self):  # negctl
        rc, text = self.run_abi(['abi 0 8'])
        self.assertEqual(rc, 1)
        self.assertIn('do not pack to the binary', text)

    def test_other_abi_lines_refused(self):  # negctl: a manifest stating other abi lines is not rewritten
        self.m.write_text(self.before + 'abi 0 8\nabi 16 4\n')
        rc, text = self.run_abi(['abi 0 8', 'abi 8 4'])
        self.assertEqual(rc, 1)
        self.assertIn('states abi lines', text)
        self.assertEqual(self.m.read_text(), self.before + 'abi 0 8\nabi 16 4\n')

    def test_no_param_line_refused(self):  # negctl
        self.m.write_text(self.before.replace('param a ptr 16\nparam n i32 1\n', ''))
        rc, text = self.run_abi([])
        self.assertEqual(rc, 1)
        self.assertIn('no param line', text)

    def test_with_abi_widths(self):
        # a bool is packed as 4 bytes and may be a 1-byte parameter; a by-value b<n> is n bytes
        m = 'param f bool 1\nparam s b12 1\n'
        self.assertTrue(gfx90a_rebuild.with_abi(m, ['abi 0 1', 'abi 4 12']).endswith('abi 0 1\nabi 4 12\n'))
        self.assertTrue(gfx90a_rebuild.with_abi(m, ['abi 0 4', 'abi 4 12']).endswith('abi 4 12\n'))
        with self.assertRaises(ValueError):  # negctl: an i32 is never a 1-byte parameter
            gfx90a_rebuild.with_abi('param n i32 1\n', ['abi 0 1'])

    def test_with_write_refused(self):  # negctl
        rc, text = self.run_abi(['abi 0 8', 'abi 8 4'], '--write')
        self.assertEqual(rc, 2)
        self.assertEqual(self.m.read_text(), self.before)

    def test_with_allow_behind_main_refused(self):  # negctl: --abi never builds from a tree behind main
        rc, text = self.run_abi(['abi 0 8', 'abi 8 4'], '--allow-behind-main')
        self.assertEqual(rc, 2)
        self.assertIn('never build from a tree behind', text)


HEADER = b'// shared rounding helper\n'
WHEEL = {'triton/__init__.py': b'__version__ = "3.8.0"\n', 'triton/backends/amd/lib/ld.lld': b'\x7fELF lld',
         'triton-3.8.0.dist-info/METADATA': b'Name: triton\nVersion: 3.8.0\n'}


def record_row(path: str, b: bytes) -> str:
    import base64
    return f'{path},sha256={base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode()},{len(b)}'


# the pin: the files digest of the wheel's own RECORD
FILES = cuda_rebuild.files_digest(''.join(record_row(p, b) + '\n' for p, b in WHEEL.items())
                                  + 'triton-3.8.0.dist-info/RECORD,,\n')
TEXT_SHA = hashlib.sha256(b'\x01\x02\x03\x04 the instruction stream').hexdigest()
KT_SHA = hashlib.sha256(b'# triton kernel\n').hexdigest()


class Write(unittest.TestCase):
    """--write: each manifest comes from the spec and the build alone (no manifest exists beforehand)."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.args = t / 'hipcc.args'
        hipcc = t / 'rocm/bin/hipcc'
        hipcc.parent.mkdir(parents=True)
        hipcc.write_text('#!/bin/sh\n[ "$1" = --version ] && { echo "HIP version: 6.4.43483-a187df25c"; exit 0; }\n'
                         f'echo "$@" > {self.args}\n'
                         'while [ $# -gt 1 ]; do [ "$1" = -o ] && cat "$(dirname "$0")/../../obj" > "$2"; shift; done\n')
        os.chmod(hipcc, 0o755)
        (t / 'obj').write_bytes(OBJ)
        # a pip install of the stand-in wheel in a venv layout: pip adds a .pyc, its INSTALLER record and the
        # `../../../bin/proton` launcher whose shebang names this venv, so the install's RECORD differs per venv
        self.site = t / 'venv/lib/python3.12/site-packages'
        extra = {'triton/__pycache__/__init__.cpython-312.pyc': b'pyc', 'triton-3.8.0.dist-info/INSTALLER': b'pip\n',
                 '../../../bin/proton': f'#!{t}/venv/bin/python\n'.encode()}
        for path, b in {**WHEEL, **extra}.items():
            f = (self.site / path).resolve()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b)
        (self.site / 'triton-3.8.0.dist-info/RECORD').write_text(
            ''.join(record_row(path, b) + '\n' for path, b in {**extra, **WHEEL}.items())
            + 'triton-3.8.0.dist-info/RECORD,,\n')
        # the stand-in interpreter: the install check (`-c`) runs for real against that install; as the worker, fixed
        # object bytes and the facts a real compile reports
        py = t / 'python'
        facts = {'symbol': 'kern_0d1d', 'shared': 512, 'num_warps': 4, 'version': '3.8.0',
                 'arg_names': ['x_ptr', 'n', 'stride', 'BLOCK', 'DT', 'ACT', 'FLAG', 'EPS', 'NONE', 'ONE']}
        py.write_text(f'#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\n'
                      f'if sys.argv[2] == "-c":\n    sys.path.insert(0, {str(self.site)!r})\n    exec(sys.argv[3])\n'
                      '    sys.exit(0)\n'
                      'job = json.loads(sys.stdin.read())\n'
                      f'Path(job["out"]).write_bytes({OBJ!r})\n'
                      f'Path(job["out"] + ".json").write_text(json.dumps({facts!r}))\n')
        os.chmod(py, 0o755)
        self.rocm, self.py, self.k = str(t / 'rocm'), str(py), t / 'kernels'
        for d in ('specs', 'manifests', 'src/sub'):
            (self.k / d).mkdir(parents=True)
        (self.k / 'toolchains.json').write_text(json.dumps({
            'triton': {'3.8.0': {'wheel': 'triton-3.8.0-stand-in.whl', 'wheel_sha256': '0' * 64, 'files': FILES}},
            'hipcc': {'6.4.43483-a187df25c': 'ROCm 6.4.1', '7.1.25424-4179531dcd': 'ROCm 7.1'}}))
        (self.k / 'src/k.hip').write_bytes(b'#include "rne.h"\n#include <hip/hip_runtime.h>\n' + SRC)
        (self.k / 'src/rne.h').write_bytes(HEADER)
        (self.k / 'src/sub/kt.py').write_bytes(b'# triton kernel\n')

    def tearDown(self):
        self.tmp.cleanup()

    def hip_spec(self, **extra):
        spec = {'entry': 'kh', 'compiler': 'hipcc', 'file': 'src/k.hip', 'kernel': 'coral_k', 'target': 'hip:gfx90a:64',
                'source_sha256': gfx90a_rebuild.sha((self.k / 'src/k.hip').read_bytes()), 'block': 256,
                'defines': {'CORAL_STATE': 262144, 'CORAL_SCATTER': 1},
                'params': [['pool', 'ptr', 16], ['entries', 'ptr', 8], ['seqs', 'i64', 1]], **extra}
        (self.k / 'specs/kh.json').write_text(json.dumps(spec))

    def triton_spec(self):
        spec = {'entry': 'kt', 'compiler': 'triton', 'path': 'src', 'module': 'sub.kt', 'kernel': 'kern',
                'source_sha256': gfx90a_rebuild.sha(b'# triton kernel\n'), 'target': 'hip:gfx90a:64', 'triton': '3.8.0',
                'num_warps': 4, 'num_stages': 2, 'vllm_object_sha256': '9' * 64,
                'params': {'x_ptr': '*bf16:16S', 'n': 'i32', 'stride': 'i64:16', 'BLOCK': 128, 'DT': {'dtype': 'bf16'},
                           'ACT': {'str': 'silu'}, 'FLAG': True, 'EPS': 1e-06, 'NONE': None, 'ONE': 'one'}}
        (self.k / 'specs/kt.json').write_text(json.dumps(spec))

    def run_tool(self, *extra):
        git_checkout(Path(self.tmp.name))
        out = Path(self.tmp.name) / 'out'
        with redirect_stdout(io.StringIO()) as s:
            rc = gfx90a_rebuild.main([str(out), '--kernels', str(self.k), '--hipcc', self.rocm,
                                      '--triton', f'3.8.0={self.py}', *extra])
        return rc, s.getvalue()

    def test_abi_lines_end_the_manifest(self):
        # The binary's own parameters, read from the built object, end the manifest (boot's ABI check reads them).
        self.hip_spec()
        with mock.patch.object(gfx90a_rebuild, 'abi_lines', return_value=['abi 0 8', 'abi 8 8']) as read:
            rc, text = self.run_tool('--write')
        self.assertEqual(rc, 0, text)
        self.assertTrue((self.k / 'manifests/kh.manifest').read_text().endswith('abi 0 8\nabi 8 8\n'))
        self.assertEqual(read.call_args.args[1], 'coral_k')

    def test_a_hint_of_another_word_is_refused(self):  # negctl
        for p in ('*bf16:16T', '*bf16:', 'i32:16S'):
            with self.subTest(p), self.assertRaisesRegex(ValueError, 'parameter X: hint'):
                gfx90a_rebuild.triton_params({'params': {'X': p}}, ['X'])

    def test_hipcc_manifest_written(self):
        self.hip_spec()
        rc, text = self.run_tool('--write')
        self.assertEqual(rc, 0, text)
        self.assertIn('(manifest written)', text)
        flags = ('--genco --offload-arch=gfx90a --no-gpu-bundle-output -cuid=kh -O3 -DCORAL_STATE=262144 '
                 '-DCORAL_SCATTER=1')
        # the flags hipcc ran with are the spec's
        self.assertTrue(self.args.read_text().startswith(flags + ' '), self.args.read_text())
        src_sha = gfx90a_rebuild.sha((self.k / 'src/k.hip').read_bytes())
        self.assertEqual((self.k / 'manifests/kh.manifest').read_text(), f"""coral-code-object 1
entry kh
symbol coral_k
target hip:gfx90a:64
code-sha256 {gfx90a_rebuild.sha(OBJ)}
block 256
shared 0
param pool ptr 16
param entries ptr 8
param seqs i64 1
const CORAL_STATE 262144
const CORAL_SCATTER 1
provenance source src/k.hip {src_sha}
provenance include rne.h {gfx90a_rebuild.sha(HEADER)}
provenance compiler hipcc 6.4.43483-a187df25c {flags}
""")
        # the written manifest is the pin a later comparison run checks against
        rc, text = self.run_tool()
        self.assertEqual(rc, 0, text)
        self.assertIn('1 match, 0 refused', text)

    def image_hipcc(self):
        # a stand-in hipcc whose device preprocessing (-E) names the source and one header of each -I tree it is given
        hipcc = Path(self.rocm) / 'bin/hipcc'
        hipcc.write_text('#!/bin/sh\n[ "$1" = --version ] && { echo "HIP version: 6.4.43483-a187df25c"; exit 0; }\n'
                         'for a in "$@"; do case "$a" in -E) pre=1;; -I*) inc="${a#-I}";; esac; done\n'
                         'if [ -n "$pre" ]; then echo "# 1 \\"$inc/fw/a.h\\""; echo "# 1 \\"$inc/fw/b.h\\""; exit 0; fi\n'
                         f'echo "$@" > {self.args}\n'
                         'while [ $# -gt 1 ]; do [ "$1" = -o ] && cat "$(dirname "$0")/../../obj" > "$2"; shift; done\n')
        tree = Path(self.tmp.name) / 'img/include'
        (tree / 'fw').mkdir(parents=True)
        (tree / 'fw/a.h').write_bytes(b'// a\n')
        (tree / 'fw/b.h').write_bytes(b'// b\n')
        (tree / 'fw/unread.h').write_bytes(b'// not read\n')
        return tree

    def test_image_tree_read_set_pinned(self):
        # An include tree from a pinned build image: the compiler line records -I{image:NAME} (host independent), the
        # build runs with the host's copy, and the manifest pins the headers read (not the unread one); a second run
        # matches, and a changed header that is read is refused.
        tree = self.image_hipcc()
        img = {'name': 'fw', 'image': 'img@sha256:' + '1' * 64, 'path': '/usr/include/fw'}
        self.hip_spec(flags=['-std=c++20'], image_trees=[img])
        rc, text = self.run_tool('--write', '--image-tree', f'fw={tree}')
        self.assertEqual(rc, 0, text)
        self.assertIn(f'-std=c++20 -I{tree.resolve()} -DCORAL_STATE', self.args.read_text())
        man = (self.k / 'manifests/kh.manifest').read_text()
        rows = ''.join(f'fw/{n} {gfx90a_rebuild.sha(b)}\n' for n, b in (('a.h', b'// a\n'), ('b.h', b'// b\n')))
        self.assertIn(f'provenance image-tree fw img@sha256:{"1" * 64} /usr/include/fw read-sha256 '
                      f'{gfx90a_rebuild.sha(rows.encode())} files 2\n', man)
        self.assertIn(' -std=c++20 -I{image:fw} -DCORAL_STATE=262144', man)
        rc, text = self.run_tool('--image-tree', f'fw={tree}')
        self.assertEqual((rc, '1 match, 0 refused' in text), (0, True), text)
        (tree / 'fw/b.h').write_bytes(b'// b changed\n')
        rc, text = self.run_tool('--image-tree', f'fw={tree}')
        self.assertEqual(rc, 1, text)
        self.assertIn('image tree fw: the headers read', text)

    def test_image_tree_not_given_refused(self):  # negctl: the build reads a tree the host did not pass
        self.image_hipcc()
        self.hip_spec(image_trees=[{'name': 'fw', 'image': 'img@sha256:' + '1' * 64, 'path': '/usr/include/fw'}])
        rc, text = self.run_tool('--write')
        self.assertEqual(rc, 1, text)
        self.assertIn('no --image-tree fw=DIR', text)
        self.assertFalse((self.k / 'manifests/kh.manifest').exists())

    def test_hipcc_spec_names_its_version(self):
        self.hip_spec(hipcc='7.1.25424-4179531dcd')
        rc, text = self.run_tool('--write')  # the stand-in reports 6.4 only: no install for 7.1
        self.assertEqual(rc, 1)
        self.assertIn('no --hipcc ROCm install reports HIP version 7.1.25424-4179531dcd', text)

    def test_hipcc_spec_without_params_refused(self):
        self.hip_spec()
        spec = json.loads((self.k / 'specs/kh.json').read_text())
        del spec['params']
        (self.k / 'specs/kh.json').write_text(json.dumps(spec))
        rc, text = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('spec has no params', text)
        self.assertFalse((self.k / 'manifests/kh.manifest').exists())

    def test_triton_manifest_written(self):
        self.triton_spec()
        rc, text = self.run_tool('--write')
        self.assertEqual(rc, 0, text)
        self.assertEqual((self.k / 'manifests/kt.manifest').read_text(), f"""coral-code-object 1
entry kt
symbol kern_0d1d
target hip:gfx90a:64
code-sha256 {gfx90a_rebuild.sha(OBJ)}
code-text-sha256 {TEXT_SHA}
block 256
shared 512
param x_ptr ptr 16 range32
param n i32 1
param stride i64 16
param global_scratch null 1
param profile_scratch null 1
const ACT "silu"
const BLOCK 128
const DT bf16
const EPS 1e-06
const FLAG true
const NONE null
const ONE 1
provenance source sub.kt {KT_SHA}
provenance compiler triton 3.8.0 warps 4 stages 2 line-info off
provenance triton-files-sha256 {FILES}
""")

    def test_install_file_differs_from_record_refused(self):  # negctl: an installed file that is not the wheel's
        self.triton_spec()
        (self.site / 'triton/backends/amd/lib/ld.lld').write_bytes(b'\x7fELF other lld')
        rc, text = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('installed file triton/backends/amd/lib/ld.lld differs from its RECORD row', text)
        self.assertFalse((self.k / 'manifests/kt.manifest').exists())

    def test_install_of_another_wheel_refused(self):  # negctl: a consistent install whose file list is not the pin
        self.triton_spec()
        chains = json.loads((self.k / 'toolchains.json').read_text())
        chains['triton']['3.8.0']['files'] = '1' * 64
        (self.k / 'toolchains.json').write_text(json.dumps(chains))
        rc, text = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn(f'install files {FILES} are not the toolchains.json wheel', text)

    def test_triton_spec_without_version_refused(self):
        self.triton_spec()
        spec = json.loads((self.k / 'specs/kt.json').read_text())
        del spec['triton']
        (self.k / 'specs/kt.json').write_text(json.dumps(spec))
        rc, text = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('spec names no triton version', text)
        self.assertFalse((self.k / 'manifests/kt.manifest').exists())


class LocalIncludes(unittest.TestCase):
    """A header's own `#include "name"` resolves beside that header, as the compiler resolves it, so a source that
    includes a shared header in another directory records that header's includes too (as with
    `rule_pick.cuh`, which includes `coral_greedy.cuh` beside it)."""

    def test_header_of_a_header_in_another_directory_is_recorded(self):
        with tempfile.TemporaryDirectory() as t:
            src_dir, shared = Path(t, 'set/src'), Path(t, 'shared')
            src_dir.mkdir(parents=True)
            shared.mkdir()
            (shared / 'a.cuh').write_text('#include "b.cuh"\n#include <hip/hip_runtime.h>\n')
            (shared / 'b.cuh').write_text('// b\n')
            (src_dir / 'k.hip').write_text('#include "../../shared/a.cuh"\n#include "rne.h"\n')
            (src_dir / 'rne.h').write_text('// beside the source\n')
            self.assertEqual(gfx90a_rebuild.local_includes(src_dir / 'k.hip'),
                             ['../../shared/a.cuh', 'rne.h', '../../shared/b.cuh'])

    def test_a_name_resolved_beside_the_source_only_is_not_a_header_of_the_header(self):  # negctl
        with tempfile.TemporaryDirectory() as t:
            src_dir, shared = Path(t, 'src'), Path(t, 'shared')
            src_dir.mkdir()
            shared.mkdir()
            (shared / 'a.cuh').write_text('#include "b.cuh"\n')
            (src_dir / 'b.cuh').write_text('// a file beside the source, not beside a.cuh\n')
            (src_dir / 'k.hip').write_text('#include "../shared/a.cuh"\n')
            self.assertEqual(gfx90a_rebuild.local_includes(src_dir / 'k.hip'), ['../shared/a.cuh'])


class Planted(unittest.TestCase):
    """The planted kernels that `qualify` refuses are builds of the served kernels' present sources: each spec there says which
    list it is in (`planted`: contract, frame or draw), names by its digest a source file that a served entry is built from too,
    and defines one *_MUT_* macro or states one change of that file (`patch`); its manifest states the same source digest, that constant and
    the digest of a changed text. (That no served spec is
    planted is std/kernels/mi210/tests/no_planted_fault.rs's.)"""

    @staticmethod
    def refusal(spec, served_files):
        if spec.get('planted') not in ('contract', 'frame', 'draw'):
            return 'names no list'
        if spec['file'] not in served_files:
            return f'{spec["file"]}: a source that only planted entries use'
        return None

    def test_a_planted_spec_with_no_list_or_a_source_of_its_own_is_refused(self):
        good = {'planted': 'draw', 'file': 'src/a.hip'}
        self.assertIsNone(self.refusal(good, {'src/a.hip'}))
        self.assertEqual(self.refusal({**good, 'planted': 'x'}, {'src/a.hip'}), 'names no list')
        self.assertIn('only planted entries use', self.refusal({**good, 'file': 'src/a_broken.hip'}, {'src/a.hip'}))

    def test_the_planted_specs_build_the_served_sources(self):
        """`gfx90a-qualify`: the faults that `qualify` refuses."""
        served = gfx90a_rebuild.DEFAULT_KERNELS
        planted = lambda spec: [d for d in spec.get('defines', {}) if '_MUT_' in d] + ([spec['entry'].upper()] if 'patch' in spec else [])  # noqa: E731
        files = {json.loads(sp.read_text()).get('file') for sp in (served / 'specs').glob('*.json')}
        for folder, n in (('gfx90a-qualify', 16),):
            far = gfx90a_rebuild.REPO / 'coral/tests/planted' / folder
            specs = {sp.stem: json.loads(sp.read_text()) for sp in (far / 'specs').glob('*.json')}
            self.assertEqual(sorted(specs), sorted(m.stem for m in (far / 'manifests').glob('*.manifest')))
            self.assertEqual(len(specs), n)
            for e, spec in specs.items():
                self.assertIsNone(self.refusal(spec, files), e)
                src = gfx90a_rebuild.source_of(spec, served)
                self.assertEqual(gfx90a_rebuild.sha(src.read_bytes()), spec['source_sha256'], e)
                lines = (far / 'manifests' / f'{e}.manifest').read_text().splitlines()
                self.assertIn(f'provenance source {spec["file"]} {spec["source_sha256"]}', lines, e)
                self.assertEqual([f'const {d} 1' for d in planted(spec)], [ln for ln in lines if ln.startswith('const ') and '_MUT_' in ln], e)
                self.assertEqual([f'provenance patch {p} {gfx90a_rebuild.sha(t.encode())}' for p, t in gfx90a_rebuild.patched(spec, served).items()],
                                 [ln for ln in lines if ln.startswith('provenance patch ')], e)
                self.assertEqual(len(planted(spec)), 1, e)


class Patched(RebuildFixture):
    """A planted hipcc kernel may state one change of its own source (`patch`): the build reads the changed text with the local headers beside it,
    and the source itself stays. (What a patch may be is cuda_rebuild's test, which reads the same function.)"""

    def spec(self, **more):
        (self.k / 'src/k.hip').write_text('#include "h.h"\nout = a;\n')
        (self.k / 'src/h.h').write_text('// h\n')
        return {'entry': 'k_mut_x', 'planted': 'frame', 'compiler': 'hipcc', 'file': 'src/k.hip',
                'source_sha256': gfx90a_rebuild.sha((self.k / 'src/k.hip').read_bytes()), 'patch': ['src/k.hip', 'out = a', 'out += a'], **more}

    def test_the_build_reads_the_changed_text_with_its_headers(self):
        spec = self.spec()
        with tempfile.TemporaryDirectory() as t:
            src = gfx90a_rebuild.patched_source(spec, self.k, Path(t))
            self.assertEqual((src.name, src.read_text()), ('k.hip', '#include "h.h"\nout += a;\n'))
            self.assertEqual((src.parent / 'h.h').read_text(), '// h\n')
        self.assertIn('out = a;', (self.k / 'src/k.hip').read_text(), 'the source itself stays')
        marks, texts = gfx90a_rebuild.patch_lines(spec, self.k)
        self.assertEqual(marks, ['const K_MUT_X 1'])
        self.assertEqual(texts, ['provenance patch src/k.hip ' + gfx90a_rebuild.sha(b'#include "h.h"\nout += a;\n')])

    def test_the_compiler_gets_the_changed_file(self):
        seen = Path(self.tmp.name) / 'seen'
        hipcc = Path(self.rocm) / 'bin/hipcc'
        hipcc.write_text(hipcc.read_text().replace('while [', f'for a; do case "$a" in *.hip) cat "$a" > {seen};; esac; done\nwhile [', 1))
        far = Path(self.tmp.name) / 'far'
        for d in ('specs', 'manifests'):
            (far / d).mkdir(parents=True)
        (far / 'specs/k_mut_x.json').write_text(json.dumps(self.spec()))
        (far / 'manifests/k_mut_x.manifest').write_text((self.k / 'manifests/k.manifest').read_text())
        rc, text = self.run_tool('--entries', str(far))
        self.assertEqual(rc, 0, text)
        self.assertIn('out += a;', seen.read_text())

    def test_a_patch_among_the_served_or_of_another_compiler_or_file_is_refused(self):  # negctl
        """Every build that would leave the patch out says so and fails: a served folder's, another compiler's."""
        far = Path(self.tmp.name) / 'far'
        for folder in (far, self.k):
            for d in ('specs', 'manifests'):
                (folder / d).mkdir(parents=True, exist_ok=True)
        for folder, spec in ((self.k, self.spec()), (far, self.spec(compiler='triton'))):
            with self.subTest(folder.name, compiler=spec['compiler']):
                (folder / 'specs/k_mut_x.json').write_text(json.dumps(spec))
                (folder / 'manifests/k_mut_x.manifest').write_text((self.k / 'manifests/k.manifest').read_text())
                rc, text = self.run_tool('--entries', str(folder), 'k_mut_x')
                self.assertEqual(rc, 1, text)
                self.assertIn('REFUSED  k_mut_x  a patch is for a planted hipcc kernel outside of the served folder', text)
                self.assertFalse((Path(self.tmp.name) / 'out/k_mut_x.hsaco').exists(), 'nothing is built')
        with tempfile.TemporaryDirectory() as t, self.assertRaisesRegex(ValueError, 'not of its own source'):
            gfx90a_rebuild.patched_source(self.spec(patch=['src/h.h', '// h', '// g']), self.k, Path(t))


class DppPin(unittest.TestCase):
    """Every committed gfx90a entry whose source moves values across lanes with __builtin_amdgcn_mov_dpp (vLLM's
    wvSplitK) names hipcc 7.1 or later in its manifest; controls: the same entry at hipcc 6.4 is refused, naming the
    version, and a source without the builtin may build at 6.4."""

    def test_committed_dpp_entries_are_built_with_hipcc_71(self):
        kernels = gfx90a_rebuild.DEFAULT_KERNELS
        seen = 0
        for sp in sorted((kernels / 'specs').glob('*.json')):
            spec = json.loads(sp.read_text())
            if spec.get('compiler') != 'hipcc':
                continue
            src = gfx90a_rebuild.source_of(spec, kernels).read_text()
            if '__builtin_amdgcn_mov_dpp' not in src:
                continue
            seen += 1
            man = gfx90a_rebuild.manifest_fields((kernels / 'manifests' / f'{sp.stem}.manifest').read_text())
            self.assertEqual(gfx90a_rebuild.dpp_compiler_errors(sp.stem, src, man['compiler']), [], sp.stem)
        self.assertGreaterEqual(seen, 4, 'the pinned wvSplitK builds')

    def test_an_older_hipcc_is_refused_for_dpp_sources_only(self):
        dpp = 'v = __builtin_amdgcn_mov_dpp(v, 0x111, 0xf, 0xf, 1);'
        old = ['hipcc', '6.4.43483-a187df25c', '--genco']
        errs = gfx90a_rebuild.dpp_compiler_errors('planted', dpp, old)
        self.assertEqual(len(errs), 1)
        self.assertIn('6.4.43483-a187df25c', errs[0])
        self.assertEqual(gfx90a_rebuild.dpp_compiler_errors('plain', 'int x;', old), [])
        self.assertEqual(gfx90a_rebuild.dpp_compiler_errors('new', dpp, ['hipcc', '7.1.25424-4179531dcd']), [])


class Options(unittest.TestCase):
    def test_spec_without_waves_per_eu_unchanged(self):
        self.assertEqual(gfx90a_rebuild.backend_options({'num_warps': 4, 'num_stages': 1, 'params': {}}),
                         {'num_warps': 4, 'num_stages': 1})

    def test_waves_per_eu_passed_when_named(self):
        self.assertEqual(gfx90a_rebuild.backend_options({'num_warps': 4, 'num_stages': 1, 'waves_per_eu': 2}),
                         {'num_warps': 4, 'num_stages': 1, 'waves_per_eu': 2})


class HipccChoice(unittest.TestCase):
    """With one --hipcc per ROCm release, each manifest builds with the install whose hipcc reports its version; a
    version no install reports is refused."""
    def test_picks_the_install_by_version(self):
        with tempfile.TemporaryDirectory() as t:
            dirs = []
            for v in ('6.4.43483-a187df25c', '7.1.25424-4179531dcd'):
                h = Path(t) / v / 'bin/hipcc'
                h.parent.mkdir(parents=True)
                h.write_text(f'#!/bin/sh\necho "HIP version: {v}"\n')
                os.chmod(h, 0o755)
                dirs.append(str(Path(t) / v))
            self.assertEqual(gfx90a_rebuild.rocm_for('7.1.25424-4179531dcd', dirs), dirs[1])
            self.assertEqual(gfx90a_rebuild.rocm_for('6.4.43483-a187df25c', dirs), dirs[0])
            with self.assertRaises(ValueError):
                gfx90a_rebuild.rocm_for('6.2.0', dirs)


class BehindMain(RebuildFixture):
    """The behind-main guard: a build refuses when origin/main has a commit touching the entry's source or a local
    header it reads that HEAD lacks (naming it), passes once main is merged or when main only touched other files,
    accepts a main commit HEAD carries as a cherry-pick (by its -x trailer or an equal patch) or whose paths already
    hold main's bytes, refuses an edited pick or other bytes, refuses when main cannot be fetched, and
    `--allow-behind-main` warns in compare mode only."""

    def test_main_ahead_on_the_source_refused(self):  # negctl: a tree that predates a merged kernel fix
        sha = main_ahead(Path(self.tmp.name), 'kernels/src/k.hip', '// fixed on main\n')
        rc, text = self.run_tool()
        self.assertEqual(rc, 1, text)
        self.assertIn(f'kernels/src/k.hip: the tree lacks {sha} (main fixes kernels/src/k.hip)', text)
        self.assertIn('merge main first', text)

    def test_main_ahead_elsewhere_passes(self):
        main_ahead(Path(self.tmp.name), 'README', 'unrelated\n')
        rc, text = self.run_tool()
        self.assertEqual(rc, 0, text)
        self.assertIn('1 match, 0 refused', text)

    def test_main_merged_passes(self):
        root = Path(self.tmp.name)
        main_ahead(root, 'kernels/src/k.hip', '// fixed on main\n')
        git(root, 'fetch', '-q', 'origin', '+refs/heads/main:refs/remotes/origin/main')
        git(root, 'merge', '-q', '--no-edit', 'refs/remotes/origin/main')
        src = self.k / 'src/k.hip'
        self.assertEqual(gfx90a_rebuild.behind_main([src], True, False, {}), [])

    def test_header_changed_on_main_refused(self):  # negctl: a header the source includes, fixed on main
        root = Path(self.tmp.name)
        (self.k / 'src/h.cuh').write_text('// header\n')
        (self.k / 'src/k.hip').write_text('#include "h.cuh"\n')
        sha = main_ahead(root, 'kernels/src/h.cuh', '// header fixed on main\n')
        spec = {'entry': 'k', 'compiler': 'hipcc', 'file': 'src/k.hip'}
        paths = gfx90a_rebuild.entry_paths(spec, self.k)
        self.assertEqual([p.name for p in paths], ['k.hip', 'h.cuh'])
        with self.assertRaisesRegex(ValueError, f'kernels/src/h.cuh: the tree lacks {sha}'):
            gfx90a_rebuild.behind_main(paths, False, False, {})

    def picked(self, how: str) -> tuple:
        """Main fixes the source; HEAD takes it by `how` ('-x': cherry-pick -x; 'plain': cherry-pick without -x;
        'edited': its own different change to the same file). The main commit's short sha and the guard's lines."""
        root = Path(self.tmp.name)
        sha = main_ahead(root, 'kernels/src/k.hip', '// fixed on main\n')
        git(root, 'fetch', '-q', 'origin', '+refs/heads/main:refs/remotes/origin/main')
        (root / 'NOTES').write_text('own work\n')  # HEAD diverges, so a pick is a new commit, not main's own
        git(root, 'add', 'NOTES')
        git(root, 'commit', '-q', '-m', 'own work')
        if how == 'edited':
            (self.k / 'src/k.hip').write_text('// fixed differently\n')
            git(root, 'commit', '-q', '-am', 'own fix')
        else:
            git(root, 'cherry-pick', *(['-x'] if how == '-x' else []), 'refs/remotes/origin/main')
        return sha, gfx90a_rebuild.behind_main([self.k / 'src/k.hip'], True, False, {})

    def test_cherry_pick_with_trailer_accepted(self):
        sha, lines = self.picked('-x')
        self.assertEqual(len(lines), 1, lines)
        self.assertIn(f'main commit {sha} (main fixes kernels/src/k.hip) is in HEAD as cherry-pick', lines[0])
        self.assertIn('(its -x trailer)', lines[0])

    def test_cherry_pick_with_equal_patch_accepted(self):
        sha, lines = self.picked('plain')
        self.assertEqual(len(lines), 1, lines)
        self.assertIn(f'main commit {sha} (main fixes kernels/src/k.hip) is in HEAD as', lines[0])
        self.assertIn('equal patch-id over kernels/src/k.hip', lines[0])

    def test_edited_pick_without_trailer_refused(self):  # negctl: a different patch is not the main commit
        with self.assertRaisesRegex(ValueError, 'kernels/src/k.hip: the tree lacks [0-9a-f]+ \\(main fixes'):
            self.picked('edited')

    def own_commits(self, *texts: str) -> None:
        """HEAD's own commits writing each of `texts` to the source in turn (no cherry-pick, no shared patch)."""
        root = Path(self.tmp.name)
        for i, t in enumerate(texts):
            (self.k / 'src/k.hip').write_text(t)
            git(root, 'commit', '-q', '-am', f'own edit {i}')

    def test_content_equal_by_other_commits_accepted(self):
        sha = main_ahead(Path(self.tmp.name), 'kernels/src/k.hip', '// fixed on main\n')
        self.own_commits('// interim\n', '// fixed on main\n')
        lines = gfx90a_rebuild.behind_main([self.k / 'src/k.hip'], True, False, {})
        path = 'kernels/src/k.hip'
        want = f'NOTE     main commit {sha} (main fixes {path}): {path} content equals origin/main'
        self.assertEqual(lines, [want])

    def test_content_different_by_other_commits_refused(self):  # negctl: same path, other bytes
        sha = main_ahead(Path(self.tmp.name), 'kernels/src/k.hip', '// fixed on main\n')
        self.own_commits('// interim\n', '// fixed differently\n')
        with self.assertRaisesRegex(ValueError, f'kernels/src/k.hip: the tree lacks {sha} \\(main fixes'):
            gfx90a_rebuild.behind_main([self.k / 'src/k.hip'], True, False, {})

    def test_two_path_commit_needs_both_paths(self):  # negctl: one path current, the other not
        root = Path(self.tmp.name)
        (self.k / 'src/h.cuh').write_text('// header\n')
        git_checkout(root)
        origin = root / '.fixture-origin'
        subprocess.run(['git', 'clone', '-q', str(root), str(origin)], check=True, capture_output=True)
        (origin / 'kernels/src/k.hip').write_text('// fixed on main\n')
        (origin / 'kernels/src/h.cuh').write_text('// header fixed\n')
        git(origin, 'commit', '-q', '-am', 'main fixes both')
        git(root, 'remote', 'set-url', 'origin', str(origin))
        sha = git(origin, 'rev-parse', '--short', 'HEAD').strip()
        (self.k / 'src/h.cuh').write_text('// header fixed\n')
        git(root, 'commit', '-q', '-am', 'own header edit')
        paths = [self.k / 'src/k.hip', self.k / 'src/h.cuh']
        with self.assertRaises(ValueError) as e:
            gfx90a_rebuild.behind_main(paths, True, False, {})
        self.assertIn(f'kernels/src/k.hip: the tree lacks {sha} (main fixes both)', str(e.exception))
        self.assertNotIn('kernels/src/h.cuh: the tree lacks', str(e.exception))

    def test_fetch_failure_refused(self):  # negctl: never compare against a stale origin/main
        root = Path(self.tmp.name)
        git_checkout(root)
        git(root, 'remote', 'set-url', 'origin', str(root / 'no-such-remote'))
        rc, text = self.run_tool()
        self.assertEqual(rc, 1, text)
        self.assertIn('cannot fetch origin main', text)

    def test_not_a_checkout_refused(self):  # negctl: no repository to check against
        with self.assertRaisesRegex(ValueError, 'is not in a git checkout'):
            gfx90a_rebuild.behind_main([self.k / 'src/k.hip'], False, False, {})

    def test_allow_behind_main_warns_in_compare_mode(self):
        sha = main_ahead(Path(self.tmp.name), 'kernels/src/k.hip', '// fixed on main\n')
        rc, text = self.run_tool('--allow-behind-main')
        self.assertEqual(rc, 0, text)
        self.assertIn(f'WARNING  --allow-behind-main (compare only): kernels/src/k.hip: the tree lacks {sha}', text)
        self.assertIn('1 match, 0 refused', text)

    def test_allow_behind_main_refused_with_write(self):  # negctl: --write never builds from a tree behind main
        rc, text = self.run_tool('--write', '--allow-behind-main')
        self.assertEqual(rc, 2, text)
        self.assertIn('--allow-behind-main is for compare mode only', text)


class BehindMainNoFetch(RebuildFixture):
    """The guard where `git fetch` cannot run (the build pool mounts the checkout's .git read-only): a main sha given
    by `--main-sha` or `CORAL_MAIN_SHA` is compared against without a fetch (passing when the tree has main's commits
    for its sources, refusing when it lacks one, refusing a sha that names no commit); with no sha the build refuses,
    and `--allow-behind-main` compares against the local origin/main with a warning, or skips with a warning when
    there is none."""

    def ro_behind(self, rel: str) -> tuple:
        """Main has one commit touching `rel` that HEAD lacks; fetched (as the pool does), then .git made read-only.
        That commit's short and full sha."""
        root = Path(self.tmp.name)
        short = main_ahead(root, rel, '// fixed on main\n')
        full = fetch_main_sha(root)
        read_only_git(self, root)
        return short, full

    def test_main_sha_not_behind_passes(self):
        _, full = self.ro_behind('README')
        rc, text = self.run_tool('--main-sha', full)
        self.assertEqual(rc, 0, text)
        self.assertIn(f'NOTE     main is {full[:12]} (--main-sha or CORAL_MAIN_SHA, not fetched)', text)
        self.assertIn('1 match, 0 refused', text)
        self.assertNotIn('cannot fetch', text)

    def test_main_sha_behind_refused(self):  # negctl: a given main still refuses a tree that lacks its fix
        short, full = self.ro_behind('kernels/src/k.hip')
        rc, text = self.run_tool('--main-sha', full)
        self.assertEqual(rc, 1, text)
        self.assertIn(f'kernels/src/k.hip: the tree lacks {short} (main fixes kernels/src/k.hip)', text)

    def test_env_main_sha_behind_refused(self):  # negctl: CORAL_MAIN_SHA is read as --main-sha is
        short, full = self.ro_behind('kernels/src/k.hip')
        with mock.patch.dict(os.environ, {'CORAL_MAIN_SHA': full}):
            rc, text = self.run_tool()
        self.assertEqual(rc, 1, text)
        self.assertIn(f'kernels/src/k.hip: the tree lacks {short}', text)

    def test_env_main_sha_not_behind_passes(self):
        _, full = self.ro_behind('README')
        with mock.patch.dict(os.environ, {'CORAL_MAIN_SHA': full}):
            rc, text = self.run_tool()
        self.assertEqual(rc, 0, text)
        self.assertIn('1 match, 0 refused', text)

    def test_unknown_main_sha_refused(self):  # negctl: a sha this checkout lacks is no main to check against
        self.ro_behind('README')
        rc, text = self.run_tool('--main-sha', 'f' * 40, '--allow-behind-main')
        self.assertEqual(rc, 1, text)
        self.assertIn('is not a commit in this checkout', text)

    def test_read_only_without_sha_refused(self):  # negctl: fail closed when main cannot be fetched or given
        self.ro_behind('README')
        rc, text = self.run_tool()
        self.assertEqual(rc, 1, text)
        self.assertIn('cannot fetch origin main', text)
        self.assertIn('--main-sha or CORAL_MAIN_SHA', text)

    def test_read_only_allow_uses_local_main_with_warning(self):
        short, full = self.ro_behind('kernels/src/k.hip')
        rc, text = self.run_tool('--allow-behind-main')
        self.assertEqual(rc, 0, text)
        self.assertIn(f'checking against the local origin/main {full[:12]} as it stands, which may be stale', text)
        self.assertIn(f'WARNING  --allow-behind-main (compare only): kernels/src/k.hip: the tree lacks {short}', text)
        self.assertIn('1 match, 0 refused', text)

    def test_read_only_allow_without_local_main_skips_with_warning(self):
        root = Path(self.tmp.name)
        main_ahead(root, 'kernels/src/k.hip', '// fixed on main\n')  # never fetched: no local origin/main
        read_only_git(self, root)
        rc, text = self.run_tool('--allow-behind-main')
        self.assertEqual(rc, 0, text)
        self.assertIn('no local origin/main either: the behind-main check is skipped', text)
        self.assertIn('1 match, 0 refused', text)


if __name__ == '__main__':
    unittest.main()
