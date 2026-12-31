"""Controls for cuda_rebuild.py with a stand-in docker (a script that reports the pinned nvcc release and writes fixed
bytes as the cubin): a matching object passes; a planted byte flip, a wrong pinned digest, a changed source, an
edited manifest line and a non-CUDA target are refused; Triton argument and constant lines match the gfx90a manifest
form; a wheel's file pin equals its installs' (pip's additions not counted), and an edited installed file is refused."""
# bar-reads: coral/std/kernels coral/tests/planted/sm90-qualify
import hashlib
import io
import json
import os
import stat
import tempfile
import sys
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cuda_rebuild  # noqa: E402
import family as family_mod  # noqa: E402

# Stand-in objects: the `abi` line reader is stubbed (see test_gfx90a_rebuild; family.abi_lines is tested in test_family).
cuda_rebuild.abi_lines = lambda binary, symbol, what='': []
from test_gfx90a_rebuild import fetch_main_sha, git_checkout, main_ahead, read_only_git  # noqa: E402

CUBIN = b'\x7fELF stand-in cubin bytes k k2'  # holds the symbols `k` and `k2` the tests' specs name, as a cubin's string table does
RELEASE = 'Cuda compilation tools, release 13.1, V13.1.80'
DOCKER = r"""#!/bin/sh
# stand-in docker: args ... IMAGE ARGS. --version prints the release; --dryrun prints nvcc-like steps (a variable line,
# a device-compiler step that generates its module id, an assembler step writing -o) on stderr; `-e SCRIPT` runs the
# script's assembler step: it writes the fixed cubin bytes to /o/NAME only when the device-compiler step reads the
# module id from /m/module_id (as nvcc does when told), else bytes carrying a pid, as nvcc's generated id does. `-E`
# copies the source to the -o file (the test sources use no macro, so that is their preprocessed text). A link in DIR
# whose target the container does not hold is a missing file, as for nvcc. A changed file that lies over one of the tree goes to /o/over.text,
# its place to /o/over.at.
m=""; o=""; out=""; prev=""
for a in "$@"; do
  [ "$prev" = "-v" ] && case "$a" in *:/m:ro) m=${a%:/m:ro};; *:/o) o=${a%:/o};; */patched*:/p/*) over=$a;; esac
  [ "$prev" = "-o" ] && out=$a
  prev=$a
done
for a in "$@"; do last=$a; done
[ -z "${over:-}" ] || { cp "${over%%:*}" "$o/over.text"; echo "${over#*:}" > "$o/over.at"; }
case " $* " in
  *" --dryrun "*|*" -E "*) p=""; w=""; prev=""
     for a in "$@"; do
       [ "$prev" = "-v" ] && case "$a" in *:/p:ro) p=${a%:/p:ro};; esac
       [ "$prev" = "-w" ] && w=${a#/p}
       prev=$a
     done
     f=$(realpath -m "$p$w/$last"); p=$(realpath -m "$p")
     case "$f" in "$p"/*) [ -f "$f" ] && ok=1;; esac
     for l in $(find "$p$w" -type l); do
       case "$(realpath -m "$l")" in "$p"/*) ;; *) last=$l; ok="";; esac
     done
     [ -n "${ok:-}" ] || { echo "cc1plus: fatal error: $last: No such file or directory" >&2; exit 1; };;
esac
case " $* " in
  *" --version "*) echo "nvcc: NVIDIA (R) Cuda compiler driver"; echo "RELEASE"; echo "Build x";;
  *" cuobjdump "*) cat "$(dirname "$0")/machine.sass" 2>/dev/null; exit 0;;
  *" -E "*) cp "$f" "$o/$(basename "$out")";;
  *" --dryrun "*)
     echo '#$ _SPACE_= ' >&2
     echo '#$ "$CICC_PATH/cicc" --gen_module_id_file --module_id_file_name "/tmp/tmpxft_1-4_k.module_id" -o "/tmp/k.ptx"' >&2
     echo "#\$ ptxas -arch=sm_90 -m64 \"/tmp/k.ptx\" -o \"$out\"" >&2;;
  *) out=$(sed -n 's/^ptxas .* -o "\(.*\)"$/\1/p' "$m/steps.sh")
     extra=" pid $$"
     grep -q 'cicc" --module_id_file_name "/m/module_id"' "$m/steps.sh" && [ -s "$m/module_id" ] && extra=""
     printf '\177ELF stand-in cubin bytes k k2%s' "$extra" > "$o/$(basename "$out")";;
esac
""".replace('RELEASE', RELEASE)


# An image source of two kernels, the second through a typedef and with launch bounds.
IMAGE_SRC = ('typedef long long i64;\nextern "C" __global__ void k(int* p) {}\n'
             'extern "C" __global__ void __launch_bounds__(1024) k2(const float* __restrict__ x, i64 n, float s) {}\n')
IMAGE_BODY = 'kernel k 256 0\nparam p ptr 4\nkernel k2 1024 0\nparam x ptr 4\nparam n i64 1\nparam s f32 1\n'


class NvccFixture(unittest.TestCase):
    """One nvcc entry with a stand-in docker, built from a git checkout of the fixture tree."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.k = root / 'kernels' / 'sm90'
        (self.k / 'specs').mkdir(parents=True)
        (self.k / 'manifests').mkdir()
        (self.k / 'include' / 'hip').mkdir(parents=True)
        (self.k / 'include' / 'hip' / 'hip_runtime.h').write_text('#include <cuda_runtime.h>\n')
        src = root / 'kernels' / 'gfx90a' / 'src'
        src.mkdir(parents=True)
        (src / 'k.hip').write_text('extern "C" __global__ void k(int* p) {}\n')
        self.docker = root / 'docker'
        self.docker.write_text(DOCKER)
        self.docker.chmod(self.docker.stat().st_mode | stat.S_IEXEC)
        (self.k / 'toolchains.json').write_text(json.dumps({'triton': {}, 'nvcc': {
            'version': '13.1.80', 'release': RELEASE, 'image': 'nvidia/cuda@sha256:00'}}))
        self.spec = {'entry': 'k_i32', 'compiler': 'nvcc', 'file': '../gfx90a/src/k.hip',
                     'source_sha256': hashlib.sha256((src / 'k.hip').read_bytes()).hexdigest(), 'kernel': 'k',
                     'target': 'cuda:90:32', 'block': 64, 'includes': ['include'], 'defines': {'N': 4},
                     'params': [['p', 'ptr', 4]]}
        self.write_spec()
        self.out = root / 'out'

    def tearDown(self):
        self.tmp.cleanup()

    def write_spec(self):
        (self.k / 'specs' / 'k_i32.json').write_text(json.dumps(self.spec))

    def shared_header(self):
        """The shim stands once in vendor/, two folders above DIR, and DIR holds a link to it."""
        shim = self.k / 'include' / 'hip' / 'hip_runtime.h'
        once = Path(self.tmp.name) / 'vendor' / 'hip_runtime.h'
        once.parent.mkdir()
        shim.rename(once)
        shim.symlink_to('../../../../vendor/hip_runtime.h')

    def run_tool(self, *extra):
        git_checkout(Path(self.tmp.name))
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cuda_rebuild.main([str(self.out), '--kernels', str(self.k), '--docker', str(self.docker), *extra])
        return rc, buf.getvalue()


class NvccRebuild(NvccFixture):
    def test_a_first_struct_table_is_not_written_for_one_entry_alone(self):  # the probe runs for the whole directory only
        self.spec.update(params=[['p', 'ptr', 4], ['s', 'b16', 1]], index64={}, multiple={'typo': [4, '../gfx90a/src/k.hip:1']})
        self.write_spec()
        (self.k / 'probe').mkdir()
        (self.k / 'probe' / 'probe.json').write_text('{"spec": "k_i32"}')
        rc, out = self.run_tool('--write', 'k_i32')
        self.assertEqual((rc, list((self.k / 'manifests').iterdir())), (1, []), out)
        self.assertIn('its struct has no table yet: write the whole directory', out)

    def test_write_then_match(self):
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 0, out)
        man = (self.k / 'manifests' / 'k_i32.manifest').read_text()
        self.assertIn(f'code-sha256 {hashlib.sha256(CUBIN).hexdigest()}', man)
        self.assertIn('target cuda:sm_90:32', man)
        self.assertIn('const N 4', man)
        self.assertIn('provenance compiler nvcc 13.1.80 -x cu -cubin -arch=sm_90 -O3 -Iinclude -DN=4', man)
        rc, out = self.run_tool()
        self.assertEqual(rc, 0, out)
        self.assertIn('1 match, 0 refused', out)

    def test_source_outside_kernels_parent_builds(self):  # own HIP sources under the MI210 kernels build
        other = Path(self.tmp.name) / 'mi210' / 'src'
        other.mkdir(parents=True)
        (other / 'k2.hip').write_text('extern "C" __global__ void k(int* p) {}\n')
        self.spec['file'] = '../../mi210/src/k2.hip'
        self.spec['source_sha256'] = hashlib.sha256((other / 'k2.hip').read_bytes()).hexdigest()
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 0, out)
        rc, out = self.run_tool()
        self.assertIn('1 match, 0 refused', out)

    def test_entries_of_another_folder_are_built_from_these_sources(self):
        far = Path(self.tmp.name) / 'planted'
        (far / 'specs').mkdir(parents=True)
        (far / 'specs' / 'k_i32_mut_x.json').write_text(json.dumps({**self.spec, 'entry': 'k_i32_mut_x', 'defines': {'K_MUT_X': 1}}))
        rc, out = self.run_tool('--entries', str(far), '--write')
        self.assertEqual(rc, 0, out)
        self.assertIn('const K_MUT_X 1', (far / 'manifests' / 'k_i32_mut_x.manifest').read_text())
        self.assertEqual(list((self.k / 'manifests').iterdir()), [], 'the served folder is not looked at')
        rc, out = self.run_tool('--entries', str(far))
        self.assertIn('1 match, 0 refused', out)
        rc, out = self.run_tool('--entries', str(far), '--plant', 'k_i32_mut_x')
        self.assertEqual(rc, 1, out)

    def patch_of(self, patch, **more):
        """The run that writes a planted entry with `patch`, and its folder."""
        far = Path(self.tmp.name) / 'planted'
        (far / 'specs').mkdir(parents=True, exist_ok=True)
        spec = {**self.spec, 'entry': 'k_i32_mut_x', 'planted': 'contract', 'patch': patch, **more}
        (far / 'specs' / 'k_i32_mut_x.json').write_text(json.dumps(spec))
        return (*self.run_tool('--entries', str(far), '--write'), far)

    def test_a_planted_kernel_is_built_from_the_source_with_its_one_change(self):
        rc, out, far = self.patch_of(['../gfx90a/src/k.hip', 'int* p', 'int* q'])
        self.assertEqual(rc, 0, out)
        text = 'extern "C" __global__ void k(int* q) {}\n'
        self.assertEqual((self.out / 'over.text').read_text(), text)
        self.assertEqual((self.out / 'over.at').read_text(), '/p/gfx90a/src/k.hip:ro\n')
        manifest = (far / 'manifests' / 'k_i32_mut_x.manifest').read_text()
        self.assertIn('\nconst K_I32_MUT_X 1\nconst N 4\n', manifest)
        self.assertIn(f'\nprovenance patch ../gfx90a/src/k.hip {hashlib.sha256(text.encode()).hexdigest()}\n', manifest)
        self.assertIn('int* p', (self.k / '../gfx90a/src/k.hip').read_text(), 'the source itself stays')

    def test_a_patch_is_one_change_of_a_planted_kernel(self):  # negctl: words not there, twice there, no change, a served entry
        for patch, more, why in ((['../gfx90a/src/k.hip', 'int* z', 'q'], {}, 'stands 0 times'), (['../gfx90a/src/k.hip', ' ', 'q'], {}, 'stands 6 times'), (['../gfx90a/src/k.hip', 'int* p', 'int* p'], {}, 'nothing changes'),
                                 (['../gfx90a/src/k.hip', 'int* p', 'q'], {'entry': 'k_i32'}, 'only a planted kernel'),
                                 (['../gfx90a/src/k.hip', 'int* p', 'q'], {'planted': None}, 'only a planted kernel')):
            with self.subTest(patch, **more), self.assertRaisesRegex(ValueError, why):
                spec = {k: v for k, v in {**self.spec, 'entry': 'k_i32_mut_x', 'planted': 'contract', 'patch': patch, **more}.items() if v is not None}
                cuda_rebuild.patched(spec, self.k)

    def test_no_served_folder_builds_or_keeps_a_patch(self):  # negctl: a planted entry with a patch among the served specs, and compilers that would leave it out
        self.run_tool('--write')
        spec = {**self.spec, 'entry': 'k_i32_mut_x', 'planted': 'contract', 'patch': ['../gfx90a/src/k.hip', 'int* p', 'int* q']}
        (self.k / 'specs' / 'k_i32_mut_x.json').write_text(json.dumps(spec))
        for more in ((), ('--entries', str(self.k))):
            rc, out = self.run_tool('--write', *more)
            self.assertEqual(rc, 1, out)
            self.assertIn('REFUSED  k_i32_mut_x  k_i32_mut_x: a patch is for a planted', out)
            self.assertFalse((self.k / 'manifests' / 'k_i32_mut_x.manifest').exists())
        (self.k / 'manifests' / 'k_i32_mut_x.manifest').write_text((self.k / 'manifests' / 'k_i32.manifest').read_text())
        self.assertIn('a patch is for a planted', '\n'.join(cuda_rebuild.check_derivable(self.k)))
        for other in ({'compiler': 'cutedsl'}, {'image': 'x'}):
            with self.assertRaisesRegex(ValueError, 'a patch is for a planted'):
                cuda_rebuild.refuse_patch({**spec, **other}, False)
        cuda_rebuild.refuse_patch(spec, False)

    def test_a_shared_header_behind_a_link_builds(self):
        rc, out = self.run_tool('--write')
        man = self.k / 'manifests' / 'k_i32.manifest'
        before = man.read_text()
        self.shared_header()
        rc, out = self.run_tool()
        self.assertEqual((rc, man.read_text()), (0, before), out)

    def test_a_shared_header_outside_the_mount_is_refused(self):  # negctl: a mount of DIR's parent alone
        self.shared_header()
        real = cuda_rebuild.mounted
        cuda_rebuild.mounted = lambda kernels, *read: kernels.resolve().parent
        try:
            rc, out = self.run_tool('--write')
        finally:
            cuda_rebuild.mounted = real
        self.assertNotEqual(rc, 0, out)
        self.assertIn('No such file', out)

    def test_source_outside_unmounted_refused(self):  # negctl: with only DIR's parent mounted, nvcc sees no source
        other = Path(self.tmp.name) / 'mi210' / 'src'
        other.mkdir(parents=True)
        (other / 'k2.hip').write_text('extern "C" __global__ void k(int* p) {}\n')
        self.spec['file'] = '../../mi210/src/k2.hip'
        self.spec['source_sha256'] = hashlib.sha256((other / 'k2.hip').read_bytes()).hexdigest()
        self.write_spec()
        real = cuda_rebuild.os.path.commonpath
        cuda_rebuild.os.path.commonpath = lambda paths: str(paths[0])
        try:
            rc, out = self.run_tool('--write')
        finally:
            cuda_rebuild.os.path.commonpath = real
        self.assertNotEqual(rc, 0, out)
        self.assertIn('No such file', out)

    def test_entries_of_one_object_compile_once(self):
        # Two symbols of one object (same source, flags, includes, image, module id): one nvcc build, both manifests
        # name its digest, and a changed define is a second object.
        second = dict(self.spec, entry='k2_i32', kernel='k2')
        (self.k / 'specs' / 'k2_i32.json').write_text(json.dumps(second))
        calls = []
        real = cuda_rebuild.build_nvcc
        cuda_rebuild.build_nvcc = lambda *a, **kw: (calls.append(a[0]['entry']), real(*a, **kw))[1]
        try:
            rc, out = self.run_tool('--write')
            self.assertEqual(rc, 0, out)
            self.assertEqual(calls, ['k2_i32'], 'one compile for both entries')
            self.assertIn('2 match, 0 refused (1 object(s) compiled)', out)
            digest = f'code-sha256 {hashlib.sha256(CUBIN).hexdigest()}'
            for e in ('k_i32', 'k2_i32'):
                self.assertIn(digest, (self.k / 'manifests' / f'{e}.manifest').read_text())
            third = dict(self.spec, entry='k3_i32', defines={'N': 8})
            (self.k / 'specs' / 'k3_i32.json').write_text(json.dumps(third))
            calls.clear()
            rc, out = self.run_tool('--write')
            self.assertEqual(rc, 0, out)
            self.assertEqual(len(calls), 2, 'a different define is another object')
            rc, out = self.run_tool('--plant', 'k_i32')
            self.assertNotEqual(rc, 0, 'a planted byte in one entry of a shared object is still refused')
            self.assertIn('REFUSED  k_i32', out)
            self.assertIn('OK       k2_i32', out)
        finally:
            cuda_rebuild.build_nvcc = real

    def test_an_entry_the_object_reader_refuses_is_refused_by_name(self):
        # One entry whose object the reader refuses (FamilyError: an unknown ABI, a missing symbol record) is refused
        # by name; the other entries still build and are reported (the run does not abort on the first one).
        second = dict(self.spec, entry='k2_i32', kernel='k2')
        (self.k / 'specs' / 'k2_i32.json').write_text(json.dumps(second))
        real = cuda_rebuild.abi_lines

        def abi(binary, symbol, what=''):
            if what == 'k_i32':
                raise family_mod.FamilyError(f'{what}: CUDA ELF ABI 0x99/7, not one of 0x41/8, 0x33/7')
            return []
        cuda_rebuild.abi_lines = abi
        try:
            rc, out = self.run_tool('--write')
        finally:
            cuda_rebuild.abi_lines = real
        self.assertEqual(rc, 1, out)
        self.assertIn('REFUSED  k_i32', out)
        self.assertIn('CUDA ELF ABI 0x99/7', out)
        self.assertIn('OK       k2_i32', out)
        self.assertIn('1 match, 1 refused', out)

    def test_source_mtime_not_in_object(self):  # a fresh checkout's mtime must not change the bytes
        self.run_tool('--write')
        os.utime(self.k.parent / 'gfx90a' / 'src' / 'k.hip')
        rc, out = self.run_tool()
        self.assertEqual(rc, 0, out)
        self.assertIn('1 match, 0 refused', out)

    def test_module_id_from_source(self):  # the id names the source's digest, not its path, mtime or a pid
        src = self.k.parent / 'gfx90a' / 'src' / 'k.hip'
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        self.assertEqual(cuda_rebuild.module_id(self.spec, self.k), f'_{digest[:8]}_5_k_hip')
        self.run_tool('--write')
        man = (self.k / 'manifests' / 'k_i32.manifest').read_text()
        self.assertIn(f'module-id _{digest[:8]}_5_k_hip', man)

    def test_dryrun_without_generated_id_refused(self):  # negctl: an nvcc whose steps we cannot pin
        with self.assertRaises(ValueError):
            cuda_rebuild.nvcc_script('#$ ptxas -o "/o/k.cubin"\n', '/m/module_id')

    def test_planted_flip_refused(self):  # negctl: a changed object byte is a mismatch
        self.run_tool('--write')
        rc, out = self.run_tool('--plant', 'k_i32')
        self.assertEqual(rc, 1)
        self.assertIn('is not the pinned', out)

    def test_wrong_pin_refused(self):  # negctl: a manifest whose digest is not the build's
        self.run_tool('--write')
        m = self.k / 'manifests' / 'k_i32.manifest'
        m.write_text(m.read_text().replace(hashlib.sha256(CUBIN).hexdigest(), '0' * 64))
        rc, out = self.run_tool()
        self.assertEqual(rc, 1)
        self.assertIn('is not the pinned', out)

    def test_edited_manifest_line_refused(self):  # negctl: block edited by hand
        self.run_tool('--write')
        m = self.k / 'manifests' / 'k_i32.manifest'
        m.write_text(m.read_text().replace('block 64', 'block 128'))
        rc, out = self.run_tool()
        self.assertEqual(rc, 1)
        self.assertIn('manifest text differs', out)

    def image_setup(self):
        """An image spec over the same source (a model's own kernel file), its kernel lines in a file."""
        src = Path(self.tmp.name) / 'kernels' / 'gfx90a' / 'src' / 'k.hip'
        src.write_text(IMAGE_SRC)
        (self.k / 'specs' / 'k_i32.json').unlink()
        (self.k / 'specs' / 'model.json').write_text(json.dumps({
            'image': 'model', 'compiler': 'nvcc', 'file': '../gfx90a/src/k.hip', 'target': 'cuda:90:32',
            'source_sha256': hashlib.sha256(src.read_bytes()).hexdigest()}))
        rows = Path(self.tmp.name) / 'model.kernels'
        rows.write_text('kernel k 256 0\nkernel k2 1024 0\n')
        return rows

    def test_image_write_then_match(self):
        rows = self.image_setup()
        rc, out = self.run_tool('--image-kernels', f'model={rows}', '--write')
        self.assertEqual(rc, 0, out)
        man = (self.k / 'manifests' / 'model.manifest').read_text()
        digest = hashlib.sha256(CUBIN).hexdigest()
        self.assertTrue(man.startswith(f'coral-code-object 1\nentry model\ntarget cuda:sm_90:32\ncode-sha256 {digest}\n'))
        self.assertEqual(man.count('code-sha256'), 1, 'the image digest is written once')
        self.assertTrue(man.endswith(IMAGE_BODY), man)
        self.assertNotIn('symbol ', man)
        rc, out = self.run_tool('--image-kernels', f'model={rows}')
        self.assertEqual(rc, 0, out)
        self.assertIn('1 match, 0 refused', out)

    def test_image_needs_its_kernel_list(self):  # negctl: no --image-kernels for an image spec
        self.image_setup()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('needs --image-kernels model=FILE', out)

    def test_image_edited_kernel_line_refused(self):  # negctl: the committed kernel lines are not the program table's
        rows = self.image_setup()
        self.run_tool('--image-kernels', f'model={rows}', '--write')
        rows.write_text('kernel k 256 0\n')
        rc, out = self.run_tool('--image-kernels', f'model={rows}')
        self.assertEqual(rc, 1)
        self.assertIn("the committed manifest is not this build's text", out)

    def test_image_planted_flip_refused(self):  # negctl: a changed object byte is a mismatch
        rows = self.image_setup()
        self.run_tool('--image-kernels', f'model={rows}', '--write')
        rc, out = self.run_tool('--image-kernels', f'model={rows}', '--plant', 'model')
        self.assertEqual(rc, 1)
        self.assertIn("the committed manifest is not this build's text", out)

    def test_image_empty_kernel_list_refused(self):  # negctl: an image with no kernel line
        rows = self.image_setup()
        rows.write_text('\n')
        rc, out = self.run_tool('--image-kernels', f'model={rows}', '--write')
        self.assertEqual(rc, 1)
        self.assertIn('one or more `kernel ...` lines', out)

    def test_image_kernel_without_signature_refused(self):  # negctl: a kernel line the source defines no kernel for
        rows = self.image_setup()
        rows.write_text('kernel k 256 0\nkernel k3 64 0\n')
        rc, out = self.run_tool('--image-kernels', f'model={rows}', '--write')
        self.assertEqual(rc, 1)
        self.assertIn('kernel k3: 0 extern "C" kernel definitions', out)

    def test_image_edited_param_line_refused(self):  # negctl: a committed param list the source does not have
        rows = self.image_setup()
        self.run_tool('--image-kernels', f'model={rows}', '--write')
        m = self.k / 'manifests' / 'model.manifest'
        m.write_text(m.read_text().replace('param n i64 1', 'param n i32 1'))
        rc, out = self.run_tool('--image-kernels', f'model={rows}')
        self.assertEqual(rc, 1)
        self.assertIn("the committed manifest is not this build's text", out)

    def header_setup(self):
        """The image source reads a local header, which reads another."""
        rows = self.image_setup()
        src = Path(self.tmp.name) / 'kernels' / 'gfx90a' / 'src'
        (src / 'pick.cuh').write_text('#include "inner.cuh"\n')
        (src / 'inner.cuh').write_text('// inner\n')
        (src / 'k.hip').write_text('#include "pick.cuh"\n' + IMAGE_SRC)
        spec = json.loads((self.k / 'specs' / 'model.json').read_text())
        spec['source_sha256'] = hashlib.sha256((src / 'k.hip').read_bytes()).hexdigest()
        return rows, src, spec

    def test_image_headers_recorded(self):
        rows, src, spec = self.header_setup()
        h = {n: hashlib.sha256((src / n).read_bytes()).hexdigest() for n in ('inner.cuh', 'pick.cuh')}
        self.assertEqual(cuda_rebuild.local_headers(src / 'k.hip'), h)
        spec['headers'] = h
        (self.k / 'specs' / 'model.json').write_text(json.dumps(spec))
        rc, out = self.run_tool('--image-kernels', f'model={rows}', '--write')
        self.assertEqual(rc, 0, out)
        man = (self.k / 'manifests' / 'model.manifest').read_text()
        self.assertIn(f'provenance header inner.cuh {h["inner.cuh"]}\nprovenance header pick.cuh {h["pick.cuh"]}\n', man)

    def test_image_unlisted_header_refused(self):  # negctl: the source reads a header the spec does not pin
        rows, _, spec = self.header_setup()
        (self.k / 'specs' / 'model.json').write_text(json.dumps(spec))
        rc, out = self.run_tool('--image-kernels', f'model={rows}', '--write')
        self.assertEqual(rc, 1)
        self.assertIn('reads local headers', out)

    def test_image_edited_header_refused(self):  # negctl: a header edited after the spec pinned it
        rows, src, spec = self.header_setup()
        spec['headers'] = cuda_rebuild.local_headers(src / 'k.hip')
        (self.k / 'specs' / 'model.json').write_text(json.dumps(spec))
        (src / 'inner.cuh').write_text('// edited\n')
        rc, out = self.run_tool('--image-kernels', f'model={rows}', '--write')
        self.assertEqual(rc, 1)
        self.assertIn('reads local headers', out)

    def test_changed_source_refused(self):  # negctl: source no longer the spec's digest
        self.spec['source_sha256'] = '1' * 64
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn("digest is not the spec's", out)

    def test_contraction_off_needs_fmad_false(self):  # negctl: nvcc ignores the clang pragma
        src = self.k.parent / 'gfx90a' / 'src' / 'k.hip'
        src.write_text('#pragma clang fp contract(off)\n' + src.read_text())
        self.spec['source_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('--fmad=false', out)
        self.spec['flags'] = ['--fmad=false']
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 0, out)
        man = (self.k / 'manifests' / 'k_i32.manifest').read_text()
        self.assertIn('-O3 --fmad=false -Iinclude -DN=4', man)

    def test_hip_target_refused(self):  # negctl: a gfx90a target in a CUDA spec
        self.spec['target'] = 'hip:gfx90a:64'
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('is not cuda:<capability>[a]:32', out)

    def test_arch_specific_target(self):  # sm_90a: wgmma kernels (FlashAttention-3) build for the `a` feature set
        self.spec['target'] = 'cuda:90a:32'
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 0, out)
        man = (self.k / 'manifests' / 'k_i32.manifest').read_text()
        self.assertIn('target cuda:sm_90a:32', man)
        self.assertIn('-arch=sm_90a -O3', man)
        with self.assertRaises(ValueError):  # negctl: Triton takes no arch-specific target
            cuda_rebuild.capability('cuda:90a:32')

    def test_a_sum_of_fp8_products_leaves_the_multiplier_behind_each_block(self):
        self.spec['target'] = 'cuda:90a:32'
        self.write_spec()
        product = 'QGMMA.64x128x32.F32.E4M3.E4M3 R24, gdesc[UR8], {} ;\n'
        block = product.format('RZ, !UPT') + 3 * product.format('R24')
        machine = Path(self.tmp.name) / 'machine.sass'
        machine.write_text('Function : k\n' + 2 * block)
        self.assertEqual(self.run_tool('--write')[0], 0)
        # Planted: the sum goes on over a second block, so no manifest is written and no object kept.
        machine.write_text('Function : k\n' + block + 4 * product.format('R24'))
        (self.k / 'manifests' / 'k_i32.manifest').unlink()
        rc, out = self.run_tool('--write')
        self.assertEqual((rc, list((self.k / 'manifests').iterdir()), (self.out / 'k_i32.cubin').exists()), (1, [], False), out)
        self.assertIn('k: 7 FP8 multiply-adds go on for 1 that begin at 0', out)
        # An object whose target does not say `a` is asked as well: Triton's have the instruction.
        self.spec['target'] = 'cuda:90:32'
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1, out)
        self.assertIn('go on for 1 that begin at 0', out)

    def test_vendored_tree(self):  # a vendored include tree: one digest line; any edited header is a mismatch
        tree = self.k / 'src' / 'up' / 'include'
        (tree / 'sub').mkdir(parents=True)
        (tree / 'a.hpp').write_text('// a\n')
        (tree / 'sub' / 'b.inl').write_text('// b\n')
        self.spec['trees'] = ['src/up/include']
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 0, out)
        man = (self.k / 'manifests' / 'k_i32.manifest').read_text()
        self.assertIn(f'provenance tree src/up/include {cuda_rebuild.tree_digest(tree)}', man)
        self.assertIn('-Iinclude -Isrc/up/include -DN=4', man)
        (tree / 'sub' / 'b.inl').write_text('// b, edited\n')  # negctl: an edited vendored header
        rc, out = self.run_tool()
        self.assertEqual(rc, 1)
        self.assertIn('manifest text differs', out)
        with self.assertRaises(ValueError):  # negctl: an empty tree names nothing
            cuda_rebuild.tree_digest(self.k / 'include' / 'missing')

    def template_spec(self, symbol_in_object=True):
        """A spec whose kernel is an instantiated template (`k<4, 16, true>`) recording constants it derives."""
        sym = '_Z1kILi4ELi16ELb1EEvPi'
        self.spec.update({'kernel': sym, 'template_args': ['n', 'tile', 'small'],
                          'derived': {'rows': '8 if small else 16 * n'}, 'constants': {'tile': 16, 'rows': 8}})
        self.write_spec()
        if symbol_in_object:  # a stand-in compiler whose object holds the symbol's name, as a cubin's string table does
            self.docker.write_text(DOCKER.replace('stand-in cubin bytes k k2%s', f'stand-in cubin bytes {sym}%s'))

    def test_template_constants_from_the_symbol(self):  # each recorded constant is recomputed from the symbol
        self.template_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 0, out)
        man = (self.k / 'manifests' / 'k_i32.manifest').read_text()
        self.assertIn('const N 4\nconst rows 8\nconst tile 16\n', man)
        self.assertEqual(cuda_rebuild.template_args('_ZN1a1fILln1ELln3EEEvv'), [-1, -3])

    def test_wrong_template_constant_refused(self):  # negctl: a recorded constant the symbol does not have
        self.template_spec()
        self.spec['constants']['tile'] = 32
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('constant tile = 32 is not the symbol', out)

    def test_shared_below_the_instantiation_minimum_refused(self):  # negctl: too little dynamic shared memory
        self.template_spec()
        self.spec['shared_min'] = 'max(n * 1024, tile * 2) + small * 0'  # 4096 for k<4, 16, true>
        self.spec['shared'] = 4096
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 0, out)
        self.spec['shared'] = 4096 - 1024
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('shared 3072 is below the 4096 bytes this instantiation needs', out)

    def test_symbol_not_in_object_refused(self):  # negctl: a spec naming a symbol the object lacks (a stale name)
        self.spec['kernel'] = '_ZN50_GLOBAL__N__00000000_1_kfv'
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('is not in the built object', out)

    def test_template_symbol_not_in_object_refused(self):  # negctl: constants of a symbol the object lacks
        self.template_spec(symbol_in_object=False)
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('is not in the built object', out)


class ShimLines(NvccFixture):
    """`provenance shim` lines name only the include-directory headers the source reads, transitively."""

    def shim_tree(self):
        inc = self.k / 'include'
        (inc / 'nested').mkdir()
        (inc / 'used.h').write_text('#include <nested/deep.h>\n')
        (inc / 'nested' / 'deep.h').write_text('// read through used.h\n')
        (inc / 'guarded.h').write_text('// read under #if 0: still counted\n')
        (inc / 'unused.h').write_text('// in the include dir, read by nothing\n')
        src = self.k.parent / 'gfx90a' / 'src' / 'k.hip'
        src.write_text('#include "used.h"\n#include <stdint.h>\n#if 0\n#include "guarded.h"\n#endif\n'
                       'extern "C" __global__ void k(int* p) {}\n')
        self.spec['source_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
        self.write_spec()

    def shim(self, rel):
        return f'provenance shim {rel} {hashlib.sha256((self.k / rel).read_bytes()).hexdigest()}'

    def test_only_read_shims(self):  # negctl: unused.h and hip_runtime.h sit in the include dir, unread
        self.shim_tree()
        want = [self.shim('include/guarded.h'), self.shim('include/nested/deep.h'), self.shim('include/used.h')]
        self.assertEqual(cuda_rebuild.shim_provenance(self.spec, self.k), want)
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 0, out)
        man = (self.k / 'manifests' / 'k_i32.manifest').read_text()
        self.assertEqual([x for x in man.splitlines() if x.startswith('provenance shim')], want)

    def test_one_of_two_headers(self):  # the source includes one of the directory's two headers: one line
        (self.k / 'include' / 'a.h').write_text('// a\n')
        (self.k / 'include' / 'b.h').write_text('// b\n')
        src = self.k.parent / 'gfx90a' / 'src' / 'k.hip'
        src.write_text('#include <a.h>\n' + src.read_text())
        self.assertEqual(cuda_rebuild.shim_provenance(self.spec, self.k), [self.shim('include/a.h')])

    def test_unread_directory_gives_no_line(self):  # the fixture's source reads no shim at all
        self.assertEqual(cuda_rebuild.shim_provenance(self.spec, self.k), [])

    def test_computed_include_refused(self):  # negctl: `#include MACRO` names no header the walk can follow
        src = self.k.parent / 'gfx90a' / 'src' / 'k.hip'
        src.write_text('#define LIVE_SRC "used.h"\n#include LIVE_SRC\n' + src.read_text())
        with self.assertRaises(ValueError) as e:
            cuda_rebuild.shim_provenance(self.spec, self.k)
        self.assertIn('computed include `#include LIVE_SRC`', str(e.exception))
        # the build refuses the entry for the same reason
        self.spec['source_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
        self.write_spec()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 1)
        self.assertIn('computed include', out)

    def test_no_include_dirs_no_walk(self):  # a spec without shim dirs: its tree's computed include is not followed
        src = self.k.parent / 'gfx90a' / 'src' / 'k.hip'
        src.write_text('#include CUDA_STD_HEADER(tuple)\n' + src.read_text())
        spec = dict(self.spec, includes=[])
        self.assertEqual(cuda_rebuild.shim_provenance(spec, self.k), [])
        with self.assertRaises(ValueError):  # negctl: with a shim directory the walk still fails closed
            cuda_rebuild.shim_provenance(self.spec, self.k)

    def test_computed_include_in_a_shim_refused(self):  # negctl: the same form one header down
        (self.k / 'include' / 'used.h').write_text('#include SHIM_NEXT\n')
        src = self.k.parent / 'gfx90a' / 'src' / 'k.hip'
        src.write_text('#include "used.h"\n' + src.read_text())
        with self.assertRaises(ValueError):
            cuda_rebuild.shim_provenance(self.spec, self.k)


class Derivable(NvccFixture):
    """check_derivable: each committed manifest holds exactly the lines the spec and the tree decide, no build."""

    def setUp(self):
        super().setUp()
        rc, out = self.run_tool('--write')
        self.assertEqual(rc, 0, out)
        self.man = self.k / 'manifests' / 'k_i32.manifest'
        # a Triton entry beside the nvcc one, its manifest as a build of Triton 3.8.0 writes it
        src = self.k / 'tk.py'
        src.write_text('import triton\n@triton.jit\ndef tk(x_ptr, n, BLOCK):\n    pass\n')
        chains = json.loads((self.k / 'toolchains.json').read_text())
        chains['triton'] = {'3.8.0': {'wheel_sha256': 'aa' * 32, 'files': 'bb' * 32}}
        (self.k / 'toolchains.json').write_text(json.dumps(chains))
        self.tspec = {'entry': 'tk_b64', 'compiler': 'triton', 'file': 'tk.py', 'kernel': 'tk', 'target': 'cuda:90:32',
                      'source_sha256': hashlib.sha256(src.read_bytes()).hexdigest(), 'num_warps': 4, 'num_stages': 2,
                      'triton': '3.8.0', 'params': {'x_ptr': '*bf16:16', 'n': 'i32', 'BLOCK': 64}}
        (self.k / 'specs' / 'tk_b64.json').write_text(json.dumps(self.tspec))
        params, consts = cuda_rebuild.triton_params(self.tspec, ['x_ptr', 'n', 'BLOCK'])
        prov = cuda_rebuild.triton_provenance(self.tspec, chains, [['ftz', 'on'], ['fp-fusion', 'on']])
        self.tman = self.k / 'manifests' / 'tk_b64.manifest'
        self.tman.write_text(cuda_rebuild.manifest_text(self.tspec, 'cc' * 32, 128, 0, 'tk', params, consts, prov))

    def edit(self, path, old, new):
        text = path.read_text()
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1))

    def test_built_manifests_pass(self):
        self.assertEqual(cuda_rebuild.check_derivable(self.k), [])

    def test_removed_line_refused(self):  # negctl: a committed nvcc manifest missing one rendered line
        line = next(x for x in self.man.read_text().splitlines() if x.startswith('provenance image'))
        self.edit(self.man, line + '\n', '')
        self.assertEqual(len(cuda_rebuild.check_derivable(self.k)), 1)
        self.assertIn('missing', cuda_rebuild.check_derivable(self.k)[0])

    def test_abi_lines_at_the_end_pass(self):  # the binary's `abi` lines are not derivable; taken as committed
        self.man.write_text(self.man.read_text() + 'abi 0 8\nabi 8 4\n')
        self.assertEqual(cuda_rebuild.check_derivable(self.k), [])

    def test_abi_line_out_of_place_refused(self):  # negctl: an `abi` line among the rendered lines
        self.edit(self.man, 'provenance compiler', 'abi 0 8\nprovenance compiler')
        problems = cuda_rebuild.check_derivable(self.k)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn('out of order', problems[0])

    def test_stale_shim_line_refused(self):  # negctl: a shim line for a header the source does not read
        stale = f'provenance shim include/hip/hip_runtime.h {"0" * 64}\n'
        self.edit(self.man, 'provenance compiler', stale + 'provenance compiler')
        problems = cuda_rebuild.check_derivable(self.k)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn('include/hip/hip_runtime.h', problems[0])

    def test_triton_math_options_missing_refused(self):  # negctl: the compiler line without these options
        self.edit(self.tman, ' ftz on fp-fusion on', '')
        problems = cuda_rebuild.check_derivable(self.k)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn('math options', problems[0])

    def test_triton_math_options_disagree_refused(self):  # negctl: one version, two recorded option sets
        spec = dict(self.tspec, entry='tk_b64_copy')
        (self.k / 'specs' / 'tk_b64_copy.json').write_text(json.dumps(spec))
        text = self.tman.read_text().replace('entry tk_b64', 'entry tk_b64_copy').replace('ftz on', 'ftz off')
        (self.k / 'manifests' / 'tk_b64_copy.manifest').write_text(text)
        problems = cuda_rebuild.check_derivable(self.k)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn('different math options', problems[0])

    def test_triton_stale_lines_refused(self):  # negctl: a stale source path, an extra const, a reordered param
        self.edit(self.tman, 'provenance source tk.py', 'provenance source old/tk.py')
        self.edit(self.tman, 'const BLOCK 64\n', 'const BLOCK 64\nconst GONE 1\n')
        self.edit(self.tman, 'param x_ptr ptr 16\nparam n i32 1\n', 'param n i32 1\nparam x_ptr ptr 16\n')
        problems = '\n'.join(cuda_rebuild.check_derivable(self.k))
        for word in ('provenance [', 'consts [', 'params ['):
            self.assertIn(word, problems)

    def test_a_spec_with_a_mark_of_32_bit_offsets_refused(self):  # negctl: whatever the manifest says of it
        spec = dict(self.tspec, params={'x_ptr': '*bf16:16S', 'n': 'i32', 'BLOCK': 64})
        (self.k / 'specs' / 'tk_b64.json').write_text(json.dumps(spec))
        for _ in range(2):
            problems = cuda_rebuild.check_derivable(self.k)
            self.assertEqual(len(problems), 1, problems)
            self.assertIn('CUDA compiler ignores', problems[0])
            self.edit(self.tman, 'param x_ptr ptr 16', 'param x_ptr ptr 16 range32')

    def test_a_manifest_that_says_range32_refused(self):  # negctl: a limit the object does not have
        self.edit(self.tman, 'param x_ptr ptr 16\n', 'param x_ptr ptr 16 range32\n')
        problems = cuda_rebuild.check_derivable(self.k)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("params ['param x_ptr ptr 16 range32', ", problems[0])

    # `shared_need`: the line it renders in both forms of a manifest, what it refuses, and the list of the silent entries.

    def nvcc(self, shared=8224, **need):
        """The nvcc entry's manifest as the writer renders it, once its spec has `need`."""
        self.spec.update(shared=shared, params=[['x', 'ptr', 16], ['d', 'u32', 1]])
        self.spec.pop('shared_need', None)
        if need:
            self.spec['shared_need'] = {'lines': f'{self.spec["file"]}:1', **need}
        return cuda_rebuild.manifest_text(self.spec, 'aa' * 32, 256, shared, 'k', ['param x ptr 16', 'param d u32 1'], [],
                                          ['provenance source s'])

    def test_the_line_in_both_forms(self):
        self.assertIn('param d u32 1\nfamily shared-need 32 4 d\nprovenance', self.nvcc(bytes=32, per={'d': 4}))
        self.assertIn('\nfamily shared-need 0 4 d\nprovenance', self.nvcc(bytes=0, per={'d': 4}))
        self.assertIn('\nfamily shared-need 8224\nprovenance', self.nvcc(bytes=8224))
        self.assertNotIn('shared-need', self.nvcc())
        self.spec['family'] = ['dims d', 'param x buf read bf16 contiguous d', 'param d u32 d', 'end']
        self.assertIn('param d u32 1\nfamily dims d\nfamily shared-need 8224\nfamily end\n', self.nvcc(bytes=8224))

    def test_too_little_shared_memory_is_refused(self):  # negctl: the fixed bytes, and one item, by one byte
        self.nvcc(36, bytes=32, per={'d': 4})
        for shared, need in ((35, {'bytes': 32, 'per': {'d': 4}}), (8223, {'bytes': 8224})):
            with self.subTest(need), self.assertRaisesRegex(ValueError, f'{shared} shared bytes do not hold'):
                self.nvcc(shared, **need)

    def test_a_malformed_need_is_refused(self):  # negctl: numbers, a second argument, a struct's field, fields of the spec
        for need in ({'bytes': 0}, {'bytes': -1}, {'bytes': '32'}, {'bytes': True}, {'bytes': 1.5}, {'bytes': 32, 'per': {'d': 0}},
                     {'bytes': 32, 'per': ['d']}, {'bytes': 32, 'per': {'d': 4, 'x': 4}}):
            with self.subTest(need), self.assertRaisesRegex(ValueError, 'is no number of bytes'):
                self.nvcc(**need)
        for name in ('width', 'd.b', ''):
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'which is no parameter'):
                self.nvcc(bytes=32, per={name: 4})
        for need in ({'per': {'d': 4}}, {'bytes': 32, 'most': 7}):
            with self.subTest(need), self.assertRaisesRegex(ValueError, 'is not bytes, lines'):
                self.nvcc(**need)

    def test_a_plain_pointer_ends_with_range32_only_when_its_spec_says_so(self):
        chain = json.loads((self.k / 'toolchains.json').read_text())['nvcc']
        self.spec['params'] = [['x', 'ptr', 16], ['y', 'ptr', 4], ['n', 'u32', 1]]
        params = lambda: cuda_rebuild.nvcc_lines(self.spec, self.k, chain)[0]
        self.assertEqual(params(), ['param x ptr 16', 'param y ptr 4', 'param n u32 1'])
        self.spec['index64'] = {'x': f'{self.spec["file"]}:1'}
        self.assertEqual(params(), ['param x ptr 16', 'param y ptr 4 range32', 'param n u32 1'])
        self.spec['multiple'] = {'x': [16, f'{self.spec["file"]}:1']}
        with self.assertRaisesRegex(ValueError, 'states its multiple in params'):
            params()

    def test_an_entry_names_its_plain_pointers_and_those_of_its_struct(self):
        chain, entry, line = json.loads((self.k / 'toolchains.json').read_text())['nvcc'], self.spec['entry'], f'{self.spec["file"]}:1'
        self.spec.update(params=[['x', 'ptr', 16], ['s', 'b16', 1]], index64={'x': line}, multiple={'inner': [4, line]})
        params = lambda: cuda_rebuild.nvcc_lines(self.spec, self.k, chain)[0]
        with self.assertRaisesRegex(ValueError, 'do not both name pointers'):  # negctl: no table, and no probe that will make it
            params()
        (self.k / 'probe').mkdir()
        (self.k / 'probe' / 'probe.json').write_text('{}')
        self.assertEqual(params(), ['param x ptr 16', 'param s b16 1'], 'the build that writes the first table')
        (self.k / 'structs').mkdir(exist_ok=True)
        (self.k / 'structs' / f'{entry}.fields').write_text('field s 0 i64 n\nfield s 8 ptr inner 4 range32\n')
        self.assertEqual(params(), ['param x ptr 16', 'param s b16 1'])
        self.assertEqual(cuda_rebuild.struct_words(self.spec, self.k, ['inner']), {'inner': ('4', 'range32')})
        for multiple in ({'n': [4, line]}, {'other': [4, line]}):  # negctl: a number of the struct, and no name of either
            self.spec['multiple'] = multiple
            for asked in (params, lambda: cuda_rebuild.struct_words(self.spec, self.k, ['inner'])):
                with self.subTest(multiple), self.assertRaisesRegex(ValueError, 'do not both name pointers'):
                    asked()

    def test_a_family_block_keeps_the_build_constants(self):  # negctl: a constant gone, or changed
        chains = json.loads((self.k / 'toolchains.json').read_text())
        self.tspec['family'] = ['param x_ptr buf read bf16 contiguous n', 'param n i32 n', 'param global_scratch null',
                                'param profile_scratch null', 'end']
        (self.k / 'specs' / 'tk_b64.json').write_text(json.dumps(self.tspec))
        params, consts = cuda_rebuild.triton_params(self.tspec, ['x_ptr', 'n', 'BLOCK'])
        prov = cuda_rebuild.triton_provenance(self.tspec, chains, [['ftz', 'on'], ['fp-fusion', 'on']])
        good = cuda_rebuild.manifest_text(self.tspec, 'cc' * 32, 128, 0, 'tk', params, consts, prov)
        self.assertIn('param profile_scratch null 1\nconst BLOCK 64\nfamily end\nprovenance', good)
        self.tman.write_text(good)
        self.assertEqual(cuda_rebuild.check_derivable(self.k), [])
        for old, new in (('const BLOCK 64\n', ''), ('const BLOCK 64', 'const BLOCK 32'), ('param n i32 1', 'param n i32 2'), ('param n i32 1\n', '')):
            with self.subTest(old + new):
                self.assertIn(old, good)
                self.tman.write_text(good.replace(old, new))
                self.assertIn('are not the rendered', '\n'.join(cuda_rebuild.check_derivable(self.k)))

    def test_a_triton_manifest_is_held_to_its_need(self):  # negctl: the line gone, changed, or more than it has
        chains = json.loads((self.k / 'toolchains.json').read_text())
        self.tspec['shared_need'] = {'bytes': 0, 'per': {'n': 4}, 'lines': 'tk.py:3'}
        (self.k / 'specs' / 'tk_b64.json').write_text(json.dumps(self.tspec))
        params, consts = cuda_rebuild.triton_params(self.tspec, ['x_ptr', 'n', 'BLOCK'])
        prov = cuda_rebuild.triton_provenance(self.tspec, chains, [['ftz', 'on'], ['fp-fusion', 'on']])
        good = cuda_rebuild.manifest_text(self.tspec, 'cc' * 32, 128, 64, 'tk', params, consts, prov)
        self.tman.write_text(good)
        self.assertEqual(cuda_rebuild.check_derivable(self.k), [])
        for old, new, why in (('family shared-need 0 4 n\n', '', 'not the rendered'), ('need 0 4 n', 'need 0 8 n', 'not the rendered'),
                              ('shared 64', 'shared 3', 'do not hold')):
            with self.subTest(old):
                self.tman.write_text(good.replace(old, new, 1))
                self.assertIn(why, '\n'.join(cuda_rebuild.check_derivable(self.k)))

    def test_an_entry_says_its_need_or_stands_in_the_list(self):  # negctl: a new silent entry, and a list that is behind
        listed = self.k / 'unsaid.txt'
        me = 'h100/kernels/fixture/tk_b64'
        self.edit(self.tman, 'shared 0', 'shared 64')
        listed.write_text('# none\n')
        self.assertEqual(cuda_rebuild.need_problems(self.k, 'h100/kernels/fixture', listed), [f'{me}: shared memory without a shared_need in its spec'])
        listed.write_text(f'{me}\nanother_family/k\n')
        self.assertEqual(cuda_rebuild.need_problems(self.k, 'h100/kernels/fixture', listed), [])
        for shared, need in (('shared 0', None), ('shared 64', {'bytes': 64, 'lines': 'tk.py:3'})):
            with self.subTest(shared):
                self.tman.write_text(self.tman.read_text().replace('shared 64', shared))
                (self.k / 'specs' / 'tk_b64.json').write_text(json.dumps(self.tspec | ({'shared_need': need} if need else {})))
                self.assertEqual(cuda_rebuild.need_problems(self.k, 'h100/kernels/fixture', listed),
                                 [f'{me}: take it out of unsaid.txt, it has nothing left to say'])
                self.tman.write_text(self.tman.read_text().replace('shared 0', 'shared 64'))
        (self.k / 'specs' / 'tk_b64.json').write_text(json.dumps(self.tspec | {'shared_need': {'bytes': 64, 'lines': 'tk.py:99'}}))
        with self.assertRaisesRegex(ValueError, 'is not a list of source lines'):
            cuda_rebuild.need_problems(self.k, 'h100/kernels/fixture', listed)
        (self.k / 'specs' / 'tk_b64.json').write_text(json.dumps(self.tspec))
        self.tman.write_text(self.tman.read_text().replace('shared 64\n', ''))
        with self.assertRaisesRegex(ValueError, 'not one'):
            cuda_rebuild.need_problems(self.k, 'h100/kernels/fixture', listed)

    def test_the_committed_list_only_shrinks(self):
        """Lower the number with the list; never raise it."""
        names = [x for x in cuda_rebuild.NEED_UNSAID.read_text().splitlines() if x and not x.startswith('#')]
        self.assertLessEqual(len(names), 339)
        self.assertEqual(names, sorted(set(names)))


class ProbePins(unittest.TestCase):
    """The struct layout probe writes one field table per entry (fields_text) whose pins name its inputs (probe_pins),
    and check_derivable's probe part (probe_problems) refuses a table once any input moved: the probe source, the
    entry's binary, or a pin line."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.k = Path(self.tmp.name) / 'kernels' / 'k'
        for d in ('probe', 'specs', 'manifests', 'structs'):
            (self.k / d).mkdir(parents=True)
        (self.k / 'probe' / 'layout_probe.cu').write_text('int main() { return 0; }\n')
        (self.k / 'probe' / 'probe.json').write_text(json.dumps(
            {'spec': 'e1', 'source': 'probe/layout_probe.cu', 'param': 'params'}))
        (self.k / 'specs' / 'e1.json').write_text(json.dumps(
            {'entry': 'e1', 'target': 'cuda:90a:32', 'flags': ['-std=c++20'], 'trees': ['src']}))
        (self.k / 'toolchains.json').write_text(json.dumps({'nvcc': {'image': 'img@sha256:' + 'ab' * 32}}))
        for e, d in (('e1', '11'), ('e2', '22')):
            (self.k / 'manifests' / f'{e}.manifest').write_text(f'coral-code-object 1\nentry {e}\ncode-sha256 {d * 32}\n')
        self.chain = json.loads((self.k / 'toolchains.json').read_text())['nvcc']
        cfg = cuda_rebuild.probe_config(self.k)
        for e in ('e1', 'e2'):
            layout = {'entry': e, 'size': 16, 'align': 8, 'sizes': {'params': 16}, 'leaves': [['n', 'int', 8, 4], ['ptr_Q', 'ptr', 0, 8]]}
            text = cuda_rebuild.fields_text(layout, 'params', cuda_rebuild.probe_pins(self.k, cfg, self.chain, e))
            (self.k / 'structs' / f'{e}.fields').write_text(text)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fresh_tables_pass(self):
        self.assertEqual(cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain}), [])
        fields = [x for x in (self.k / 'structs' / 'e1.fields').read_text().splitlines() if x.startswith('field ')]
        self.assertEqual(fields, ['field params 0 ptr ptr_Q', 'field params 8 i32 n'], 'in offset order')

    def words(self, **fields):
        """The table of e1 once its spec has `fields`, and what probe_problems says of it."""
        (self.k / 'src').mkdir(exist_ok=True)
        (self.k / 'src' / 'k.h').write_text('int64_t stride;\nuint128_t load;\n')
        spec = {'entry': 'e1', 'compiler': 'nvcc', 'target': 'cuda:90a:32', 'flags': ['-std=c++20'], 'trees': ['src'], **fields}
        (self.k / 'specs' / 'e1.json').write_text(json.dumps(spec))
        layout = {'entry': 'e1', 'size': 24, 'align': 8, 'sizes': {'params': 24},
                  'leaves': [['n', 'int', 16, 4], ['ptr_Q', 'ptr', 0, 8], ['ptr_K', 'ptr', 8, 8]]}
        text = cuda_rebuild.fields_text(layout, 'params', cuda_rebuild.probe_pins(self.k, cuda_rebuild.probe_config(self.k), self.chain, 'e1'),
                                        frozenset(), lambda pointers: cuda_rebuild.pointer_words(spec, self.k, pointers))
        (self.k / 'structs' / 'e1.fields').write_text(text)
        # e2's pins follow the tree and the flags of e1's spec, so only e1's own findings count
        return text, [p for p in cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain}) if p.startswith('e1')]

    def test_a_pointer_ends_with_its_multiple_and_its_reach(self):  # negctl: the words changed, gone, or not asked for
        text, bad = self.words(index64={'ptr_K': 'src/k.h:1'}, multiple={'ptr_K': [16, 'src/k.h:2'], 'ptr_Q': [4, 'src/k.h:1, src/k.h:2']})
        self.assertIn('field params 0 ptr ptr_Q 4 range32\nfield params 8 ptr ptr_K 16 index64\nfield params 16 i32 n\n', text)
        self.assertEqual(bad, [])
        self.assertIn('ptr_Q 1 range32\nfield params 8 ptr ptr_K 1 range32\n', self.words(index64={})[0], 'an empty index64 says it too')
        plain, bad = self.words()
        self.assertEqual((bad, 'range32' in plain), ([], False), 'no field in the spec, no word')
        self.words(index64={'ptr_K': 'src/k.h:1'})
        table = self.k / 'structs' / 'e1.fields'
        good = table.read_text()
        for old, new in (('1 index64', '1 range32'), ('1 index64', '16 index64'), (' 1 index64', ''), ('ptr_Q 1 range32', 'ptr_Q')):
            with self.subTest(old, new=new):
                table.write_text(good.replace(old, new, 1))
                self.assertIn('do not end with the words of the spec', '\n'.join(cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain})))

    def test_words_that_the_source_does_not_show_are_refused(self):  # negctl: names, source lines, numbers
        for fields in ({'index64': {'ptr_X': 'src/k.h:1'}}, {'index64': {'n': 'src/k.h:1'}}, {'multiple': {'ptr_K': [16, 'src/k.h:2']}},
                       {'index64': {}, 'multiple': {'n': [4, 'src/k.h:1']}}, {'index64': ['ptr_K']}):
            with self.subTest(fields), self.assertRaisesRegex(ValueError, 'do not both name pointers'):
                self.words(**fields)
        for shown in ('', 'src/k.h', 'src/k.h:0', 'src/k.h:3', 'src/none.h:1', 'src/k.h:1, by hand'):
            with self.subTest(shown), self.assertRaisesRegex(ValueError, 'is not a list of source lines'):
                self.words(index64={'ptr_K': shown})
            with self.subTest(shown, of='multiple'), self.assertRaisesRegex(ValueError, 'is not a list of source lines'):
                self.words(index64={}, multiple={'ptr_K': [16, shown]})
        for bad in (16, [16], [16, 'src/k.h:2', 1], '16'):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, 'is not {path'):
                self.words(index64={}, multiple={'ptr_K': bad})
        for n in (0, 3, 12, -4, True, '16', 1.0):
            with self.subTest(n), self.assertRaisesRegex(ValueError, 'is no power of two'):
                self.words(index64={}, multiple={'ptr_K': [n, 'src/k.h:2']})

    def elements(self):
        """e1 with three pointers and their `.elements`, e2 with none and no file. `(the file, what probe_problems says)`."""
        cfg = json.loads((self.k / 'probe' / 'probe.json').read_text()) | {'elements': 'probe/elements_probe.cu'}
        (self.k / 'probe' / 'probe.json').write_text(json.dumps(cfg))
        (self.k / 'probe' / 'elements_probe.cu').write_text('#include "layout_probe.cu"\n')
        cfg, leaves = cuda_rebuild.probe_config(self.k), [['ptr_K', 'ptr', 8, 8], ['n', 'int', 24, 4], ['ptr_Q', 'ptr', 0, 8], ['tma', 'ptr', 16, 8]]
        for e, at in (('e1', leaves), ('e2', [['n', 'int', 0, 4]])):
            size = 32 if e == 'e1' else 4
            layout = {'entry': e, 'size': size, 'align': 4, 'sizes': {'params': size}, 'leaves': at}
            text = cuda_rebuild.fields_text(layout, 'params', cuda_rebuild.probe_pins(self.k, cfg, self.chain, e))
            (self.k / 'structs' / f'{e}.fields').write_text(text)
        self.layout = {'entry': 'e1', 'leaves': leaves}
        self.typed = {'entry': 'e1', 'leaves': [['ptr_K', 'ptr bf16', 8, 8], leaves[1], ['ptr_Q', 'ptr none', 0, 8], ['tma', 'ptr null', 16, 8]]}
        lines = cuda_rebuild.element_lines(self.layout, self.typed, 'params')
        self.assertEqual(lines, ['element params 0 none ptr_Q', 'element params 8 bf16 ptr_K', 'element params 16 null tma'])
        path = self.k / 'structs' / 'e1.elements'
        path.write_text(cuda_rebuild.elements_text(self.k, cfg, self.chain, 'e1', lines))
        return path

    def test_each_pointer_has_the_word_of_what_it_is_to(self):  # negctl: a word changed, a line gone, one too many, a stale pin, a file too many
        path = self.elements()
        said = lambda: '\n'.join(cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain}))
        self.assertEqual(said(), '')
        good, line = path.read_text(), 'element params 8 bf16 ptr_K\n'
        self.assertIn(line, good)
        lines, head = 'its lines are not one for each pointer of e1.fields', 'its head or its pins are not the tree'
        for new, why in ((line.replace('bf16', 'f32'), head), (line.replace('bf16', 'half'), lines), (line.replace(' bf16', ''), lines),
                         (line.replace('8', '0'), lines), (line.replace('ptr_K', 'ptr_V'), lines), ('', lines), (line * 2, lines),
                         (line + 'element params 24 i32 n\n', lines), (line + '\n', lines), (line + '# by hand\n', head)):
            with self.subTest(new):
                path.write_text(good.replace(line, new))
                self.assertIn(f'e1.elements: {why}', said())
        path.write_text(good)
        source = self.k / 'probe' / 'elements_probe.cu'
        source.write_text('// other words\n')
        self.assertIn(f'e1.elements: {head}', said())
        source.write_text('#include "layout_probe.cu"\n')
        for name, why in (('e2', 'its table has no pointer'), ('e3', 'of no table')):
            other = self.k / 'structs' / f'{name}.elements'
            other.write_text(good)
            self.assertEqual(said(), f'{name}.elements: {why}')
            other.unlink()
        path.unlink()
        self.assertEqual(said(), 'e1.elements: missing')
        path.write_text(good)
        (self.k / 'probe' / 'probe.json').write_text(json.dumps({'spec': 'e1', 'source': 'probe/layout_probe.cu', 'param': 'params'}))
        self.assertEqual(said(), 'e1.elements: probe.json names no `elements` source')

    def test_the_two_probes_agree_and_each_pointer_has_a_word(self):  # negctl: a leaf moved, gone, of another kind; a pointer without a word
        self.elements()
        for at, leaf, why in ((0, ['ptr_K', 'ptr bf16', 0, 8], 'the same fields'), (1, ['n', 'uint', 24, 4], 'the same fields'),
                              (0, ['ptr_K', 'ptr', 8, 8], 'no word'), (0, ['ptr_K', 'ptr half', 8, 8], 'no word'),
                              (0, ['ptr_K', 'ptr bf16 f32', 8, 8], 'no word')):
            leaves = list(self.typed['leaves'])
            leaves[at] = leaf
            with self.subTest(leaf), self.assertRaisesRegex(ValueError, why):
                cuda_rebuild.element_lines(self.layout, {'entry': 'e1', 'leaves': leaves}, 'params')
        with self.assertRaisesRegex(ValueError, 'the same fields'):
            cuda_rebuild.element_lines(self.layout, {'entry': 'e1', 'leaves': self.typed['leaves'][:3]}, 'params')

    def test_leaves_name_their_own_parameter(self):
        """An entry with two struct parameters (FA3's prepare kernel, two FastDivmod): each leaf names its own, the
        table lists them parameter by parameter, and the head names what it lays out."""
        cfg = cuda_rebuild.probe_config(self.k)
        leaves = [['b.divisor', 'int', 0, 4, 'b'], ['a.shift_right', 'uint', 8, 4, 'a'], ['a.divisor', 'int', 0, 4, 'a']]
        layout = {'entry': 'e1', 'size': 12, 'align': 4, 'what': 'FastDivmod parameters', 'leaves': leaves,
                  'sizes': {'b': 12, 'a': 12}}
        text = cuda_rebuild.fields_text(layout, 'params', cuda_rebuild.probe_pins(self.k, cfg, self.chain, 'e1'))
        fields = [x for x in text.splitlines() if x.startswith('field ')]
        self.assertEqual(fields, ['field b 0 i32 b.divisor', 'field a 0 i32 a.divisor', 'field a 8 u32 a.shift_right'])
        self.assertTrue(text.startswith('# e1: its by-value FastDivmod parameters, 12 bytes, aligned to 4:'))
        (self.k / 'structs' / 'e1.fields').write_text(text)
        self.assertEqual(cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain}), [])

    def test_unread_descriptors_need_sass_evidence(self):
        """A descriptor declared unread becomes `tmap_unread` in the table, and check_derivable holds the table to
        probe.json's list. The SASS check passes an object with no TMA operation and no parameter load in the range.
        Negative controls: an object issuing UTMALDG (FA3's one-split g8 kernel reads tma_load_Q so), a parameter load
        inside the descriptor's bytes, a declared path that is no descriptor, and a table whose unread marks differ from
        probe.json are refused."""
        cfg = cuda_rebuild.probe_config(self.k)
        layout = {'entry': 'e1', 'size': 256, 'align': 128, 'sizes': {'params': 256},
                  'leaves': [['ptr_Q', 'ptr', 0, 8], ['tma_Q', 'tensormap', 128, 128]]}
        pins = cuda_rebuild.probe_pins(self.k, cfg, self.chain, 'e1')
        text = cuda_rebuild.fields_text(layout, 'params', pins, frozenset({'tma_Q'}))
        self.assertIn('field params 128 tmap_unread tma_Q', text)
        self.assertIn('# unread tma_Q:', text)
        ranges = [('tma_Q', 0x290, 0x310)]
        clean = 'LDC R1, c[0x0][0x210] ;\nULDC.64 UR4, c[0x0][0x288] ;\nLDG.E R2, desc[UR4][R1] ;'
        self.assertEqual(cuda_rebuild.unread_problems(clean, ranges), [])
        self.assertTrue(cuda_rebuild.unread_problems(clean + '\nUTMALDG.5D [UR8], [UR6] ;', ranges))
        self.assertTrue(cuda_rebuild.unread_problems(clean + '\nLDC R3, c[0x0][0x2a0] ;', ranges))
        # The scan is the entry's own function: another kernel of the same object (a different Params layout, as
        # FA3's qv and no-qv variants share one file) may load those bytes. Negative controls: a missing function and
        # a function with a CALL (a callee's loads are not in its body) are refused.
        obj = ('\t\tFunction : k_other\n' + 'LDC R3, c[0x0][0x2a0] ;\n' + '\t\tFunction : k_e1\n' + clean + '\n')
        self.assertEqual(cuda_rebuild.unread_problems(cuda_rebuild.function_sass(obj, 'k_e1'), ranges), [])
        self.assertTrue(cuda_rebuild.unread_problems(cuda_rebuild.function_sass(obj, 'k_other'), ranges))
        with self.assertRaises(ValueError):
            cuda_rebuild.function_sass(obj, 'k_missing')
        with self.assertRaises(ValueError):
            cuda_rebuild.function_sass(obj + 'CALL.REL.NOINC 0x40 ;\n', 'k_e1')
        with self.assertRaises(ValueError):
            cuda_rebuild.fields_text(layout, 'params', pins, frozenset({'ptr_Q'}))
        (self.k / 'structs' / 'e1.fields').write_text(text)
        problems = cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain})
        self.assertTrue(any('tmap_unread' in p for p in problems), problems)
        p = self.k / 'probe' / 'probe.json'
        p.write_text(json.dumps({**json.loads(p.read_text()), 'unread': {'e1': ['tma_Q']}}))
        self.assertEqual(cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain}), [])

    def test_rebuilt_binary_refused(self):  # negctl: an entry's binary changed, its table was not regenerated
        m = self.k / 'manifests' / 'e2.manifest'
        m.write_text(m.read_text().replace('22' * 32, '33' * 32))
        problems = cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain})
        self.assertEqual(len(problems), 1, problems)
        self.assertIn('pin entry e2', problems[0])

    WHOLE = {'entry': 'e1', 'size': 24, 'align': 8, 'sizes': {'params': 24},
             'leaves': [['ptr_Q', 'ptr', 0, 8], ['flag', 'bool', 8, 1], ['n', 'int', 12, 4]]}

    def test_a_table_states_every_byte(self):
        """Each run of bytes in no leaf gets a `pad` line, and check_derivable takes the table's head."""
        cfg = cuda_rebuild.probe_config(self.k)
        text = cuda_rebuild.fields_text(self.WHOLE, 'params', cuda_rebuild.probe_pins(self.k, cfg, self.chain, 'e1'))
        self.assertEqual([x for x in text.splitlines() if not x.startswith('#')],
                         ['field params 0 ptr ptr_Q', 'field params 8 bool flag', 'pad params 9 3', 'field params 12 i32 n',
                          'pad params 16 8'])
        (self.k / 'structs' / 'e1.fields').write_text(text)
        self.assertEqual(cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain}), [])

    def test_a_member_that_no_kernel_reads_is_a_pad_of_its_own(self):
        """Two such members side by side stay two lines, each of its size, so the table's reader finds no gap wider than a pointer. The
        build holds them to the object. Negative control: a kernel that loads one."""
        layout = {**self.WHOLE, 'size': 40, 'sizes': {'params': 40}, 'leaves': [*self.WHOLE['leaves'], ['a', 'unread', 16, 8], ['b[1]', 'unread', 24, 8]]}
        text = cuda_rebuild.fields_text(layout, 'params', [])
        self.assertEqual([x for x in text.splitlines() if x.startswith('pad')], ['pad params 9 3', 'pad params 16 8', 'pad params 24 8', 'pad params 32 8'])
        self.assertEqual(cuda_rebuild.not_read(layout), {'a', 'b[1]'})
        (self.k / 'manifests' / 'e1.manifest').write_text('param params b40 1\nabi 0 40\n')
        ranges = cuda_rebuild.unread_ranges(self.k, cuda_rebuild.probe_config(self.k), layout, cuda_rebuild.not_read(layout))
        self.assertEqual(cuda_rebuild.unread_problems('LDC R1, c[0x0][0x210] ;\nLDC R1, c[0x0][0x230] ;', ranges), [])
        self.assertEqual(cuda_rebuild.unread_problems('LDC.64 R2, c[0x0][0x228] ;', ranges), ["b[1]: parameter loads at ['0x228'] inside [0x228, 0x230)"])

    def test_a_call_inside_the_function_is_scanned_with_it(self):
        """Negative controls: a call to a line that the function does not have, and one by a register."""
        def obj(to):
            return f'\t\tFunction : k\n/*0000*/ CALL.REL.NOINC {to} ;\n/*0010*/ EXIT ;\n/*0020*/ LDC R3, c[0x0][0x2a0] ;\n'
        self.assertIn('0x2a0', cuda_rebuild.function_sass(obj('0x20'), 'k'))
        for to in ('0x30', 'R4 0x20'):
            with self.assertRaisesRegex(ValueError, 'calls a subroutine'):
                cuda_rebuild.function_sass(obj(to), 'k')

    def test_a_flag_of_the_old_word_is_refused(self):  # negctl: a C++ bool written as `u8`, so a launch could give it a 2
        cfg = cuda_rebuild.probe_config(self.k)
        text = cuda_rebuild.fields_text(self.WHOLE, 'params', cuda_rebuild.probe_pins(self.k, cfg, self.chain, 'e1'))
        (self.k / 'structs' / 'e1.fields').write_text(text.replace(' bool flag', ' u8 flag'))
        self.assertEqual(cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain}),
                         ["e1.fields: kinds ['u8'] that no build writes (rebuild with cuda_rebuild.py --write)"])

    def test_a_layout_whose_leaves_do_not_fit_is_refused(self):  # negctl: one per refusal of layout_pads
        leaves = self.WHOLE['leaves']
        for sizes, more, why in (({'params': 24}, ['m', 'int', 8, 4], 'inside the leaf before it'),
                                 ({'params': 24}, ['m', 'ptr', 24, 8], 'a leaf ends at 32'),
                                 ({'params': 24}, ['m', 'int', 16, 4, 'other'], 'leaves of'),
                                 ({'params': 24, 'other': 8}, ['m', 'int', 16, 4], 'sizes of')):
            with self.assertRaisesRegex(ValueError, why):
                cuda_rebuild.fields_text({**self.WHOLE, 'sizes': sizes, 'leaves': [*leaves, more]}, 'params', [])

    def test_edited_probe_refused(self):  # negctl: the probe source changed after the tables were built
        (self.k / 'probe' / 'layout_probe.cu').write_text('int main() { return 1; }\n')
        problems = cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain})
        self.assertEqual(len(problems), 2, problems)
        self.assertTrue(all('pin probe' in p for p in problems), problems)

    def test_planted_wrong_pin_refused(self):  # negctl: a hand-edited pin line
        t = self.k / 'structs' / 'e1.fields'
        t.write_text(t.read_text().replace('# pin image img', '# pin image other'))
        problems = cuda_rebuild.probe_problems(self.k, {'nvcc': self.chain})
        self.assertEqual(len(problems), 1, problems)
        self.assertIn('pin image', problems[0])


class StructFamily(unittest.TestCase):
    """A family-form spec's struct slots (`tmap ... in params OFFSET`, `carry DIM in params OFFSET` beside a `param
    params blob N` word) render in its family block and are held to the probe table by struct_family_problems: a tmap
    on a descriptor leaf of that name, a carry on an integer leaf, every descriptor leaf mapped once."""

    spec = {'entry': 'e', 'family': ['dims t', 'param params blob 256', 'carry t in params 8',
                                     'tmap d bf16 dims 64 t strides packed box 64 64 swizzle 128b l2 128b in params 128 read']}
    layout = {'entry': 'e', 'size': 256, 'align': 128,
              'leaves': [['n', 'int', 8, 4], ['p', 'ptr', 0, 8], ['d', 'tensormap', 128, 128]]}

    def edit(self, old, new):
        return {**self.spec, 'family': [x.replace(old, new) for x in self.spec['family']]}

    def test_lines_render_and_slots_match_the_table(self):
        shown = [x for x in self.spec['family'] if not x.startswith('param ')]
        self.assertEqual(cuda_rebuild.family_lines(self.spec), ['family ' + x for x in shown] + ['family end'])
        self.assertEqual(cuda_rebuild.struct_family_problems(self.spec, self.layout, 'params'), [])
        self.assertEqual(cuda_rebuild.struct_family_problems({'entry': 'e'}, self.layout, 'params'), [])

    def test_negative_controls(self):
        self.assertTrue(cuda_rebuild.struct_family_problems(self.edit('in params 128', 'in params 0'), self.layout,
                                                            'params'), 'a tmap on a pointer leaf')
        self.assertTrue(cuda_rebuild.struct_family_problems(self.edit('tmap d ', 'tmap q '), self.layout, 'params'),
                        'a tmap naming another field')
        self.assertTrue(cuda_rebuild.struct_family_problems(self.edit('carry t in params 8', 'carry t in params 0'),
                                                            self.layout, 'params'), 'a carry on a pointer')
        unmapped = {**self.spec, 'family': self.spec['family'][:3]}
        self.assertTrue(cuda_rebuild.struct_family_problems(unmapped, self.layout, 'params'), 'a descriptor unmapped')

    def test_slots_keyed_by_their_own_struct(self):
        """FlashMLA decode's shape: two struct parameters, both with a field at offset 128 (params' i64 stride,
        tma_params' descriptor); each slot is looked up in the struct its `in PARAM` names."""
        spec = {'entry': 'e', 'family': ['carry s in params 128', 'carry n in tma_params 8',
                                         'tmap tma_params.d bf16 dims 64 n strides s box 64 swizzle 128b l2 128b '
                                         'in tma_params 128 write']}
        layout = {'entry': 'e', 'leaves': [['params.s', 'int', 128, 8], ['tma_params.n', 'int', 8, 4, 'tma_params'],
                                           ['tma_params.d', 'tensormap', 128, 128, 'tma_params']]}
        self.assertEqual(cuda_rebuild.struct_family_problems(spec, layout, 'params'), [])
        # negctl: the descriptor slot named in the other struct lands on params' integer at 128
        moved = {**spec, 'family': [x.replace('in tma_params 128', 'in params 128') for x in spec['family']]}
        self.assertTrue(cuda_rebuild.struct_family_problems(moved, layout, 'params'))

    def test_committed_flashmla_decode_table(self):
        """The committed FlashMLA decode table, read back without a build (table_layout), holds the spec's slots in
        both of its structs; the planted control moves the K block-count carry (tma_params.shape_K.3, offset 388)
        into params, which has no field there."""
        k = Path(__file__).resolve().parents[2] / 'std' / 'kernels' / 'h100' / 'kernels' / 'sm90-flashmla'
        spec = json.loads((k / 'specs' / 'flashmla_decode_bf16_d576.json').read_text())
        layout = cuda_rebuild.table_layout((k / 'structs' / 'flashmla_decode_bf16_d576.fields').read_text().splitlines())
        self.assertEqual(cuda_rebuild.struct_family_problems(spec, layout, 'params'), [])
        planted = {**spec, 'family': [x.replace('in tma_params 388', 'in params 388') for x in spec['family']]}
        self.assertEqual(cuda_rebuild.struct_family_problems(planted, layout, 'params'),
                         ['carry nb: params offset 388 is no integer field (None None)'])


class CuteDslParams(unittest.TestCase):
    """CuTe-DSL parameter kinds and field tables, from the worker's per-parameter rows (FlashInfer's norm kernels)."""

    def row(self, name, size, reads, ty, align=None):
        return {'name': name, 'align': 8, 'bytes': size, 'reads': reads, 'type': ty, 'assumed_align': align}

    def test_norm_params(self):
        dyn = '!cute.memref<bf16, gmem, align<128>, "(?{i64},2048):(2048,1)">'
        rows = [self.row('mX', 16, [[0, 8]], dyn, 128), self.row('mW', 8, [[0, 8]], '!cute.memref<bf16>', 16),
                self.row('M', 8, [[0, 8]], 'i64'), self.row('eps', 4, [[0, 4]], 'f32')]
        got = [cuda_rebuild.cutedsl_param(r, 'e') for r in rows]
        self.assertEqual(got, ['param mX sptr16 128', 'param mW sptr8 16', 'param M i64 1', 'param eps f32 1'])
        self.assertEqual([cuda_rebuild.cutedsl_struct_kind(w) for w in got],
                         ['param mX b16 128', 'param mW b8 16', 'param M i64 1', 'param eps f32 1'])
        text = cuda_rebuild.cutedsl_fields('e', '0' * 64, rows, got, [(0, 16), (16, 8), (24, 8), (32, 4)])
        self.assertEqual([x for x in text.splitlines() if not x.startswith('#')],
                         ['field mX 0 ptr mX.ptr 128 range32', 'pad mX 8 8', 'field mW 0 ptr mW.ptr 16 range32'])
        self.assertEqual(cuda_rebuild.cutedsl_fields('e', '0' * 64, rows[2:], got[2:], [(24, 8), (32, 4)]), '')

    def test_shared_memory_is_the_builds_struct(self):
        need = lambda n, more={}: cuda_rebuild.check_need({'entry': 'e', 'compiler': 'cutedsl', 'shared_need': {'bytes': n, 'lines': 'a:1', **more}}, 512)
        need(512)
        for bad in ((256,), (513,), (512, {'per': {'n': 4}})):  # negctl: less, more, and a size by an argument
            with self.assertRaises(ValueError):
                need(*bad)

    def test_compare_mode_tables(self):
        """cutedsl_structs in compare mode: the committed table that is the build's passes; a table another generator
        wrote (no pins, other paths), and roles that leave a pinned write read-only, are refused."""
        dyn = '!cute.memref<bf16, gmem, align<128>, "(?{i64},2048):(2048,1)">'
        rows = [dict(self.row('mX', 16, [[0, 8]], dyn, 128), written=True), self.row('mW', 8, [[0, 8]], dyn, 16)]
        plain = [cuda_rebuild.cutedsl_param(r, 'e') for r in rows]
        facts = (rows, plain, [(0, 16), (16, 8)])
        with tempfile.TemporaryDirectory() as d:
            k = Path(d)
            (k / 'structs').mkdir()
            text = cuda_rebuild.cutedsl_fields('e', '1' * 64, *facts)
            (k / 'structs' / 'e.fields').write_text(text)
            (k / 'structs' / 'e.roles').write_text('mX.ptr readwrite\nmW.ptr read\n')
            self.assertEqual(cuda_rebuild.cutedsl_structs(k, 'e', '1' * 64, facts, False), '')
            # control: a table without pins, its paths bare, for the same entry
            (k / 'structs' / 'e.fields').write_text('field mX 0 ptr mX\nfield mW 0 ptr mW\n')
            with self.assertRaises(ValueError):
                cuda_rebuild.cutedsl_structs(k, 'e', '1' * 64, facts, False)
            # control: the build's table, but roles that make the written pointer read-only
            (k / 'structs' / 'e.fields').write_text(text)
            (k / 'structs' / 'e.roles').write_text('mX.ptr read\nmW.ptr read\n')
            with self.assertRaises(ValueError):
                cuda_rebuild.cutedsl_structs(k, 'e', '1' * 64, facts, False)

    POOL = '!cute.memref<f32, gmem, align<16>, "(?,?,?,?):(?{i64},?{i64},?{i64},1)">'

    def test_a_tensor_whose_strides_are_read(self):
        """A pool of states: its struct is the pointer, four sizes of 4 bytes and three strides of 8. The strides that the kernel reads are
        fields of the table, and the compiled code may read those bytes and no others."""
        self.assertEqual(cuda_rebuild.memref_words(self.POOL),
                         {8: (4, 'size0'), 12: (4, 'size1'), 16: (4, 'size2'), 20: (4, 'size3'), 24: (8, 'stride0'),
                          32: (8, 'stride1'), 40: (8, 'stride2')})
        rows = [self.row('g', 48, [[0, 8], [24, 8], [40, 8]], self.POOL, 16)]
        got = [cuda_rebuild.cutedsl_param(rows[0], 'e')]
        self.assertEqual(got, ['param g sptr48:24.stride0:40.stride2 16'])
        self.assertEqual(cuda_rebuild.cutedsl_struct_kind(got[0]), 'param g b48 16')
        text = cuda_rebuild.cutedsl_fields('e', '0' * 64, rows, got, [(0, 48)])
        self.assertEqual([x for x in text.splitlines() if not x.startswith('#')],
                         ['field g 0 ptr g.ptr 16 range32', 'pad g 8 8', 'pad g 16 8', 'field g 24 i64 g.stride0', 'pad g 32 8',
                          'field g 40 i64 g.stride2'])
        # A type that names no alignment has its element's: a list of i32 numbers.
        self.assertEqual(cuda_rebuild.cutedsl_param(self.row('i', 16, [[0, 8]], '!cute.memref<i32, gmem, "(?):(?{i64})">'), 'e'),
                         'param i sptr16 4')
        with self.assertRaises(ValueError):  # negctl: an element of no size
            cuda_rebuild.cutedsl_param(self.row('i', 16, [[0, 8]], '!cute.memref<index, gmem, "(?):(?{i64})">'), 'e')
        reads = lambda *at: cuda_rebuild.sass_cross_check(got, [(0, 48)], {0: set(at)})
        self.assertEqual(reads((0, 8), (24, 4), (28, 4), (40, 8)), [])
        for bad in ((32, 8), (8, 4), (20, 8), (24, 16)):  # negctl: another stride, a size, across two words
            self.assertEqual(len(reads(bad)), 1, bad)
        # The committed table is held to the manifest without a build, numbers and all; negctl: one left out, one more.
        manifest = f'param g b48 16\ncode-sha256 {"0" * 64}\nabi 0 48\n'
        with tempfile.TemporaryDirectory() as d:
            k = Path(d)
            (k / 'structs').mkdir()
            (k / 'structs' / 'e.roles').write_text('g.ptr read\n')
            for change, wrong in ((lambda x: x, 0), (lambda x: x.replace('field g 40 i64 g.stride2\n', ''), 1),
                                  (lambda x: x.replace('pad g 32 8\n', 'field g 32 i64 g.stride1\npad g 32 8\n'), 1)):
                (k / 'structs' / 'e.fields').write_text(change(text))
                self.assertEqual(len(cuda_rebuild.cutedsl_table_problems(k, 'e', manifest)), wrong)

    def test_a_stride_that_has_to_be_a_multiple(self):
        """The queries of DeepSeek-V4's index (sm90-v4-query): two strides of 8 bytes that vLLM's kernel takes as multiples of 16."""
        q = '!cute.memref<bf16, gmem, align<32>, "(?,64,128):(?{i64 div=16},?{i64 div=16},1)">'
        self.assertEqual(cuda_rebuild.memref_words(q), {8: (4, 'size0'), 16: (8, 'stride0'), 24: (8, 'stride1')})
        self.assertEqual(cuda_rebuild.cutedsl_param(self.row('q', 32, [[0, 8], [16, 8], [24, 8]], q, 32), 'e'), 'param q sptr32:16.stride0:24.stride1 32')
        for other in ('?{i32}', '?{}', '?{i64 mod=16}'):  # negctl: a number of a kind that nobody has read
            with self.assertRaises(ValueError):
                cuda_rebuild.memref_words(q.replace('?{i64 div=16},1', f'{other},1'))

    def test_refused_reads(self):
        # control: a tensor's 4-byte size, two of them at once, half a stride, bytes past the struct, a stride without the pointer, and a
        # scalar of no packed type pack as no kind
        for reads in ([[0, 8], [8, 4]], [[0, 8], [8, 8]], [[0, 8], [24, 4]], [[0, 8], [28, 8]], [[0, 8], [48, 8]], [[24, 8]]):
            with self.assertRaises(ValueError):
                cuda_rebuild.cutedsl_param(self.row('g', 48, reads, self.POOL, 16), 'e')
        with self.assertRaises(ValueError):
            cuda_rebuild.cutedsl_param(self.row('n', 2, [[0, 2]], 'i16'), 'e')


class CommittedDerivable(unittest.TestCase):
    """Every committed CUDA manifest of the tree holds exactly its derivable lines (check_derivable), and one Triton
    version records one set of math options across every kernels directory: the same text a build would write, so a
    tool change that alters a line (a new shim header, a new compiler-line word) fails here, before main, until the
    manifests are regenerated with --write."""

    def test_committed_manifests(self):
        std = Path(__file__).resolve().parents[2] / 'std'
        dirs = sorted(t.parent for t in std.glob('**/toolchains.json'))
        self.assertTrue(any(d.name == 'sm90-qwen' for d in dirs), dirs)
        tails, problems = {}, []
        for d in dirs:
            rel = d.relative_to(std / 'kernels').as_posix() if (std / 'kernels') in d.parents else d.as_posix()
            problems += [f'{rel}: {p}' for p in cuda_rebuild.check_derivable(d, tails)]
        problems += cuda_rebuild.math_disagreements(tails)
        self.assertFalse(problems, '\n'.join(problems[:20]) + f'\n({len(problems)} problems; regenerate with '
                         'cuda_rebuild.py --write)')


class PlantedSm90(unittest.TestCase):
    """The planted H100 kernels (coral/tests/planted/sm90-qualify): each is a served source under one `*_MUT_*` define, or with one
    stated change (`patch`). Its spec says who refuses it, and its manifest is what that spec and the served folder give, but for the digest and the
    `abi` lines; a changed one's is the served manifest with its name, its digest, its mark and the changed text's digest."""
    CORAL = Path(__file__).resolve().parents[2]
    FAR = CORAL / 'tests' / 'planted' / 'sm90-qualify'

    def problems(self, spec, text):
        right = spec['entry'].split('_mut_')[0]
        homes = list((self.CORAL / 'std' / 'kernels' / 'h100' / 'kernels').glob(f'*/specs/{right}.json'))
        if len(homes) != 1:
            return f'{right}: {len(homes)} served specs'
        kernels = homes[0].parents[1]
        served = json.loads(homes[0].read_text())
        if spec.get('planted') not in ('contract', 'frame', 'draw') or not spec.get('refused_with', '').strip():
            return 'does not say who refuses it and how'
        marked = [d for d in spec.get('defines', {}) if '_MUT_' in d]
        if len(marked) + ('patch' in spec) != 1 or 'patch' not in spec and len(spec['defines']) != 1:
            return 'not one planted define or change'
        own = ('entry', 'reason', 'planted', 'refused_with', 'patch' if 'patch' in spec else 'defines')
        if {k: v for k, v in spec.items() if k not in own} != {k: v for k, v in served.items() if k not in own}:
            return 'differs from the served spec in more than its fault'
        if 'patch' in spec:
            const, change = (x[0] for x in cuda_rebuild.patch_lines(spec, kernels))
            code = lambda t: f'\ncode-sha256 {cuda_rebuild.manifest_fields(t)["code-sha256"]}\n'
            right_text = (kernels / 'manifests' / f'{right}.manifest').read_text()
            lines = right_text.replace(code(right_text), code(text)).replace(f'\nentry {right}\n', f'\nentry {spec["entry"]}\n').splitlines()
            # As manifest_text writes them: the mark is the last const line, or for nvcc in its place among the sorted ones; the changed text is the
            # last provenance line.
            at = next(i for i, x in enumerate(lines) if x.startswith(('family ', 'provenance ')))
            first = next((i for i, x in enumerate(lines) if x.startswith('const ')), at)
            consts = lines[first:at] + [const]
            lines[first:at] = sorted(consts) if spec['compiler'] == 'nvcc' else consts
            lines.insert(max(i for i, x in enumerate(lines) if x.startswith('provenance ')) + 1, change)
            return None if text == '\n'.join(lines) + '\n' else 'its manifest is not the rendered one'
        params, consts, prov = cuda_rebuild.nvcc_lines(spec, kernels, json.loads((kernels / 'toolchains.json').read_text())['nvcc'])
        abi = [x for x in text.splitlines() if x.startswith('abi ')]
        want = cuda_rebuild.manifest_text(spec, cuda_rebuild.manifest_fields(text)['code-sha256'], spec['block'], spec.get('shared', 0),
                                          spec['kernel'], params, consts, prov, abi, [])
        return None if text == want else 'its manifest is not the rendered one'

    def test_the_planted_specs_build_the_served_sources(self):
        specs = {f.stem: json.loads(f.read_text()) for f in (self.FAR / 'specs').glob('*.json')}
        texts = {f.stem: f.read_text() for f in (self.FAR / 'manifests').glob('*.manifest')}
        self.assertEqual(sorted(specs), sorted(texts))
        self.assertEqual(len(specs), 22)
        for e, spec in specs.items():
            self.assertEqual(spec['entry'], e)
            self.assertIsNone(self.problems(spec, texts[e]), e)

    def test_a_struct_has_the_served_kernels_table(self):
        """A build with a struct has its table beside it: the served one with its own name and digest."""
        tables = sorted((self.FAR / 'structs').glob('*'))
        self.assertEqual([t.name for t in tables], ['fa3_fwd_hd128_bf16_paged_causal_m64_mut_scale_lost.fields'])
        right = tables[0].stem.split('_mut_')[0]
        home = self.CORAL / 'std' / 'kernels' / 'h100' / 'kernels' / 'sm90-fa3'
        sha = [cuda_rebuild.manifest_fields(p.read_text())['code-sha256'] for p in
               (home / 'manifests' / f'{right}.manifest', self.FAR / 'manifests' / f'{tables[0].stem}.manifest')]
        served = (home / 'structs' / f'{right}.fields').read_text()
        self.assertEqual(tables[0].read_text(), served.replace(right, tables[0].stem).replace(sha[0], sha[1]))

    def test_a_planted_spec_that_is_more_than_its_fault_is_refused(self):
        e = 'sample_bf16_mut_top_p_dropped'
        spec, text = json.loads((self.FAR / 'specs' / f'{e}.json').read_text()), (self.FAR / 'manifests' / f'{e}.manifest').read_text()
        for change, why in [({'planted': 'x'}, 'who refuses'), ({'refused_with': ' '}, 'who refuses'), ({'defines': {'N': 1}}, 'one planted define'), ({'patch': ['a', 'b', 'c']}, 'one planted define'),
                            ({'defines': {'A_MUT_B': 1, 'A_MUT_C': 1}}, 'one planted define'), ({'block': 512}, 'more than its fault'),
                            ({'file': 'src/broken.cu'}, 'more than its fault'), ({'entry': 'nothing_mut_x'}, '0 served specs'),
                            ({'defines': {'SAMPLE_MUT_OTHER': 1}}, 'not the rendered one')]:
            self.assertIn(why, self.problems({**spec, **change}, text) or 'nothing', change)


class NvccBehindMain(NvccFixture):
    """The shared behind-main guard in cuda_rebuild.py: an nvcc entry refuses when origin/main changed its source or a
    file under one of its spec's include directories and HEAD lacks it; `--write` with `--allow-behind-main` refuses."""

    def test_main_ahead_on_the_source_refused(self):  # negctl: a tree that predates a merged kernel fix
        self.run_tool('--write')
        sha = main_ahead(Path(self.tmp.name), 'kernels/gfx90a/src/k.hip', '// fixed on main\n')
        rc, out = self.run_tool()
        self.assertEqual(rc, 1, out)
        self.assertIn(f'kernels/gfx90a/src/k.hip: the tree lacks {sha}', out)

    def test_main_ahead_behind_a_link_refused(self):  # negctl: a shared header fixed on main; the link itself is unchanged
        self.shared_header()
        git_checkout(Path(self.tmp.name))
        sha = main_ahead(Path(self.tmp.name), 'vendor/hip_runtime.h', '// fixed\n')
        rc, out = self.run_tool('--write')
        self.assertNotEqual(rc, 0, out)
        self.assertIn(f'vendor: the tree lacks {sha}', out)

    def test_main_ahead_in_an_include_dir_refused(self):  # negctl: a shim header fixed on main
        self.run_tool('--write')
        sha = main_ahead(Path(self.tmp.name), 'kernels/sm90/include/hip/hip_runtime.h', '// fixed\n')
        rc, out = self.run_tool()
        self.assertEqual(rc, 1, out)
        self.assertIn(f'kernels/sm90/include: the tree lacks {sha}', out)

    def test_allow_behind_main_refused_with_write(self):  # negctl
        rc, out = self.run_tool('--write', '--allow-behind-main')
        self.assertEqual(rc, 2, out)
        self.assertIn('--allow-behind-main is for compare mode only', out)

    def test_read_only_git_main_sha(self):  # negctl + pass: the pool path (read-only .git, main given) in this tool
        self.run_tool('--write')
        root = Path(self.tmp.name)
        sha = main_ahead(root, 'kernels/gfx90a/src/k.hip', '// fixed on main\n')
        full = fetch_main_sha(root)
        read_only_git(self, root)
        rc, out = self.run_tool('--main-sha', full)
        self.assertEqual(rc, 1, out)
        self.assertIn(f'kernels/gfx90a/src/k.hip: the tree lacks {sha}', out)
        rc, out = self.run_tool()
        self.assertEqual(rc, 1, out)
        self.assertIn('cannot fetch origin main', out)
        rc, out = self.run_tool('--allow-behind-main')
        self.assertEqual(rc, 0, out)
        self.assertIn('which may be stale', out)

    def test_read_only_git_main_sha_not_behind_passes(self):
        self.run_tool('--write')
        root = Path(self.tmp.name)
        main_ahead(root, 'README', 'unrelated\n')
        full = fetch_main_sha(root)
        read_only_git(self, root)
        rc, out = self.run_tool('--main-sha', full)
        self.assertEqual(rc, 0, out)
        self.assertIn(f'NOTE     main is {full[:12]}', out)


class TritonLines(unittest.TestCase):
    def test_gfx90a_form(self):
        spec = {'params': {'X': '*bf16:16', 'B': None, 'M': 'i32:16', 'eps': 'fp32', 'N': 128, 'Z': '*fp32',
                           'HAS_Z': True, 'ACTIVATION': {'str': 'silu'}, 'T': 2.5}}
        params, consts = cuda_rebuild.triton_params(spec, ['X', 'B', 'M', 'eps', 'N', 'Z', 'HAS_Z', 'ACTIVATION', 'T'])
        self.assertEqual(params, ['param X ptr 16', 'param M i32 16', 'param eps f32 1', 'param Z ptr 1',
                                  'param global_scratch null 1', 'param profile_scratch null 1'])
        self.assertEqual(consts, ['const ACTIVATION "silu"', 'const B null', 'const HAS_Z true', 'const N 128',
                                  'const T 2.5'])

    def test_a_hint_of_another_word_is_refused(self):  # negctl
        for p in ('*bf16:16T', '*bf16:S16', '*bf16:16SS', '*bf16:', '*bf16:0', '*bf16:16 S', 'i32:16S', 'i64:S'):
            with self.subTest(p), self.assertRaisesRegex(ValueError, 'parameter X: hint'):
                cuda_rebuild.triton_params({'params': {'X': p}}, ['X'])

    def test_a_mark_of_32_bit_offsets_is_refused(self):  # negctl: Triton's CUDA compiler ignores it
        for p in ('*bf16:16S', '*fp32:S'):
            with self.subTest(p), self.assertRaisesRegex(ValueError, "parameter X: .*CUDA compiler ignores"):
                cuda_rebuild.triton_params({'params': {'X': p}}, ['X'])

    def test_tensor_descriptor_expands_as_triton_launches_it(self):
        # A host TensorDescriptor (vLLM 0.34 fused_moe_kernel's b_desc with USE_TMA_B) is the CUtensorMap by value,
        # then the shape (i32) and strides (i64), as Triton 3.8's expand_signature passes it: 7 PTX words for rank 3.
        spec = {'params': {'a': '*fp8e4nv:16', 'b_desc': 'tensordesc<fp8e4nv[1, 64, 128]>', 'n': 'i32:16',
                           'a_desc': None}}
        params, consts = cuda_rebuild.triton_params(spec, ['a', 'b_desc', 'n', 'a_desc'])
        self.assertEqual(params, ['param a ptr 16', 'param b_desc tmap 16', 'param b_desc_shape_0 i32 1',
                                  'param b_desc_shape_1 i32 1', 'param b_desc_shape_2 i32 1',
                                  'param b_desc_stride_0 i64 1', 'param b_desc_stride_1 i64 1',
                                  'param b_desc_stride_2 i64 1', 'param n i32 16', 'param global_scratch null 1',
                                  'param profile_scratch null 1'])
        self.assertEqual(consts, ['const a_desc null'])
        # negative control: a descriptor type outside Triton's form is refused, not guessed
        with self.assertRaises(ValueError):
            cuda_rebuild.triton_params({'params': {'d': 'tensordesc<fp8e4nv>'}}, ['d'])

    def test_tensor_descriptor_tmap_line_in_the_family_block(self):
        # The descriptor's `tmap` line: the spec's dims and strides; Triton 3.8's encoding for the rest (the block
        # reversed, u8 for e4m3, 128-byte swizzle for a 128-byte row, L2 128 bytes, zero fill), placed before `end`.
        spec = {'entry': 'k', 'params': {'a': '*fp8e4nv:16', 'b_desc': 'tensordesc<fp8e4nv[1, 64, 128]>'},
                'tmaps': {'b_desc': {'dims': '2048 1024 E', 'strides': 'packed'}},
                'family': ['dims P EM E', 'grid ceil(EM,16) 1 1', 'param b_desc tmap read fp8e4m3 row_major E',
                           'param b_desc_shape_0 i32 E', 'param b_desc_shape_1 i32 1024']}
        line = 'tmap b_desc u8 dims 2048 1024 E strides packed box 128 64 1 swizzle 128b l2 128b oob zero'
        self.assertEqual(cuda_rebuild.tmap_lines(spec), [line])
        self.assertEqual(cuda_rebuild.family_lines(spec)[-3:], ['family carry E in b_desc_shape_0 0', f'family {line} read', 'family end'])
        meta = [{'swizzle': 3, 'elem_size': 1, 'elem_type': 0, 'block_size': [1, 64, 128], 'fp4_padded': False,
                 'is_im2col': False}]
        cuda_rebuild.check_tensordesc_meta(spec, meta)
        self.assertEqual([cuda_rebuild.triton_swizzle(b) for b in (128, 256, 64, 96, 32, 16)], [128, 128, 64, 32, 32, 0])
        # negative controls: a descriptor without its tmaps entry, a dims list of the wrong rank, a family that also
        # states the rendered line, and a compile that encodes another swizzle or block are refused
        with self.assertRaises(ValueError):
            cuda_rebuild.tmap_lines({'params': spec['params']})
        with self.assertRaises(ValueError):
            cuda_rebuild.tmap_lines({**spec, 'tmaps': {'b_desc': {**spec['tmaps']['b_desc'], 'dims': '2048 1024'}}})
        with self.assertRaises(ValueError):
            cuda_rebuild.family_lines({**spec, 'family': spec['family'] + [line]})
        for bad in ({'swizzle': 2}, {'block_size': [1, 128, 128]}, {'is_im2col': True}):
            with self.assertRaises(ValueError):
                cuda_rebuild.check_tensordesc_meta(spec, [{**meta[0], **bad}])
        with self.assertRaises(ValueError):
            cuda_rebuild.check_tensordesc_meta(spec, None)

    def test_recorded_math(self):  # the compiler line's tail as math_options writes it, nothing else
        for tail, ok in (('ftz on fp-fusion on', True), ('fp-fusion off', True), ('ftz on', True), ('', False),
                         ('fp-fusion on ftz on', False), ('ftz maybe', False), ('ftz on ftz on', False),
                         ('fast on', False), ('ftz', False), ('ftz onfp-fusion on', False)):
            self.assertEqual(cuda_rebuild.recorded_math(tail), ok, tail)

    def test_ptx_param_count(self):
        ptx = '.visible .entry k(\n .param .u64 .ptr .global .align 1 k_param_0,\n .param .f32 k_param_1\n)\n{ ret; }'
        self.assertEqual(cuda_rebuild.ptx_param_count(ptx, 'k'), 2)

    def test_math_options_come_from_the_options_object(self):
        # The recorded ftz and fp-fusion are the options object's own attributes (what the build passed to
        # triton.compile); an attribute the Triton lacks is not recorded (kernel-verifiers then reads the line as
        # unrecorded), and nothing else of the object (its library paths) is.
        class Opts:
            enable_reflect_ftz, enable_fp_fusion, extern_libs = True, False, (('libdevice', '/somewhere/libdevice.bc'),)

        class Older:
            enable_fp_fusion = True

        self.assertEqual(cuda_rebuild.math_options(Opts()), [['ftz', 'on'], ['fp-fusion', 'off']])
        self.assertEqual(cuda_rebuild.math_options(Older()), [['fp-fusion', 'on']])
        line = cuda_rebuild.triton_compiler_line('3.8.0', {'num_warps': 4, 'num_stages': 2}, [['ftz', 'on'], ['fp-fusion', 'on']])
        self.assertEqual(line, 'provenance compiler triton 3.8.0 warps 4 stages 2 line-info off ftz on fp-fusion on')
        self.assertEqual(cuda_rebuild.triton_compiler_line('3.8.0', {'num_warps': 1, 'num_stages': 3}, []),
                         'provenance compiler triton 3.8.0 warps 1 stages 3 line-info off')


class WheelPin(unittest.TestCase):
    """A stand-in wheel and its install: `files_digest` of the wheel's RECORD equals the install's, though pip added
    .pyc files, a launcher script and its own dist-info files; an installed file edited after install is refused."""
    FILES = {'triton/__init__.py': b'x = 1\n', 'triton/backends/ptxas': b'\x7fELF ptxas',
             'triton-3.6.0.dist-info/METADATA': b'Name: triton\n'}

    @staticmethod
    def row(path: str, b: bytes) -> str:
        import base64
        h = base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b'=').decode()
        return f'{path},sha256={h},{len(b)}'

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rec = ''.join(self.row(p, b) + '\n' for p, b in self.FILES.items()) + 'triton-3.6.0.dist-info/RECORD,,\n'
        self.whl = self.root / 'triton-3.6.0-py3-none-any.whl'
        with zipfile.ZipFile(self.whl, 'w') as z:
            for p, b in self.FILES.items():
                z.writestr(p, b)
            z.writestr('triton-3.6.0.dist-info/RECORD', rec)
        # A venv's layout, so pip's launcher script (`../../../bin/proton` from site-packages) stays inside it.
        site = self.root / 'venv/lib/python3.12/site-packages'
        extra = {'triton/__pycache__/__init__.cpython-312.pyc': b'pyc', 'triton-3.6.0.dist-info/INSTALLER': b'pip\n',
                 '../../../bin/proton': b'#!/venv/bin/python\n'}
        for p, b in {**self.FILES, **extra}.items():
            f = (site / p).resolve()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b)
        # pip's RECORD: the wheel's rows, its additions, in its own order
        rows = [self.row(p, b) for p, b in {**extra, **self.FILES}.items()] + ['triton-3.6.0.dist-info/RECORD,,']
        (site / 'triton-3.6.0.dist-info' / 'RECORD').write_text('\n'.join(rows) + '\n')
        self.site = site

    def tearDown(self):
        self.tmp.cleanup()

    def python(self) -> str:
        """An interpreter whose site directory is the stand-in one (importlib.metadata finds the dist-info there)."""
        import sys
        py = self.root / 'py'
        py.write_text(f'#!/bin/sh\nexec {sys.executable} -I -c "import sys; sys.path.insert(0, {str(self.site)!r}); '
                      'exec(sys.argv[-1])" "$@"\n')
        py.chmod(0o755)
        return str(py)

    def installed(self) -> str:
        return cuda_rebuild.triton_files(self.python())

    def test_install_equals_wheel(self):
        w, f = cuda_rebuild.wheel_files(self.whl)
        self.assertEqual(w, hashlib.sha256(self.whl.read_bytes()).hexdigest())
        self.assertEqual(self.installed(), f)

    def test_edited_install_refused(self):  # negctl: an installed file that is not the wheel's
        (self.site / 'triton' / 'backends' / 'ptxas').write_bytes(b'\x7fELF other')
        with self.assertRaises(ValueError) as e:
            self.installed()
        self.assertIn('differs from its RECORD row', str(e.exception))

    def test_a_triton_with_the_mark_outside_its_amd_backend_refused(self):  # negctl: a later version, its CUDA side
        def write(path, text):
            f = self.site / 'triton' / path
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
        write('backends/amd/compiler.py', 'ret += [["tt.pointer_range", 32]]\n')
        write('backends/nvidia/compiler.py', 'pass\n')
        cuda_rebuild.check_pointer_range(self.python(), '3.6.0')
        for path in ('backends/nvidia/compiler.py', 'backends/compiler.py'):
            with self.subTest(path):
                write(path, 'attr = "tt.pointer_range"\n')
                with self.assertRaisesRegex(ValueError, f'Triton 3.9.0 names pointer_range in {path}, outside'):
                    cuda_rebuild.check_pointer_range(self.python(), '3.9.0')
                write(path, 'pass\n')



class BlockText(unittest.TestCase):
    def test_list_block_is_written_as_its_shape(self):
        self.assertEqual(cuda_rebuild.block_text(256), '256')
        self.assertEqual(cuda_rebuild.block_text([32, 8]), '32x8')
        self.assertEqual(cuda_rebuild.block_text([32, 8, 1]), '32x8x1')

    def test_bad_list_block_refused(self):  # negctl: an empty, zero or 4D block is no launch shape
        for bad in ([], [32, 0], [1, 2, 3, 4], [32, '8']):
            with self.assertRaises(ValueError):
                cuda_rebuild.block_text(bad)


class FamilyForm(unittest.TestCase):
    MAP = 'tmap a u8 dims 64 rows strides packed box 64 min(16,rows) swizzle 64b l2 128b'
    SPEC = {'entry': 'k', 'target': 'cuda:90a:32', 'cluster': [2, 1, 1],
            'family': ['dims rows', 'grid 132 1 1', 'param a tmap write fp8e4m3 row_major mul(rows,64)', 'param m u32 rows',
                       'param x blob 80', MAP]}
    PARAMS = ['param a b128 1', 'param m u32 1', 'param x b80 1']

    def text(self, old='', new='', params=None, more=()):
        """The manifest with `old` made `new` in the family block, and the lines `more` behind it."""
        self.assertTrue(not old or any(old in x for x in self.SPEC['family']), old)
        spec = {**self.SPEC, 'family': [x.replace(old, new) if old else x for x in self.SPEC['family']] + list(more)}
        return cuda_rebuild.manifest_text(spec, 'ab' * 32, 256, 1024, 'sym', params or self.PARAMS, ['const C 1'],
                                          ['provenance source x 00'], ['abi 0 128'])

    def test_the_block_stands_beside_the_param_lines_and_states_none(self):
        lines = self.text().splitlines()
        self.assertIn('cluster 2 1 1', lines)
        self.assertEqual(lines[-11:], ['param a tmap 16', 'param m u32 1', 'param x b80 1', 'const C 1', 'family dims rows',
                                       'family grid 132 1 1', 'family carry rows in m 0', f'family {self.MAP} write', 'family end',
                                       'provenance source x 00', 'abi 0 128'])
        self.assertFalse([x for x in lines if x.startswith('family param ')])

    def test_the_block_names_the_parameters_of_the_build(self):  # negctl: one gone, one too many, another order, name or kind
        for params in (self.PARAMS[:2], [*self.PARAMS, 'param n i32 1'], self.PARAMS[::-1], ['param b b128 1', *self.PARAMS[1:]]):
            with self.assertRaisesRegex(ValueError, 'the family block states the parameters'):
                self.text(params=params)
        for i, line in ((0, 'param a ptr 16'), (0, 'param a b112 1'), (1, 'param m u64 1'), (1, 'param m i32 1'), (2, 'param x b96 1'), (2, 'param x ptr 16')):
            with self.assertRaisesRegex(ValueError, 'the family block says .*, the build'):
                self.text(params=[*self.PARAMS[:i], line, *self.PARAMS[i + 1:]])

    def test_a_param_line_of_two_words_is_refused(self):  # negctl: it would leave the build's lines after it to the wrong words
        for more in ('param y', 'param a'):
            with self.subTest(more), self.assertRaisesRegex(ValueError, 'the family block states the parameters'):
                self.text(more=[more])

    def test_a_triton_entrys_formats_are_those_that_it_is_compiled_for(self):  # negctl: another format in the block alone, or in the type alone
        types = {'x': '*bf16:16', 's': '*fp32:16S', 'c': '*fp8e4nv', 'i': '*i32:16', 'n': 'i32', 'd': 'tensordesc<fp8e4nv[1, 128, 128]>'}
        block = ['param x buf write bf16 contiguous n', 'param s buf read f32 contiguous n', 'param c buf read fp8e4m3 contiguous n',
                 'param i buf read i32 contiguous n', 'param n i32 n', 'param d tmap read fp8e4m3 row_major n']
        lines = ['param x ptr 16', 'param s ptr 16', 'param c ptr 1', 'param i ptr 16', 'param n i32 1', 'param d tmap 16']
        rendered = lambda types, block: cuda_rebuild.family_params({'entry': 'k', 'compiler': 'triton', 'params': types, 'family': block}, lines)
        self.assertEqual(rendered(types, block), lines)
        for i, old, new in ((0, 'bf16', 'f32'), (1, 'f32', 'bf16'), (2, 'fp8e4m3', 'u8'), (3, 'i32', 'f32'), (5, 'fp8e4m3', 'bf16'), (1, ' f32 contiguous n', '')):
            with self.subTest(block[i], new=new), self.assertRaisesRegex(ValueError, 'the family block says param .*, the spec types it'):
                rendered(types, [*block[:i], block[i].replace(old, new), *block[i + 1:]])
        for name, other in (('s', '*bf16:16'), ('x', 'bf16'), ('i', '*i64:16'), ('d', 'tensordesc<bf16[1, 128, 128]>')):
            with self.subTest(name, other=other), self.assertRaisesRegex(ValueError, f'param {name} .*, the spec types it'):
                rendered({**types, name: other}, block)

    def test_a_map_says_its_use_once_and_has_the_declared_element(self):
        for old, new, why in (('tmap write fp8e4m3', 'tmap fp8e4m3', 'its use, read or write'), ('tmap write', 'tmap both', 'its use, read or write'),
                              ('l2 128b', 'l2 128b read', 'its use, read or write'), ('l2 128b', 'l2 128b in x 0', 'its use, read or write'),
                              ('tmap a u8', 'tmap a bf16', 'element bf16, its param line declares fp8e4m3'), ('write fp8e4m3', 'write f64', 'declares f64'),
                              ('tmap a u8', 'tmap b u8', 'no parameter of this name')):
            with self.subTest(new), self.assertRaisesRegex(ValueError, why):
                self.text(old, new)
        inside = self.MAP.replace('tmap a', 'tmap x.d') + ' in x 0'
        self.assertIn(f'family {inside} read\n', self.text(more=[f'{inside} read']))
        for use in ('', ' reads', ' read 0'):
            with self.subTest(use), self.assertRaisesRegex(ValueError, 'no parameter of this name, and no `in PARAM OFFSET read`'):
                self.text(more=[inside + use])
        with self.assertRaisesRegex(ValueError, 'b is a tensor map without a tmap line'):
            self.text(params=[*self.PARAMS, 'param b b128 1'], more=['param b tmap read bf16 row_major 64'])

    def test_one_argument_holds_each_size_of_a_map(self):  # negctl: none, two numbers, a number and a struct's field
        self.assertIn('family carry rows in x 8\n', self.text('u32 rows', 'u32 4', more=['carry rows in x 8']))
        with self.assertRaisesRegex(ValueError, '0 arguments hold the size rows of a, not one'):
            self.text('u32 rows', 'u32 4')
        for more, params in (('param n i64 rows', ['param n i64 1']), ('carry rows in x 8', [])):
            with self.subTest(more), self.assertRaisesRegex(ValueError, '2 arguments hold the size rows of a, not one'):
                self.text(params=[*self.PARAMS, *params], more=[more])

    def test_bad_family_or_cluster_refused(self):  # negctl: an empty family, an early end, a 2-axis or zero cluster
        for spec in ({**self.SPEC, 'family': []}, {**self.SPEC, 'family': ['end', 'dims rows']},
                     {**self.SPEC, 'cluster': [2, 1]}, {**self.SPEC, 'cluster': [0, 1, 1]}):
            with self.assertRaises(ValueError):
                cuda_rebuild.manifest_text(spec, 'ab' * 32, 256, 0, 'sym', [], [], [], [])

    def test_no_family_keeps_the_plain_form(self):
        spec = {'entry': 'k', 'target': 'cuda:90a:32'}
        t = cuda_rebuild.manifest_text(spec, 'ab' * 32, 256, 0, 'sym', ['param a ptr 16'], [], [], [])
        self.assertIn('param a ptr 16', t.splitlines())
        self.assertNotIn('cluster', t)


class PdlLine(unittest.TestCase):
    def text(self, pdl, params=('param num_splits ptr 16', 'param o ptr 16')):
        spec = {'entry': 'k', 'target': 'cuda:90a:32', 'pdl': pdl}
        return cuda_rebuild.manifest_text(spec, 'ab' * 32, 256, 0, 'sym', list(params), [], [], [])

    def test_pdl_forms_are_written(self):
        self.assertIn('pdl wait-first trigger-after-wait', self.text('wait-first  trigger-after-wait').splitlines())
        self.assertIn('pdl wait-first-after num_splits', self.text('wait-first-after num_splits').splitlines())
        fam = {'entry': 'k', 'target': 'cuda:90a:32', 'family': ['param ns buf read i32 contiguous 4'],
               'pdl': 'wait-first-after ns'}
        self.assertIn('pdl wait-first-after ns', cuda_rebuild.manifest_text(fam, 'ab' * 32, 256, 0, 's', ['param ns ptr 16'], [], [], []))

    def test_pdl_name_may_be_a_struct_pointer_field(self):  # FlashMLA combine reads params.num_splits_ptr early
        import tempfile as tf
        with tf.TemporaryDirectory() as d:
            k = Path(d)
            (k / 'structs').mkdir()
            (k / 'structs' / 'k.fields').write_text('# head\nfield params 0 i32 params.b\nfield params 104 ptr params.num_splits_ptr\n')
            fields = cuda_rebuild.struct_ptr_paths(k, 'k')
            self.assertEqual(fields, ['params.num_splits_ptr'])
            spec = {'entry': 'k', 'target': 'cuda:90a:32', 'pdl': 'wait-first-after params.num_splits_ptr'}
            text = cuda_rebuild.manifest_text(spec, 'ab' * 32, 256, 0, 's', ['param params b136 1'], [], [], [], fields)
            self.assertIn('pdl wait-first-after params.num_splits_ptr', text.splitlines())
            for bad in ('wait-first-after params.b', 'wait-first-after params.lse'):  # negctl: a scalar, no such field
                with self.assertRaises(ValueError):
                    cuda_rebuild.manifest_text(dict(spec, pdl=bad), 'ab' * 32, 256, 0, 's', ['param params b136 1'], [], [], [], fields)
            self.assertEqual(cuda_rebuild.struct_ptr_paths(k, 'none'), [])

    def test_bad_pdl_refused(self):  # negctl: an unknown form, a name that is no parameter, a non-string
        for bad in ('eager', 'wait-first-after', 'wait-first-after lse', ['wait-first']):
            with self.assertRaises(ValueError):
                self.text(bad)


class CuteDslWrites(unittest.TestCase):
    """The pointers a CuTe-DSL object writes through (cutedsl_worker.pointer_writes over its PTX), the `.fields` table
    that pins them (cutedsl_fields) and the roles check against it (roles_problems), on stand-in PTX and on the
    committed sm90-fi-norm tables."""
    PTX = """.visible .entry k(
	.param .align 8 .b8 k_param_0[16],
	.param .align 8 .b8 k_param_1[16],
	.param .align 64 .b8 k_param_2[128]
)
{
	ld.param.b64 	%rd1, [k_param_0];
	ld.param.b64 	%rd2, [k_param_1];
	mov.u32 	%r1, %smid;
	mul.wide.u32 	%rd3, %r1, 128;
	add.s64 	%rd4, %rd2, %rd3;
	ld.global.b32 	%r2, [%rd1];
	st.global.v2.b64 	[%rd4], {%rd5, %rd6};
	cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%rd1, {%r1, %r1, %r1}], [%r2];
	ret;
}"""

    @staticmethod
    def worker():
        import importlib.util
        spec = importlib.util.spec_from_file_location('cutedsl_worker', Path(__file__).with_name('cutedsl_worker.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_store_through_a_pointer_is_a_write(self):
        w = self.worker()
        # param_1's pointer, offset by %smid x 128, is a store address; param_0 is only loaded from and is a TMA
        # store's descriptor address, which the store reads.
        self.assertEqual(w.pointer_writes(self.PTX, ['k_param_0', 'k_param_1']), ['k_param_1'])

    def test_a_store_behind_a_comment_is_a_write(self):
        """The DSL sets comments between instructions (`// end inline asm`): none hides the one behind it. vLLM's kernel for the index's queries lost a store so."""
        w = self.worker()
        for line in ('add.s64 	%rd4, %rd2', 'st.global.v2.b64'):
            told = self.PTX.replace(line, '// end inline asm; and more\n\t' + line)
            self.assertNotEqual(told, self.PTX)
            self.assertEqual(w.pointer_writes(told, ['k_param_0', 'k_param_1']), ['k_param_1'], line)

    def test_a_tensor_whose_strides_are_read_is_asked_for_its_writes(self):  # negctl: one that no load names the pointer of
        w = self.worker()
        row = lambda name, reads, ty='!cute.memref<f32, gmem>': {'pname': name, 'reads': reads, 'type': ty}
        rows = [row('k_param_0', [(0, 8)]), row('k_param_1', [(0, 8), (24, 8), (32, 8)]), row('k_param_2', [(24, 8)]),
                row('k_param_3', []), row('k_param_4', 'whole', '!cute_nvgpu.atom.non_exec_tiled_tma_load'), row('k_param_5', [(0, 8)], 'i64')]
        self.assertEqual(w.tensor_pointers(rows), ['k_param_0', 'k_param_1'])
        self.assertEqual(w.pointer_writes(self.PTX, w.tensor_pointers(rows)), ['k_param_1'])

    def test_escaping_pointer_refused(self):  # negctl: a pointer stored as a value, or passed to a call
        w = self.worker()
        spilled = self.PTX.replace('ret;', 'st.local.b64 	[%rd9], %rd1;\n\tret;')
        with self.assertRaises(ValueError):
            w.pointer_writes(spilled, ['k_param_0', 'k_param_1'])
        called = self.PTX.replace('ret;', 'call.uni f, (%rd2);\n\tret;')
        with self.assertRaises(ValueError):
            w.pointer_writes(called, ['k_param_0', 'k_param_1'])

    ROWS = [{'written': False}, {'written': True}, {'written': False}]
    PLAIN = ['param g_alpha sptr16 16', 'param g_tensormaps sptr16 128', 'param tma_tensor_q pad12 1']

    def test_fields_pin_the_writes(self):
        text = cuda_rebuild.cutedsl_fields('e', 'ab' * 32, self.ROWS, self.PLAIN, [(0, 16), (16, 16), (32, 12)])
        lines = text.splitlines()
        self.assertIn('# pin writes g_tensormaps.ptr', lines)
        self.assertIn('field g_tensormaps 0 ptr g_tensormaps.ptr 128 range32', lines)
        # every byte past the first word is stated too, in the bytes' order: a pad for each 8 of them, and for fewer
        self.assertEqual([x for x in lines if x.startswith('pad')], ['pad g_alpha 8 8', 'pad g_tensormaps 8 8', 'pad tma_tensor_q 0 8',
                                                                      'pad tma_tensor_q 8 4'])

    def test_a_size_of_a_map_is_a_number_of_the_struct_behind_it(self):
        """The rows of a tensor map come from the struct of the tensor behind it, which the kernel never reads: the spec says at which byte,
        and the table has a number there and pads around it."""
        abi = [(0, 16), (16, 16), (32, 12)]
        at = lambda spec: [x for x in cuda_rebuild.cutedsl_fields('e', 'ab' * 32, self.ROWS, self.PLAIN, abi, cuda_rebuild.carried_words(
            {'entry': 'e', 'family': [spec, 'end']})).splitlines() if ' tma_tensor_q ' in x]
        self.assertEqual(at('carry rows in tma_tensor_q 4'),
                         ['pad tma_tensor_q 0 4', 'field tma_tensor_q 4 i32 tma_tensor_q.rows', 'pad tma_tensor_q 8 4'])
        self.assertEqual(at('carry rows in tma_tensor_q 0')[0], 'field tma_tensor_q 0 i32 tma_tensor_q.rows')
        # Before a number far behind too no pad is longer than the numbers, to which the struct is aligned.
        self.assertEqual(at('carry rows in tma_tensor_q 8'),
                         ['pad tma_tensor_q 0 4', 'pad tma_tensor_q 4 4', 'field tma_tensor_q 8 i32 tma_tensor_q.rows'])
        for bad in ('tma_tensor_q 2', 'tma_tensor_q 12', 'g_alpha 8', 'nobody 0'):  # negctl: half a number, one past the end, a struct whose pointer is read, none
            with self.assertRaises(ValueError):
                at(f'carry rows in {bad}')

    def test_roles_must_declare_every_written_pointer(self):
        fields = cuda_rebuild.cutedsl_fields('e', 'ab' * 32, self.ROWS, self.PLAIN, [(0, 16), (16, 16), (32, 12)])
        good = 'g_alpha.ptr read\ng_tensormaps.ptr readwrite\n'
        self.assertEqual(cuda_rebuild.roles_problems(fields, good), [])
        self.assertEqual(cuda_rebuild.roles_problems(fields, 'g_tensormaps.ptr opt:write\n'), [])
        # negctl: the write role missing, a read role, a path that is no pointer field
        for bad in ('g_alpha.ptr read\n', 'g_tensormaps.ptr read\n', good + 'tma_tensor_q read\n'):
            self.assertTrue(cuda_rebuild.roles_problems(fields, bad), bad)

    def test_committed_tables(self):
        """Every committed CuTe-DSL table's roles declare each pointer its object writes through; the planted
        control is fi_cute_fused_add_rmsnorm_wb1_bf16_h2048's roles without the mR.ptr line (the residual it writes)."""
        root = Path(__file__).resolve().parents[2] / 'std' / 'kernels' / 'h100' / 'kernels'
        tables = sorted(t for t in root.glob('*/structs/*.fields') if '# pin writes' in t.read_text())
        self.assertTrue(any(t.parent.parent.name == 'sm90-fi-norm' for t in tables))
        for t in tables:
            roles = t.with_suffix('.roles')
            self.assertEqual(cuda_rebuild.roles_problems(t.read_text(), roles.read_text() if roles.exists() else ''),
                             [], t)
        fused = root / 'sm90-fi-norm' / 'structs' / 'fi_cute_fused_add_rmsnorm_wb1_bf16_h2048'
        planted = ''.join(x for x in fused.with_suffix('.roles').read_text().splitlines(True)
                          if not x.startswith('mR.ptr'))
        self.assertEqual(cuda_rebuild.roles_problems(fused.with_suffix('.fields').read_text(), planted),
                         ['mR.ptr: the object writes through it, the roles file says nothing'])


class CuteDslTables(unittest.TestCase):
    """Each committed CuTe-DSL field table is exactly cutedsl_fields' text for its manifest (check_derivable, no build):
    the planted controls are fi-norm's table in another field-table format (no pins, bare paths), which
    compare mode refuses, and a table whose pinned digest is not the manifest's."""

    def test_other_format_and_stale_digest_refused(self):
        import shutil
        src = Path(__file__).resolve().parents[2] / 'std' / 'kernels' / 'h100' / 'kernels' / 'sm90-fi-norm'
        e = 'fi_cute_rmsnorm_wb1_bf16_h2048'
        with tempfile.TemporaryDirectory() as tmp:
            k = Path(tmp) / 'sm90-fi-norm'
            shutil.copytree(src, k)
            self.assertEqual([p for p in cuda_rebuild.check_derivable(k) if e in p], [])
            table = k / 'structs' / f'{e}.fields'
            good = table.read_text()
            table.write_text('# ' + e + ': its by-value CuTe tensor structs. GENERATED\n'
                             'field mX 0 ptr mX\nfield mW 0 ptr mW\nfield mY 0 ptr mY\n')
            self.assertTrue([p for p in cuda_rebuild.check_derivable(k) if e in p and 'cutedsl_fields' in p])
            digest = cuda_rebuild.manifest_fields((k / 'manifests' / f'{e}.manifest').read_text())['code-sha256']
            table.write_text(good.replace(digest, '0' * 64))
            self.assertTrue([p for p in cuda_rebuild.check_derivable(k) if e in p and 'cutedsl_fields' in p])
            table.unlink()
            self.assertTrue([p for p in cuda_rebuild.check_derivable(k) if e in p and 'no ' in p])

    def test_the_params_beside_a_family_block_are_the_rendered_ones(self):  # negctl: a map left as the 128 bytes that the build shows
        import shutil
        src = Path(__file__).resolve().parents[2] / 'std' / 'kernels' / 'h100' / 'kernels' / 'sm90-fi-norm'
        e = 'fi_cute_rmsnorm_wb1_bf16_h2048'
        with tempfile.TemporaryDirectory() as tmp:
            k = Path(tmp) / 'sm90-fi-norm'
            shutil.copytree(src, k)
            spec, text = k / 'specs' / f'{e}.json', k / 'manifests' / f'{e}.manifest'
            lines = text.read_text().splitlines()
            at = max(i for i, x in enumerate(lines) if x.startswith('param ')) + 1
            word = lambda kind: {'ptr': 'buf read bf16'}.get(kind, f'blob {kind[1:]}' if kind[0] == 'b' else kind)
            block = [f'param {x.split()[1]} {word(x.split()[2])}' for x in lines if x.startswith('param ')]
            block += ['param m tmap read bf16 row_major 64', 'tmap m bf16 dims 64 1 strides packed box 64 1 swizzle 64b l2 128b']
            spec.write_text(json.dumps({**json.loads(spec.read_text()), 'family': block}))
            family = [f'family {block[-1]} read', 'family end']
            for param, found in (('param m tmap 16', []), ('param m b128 1', [f'{e}: params'])):
                text.write_text('\n'.join([*lines[:at], param, *family, *lines[at:]]) + '\n')
                self.assertEqual([p.split(' [')[0] for p in cuda_rebuild.check_derivable(k) if e in p and 'cutedsl_fields' not in p], found)


if __name__ == '__main__':
    unittest.main()
