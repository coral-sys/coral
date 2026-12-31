#!/usr/bin/env python3
"""Rebuild every gfx90a code object of a kernels directory from its spec and refuse any digest mismatch.

    python3 -I gfx90a_rebuild.py OUT [--kernels DIR] [--entries DIR] [--hipcc ROCM_DIR ...] [--triton VERSION=PYTHON ...]
                                     [--image-tree NAME=DIR ...] [--write | --abi] [ENTRY ...]

For each `specs/<entry>.json` under DIR (default: the Qwen3.6 gfx90a kernels,
coral/std/kernels/mi210/kernels/gfx90a) it checks the source's SHA-256 against the spec, rebuilds the object with the
compiler its manifest records, and compares it with the pin (`--write` instead writes the manifest, below). Writes
OUT/<entry>.hsaco and OUT/SHA256SUMS (matching objects only); prints one line per entry (with both digests below);
exits 1 if any entry mismatches or fails. `--entries DIR2` takes `specs/` and `manifests/` from DIR2 instead, the
sources and `toolchains.json` still from DIR: the kernels that are broken on purpose, for `qualify`'s controls
(coral/tests/planted/gfx90a-qualify), are built from the served kernels' own sources.

The pin: a manifest with a `code-text-sha256` line is gated on the SHA-256 of the object's `.text` section (the
instruction stream), and its `code-sha256` (the whole file) is the object's identity only, reported when it differs.
Objects that differ only outside `.text` (Triton's debug sections name the compiler's install path) are the same code.
A manifest without the line is gated on `code-sha256`.
`python3 -I gfx90a_rebuild.py --text-of OBJ ...` prints each object's `.text` SHA-256 (to compare with another
build, for example vLLM's cached object).

- hipcc entries: the manifest's `provenance compiler hipcc <version> <flags>` line (with `--write`, the spec's), run
  as `hipcc <flags> <source>` with the ROCM_DIR whose hipcc reports <version> (`--hipcc` may be given once per ROCm
  release, for example 6.4.1 and 7.1 for vLLM's skinny GEMM, which needs 7.1's type-generic DPP builtin; default
  /opt/rocm-6.4.1) alone on PATH, ROCM_PATH and HIP_PATH, and no LD_LIBRARY_PATH (a ROCm install found on the caller's
  paths changes the device compiler); `hipcc --version` must report <version>.
- Image include trees: a hipcc spec's `image_trees` (`name`, `image`: a digest-pinned build image, `path`: the tree
  inside it) are include trees read from that image, never copied into git. The build host passes its copy with
  `--image-tree NAME=DIR`; the compiler line records `-I{image:NAME}`, and the manifest records one `provenance
  image-tree` line per tree: the sha256 over the headers the build actually read from it (the device preprocessing's
  file list, each file's path and sha256) and their count. Compare mode recomputes it and refuses any difference.
- Triton entries: compiled by `triton.compile` for the spec's target in the interpreter named for the manifest's
  Triton version (with `--write`, the spec's `triton`; `--triton 3.6.0=/path/python`), in its own process with a
  fresh cache and no caller `TRITON_*` setting. The interpreter's install must be the wheel DIR/toolchains.json pins
  for that version, checked exactly as cuda_rebuild.py checks it (its `triton_files`, reused here): every file the
  wheel ships is read back and must match its RECORD row, and the digest of the wheel's own file list must be the
  pin's `files`, else every entry of that version is refused. Pip's additions (`.pyc` files, launcher scripts such as
  `bin/proton`, whose shebang names the venv, and its install records) are not counted, so any fresh install of the
  pinned wheel passes. A Triton spec's `params` are each a type such as `*bf16:16`,
  `fp32`, `i32`, a constexpr value, `{"dtype": ...}`, `{"str": ...}`, or `one`.

`--write` (re)writes each built entry's manifest from its spec instead of comparing, for a new entry (generated files
are never hand-written). The compiler comes from the spec, not the manifest: hipcc `--genco --offload-arch=gfx90a
--no-gpu-bundle-output -cuid=<entry> -O3` and one `-D<name>=<value>` per spec `defines` key in spec order, with the
spec's `hipcc` version (default 6.4.43483-a187df25c; it must be a toolchains.json hipcc key); Triton at the spec's
`triton` version (required). The manifest: symbol (the spec's `kernel` for hipcc, the compiled name for Triton),
`target hip:gfx90a:64`, `code-sha256`, `code-text-sha256` for a Triton spec naming `vllm_object_sha256` (an entry
whose instruction stream is checked against vLLM's object), block (the spec's for hipcc, warps x 64 for Triton),
dynamic shared memory (the spec's `shared`, default 0, for hipcc; the compiled value for Triton), the arguments in
order (hipcc: the spec's `params` list of [name, type, divisibility], refused when absent; Triton: `ptr` for a
pointer, `f32`/`i32`/`i64` for a scalar, its divisibility or 1, `range32` for an `S` hint, then Triton's two null
scratch pointers), the compile-time constants (hipcc: the defines in spec order; Triton: sorted by name) and the
provenance lines the build itself establishes: the source digest, each local header the source includes by
`#include "..."` (hipcc), the compiler line, and for Triton the toolchains.json `files` pin the install was checked
against, as `triton-files-sha256`. Lines that record facts outside the build (`triton-cache-key`,
`triton-record-sha256`, `environment`, `image`, `build`, `vllm-control`) are not written, so
rewriting an existing manifest with `--write` drops them: run it only for new entries, named on the command line
(`--write ENTRY ...`), never over the committed ones.

`--abi` adds the `abi` lines (the binary's parameter offsets and sizes, `family.abi_lines`, which boot's ABI check
compares with the `param` lines) to committed manifests that lack them, keeping every other line: each entry is
built and compared exactly as in compare mode, and only an object that matches its pin gives its `abi` lines, appended
at the end of the committed manifest, where `--write` puts them. Refused, writing nothing: a manifest whose object does
not match its pin, one with no `param` line, one whose `param` lines do not pack to the binary's parameters (the
sizes boot's check reads: 8 bytes for `ptr`, `null`, `i64`, `u64`; 4 for `i32`, `u32`, `f32`, `bool`, which may be a
1-byte parameter; n for `b<n>`), and one that already states different `abi` lines; one already stating these lines
is left as it is. Like `--write`,
`--abi` never builds from a tree behind main.

Behind-main guard (every build, both modes): before an entry builds, `git fetch origin main` (a failed fetch refuses:
never a stale origin/main) and refuse unless HEAD contains every origin/main commit that touched the entry's source or
the local headers and directories it reads (a cherry-pick of it in HEAD counts: its `-x` trailer, or an equal patch-id),
naming each missing commit and its path (merge main first). Compare mode
may pass `--allow-behind-main` to warn and go on (reproducing an old pin); `--write` with it is refused.
A run that already fetched main and cannot fetch (the build pool mounts the checkout's .git read-only) passes main's
sha as `--main-sha SHA` or in `CORAL_MAIN_SHA`: the guard then compares against that commit and fetches nothing. With
no fetch and no sha, `--allow-behind-main` compares against the local origin/main as it stands, or skips the check
when there is none, warning either way; without it the build is refused.

Compiler pin for cross-lane float moves (both modes, before any build): an entry whose source calls
`__builtin_amdgcn_mov_dpp` is refused unless its compiler is hipcc 7.1 or later (DPP_MIN_HIPCC). Older hipcc lowers the
builtin on a float through an integer conversion and truncates vLLM's wvSplitK partial sums.

Stdlib only in this process. Negative control: `--plant ENTRY` flips one byte of that entry's rebuilt object before
the comparison, so the run must report it as a mismatch (tests: test_gfx90a_rebuild.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family import FamilyError, abi_lines  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DEFAULT_KERNELS = REPO / 'coral/std/kernels/mi210/kernels/gfx90a'
DTYPES = {'bf16': 'bfloat16', 'fp16': 'float16', 'fp32': 'float32'}
TARGET = 'hip:gfx90a:64'
DEFAULT_HIPCC = '6.4.43483-a187df25c'
SCALARS = {'fp32': 'f32', 'i32': 'i32', 'i64': 'i64'}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def elf_section(b: bytes, name: str):
    """The bytes of section `name` of 64-bit little-endian ELF `b` (None when it has no such section)."""
    if len(b) < 64 or b[:4] != b'\x7fELF' or b[4] != 2 or b[5] != 1:
        raise ValueError('not a 64-bit little-endian ELF object')
    shoff, shentsize, shnum, shstrndx = (int.from_bytes(b[0x28:0x30], 'little'), int.from_bytes(b[0x3A:0x3C], 'little'),
                                         int.from_bytes(b[0x3C:0x3E], 'little'), int.from_bytes(b[0x3E:0x40], 'little'))

    def header(i):
        h = b[shoff + i * shentsize: shoff + (i + 1) * shentsize]
        if len(h) < 64:
            raise ValueError('truncated section header table')
        return int.from_bytes(h[0:4], 'little'), int.from_bytes(h[0x18:0x20], 'little'), int.from_bytes(h[0x20:0x28], 'little')

    _, stroff, strsize = header(shstrndx)
    names = b[stroff: stroff + strsize]
    for i in range(shnum):
        n, off, size = header(i)
        end = names.find(b'\0', n)
        if names[n:end].decode(errors='replace') == name:
            if off + size > len(b):
                raise ValueError(f'section {name} runs past the file')
            return b[off: off + size]
    return None


def text_sha(b: bytes) -> str:
    """SHA-256 of the object's `.text` section: its instruction stream."""
    t = elf_section(b, '.text')
    if t is None:
        raise ValueError('object has no .text section')
    return sha(t)


def manifest_fields(text: str) -> dict:
    """`code-sha256`, `code-text-sha256`, `symbol` and the `provenance compiler` line of a `coral-code-object 1`
    manifest."""
    f = {}
    for line in text.splitlines():
        key, _, rest = line.partition(' ')
        if key in ('code-sha256', 'code-text-sha256', 'symbol'):
            f[key] = rest
        elif line.startswith('provenance compiler '):
            f['compiler'] = line[len('provenance compiler '):].split()
        elif line.startswith('provenance image-tree '):
            w = line.split()
            f.setdefault('image_trees', {})[w[2]] = (w[6], int(w[8]))
    return f


def hipcc_version(rocm: str) -> str:
    """The `hipcc --version` text of ROCm install `rocm`, run with that install alone on PATH ('' when it cannot run)."""
    env = {'PATH': f'{rocm}/bin:/usr/bin:/bin', 'ROCM_PATH': rocm, 'HIP_PATH': rocm, 'HOME': os.environ.get('HOME', '/tmp')}
    try:
        return subprocess.run([f'{rocm}/bin/hipcc', '--version'], env=env, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ''


def rocm_for(version: str, rocms: list) -> str:
    """The first of `rocms` whose hipcc reports HIP version `version`; refused when none does."""
    for r in rocms:
        if f'HIP version: {version}' in hipcc_version(r):
            return r
    raise ValueError(f'no --hipcc ROCm install reports HIP version {version} (tried {", ".join(rocms)})')


def hipcc_flags(spec: dict) -> list:
    """The hipcc flags of a gfx90a spec: the fixed code-object flags, a module id of the entry's name, the spec's
    `flags` (the reference build's own, for a whole vendored file: its language standard, its framework's interface
    defines) in spec order, one `-I{image:NAME}` per include tree taken from a pinned build image (`image_trees`, see
    image_tree_lines; the token is the recorded form, replaced by the build host's copy of the tree at build time) and
    the spec's defines in spec order."""
    if spec.get('target') != TARGET:
        raise ValueError(f'target {spec.get("target")!r} is not {TARGET}')
    return (['--genco', '--offload-arch=gfx90a', '--no-gpu-bundle-output', f'-cuid={spec["entry"]}', '-O3']
            + list(spec.get('flags', [])) + [f'-I{{image:{t["name"]}}}' for t in spec.get('image_trees', [])]
            + [f'-D{k}={v}' for k, v in spec.get('defines', {}).items()])


IMAGE_TOKEN = re.compile(r'\{image:([A-Za-z0-9_-]+)\}')


def with_image_dirs(flags: list, dirs: dict) -> list:
    """`flags` with each `{image:NAME}` token replaced by the build host's copy of that image tree (`--image-tree
    NAME=DIR`); refused, naming it, for a tree the host was not given."""
    out = []
    for f in flags:
        for name in IMAGE_TOKEN.findall(f):
            if name not in dirs:
                raise ValueError(f'no --image-tree {name}=DIR: the build reads image tree {name}')
        out.append(IMAGE_TOKEN.sub(lambda m: str(Path(dirs[m.group(1)]).resolve()), f))
    return out


def image_reads(compiler: list, src: Path, rocm: str, dirs: dict) -> dict:
    """**The headers the build reads from each image tree**: the device preprocessing of `src` under the compiler's own
    flags (`-E` in place of `--genco`, device only) lists every file it opens (its line markers); per image tree, the
    sha256 of one `<path relative to the tree> <sha256 of the file>` line per file read under it, sorted, and the file
    count: `{name: (digest, count)}`. What the object depends on, with no copy of the tree in git."""
    flags = [f for f in with_image_dirs(compiler[2:], dirs) if f not in ('--genco', '--no-gpu-bundle-output')]
    env = {'PATH': f'{rocm}/bin:/usr/bin:/bin', 'ROCM_PATH': rocm, 'HIP_PATH': rocm, 'HOME': os.environ.get('HOME', '/tmp')}
    pre = subprocess.run([f'{rocm}/bin/hipcc', *flags, '--cuda-device-only', '-E', str(src.resolve())], env=env,
                         cwd=src.parent, check=True, capture_output=True, text=True).stdout
    files = set()
    for line in pre.splitlines():
        if line.startswith('# ') and '"' in line:
            files.add(line.split('"')[1])
    reads = {}
    for name, d in dirs.items():
        root = Path(d).resolve()
        rows = sorted(f'{Path(f).resolve().relative_to(root).as_posix()} {sha(Path(f).read_bytes())}'
                      for f in files if Path(f).is_file() and Path(f).resolve().is_relative_to(root))
        reads[name] = (sha(''.join(r + '\n' for r in rows).encode()), len(rows))
    return reads


def image_tree_lines(spec: dict, reads: dict) -> list:
    """The `provenance image-tree` lines of a spec's image trees: `NAME IMAGE PATH read-sha256 DIGEST files N`, the tree
    as the pinned image holds it (`image`, a digest-pinned reference; `path`, inside it) and what the build read from
    it ([`image_reads`]); refused for a tree the build read no file of (a wrong copy or an unused tree)."""
    out = []
    for t in spec.get('image_trees', []):
        digest, n = reads.get(t['name'], ('', 0))
        if n == 0:
            raise ValueError(f'image tree {t["name"]}: the build read no file under it')
        out.append(f'provenance image-tree {t["name"]} {t["image"]} {t["path"]} read-sha256 {digest} files {n}')
    return out


def hipcc_compiler(spec: dict, chains: dict) -> list:
    """`hipcc <version> <flags...>` from the spec alone: its `hipcc` version (default DEFAULT_HIPCC), which
    toolchains.json must pin, and hipcc_flags. Refused for a spec without `params` (the manifest's argument list)."""
    if 'params' not in spec:
        raise ValueError('spec has no params: a hipcc entry\'s argument list must be in its spec')
    version = spec.get('hipcc', DEFAULT_HIPCC)
    if version not in chains.get('hipcc', {}):
        raise ValueError(f'hipcc {version} is not a toolchains.json hipcc pin')
    return ['hipcc', version, *hipcc_flags(spec)]


# hipcc before 7.1 lowers `__builtin_amdgcn_mov_dpp` on a float through an integer conversion (v_cvt_f32_i32_dpp),
# truncating the cross-lane partial sums of vLLM's skinny GEMM (wvSplitK); 7.1's type-generic builtin moves the bits.
DPP_MIN_HIPCC = (7, 1)


def dpp_compiler_errors(name: str, source: str, compiler: list) -> list:
    """The refusal of a build whose source moves values across lanes with `__builtin_amdgcn_mov_dpp` and whose
    `compiler` (`[hipcc, version, flags...]`) is older than DPP_MIN_HIPCC; empty when it may build."""
    if '__builtin_amdgcn_mov_dpp' not in source or compiler[:1] != ['hipcc']:
        return []
    try:
        version = tuple(int(x) for x in compiler[1].split('.')[:2])
    except (IndexError, ValueError):
        return [f'{name}: hipcc version {compiler[1:2]} does not read']
    if version < DPP_MIN_HIPCC:
        return [f'{name}: its source uses __builtin_amdgcn_mov_dpp, which hipcc {compiler[1]} truncates on floats; '
                f'build it with hipcc {DPP_MIN_HIPCC[0]}.{DPP_MIN_HIPCC[1]} or later']
    return []


def local_includes(src: Path) -> list:
    """The local headers `src` includes by `#include "name"`, and theirs, in first-seen order, each as a path relative
    to `src`'s directory. A quoted name resolves beside the file that names it, as the compiler resolves it (a header's
    own includes beside that header); a name that is not a file there is a system header, covered by the compiler
    version."""
    seen, todo = [], [src]
    while todo:
        f = todo.pop(0)
        for line in f.read_text().splitlines():
            t = line.strip()
            if t.startswith('#') and t[1:].lstrip().startswith('include') and '"' in t:
                h = f.parent / t.split('"')[1]
                name = os.path.relpath(h, src.parent)
                if h.is_file() and name not in seen:
                    seen.append(name)
                    todo.append(h)
    return seen


def git(top: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(['git', '-C', str(top), *args], capture_output=True, text=True, timeout=300)


def fetch_main(top: Path) -> None:
    """Fetch main from `origin` into `refs/remotes/origin/main`; a failed fetch refuses (a stale origin/main would
    hide the commits the tree lacks)."""
    r = git(top, 'fetch', '--quiet', 'origin', '+refs/heads/main:refs/remotes/origin/main')
    if r.returncode != 0:
        why = (r.stderr.strip().splitlines() or ['no output'])[-1]
        raise ValueError(f'cannot fetch origin main ({why}): refusing to build against a stale origin/main (a run '
                         'that already fetched main, such as the build pool with its read-only .git, passes its sha '
                         'as --main-sha or CORAL_MAIN_SHA)')


def resolve_main(top: Path, main_sha: str, allow: bool) -> tuple:
    """**The main commit the guard compares HEAD against**, and the lines to print once for it: `(sha, lines)`.
    A given `main_sha` (`--main-sha`, else the environment's `CORAL_MAIN_SHA`: set by a caller that already fetched
    main, such as the build pool, whose checkout's .git is read-only) is used without a fetch; one that names no
    commit here refuses. Otherwise main is fetched (fetch_main) and a failed fetch refuses, except under `allow`
    (`--allow-behind-main`): then the local origin/main is used as it stands, with a warning that it may be stale, or,
    with no local origin/main, `sha` is None and the guard is skipped with a warning."""
    if main_sha:
        r = git(top, 'rev-parse', '--verify', '--quiet', f'{main_sha}^{{commit}}')
        if r.returncode != 0:
            raise ValueError(f'main sha {main_sha} (--main-sha or CORAL_MAIN_SHA) is not a commit in this checkout: '
                             'cannot check the tree against main')
        sha = r.stdout.strip()
        return sha, [f'NOTE     main is {sha[:12]} (--main-sha or CORAL_MAIN_SHA, not fetched)']
    try:
        fetch_main(top)
    except ValueError as e:
        if not allow:
            raise
        local = git(top, 'rev-parse', '--verify', '--quiet', 'refs/remotes/origin/main^{commit}')
        if local.returncode == 0:
            sha = local.stdout.strip()
            return sha, [f'WARNING  --allow-behind-main (compare only): {e}; checking against the local origin/main '
                         f'{sha[:12]} as it stands, which may be stale']
        return None, [f'WARNING  --allow-behind-main (compare only): {e}; no local origin/main either: the '
                      'behind-main check is skipped']
    head = git(top, 'rev-parse', '--verify', '--quiet', 'refs/remotes/origin/main^{commit}')
    if head.returncode != 0:
        raise ValueError('origin/main does not resolve after the fetch: cannot check the tree against main')
    return head.stdout.strip(), []


def patch_id(top: Path, commit: str, rels: list) -> str:
    """The stable patch-id of `commit`'s diff restricted to `rels` ('' when it changes none of them)."""
    diff = git(top, 'show', '--format=', commit, '--', *rels)
    if diff.returncode != 0:
        raise ValueError(f'git show {commit} failed: {diff.stderr.strip()}')
    if not diff.stdout.strip():
        return ''
    r = subprocess.run(['git', '-C', str(top), 'patch-id', '--stable'], input=diff.stdout, capture_output=True,
                       text=True, timeout=300)
    return r.stdout.split(' ', 1)[0] if r.returncode == 0 else ''


def picked_into_head(top: Path, rels: list, main: str) -> tuple:
    """HEAD's own commits (`HEAD ^main`, `main` the commit resolve_main gave): the full shas they name in a `(cherry picked from commit <sha>)`
    trailer, each mapped to the citing commit, and the patch-ids of their diffs restricted to `rels`, each mapped to
    its commit."""
    log = git(top, 'log', '--format=%H%x00%B%x01', 'HEAD', f'^{main}')
    if log.returncode != 0:
        raise ValueError(f'git log of HEAD\'s own commits failed: {log.stderr.strip()}')
    trailers = {}
    for rec in log.stdout.split('\x01'):
        h, _, body = rec.strip('\n').partition('\x00')
        for line in body.splitlines():
            t = line.strip()
            if t.startswith('(cherry picked from commit ') and t.endswith(')'):
                trailers.setdefault(t[len('(cherry picked from commit '):-1], h)
    touching = git(top, 'rev-list', 'HEAD', f'^{main}', '--', *rels)
    if touching.returncode != 0:
        raise ValueError(f'git rev-list of HEAD\'s own commits failed: {touching.stderr.strip()}')
    pids = {}
    for h in touching.stdout.split():
        pid = patch_id(top, h, rels)
        if pid:
            pids.setdefault(pid, h)
    return trailers, pids


def behind_main(paths: list, write: bool, allow: bool, fetched: dict, main_sha: str = '') -> list:
    """**Refuse a build from a tree behind main for its sources.** Every main commit (origin/main, or `main_sha`:
    see resolve_main) that touched one of
    `paths` (a source and the local headers it reads, or a spec's include directories) must be in HEAD; else the build
    is refused, naming each missing commit and the path it touched (merge main first). A missing commit counts as
    present when HEAD carries a cherry-pick of it: (a) one of HEAD's own commits has the trailer `(cherry picked from
    commit <its full sha>)` (`git cherry-pick -x`), or (b) one of HEAD's own commits has the same patch restricted to
    `paths` (equal `git patch-id --stable`), or (c) every path of `paths` it touched has the same blob at HEAD as at
    main (the content arrived another way); the returned lines name the rule that accepted it. `allow`
    (`--allow-behind-main`) turns the refusal into returned warning lines, in compare mode only: with `write` the
    refusal stands. `fetched` caches main's resolution per checkout of a run (its sha, or its error), so the one fetch
    and its lines happen once."""
    top_r = git(paths[0].resolve().parent, 'rev-parse', '--show-toplevel')
    if top_r.returncode != 0:
        raise ValueError(f'{paths[0]} is not in a git checkout: cannot check it against origin/main')
    top = Path(top_r.stdout.strip())
    first = []
    if top not in fetched:
        try:
            main, first = resolve_main(top, main_sha, allow and not write)
            fetched[top] = (main, None)
        except ValueError as e:
            fetched[top] = (None, e)
    main, err = fetched[top]
    if err is not None:
        raise err
    if main is None:
        return first
    rels = [os.path.relpath(p.resolve(), top) for p in paths]
    behind = {}
    for rel in rels:
        log = git(top, 'log', '--format=%H %h %s', f'HEAD..{main}', '--', rel)
        if log.returncode != 0:
            raise ValueError(f'git log for {rel} failed: {log.stderr.strip()}')
        for line in log.stdout.splitlines():
            full, short, subject = (line.split(' ', 2) + [''])[:3]
            behind.setdefault(full, (short, subject, []))[2].append(rel)
    if not behind:
        return first
    trailers, pids = picked_into_head(top, rels, main)
    notes, missing, equal = [], [], {}

    def current(rel: str) -> bool:
        """Rule (c): `rel`'s blob at HEAD is its blob at main (the content arrived some other way)."""
        if rel not in equal:
            here = git(top, 'rev-parse', '--verify', '--quiet', f'HEAD:{rel}')
            there = git(top, 'rev-parse', '--verify', '--quiet', f'{main}:{rel}')
            equal[rel] = here.returncode == 0 and there.returncode == 0 and here.stdout == there.stdout
        return equal[rel]

    for full, (short, subject, touched) in behind.items():
        if full in trailers:
            notes.append(f'NOTE     main commit {short} ({subject}) is in HEAD as cherry-pick '
                         f'{trailers[full][:12]} (its -x trailer)')
        elif (pid := patch_id(top, full, rels)) and pid in pids:
            notes.append(f'NOTE     main commit {short} ({subject}) is in HEAD as {pids[pid][:12]} (equal patch-id '
                         f'over {", ".join(touched)})')
        elif all(current(rel) for rel in touched):
            notes.append(f'NOTE     main commit {short} ({subject}): {", ".join(touched)} content equals origin/main')
        else:
            missing += [f'{rel}: the tree lacks {short} ({subject})' for rel in touched if not current(rel)]
    if not missing:
        return first + notes
    msg = '; '.join(missing) + '; merge main first'
    if write or not allow:
        raise ValueError(msg)
    return first + notes + [f'WARNING  --allow-behind-main (compare only): {msg}']


def entry_paths(spec: dict, kernels: Path) -> list:
    """The files a gfx90a entry's build reads from the tree: its source and, for a HIP source, the local headers it
    includes."""
    src = source_of(spec, kernels)
    heads = [src.parent / h for h in local_includes(src)] if src.suffix != '.py' else []
    return [src, *heads]


def const_text(v) -> str:
    """A compile-time constant as the gfx90a manifests write it."""
    if v is None:
        return 'null'
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, dict):
        return json.dumps(v['str']) if 'str' in v else v['dtype']
    return str(v)


def param_hint(name: str, p: str) -> tuple:
    """(type, divisibility or '', 32-bit offsets?) of a Triton spec's run-time parameter `TYPE[:HINT]`. The hint is what
    vLLM's launcher tells Triton of the argument: the number that divides it, and for a pointer an `S` when every offset
    from it fits in 32 bits (tt.pointer_range 32), which only the AMD compiler reads. Another word is refused: the build would drop what it says."""
    ty, colon, hint = p.partition(':')
    m = re.fullmatch(r'([1-9][0-9]*)?(S?)', hint)
    if m is None or (colon and not hint) or (m[2] and not ty.startswith('*')):
        raise ValueError(f'parameter {name}: hint {hint!r} of {p!r} is not a number, with an S behind it for a pointer '
                         'with 32-bit offsets')
    return ty, m[1] or '', bool(m[2])


def param_attrs(div: str, rng: bool) -> list:
    """The attributes a build gives Triton for a hint of [`param_hint`]."""
    return ([['tt.divisibility', int(div)]] if div else []) + ([['tt.pointer_range', 32]] if rng else [])


def param_line(name: str, p: str, scalars: dict) -> str:
    """The manifest's `param` line of a run-time parameter: its kind, its divisibility or 1, and `range32` for a pointer
    that the build compiles with 32-bit offsets (family.py bounds its buffer by it)."""
    ty, div, rng = param_hint(name, p)
    return f'param {name} {"ptr" if ty.startswith("*") else scalars[ty]} {div or 1}' + (' range32' if rng else '')


def triton_params(spec: dict, arg_names: list) -> tuple:
    """(param lines, const lines) of a gfx90a Triton spec: the arguments in kernel order (an `S` hint, tt.pointer_range
    32, is written `range32`), Triton's two scratch pointers, then the constants sorted by name."""
    params, consts = [], []
    for name in arg_names:
        p = spec['params'][name]
        if isinstance(p, str) and p != 'one':
            params.append(param_line(name, p, SCALARS))
        else:
            consts.append((name, 1 if p == 'one' else p))
    params += ['param global_scratch null 1', 'param profile_scratch null 1']
    return params, [f'const {n} {const_text(v)}' for n, v in sorted(consts)]


def triton_compiler(spec: dict, version: str) -> str:
    """The `provenance compiler` line of a Triton entry."""
    waves = f' waves-per-eu {spec["waves_per_eu"]}' if 'waves_per_eu' in spec else ''
    return (f'provenance compiler triton {version} warps {spec["num_warps"]} stages {spec["num_stages"]}{waves} '
            'line-info off')


def manifest_text(spec: dict, kernels: Path, chains: dict, obj: bytes, facts: dict) -> str:
    """The `coral-code-object 1` manifest of a built entry from its spec, the object and (Triton) the compiled facts:
    header, arguments, constants, then the provenance lines the build establishes (see the module docstring)."""
    entry, origin = spec['entry'], spec.get('module', spec.get('file'))
    src = source_of(spec, kernels)
    if spec['compiler'] == 'hipcc':
        # a two-dimensional block ([64, 16], vLLM's skinny GEMM) is written 64x16
        block = 'x'.join(map(str, spec['block'])) if isinstance(spec['block'], list) else spec['block']
        symbol, shared = spec['kernel'], spec.get('shared', 0)
        params = [f'param {n} {t} {d}' for n, t, d in spec['params']]
        consts = [f'const {k} {const_text(v)}' for k, v in spec.get('defines', {}).items()]
        prov = [f'provenance source {origin} {spec["source_sha256"]}']
        prov += [f'provenance include {h} {sha((src.parent / h).read_bytes())}' for h in local_includes(src)]
        prov += image_tree_lines(spec, facts.get('image_reads', {}))
        marks, texts = patch_lines(spec, kernels)
        consts, prov = consts + marks, prov + texts
        prov.append('provenance compiler ' + ' '.join(hipcc_compiler(spec, chains)))
        text_pin = False
    elif spec['compiler'] == 'triton':
        if spec.get('target') != TARGET:
            raise ValueError(f'target {spec.get("target")!r} is not {TARGET}')
        version = spec['triton']
        symbol, block, shared = facts['symbol'], facts['num_warps'] * 64, facts['shared']
        params, consts = triton_params(spec, facts['arg_names'])
        prov = [f'provenance source {origin} {spec["source_sha256"]}', triton_compiler(spec, version),
                f'provenance triton-files-sha256 {chains["triton"][version]["files"]}']
        text_pin = 'vllm_object_sha256' in spec
    else:
        raise ValueError(f'unknown compiler {spec["compiler"]!r}')
    head = ['coral-code-object 1', f'entry {entry}', f'symbol {symbol}', f'target {TARGET}', f'code-sha256 {sha(obj)}']
    if text_pin:
        head.append(f'code-text-sha256 {text_sha(obj)}')
    head += [f'block {block}', f'shared {shared}']
    # The binary's own parameters (`abi` lines), read from the code object, for boot's ABI check.
    abi = abi_lines(obj, symbol, entry) if params else []
    return '\n'.join(head + params + consts + prov + abi) + '\n'


PACKED = {'ptr': 8, 'null': 8, 'i64': 8, 'u64': 8, 'i32': 4, 'u32': 4, 'f32': 4, 'bool': 4}


def packed_size(kind: str):
    """The bytes a launch packs for a `param` of `kind`, as boot's ABI check reads them (`abi::packed_size`): 8 for a
    pointer or 64-bit scalar, 4 for a 32-bit scalar or a `bool`, n for a by-value `b<n>`; None for any other kind."""
    if kind in PACKED:
        return PACKED[kind]
    if kind[:1] == 'b' and kind[1:].isdigit() and int(kind[1:]) > 0:
        return int(kind[1:])
    return None


def with_abi(text: str, abi: list) -> str:
    """Committed manifest `text` with the binary's `abi` lines appended (every other line kept), for `--abi`. Refused
    (ValueError) when it has no `param` line, when its `param` lines do not pack to `abi` in count and sizes (a `bool`
    may be a 1-byte parameter; boot's `abi::abi_ok`), or when it already states other `abi` lines; returned unchanged
    when it already states these."""
    lines = text.splitlines()
    kinds = [ln.split()[2] for ln in lines if ln.startswith('param ') and len(ln.split()) > 2]
    if not kinds:
        raise ValueError('the manifest has no param line: no abi lines to state')
    sizes = [int(a.split()[2]) for a in abi]
    if len(kinds) != len(sizes) or any(packed_size(k) != n and not (k == 'bool' and n == 1)
                                       for k, n in zip(kinds, sizes)):
        raise ValueError(f'the param lines ({" ".join(kinds)}) do not pack to the binary\'s parameters '
                         f'(sizes {" ".join(map(str, sizes))})')
    have = [ln for ln in lines if ln.startswith('abi ')]
    if have:
        if have != abi:
            raise ValueError(f'the manifest states abi lines {have}, not the binary\'s {abi}')
        return text
    return text.rstrip('\n') + '\n' + '\n'.join(abi) + '\n'


def source_of(spec: dict, kernels: Path) -> Path:
    if 'file' in spec:
        return kernels / spec['file']
    return kernels / spec['path'] / (spec['module'].replace('.', '/') + '.py')


def patched(spec: dict, kernels: Path) -> dict:
    """The sources that a planted kernel is built from otherwise than they stand: `patch` is `[file, words, words in their place]`, file by its
    path below DIR. {file: its text with the change}. The words must stand there exactly once, and the entry must be a planted one by its
    name and its spec, so that no served kernel is built from a source that nobody can read."""
    if 'patch' not in spec:
        return {}
    file, old, new = spec['patch']
    if '_mut_' not in spec['entry'] or 'planted' not in spec:
        raise ValueError(f'{spec["entry"]}: only a planted kernel has a patch')
    text = (kernels / file).read_text()
    if text.count(old) != 1 or old == new:
        raise ValueError(f'{spec["entry"]}: {old!r} stands {text.count(old)} times in {file}, or nothing changes')
    return {file: text.replace(old, new)}


def patch_lines(spec: dict, kernels: Path) -> tuple:
    """A patched entry's (const lines, provenance lines): `const <KERNEL>_MUT_<FAULT> 1`, the mark by which no served folder takes it, and the
    digest of each changed text."""
    texts = patched(spec, kernels)
    return ([f'const {spec["entry"].upper()} 1'] if texts else [],
            [f'provenance patch {file} {sha(text.encode())}' for file, text in texts.items()])


def patched_source(spec: dict, kernels: Path, into: Path) -> Path:
    """The source that `spec`'s planted hipcc kernel is built from: its file with the one change, written into the empty folder `into` with the
    local headers beside it as they stand."""
    src = source_of(spec, kernels)
    ((file, text),) = patched(spec, kernels).items()
    if file != spec['file']:
        raise ValueError(f'{spec["entry"]}: its patch is of {file}, not of its own source')
    for h in local_includes(src):
        (into / h).parent.mkdir(parents=True, exist_ok=True)
        (into / h).write_bytes((src.parent / h).read_bytes())
    (into / src.name).write_text(text)
    return into / src.name


def build_hipcc(compiler: list, src: Path, out: Path, rocm: str, dirs: dict | None = None) -> None:
    """Run `hipcc <flags> <src> -o <out>` with ROCm install `rocm` alone on the paths; `compiler` is
    `[hipcc, version, flags...]` (from the manifest when comparing, from the spec when writing), its `{image:NAME}`
    tokens replaced by the build host's copies of those image trees (`dirs`)."""
    version, flags = compiler[1], with_image_dirs(compiler[2:], dirs or {})
    env = {'PATH': f'{rocm}/bin:/usr/bin:/bin', 'ROCM_PATH': rocm, 'HIP_PATH': rocm, 'HOME': os.environ.get('HOME', '/tmp')}
    v = subprocess.run([f'{rocm}/bin/hipcc', '--version'], env=env, capture_output=True, text=True, check=True).stdout
    if f'HIP version: {version}' not in v:
        raise ValueError(f'hipcc in {rocm} is not {version}: {v.splitlines()[0] if v else "?"}')
    subprocess.run([f'{rocm}/bin/hipcc', *flags, str(src.resolve()), '-o', str(out.resolve())], env=env, cwd=src.parent, check=True,
                   capture_output=True, text=True)


def triton_installs(pythons: dict) -> dict:
    """Each Triton version's install check (cuda_rebuild.triton_files): its files digest, or the ValueError that
    refuses it. Imported here, not at the top: cuda_rebuild imports this module, and the worker needs neither."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from cuda_rebuild import triton_files
    installs = {}
    for v, py in pythons.items():
        try:
            installs[v] = triton_files(py)
        except ValueError as e:
            installs[v] = e
    return installs


def build_triton(spec: dict, root: Path, py: str, out: Path) -> dict:
    """Compile one Triton spec in interpreter `py`; returns the worker's facts (symbol, shared, num_warps, arg_names,
    version)."""
    facts_path = Path(str(out) + '.json')
    with tempfile.TemporaryDirectory() as cache:
        env = {k: v for k, v in os.environ.items() if not k.startswith('TRITON_')}
        env.update(TRITON_CACHE_DIR=cache, TRITON_DISABLE_LINE_INFO='1', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='')
        job = json.dumps({'spec': spec, 'root': str(root), 'out': str(out)})
        r = subprocess.run([py, '-I', __file__, '--worker'], input=job, text=True, env=env, capture_output=True)
        if r.returncode != 0:
            raise ValueError(f'triton build failed: {r.stderr.strip().splitlines()[-1:] or r.returncode}')
    facts = json.loads(facts_path.read_text())
    facts_path.unlink()
    return facts


def backend_options(spec: dict) -> dict:
    """The compile options a spec sets: num_warps and num_stages, plus waves_per_eu only when the spec names it (without it
    Triton's own default holds)."""
    opts = {'num_warps': spec['num_warps'], 'num_stages': spec['num_stages']}
    if 'waves_per_eu' in spec:
        opts['waves_per_eu'] = spec['waves_per_eu']
    return opts


def worker() -> None:
    """In the pinned Triton interpreter: compile one spec read from stdin; write the object and a JSON of the facts a
    manifest needs (OUT.json)."""
    job = json.loads(sys.stdin.read())
    spec, root = job['spec'], Path(job['root'])
    import importlib
    import importlib.util
    import triton
    import triton.backends.compiler
    import triton.compiler
    import triton.language as tl
    import triton.runtime.jit
    if 'module' in spec:
        sys.path.insert(0, str(root / spec['path']))
        mod = importlib.import_module(spec['module'])
    else:
        loader = importlib.util.spec_from_file_location(f'coral_aot_{spec["entry"]}', root / spec['file'])
        mod = importlib.util.module_from_spec(loader)
        sys.modules[loader.name] = mod
        loader.loader.exec_module(mod)
    kernel = getattr(mod, spec['kernel'])
    while not isinstance(kernel, triton.runtime.jit.JITFunction):
        kernel = kernel.fn
    signature, consts, attrs = {}, {}, {}
    for i, name in enumerate(kernel.arg_names):
        p = spec['params'][name]
        if p == 'one':
            signature[name], consts[name] = 'constexpr', 1
        elif not isinstance(p, str):
            if isinstance(p, dict):
                p = p['str'] if 'str' in p else getattr(tl, DTYPES[p['dtype']])
            signature[name], consts[name] = 'constexpr', p
        else:
            signature[name], *hint = param_hint(name, p)
            if attr := param_attrs(*hint):
                attrs[(i,)] = attr
    _, proc, wave = spec['target'].split(':')
    target = triton.backends.compiler.GPUTarget('hip', proc, int(wave))
    opts = triton.compiler.make_backend(target).parse_options(backend_options(spec))
    ast = triton.compiler.ASTSource(fn=kernel, signature=signature, constexprs=consts, attrs=attrs)
    cc = triton.compile(ast, target=target, options=opts.__dict__)
    Path(job['out']).write_bytes(cc.asm['hsaco'])
    md = cc.metadata
    facts = {'symbol': md.name, 'shared': md.shared, 'num_warps': md.num_warps, 'arg_names': list(kernel.arg_names),
             'version': triton.__version__}
    Path(job['out'] + '.json').write_text(json.dumps(facts))


def main(argv: list) -> int:
    if argv[:1] == ['--worker']:
        worker()
        return 0
    if argv[:1] == ['--text-of']:
        for o in argv[1:]:
            print(f'{text_sha(Path(o).read_bytes())}  {o}')
        return 0
    out, kernels, rocms, pythons, plant, only, write, add_abi = None, DEFAULT_KERNELS, [], {}, set(), [], False, False
    entries = None
    allow_behind, fetched, image_dirs = False, {}, {}
    main_sha = os.environ.get('CORAL_MAIN_SHA', '')
    it = iter(argv)
    for a in it:
        if a == '--kernels':
            kernels = Path(next(it))
        elif a == '--entries':
            entries = Path(next(it))
        elif a == '--allow-behind-main':
            allow_behind = True
        elif a == '--main-sha':
            main_sha = next(it)
        elif a == '--hipcc':
            rocms.append(next(it))
        elif a == '--triton':
            v, _, py = next(it).partition('=')
            pythons[v] = py
        elif a == '--plant':
            plant.add(next(it))
        elif a == '--image-tree':
            name, _, d = next(it).partition('=')
            image_dirs[name] = d
        elif a == '--write':
            write = True
        elif a == '--abi':
            add_abi = True
        elif out is None:
            out = Path(a)
        else:
            only.append(a)
    if out is None:
        print(__doc__)
        return 2
    if write and add_abi:
        print('REFUSED  --write and --abi: --write writes a new entry\'s manifest, --abi adds lines to a committed one')
        return 2
    if (write or add_abi) and allow_behind:
        print('REFUSED  --allow-behind-main is for compare mode only: --write and --abi never build from a tree behind '
              'main')
        return 2
    out.mkdir(parents=True, exist_ok=True)
    entries = entries or kernels
    chains = json.loads((kernels / 'toolchains.json').read_text())
    pins = chains.get('triton', {})
    installs = triton_installs(pythons)
    bad, sums = 0, []
    for sp in sorted((entries / 'specs').glob('*.json')):
        spec = json.loads(sp.read_text())
        entry = spec['entry']
        if only and entry not in only:
            continue
        if 'patch' in spec and (entries.resolve() == kernels.resolve() or spec.get('compiler') != 'hipcc'):
            bad += 1
            print(f'REFUSED  {entry}  a patch is for a planted hipcc kernel outside of the served folder: any other build would leave it out')
            continue
        mpath = entries / 'manifests' / f'{entry}.manifest'
        obj = out / f'{entry}.hsaco'
        try:
            for w in behind_main(entry_paths(spec, kernels), write or add_abi, allow_behind, fetched, main_sha):
                print(w)
            if write:
                # the compiler from the spec: a new entry has no manifest to read it from
                if spec['compiler'] == 'hipcc':
                    compiler = hipcc_compiler(spec, chains)
                elif spec['compiler'] == 'triton':
                    if 'triton' not in spec:
                        raise ValueError('spec names no triton version: a Triton entry written by --write needs one')
                    compiler = ['triton', spec['triton']]
                else:
                    raise ValueError(f'unknown compiler {spec["compiler"]!r}')
                man = {}
            else:
                man = manifest_fields(mpath.read_text())
                compiler = man['compiler']
            src = source_of(spec, kernels)
            built = next(iter(patched(spec, kernels).values()), src.read_text())
            for err in dpp_compiler_errors(entry, built, compiler):
                raise ValueError(err)
            if sha(src.read_bytes()) != spec['source_sha256']:
                raise ValueError(f'source {src.name} digest is not the spec\'s')
            facts = {}
            if compiler[0] == 'hipcc':
                rocm = rocm_for(compiler[1], rocms or ['/opt/rocm-6.4.1'])
                with tempfile.TemporaryDirectory() as own:
                    build_hipcc(compiler, patched_source(spec, kernels, Path(own)) if 'patch' in spec else src, obj, rocm, image_dirs)
                if any(IMAGE_TOKEN.search(f) for f in compiler[2:]):
                    # the headers read from each image tree: written with the manifest, checked against it here
                    named = {n: image_dirs[n] for f in compiler[2:] for n in IMAGE_TOKEN.findall(f)}
                    facts['image_reads'] = image_reads(compiler, src, rocm, named)
                    for n, (d, k) in man.get('image_trees', {}).items():
                        if facts['image_reads'].get(n) != (d, k):
                            raise ValueError(f'image tree {n}: the headers read ({facts["image_reads"].get(n)}) are '
                                             f'not the pinned ({d}, {k} files)')
            else:
                version = compiler[1]
                if version not in pythons:
                    raise ValueError(f'no interpreter for Triton {version} (--triton {version}=PYTHON)')
                pin = pins.get(version, {})
                if isinstance(installs[version], ValueError):
                    raise installs[version]
                if installs[version] != pin.get('files'):
                    raise ValueError(f'Triton {version} install files {installs[version]} are not the toolchains.json '
                                     f'wheel\'s ({pin.get("wheel")}, files {pin.get("files")})')
                facts = build_triton(spec, kernels, pythons[version], obj)
                if write and facts.get('version') != version:
                    raise ValueError(f'the interpreter for Triton {version} runs Triton {facts.get("version")}')
            b = bytearray(obj.read_bytes())
            if entry in plant:
                # flip one byte of what the pin gates: the instruction stream when the manifest pins it, else the file
                text = elf_section(bytes(b), '.text') if 'code-text-sha256' in man else None
                at = bytes(b).find(text) + len(text) // 2 if text else len(b) // 2
                b[at] ^= 0xFF
            got, got_text = sha(bytes(b)), text_sha(bytes(b))
            if write:
                text = manifest_text(spec, kernels, chains, bytes(b), facts)
                mpath.parent.mkdir(exist_ok=True)
                mpath.write_text(text)
                note = '  (manifest written)'
            elif 'code-text-sha256' in man:
                if got_text != man['code-text-sha256']:
                    raise ValueError(f'.text sha256 {got_text} is not the pinned {man["code-text-sha256"]}')
                note = '' if got == man['code-sha256'] else f'  (file {got} differs from {man["code-sha256"]} outside .text)'
            else:
                if got != man['code-sha256']:
                    raise ValueError(f'object sha256 {got} is not the pinned {man["code-sha256"]}')
                note = ''
            if add_abi:
                # only an object that matched its pin above reaches here: its parameters are the pinned binary's
                committed = mpath.read_text()
                text = with_abi(committed, abi_lines(bytes(b), man['symbol'], entry))
                if text != committed:
                    mpath.write_text(text)
                note += '  (abi lines added)' if text != committed else '  (abi lines already stated)'
            sums.append(f'{got}  {entry}.hsaco')
            print(f'OK       {entry}  {" ".join(compiler[:2])}  {got}  text {got_text}{note}')
        except (ValueError, OSError, KeyError, subprocess.CalledProcessError, FamilyError) as e:
            bad += 1
            obj.unlink(missing_ok=True)
            detail = (e.stderr or '').strip().splitlines()[-1:] if isinstance(e, subprocess.CalledProcessError) else ''
            print(f'REFUSED  {entry}  {e} {detail}')
    (out / 'SHA256SUMS').write_text(''.join(s + '\n' for s in sums))
    print(f'{len(sums)} match, {bad} refused')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
