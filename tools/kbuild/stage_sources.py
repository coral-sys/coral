#!/usr/bin/env python3
"""Stage GPU kernel sources out of a git commit for an off-tree build, with every header they include.

    python3 -I stage_sources.py OUT --rev REV [--repo DIR] SOURCE ...
    python3 -I stage_sources.py --check OUT

Stage mode copies each SOURCE (a path relative to the repository root, for example
`coral/tests/hardware/bench/sampled-check/rule_pick_bench.cu`) from commit REV into OUT at the same relative path, then follows
its quoted includes (`#include "name"`) the way the preprocessor does: each name is resolved against the directory of
the file that includes it, and every header found is copied too, at its own repository path, and followed in turn. So
a repo-relative include such as `../../../../std/kernels/h100/images/rule_pick.cuh` resolves inside OUT exactly as it
does in the checkout, and the staged set is the include closure of the sources, not a fixed file list. A quoted include
that names no file in REV is refused (exit 1, naming the including file, its line and the name). Angle includes
(`#include <...>`) are the compiler's and are not followed. Stage mode ends with the check below on OUT.

Check mode reads every C/C++/CUDA/HIP source and header under OUT (`.hip .cu .cuh .h .hpp .c .cc .cpp`) and exits 1 if
any quoted include does not resolve to a file under OUT, naming each one, so a copy that lost a header stops here and
not at a compile on the GPU host. Exit 0 prints one line with the number of files and includes checked.

Stdlib only. Tests (and the planted missing-header control): test_stage_sources.py.
"""
import posixpath
import subprocess
import sys
from pathlib import Path

SUFFIXES = ('.hip', '.cu', '.cuh', '.h', '.hpp', '.c', '.cc', '.cpp')


def quoted_includes(text: str) -> list:
    """Each `#include "name"` of `text` as (line number, name), in order."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        t = line.strip()
        if t.startswith('#') and t[1:].lstrip().startswith('include'):
            rest = t[1:].lstrip()[len('include'):].strip()
            if rest.startswith('"') and rest.count('"') >= 2:
                out.append((n, rest.split('"')[1]))
    return out


def resolve(including: str, name: str):
    """The repository-relative path `name` names from the file `including` (both posix), or None if it leaves the
    root."""
    p = posixpath.normpath(posixpath.join(posixpath.dirname(including), name))
    return None if p.startswith('../') or p == '..' or p.startswith('/') else p


def git_show(repo: Path, rev: str, path: str):
    r = subprocess.run(['git', '-C', str(repo), 'show', f'{rev}:{path}'], capture_output=True, timeout=120)
    return r.stdout if r.returncode == 0 else None


def stage(repo: Path, rev: str, out: Path, sources: list) -> list:
    """Copy `sources` and their include closure from `rev` into `out`; returns the staged paths in first-seen order.
    Raises ValueError naming every unresolved include or missing source."""
    staged, todo, errs = [], list(sources), []
    while todo:
        path = todo.pop(0)
        if path in staged:
            continue
        data = git_show(repo, rev, path)
        if data is None:
            errs.append(f'{path}: not a file at {rev}')
            continue
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        staged.append(path)
        for n, name in quoted_includes(data.decode('utf-8', 'replace')):
            p = resolve(path, name)
            if p is None or git_show(repo, rev, p) is None:
                errs.append(f'{path}:{n}: #include "{name}" names no file at {rev}')
            elif p not in staged and p not in todo:
                todo.append(p)
    if errs:
        raise ValueError('\n'.join(errs))
    return staged


def check(out: Path) -> tuple:
    """(files, includes) checked under `out`; raises ValueError naming every quoted include that does not resolve to
    a file under `out`."""
    root = out.resolve()
    files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in SUFFIXES)
    errs, count = [], 0
    for f in files:
        rel = f.relative_to(root).as_posix()
        for n, name in quoted_includes(f.read_text(errors='replace')):
            count += 1
            p = resolve(rel, name)
            if p is None or not (root / p).is_file():
                errs.append(f'{rel}:{n}: #include "{name}" does not resolve inside the staged tree')
    if errs:
        raise ValueError('\n'.join(errs))
    return len(files), count


def main(argv: list) -> int:
    try:
        if argv[:1] == ['--check'] and len(argv) == 2:
            nf, ni = check(Path(argv[1]))
            print(f'ok   {nf} files, {ni} quoted includes, all inside {argv[1]}')
            return 0
        args, opts, it = [], {'--repo': '.', '--rev': None}, iter(argv)
        for a in it:
            if a in opts:
                opts[a] = next(it, None)
            else:
                args.append(a)
        repo, rev = Path(opts['--repo'] or '.'), opts['--rev']
        if rev is None or len(args) < 2 or any(a.startswith('--') for a in args):
            print(__doc__.strip().splitlines()[2], file=sys.stderr)
            return 2
        top = subprocess.run(['git', '-C', str(repo), 'rev-parse', '--show-toplevel'], capture_output=True, text=True)
        if top.returncode != 0:
            print(f'REFUSED  {repo} is not a git checkout', file=sys.stderr)
            return 1
        out = Path(args[0])
        staged = stage(Path(top.stdout.strip()), rev, out, args[1:])
        nf, ni = check(out)
        print(f'staged {len(staged)} files from {rev} into {out}: ' + ' '.join(staged))
        print(f'ok   {nf} files, {ni} quoted includes, all inside {out}')
        return 0
    except ValueError as e:
        print(f'REFUSED\n{e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
