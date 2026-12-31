#!/usr/bin/env python3
"""Make the build interpreter that a kernels directory's toolchains.json pins as a list of wheels: CuTe-DSL's, or Humming's.

    python3 -I cutedsl_venv.py DIR VERSION VENV [--wheels WHEELDIR] [--compiler humming]

Reads DIR/toolchains.json's VERSION entry under `cutedsl`, or under the compiler named (every wheel by file name, requirement, SHA-256 and files
digest), fetches each wheel missing from WHEELDIR with `pip download --require-hashes --no-deps` (torch from the
entry's `torch_index`, the rest from its `index`), checks every wheel file's SHA-256 against the pin (a mismatch is
refused and the file left alone), and installs exactly those wheels, `--no-index --no-deps`, into VENV, made with the running CPython (which must be
the pinned minor version) and fetched with VENV's own pip. cuda_rebuild.py checks the install file by file
(`wheels_installed`) before it builds anything with it, so this tool is a convenience, not a trust step.

Prints the VENV's python path. Stdlib only. Downloads go into WHEELDIR (default VENV/../<compiler>-wheels), its own
directory, as untrusted data until their digests match.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list) -> int:
    named = dict(zip(argv[3::2], argv[4::2]))
    if len(argv) < 3 or len(argv) % 2 == 0 or len(argv) != 3 + 2 * len(named) or not set(named) <= {'--wheels', '--compiler'}:
        print(__doc__)
        return 2
    compiler = named.get('--compiler', 'cutedsl')
    kernels, version, venv = Path(argv[0]), argv[1], Path(argv[2])
    wheels = Path(named['--wheels']) if '--wheels' in named else venv.parent / f'{compiler}-wheels'
    pin = json.loads((kernels / 'toolchains.json').read_text())[compiler][version]
    py = f'{sys.version_info.major}.{sys.version_info.minor}'
    if py != pin['python']:
        print(f'REFUSED  this interpreter is CPython {py}; the toolchain pins {pin["python"]}')
        return 1
    wheels.mkdir(parents=True, exist_ok=True)
    # its own pip fetches and installs: a host's CPython may have none
    subprocess.run([sys.executable, '-m', 'venv', str(venv)], check=True)
    pip = [str(venv / 'bin' / 'python'), '-m', 'pip']
    missing = {w: r for w, r in pin['wheels'].items() if not (wheels / w).exists()}
    for group, index in (('torch', pin['torch_index']), ('rest', pin['index'])):
        rows = {w: r for w, r in missing.items() if w.startswith('torch-') == (group == 'torch')}
        if not rows:
            continue
        with tempfile.NamedTemporaryFile('w', suffix='.txt') as req:
            req.write(''.join(f'{r["requirement"]} --hash=sha256:{r["wheel_sha256"]}\n' for r in rows.values()))
            req.flush()
            subprocess.run([*pip, 'download', '-q', '--no-deps', '--require-hashes',
                            '--only-binary=:all:', '--index-url', index, '-d', str(wheels), '-r', req.name],
                           check=True)
    bad = [w for w, r in pin['wheels'].items() if not (wheels / w).exists() or sha(wheels / w) != r['wheel_sha256']]
    if bad:
        print(f'REFUSED  wheels missing or not their pinned SHA-256: {bad}')
        return 1
    subprocess.run([*pip, 'install', '-q', '--no-index', '--no-deps',
                    *(str(wheels / w) for w in sorted(pin['wheels']))], check=True)
    print(venv / 'bin' / 'python')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
