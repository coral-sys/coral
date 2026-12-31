"""Controls: every cargo package a tools/kbuild script names exists in the workspace.

A kbuild script is a developer or lease-build command, never run in PR CI, so a script that names a deleted crate
(`cargo run -p <crate>`) breaks silently until someone needs it. This reads each script's cargo package arguments
(`-p NAME`, `--package NAME`, and the list form `"-p", "NAME"` of a Python subprocess call; a shell variable such as
`-p "$pkg"` is not a name) and compares them with the package names of the workspace's Cargo.toml files (git's own
list, no cargo needed).

- The real scripts name only packages that exist.
- Planted control: a script running `cargo run -q -p coral-offline-kernel-verifiers` (a deleted crate) is refused,
  naming the script, the line and the package; the same text naming an existing package passes.
- The list form and `--package=NAME` count; a variable does not.
"""
import re
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORAL = HERE.parent.parent

# A package argument of a cargo command: `-p NAME` / `--package NAME` / `--package=NAME`, or `"-p", "NAME"`.
PKG = re.compile(r'''(?:^|[\s"'\[,(])(?:-p|--package)(?:\s+|=|["']\s*,\s*["'])["']?([A-Za-z0-9][A-Za-z0-9_-]*)''')
PACKAGE_NAME = re.compile(r'(?ms)^\[package\][^\[]*?^name\s*=\s*"([^"]+)"')


def workspace_packages(coral: Path = CORAL) -> set[str]:
    """The package names of every tracked Cargo.toml under `coral`."""
    files = subprocess.run(['git', '-C', str(coral), 'ls-files', '*Cargo.toml', 'Cargo.toml'], capture_output=True,
                           text=True, check=True).stdout.split()
    names = set()
    for f in files:
        m = PACKAGE_NAME.search((coral / f).read_text(encoding='utf-8', errors='replace'))
        if m:
            names.add(m.group(1))
    return names


def unknown_refs(name: str, text: str, known: set[str]) -> list[str]:
    """`name:line: package P` for each cargo package argument of `text` (lines that run cargo) not in `known`."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if 'cargo' not in line:
            continue
        for p in PKG.findall(line):
            if p not in known:
                out.append(f'{name}:{n}: package {p} is not a workspace crate')
    return out


def scripts(d: Path = HERE) -> list[Path]:
    """The kbuild scripts (not their tests)."""
    return sorted(f for f in d.iterdir() if f.suffix in ('.sh', '.py') and not f.name.startswith('test_'))


class CrateRefs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.known = workspace_packages()

    def test_the_scripts_name_only_workspace_crates(self):
        self.assertIn('coral-offline-kernel-tree', self.known)  # the package list itself was read
        errs = [e for f in scripts() for e in unknown_refs(f.name, f.read_text(encoding='utf-8'), self.known)]
        self.assertEqual(errs, [])

    def test_planted_a_deleted_crate_is_refused(self):  # negative control
        text = '#!/bin/bash\nset -e\n(cd "$coral" && cargo run -q -p coral-offline-kernel-verifiers --bin kv-export)\n'
        self.assertEqual(unknown_refs('planted.sh', text, self.known),
                         ['planted.sh:3: package coral-offline-kernel-verifiers is not a workspace crate'])
        self.assertEqual(unknown_refs('ok.sh', text.replace('coral-offline-kernel-verifiers', 'coral-offline-kernel-tree'),
                                      self.known), [])

    def test_list_form_and_equals_count_and_a_variable_does_not(self):
        known = {'real'}
        self.assertEqual(unknown_refs('a.py', 'subprocess.run(["cargo", "build", "-p", "gone"])\n', known),
                         ['a.py:1: package gone is not a workspace crate'])
        self.assertEqual(unknown_refs('b.sh', 'cargo check --package=gone2\n', known),
                         ['b.sh:1: package gone2 is not a workspace crate'])
        self.assertEqual(unknown_refs('c.sh', 'cargo build -p "$pkg" --bin "$b"\ncargo build -p real\n', known), [])


if __name__ == '__main__':
    sys.exit(unittest.main())
