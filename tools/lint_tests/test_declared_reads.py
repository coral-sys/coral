"""Lint controls: class DeclaredReads (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, rule_of, siblings


class DeclaredReads(Base):
    """A crate declares the directories outside it that it reads by a literal path (`[package.metadata.coral] reads`),
    so tools/affected.py selects it when a file there changes. The controls plant their own crate and reads, so main's
    test code moving does not move them."""

    CRATE = "tests/verify/planted-reads"
    READ = ('const P: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../std/models/configs");\n'
            'fn main() { let _ = std::fs::read_dir(P); }\n')
    META = '\n[package.metadata.coral]\nreads = ["../../../std/models/configs"]\n'

    def plant(self, read: str, declared: bool) -> None:
        self.t.new_crate(self.CRATE, "coral-planted-reads", files={"src/lib.rs": "//! Planted.\n", "tests/r.rs": read})
        if declared:
            self.t.append(f"{self.CRATE}/Cargo.toml", self.META)

    def test_undeclared_read_dir_is_refused(self):
        # Negative control: an out-of-crate read with no `reads` entry.
        self.plant(self.READ, declared=False)
        self.only_vla("declared-reads", "reads `std/models/configs` outside its directory")

    def test_declared_read_dir_passes(self):
        # Must pass: the same read with its entry declared.
        self.plant(self.READ, declared=True)
        rule = "declared-reads"
        self.assertEqual([e for e in self.t.vla(rules=siblings(rule)) if rule_of(e) == rule], [])

    def test_in_crate_read_passes(self):
        # Must pass: a read inside the crate needs no entry.
        self.plant('const P: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/x.bin");\n'
                   'fn main() { let _ = std::fs::read(P); }\n', declared=False)
        rule = "declared-reads"
        self.assertEqual([e for e in self.t.vla(rules=siblings(rule)) if rule_of(e) == rule], [])
