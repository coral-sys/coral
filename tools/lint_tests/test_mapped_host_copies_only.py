"""Lint controls: class MappedHostCopiesOnly (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, module_of, siblings

COPIES = "mapped-host-copies-only"


class MappedHostCopiesOnly(Base):
    """config/lint-rules/mapped-host-copies-only.toml: safe code reaches mapped pinned host memory only by copies, never a slice
    (common-ffi has no `as_bytes`, which would view a whole allocation)."""

    def test_as_bytes_brought_back_is_refused(self):
        # Negative control: a whole-allocation view defined on MappedHostAlloc.
        self.t.append(module_of("coral-driver-ffi", "struct MappedHostAlloc"),
                      "\nimpl MappedHostAlloc {\n    pub fn as_bytes(&self) -> &[u8] {\n"
                      "        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }\n    }\n}\n")
        self.only_vla(COPIES, "mapped host memory is reached only by copies")

    def test_copies_pass(self):
        # Must pass: a caller copying the bytes out, and prose that names the view.
        self.t.append(module_of("coral-driver-ffi", "struct MappedHostAlloc"),
                      "\n// The old as_bytes handed out a slice.\n#[allow(dead_code, reason = \"a planted control\")]\n"
                      "fn planted_copy(m: &MappedHostAlloc) -> Vec<u8> {\n    m.to_vec(0, 1).unwrap_or_default()\n}\n")
        rules = siblings(COPIES)
        errs = [e for e in self.t.vla(rules=rules) if f"[{COPIES}]" in e]
        self.assertEqual(errs, [])
