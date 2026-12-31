"""Lint controls: class MappedMemory (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import ENGINE, PLUGIN, Base


class MappedMemory(Base):
    def test_mapped_memory_made_outside_its_owner(self):
        # Negative control: `MappedDeviceMemory::unmap` waits for nothing (assumption device-store), so engine and plugin code may not make one, in either spelling.
        forms = ("MappedDeviceMemory::open(&rt, n, &[])", "<MappedDeviceMemory>::open(&rt, n, &[])")
        for site, call in self.cases((s, c) for s in (ENGINE, PLUGIN) for c in forms):
            with self.subTest(site=site, call=call):
                self.t.append(site, f"fn x() {{ let _ = {call}; }}\n")
                self.only_vla("mapped-memory-callsite", "MappedDeviceMemory::open")
