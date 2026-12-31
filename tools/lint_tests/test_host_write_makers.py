"""Lint controls: class HostWriteMakers (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "host-write-makers"
OTHER = crate_path("coral-runtime-plugin", "src/plugin/held.rs")


class HostWriteMakers(Base):
    """config/lint-rules/host-write-makers.toml: one maker each for a fillable slot, for the right to read a slot and
    for the names of host bytes."""

    def test_another_module_that_makes_one_is_refused(self):
        # Negative controls: a module beside the two makers calls them; the type's visibility alone lets it.
        calls = (
            ("FillSlot::<B>::of(s)", "FillSlot"),
            ("HostReadPermit::of::<B>(s)", "HostReadPermit"),
            ("HostAddresses::above(a, 0)", "HostAddresses"),
        )
        for call, name in self.cases(calls):
            with self.subTest(call=call):
                self.t.append(OTHER, f"\nfn planted() {{\n    let _ = {call};\n}}\n")
                self.only_vla(RULE, name)

    def test_a_maker_dropped_from_the_list_is_refused(self):
        # Negative control: the rule sees the real calls, so its lists are the callers main has.
        plugin = "runtime/plugin/src/plugin"
        makers = (("host", "fill", "FillSlot"), ("host", "fill", "HostReadPermit"), ("arena", "host_sources", "HostAddresses"))
        for maker, home, name in self.cases(makers):
            with self.subTest(name=name):
                self.t.judges = (f"{plugin}/{maker}.rs",)
                function = "above" if name == "HostAddresses" else "of"
                entry = f'type = "{name}", function = "{function}", home = ["{plugin}/{home}.rs"], allow = '
                self.t.edit("config/lint-rules/host-write-makers.toml", f'{entry}["{plugin}/{maker}.rs"]', f"{entry}[]")
                self.only_vla(RULE, name)
