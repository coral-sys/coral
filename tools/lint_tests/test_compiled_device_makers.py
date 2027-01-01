"""Lint controls: class CompiledDeviceMakers (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import ENGINE, Base, crate_path

RULE = "compiled-device-makers"
FILE = f"config/lint-rules/{RULE}.toml"
VENDOR = crate_path("coral-device-tpu-vendor", "src/lib.rs")


class CompiledDeviceMakers(Base):
    """config/lint-rules/compiled-device-makers.toml: who opens the driver and the library under it."""

    def test_another_crate_that_opens_the_chips_is_refused(self):
        # Negative controls: the library, by its type and by an alias of it, since the driver is made of an open library alone.
        calls = (("coral_driver_pjrt::client::Plugin::open_plugin(&p, None)", "open_plugin"),
                 ("{ use coral_driver_pjrt::client::Plugin as Library; Library::open_plugin(&p, None) }", "open_plugin"))
        for call, name in self.cases(calls):
            with self.subTest(call=call):
                self.t.append(ENGINE, f"\nfn planted() {{ let _ = {call}; }}\n")
                self.only_vla(RULE, name)

    def test_a_caller_dropped_from_the_list_is_refused(self):
        # Negative controls: the rule sees each real call. With the list whole they pass, which the lint of the tree itself shows.
        for name, caller in self.cases((("open_plugin", VENDOR),)):
            with self.subTest(call=name, caller=caller):
                self.t.judges = (caller,)
                text = (self.t.root / FILE).read_text()
                self.assertEqual(text.count(f'"{caller}"'), 1)
                at = text.rindex(f'"{caller}"')
                line = next(l for l in text.splitlines(keepends=True) if text.index(l) <= at < text.index(l) + len(l))
                before, after = line.rsplit(f'"{caller}"', 1)
                self.t.edit(FILE, line, before + '"none.rs"' + after)
                self.only_vla(RULE, name)
