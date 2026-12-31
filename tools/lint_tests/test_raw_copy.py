"""Lint controls: class RawCopy (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import ENGINE, PLUGIN, Base, crate_path

CORE_LIB = crate_path("coral-spec", "src/lib.rs")


# A model crate the control writes from scratch (std/models/*), so no deletion on main removes the plant site.
PLANTED_MODEL = "std/models/planted-forward"
FORWARD = f"{PLANTED_MODEL}/src/forward.rs"


class RawCopy(Base):
    def test_raw_copy_called_outside_its_forwards(self):
        # Negative control: `DriverRuntime::copy_raw` cannot see which allocation an address names (assumption device-store), so
        # engine, plugin and model code, and core code, may not call it.
        sites = (ENGINE, PLUGIN, FORWARD, CORE_LIB)
        forms = ("ffi.copy_raw(d, s, n)", "DriverRuntime::copy_raw(rt, d, s, n)", "<DriverRuntime>::copy_raw(rt, d, s, n)")
        for site, call in self.cases((s, c) for s in sites for c in forms):
            with self.subTest(site=site, call=call):
                if site == FORWARD:
                    # A model crate root forbids unsafe code (models-forbid-unsafe).
                    self.t.new_crate(PLANTED_MODEL, "coral-planted-forward",
                                     files={"src/lib.rs": "#![forbid(unsafe_code)]\n", "src/forward.rs": ""})
                self.t.append(site, f"fn x() {{ let _ = {call}; }}\n")
                self.only_vla("raw-copy-callsite", "DriverRuntime::copy_raw")

    def test_a_list_of_copies_called_outside_its_forward(self):
        # The same of `DriverRuntime::copy_batch`: its one caller is the GPU's list (`std/backends/gpu/src/device/gathered.rs`).
        for site in self.cases((ENGINE, PLUGIN)):
            with self.subTest(site=site):
                self.t.append(site, "fn x() { let _ = ffi.copy_batch(s, p); }\n")
                self.only_vla("raw-copy-callsite", "DriverRuntime::copy_batch")
