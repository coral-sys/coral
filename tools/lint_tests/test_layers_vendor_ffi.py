"""Lint controls: class LayersVendorFfi (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import LayersCase, crate_path


class LayersVendorFfi(LayersCase):
    """cargo-strata: no layer above the TCB imports a vendor FFI crate, and the FFI test fakes stay dev-only."""

    # Only tests may depend on the vendor bindings, whose safe opens return a runtime with no rank lease (layer
    # std/drivers).
    def test_a_plugin_never_imports_vendor_ffi(self):
        self.edge(crate_path("coral-frontend-openai"), crate_path("coral-driver-cuda"))

    def test_core_runtime_never_imports_vendor_ffi(self):
        self.edge(crate_path("coral-kernel-manifest"), crate_path("coral-driver-hip"))

    # tests/ffi-fakes holds `unsafe` that tcb-unsafe excludes, so strata keeps it to dev edges (strata.toml: every
    # crate's deny_reach, and cuda-ffi's and hip-ffi's exact normal/build allow list).
    def fakes_refused(self) -> list[str]:
        errs = self.t.strata()
        self.assertTrue(errs, "expected a cargo-strata violation, got none")
        self.assertTrue(all("coral-ffi-fakes" in e for e in errs), "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")
        return errs

    def test_ffi_fakes_never_a_normal_dependency(self):
        self.t.add_dep(crate_path("coral-driver-cuda"), crate_path("coral-ffi-fakes"))
        self.fakes_refused()

    def test_ffi_fakes_never_a_build_dependency(self):
        self.t.add_dep(crate_path("coral-driver-hip"), crate_path("coral-ffi-fakes"), "build-dependencies")
        self.fakes_refused()

    def test_ffi_fakes_named_only_by_the_vendor_ffi_crates(self):
        self.t.add_dep(crate_path("coral-driver-ffi"), crate_path("coral-ffi-fakes"), "dev-dependencies")
        self.fakes_refused()

    # tests/fake-driver holds `unsafe` that tcb-unsafe excludes for that one directory (the fake-driver constructor call
    # and the fake's callbacks), so no crate may reach it: a shipped crate naming it is refused (strata.toml deny_reach).
    # coral-fake-driver's library names the fakes through a normal edge (its `fake_device`), which is why tests/ffi-fakes
    # left the deny_reach list: any other crate's normal edge to them is still refused, by its layer.
    def test_ffi_fakes_never_a_normal_dependency_of_another_test_crate(self):
        self.t.add_dep(crate_path("coral-test-plans"), crate_path("coral-ffi-fakes"))
        self.fakes_refused()

    def test_ffi_fakes_never_a_normal_dependency_of_a_shipped_crate(self):
        self.t.add_dep(crate_path("coral-backend-gpu"), crate_path("coral-ffi-fakes"))
        self.fakes_refused()

    def test_fake_driver_never_reached_by_a_shipped_crate(self):
        self.t.add_dep(crate_path("coral-backend-gpu"), crate_path("coral-fake-driver"))
        errs = self.t.strata()
        self.assertTrue(errs, "expected a cargo-strata violation, got none")
        self.assertTrue(any("coral-fake-driver" in e for e in errs), "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")
