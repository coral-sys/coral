"""Lint controls: class SimtDeviceMakers (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import ENGINE, Base, crate_path

RULE = "simt-device-makers"
HIP = crate_path("coral-backend-hip", "src/vendor/raw.rs")
CUDA = crate_path("coral-backend-cuda", "src/vendor/raw.rs")
RCCL = crate_path("coral-backend-hip", "src/rccl.rs")
NCCL = crate_path("coral-backend-cuda", "src/nccl.rs")
MI210 = crate_path("coral-device-mi210", "src/vendor.rs")
H100 = crate_path("coral-device-h100", "src/vendor.rs")


class SimtDeviceMakers(Base):
    """config/lint-rules/simt-device-makers.toml: only the target's device initialization makes a GPU's device."""

    def test_another_crate_that_opens_a_gpu_is_refused(self):
        # Negative controls: engine code opens a device of its own, by the type and by the backend's wrapper, or a library on one.
        calls = (("Gpu::<V>::open_leased(0, o)", "open_leased"), ("HipGpu::open_leased(0, o)", "open_leased"), ("coral_backend_hip::vendor::open_device(0, &c)", "open_device"),
                 ("coral_backend_cuda::vendor::open_device(0, &r, &d)", "open_device"),
                 ("<<Mi210Vendor as VendorOpener>::Driver>::open_on_device(0)", "open_on_device"),
                 ("<<Mi210Vendor as VendorOpener>::Driver>::open_pinned(&closure, 0)", "open_pinned"),
                 ("<<H100Vendor as VendorOpener>::Driver>::open_pinned(&closure, 0)", "open_pinned"),
                 ("<<Mi210Vendor as VendorOpener>::Driver as VendorBlas>::open_blas(code, bind)", "open_blas"),
                 ("lib.blas_like(bind)", "blas_like"),
                 ("LtHandle::blas_on(lib, bind)", "blas_on"),
                 ("vendor::open_hip(0, &c)", "open_hip"),
                 ("vendor::open_hipblaslt(&mut d, &f, so)", "open_hipblaslt"), ("vendor::open_collectives(&d, g, &r, &p)", "open_collectives"),
                 ("vendor::prepare_group(2, &w, &t)", "prepare_group"), ("PreparedGroup::for_world(2, &w, &t)", "for_world"), ("HipCollectives::opened_library(l, 2, f)", "opened_library"), ("rccl::open_rccl(&d, g, &r, &p)", "open_rccl"),
                 ("vendor::open_rocm_files(&c)", "open_rocm_files"), ("dev.open_blaslt(code)", "open_blaslt"), ("Gpu::<V>::open_blaslt(&mut d, code)", "open_blaslt"),
                 ("dev.open_blaslt_like(&first)", "open_blaslt_like"),
                 ("vendor::open_cuda(0, &r, &d)", "open_cuda"), ("vendor::open_cuda_with_untested_driver(0, &r, &d, 580, 1)", "open_cuda_with_untested_driver"),
                 ("coral_backend_cuda::vendor::open_device_with_untested_driver(0, &r, &d, 580, 1)", "open_device_with_untested_driver"), ("vendor::open_cublaslt(&mut d, &f)", "open_cublaslt"),
                 ("vendor::open_cuda_files(&r, &d)", "open_cuda_files"), ("vendor::look_before_all(2, &w, &b)", "look_before_all"), ("NcclGroup::for_world(2, &w, &t)", "for_world"), ("CudaCollectives::opened_library(l, 2, f)", "opened_library"),
                 ("nccl::open_nccl(&d, g, &n, &p)", "open_nccl"))
        for call, name in self.cases(calls):
            with self.subTest(call=call):
                self.t.append(ENGINE, f"\nfn planted() {{ let _ = {call}; }}\n")
                self.only_vla(RULE, name)

    def test_a_caller_dropped_from_the_list_is_refused(self):
        # Negative controls: the rule sees each real call, a target's startup and those below the vendors' wrappers, method calls among them.
        rows = (("open_hip", MI210), ("open_hipblaslt", MI210), ("open_collectives", MI210), ("prepare_group", MI210), ("look_before_all", MI210), ("open_cuda", H100), ("open_cuda_with_untested_driver", H100), ("open_cublaslt", H100),
                ("open_blaslt", CUDA),
                ("open_blaslt_like", HIP), ("open_rccl", HIP), ("for_world", HIP), ("opened_library", RCCL),
                ("open_nccl", CUDA), ("for_world", CUDA), ("opened_library", NCCL))
        for name, caller in self.cases(rows):
            with self.subTest(call=name, caller=caller):
                self.t.judges = (caller,)
                rule = "config/lint-rules/simt-device-makers.toml"
                line = next(l for l in (self.t.root / rule).read_text().splitlines() if f'function = "{name}",' in l)
                home, allow = line.split("allow = ")
                self.assertIn(f'"{caller}"', allow)
                self.t.edit(rule, line, home + "allow = " + allow.replace(f'"{caller}"', '"none.rs"'))
                self.only_vla(RULE, name)
