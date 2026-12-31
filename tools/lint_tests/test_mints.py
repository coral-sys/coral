"""Lint controls: class Mints (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import re

from lint_harness import ENGINE, MINT, PLUGIN, Base, crate_path, module_of, trust_assumption



class Mints(Base):
    def test_kernel_registered_outside_the_boot_entry(self):
        # Negative control: a production file registering a kernel by a direct `register_pinned` call instead of
        # through `coral_boot::register`.
        # The session crate (ENGINE) has no claim.rs, so claim-premises does not apply here; register-callsite refuses it.
        self.t.append(ENGINE, "fn x() { let _ = ffi.register_pinned(code, name, [1, 1, 1], [128, 1, 1], 49152); }\n")
        self.only_vla("register-callsite", "`DriverRuntime::register_pinned` called outside its authorized call sites")

    def test_loader_env_view_outside_common_ffi(self):
        # Negative control: a serving crate or a plugin judging a pinned load against an explicit (say, empty) loader
        # environment instead of the process's own; only common-ffi's two wrappers and test code may.
        for site, call, name in self.cases((
            (ENGINE, "PinnedTree::build_with_env(&files, &LoaderEnv::default())", "build_with_env"),
            (PLUGIN, "PinnedLibrary::open_with_env(&code, &LoaderEnv::default())", "open_with_env"),
        )):
            with self.subTest(call=call):
                self.t.append(site, f"fn x() {{ let _ = {call}; }}\n")
                self.only_new("loader-env-callsite", name)

    def test_lib_call_outside_the_live_adapter(self):
        # Negative control (assumption std/drivers/ffi): a raw-address library call issued anywhere but
        # the SIMT backend's BLASLt run (std/backends/gpu/src/device/blaslt.rs), say an
        # engine or a plugin building its own `LibMatmul`, is refused.
        for site, call, name in self.cases((
            (ENGINE, "lt.matmul_call(None, &call, &rt)", "matmul_call"),
            (PLUGIN, "lt.matmul_call(Some([0, 1, 0, 1]), &call, &rt)", "matmul_call"),
        )):
            with self.subTest(call=call):
                self.t.append(site, f"fn x() {{ let _ = {call}; }}\n")
                self.only_new("lib-call-callsite", name)

    # The trusted entry points that rule trusted-entry-callsite pins: their calls, the trust assumption whose `Authorized call
    # sites` cell permits them, and another file of the crate that defines them.
    ENTRIES = (("PinnedTuner::open", "coral_driver_ffi::PinnedTuner::open(&code)", "code-pin", MINT),
               ("PinnedTuner::open", "coral_driver_ffi::PinnedTuner::<R>::open(&code)", "code-pin", MINT),
               ("CudaClosure::require_pinned", "coral_driver_cuda::CudaClosure::require_pinned(&files, &builds)", "code-pin",
                crate_path("coral-driver-cuda", "src/lib.rs")),
               ("CudaClosure::require_with_untested_driver", "coral_driver_cuda::CudaClosure::require_with_untested_driver(&files, &builds, 580)", "code-pin",
                crate_path("coral-driver-cuda", "src/lib.rs")))

    # The rule's other entries, methods and plain functions, matched by name.
    METHODS = (("PinnedTuner::live_communicators", "t.live_communicators()", "code-pin", MINT),
               ("PinnedLibrary::function_address", "l.function_address(n)", "code-pin", MINT),
               ("DriverRuntime::graph_edges", "rt.graph_edges(0)", "graph-edges", MINT),
               ("end_at_once", "coral_driver_ffi::process_end::end_at_once(4)", "process-end", MINT),
               ("TensorMapEncoder::encode_tensor_map_tiled", "e.encode_tensor_map_tiled(&a)", "cuda-tensormap-encode",
                crate_path("coral-driver-cuda", "src/lib.rs")))

    def test_a_trusted_method_called_outside_its_sites(self):  # negative control: as below, for a call on a value
        for name, call, _, sibling in self.cases(self.METHODS):
            for site in (ENGINE, sibling):
                with self.subTest(site=site, call=call):
                    self.t.append(site, f"fn x() {{ let _ = {call}; }}\n")
                    self.only_vla("trusted-entry-callsite", f"`{name}` called outside its authorized call sites")

    def test_the_function_address_reader_is_the_one_site_its_row_names(self):
        # Negative control: with its one site taken out of the row, the real caller (live_communicators) is refused.
        self.authorize("code-pin", "PinnedLibrary::function_address", None)
        self.only_vla("trusted-entry-callsite", "`PinnedLibrary::function_address` called outside its authorized call sites")

    def test_a_trusted_entry_point_called_outside_its_sites(self):
        # Negative control (assumption code-pin): it names no call site, so a caller is refused in any
        # crate, another file of the defining crate included, whatever the path spelling.
        for name, call, _, sibling in self.ENTRIES:
            tail = call.split("::", 1)[1]
            ty, function = tail.replace("::<", "<").rsplit("::", 1)  # `T::<R>::open(..)` is `<T<R>>::open(..)`
            for site in (ENGINE, PLUGIN, sibling):
                for form in self.cases((call, tail, f"<{ty}>::{function}")):
                    with self.subTest(site=site, call=form):
                        self.t.append(site, f"fn x() {{ let _ = {form}; }}\n")
                        self.only_vla("trusted-entry-callsite", f"`{name}` called outside its authorized call sites")

    def test_a_trusted_entry_point_called_at_a_site_its_row_names(self):
        # Permitted control: the same caller passes once a reviewed edit of the assumption names its file, and only there: the
        # same call one file over is still refused.
        for name, call, row, _ in self.cases(self.ENTRIES + self.METHODS):
            with self.subTest(name=name):
                self.t.plants_only = True  # two lint runs a case over the whole tree were a sixth of all that the bars' lint controls cost
                self.authorize(row, name, PLUGIN)
                self.t.append(PLUGIN, f"fn x() {{ let _ = {call}; }}\n")
                self.assertFalse([e for e in self.t.vla(rules=("restricted_constructors",)) if "trusted-entry-callsite" in e])
                self.t.append(ENGINE, f"fn x() {{ let _ = {call}; }}\n")
                self.only_vla("trusted-entry-callsite", f"`{name}` called outside its authorized call sites")

    def authorize(self, row: str, name: str, site: str | None) -> None:
        """The line of trust assumption `row` for `name` names `site` beside the sites it has (None: it reads `none`)."""
        path = trust_assumption(row)
        line = next(ln for ln in (self.t.root / path).read_text().splitlines()
                    if ln.startswith(f"| `{row}` |") and f"`{name}`" in ln.split("|")[3])
        cells = line.split("|")
        had = "" if cells[4].strip() == "none" else cells[4].strip() + ", "
        if not site:
            self.t.judges = tuple(re.findall(r"`([^`]+\.rs)`", cells[4]))  # the real callers, which the assumption no longer names
        cells[4] = f" {had}`{site}` " if site else " none "
        self.t.edit(path, line, "|".join(cells))

    def test_a_trusted_type_renamed_outside_its_home(self):
        # Negative control: a rename would hide the call from the rule, so the rename itself is refused.
        for name, *_ in self.ENTRIES:
            ty = name.split("::")[0]
            for text, needle in self.cases(((f"use planted::{ty} as Hidden;\n", f"`{ty}` renamed to `Hidden`"),
                                            (f"type Hidden = planted::{ty};\n", f"`type Hidden` aliases `{ty}`"))):
                with self.subTest(text=text):
                    self.t.append(ENGINE, text)
                    self.only_vla("trusted-entry-callsite", needle)

    def test_rename_allowed_in_the_home_file_and_tests(self):
        self.t.append(module_of("coral-driver-ffi", "struct PinnedTuner"), "use crate::tuner::PinnedTuner as Tuner;\n")
        self.t.new_module(crate_path("coral-frontend-openai", "src/tests.rs"), "use coral_driver_ffi::PinnedTuner as Tuner;\n")
        self.clean_vla()

    def test_a_type_named_like_a_mint_is_not_a_mint(self):
        self.t.append(ENGINE, "struct KeyTableGenerated;\nfn generated() {}\nfn x() { Other::generated(); }\n")
        self.clean_vla()

    def test_tests_comments_and_strings_exempt(self):
        self.t.append(ENGINE, "// lt.matmul_call(x)\nconst S: &str = \"lt.matmul_call(x)\";\n"
                              "#[cfg(test)]\nmod planted { fn t() { lt.matmul_call(None, &c, &rt); } }\n")
        self.clean_vla()
