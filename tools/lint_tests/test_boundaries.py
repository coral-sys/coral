"""Lint controls: class Boundaries (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import re

from lint_harness import ENGINE, STATE, Base, crate_path, crates_by_name, module_of

CORE_LIB = crate_path("coral-spec", "src/lib.rs")
SERVER = crate_path("coral-server-command", "src/lib.rs")


class Boundaries(Base):
    """Core minimality: no model or vendor names in the shared layers."""

    GHOST_CRATE = "tools/offline/planted-ghost"
    # The crates in a folder of the H100's or of CUDA's, whatever they are called: a pattern of their names would be red for each new one.
    H100_CODE = "(?:" + "|".join(sorted(n for n, d in crates_by_name().items() if any(re.match(r"(?:h100|cuda)(?![a-z])", part) for part in d.split("/")))) + ")"

    def test_ghost_trait_impl_in_unverified_crate(self):
        # A crate that implements a trait of verus! without `verify = true` passes plain cargo, but Verus, building it as a
        # dependency of another, fails with E0046 (the trait's spec fns are missing).
        self.t.new_crate(self.GHOST_CRATE, "coral-planted-ghost", [crate_path("coral-runtime-plugin")], {
            "src/lib.rs": "//! Planted.\n\n/// Planted.\npub struct Planted;\n\n"
                          "impl coral_runtime_plugin::plugin::StepRule for Planted {}\n"})
        self.only_vla("ghost-trait-impls", "`coral-planted-ghost`, which Verus does not compile")

    def test_own_trait_of_a_ghost_trait_name_is_refused(self):
        # A crate's own trait named like coral-runtime-plugin's StepRule (declared inside verus!) is refused as a second
        # trait of that name, so an impl is always matched to the right one (ghost-trait-impls, verus_traits).
        self.t.new_crate(self.GHOST_CRATE, "coral-planted-ghost", [crate_path("coral-runtime-plugin")], {
            "src/lib.rs": "//! Planted.\n\n/// Planted.\npub struct Planted;\n\n/// Planted.\npub trait StepRule {\n"
                          "    /// Planted.\n    fn n(&self) -> u64;\n}\n\nimpl StepRule for Planted {\n"
                          "    fn n(&self) -> u64 {\n        0\n    }\n}\n"})
        self.only_vla("ghost-trait-impls", "trait `StepRule` is declared 2 times")

    def test_flux_name_in_runtime(self):
        self.t.append(STATE, "pub const FLUX_STEPS: u32 = 4;\n")
        self.only_vla("model-name", "FLUX_STEPS")

    def test_model_name_in_the_shared_server(self):
        self.t.append(SERVER, "pub const PLANTED_ARCH: &str = \"LlamaForCausalLM\";\n")
        self.only_vla("model-name", SERVER)

    def test_model_name_in_core_and_the_serving_blocks(self):
        # All of core/ and runtime/ is covered, a new crate included; a model plugin may name its model.
        name = "pub const PLANTED_ARCH: &str = \"LlamaForCausalLM\";\n"
        for path in (crate_path("coral-math", "src/lib.rs"), CORE_LIB,
                     crate_path("coral-plan-verifier", "src/lib.rs"), crate_path("coral-runtime-execution", "src/lib.rs")):
            with self.subTest(path):
                self.t.reset()
                self.t.append(path, name)
                self.only_vla("model-name", path)
        self.t.reset()
        self.t.new_crate("core/planted", "coral-planted-core", files={"src/lib.rs": name})
        self.only_vla("model-name", "core/planted/src/lib.rs")
        self.t.reset()
        self.t.append(crate_path("coral-model-llama31", "src/lib.rs"), name)
        self.assertEqual(self.new_findings(rules=("model-name",)), [])

    def test_model_name_in_the_shared_plugins_and_roots(self):
        # All of std/ but the models' own places, and the roots that several models share.
        for crate in self.cases(("coral-device-h100", "coral-policy-prefix-cache", "coral-shared-h100")):
            with self.subTest(crate):
                self.t.append(crate_path(crate, "src/lib.rs"), 'const PLANTED: &str = "llama";\n')
                self.only_new("model-name", "llama")


    def test_the_short_name_of_a_model_is_one_and_a_recorded_build_is_none(self):
        at = crate_path("coral-kernel-h100", "src/catalog.rs")
        for name in self.cases(("dsv2_steps", "of_dsv4", "PLANTED_DSV2")):
            with self.subTest(name):
                self.t.append(at, f"/// Planted.\npub fn {name}() {{}}\n")
                self.only_new("model-name", name)

    def test_the_name_of_a_recorded_build_passes(self):
        self.t.append(crate_path("coral-kernel-h100", "src/catalog.rs"), "/// Planted.\npub fn planted_build() -> &'static str {\n    \"lt_dsv2_q\"\n}\n")
        self.assertEqual(self.new_findings(rules=("model-name",)), [])

    def test_the_same_name_in_its_own_model_passes(self):
        self.t.append(crate_path("coral-model-llama31", "src/lib.rs"), 'const PLANTED: &str = "llama";\n')
        self.assertEqual(self.new_findings(rules=("model-name",)), [])

    # A model of a new name needs no new word: every model crate's identifier begins with coral_model_.
    MODEL_USE = "use coral_model_diffusion::graph;\n"

    def test_a_model_crate_named_in_the_shared_server(self):
        self.t.append(crate_path("coral-server-startup", "src/lib.rs"), self.MODEL_USE)
        self.only_new("model-name", "coral_model_diffusion")

    def test_a_model_crate_named_in_the_tests_of_the_shared_server_passes(self):
        self.t.append(crate_path("coral-server-startup", "src/boot/tests.rs"), self.MODEL_USE)
        self.assertEqual(self.new_findings(rules=("model-name",)), [])

    def test_vendor_library_string_in_engine(self):
        self.t.append(ENGINE, "pub const PLANTED_LIB: &str = \"libcublasLt.so\";\n")
        self.only_vla("vendor-symbols", "cublas")

    def test_vendor_identifier_in_runtime(self):
        self.t.append(STATE, "pub const PLANTED_HIP_STREAMS: u32 = 4;\n")
        self.only_vla("vendor-symbols", "PLANTED_HIP_STREAMS")

    def test_vendor_identifier_in_the_verified_core(self):
        # All of core/ but the vendor bindings is covered, a new core crate included.
        self.t.new_crate("core/planted", "coral-planted-core", files={"src/lib.rs": "pub fn planted() { cudaMalloc(); }\n"})
        self.only_vla("vendor-symbols", "cudaMalloc")

    def test_vendor_identifier_in_new_std_kind(self):
        # A std/<kind> crate that does not exist yet is covered without editing the rule.
        self.t.member("std/planted-kind/x")
        self.t.write("std/planted-kind/x/Cargo.toml", "[package]\nname = \"coral-planted-kind\"\nversion = \"0.1.0\"\n")
        self.t.write("std/planted-kind/x/src/lib.rs", "pub fn planted() { cudaMalloc(); }\n")
        self.only_vla("vendor-symbols", "cudaMalloc")

    # The executor controls write their crate from scratch: std/executors is in vendor-symbols's `std/**` scope whether
    # or not main has a crate there, so no deletion on main can take the planting site away.
    EXECUTOR = "std/executors/planted"

    def plant_executor(self, text: str) -> None:
        self.t.member(self.EXECUTOR)
        self.t.write(f"{self.EXECUTOR}/Cargo.toml", '[package]\nname = "coral-executor-planted"\nversion = "0.1.0"\n')
        self.t.write(f"{self.EXECUTOR}/src/lib.rs", text)

    def test_vendor_binding_in_executors(self):
        """std/executors is vendor-neutral: a whole-step vendor binding planted there is refused (its home is
        std/backends/<hw>)."""
        self.plant_executor("pub struct PlantedPjRt;\n")
        self.only_vla("vendor-symbols", "PlantedPjRt")

    def test_neuron_runtime_name_in_executors(self):
        self.plant_executor("pub fn planted(nrt_handle: u32) -> u32 { nrt_handle }\n")
        self.only_vla("vendor-symbols", "nrt_handle")

    def test_interconnect_name_in_core(self):
        self.t.append(STATE, "pub enum PlantedLink { NeuronLink }\n")
        self.only_vla("vendor-symbols", "NeuronLink")

    # vendor-symbols carves out exactly std/kernels/mi210 and std/kernels/h100 with the crates that it is made of (a device's plugin names its kernels and libraries
    # as data): a catalog's names pass there and are refused in every other crate, a new sibling kernel crate included
    # (std/kernels/cpu-ref holds kernel data only, no crate: the workspace excludes it).
    CATALOG_ID = 'pub const PLANTED_ID: &str = "coral.mi210/lt_l31_tp1_head";\n'
    RCCL_CALL = 'pub const PLANTED_CALL: &str = "rccl_all_reduce_sum_h4096_bf16";\n'

    def test_kernel_catalog_names_pass_in_mi210(self):
        self.t.append(crate_path("coral-kernel-mi210", "src/lib.rs"), self.CATALOG_ID + self.RCCL_CALL)
        self.clean_vla()

    H100_ID = 'pub const PLANTED_ID: &str = "coral.h100/fi_rmsnorm_bf16_v8";\n'

    def test_kernel_catalog_names_pass_in_h100(self):
        self.t.append(crate_path("coral-kernel-h100", "src/lib.rs"), self.H100_ID)
        self.clean_vla()

    def test_a_device_name_in_the_shared_conversion_of_declarations_is_refused(self):  # each card's device initialization asks its own texts
        for f in self.cases(("src/lib.rs", "src/turned.rs")):
            with self.subTest(file=f):
                self.t.append(crate_path("coral-plan-kernel-declarations", f), self.H100_ID)
                self.only_vla("vendor-symbols", "h100")

    def test_h100_catalog_name_in_a_new_kernel_crate(self):
        self.t.new_crate("std/kernels/planted", "coral-kernel-planted", files={"src/lib.rs": self.H100_ID})
        self.only_vla("vendor-symbols", "h100")

    TPU_USE = "pub fn planted(of_tpu_chips: u64) -> u64 { of_tpu_chips }\n"

    def test_the_name_of_a_crate_of_ours_is_no_vendors(self):
        # Permitted control: an import of a crate that is named after the chips, in a folder of the chips.
        self.t.new_crate("std/tpu/planted", "coral-tpu-planted", files={"src/lib.rs": "use coral_tpu_layout as layout;\npub use coral_planted_tpu::root;\npub const A: &str = \"coral_tpu_program\";\n"})
        self.assertFalse([e for e in self.new_findings(rules=("vendor-symbols",)) if "vendor-symbols" in e])

    def test_any_other_name_of_the_chips_is_refused_beside_it(self):
        # Negative controls: in every folder of the chips, those included that name only our own crates today, a call of the vendor's library, its variable, its
        # file and a word of the chips are found; so is a name that only begins as ours do.
        planted = (("pub fn planted() { libtpu_initialize(); }\n", "libtpu"), ("pub fn planted() { TPU_Initialize(); }\n", "TPU_"),
                   ('pub const A: &str = "TPU_TOPOLOGY";\n', "TPU_"), (self.TPU_USE, "of_tpu_chips"), ("pub fn coralx_tpu_open() {}\n", "coralx_tpu_open"),
                   ("pub fn planted() { coral_TPU_Initialize(); }\n", "coral_TPU_Initialize"))
        for crate in ("coral-tpu-layout", "coral-tpu-program", "coral-tpu-validate"):
            for text, word in self.cases(planted):
                with self.subTest(crate=crate, word=word):
                    self.t.reset()
                    self.t.append(crate_path(crate, "src/lib.rs"), text)
                    self.only_vla("vendor-symbols", word)

    def test_a_vendor_name_in_the_shared_simt_backend_is_refused(self):  # it names none since RCCL's settings stand in HIP's crate
        self.t.append(crate_path("coral-backend-gpu", "src/lib.rs"), self.RCCL_CALL)
        self.only_vla("vendor-symbols", "rccl")

    # A root that picks a device names it, in its one file; coral-runtime-serving, generic over the device, names none.
    ROOT = "coral-shared-mi210"

    def test_a_device_name_passes_in_the_file_of_a_root_that_picks_it(self):
        self.t.append(crate_path(self.ROOT, "src/lib.rs"), self.CATALOG_ID)
        self.clean_vla(rule="vendor-symbols")

    def test_each_word_of_a_model_a_layer_or_a_vendor_in_core_is_refused_by_its_rule(self):
        words = {"model-name": ("qwen", "gemma", "llama", "deepseek"), "layer-purity": ("fa3", "gdn", "mla", "moe"),
                 "vendor-symbols": ("cuda", "hip", "mi210", "h100", "sm90", "gfx90a", "nccl", "rccl")}  # sm90 and gfx90a: the H100 and the MI210 to their compilers
        for rule, word in self.cases([(rule, word) for rule, some in words.items() for word in some]):
            with self.subTest(rule=rule, word=word):
                self.t.append(crate_path("coral-spec", "src/lib.rs"), f"pub fn planted_{word}_rows() {{}}\n")
                self.only_vla(rule, word)

    def test_a_device_name_in_any_file_of_coral_runtime_serving_is_refused(self):
        lib = 'const PLANTED_LIB: &str = "hipBLASLt mi210";\n'
        for f, text, word in self.cases([("src/lib.rs", self.CATALOG_ID, "mi210"), ("src/refused.rs", self.CATALOG_ID, "mi210"),
                                         ("src/wire_specs.rs", self.CATALOG_ID, "mi210"), ("src/lib.rs", lib, "hipBLAS")]):
            with self.subTest(file=f, word=word):
                self.t.append(crate_path("coral-runtime-serving", f), text)
                self.only_vla("vendor-symbols", word)

    def test_a_device_name_in_another_file_or_another_root_is_refused(self):  # a new root that names one gets a line of its own
        for rel in self.cases((crate_path(self.ROOT, "src/planted.rs"), "engines/shared/planted-root/src/lib.rs")):
            with self.subTest(file=rel):
                if rel.startswith("engines/shared/planted-root/"):
                    self.t.new_crate("engines/shared/planted-root", "coral-planted-root", files={"src/lib.rs": self.CATALOG_ID})
                else:
                    self.t.write(rel, self.CATALOG_ID)
                self.only_vla("vendor-symbols", rel)

    def test_the_facade_of_std_names_models_and_vendors_in_its_one_file(self):
        named = {"model-name": "pub use coral_model_planted::Llama99;\n", "vendor-symbols": "pub use coral_driver_planted::PlantedCuda;\npub fn planted(cuda: u8) {}\n"}
        places = (crate_path("coral-std", "src/lib.rs"), crate_path("coral-std", "src/planted.rs"), "std/planted-kind/x/src/lib.rs")
        for rule, rel in self.cases([(rule, rel) for rule in named for rel in places]):
            with self.subTest(rule=rule, file=rel):
                if rel == places[0]:
                    self.t.append(rel, named[rule])
                    self.clean_vla(rule=rule)
                    continue
                if rel == places[2]:
                    self.t.new_crate("std/planted-kind/x", "coral-planted-kind", files={"src/lib.rs": named[rule]})
                else:
                    self.t.write(rel, named[rule])
                self.only_vla(rule, rel)

    def test_kernel_catalog_name_in_a_new_kernel_crate(self):
        self.t.new_crate("std/kernels/planted", "coral-kernel-planted", files={"src/lib.rs": self.CATALOG_ID})
        self.only_vla("vendor-symbols", "mi210")

    def test_kernel_catalog_name_in_laws(self):
        self.t.new_crate("std/rewrites/planted", "coral-laws-planted", files={"src/lib.rs": self.CATALOG_ID})
        self.only_vla("vendor-symbols", "mi210")

    def test_rccl_call_name_in_engine(self):
        self.t.new_crate("runtime/planted", "coral-engine-planted", files={"src/lib.rs": self.RCCL_CALL})
        self.only_vla("vendor-symbols", "rccl")

    def test_mi210_names_pass_in_its_applications_only(self):
        # An application on the MI210 names its device; the shared server and the binary may not, but for the binary's list of applications.
        self.t.append(crate_path("coral-llama31-mi210", "src/lib.rs"), self.CATALOG_ID + self.RCCL_CALL)
        self.clean_vla(rule="vendor-symbols")

    def test_mi210_name_in_the_shared_server_and_the_binary(self):
        for f in self.cases((SERVER, crate_path("coral-cli", "src/main.rs"))):
            with self.subTest(file=f):
                self.t.append(f, self.CATALOG_ID)
                self.only_vla("vendor-symbols", "mi210")

    def test_vendor_names_in_comments_and_lookalikes_pass(self):
        self.t.append(ENGINE, "// cuda, hip and NeuronLink in a comment\n"
                              "pub const PLANTED_OWNERSHIP_OUTPUT_CHIP_SHIP: &str = \"relationship output\";\n")
        self.clean_vla()

    def test_stale_allowlist_entry_is_refused(self):
        """verus-lint itself refuses an `exclude` entry of a ratcheted rule that keeps out no finding
        (`report_unused_exclude`): a clean file listed in vendor-symbols."""
        clean = module_of("coral-kernel-manifest")
        self.t.judges = (clean,)
        self.t.edit("config/lint-rules/vendor-symbols.toml", "exclude = [\n", f'exclude = [\n  "{clean}",\n')
        self.only_vla("vendor-symbols", f"exclude entry `{clean}` keeps out no finding")

    # Plugin names (the std plugin layers' `names` in config/layers/): a crate's plugin class matches where it lives.

    def test_std_crate_without_a_plugin_name(self):
        self.t.new_crate(crate_path("coral-frontend-openai", "thing"), "coral-stdthing")
        self.only_strata("`coral-stdthing`", "layer `server/frontends` holds only crates named `coral-frontend`")

    def test_plugin_named_crate_in_the_tcb(self):
        self.t.edit("config/layers/012-support-sha256.toml", 'crates = ["coral-tcb"]', 'crates = ["coral-tcb", "coral-frontend-x"]')
        self.t.new_crate("support/sha256/x", "coral-frontend-x")
        self.only_strata("`coral-frontend-x`", "is named like layer `server/frontends`")

    def test_ffi_binding_is_never_a_plugin(self):
        self.t.new_crate(crate_path("coral-frontend-openai", "rocm"), "coral-frontend-rocm-ffi")
        self.only_strata("`coral-frontend-rocm-ffi`", "(not `*-ffi`")

    def test_a_device_opener_in_plain_rust_is_refused(self):
        # `BackendOpener`'s ensures are what every opened handle's facts rest on, so an impl Verus does not check is refused.
        self.t.append(crate_path("coral-llama31-mi210", "src/lib.rs"),
                      "/// Planted.\npub struct Planted;\n"
                      "impl coral_runtime_plugin::plugin::open::BackendOpener for Planted {}\n")
        self.only_vla("ghost-trait-impls", "BackendOpener")

    def test_a_shipped_crate_never_depends_on_the_test_plans(self):
        # They hold kernels that a test declares (`made_up`), which make a deployment certified.
        for crate in self.cases(("coral-llama31-mi210", "coral-server-device-mi210", "coral-shared-mi210", "coral-server-command", "coral-cli")):
            with self.subTest(crate=crate):
                self.t.reset()
                self.t.add_dep(crate_path(crate), crate_path("coral-test-plans"))
                errs = self.t.strata()
                layer = [e for e in errs if f"`{crate}` -> `coral-test-plans` (" in e and f"not `{crate_path('coral-test-plans')}`" in e]
                self.assertEqual(len(layer), 1, "\n".join(errs))
                h100_pins = r"coral-(?:deepseek4-h100|qwen36-h100-fp8)-pins"  # what an H100's server of one model opens: an MI210's root reaches neither
                # The test plans link the engine and both cards. So the server, and the shared boot through it, reach the engine, and what stands on an MI210's crate reaches the H100's code: refused for that too, and for nothing else.
                also = {"coral-server-command": r"`deny_reach`", "coral-cli": r"(?!)"}.get(crate, r"^error\[\w+\]: [\w/]*/mi210[\w-]*/Cargo\.toml: .*(`(%s)` is reachable|reaches `(%s)`)" % ((f"{self.H100_CODE}|{h100_pins}",) * 2))
                # The plans link the simulated device too, which nothing that ships reaches: each of its crates is refused by name.
                held = ("coral-simulated-backend", "coral-simulated-driver", "coral-block-diffusion-plugins")
                # And they link the models, which no crate under server/ reaches: the card's root is a dependency of its server/devices crate.
                of_model = lambda e: "in `server/*`)" in e and "`coral-model-" in e
                self.assertEqual([e for e in errs if e not in layer and not re.search(also, e) and not of_model(e) and not ("`deny_reach`" in e and any(f"-> `{x}`" in e for x in held))], [])
                print(f"  [{self._testMethodName}] rejected as expected: {layer[0]}")
