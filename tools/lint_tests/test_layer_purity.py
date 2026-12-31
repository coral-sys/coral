"""Lint controls: class LayerPurity (run by tools/test_lint.py; shared harness in lint_harness.py).

Rule layer-purity (config/lint-rules/layer-purity.toml) refuses a kernel-family or reference-engine name in an identifier
of core/, of a serving block (runtime/), of the shared server (server/) or of the `coral` binary (cli/). An application (engines/<model>/) is of one model and may name its families. A name planted in a new file is refused; the same file with the names only in a comment and
a string, or in identifiers that merely share letters, passes.
"""

from __future__ import annotations

from lint_harness import Base, crate_path

SERVER = crate_path("coral-server-command", "src/lib.rs")

NEW_CORE = crate_path("coral-kernel-manifest", "src/purity_control.rs")
NEW_BLOCK = "runtime/planted"
BINARY = crate_path("coral-cli", "src/main.rs")
APP = crate_path("coral-qwen36-h100", "src/lib.rs")


class LayerPurity(Base):
    def test_a_kernel_family_in_a_new_core_file_is_refused(self):
        self.t.write(NEW_CORE, "pub fn fa3_split_rows(n: u64) -> u64 { n }\n")
        self.only_new("layer-purity", "fa3")

    def test_a_kernel_family_in_the_binary_is_refused(self):
        for f in self.cases((BINARY, crate_path("coral-cli", "src/lib.rs"))):  # its list of applications too: it names crates, no family
            with self.subTest(file=f):
                self.t.append(f, "struct PlantedGdnWindow { len: u64 }\n")
                self.only_new("layer-purity", "Gdn")

    def test_an_application_may_name_its_models_families(self):  # positive control
        self.t.append(APP, "/// Planted.\npub struct PlantedGdnWindow { /// Planted.\npub len: u64 }\n")
        self.assertEqual(self.new_findings(rules=("layer-purity", "model-name")), [])

    def test_a_kernel_family_in_a_new_serving_block_is_refused(self):
        self.t.new_crate(NEW_BLOCK, "coral-planted-block", files={"src/lib.rs": "//! Planted.\npub fn mla_rows(n: u64) -> u64 { n }\n"})
        self.only_new("layer-purity", "mla")

    def test_a_kernel_family_in_the_shared_server_is_refused(self):
        self.t.append(SERVER, "pub fn moe_rows(n: u64) -> u64 { n }\n")
        self.only_new("layer-purity", SERVER)

    def test_an_upper_case_family_name_is_refused(self):
        self.t.write(NEW_CORE, "pub const MOE_ROWS: u64 = 8;\n")
        self.only_new("layer-purity", "MOE")

    def test_a_neutral_new_file_passes(self):
        # Names in a comment and a string, and identifiers whose letters only run across a family name inside another
        # word (named after core types: iface's ElemLayout, serve's SimtPacked, the spec's FromLatent; prefixed Planted,
        # the name one-name-one-type reserves, so no other rule sees a second type of one name): none is a word that
        # names a family.
        self.t.new_module(NEW_CORE, "// fa3, moe and gdn in a comment\npub const NOTE: &str = \"fa3 moe vllm\";\n"
                               "pub struct PlantedElemLayout;\npub struct PlantedSimtPacked;\npub struct PlantedFromLatent;\n"
                               "pub fn remove_rows(n: u64) -> u64 { n }\n")
        self.no_new()
