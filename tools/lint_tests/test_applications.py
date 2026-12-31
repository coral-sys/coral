"""Lint controls: class Applications (run by tools/test_lint.py; shared harness in lint_harness.py). An application (engines/<model>/<card>) is one model on one card; the binary (cli/) lists
applications and nothing else. Each planted fault here is refused by the name of the rule that it breaks. The rule own-vendor, which follows a way through other crates, has its planted faults in
tools/test_hygiene.py."""

from __future__ import annotations

import tomllib

import hygiene
from lint_harness import Base, crate_path, crates_by_name

CLI = crate_path("coral-cli")
QWEN, FP8 = crate_path("coral-qwen36-h100"), crate_path("coral-qwen36-h100-fp8")
SHARED = crate_path("coral-qwen36-defaults")

# A fault for each source rule that reads the applications and the binary: (rule, what is written, what its finding names).
FAULTS = (
    ("engines-no-proof", "verus! {\nproof fn planted() {}\n}\n", "in an application"),
    ("engine-no-sockets", "use std::net::TcpListener as Planted;\n", "std::net"),
    ("no-global-state", "static PLANTED: std::sync::OnceLock<u8> = std::sync::OnceLock::new();\n", "OnceLock"),
    ("no-print", 'fn planted() { println!("x"); }\n', "println"),
    ("public-surface-hidden", "/// Planted.\n#[doc(hidden)]\npub fn planted() {}\n", "doc(hidden)"),
    ("public-surface-plain", '/// Planted.\n#[cfg(feature = "mutant")]\npub fn planted() {}\n', "feature"),
    ("one-serving-loop", "fn serve_over() {}\n", "serve_over"),
    ("last-record-callsite", "fn planted() { build_one_request_record(); }\n", "build_one_request_record"),
    ("no-nested-ghost-seq", "/// Planted.\npub struct Planted { x: Seq<Seq<u8>> }\n", "Seq<Seq"),
    ("workspace-docs", "#[allow(missing_docs)]\npub fn planted() {}\n", "missing_docs"),
)


class Applications(Base):
    def refused(self, src: str, dst: str, *says: str) -> None:
        """The edge from the crate at `src` to the one at `dst` is refused, once with each of `says`."""
        self.t.add_dep(src, dst)
        edge, found = f"`{self.t.package(src)}` -> `{self.t.package(dst)}`", self.t.strata()
        for word in says:
            errs = [e for e in found if edge in e and word in e]
            self.assertEqual(len(errs), 1, f"{word}:\n" + "\n".join(found))
            print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_an_application_never_takes_the_other_card(self):
        for app, kind, other in self.cases([(a, k, o) for a, o in (("coral-llama31-mi210", "h100"), ("coral-gemma3-mi210", "h100"), ("coral-llama31-h100", "mi210"), ("coral-qwen36-h100-fp8", "mi210")) for k in ("server-device", "kernel")]):
            with self.subTest(app=app, kind=kind):
                src, dst = crate_path(app), crate_path(f"coral-{kind}-{other}")
                self.refused(src, dst, f"layer `{src}` may depend on")

    def test_an_application_never_uses_another_models(self):
        for src, dst in self.cases((("coral-qwen36-h100", "coral-llama31-h100"), ("coral-deepseek2-h100", "coral-llama31-h100"), ("coral-llama31-h100", "coral-qwen36-defaults"))):
            with self.subTest(src=src, dst=dst):
                self.refused(crate_path(src), crate_path(dst), f"layer `{crate_path(src)}` may depend on", "only where their captures agree")

    def test_the_two_of_one_model_are_built_apart(self):
        """FP8's tests use the other, so its layer lists it, and only the reach rule keeps it out of a build."""
        self.t.add_dep(FP8, QWEN)
        errs = [e for e in self.t.strata() if "`coral-qwen36-h100` is reachable through normal dependencies" in e and "`coral-qwen36-h100-fp8`" in e]
        self.assertEqual(len(errs), 1, "\n".join(self.t.strata()))

    def test_what_a_models_applications_share_opens_nothing(self):
        for dst in self.cases(("coral-shared-h100", "coral-device-h100", "coral-server-device-h100")):
            with self.subTest(dst=dst):
                self.refused(SHARED, crate_path(dst), f"layer `{SHARED}` may depend on")

    def test_the_binary_uses_no_root_no_kernel_and_no_application_that_it_does_not_list(self):
        for dst in self.cases(("coral-shared-mi210", "coral-kernel-h100", "coral-model-llama31", "coral-qwen36-defaults")):
            with self.subTest(dst=dst):
                self.refused(CLI, crate_path(dst), f"layer `{CLI}` may depend on")

    def test_no_shipped_crate_takes_the_shared_starts_of_tests(self):
        for src in self.cases(("coral-server-device-h100", "coral-cli", "coral-llama31-h100")):
            with self.subTest(src=src):
                self.t.add_dep(crate_path(src), crate_path("coral-h100-starts"))
                errs = [e for e in self.t.strata() if "`coral-h100-starts` is reachable through normal dependencies" in e and f"`{src}`" in e]
                self.assertTrue(errs, "\n".join(self.t.strata()))

    def test_an_application_without_a_layer_of_its_own_is_refused(self):
        for at in self.cases(("engines/planted/mi210", "std/" + "targets/mi210")):  # nor does a folder by card come back
            with self.subTest(at=at):
                self.t.new_crate(at, "coral-planted-mi210")
                self.only_strata("`coral-planted-mi210`", "layer")

    def test_every_application_and_the_binary_have_a_layer_that_holds_them_alone(self):
        """On the real files: a crate of engines/ that shared its layer would share its rights."""
        layers = {x["name"]: x["dir"] for f in (self.t.root / "config/layers").glob("*.toml") for x in tomllib.loads(f.read_text()).get("layer") or [] if x["name"].startswith("engines") or x["name"] == CLI}
        crates = {d for d in crates_by_name().values() if d.startswith("engines/") or d == CLI}
        self.assertGreaterEqual(len(crates), 8)
        self.assertEqual(layers, {d: d for d in crates})

    def test_each_source_rule_reads_the_applications_and_the_binary(self):
        for (rule, text, names), at in self.cases([(f, at) for f in FAULTS for at in ("coral-cli", "coral-llama31-mi210", "coral-qwen36-h100-fp8")]):
            with self.subTest(rule=rule, at=at):
                self.t.append(crate_path(at, "src/lib.rs"), text)
                self.only_new(rule, names)

    def test_the_binary_outside_its_list_names_no_model_and_no_vendor(self):
        for rule, word in self.cases((("model-name", "llama"), ("model-name", "gemma"), ("vendor-symbols", "h100"), ("vendor-symbols", "mi210"))):
            with self.subTest(rule=rule, word=word):
                self.t.append(crate_path("coral-cli", "src/main.rs"), f'const PLANTED: &str = "{word}";\n')
                self.only_new(rule, word)


class ModelPins(Base):
    """What a server of one model opens, pinned, is data beside that model's root (config/lint-rules/model-pins-no-code.toml)."""

    PINS = {"coral-deepseek4-h100-pins": "coral-deepseek4-h100-session", "coral-qwen36-h100-fp8-pins": "coral-qwen36-h100-fp8-session"}  # and the root that opens with them

    def test_the_named_crates_are_these_and_each_is_used_by_its_root(self):
        self.assertEqual(hygiene.model_pins(self.t.root), {crate_path(p) for p in self.PINS})
        for pins, root in self.PINS.items():
            self.assertIn(pins, tomllib.loads((self.t.root / crate_path(root, "Cargo.toml")).read_text())["dependencies"])

    def test_a_function_in_one_is_refused(self):
        for pins in self.cases(tuple(self.PINS)):
            with self.subTest(pins=pins):
                self.t.append(crate_path(pins, "src/lib.rs"), "pub fn planted() {}\n")
                self.only_new("model-pins-no-code", "planted")

    def test_no_other_server_opens_with_them(self):
        for root, pins in self.cases((("coral-shared-h100", "coral-qwen36-h100-fp8-pins"), ("coral-qwen36-h100-fp8-session", "coral-deepseek4-h100-pins"), ("coral-deepseek4-h100-session", "coral-qwen36-h100-fp8-pins"))):
            with self.subTest(root=root, pins=pins):
                self.t.add_dep(crate_path(root), crate_path(pins))
                self.assertTrue(any(f"`{root}` -> `{pins}`" in e for e in self.t.strata()), "\n".join(self.t.strata()))

    def test_one_takes_the_card_and_nothing_else(self):
        self.t.add_dep(crate_path("coral-qwen36-h100-fp8-pins"), crate_path("coral-kernel-h100"))
        self.assertTrue(any("`coral-qwen36-h100-fp8-pins` -> `coral-kernel-h100`" in e for e in self.t.strata()))

    def test_the_ending_alone_opens_nothing(self):
        at = "engines/planted/h100-pins"
        self.t.new_crate(at, "coral-planted-h100-pins")
        self.t.add_dep(at, crate_path("coral-device-h100"))
        self.assertTrue(any(f"{at} holds `cuda`'s code" in e for e in hygiene.check_own_vendor(self.t.root)))
        self.assertTrue(any("`coral-planted-h100-pins`" in e and "layer" in e for e in self.t.strata()))


class NamedFormats(Base):
    """A format in which weights are written again or laid out for a card is a crate of its own, which an application names; the shared start knows no format."""

    def test_the_shared_start_and_the_models_name_no_format(self):
        for src, form in self.cases((("coral-server-startup", "coral-format-fp8-copies"), ("coral-model-qwen36", "coral-format-fp8-copies"),
                                     ("coral-server-startup", "coral-format-fp4-tiles"), ("coral-model-deepseek4", "coral-format-fp4-tiles"))):
            with self.subTest(src=src, form=form):
                self.t.add_dep(crate_path(src), crate_path(form))
                self.assertTrue(any(f"`{src}` -> `{form}`" in e for e in self.t.strata()), "\n".join(self.t.strata()))


class StepSizes(Base):
    """step-sizes-at-home: a card's kernel crates show no list of step sizes, which are an application's to choose."""

    RULE = "step-sizes-at-home"
    PLACES = crate_path("coral-kernel-h100", "src/places.rs")

    def test_a_public_list_in_a_kernel_crate_is_refused(self):
        # The first is the list as it stood there until the applications named their own sizes.
        lists = (("pub const PLANTED_STEPS: [BatchBucketWire; 2] = [class(1, 1), class(32, 512)];", "const `PLANTED_STEPS`"),
                 ("pub const PLANTED_STEPS: &[BatchBucketWire] = &[class(1, 1)];", "const `PLANTED_STEPS`"),
                 ("pub static PLANTED_STEPS: [BatchBucketWire; 1] = [class(1, 1)];", "static `PLANTED_STEPS`"))
        for line, says in self.cases(lists):
            with self.subTest(line):
                self.t.append(self.PLACES, f"/// Planted.\n{line}\n")
                self.only_vla(self.RULE, says)

    def test_a_private_list_is_refused_on_either_card(self):
        for crate in self.cases(("coral-kernel-h100", "coral-kernel-mi210")):
            with self.subTest(crate):
                self.t.append(crate_path(crate, "src/catalog.rs"), "const PLANTED_STEPS: [BatchBucketWire; 1] = [BatchBucketWire { requests: 1, tokens: 1 }];\n")
                self.only_vla(self.RULE, "const `PLANTED_STEPS`")

    def test_a_place_and_an_applications_own_pass(self):
        self.t.append(self.PLACES, "/// Planted.\npub const PLANTED_PLACE: EntrySteps = EntrySteps::of(ANY, WHOLE);\n")
        self.t.append(crate_path("coral-llama31-h100", "src/llama.rs"), "/// Planted.\npub const PLANTED_STEPS: [BatchBucketWire; 1] = [size(1, 1)];\n")
        self.assertEqual(self.new_findings(rules=(self.RULE,)), [])


class StepNumbers(Base):
    """step-numbers-at-home: no row border and no number of GPUs stands beside a card's catalog, which are an application's to choose."""

    RULE = "step-numbers-at-home"

    def test_a_row_border_or_a_number_of_gpus_is_refused(self):
        # The first two as they stood there for DeepSeek-V4, the third as it did for Qwen3.6.
        plants = ((crate_path("coral-kernel-h100", "src/catalog/by_vocab/mixing_of_four.rs"), "pub const PLANTED_FROM: u64 = 512;", "const `PLANTED_FROM`"),
                  (crate_path("coral-kernel-h100", "src/catalog/by_vocab/mixing_of_four.rs"), "const PLANTED_GPUS: u64 = 4;", "const `PLANTED_GPUS`"),
                  (crate_path("coral-kernel-h100", "src/places.rs"), "const PLANTED_EACH: u64 = 4;", "const `PLANTED_EACH`"),
                  (crate_path("coral-kernel-mi210", "src/catalog.rs"), "static PLANTED_FROM: [u64; 2] = [512, 1_024];", "static `PLANTED_FROM`"))
        for path, line, says in self.cases(plants):
            with self.subTest(line):
                self.t.append(path, f"/// Planted.\n{line}\n")
                self.only_vla(self.RULE, says)

    def test_a_builds_own_number_and_an_applications_pass(self):
        self.t.append(crate_path("coral-kernel-h100", "src/catalog.rs"), "/// Planted.\npub const PLANTED_PAGES: usize = 512;\n")
        self.t.append(crate_path("coral-deepseek4-h100-kernels", "src/mixing.rs"), "/// Planted.\npub const PLANTED_FROM: u64 = 512;\n")
        self.assertEqual(self.new_findings(rules=(self.RULE,)), [])
