"""Lint controls: classes DecodingVocab, PrefixCacheVocab, PublicSurface, ExternalBuild, ImplInVerus, BlasWords, DriverVendors, RulesBeforeDeviceRows and RulesBeforeHostWork (run by tools/test_lint.py; shared harness in
lint_harness.py).

DecodingVocab: verus-lint's no-decoding-vocab (no autoregressive, speculative or prefix-reuse word in an identifier of
core/ or runtime/). PrefixCacheVocab: no-prefix-cache-vocab (the prefix cache is named in its module of the engine's
session control and in the files that use it, and nowhere else there). PublicSurface: public-surface-hidden (no hidden pub item in core/, std/ or engines/) and
public-surface-plain (no feature-gated pub item or impl in core/, std/ or engines/). ExternalBuild: tools/external_build.sh
(the out-of-tree plugin and engine build against the public API only)."""

from __future__ import annotations

import os
import subprocess

from lint_harness import Base, crate_path, module_of

CORE_LIB = crate_path("coral-spec", "src/lib.rs")
MINT = crate_path("coral-driver-ffi", "src/lib.rs")
STATE = crate_path("coral-kernel-manifest", "src/lib.rs")

CORE = "core/planted-core"
TRUSTED = "support/sha256/planted-ffi"
BLOCK = "runtime/planted-block"
PLUGIN = "std/planted-kind/planted-plugin"


class ZonePlanting(Base):
    def plant(self, rel: str, src: str, extra: dict[str, str] | None = None) -> None:
        self.t.new_crate(rel, "coral-" + rel.rsplit("/", 1)[-1], files={"src/lib.rs": src, **(extra or {})})
        self.t.edit("Cargo.toml", "members = [\n", f'members = [\n    "{rel}",\n')

    def own(self, rule: str, kind: str) -> list[str]:
        return [e for e in self.t.vla(rules=(kind,)) if f"[{rule}]" in e]


class DecodingVocab(ZonePlanting):
    def test_a_decoding_word_in_core_or_a_block_is_refused(self):
        forms = {
            "pub fn draft_len() -> usize { 0 }": "draft",
            "pub struct PlantedKvCache;": "KvCache",
            "pub struct PlantedPrefixTree;": "PrefixTree",
            "pub fn speculative_step() {}": "speculative",
            "pub fn count(accepted_tokens: usize) -> usize { accepted_tokens }": "accepted_tokens",
            "pub struct PlantedAcceptRate;": "AcceptRate",
            "pub struct PlantedNextToken;": "NextToken",
            "pub const PAGED_KV_CACHE_PAGES: usize = 0;": "KV_CACHE",
            "pub fn autoregressive() {}": "autoregressive",
            "pub mod radix_cache {}": "radix_cache",
            "pub struct PlantedRadixTree;": "RadixTree",
        }
        for rel in (CORE, BLOCK):
            for src in self.cases(forms):
                with self.subTest(rel=rel, src=src):
                    self.plant(rel, src + "\n")
                    self.only_vla("no-decoding-vocab", forms[src])

    def test_plugins_strings_tests_and_words_inside_words_pass(self):
        # Positive control: a decoding plugin under std/<kind>/ names its strategy; core's own parsing uses
        # strip_prefix, u32::from_str_radix and a checker's `accepted` verdict; a string or a test may say anything;
        # `exception` is no listed word.
        self.plant(PLUGIN, "pub struct PlantedDraftModel;\npub fn kv_cache() {}\n")
        self.plant(CORE, 'pub fn f(s: &str) -> Option<&str> { s.strip_prefix("x") }\n'
                         'pub fn n(s: &str) -> u32 { u32::from_str_radix(s, 16).unwrap_or(0) }\n'
                         'pub fn accepted(ok: bool) -> bool { ok }\npub fn exception() {}\n'
                         'pub const MSG: &str = "draft accepted";\n#[cfg(test)]\nmod tests {\n    fn draft() {}\n}\n')
        self.assertEqual(self.own("no-decoding-vocab", "crate_hygiene"), [])


class PrefixCacheVocab(ZonePlanting):
    CONTROL = "runtime/execution/src/session/control"
    HELD = "runtime/session/src/execution_state"

    def test_the_prefix_cache_named_elsewhere_is_refused(self):
        forms = {"pub struct PlantedPrefixCache;": "PrefixCache", "pub fn prefix_cache_pages() {}": "prefix_cache", "pub const PREFIX_HIT: usize = 0;": "PREFIX_HIT"}
        for rel in (CORE, BLOCK):
            for src in self.cases(forms):
                with self.subTest(rel=rel, src=src):
                    self.plant(rel, src + "\n")
                    self.only_vla("no-prefix-cache-vocab", forms[src])

    def test_a_file_next_to_one_that_may_name_it_is_refused(self):
        for rel in self.cases((f"{self.CONTROL}/admission/rows.rs", f"{self.CONTROL}/deliver.rs", crate_path("coral-runtime-execution", "src/session/names.rs"), f"{self.HELD}/session_gate.rs", f"{self.HELD}/checked_execution/active_requests.rs")):
            with self.subTest(rel=rel):
                self.t.append(rel, "\npub struct PlantedPrefixCache;\n")
                self.only_vla("no-prefix-cache-vocab", "PrefixCache")

    def test_the_cache_and_its_callers_name_it_and_no_other_strategy(self):
        named = (f"{self.CONTROL}.rs", f"{self.CONTROL}/full.rs", f"{self.HELD}/marks.rs", f"{self.HELD}/checked_execution/marks.rs")
        for rel in named:
            self.t.append(rel, "\npub struct PlantedPrefixCache;\npub fn planted_prefix_hit() {}\n")
        self.t.write(f"{self.CONTROL}/prefix_cache/planted.rs", "pub struct PlantedPrefixCache;\n")
        self.assertEqual(self.own("no-prefix-cache-vocab", "crate_hygiene") + self.own("no-decoding-vocab", "crate_hygiene"), [])
        self.t.append(named[1], "\npub struct PlantedDraftModel;\n")
        self.only_vla("no-decoding-vocab", "Draft")


class PublicSurface(ZonePlanting):
    def test_a_hidden_public_item_is_refused(self):
        forms = {
            "#[doc(hidden)]\npub fn h() {}\n": "doc(hidden)",
            "pub struct PlantedT {\n    #[doc(hidden)]\n    pub raw: u8,\n}\n": "doc(hidden)",
            '#[cfg_attr(feature = "fast", doc(hidden))]\npub fn g() {}\n': "doc(hidden)",
        }
        for rel in (CORE, BLOCK, PLUGIN):
            for src in self.cases(forms):
                with self.subTest(rel=rel, src=src):
                    self.plant(rel, src)
                    self.only_vla("public-surface-hidden", f"forbidden attribute `{forms[src]}` on a public item")

    def test_a_feature_gated_public_item_is_refused(self):
        forms = {
            '#[cfg(feature = "fast")]\npub struct PlantedFast;\n': "cfg(feature)",
            'pub struct PlantedS;\n#[cfg(feature = "fast")]\nimpl PlantedS {\n    pub fn go() {}\n}\n': "cfg(feature)",
            '#[cfg(all(unix, feature = "fast"))]\npub fn f() {}\n': "cfg(feature)",
            '#[cfg(all(feature = "mutant", coral_mut = "mut-planted"))]\npub fn m() {}\n': "cfg(feature)",
        }
        for rel in (CORE, TRUSTED, BLOCK, PLUGIN):
            for src in self.cases(forms):
                with self.subTest(rel=rel, src=src):
                    self.plant(rel, src)
                    self.only_vla("public-surface-plain", f"forbidden attribute `{forms[src]}` on a public item")

    def test_the_facade_of_std_is_the_one_file_left_out(self):
        gated = '#[cfg(feature = "fast")]\npub fn planted() {}\n'
        facade = crate_path("coral-std", "src/lib.rs")
        self.t.write(facade, (self.t.root / facade).read_text() + gated)
        self.assertEqual(self.own("public-surface-plain", "attributes"), [])  # crate-features refuses code there
        for rel in self.cases((crate_path("coral-std", "src/planted.rs"), crate_path("coral-op-dense", "src/planted.rs"), crate_path("coral-driver-cuda", "src/planted.rs"))):
            with self.subTest(rel=rel):
                self.t.reset()
                root = rel.replace("planted.rs", "lib.rs")
                self.t.write(root, (self.t.root / root).read_text() + "pub mod planted;\n")
                self.t.write(rel, "//! Planted.\n/// Planted.\n" + gated)
                self.assertTrue([e for e in self.own("public-surface-plain", "attributes") if rel in str(e)], rel)

    def test_private_code_passes(self):
        # Positive control: a gated private fn, and a hidden pub(crate) fn are not the public API.
        self.plant(PLUGIN, '#[cfg(feature = "fast")]\nfn private() {}\n#[doc(hidden)]\npub(crate) fn c() {}\n'
                           '#[inline]\npub fn plain() {}\n')
        self.assertEqual(self.own("public-surface-plain", "attributes"), [])
        self.assertEqual(self.own("public-surface-hidden", "attributes"), [])


class ExternalBuild(Base):
    """tools/external_build.sh --check on the copied tree: the external plugin and engine build against the public API; the same two
    reaching a private item do not. That the other outside crates build is asked by lint.sh's step `external`."""

    PLUGIN = crate_path("external-plugin", "src/lib.rs")
    ENGINE = crate_path("external-engine", "src/lib.rs")
    limit_s = 240  # three `cargo check` runs, the first builds the engine's crates where the job's build folder has none of them yet

    def build(self) -> subprocess.CompletedProcess:
        # In the job's build folder: the script builds a copy that stands at one place there, so an earlier run's build of the engine's crates serves.
        # Without one the test's own, since reset() clears what lies in the tree. A folder of its own: the script locks it, and this test and a
        # lint.sh on the same build folder would wait for each other.
        env = {**os.environ, "CARGO_TARGET_DIR": f"{os.environ.get('CARGO_TARGET_DIR') or self._tmp.name + '/target'}/external-test"}
        return subprocess.run(["bash", str(self.t.root / "tools" / "external_build.sh"), "--check"], capture_output=True,
                              text=True, env=env, stdin=subprocess.DEVNULL)

    def test_the_external_crates_build_and_not_with_a_private_item(self):
        r = self.build()  # positive control: the committed crates. In one test with the plants: they build only what changed after it
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("build against the public API", r.stdout)
        for f, code, why in (
                (self.PLUGIN, "pub use coral_runtime_plugin::plugin::stream_item::StreamItem as Raw;", "`stream_item` is private"),
                (self.ENGINE, "fn raw<'a>(s: &'a Session<'_, Fifo, EchoRule>) -> &'a Fifo {\n    &s.policy\n}", "`policy` of struct")):
            with self.subTest(f):
                self.t.reset()
                self.t.append(f, f"\n{code}\n")
                r = self.build()
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn("does not build against Coral's public API", r.stderr)
                self.assertIn(why, r.stdout + r.stderr)
                print(f"  [{self._testMethodName}] rejected as expected: {why}")


class ImplInVerus(ZonePlanting):
    """ghost-trait-impls with verus_traits: every impl of a trait declared inside verus! is itself inside verus! in a
    verified crate, so Verus checks it against what verified code relies on. Outside verus! a policy impl
    verifies with 0 errors while its ensures is false."""

    ENGINE = crate_path("coral-runtime-execution", "src/lib.rs")
    RADIX = crate_path("coral-policy-prefix-cache", "src/lib.rs")
    DECL = "verus! {\npub trait PlantedPolicy {\n    fn planted_sound(&self) -> bool;\n}\n}\n"
    BODY = "pub struct PlantedRadix;\n{head} for PlantedRadix {{\n    fn planted_sound(&self) -> bool {{ false }}\n}}\n"

    def impl(self, head: str = "impl coral_runtime_execution::PlantedPolicy") -> str:
        return self.BODY.format(head=head)

    def own(self) -> list[str]:
        return [e for e in super().own("ghost-trait-impls", "ghost_trait_impl") if "PlantedP" in e]

    def test_an_impl_inside_verus_in_a_verified_crate_passes(self):
        self.t.append(self.ENGINE, self.DECL)
        self.t.append(self.RADIX, "verus! {\n" + self.impl() + "}\n")
        self.assertEqual(self.own(), [])

    def test_an_impl_verus_does_not_check_is_refused(self):
        plain = "std/policy/planted-plain"
        for name in self.cases(("outside verus!", "renamed import", "unverified crate", "macro outside verus!")):
            with self.subTest(name):
                self.t.append(self.ENGINE, self.DECL)
                if name == "outside verus!":
                    self.t.append(self.RADIX, self.impl())
                elif name == "renamed import":
                    self.t.append(self.RADIX, "use coral_runtime_execution::PlantedPolicy as PlantedP;\n" + self.impl("impl PlantedP"))
                elif name == "macro outside verus!":
                    self.t.append(self.RADIX, "macro_rules! planted_policy {\n    ($x:ident) => {\n"
                                  "        impl coral_runtime_execution::PlantedPolicy for $x {\n"
                                  "            fn planted_sound(&self) -> bool { false }\n        }\n    };\n}\n"
                                  "pub struct PlantedRadix;\nplanted_policy!(PlantedRadix);\n")
                else:
                    self.t.new_crate(plain, "coral-planted-plain", [crate_path("coral-runtime-execution")],
                                     {"src/lib.rs": "//! Planted.\nverus! {\n" + self.impl() + "}\n"})
                errs = self.own()
                self.assertTrue(errs, "ghost-trait-impls does not refuse the impl")
                print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    MACRO = ("macro_rules! planted_policy {{\n    ($x:ident) => {{\n{0}        impl coral_runtime_execution::PlantedPolicy for $x {{\n"
             "            fn planted_sound(&self) -> bool {{ false }}\n        }}\n{1}    }};\n}}\n")

    def test_an_impl_a_macro_writes_is_judged_by_the_text_verus_sees(self):
        # Verus skips an impl unless the innermost macro around it is `verus!`, also when that macro is called inside `verus!`: with
        # a false `ensures` it reports 0 errors, and checked code that reaches the impl through a type parameter proves it.
        skipped, seen = self.MACRO.format("", ""), self.MACRO.format("        verus! {\n", "        }\n")
        inside = "verus! {\npub struct PlantedRadix;\nplanted_policy!(PlantedRadix);\n}\n"
        outside = "verus! { pub struct PlantedRadix; }\nplanted_policy!(PlantedRadix);\n"
        radix = "verus! { pub struct PlantedRadix; }\n"
        inner = self.MACRO.format("        verus! { planted_same! {\n", "        } }\n")  # verus! hands planted_same! on unread
        same = "macro_rules! planted_same {\n    ($($t:tt)*) => { $($t)* };\n}\n"
        argument = ("verus! {\npub struct PlantedRadix;\nplanted_same! {\nimpl coral_runtime_execution::PlantedPolicy for PlantedRadix {\n"
                    "    fn planted_sound(&self) -> bool { false }\n}\n}\n}\n")
        for name, text, refused in self.cases((
                ("no verus!, called inside", skipped + inside, True), ("no verus!, called outside", skipped + outside, True),
                ("another macro between verus! and the impl", same + inner + outside, True),
                ("the impl as a macro's argument", same + argument, True),
                ("called by a name handed to a macro", skipped + radix + "macro_rules! planted_each {\n    ($c:ident) => {\n"
                 "        verus! { $c!(PlantedRadix); }\n    };\n}\nplanted_each!(planted_policy);\n", True),
                ("called by another name", skipped + "pub(crate) use planted_policy as planted_other;\n" + radix
                 + "verus! { planted_other!(PlantedRadix); }\n", True),
                ("its own verus!, called outside", seen + outside, False))):
            with self.subTest(name):
                self.t.append(self.ENGINE, self.DECL)
                self.t.append(self.RADIX, text)
                errs = self.own()
                self.assertEqual(bool(errs), refused, "\n".join(errs))
                if refused:
                    self.assertTrue(any("PlantedPolicy" in e for e in errs), "\n".join(errs))
                    print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_an_impl_from_a_macros_own_verus_needs_a_verified_caller(self):
        # In a crate that Verus does not compile, `verus!` checks nothing.
        self.t.append(self.ENGINE, self.DECL)
        self.t.new_crate("std/policy/planted-plain", "coral-planted-plain", [crate_path("coral-runtime-execution")],
                         {"src/lib.rs": "//! Planted.\n" + self.MACRO.format("        verus! {\n", "        }\n")
                          + "pub struct PlantedRadix;\nplanted_policy!(PlantedRadix);\n"})
        errs = self.own()
        self.assertTrue(any("PlantedPolicy" in e for e in errs), "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_the_confusing_name_forms_are_refused(self):
        # A rename of such a trait (pub use in its own crate too), a rename of core's Send to its name, and a second
        # trait of its name: each is refused where it is written, so an impl always names the trait by its one name.
        for name, path, src, needle in self.cases((
                ("re-export rename", self.ENGINE, "pub use PlantedPolicy as PlantedExported;\n", "imported as `PlantedExported`"),
                ("Send renamed to its name", self.RADIX, "mod planted_m {\n    use core::marker::Send as PlantedPolicy;\n}\n",
                 "imported as `PlantedPolicy`"),
                ("second trait of its name", self.RADIX, "pub trait PlantedPolicy {}\n", "declared 2 times"),
                ("rename written by a macro", self.RADIX,
                 "macro_rules! planted_use {\n    ($p:path) => {\n        use $p as PlantedByMacro;\n    };\n}\n"
                 "planted_use!(coral_runtime_execution::PlantedPolicy);\n", "writes a renaming import"))):
            with self.subTest(name):
                self.t.append(self.ENGINE, self.DECL)
                self.t.append(path, src)
                errs = super().own("ghost-trait-impls", "ghost_trait_impl")
                self.assertTrue(any(needle in e for e in errs), "\n".join(errs))
                print(f"  [{self._testMethodName}] rejected as expected: {next(e for e in errs if needle in e)}")


class BlasWords(ZonePlanting):
    """no-blas-vendor-words: core/ outside the trusted crates of support/ names no vendor matrix library in an identifier."""

    def test_a_vendor_matrix_library_word_in_core_is_refused(self):
        forms = {
            "pub fn planted_blaslt_pick() {}": "blaslt",
            "pub struct PlantedBlasLtAlgo;": "BlasLt",
            "pub const PLANTED_BLASLT_WORDS: usize = 16;": "BLASLT",
        }
        for src in self.cases(forms):
            with self.subTest(src=src):
                self.t.append(STATE, src + "\n")
                self.only_vla("no-blas-vendor-words", forms[src])

    def test_a_vendor_library_name_outside_core_runtime_is_refused(self):
        # `blaslt` alone is not one of vendor-symbols' words, so only this rule sees it (cublas and hipblas are both's).
        self.t.append(CORE_LIB, "pub fn planted_blaslt_rows() {}\n")
        self.only_vla("no-blas-vendor-words", "blaslt")

    def test_core_tcb_comments_and_strings_pass(self):
        # Positive control: the vendor bindings in std/drivers/ name their library; a comment or a string in core may.
        self.t.append(MINT, "pub fn planted_blaslt_open() {}\n")
        self.t.append(STATE,
                      "// a cuBLASLt pick lives in a backend\npub const PLANTED_MSG: &str = \"hipBLASLt\";\n")
        self.assertEqual(self.own("no-blas-vendor-words", "crate_hygiene"), [])


class DriverVendors(ZonePlanting):
    """driver-vendor-words.toml: a vendor's driver names its own vendor alone, and what both share names none."""

    AT = {"ffi": "coral-driver-ffi", "cuda": "coral-driver-cuda", "hip": "coral-driver-hip"}
    RULE = {"ffi": "driver-names-no-vendor", "cuda": "cuda-driver-names-no-other", "hip": "hip-driver-names-no-other"}

    def test_another_vendor_in_a_driver_is_refused(self):
        for at, name in self.cases((("ffi", "planted_cuda_open"), ("ffi", "PlantedHipComm"), ("cuda", "planted_hip_open"), ("cuda", "PLANTED_MI210_ROWS"), ("cuda", "planted_gfx90a"),
                                    ("hip", "planted_cuda_open"), ("hip", "PlantedNccl"), ("hip", "planted_sm90"))):
            with self.subTest(at=at, name=name):
                self.t.append(crate_path(self.AT[at], "src/lib.rs"), f"#[allow(bad_style)]\npub fn {name}() {{}}\n")
                self.only_vla(self.RULE[at], name)

    def test_its_own_vendor_and_letters_inside_a_word_pass(self):
        # Positive control.
        for at, name in self.cases((("cuda", "planted_cuda_nccl_h100"), ("hip", "planted_hip_rccl_mi210"), ("ffi", "planted_chip_ship"))):
            with self.subTest(at=at):
                self.t.append(crate_path(self.AT[at], "src/lib.rs"), f"pub fn {name}() {{}}\n// cuda, hip\n")
                self.assertEqual([e for e in self.t.vla(rules=("crate_hygiene",)) if name in e], [])


class RulesBeforeDeviceRows(ZonePlanting):
    """rules-before-device-rows: a proof of a submission rule names no device statement that asks for the rules first."""

    HOME = crate_path("coral-runtime-execution", "src/session/rules/planted.rs")

    def proof(self, premise: str) -> str:
        return ("use vstd::prelude::*;\nverus! {\nproof fn lemma_planted(d: Deployment, r: Run)\n    requires\n"
                f"        {premise},\n{{\n}}\n}} // verus!\n")

    def test_a_device_row_in_a_rules_proof_is_refused(self):
        rows = ("device_respects_waits(d, r)", "device_waits_ran(d, r)", "completion_reports_truthful(d, r)", "device_ran_logged_calls(d, r)",
                "device_trace_wf_ok(d, r)", "device_safe(d, r)", "device_ok(sem, d, r)",
                # What they ask, and the conclusions they give.
                "engine_duties(d, r)", "ops_in_events(d, r)", "back_to_back(d, r)", "staged_ops_ok(d, r)", "kernel_units_ok(sem, d, r)",
                # The predicates that contain them.
                "unfinished_physical(d, r, k)", "device_trace_ok(d, r)", "reachable(sem, d, r)",
                "ran_physical(h, d, r)",
                # What host work did to memory, and the race condition it asks, which is proved from the rules.
                "host_memory_truthful(d, r, ran)", "host_works_did(d, r, ran)", "host_back_to_back(d, r)", "host_work_did(w, o, true)",
                "contracts_apart(d, r)")
        for row in self.cases(rows):
            with self.subTest(row):
                self.t.write(self.HOME, self.proof(row))
                self.only_vla("rules-before-device-rows", row.split("(")[0])

    def test_a_lemma_that_hands_their_content_out_is_refused(self):
        self.t.write(self.HOME, self.proof("logs_ordered(r)").replace("{\n}\n}", "{\n    lemma_finished_invocations(d, r, k);\n}\n}"))
        self.only_vla("rules-before-device-rows", "lemma_finished_invocations")

    def test_the_other_facts_and_the_other_files_pass(self):
        # Positive control: the two trusted statements that ask nothing first, a comment, and the lemma that joins the
        # parts, which takes the device rows.
        self.t.write(self.HOME, "// device_safe holds only behind these rules\n" + self.proof("device_trace_logged(d, r), logs_ordered(r)"))
        self.t.append(module_of("coral-runtime-execution", "fn lemma_steps_written"), self.proof("device_safe(d, r)"))
        self.assertEqual(self.own("rules-before-device-rows", "crate_hygiene"), [])


class RulesBeforeHostWork(RulesBeforeDeviceRows):
    """rules-before-host-work: the proofs of the first two rules name no trusted statement that asks for them."""

    FIRST = crate_path("coral-runtime-execution", "src/session/rules/first/planted.rs")

    def test_a_device_row_in_a_rules_proof_is_refused(self):
        rows = ("host_thread_logged(d, r, ran)", "host_order_ok(d, r)", "host_waits_ran(d, r)",
                "device_trace_logged(d, r)")
        for row in self.cases(rows):
            with self.subTest(row):
                self.t.write(self.FIRST, self.proof(row))
                self.only_vla("rules-before-host-work", row.split("(")[0])

    def test_trace_logged_in_the_proof_of_what_it_asks_is_refused(self):
        for name, proof in self.cases((("coral-runtime-execution", "fn lemma_session_replays_match"), ("coral-runtime-runner", "fn lemma_listed_comm_ordered"))):
            with self.subTest(proof):
                home = module_of(name, proof)
                self.t.append(home, self.proof("device_trace_logged(d, r)"))
                errs = self.own("rules-before-host-work", "crate_hygiene")
                self.assertTrue(errs and all("device_trace_logged" in e and home in e for e in errs), errs)
                print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_what_host_work_did_to_memory_is_refused_by_both_rules(self):
        # The rule of the folder above refuses these names too, so each plant meets both.
        for row in self.cases(("host_memory_truthful(d, r, ran)", "host_works_did(d, r, ran)", "host_back_to_back(d, r)", "host_work_did(w, o, true)",
                               "ran_physical(h, d, r)")):
            with self.subTest(row):
                self.t.write(self.FIRST, self.proof(row))
                for rule in ("rules-before-host-work", "rules-before-device-rows"):
                    errs = self.own(rule, "crate_hygiene")
                    self.assertTrue(errs and all(row.split("(")[0] in e for e in errs), f"{rule}: {errs}")
                    print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_lemma_that_hands_their_content_out_is_refused(self):
        # The rule of the folder above holds here too.
        self.t.write(self.FIRST, self.proof("device_safe(d, r)"))
        self.only_vla("rules-before-device-rows", "device_safe")

    def test_the_other_facts_and_the_other_files_pass(self):
        # Positive control: the logs' facts here; host_thread_logged in the proof of a later rule.
        self.t.write(self.FIRST, "// host_thread_logged asks for this rule\n" + self.proof("logs_in_order(r)"))
        self.t.write(self.HOME, self.proof("host_thread_logged(d, r, ran)"))
        self.assertEqual(self.own("rules-before-host-work", "crate_hygiene"), [])
