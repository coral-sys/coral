"""Lint controls: class Day0Ratchets (run by tools/test_lint.py; shared harness in lint_harness.py).

The Day-0 anti-copy rules in config/lint-rules (no-nested-ghost-seq, no-global-state, no-waiting-lock,
server-locks, raw-id-param-ratchet, no-new-open-spec-runtime) and the nlarith quarantine. Each but no-global-state, no-waiting-lock and server-locks is a
presence ratchet (tools/cap_delta.py; those three are deny), so a control checks that its instance finds the plant
(at warn the ast gate raises a new one to deny) and that the same text out of its scope adds nothing.
tools/test_cap_delta.py (Day0Presence) checks the gate's per-file counting."""

from __future__ import annotations

from lint_harness import Base, crate_path, module_of, siblings

PLUGIN = crate_path("coral-frontend-openai", "src/lib.rs")
SPEC = module_of("coral-collections", "spec fn")

RUNTIME = module_of("coral-kernel-manifest")
RUNNER = crate_path("coral-spec", "src/lib.rs")
HANDOFF = crate_path("coral-runtime-output-streams", "src/handoff.rs")
SERVING = crate_path("coral-runtime-serving", "src/lib.rs")
INTAKE = crate_path("coral-runtime-execution", "src/session/control/intake.rs")
CLIENTS = crate_path("coral-server-worker", "src/clients.rs")
HANDLE = crate_path("coral-server-worker", "src/session_handle.rs")
CACHED = crate_path("coral-server-worker", "src/cached.rs")
REASON = crate_path("coral-server-worker", "src/stop_reason.rs")
TCB = crate_path("coral-driver-ffi", "src/lib.rs")

SEQ = "no-nested-ghost-seq"
GLOBAL = "no-global-state"
WAITS = "no-waiting-lock"
LOCKS = "server-locks"
RAW = "raw-id-param-ratchet"
OPEN = "no-new-open-spec-runtime"
LIGHT = "(x: int) -> bool { x > 0 }\n"


def verus(src: str) -> str:
    return "verus! {\n" + src + "}\n"


class Day0Ratchets(Base):
    # --- no-nested-ghost-seq ------------------------------------------------------------------------------------------

    def test_nested_seq_param_in_runtime_is_found(self):
        self.t.append(RUNTIME, verus("pub closed spec fn planted_rows(t: Seq<Seq<int>>) -> int { 0 }\n"))
        self.only_new(SEQ, "`planted_rows`")

    def test_triple_seq_nested_in_a_private_field_is_found(self):
        self.t.append(PLUGIN, "struct PlantedGrid {\n    rows: Ghost<Map<int, Seq<Seq<Seq<u8>>>>>,\n}\n")
        self.only_new(SEQ, "PlantedGrid")

    def test_each_triple_seq_shape_is_found(self):
        """The shapes (Seq<Seq<Seq<u64>>>): a field of a public struct, a closed spec fn param
        and return, a proof fn param, an exec fn param, in a verified crate."""
        for name, path, src, needle in self.cases([
                ("field", RUNTIME,
                 verus("pub struct PlantedStep {\n    pub blocks: Seq<Seq<Seq<u64>>>,\n}\n"), "PlantedStep"),
                ("spec param", RUNTIME,
                 verus("pub closed spec fn planted_synced(b: Seq<Seq<Seq<u64>>>) -> bool { true }\n"), "`planted_synced`"),
                ("spec return", RUNTIME,
                 verus("pub closed spec fn planted_blocks() -> Seq<Seq<Seq<u64>>> { Seq::empty() }\n"), "`planted_blocks`"),
                ("proof param", RUNTIME,
                 verus("pub proof fn lemma_planted(b: Seq<Seq<Seq<u64>>>) {}\n"), "`lemma_planted`"),
                ("exec param", RUNTIME,
                 verus("pub fn planted_exec(Ghost(b): Ghost<Seq<Seq<Seq<u64>>>>) {}\n"), "`planted_exec`")]):
            with self.subTest(name):
                self.t.append(path, src)
                self.only_new(SEQ, needle)

    def test_a_trait_contract_passes_and_a_helper_beside_its_impl_is_found(self):
        # An op trait declares the nested input type, so the declaration and an impl of the same method pass in any
        # crate; a helper of the impl's crate with the same type is still found.
        self.t.append(RUNTIME, verus("pub trait PlantedOpSpec {\n    spec fn planted_exact(inputs: Seq<Seq<int>>) -> Seq<int>;\n}\n"))
        self.t.append(PLUGIN, verus("pub struct PlantedDense;\nimpl PlantedOpSpec for PlantedDense {\n"
                                    "    spec fn planted_exact(inputs: Seq<Seq<int>>) -> Seq<int> { inputs[0] }\n}\n"))
        self.assertEqual(self.new_findings(rules=siblings(SEQ)), [])
        self.t.append(PLUGIN, verus("spec fn planted_helper(inputs: Seq<Seq<int>>) -> int { 0 }\n"))
        self.only_new(SEQ, "`planted_helper`")

    def test_op_inputs_pass_anywhere_and_other_nested_sequences_are_found(self):
        # Seq<Seq<Tensor>>, the core's type for an op's inputs, is accepted in a helper; Seq<Seq<u32>> is not.
        self.t.append(PLUGIN, verus("spec fn planted_inputs(xs: Seq<Seq<Tensor>>) -> int { 0 }\n"))
        self.assertEqual(self.new_findings(rules=siblings(SEQ)), [])
        self.t.append(PLUGIN, verus("spec fn planted_rows(xs: Seq<Seq<u32>>) -> int { 0 }\n"))
        self.only_new(SEQ, "`planted_rows`")

    def test_nested_seq_in_core_spec_and_flat_seq_pass(self):
        for name, path, src in self.cases([
                ("spec", SPEC, verus("pub closed spec fn planted_matrix(t: Seq<Seq<int>>) -> int { 0 }\n")),
                ("flat", RUNNER, verus("pub closed spec fn planted_flat(t: Seq<int>, u: Seq<(int, int)>) -> int { 0 }\n"))]):
            with self.subTest(name):
                self.t.append(path, src)
                self.assertEqual(self.new_findings(rules=siblings(SEQ)), [])

    # --- no-global-state ----------------------------------------------------------------------------------------------

    def test_each_global_form_is_found(self):
        for name, src in self.cases([
                ("OnceLock", "static PLANTED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();\n"),
                ("LazyLock", "static PLANTED: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| 1);\n"),
                ("lazy_static!", "lazy_static! {\n    static ref PLANTED: u32 = 1;\n}\n"),
                ("thread_local!", "std::thread_local! {\n    static PLANTED: u32 = const { 1 };\n}\n"),
                ("static mut", "static mut PLANTED: u32 = 0;\n")]):
            with self.subTest(name):
                self.t.append(PLUGIN, src)
                self.only_new(GLOBAL, f"`{name}` is global state")

    def test_global_in_runtime_is_found(self):
        self.t.append(RUNTIME, "static PLANTED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();\n")
        self.only_new(GLOBAL, "`OnceLock` is global state")

    def test_global_in_every_core_crate_but_the_tcb_is_found(self):
        # Crates main has and a new one.
        src = "static PLANTED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();\n"
        for crate in self.cases((crate_path("coral-collections"), crate_path("coral-spec"), crate_path("coral-math"), "core/planted")):
            with self.subTest(crate):
                if crate == "core/planted":
                    self.t.new_crate(crate, "coral-planted-core", files={"src/lib.rs": "//! Planted.\n" + src})
                else:
                    self.t.append(f"{crate}/src/lib.rs", src)
                self.only_new(GLOBAL, "`OnceLock` is global state")

    def test_global_in_tcb_test_code_or_a_comment_passes(self):
        src = "static PLANTED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();\n"
        for name, path, text in self.cases([
                ("tcb", TCB, src),
                ("cfg-test", PLUGIN, "#[cfg(test)]\nmod planted_tests {\n    " + src + "}\n"),
                ("comment", PLUGIN, "// no OnceLock, LazyLock, thread_local! or static mut here\n")]):
            with self.subTest(name):
                self.t.append(path, text)
                self.assertEqual(self.new_findings(rules=siblings(GLOBAL)), [])

    # --- no-waiting-lock ----------------------------------------------------------------------------------------------

    def test_a_lock_that_is_waited_for_is_found_in_the_engine(self):
        for name, word, src in self.cases([
                ("import", "RwLock", "use vstd::rwlock::RwLock;\n"),
                ("field", "RwLock", "struct Planted {\n    all: vstd::rwlock::RwLock<u64, Whole>,\n}\n"),
                ("the standard library's", "Mutex", "struct Planted(std::sync::Mutex<u64>);\n"),
                ("the standard library's other one", "RwLock", "struct Planted(std::sync::RwLock<u64>);\n")]):
            with self.subTest(name):
                self.t.append(HANDOFF, src)
                self.only_new(WAITS, f"`{word}` is a lock that is waited for")

    def test_a_lock_that_is_waited_for_is_found_in_every_crate_of_the_engine(self):
        for path in self.cases((SERVING, INTAKE)):
            with self.subTest(path):
                self.t.append(path, "use vstd::rwlock::RwLock;\n")
                self.only_new(WAITS, "`RwLock` is a lock that is waited for")

    def test_a_lock_of_its_own_in_a_file_of_the_server_is_found(self):
        for path in self.cases((CLIENTS, HANDLE, CACHED, REASON)):
            with self.subTest(path):
                self.t.append(path, "struct Planted(std::sync::Mutex<u32>);\n")
                self.only_new(LOCKS, "`Mutex` is a lock that the thread of the steps could wait for")

    def test_the_servers_test_code_may_have_a_lock(self):
        self.t.append(CLIENTS, "#[cfg(test)]\nmod planted_tests {\n    use std::sync::Mutex;\n}\n")
        self.assertEqual(self.new_findings(rules=siblings(LOCKS)), [])

    def test_the_predicate_test_code_and_other_crates_may_name_it(self):
        for name, path, src in self.cases([
                ("predicate", HANDOFF, "fn planted<P: vstd::rwlock::RwLockPredicate<u64>>(p: P) {}\n"),
                ("cfg-test", HANDOFF, "#[cfg(test)]\nmod planted_tests {\n    use vstd::rwlock::RwLock;\n}\n"),
                ("frontend", PLUGIN, "use std::sync::RwLock;\n")]):
            with self.subTest(name):
                self.t.append(path, src)
                self.assertEqual(self.new_findings(rules=siblings(WAITS)), [])

    # --- wall-clock-asserts -------------------------------------------------------------------------------------------

    def test_a_wall_clock_bound_in_a_test_is_found(self):
        self.t.append(RUNNER, "#[cfg(test)]\nfn planted_quick(t: Instant) {\n    let took = t.elapsed();\n    assert!(took < LIMIT);\n}\n")
        self.only_new("wall-clock-asserts", "wall clock")

    # --- raw-id-param-ratchet -----------------------------------------------------------------------------------------

    def test_raw_int_id_params_are_found(self):
        for name, sig in self.cases([
                ("slot", "slot: usize"), ("dst_rank", "dst_rank: u32"), ("page", "page: u64"),
                ("ghost-nat", "page: nat")]):
            with self.subTest(name):
                self.t.append(RUNNER, f"pub fn planted_take({sig}) {{}}\n")
                self.only_new(RAW, "`planted_take`")

    def test_newtype_id_length_and_tcb_pass(self):
        for name, path, src in self.cases([
                ("newtype", RUNNER, "pub fn planted_take(slot: SlotIdx, rank: RankId) {}\n"),
                ("length", RUNNER, "pub fn planted_take(len: usize, pages: usize) {}\n"),
                ("field", RUNNER, "pub struct PlantedRow {\n    pub slot: usize,\n}\n"),
                ("tcb", TCB, "pub fn planted_take(slot: usize) {}\n")]):
            with self.subTest(name):
                self.t.append(path, src)
                self.assertEqual(self.new_findings(rules=siblings(RAW)), [])

    # --- no-new-open-spec-runtime -------------------------------------------------------------------------------------

    def test_light_open_spec_in_runtime_is_found(self):
        self.t.append(RUNTIME, verus("pub open spec fn planted_runtime" + LIGHT))
        self.only_new(OPEN, f"{RUNTIME}::planted_runtime: heavy open spec (1 lines (max 0))")

    def test_reason_line_excuses_nothing(self):
        self.t.append(RUNTIME, verus(f"// verus-lint: allow({OPEN}): planted reason\n"
                                     "pub open(crate) spec fn planted_reasoned" + LIGHT))
        self.only_new(OPEN, "planted_reasoned")

    def test_closed_opaque_and_core_spec_pass(self):
        for name, path, src in self.cases([
                ("closed", RUNTIME, "pub closed spec fn planted_closed" + LIGHT),
                ("opaque", RUNTIME, "#[verifier::opaque]\npub open spec fn planted_opaque" + LIGHT),
                ("spec", SPEC, "pub open spec fn planted_spec" + LIGHT)]):
            with self.subTest(name):
                self.t.append(path, verus(src))
                self.assertEqual(self.new_findings(rules=siblings(OPEN)), [])

    # --- nlarith: no leak ---------------------------------------------------------------------------------------------

    def test_nonlinear_assert_by_outside_math_is_refused(self):
        # `by (nonlinear_arith)` with a space, on an assert, in a non-math file: the form of the grandfathered sites,
        # which tools/lint_baseline.tsv lists; a new one is refused.
        self.t.append(RUNNER, verus("proof fn planted_nl(a: int, b: int) {\n"
                                    "    assert(a * b >= 0 || a * b < 0) by (nonlinear_arith);\n}\n"))
        self.only_vla("nlarith", "`nonlinear_arith` outside")
