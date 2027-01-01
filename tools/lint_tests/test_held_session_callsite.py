"""Lint controls: class HeldSessionCallsite (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path, pristine_all, siblings

RULE = "held-session-callsite"
MAKER = "held-session-back-maker"
CONFIG = "config/lint-rules/held-session-callsite.toml"
SERVING = crate_path("coral-runtime-serving", "src/planted.rs")
SERVER = crate_path("coral-server-command", "src/planted.rs")
INTAKE = crate_path("coral-runtime-execution", "src/session/control/intake.rs")
STORES = "held-session-chain-stores"
INVARIANT = "held-session-invariant"


class HeldSessionCallsite(Base):
    """What coral-runtime-execution keeps for the checked execution alone is called by no other crate of the workspace."""

    def test_a_third_crate_that_calls_one_is_refused(self):
        plants = {"h.note_broken()": "note_broken", "back.admit_next(w)": "admit_next", "h.resolve_batched_requests_in_slots(a, b, c)": "resolve_batched_requests_in_slots",
                  "EngineHandle::<O, R>::open(g, s, r, 7)": "EngineHandle::open", "coral_runtime_execution::session::control::request_buffers::RequestBuffers::new()": "RequestBuffers::new",
                  "SubmissionReceiver::stop(&b)": "SubmissionReceiver::stop", "ReadoutCalls::new(1)": "ReadoutCalls::new", "<Readouts as ReadoutCalls>::new(1)": "Readouts::new"}
        for call, name in self.cases(plants.items()):
            with self.subTest(call):
                self.t.write(SERVING, f"fn planted() {{ let _ = {call}; }}\n")
                self.only_vla(RULE, name)

    def test_every_kind_of_crate_is_judged(self):
        # Negative controls: crates that have no edge to coral-runtime-execution; one that gets it is refused at its first call.
        for crate in self.cases(("coral-server-command", "coral-server-worker", "coral-server-startup", "coral-simulated-backend", "coral-policy-prefix-cache", "coral-shared-mi210", "coral-spec")):
            with self.subTest(crate):
                self.t.write(crate_path(crate, "src/planted.rs"), "fn planted() { let _ = coral_runtime_execution::session::control::EngineHandle::open(g, s, r, 7); }\n")
                self.only_vla(RULE, "EngineHandle::open")

    def test_another_name_for_the_handle_is_refused(self):
        # Negative controls: under an alias or a rename, the call itself would not show the type.
        for line, needle in self.cases((("type Held<O, R> = EngineHandle<O, R>;", "type Held"), ("use coral_runtime_execution::session::control::EngineHandle as Held;", "renamed to `Held`"))):
            with self.subTest(line):
                self.t.write(SERVER, f"{line}\nfn planted() {{ let _ = Held::open(g, s, r, 7); }}\n")
                self.only_vla(RULE, needle)

    def test_a_second_maker_of_a_back_is_refused(self):
        # Negative controls: in the one module that can write a `SubmissionReceiver` down, and in a crate that gets one from somewhere.
        for file, back in self.cases(((INTAKE, "SubmissionReceiver<W>"), (INTAKE, "Option<SubmissionReceiver<W>>"), (SERVER, "SubmissionReceiver<W>"))):
            with self.subTest(file=file, back=back):
                (self.t.append if file == INTAKE else self.t.write)(file, f"\nfn planted<W>() -> {back} {{ made() }}\n")
                self.only_vla(MAKER, "SubmissionReceiver<_>")

    def test_a_common_name_is_refused_in_a_crate_without_an_exception(self):
        plants = {"coral_runtime_execution::session::control::intake::pair(row, t, at)": "pair", "single(d, l)": "single",
                  "s.place_of(q, None)": "place-of", "p.check_kept(ups)": "check-kept"}
        for call, name in self.cases(plants.items()):
            with self.subTest(call):
                self.t.write(SERVER, f"fn planted() {{ let _ = {call}; }}\n")
                self.only_vla(f"held-session-{name}", name.replace("-", "_"))

    def test_the_exceptions_are_the_crates_that_need_one(self):
        # Negative controls: one more exception keeps out nothing, and one fewer shows the crate's own function.
        crates = ("coral-op-dense", "coral-decode-rules")
        entry, idle = (f'  "{crate_path(crate)}/**",' for crate in crates)
        for new, needle in self.cases(((f"{idle} {entry.strip()}", "keeps out no finding"), ("", "single"))):
            with self.subTest(new):
                # In the entry's own line: one more line would move the lines of the others, which keep out nothing in a part of the tree.
                self.t.judges = tuple(crate_path(crate, "Cargo.toml") for crate in crates)
                self.t.edit(CONFIG, entry, new)
                self.only_vla("held-session-single", needle)

    def test_the_held_session_alone_asks_for_the_stores(self):
        # Negative controls: the prefix cache's crate and serving.
        ask = "fn planted() { let _ = h.chain_stores_ref(); }\n"
        for file in self.cases((crate_path("coral-policy-prefix-cache", "src/planted.rs"), SERVING)):
            with self.subTest(file=file):
                self.t.write(file, ask)
                self.only_vla(STORES, "chain_stores_ref")

    def test_the_theorem_of_a_claim_alone_asks_for_the_invariant(self):
        # Negative controls: a server's root, and a second file of each crate that has the theorem or passes the answer on. The files that may ask, as they are on the tree, pass.
        ask = "fn planted() { session.known_by_invariant(); }\n"
        for file in self.cases((crate_path("coral-shared-h100", "src/planted.rs"), SERVING, crate_path("coral-runtime-root-session", "src/planted.rs"),
                                crate_path("coral-backend-compiled-skeleton", "src/planted.rs"), crate_path("coral-witness-tpu-root", "src/planted.rs"))):
            with self.subTest(file=file):
                self.t.write(file, ask)
                self.only_vla(INVARIANT, "known_by_invariant")

    def test_the_session_itself_and_another_crates_method_of_that_name_pass(self):
        self.t.write(crate_path("coral-runtime-session", "src/execution_state/planted.rs"), "fn planted() { let _ = (h.note_broken(), pair(row, t, at)); }\n")
        self.t.write(SERVING, "fn planted() { let _ = (s.deliver(c, n), all.take(3), Vec::<u8>::new(), q.stop()); }\n")
        self.t.write(SERVER, "fn planted<W>(b: &SubmissionReceiver<W>) -> (SubmissionSender<W>, SubmissionReceiver<W>) { b.waiting() }\n")
        both = (*siblings(RULE), *siblings(MAKER))  # in one run: these crates depend on most others
        self.assertEqual(len(both), 2)
        self.assertEqual([e for e in self.t.vla(rules=both) if e not in pristine_all()], [])
