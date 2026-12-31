"""Lint controls: class SessionSealCallsite (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "session-seal-callsite"
SERVING = crate_path("coral-runtime-serving", "src/planted.rs")


class SessionSealCallsite(Base):
    """A session's seal and its gate are made at one call site each."""

    def test_a_second_caller_is_refused(self):
        plants = {"OpenSeal::of(right, v, files, x)": "OpenSeal::of", "coral_runtime_plugin::plugin::serving::seal::OpenSeal::of(right, v, files, x)": "OpenSeal::of",
                  "seal_of(&o, files, &mut parts, read)": "seal_of", "Gate::new(seal)": "Gate::new"}
        for call, name in self.cases(plants.items()):
            with self.subTest(call):
                self.t.write(SERVING, f"fn planted() {{ let _ = {call}; }}\n")
                self.only_vla(RULE, name)

    def test_another_spelling_of_the_call_is_refused(self):
        plants = {"OpenSeal::of::<L, R, F>(right, v, files, x)": "OpenSeal::of", "<OpenSeal>::of(right, v, files, x)": "OpenSeal::of",
                  "seal_of::<L, R, F, B, K>(&o, files, &mut parts, read)": "seal_of", "<Gate>::new(seal)": "Gate::new"}
        for call, name in self.cases(plants.items()):
            with self.subTest(call):
                self.t.write(SERVING, f"fn planted() {{ let _ = {call}; }}\n")
                self.only_vla(RULE, name)

    def test_another_name_is_refused(self):
        # Negative controls: under a rename or an alias, the call itself would not show the maker. The file that calls it may not rename it either.
        plants = (("use coral_runtime_plugin::plugin::serving::seal::OpenSeal as S;", "renamed to `S`"), ("use coral_runtime_plugin::plugin::serving::gate::Gate as G;", "renamed to `G`"),
                  ("type S = OpenSeal;", "type S"), ("type G = Gate;", "type G"))
        for line, needle in self.cases(plants):
            with self.subTest(line):
                self.t.write(SERVING, f"{line}\nfn planted() {{}}\n")
                self.only_vla(RULE, needle)

    def test_the_function_under_another_name_is_refused(self):
        self.t.write(SERVING, "use coral_runtime_execution::session::startup_rows::seal_of as make;\nfn planted() { let _ = make(&o, files, &mut parts, read); }\n")
        self.only_vla(RULE, "seal_of")

    def test_an_allowed_caller_may_not_rename_what_it_calls(self):
        # Negative control: `allow` lets a file call the maker, and only `home` lets it give the maker another name.
        callers = (("coral-runtime-execution", "src/session/startup_rows.rs", "use coral_runtime_plugin::plugin::serving::seal::OpenSeal as S;", "renamed to `S`"),
                   ("coral-runtime-serving", "src/opened.rs", "use coral_runtime_execution::session::startup_rows::seal_of as make;", "seal_of"),
                   ("coral-runtime-session", "src/execution_state/session_gate.rs", "use coral_runtime_plugin::plugin::serving::gate::Gate as G;", "renamed to `G`"))
        for crate, file, line, needle in self.cases(callers):
            with self.subTest(file):
                self.t.append(crate_path(crate, file), f"\n{line}\n")
                self.only_vla(RULE, needle)

    def test_the_files_that_the_rule_names_may_call(self):
        # Pass control: a call from the one file that may make it. That the tree itself passes is class Clean's.
        callers = (("coral-runtime-execution", "src/session/startup_rows.rs", "OpenSeal::of(right, v, files, x)"), ("coral-runtime-serving", "src/opened.rs", "seal_of(&o, files, &mut parts, read)"),
                   ("coral-runtime-session", "src/execution_state/session_gate.rs", "Gate::new(seal)"))
        for crate, file, call in self.cases(callers):
            with self.subTest(file):
                self.t.append(crate_path(crate, file), f"\nfn planted() {{ let _ = {call}; }}\n")
                self.clean_vla(rule=RULE)

    def test_a_proof_that_makes_a_seal_is_refused(self):
        # Negative control: the maker is a proof function, so its callers stand in proofs, in `verus!`.
        self.t.write(SERVING, "verus! {\nproof fn planted(tracked r: SealRight) { let tracked s = OpenSeal::of(r, v, files, x); }\n}\n")
        self.only_vla(RULE, "OpenSeal::of")

    def test_the_session_and_the_policies_are_judged_too(self):
        for crate in self.cases(("coral-runtime-session", "coral-policy-prefix-cache", "coral-server-command")):
            with self.subTest(crate):
                self.t.write(crate_path(crate, "src/planted.rs"), "fn planted() { let _ = coral_runtime_execution::session::startup_rows::seal_of(&o, files, &mut parts, read); }\n")
                self.only_vla(RULE, "seal_of")

    def test_another_types_of_and_new_pass(self):
        self.t.write(SERVING, "fn planted() { let _ = (Stage::of(3), Vec::<u8>::new(), RunningSession::of(held, told)); }\n")
        self.clean_vla(rule=RULE)
