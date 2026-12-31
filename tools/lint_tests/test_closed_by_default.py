"""Lint controls: class ClosedByDefault (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import tomllib

from lint_harness import PLUGIN, WS, Base, crate_path, module_of, siblings

RULE = "closed-by-default"
# The heavy-spec plants go in support/sha256 (outside core/spec): no instance of no-new-open-spec reads it, so a plant
# there is found by one rule of the kind alone.
CORE = crate_path("coral-tcb", "src/lib.rs")
SPEC_CORE = module_of("coral-collections", "spec fn")
QUANTIFIED = "(x: int) -> bool {\n    forall|i: int| 0 <= i < x ==> i >= 0\n}\n"


def spec(head: str, body_lines: list[str]) -> str:
    """A spec fn `head` whose body is `body_lines`, inside `verus!`."""
    return "verus! {\n" + head + "(x: int) -> bool {\n" + "".join(f"    {b}\n" for b in body_lines) + "}\n}\n"


class ClosedByDefault(Base):
    """config/lint-rules/closed-by-default.toml flags a heavy open spec fn outside core/spec: a quantifier, more than 10 code
    lines inside its braces, more than 3 top-level `&&&` conjuncts. `pub open(crate)` is judged too, an inline allow
    comment suppresses nothing, and spikes/ is not exempt."""

    def test_four_conjuncts(self):
        self.t.append(CORE, spec("pub open spec fn planted_four", [f"&&& x > {i}" for i in range(4)]))
        self.only_vla(RULE, "planted_four: heavy open spec (4 conjuncts (max 3))")

    def test_eleven_lines(self):
        self.t.append(CORE, spec("pub open spec fn planted_eleven", ["x > 0"] + [f"    + {i}" for i in range(10)]))
        self.only_vla(RULE, "planted_eleven: heavy open spec (11 lines (max 10))")

    def test_inline_allow_comment_does_not_suppress(self):
        self.t.append(CORE, "verus! {\n// verus-lint: allow(closed-by-default): planted reason\n"
                      "pub open spec fn planted_allowed" + QUANTIFIED + "}\n")
        self.only_vla(RULE, "planted_allowed: heavy open spec (quantifier)")

    def test_open_crate_is_judged(self):
        self.t.append(CORE, "verus! {\npub open(crate) spec fn planted_crate" + QUANTIFIED + "}\n")
        self.only_vla(RULE, "planted_crate: heavy open spec (quantifier)")

    def test_spikes_are_not_exempt(self):
        self.t.new_crate("spikes/planted", "coral-planted-spike",
                         files={"src/lib.rs": "verus! {\npub open spec fn planted_spike" + QUANTIFIED + "}\n"})
        self.only_vla(RULE, "spikes/planted/src/lib.rs::planted_spike: heavy open spec (quantifier)")

    def test_three_conjuncts_in_ten_lines_pass(self):
        # The twin at both caps: 3 top-level conjuncts, 10 code lines inside the braces, no quantifier.
        body = ["&&& x > 0", "&&& x", "    > 1", "&&& x", "    < 100", "    + 1", "    + 2", "    + 3", "    + 4", "    + 5"]
        self.t.append(CORE, spec("pub open spec fn planted_light", body))
        self.assertEqual(self.new_findings(rules=siblings(RULE)), [])


OWED = "closed-by-default-owed"
OWED_FILE = crate_path("coral-spec", "src/serving/aux_inputs.rs")


class ClosedByDefaultOwed(Base):
    """config/lint-rules/closed-by-default-owed.toml asks the files that closed-by-default leaves out for their owed specs: a heavy open spec fn there is found, but for one with a reason line above it."""

    def test_a_further_heavy_spec_in_an_owed_file_is_found(self):
        self.t.append(OWED_FILE, "verus! {\npub open spec fn planted_owed" + QUANTIFIED + "}\n")
        self.only_vla(OWED, "planted_owed: heavy open spec (quantifier)")

    def test_a_bare_allow_comment_is_refused(self):
        self.t.append(OWED_FILE, f"verus! {{\n// verus-lint: allow({OWED})\npub open spec fn planted_bare_owed" + QUANTIFIED + "}\n")
        self.only_vla(OWED, "gives no reason")

    def test_a_reason_line_passes(self):
        self.t.append(OWED_FILE, f"verus! {{\n// verus-lint: allow({OWED}): planted reason\npub open spec fn planted_said" + QUANTIFIED + "}\n")
        self.assertEqual(self.new_findings(rules=siblings(OWED)), [])

    def test_no_file_is_left_out_of_both(self):
        rules = WS / "config/lint-rules"
        read = lambda rule: tomllib.loads((rules / f"{rule}.toml").read_text(encoding="utf-8"))["ast"]["rules"][rule]
        # Judged otherwise: no crate calls the witnesses, and calls.rs has definitions that are open to its own module alone.
        others = {"tests/witness/**", crate_path("coral-runtime-session", "src/execution_state/calls.rs")}
        self.assertEqual(set(read(RULE)["exclude"]) - others, set(read(OWED)["include"]))


NEW = "no-new-open-spec"
RUNNER = crate_path("coral-spec", "src/lib.rs")
LIGHT = "(x: int) -> bool { x > 0 }\n"


class NoNewOpenSpec(Base):
    """config/lint-rules/no-new-open-spec.toml flags every open spec fn with a body under the paths it includes (std/ among them), light ones too (a presence
    ratchet: tools/cap_delta.py refuses a new one in a pull request). A reason line
    `// verus-lint: allow(no-new-open-spec): <reason>` excuses one; a bare allow comment does not; a closed or opaque
    spec fn, and any open one under core/spec, pass."""

    def test_new_open_crate_spec_in_std(self):
        self.t.append(PLUGIN, "verus! {\npub open(crate) spec fn planted_std" + LIGHT + "}\n")
        self.only_vla(NEW, f"{PLUGIN}::planted_std: heavy open spec (1 lines (max 0))")

    def test_bare_allow_comment_is_refused(self):
        self.t.append(PLUGIN, f"verus! {{\n// verus-lint: allow({NEW})\npub open spec fn planted_bare" + LIGHT + "}\n")
        self.only_vla(NEW, "gives no reason")

    def test_reason_line_closed_opaque_and_core_pass(self):
        for name, path, src in self.cases([
                ("reason", PLUGIN, f"// verus-lint: allow({NEW}): planted reason\npub open spec fn planted_ok" + LIGHT),
                ("closed", RUNNER, "pub closed spec fn planted_closed" + LIGHT),
                ("opaque", PLUGIN, "#[verifier::opaque]\npub open spec fn planted_opaque" + LIGHT),
                ("opaque-clean", RUNNER, "#[verifier::opaque]\npub open spec fn planted_opaque_clean" + LIGHT),
                ("core", SPEC_CORE, "pub open spec fn planted_core" + LIGHT)]):
            with self.subTest(name):
                self.t.append(path, "verus! {\n" + src + "}\n")
                self.assertEqual(self.new_findings(rules=siblings(NEW)), [])
