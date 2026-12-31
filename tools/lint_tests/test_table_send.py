"""Lint controls: class TableSend (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

HELD = crate_path("coral-runtime-execution", "src/session/values_in_memory.rs")
DELIVER = crate_path("coral-runtime-execution", "src/session/control/deliver.rs")
FACTS = crate_path("coral-runtime-table-checks", "src/staged_facts/table_open.rs")


class TableSend(Base):
    """config/lint-rules/table-send-callsite.toml: only the session's submission sends a step and says how that went."""

    def test_a_step_sent_or_settled_outside_the_submission_is_refused(self):
        sends = ("t.send_checked(c)", "TableState::send_checked(t, c)")
        settles = ("o.settle(&r)", "TablesInFlight::settle(o, &r)")
        planted = [(s, c, "TableState::send_checked") for s in (HELD, DELIVER, FACTS) for c in sends]
        planted += [(s, c, "TablesInFlight::settle") for s in (HELD, FACTS) for c in settles]
        for site, call, name in self.cases(planted):
            with self.subTest(site=site, call=call):
                self.t.append(site, f"\nfn x() {{ let _ = {call}; }}\n")
                self.only_vla("table-send-callsite", name)
