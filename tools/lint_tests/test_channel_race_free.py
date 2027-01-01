"""Lint controls: class ChannelRaceFree (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "channel-race-free"
CHANNEL = crate_path("coral-runtime-staged-copies", "src/channel.rs")
WALK = crate_path("coral-runtime-session", "src/execution_state/proved/records_upload/runs.rs")
LANDING = crate_path("coral-runtime-session", "src/execution_state/proved/records_upload_staged.rs")
PAST = crate_path("coral-runtime-session", "src/execution_state/proved/pages_on_past.rs")


class ChannelRaceFree(Base):
    """config/lint-rules/channel-race-free.toml: a staged table's producers and its race-free landings rest on no finished record's memory."""

    def test_a_finished_record_named_in_a_producer_or_landing_is_refused(self):
        # Negative controls: the core's spec of a finished record and the landing at a record's events, by a `use`, a path in full and another name.
        for file, code in self.cases((
            (WALK, "use coral_spec::execution::run::unfinished_run::unfinished_physical;"),
            (LANDING, "use coral_spec::execution::run::unfinished_run::unfinished_physical as planted;"),
            (PAST, "fn planted() { let _ = unfinished_run::unfinished_physical; }"),
            (CHANNEL, "use coral_spec::execution::run::unfinished_run::*;"),
            (WALK, "use coral_runtime_execution::session::host_meets::planned::logs_there::at_point::lemma_record_point;"),
            (LANDING, "use coral_runtime_execution::session::host_meets::planned::logs_there::at_point as planted;"),
        )):
            with self.subTest(file=file, code=code):
                self.t.append(file, f"\n{code}\n")
                self.only_vla(RULE, file)
