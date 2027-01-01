"""Lint controls: class SubmitRecords (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import re

from lint_harness import ENGINE, Base, trust_assumption

# Each record function of coral-runtime-submission makes a log entry, a ticket's tokens, completion evidence or a captured
# graph's read-back; a call from any file outside its allow list is refused by name.
RECORD_FNS = ("record_op", "record_replay", "record_saw", "observe_done", "record_capture", "run_host")
# The CPU device's wrappers (assumption cpu-device) and its unrecorded test run.
CPU_FNS = ("cpu_launch", "cpu_capture", "cpu_replay", "cpu_write", "cpu_read", "cpu_done", "run_alone")


class SubmitRecords(Base):
    def test_record_functions_called_outside_their_files(self):
        # Negative controls, one per function: a second caller could make an entry or a token beside no vendor call.
        for name in self.cases(RECORD_FNS + CPU_FNS):
            with self.subTest(name=name):
                self.t.append(ENGINE, f"fn x() {{ {name}(a, b); }}\n")
                self.only_vla("submit-records-callsite", name)

    def test_a_seats_records_taken_outside_an_opener(self):
        # Negative controls: code that is given a request slot and takes the row's log out of it could record work that never
        # ran; only a backend's open and HostSide::new do.
        for call in self.cases(("s.into_records()", "DeviceRegistration::into_records(s)")):
            with self.subTest(call=call):
                self.t.append(ENGINE, f"fn x(s: DeviceRegistration) {{ let _ = {call}; }}\n")
                self.only_vla("submit-records-opens", "DeviceRegistration::into_records")

    def test_marked_records_taken_outside_an_opener(self):
        # Negative control: the same records with the mark of a handle are the opener's to take too.
        self.t.append(ENGINE, "fn x(s: DeviceRegistration) { let _ = s.into_marked_records(Ghost(0)); }\n")
        self.only_vla("submit-records-opens", "DeviceRegistration::into_marked_records")

    def test_a_session_started_outside_the_one_startup(self):
        # Negative control: a second place that starts a session could take a row of the same device again.
        self.t.append(ENGINE, "fn x() { let _ = SessionAuthority::open(); }\n")
        self.only_vla("submit-records-opens", "SessionAuthority::open")

    def test_the_rows_call_sites_are_the_rules_allow_list(self):
        # Negative control: the rule reads its callers from the trust assumptions, so an assumption that drops a call site refuses
        # the call it no longer names (the assumption and the rule cannot differ).
        row = trust_assumption("record-replay")
        cells = re.search(r"\| `record_replay` \| `[^|]+ \|", (self.t.root / row).read_text())
        self.assertTrue(cells, f"{row} names no call site of record_replay")
        self.t.judges = tuple(re.findall(r"`([^`]+\.rs)`", cells[0]))  # the real callers, which the assumption no longer names
        self.t.edit(row, cells[0], "| `record_replay` | none |")
        self.only_vla("submit-records-callsite", "record_replay")
