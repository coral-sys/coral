"""Lint controls: class LastRecordCallsite (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import ENGINE, Base


class LastRecordCallsite(Base):
    """config/lint-rules/last-record-callsite.toml: only the path's build writes a block that is read back."""

    def test_a_block_that_is_read_back_elsewhere_is_refused(self):
        # Negative control: another file of the engine takes the road of a record of one request.
        self.t.append(ENGINE, "\nfn x() { let _ = build_one_request_record(g, w, block, state, scratch); }\n")
        self.only_vla("last-record-callsite", "build_one_request_record")
