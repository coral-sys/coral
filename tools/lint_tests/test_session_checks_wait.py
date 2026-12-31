"""Lint controls: class SessionChecksWait (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from lint_harness import Base, crate_path

CONFIG = "config/lint-rules/planted-checks-run.toml"
SERVING = "runtime/serving/src"
OWNER = re.compile(r"\bCheckedExecution\b")
# How an exception of the rule says that its check waits for the server to run the session.
WAITS = re.compile(r"goes with the serving PR|the session('s)? pull request\b.*\bremoves this line")
COMMENT = re.compile(r"//\s*verus-lint:\s*allow\(planted-checks-run\):(.*)")


def left(ws: Path) -> list[str]:
    """The checks that still wait for the server, once coral-runtime-serving names the session's owner: the rule's `allow`
    entries as `file::item`, and its comments above a function as `file:line`. Before that any number may wait."""
    if not any(OWNER.search(p.read_text()) for p in sorted((ws / SERVING).rglob("*.rs"))):
        return []
    rule = tomllib.loads((ws / CONFIG).read_text())["ast"]["rules"]["planted-checks-run"]
    entries = [f"{e['file']}::{e['item']}" for e in rule.get("allow", []) if WAITS.search(e["reason"])]
    return entries + [f"{p.relative_to(ws)}:{n}" for p in sorted(p for top in ("std", "runtime", "engines") for p in (ws / top).rglob("*.rs"))
                      for n, line in enumerate(p.read_text().splitlines(), 1)
                      if (m := COMMENT.search(line)) and WAITS.search(m[1])]


class SessionChecksWait(Base):
    """A planted check may have an exception of `planted-checks-run` that says it waits for the server to run the session.
    Once coral-runtime-serving names the session's owner, no such exception may stand: the rule refuses one for a check that
    runs, this control also one for a check that nothing reaches."""

    ENTRY = '{ file = "runtime/execution/src/session/waits.rs", item = "waits", reason = "goes with the serving PR" },'

    def link_the_server(self):
        self.t.write(f"{SERVING}/planted.rs", "use coral_runtime_session::execution_state::checked_execution::CheckedExecution;\n")

    def test_none_waits_once_the_server_runs_the_session(self):
        self.assertEqual(left(self.t.root), [])

    def test_an_entry_that_still_waits_is_refused(self):
        # Negative control: the server names the owner, and an entry of the rule says that its check waits for that.
        self.t.write(CONFIG, (self.t.root / CONFIG).read_text().replace("\noverridable = ", f"\nallow = [{self.ENTRY}]\noverridable = ", 1))
        self.link_the_server()
        self.assertIn("runtime/execution/src/session/waits.rs::waits", left(self.t.root))

    def test_a_comment_that_still_waits_is_refused(self):
        # Negative control: the same of an exception that stands above its function.
        rel = crate_path("coral-runtime-session", "src/execution_state/planted.rs")
        self.t.write(rel, "\n// verus-lint: allow(planted-checks-run): goes with the serving PR\nfn waits() {}\n")
        self.link_the_server()
        self.assertIn(f"{rel}:2", left(self.t.root))

    def test_a_check_may_wait_before_that(self):
        # Must pass: a comment waits, and nothing of the server names the owner (its files that do go from the copy).
        for p in sorted((self.t.root / SERVING).rglob("*.rs")):
            if OWNER.search(p.read_text()):
                self.t.write(str(p.relative_to(self.t.root)), "")
        self.t.write(crate_path("coral-runtime-session", "src/execution_state/planted.rs"),
                     "\n// verus-lint: allow(planted-checks-run): goes with the serving PR\nfn waits() {}\n")
        self.assertEqual(left(self.t.root), [])
