"""Lint controls: class GateRelease (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "gate-release-callsite"
RELEASE = crate_path("coral-runtime-output-streams", "src/release.rs")
OWNER = crate_path("coral-runtime-session", "src/execution_state/planted.rs")
SERVING = crate_path("coral-runtime-serving", "src/planted.rs")


class GateRelease(Base):
    """config/lint-rules/gate-release-callsite.toml: the release of a request's queue alone lets a word out of the gate."""

    def test_a_second_caller_is_refused(self):
        # Negative controls: the session's owner, which has the gate, and the crate that plain code calls; as a method and by the type's path.
        for file, call in self.cases(((OWNER, "g.release_token(q, i, t, s)"), (SERVING, "Gate::release_token(&mut g, q, i, t, s)"))):
            with self.subTest(file=file):
                self.t.write(file, f"fn planted() {{ let _ = {call}; }}\n")
                self.only_vla(RULE, "release_token")

    def test_the_release_dropped_from_the_list_is_refused(self):
        # Negative control: the rule sees the real call, so its list is the caller that is there.
        self.t.judges = (RELEASE,)
        self.t.edit("config/lint-rules/gate-release-callsite.toml", f'allow = ["{RELEASE}"]', "allow = []")
        self.only_vla(RULE, "release_token")
