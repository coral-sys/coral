"""Lint controls: class CollCallCallsite (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import ENGINE, Base


class CollCallCallsite(Base):
    """config/lint-rules/coll-call-callsite.toml: a raw-address collective call is issued only by the shared backend's collective step."""

    def test_a_collective_call_outside_the_bindings_is_refused(self):
        # Negative control: plugin code issues the call itself, in method and path form.
        for call, name in self.cases((("lib.run_coll(&comm, false, &a, &s)", "run_coll"), ("CollLibrary::run_coll(&lib, &comm, false, &a, &s)", "run_coll"))):
            with self.subTest(call=call):
                self.t.append(ENGINE, f"\nfn x() {{ let _ = {call}; }}\n")
                self.only_vla("coll-call-callsite", name)
