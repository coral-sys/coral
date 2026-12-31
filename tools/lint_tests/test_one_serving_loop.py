"""Lint controls: class OneServingLoop (run by tools/test_lint.py; shared harness in lint_harness.py).

The rule one-serving-loop: no name of the loop before the batch scheduler comes back, in the serving loop, its policies, the seam,
the roots and the targets."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "one-serving-loop"
LOOP = crate_path("coral-server-worker", "src/clients.rs")
SEAM = crate_path("coral-runtime-executor", "src/seam.rs")
HELD = crate_path("coral-runtime-session", "src/execution_state/slices.rs")
TARGET = crate_path("coral-server-startup", "src/live.rs")
SHARED = crate_path("coral-runtime-root-session", "src/lib.rs")


class OneServingLoop(Base):
    def test_a_name_of_the_old_loop_is_found(self):
        for name, path, word, src in self.cases([
                ("a second loop", LOOP, "Batcher", "struct Batcher;\n"),
                ("its scheduler in test code", LOOP, "Sched", "#[cfg(test)]\nmod planted_tests {\n    struct Sched;\n}\n"),
                ("a call of the session by hand", SEAM, "alloc_slice", "fn alloc_slice() {}\n"),
                ("cells by hand in the checked execution", HELD, "reclaim_slice", "fn reclaim_slice() {}\n"),
                ("a call by hand in the session that the roots share", SHARED, "submit_ahead", "fn submit_ahead() {}\n"),
                ("a second start", TARGET, "serve_over", "fn serve_over() {}\n")]):
            with self.subTest(name):
                self.t.append(path, src)
                self.only_new(RULE, f"`{word}`")

    def test_a_longer_word_and_a_comment_are_not_found(self):
        for name, src in self.cases([
                ("a longer word", "struct Schedule;\n"),
                ("a comment", "// a Batcher, its Sched and serve_over\n")]):
            with self.subTest(name):
                self.t.append(LOOP, src)
                self.assertEqual(self.new_findings(rules=(RULE,)), [])
