"""Lint controls: class TargetCompared (run by tools/test_lint.py; shared harness in lint_harness.py).

Rules target-compared and gpu-count-compared (verus-lint quarantined_syntax): shared code does not ask which target runs."""

from __future__ import annotations

from lint_harness import Base, crate_path, siblings

NAME, COUNT = "target-compared", "gpu-count-compared"
START = crate_path("coral-server-startup", "src/lib.rs")
CHECKED = crate_path("coral-device-h100", "src/lib.rs")


def verus(src: str) -> str:
    return "verus! {\n" + src + "}\n"


class TargetCompared(Base):
    def lines(self, rule: str) -> list[str]:
        return [e for e in self.t.vla(rules=siblings(rule)) if f"[{rule}]" in e]

    def test_the_landed_tree_passes(self):
        for rule in (NAME, COUNT):
            self.assertEqual(self.lines(rule), [])

    def test_a_question_which_target_runs_is_refused(self):
        for rule, path, src in self.cases([
                (NAME, START, 'fn planted(card: &Card) -> bool { card.called == "a card" }\n'),
                (NAME, START, "impl Application { fn planted(&self) -> u32 { match self.name { _ => 1 } } }\n"),
                (NAME, CHECKED, verus('fn planted(c: &TargetConstants) -> bool { c.device_kind == "kind" }\n')),
                (COUNT, START, "fn planted(gpus: u32) -> u64 { if gpus == 4 { 1 } else { 0 } }\n"),
                (COUNT, START, "fn planted(gpus: &[u32]) -> u64 { match gpus.len() { 2 => 1, _ => 0 } }\n"),
                (COUNT, START, "const FOUR: u32 = 4;\nfn planted(cards: u32) -> bool { cards != FOUR }\n"),
                (COUNT, START, "fn planted(all: &[WorldConfig], gpus: usize) -> bool { all.iter().any(|w| w.gpus == gpus) }\n"),
                (COUNT, CHECKED, verus("fn planted(world: u32) -> bool { world == 4 }\n"))]):
            with self.subTest(rule=rule, path=path, src=src):
                self.t.append(path, src)
                lines = self.lines(rule)
                self.assertTrue(len(lines) == 1 and path in lines[0], "\n".join(lines))

    def test_what_every_target_may_meet_passes(self):
        for path, src in self.cases([
                (START, "fn planted(gpus: u32) -> bool { gpus > 1 }\nfn planted_none(gpus: u32) -> bool { gpus == 0 }\n"),
                (START, "fn planted(world: u32, c: &Group) -> bool { world != c.world() }\n"),
                (START, "fn planted(card: &Card) -> String { format!(\"the {} did not open\", card.called) }\n"),
                (START, "#[cfg(test)]\nmod planted { fn two(gpus: u32) -> bool { gpus == 2 } }\n"),
                # The target's own crate may say what it likes.
                (crate_path("coral-llama31-mi210", "src/lib.rs"), "fn planted(gpus: u32) -> bool { gpus == 2 }\n")]):
            with self.subTest(path=path, src=src):
                self.t.append(path, src)
                self.assertEqual(self.lines(NAME) + self.lines(COUNT), [])
