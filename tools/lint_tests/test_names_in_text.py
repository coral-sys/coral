"""Lint controls (run by tools/test_lint.py; shared harness in lint_harness.py): a name that a comment or a page writes is one that the code has (type-names-in-text, fn-names-in-text, packages-in-text)."""

from __future__ import annotations

from lint_harness import Base, crate_path

TYPES, FNS, PACKAGES = "type-names-in-text", "fn-names-in-text", "packages-in-text"
CORE = crate_path("coral-spec", "src/lib.rs")
PLAIN = crate_path("coral-frontend-openai", "src/lib.rs")
PAGE = "docs/planted.md"
SCRIPT = "tools/planted.sh"


class NamesInText(Base):
    def put(self, path: str, text: str) -> None:
        (self.t.append if path.endswith(".rs") else self.t.write)(path, text)

    def test_a_name_that_no_code_has_is_refused(self):
        for rule, name, path, text in self.cases([
                (TYPES, "PlantedVanished", PAGE, "The server calls PlantedVanished here.\n"),
                (TYPES, "PlantedVanished", PLAIN, "// The server calls `Vec<PlantedVanished>` here.\n"),
                (TYPES, "PlantedVanished", SCRIPT, "true  # what PlantedVanished was\n"),
                (TYPES, "lemma_planted_vanished", CORE, "// By lemma_planted_vanished.\n"),
                (FNS, "planted_vanished", CORE, "// It calls `planted_vanished()`.\n"),
                (FNS, "Plantedvanished", PAGE, "The trait `Plantedvanished` is what a server runs.\n")]):
            with self.subTest(name, path=path):
                self.put(path, text)
                self.only_vla(rule, f"`{name}`")

    def test_a_crate_or_an_item_that_is_gone_is_refused(self):
        for name, path, text in self.cases([
                ("coral_planted_vanished", PAGE, "See coral_planted_vanished::lists.\n"),
                ("coral_planted_vanished", CORE, "// The lists of coral_planted_vanished.\n"),
                ("coral-planted-vanished", PAGE, "The crate `coral-planted-vanished`.\n"),
                ("coral-planted-vanished", SCRIPT, "cargo test -p coral-planted-vanished\n"),
                ("coral_runtime_executor::PlantedCalls", SCRIPT, "# as coral_runtime_executor::PlantedCalls says\ntrue\n")]):
            with self.subTest(name, path=path):
                self.put(path, text)
                self.only_vla(PACKAGES, f"`{name}`")

    def test_names_that_the_code_has_and_names_of_others_pass(self):
        for name, path, text in self.cases([
                ("ours", PAGE, "`ExecutionState`, `coral_runtime_executor::Executor`, the crate `coral-runtime-executor`; `-p coral-runtime-executor`.\n"),
                ("others", PAGE, "PyTorch, FlashAttention and 4 GiB.\n"),
                ("a form", CORE, "// `PlantedVanished*`, lemma_planted_{a,b} and https://example.org/PlantedVanished\n"),
                ("an example that rustdoc compiles", CORE, "/// ```\n/// struct PlantedVanished;\n/// ```\npub fn planted() {}\n"),
                ("no backticks", CORE, "// planted_vanished is a word here.\n")]):
            with self.subTest(name):
                self.put(path, text)
                self.assertEqual(self.new_findings(rules=(TYPES, FNS, PACKAGES)), [])
