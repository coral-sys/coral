"""Lint controls: class ExecutorTraits (run by tools/test_lint.py; shared harness in lint_harness.py). Who may implement the traits of coral-runtime-executor,
the seam between a server and an engine: `Engine` and `Executor` promise something, so only code that Verus checks may (ghost-trait-impls, and
serving-driver in the file of the server's loop); `Controller` promises nothing, so the loop, plain Rust, may."""

from __future__ import annotations

import re

from lint_harness import Base, crate_path

LOOP = crate_path("coral-server-worker", "src/step_loop.rs")
SHELL = crate_path("coral-server-worker", "src/lib.rs")
BOOT = crate_path("coral-server-startup", "src/lib.rs")
SERVING = crate_path("coral-runtime-serving", "src/lib.rs")
SEAM = crate_path("coral-runtime-executor", "src/seam.rs")
RULES = ("ghost-trait-impls", "serving-driver")
# One method with a contract of each trait: the rule in the loop's file goes by the methods that an impl gives.
ENGINE = "pub struct Planted;\nimpl coral_runtime_executor::Engine for Planted {\n    fn poll(&mut self) -> Result<NextPoll, FaultWire> { loop {} }\n}\n"
EXECUTOR = "pub struct Planted;\nimpl coral_runtime_executor::Executor for Planted {\n    fn give_up(&mut self) {}\n}\n"
DRIVES = "pub struct Planted;\nimpl<S> coral_runtime_executor::Controller<S> for Planted {\n    fn ended(&mut self, _: Vec<u64>, _: bool) {}\n}\n"

# What would tell a proof something of a `Controller`: a contract, or anything ghost.
SAYS = re.compile(r"\b(requires|ensures|returns|no_unwind|spec|proof|axiom|ghost|tracked|Ghost|Tracked)\b")


def said_by(source: str, trait: str) -> list[str]:
    """The words of SAYS in the code of `trait`, from its name to the brace that closes it, comments left out."""
    code = re.sub(r"//[^\n]*", "", source)
    at = re.search(rf"\bpub trait {trait}\b", code)
    assert at, f"no `pub trait {trait}` there: name the file that has it now"
    depth, i = 0, code.index("{", at.start())
    for j in range(i, len(code)):
        depth += {"{": 1, "}": -1}.get(code[j], 0)
        if depth == 0:
            return SAYS.findall(code[at.start():j])
    raise AssertionError(f"`{trait}` does not end")


class ExecutorTraits(Base):
    def found(self) -> list[str]:
        return [e for e in self.t.vla(rules=("ghost_trait_impl",)) if any(f"[{r}]" in e for r in RULES)]

    def refused(self, *words: str) -> None:
        """One finding, which says each of `words`."""
        errs = self.found()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        for w in words:
            self.assertIn(w, errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_promise_is_kept_by_checked_code_alone(self):
        for name, at, src, rule in self.cases((
                ("Engine in the server", SHELL, ENGINE, "ghost-trait-impls"), ("Executor in the server", SHELL, EXECUTOR, "ghost-trait-impls"),
                ("Executor in a target", BOOT, EXECUTOR, "ghost-trait-impls"),
                ("Engine in the loop's file", LOOP, ENGINE, "serving-driver"), ("Executor in the loop's file", LOOP, EXECUTOR, "serving-driver"),
                ("Executor outside verus! in a checked crate", SERVING, EXECUTOR, "ghost-trait-impls"))):
            with self.subTest(name):
                self.t.append(at, src)
                self.refused(f"[{rule}]", f"{at}:", "impl coral_runtime_executor::Engine for Planted" if src is ENGINE else "impl coral_runtime_executor::Executor for Planted")

    def test_the_loop_drives_from_plain_rust_and_tests_may_fake(self):
        for name, at, src in self.cases((("the tree as it is", LOOP, ""), ("another driver beside it", LOOP, DRIVES),
                                         ("a fake session in a test", SHELL, "#[cfg(test)]\nmod planted {\n" + EXECUTOR + "}\n"),
                                         ("inside verus! in a checked crate", SERVING, "verus! {\n" + EXECUTOR + "}\n"))):
            with self.subTest(name):
                if src:
                    self.t.append(at, src)
                self.assertEqual(self.found(), [])

    def test_only_the_loops_file_is_let_out(self):
        for name, at, src, says in self.cases((("a driver elsewhere in the server", SHELL, DRIVES, "Controller"),
                                               ("a renamed import", SHELL, "use coral_runtime_executor::Executor as Planted;\n", "imported as `Planted`"))):
            with self.subTest(name):
                self.t.append(at, src)
                self.refused("[ghost-trait-impls]", f"{at}:", says)

    TURN = "fn run_iteration(&mut self, executor: &mut E) -> Option<NextPoll>;"

    def test_a_controller_that_promises_is_not_plain_rusts_any_more(self):
        for name, now in self.cases((
                ("an ensures", "fn run_iteration(&mut self, executor: &mut E) -> (r: Option<NextPoll>)\n        ensures\n            r is Some,\n    ;"),
                ("a requires", "fn run_iteration(&mut self, executor: &mut E) -> Option<NextPoll>\n        requires\n            true,\n    ;"),
                ("a spec fn that an impl has to give", self.TURN + "\n    spec fn planted(&self) -> bool;"))):
            with self.subTest(name):
                self.t.edit(SEAM, self.TURN, now)
                self.t.append(LOOP, "// planted: a control reads the crates that it changes, and the loop is in this one\n")
                self.refused("[serving-driver]", f"{LOOP}:", "Controller")

    def test_controller_says_nothing_to_a_proof(self):
        """The rule above sees no ghost function that has a body of its own, so the trait is read here."""
        self.t.there(SEAM)
        source = (self.t.root / SEAM).read_text()
        self.assertEqual(said_by(source, "Controller"), [], "`Controller` tells a proof something: then plain Rust may not implement it (serving-driver.toml)")
        for planted in ("open spec fn planted(&self) -> bool { true }", "proof fn planted(&self) { }", "fn planted(&self, x: Ghost<int>);"):
            self.assertEqual(len(said_by(source.replace(self.TURN, f"{self.TURN}\n    {planted}"), "Controller")), 1, planted)
        self.assertIn("ensures", said_by(source, "Executor"))  # the reader finds what is there

    def test_the_loops_file_hands_no_trait_on_by_another_name(self):
        """A renaming import is refused in every file but the loop's, which is let out: written there and public, it would give another file a name for
        `Executor` that no rule knows. So the file re-exports nothing."""
        self.t.there(LOOP)
        source = (self.t.root / LOOP).read_text()
        reexports = lambda text: len(re.findall(r"\bpub(?:\([^)]*\))?\s+use\b", re.sub(r"//[^\n]*", "", text)))  # noqa: E731
        self.assertEqual(reexports(source), 0, "the loop's file re-exports something")
        for planted in ("pub use coral_runtime_executor::Executor as Planted;", "pub(crate) use coral_runtime_executor::Executor as Planted;",
                        "mod planted { pub use coral_runtime_executor::Executor as Planted; }", "#[allow(unused_imports)] pub use coral_runtime_executor::Executor as Planted;"):
            self.assertEqual(reexports(source + planted + "\n"), 1, planted)
