"""Lint controls: class ServingSurface (run by tools/test_lint.py; shared harness in lint_harness.py). What a root (engines/shared) may
show of itself: config/lint-rules/serving-surface.toml, and the session that every root has: root-session-surface.toml. The rule's own tests hold every shape; here one plant for each parameter."""

from __future__ import annotations

from lint_harness import WS, Base, crate_path

LIB = "engines/shared/planted-root/src/lib.rs"
NESTED = "engines/shared/planted-group/planted-inner/src/lib.rs"


class ServingSurface(Base):
    def plant(self, lib: str, text: str) -> None:
        """A root whose library is `text`, at file `lib`."""
        at = lib.removesuffix("/src/lib.rs")
        self.t.new_crate(at, "coral-" + at.rsplit("/", 1)[-1], files={"src/lib.rs": text})

    def test_each_open_shape_is_refused(self):
        for text, says in self.cases([
            ("pub trait Planted {}", "`pub trait Planted`"),
            ("pub struct Planted<T> { t: T }", "`Planted` has a generic parameter"),
            ("pub fn planted(f: impl Fn(u8)) { f(1) }", "written with `implFn(u8)`"),
            ("pub fn planted() -> Option<Box<dyn Send>> { None }", "written with `Box<dynSend>`"),
            ("type Planted = Vec<fn(u8)>;", "`Planted` is written with `fn(u8)`"),
            ("pub struct Planted;", "`Planted` has no private field"),
            ("vstd::prelude::verus! { pub struct Planted { pub ghost g: int } }", "`Planted` has a public field, g"),
            ("pub enum Planted { A }", "`pub enum Planted`"),
            ("struct Planted;\nimpl core::ops::Deref for Planted { type Target = u8; fn deref(&self) -> &u8 { &0 } }", "`impl core::ops::Deref for Planted`"),
            ("pub use coral_runtime_execution::lineage::StepHandle;", "`pub use coral_runtime_execution::lineage::StepHandle`"),
            ("#[cfg(debug_assertions)]\nfn planted() {}", "names `debug_assertions`"),
            ("macro_rules! planted { () => {} }", "`macro_rules!`"),
        ]):
            with self.subTest(says):
                self.plant(LIB, text + "\n")
                self.only_new("serving-surface", says)

    def test_a_root_at_any_depth_and_any_file_of_it_is_judged(self):
        real = crate_path("coral-shared-mi210", "src/lib.rs")
        for lib, file in self.cases([(NESTED, NESTED), (LIB, LIB.replace("lib.rs", "deep/in.rs")), (real, real)]):
            with self.subTest(file):
                if lib != real:
                    self.plant(lib, "pub mod deep;\n" if file != lib else "")
                    self.t.write(file, "")
                self.t.append(file, "pub trait PlantedHandle {}\n")
                self.only_new("serving-surface", f"{file}:")

    def test_coral_runtime_serving_may_be_generic(self):  # positive control: a root closes it, and plain Rust cannot depend on it
        self.t.append(crate_path("coral-runtime-serving", "src/lib.rs"), "pub trait PlantedPlug {}\npub struct PlantedOver<T> { t: T }\n")
        self.assertEqual([e for e in self.new_findings(("serving-surface",)) if "serving-surface" in e], [])

    def test_a_closed_type_and_a_re_export_of_layer_1_pass(self):  # positive control
        self.plant(LIB, "pub use coral_runtime_requests::Request as Planted;\npub struct PlantedHeld { inner: u8 }\n"
                           "impl PlantedHeld { pub fn at(&self, p: coral_plan_schema::data::PlanWire) -> u8 { self.inner } }\n#[cfg(test)]\nmod tests { pub trait PlantedOpen {} }\n")
        self.assertEqual([e for e in self.new_findings(("serving-surface",)) if "serving-surface" in e], [])

    def test_a_path_out_of_the_roots_is_refused(self):
        self.plant(LIB, '#[path = "../../../../runtime/serving/src/stream.rs"]\nmod stream;\n')
        self.t.whole = True  # the file is there: it is refused for its place
        found = [e for e in self.new_findings(("serving-surface",)) if "serving-surface" in e]
        self.assertTrue(any("`#[path]` names a file this rule may not see" in e for e in found), found)

    def test_a_root_with_a_session_of_its_own_is_refused(self):  # it would serve by calls that say nothing of the claim
        for name in self.cases(["BatchExecutor", "Executor", "RequestQueue", "PendingAdmission", "ItemStream"]):
            with self.subTest(name):
                self.plant(LIB, f"struct Planted;\nimpl coral_runtime_executor::{name} for Planted {{}}\n")
                self.only_new("serving-surface", f"`impl coral_runtime_executor::{name} for Planted`")

    def test_the_session_of_every_root_shows_no_more_than_its_one_parameter(self):  # it is generic in a counted number of places
        at = crate_path("coral-runtime-root-session", "src/lib.rs")
        for text, says in self.cases([
            ("pub struct Planted { pub x: u8, y: u8 }", "`Planted` has a public field, x"),
            ("pub trait Planted {}", "`pub trait Planted`"),
            ("pub enum Planted { A(u8) }", "`pub enum Planted`"),
            ("pub fn planted(w: Box<dyn Send>) {}", "written with `Box<dynSend>`"),
            ("pub fn planted(w: &std::task::Waker) {}", "written with `std::task::Waker`"),
            ("pub fn planted() -> Option<coral_runtime_serving::Guarded<u8>> { None }", "written with `coral_runtime_serving::Guarded<u8>`"),
            ("pub struct Planted<T> { t: T }", "`Planted` has a generic parameter"),
            ("impl core::ops::Deref for LmClosed { type Target = coral_runtime_serving::Closed; fn deref(&self) -> &coral_runtime_serving::Closed { &self.inner } }", "`impl core::ops::Deref for LmClosed`"),
            ("macro_rules! planted { () => {} }", "`macro_rules!`"),
        ]):
            with self.subTest(says):
                self.t.append(at, text + "\n")
                found = self.new_findings(("root-session-surface",))
                self.assertTrue(any(f"{at}:" in e and says in e for e in found), found)

    def test_what_the_count_holds_is_the_one_parameter(self):
        """`counts` says how many findings the session of the roots has, not which: here each is named, so none can take another's place."""
        rule, at = "config/lint-rules/root-session-surface.toml", crate_path("coral-runtime-root-session", "src/lib.rs")
        text = (WS / rule).read_text()
        self.t.write(rule, text[:text.index("[ast.rules.root-session-surface.counts]")])
        self.t.whole = True
        found = [e for e in self.new_findings(("root-session-surface",)) if f"{at}:" in e]
        said = sorted(e.split(": ", 2)[2] for e in found)
        picks = "<PasRootPicks>::"
        inner = f"LibraryOf<P>,{picks}Rule,{picks}Format,{picks}Target,{picks}Kernel,"
        written = ", which is neither data nor a type of this crate"
        self.assertEqual(said, sorted([
            f"`InnerServingSession` is written with `coral_runtime_serving::ServingSession<{inner}>`{written}", f"`InnerRunningSession` is written with `RunningSession<{inner}{picks}Cache,>`{written}",
            "`LmSession` has a generic parameter", "`LmRunningSession` has a generic parameter", *["an `impl` block with a generic parameter"] * 4,
            *[f"`open` is written with `P`{written}"] * 2, f"`running` is written with `P`{written}"]), found)
