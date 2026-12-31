"""Lint controls: class WireDataOnly (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "wire-data-only"
CRATE, NAME = "runtime/planted-wire", "coral-planted-wire"
OTHER, OTHER_NAME = "runtime/planted-ids", "coral-planted-ids"  # a second data crate, for the first to use
LIB = f"{CRATE}/src/lib.rs"
IDS = "#![forbid(unsafe_code)]\n//! Ids.\n\n/// An id.\n#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]\npub struct PlantedId(pub u64);\n"
GOOD = """#![forbid(unsafe_code)]
//! A request.
use std::collections::BTreeMap;

pub use coral_planted_ids::PlantedId;

/// A request.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct PlantedRow {
    /// Its words.
    pub words: Vec<u64>,
    /// Its parameters.
    pub named: BTreeMap<String, Option<Box<PlantedRow>>>,
}

/// Whoever serves it.
pub trait PlantedServe {
    /// Serves one.
    fn serve(&self, row: PlantedRow) -> Result<PlantedId, String>;
}

impl PlantedRow {
    /// How many words.
    pub fn count(&self) -> usize {
        self.words.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Echo;
    impl PlantedServe for Echo {
        fn serve(&self, row: PlantedRow) -> Result<PlantedId, String> {
            row.words.first().map(|w| PlantedId(*w)).ok_or_else(|| format!("{} words", row.count()))
        }
    }
}
"""
# What each case adds to the good crate's root, and what the finding names.
SOURCE = (
    ("impl Drop for PlantedRow { fn drop(&mut self) {} }", "`impl Drop` by hand"),
    ("struct Own; impl Clone for Own { fn clone(&self) -> Own { Own } }", "`impl Clone` by hand"),
    ("struct Own; impl PartialEq for Own { fn eq(&self, _: &Own) -> bool { true } }", "`impl PartialEq` by hand"),
    ("struct Own; impl std::cmp::Eq for Own {}", "`impl std::cmp::Eq` by hand"),
    ("struct Own; impl std::hash::Hash for Own { fn hash<H>(&self, _: &mut H) {} }", "`impl std::hash::Hash` by hand"),
    ("impl std::cmp::Ord for PlantedRow { fn cmp(&self, _: &PlantedRow) -> std::cmp::Ordering { loop {} } }", "`impl std::cmp::Ord` by hand"),
    ("impl std::fmt::Display for PlantedRow {}", "`impl std::fmt::Display` by hand"),
    ("impl From<PlantedId> for PlantedRow { fn from(_: PlantedId) -> PlantedRow { PlantedRow::default() } }", "`impl From` by hand"),
    ("impl PlantedRow { fn clone(&self) -> PlantedRow { PlantedRow::default() } }", "method `clone` would be called"),
    ("#[derive(Serialize)] struct Own;", "`derive(Serialize)` is not in `derives`"),
    ("struct Own { wake: std::task::Waker }", "type `std::task::Waker`"),
    ("struct Own(std::rc::Rc<u8>);", "type `std::rc::Rc`"),
    ("struct Own(std::io::Result<u8>);", "type `std::io::Result`"),  # its error may hold any boxed error
    ("enum Own { A(Box<dyn Send>) }", "is not data"),
    ("struct Own<T>(Vec<T>);", "type parameter `T`"),
    ("macro_rules! own { () => { impl Drop for PlantedRow { fn drop(&mut self) {} } } }", "`macro_rules!` where an item stands"),
    ("std::thread_local! { static OWN: u8 = 1; }", "`std::thread_local!` where an item stands"),
    ("fn own() { include!(\"own.rs\") }", "macro `include!`"),
    ("#[automatically_derived] struct Own;", "attribute `automatically_derived`"),
    ("pub use std::rc::Rc;", "`pub use` of `std::rc::Rc`"),
    ("use std::task::Waker as Own;", "`Waker as Own`"),
    ("unsafe fn own() {}", "`unsafe`"),
    ("union Own { a: u8 }", "an item a data crate does not hold"),
)
# A line of the good crate's manifest, its table, and what the finding names.
MANIFEST = (
    ('vstd.workspace = true', "dependencies", "[dependencies] `vstd`"),
    ('coral-runtime-execution = { path = "../../engine/engine" }', "dependencies", "[dependencies] `coral-runtime-execution`"),
    ('coral-tcb = { path = "../../../support/sha256", optional = true }', "dependencies", "[dependencies] `coral-tcb`"),
    ('ids = { package = "coral-runtime-execution", path = "../../engine/engine" }', "dependencies", "`ids` (package `coral-runtime-execution`)"),
    ('serde = "1"', "dependencies", "[dependencies] `serde`"),
    ('vstd.workspace = true', "dev-dependencies", "[dev-dependencies] `vstd`"),
    ('vstd.workspace = true', "build-dependencies", "[build-dependencies] `vstd`"),
    ('vstd.workspace = true', "target.'cfg(unix)'.dependencies", "[target.cfg(unix).dependencies] `vstd`"),
    ("verify = true", "package.metadata.verus", "`verify = true`"),
    ("proc-macro = true", "lib", "a procedural macro library"),
)


class WireDataOnly(Base):
    """config/lint-rules/wire-data-only.toml (kind data_only_crates): every crate that it names holds data and derives."""

    def crates(self, lib: str = GOOD) -> None:
        self.t.edit(f"config/lint-rules/{RULE}.toml", "\ncrates = [", f'\ncrates = ["{CRATE}", "{CRATE}/**", "{OTHER}", ')  # the rule names each crate of plain data, and so these two
        self.t.new_crate(OTHER, OTHER_NAME, files={"src/lib.rs": IDS})
        self.t.new_crate(CRATE, NAME, [OTHER], files={"src/lib.rs": lib})

    def test_a_good_crate_passes(self):
        # Must pass: data, a function, a trait and its impl in the crate's tests.
        self.crates()
        self.assertEqual(self.t.vla(rules=(RULE,)), [])

    def test_each_form_of_source_is_refused(self):
        for plant, needle in self.cases(SOURCE):
            with self.subTest(plant=plant):
                self.crates(GOOD + plant + "\n")
                self.only_vla(RULE, needle)

    def test_the_data_of_a_plan_is_judged_too(self):  # the crate as it is passes; one `Drop` by hand in it does not
        self.assertEqual(self.t.vla(rules=(RULE,)), [])
        self.t.append(crate_path("coral-plan-schema", "src/lib.rs"), "struct Own;\nimpl Drop for Own { fn drop(&mut self) {} }\n")
        self.only_vla(RULE, "`impl Drop` by hand")

    def test_each_edge_and_key_of_a_manifest_is_refused(self):
        for line, table, needle in self.cases(MANIFEST):
            with self.subTest(line=line, table=table):
                self.crates()
                self.t.dep_line(CRATE, line, table)
                self.only_vla(RULE, needle)

    def test_a_root_without_the_forbid_is_refused(self):
        self.crates(GOOD.replace("#![forbid(unsafe_code)]\n", ""))
        self.only_vla(RULE, "no `#![forbid(unsafe_code)]`")

    def test_a_build_script_is_refused(self):
        self.crates()
        self.t.write(f"{CRATE}/build.rs", "fn main() {}\n")
        self.only_vla(RULE, "a build script")

    def test_unsafe_in_a_test_is_refused(self):
        self.crates()
        self.t.write(f"{CRATE}/tests/it.rs", "#[test]\nfn it() { unsafe {} }\n")
        self.only_vla(RULE, f"{CRATE}/tests/it.rs:2: `unsafe`")

    def test_a_crate_that_members_leaves_out_is_refused(self):
        # One level deeper than the globs: cargo builds it all the same when a member names it by path.
        self.crates()
        self.t.write(f"{CRATE}/deep/Cargo.toml", '[package]\nname = "deep"\n')
        self.only_vla(RULE, f"{CRATE}/deep/Cargo.toml: a crate the workspace's `members` leave out")

    def test_a_crate_hidden_in_each_real_place_is_refused(self):  # by the rule as it stands, with no line added for the plant
        for name in ("coral-runtime-requests", "coral-frontend-traits", "coral-plan-schema"):
            with self.subTest(name):
                self.t.reset()
                self.t.write(crate_path(name, "deep/Cargo.toml"), '[package]\nname = "deep"\n')
                self.only_vla(RULE, f"{crate_path(name)}/deep/Cargo.toml: a crate the workspace's `members` leave out")

    def test_the_place_decides(self):
        # Must pass: the same impl in a crate elsewhere under std/ is none of this rule's business.
        self.t.new_crate("std/policy/planted", "coral-planted-policy",
                         files={"src/lib.rs": "pub struct PlantedRow;\nimpl Drop for PlantedRow { fn drop(&mut self) {} }\n"})
        self.assertEqual(self.t.vla(rules=(RULE,)), [])
