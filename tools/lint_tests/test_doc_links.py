"""Lint controls: class DocLinks (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "doc-links"
# The controls write their own module into a verified crate, declared by its root, so no edit of a real doc moves a
# site. rustdoc renders what Verus keeps; a link to an erased (spec, proof), private or missing item breaks it.
ROOT = crate_path("coral-collections", "src/lib.rs")
HOME = crate_path("coral-collections", "src/planted_docs.rs")
CODE = """
verus! {
/// A plain function.
pub fn planted_plain() {}

fn planted_private() {}

pub closed spec fn planted_spec() -> bool { true }

pub proof fn lemma_planted(n: nat)
    requires n > 0,
    ensures n >= 1,
{
}
}
"""


class DocLinks(Base):
    def plant(self, item: str, head: str = "//! Planted.\n") -> None:
        self.t.append(ROOT, "\npub mod planted_docs;\n")
        self.t.write(HOME, head + "use vstd::prelude::*;\n" + CODE + item)

    def test_a_link_to_a_spec_fn_is_refused(self):
        # Negative control: a link that rustdoc refuses (Verus erases spec fns).
        self.plant("/// Mirrors [`planted_spec`].\npub fn planted_mirror() {}\n")
        self.only_new(RULE, "planted_spec")

    def test_a_link_to_a_proof_fn_is_refused(self):
        self.plant("/// Proved by [`lemma_planted`].\npub fn planted_proved() {}\n")
        self.only_new(RULE, "lemma_planted")

    def test_a_local_link_to_a_name_the_code_never_mentions_is_refused(self):
        # Negative control: a link left behind by a rename (the old name is gone from the code).
        self.plant("/// See [`crate::planted_docs::planted_gone`].\npub fn planted_after_rename() {}\n")
        self.only_new(RULE, "planted_gone")

    def test_a_module_doc_link_to_a_spec_fn_is_refused(self):
        # Negative control: a module-doc link to a spec fn.
        self.plant("", head="//! [`planted_spec`]: the planted condition.\n")
        self.only_new(RULE, "planted_spec")

    def test_a_public_doc_link_to_a_private_item_is_refused(self):
        # Negative control: a pub fn's doc linking a private fn of its module (private_intra_doc_links).
        self.plant("/// Calls [`planted_private`].\npub fn planted_caller() {}\n")
        self.only_new(RULE, "planted_private")

    def test_a_doc_in_a_private_module_that_a_pub_use_shows_is_refused_too(self):
        # Negative control: rustdoc renders it with the item. On 29 December the rule passed three such links, and rustdoc refused them minutes later.
        self.t.append(ROOT, "\nmod planted_docs;\npub use planted_docs::planted_shown;\n")
        self.t.write(HOME, "//! Planted.\nuse vstd::prelude::*;\n" + CODE + "/// Calls [`planted_private`].\npub fn planted_shown() {}\n\n/// Calls [`planted_private`].\npub fn planted_not_shown() {}\n")
        self.only_new(RULE, "planted_private")

    def test_a_field_doc_link_to_a_name_no_plain_item_has_is_refused(self):
        # Negative control: a public field's doc.
        self.plant("/// Planted.\npub struct PlantedRow {\n    /// The bytes [`planted_table`] names.\n    pub n: u64,\n}\n")
        self.only_new(RULE, "planted_table")

    def test_an_enum_variant_doc_link_to_a_spec_fn_is_refused(self):
        self.plant("/// Planted.\npub enum PlantedErr {\n    /// [`planted_spec`] is false.\n    Refused,\n}\n")
        self.only_new(RULE, "planted_spec")

    def test_a_link_to_an_item_under_a_feature_cargo_doc_leaves_off_is_refused(self):
        # Negative control: a link to a fn only a non-default feature compiles.
        self.t.dep_line(crate_path("coral-collections"), "planted-dev = []", section="features")
        self.plant('/// Planted.\n#[cfg(feature = "planted-dev")]\npub fn planted_dev_only() {}\n\n'
                   "/// Beside [`planted_dev_only`].\npub fn planted_beside() {}\n")
        self.only_new(RULE, "planted_dev_only")

    def test_a_lemmas_own_doc_link_to_a_spec_fn_passes(self):
        # Erased with the lemma, never rendered, so not judged.
        self.plant("verus! {\n/// States [`planted_spec`].\npub proof fn lemma_planted_link(n: nat) requires n > 0, ensures n >= 1, {}\n}\n")
        self.no_new()

    def test_a_link_to_a_plain_item_and_a_code_span_pass(self):
        self.plant("/// Calls [`planted_plain`]; mirrors `planted_spec`.\npub fn planted_ok() {}\n")
        self.no_new()
