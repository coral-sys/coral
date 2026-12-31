//! **A step's token may come after its link was looked up.** What the lineage asks of a fed link is
//! where it stands, that it goes on from a request's own steps, and how many tokens it brings.
//! Which tokens they are is for the step rule to judge ([`Lineage::inputs_continue_request`]). So a
//! link can be looked up with other tokens in place of those that no device has given yet, and go
//! out with the right ones: same numbers, same cells. A piece of a prompt that goes in the same
//! record is the same piece.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

/// **`b` stands where `a` stands**, by value: it goes on from the same steps and marks the same new
/// ones. A fed link brings as many token IDs, all known to the host. They may be other token IDs,
/// but none is a place of a value (`plain_token_ids`, over the session's schema `g`). A piece of a
/// prompt is the same piece, and its root is named by its place: two tokens of one place may differ
/// in the session's number, which no fact reads (`Lineage::lemma_same_place`).
#[verifier::opaque]
pub open spec fn same_place(g: StepSchema, a: StepsToLink, b: StepsToLink) -> bool {
    &&& b.parents@.len() == a.parents@.len() && b.marks@ == a.marks@
    &&& forall|k: int|
        0 <= k < a.parents@.len() ==> (#[trigger] b.parents@[k]).0 == a.parents@[k].0
            && b.parents@[k].1@.len() == 1 && b.parent(k) == a.parent(k)
    &&& match (a.take, b.take) {
        (
            LinkInputs::Fed { token_count: rows, token_id: FedToken::Known(w) },
            LinkInputs::Fed { token_count: n, token_id: FedToken::Known(v) },
        ) => n == rows && v@.len() == w@.len() && plain_token_ids(g, v@),
        (
            LinkInputs::Input { root, lo, hi },
            LinkInputs::Input { root: r, lo: l, hi: h },
        ) => r.place() == root.place() && l == lo && h == hi,
        (
            LinkInputs::Delivered { root, lo, hi },
            LinkInputs::Delivered { root: r, lo: l, hi: h },
        ) => r.place() == root.place() && l == lo && h == hi,
        (LinkInputs::Parent, LinkInputs::Parent) => true,
        _ => false,
    }
}

impl Lineage {
    /// The two links follow the same steps, on every edge of the graph.
    proof fn lemma_late_parents(&self, a: StepsToLink, b: StepsToLink)
        requires
            schema_ok(self.schema()) && shape_ok(self.schema(), a) && same_place(
                self.schema(),
                a,
                b,
            ),
        ensures
            forall|k: int| 0 <= k < a.parents@.len() ==> #[trigger] b.parent(k) == a.parent(k),
            b.parents@.len() == a.parents@.len() && a.parents@.len() == self.schema().edges@.len()
                && new_steps(self.schema(), b) == new_steps(self.schema(), a),
            b.parent(self.input_parent_index(b)) == a.parent(self.input_parent_index(a)),
    {
        reveal(same_place);
        assert forall|k: int| 0 <= k < a.parents@.len() implies #[trigger] b.parent(k) == a.parent(
            k,
        ) by {
            assert(b.parents@[k].0 == a.parents@[k].0);
        }
    }

    /// The two pieces of a prompt, or of what was delivered to a client, are of one root.
    proof fn lemma_late_root(&self, a: StepsToLink, b: StepsToLink)
        requires
            same_place(self.schema(), a, b),
        ensures
            (a.take, b.take) matches (
                LinkInputs::Input { root, .. },
                LinkInputs::Input { root: r, .. },
            ) ==> self.fact(*r) == self.fact(*root),
            (a.take, b.take) matches (
                LinkInputs::Delivered { root, .. },
                LinkInputs::Delivered { root: r, .. },
            ) ==> self.fact(*r) == self.fact(*root),
    {
        reveal(same_place);
        if let (LinkInputs::Input { root, .. }, LinkInputs::Input { root: r, .. }) = (
            a.take,
            b.take,
        ) {
            self.lemma_same_place(*r, *root);
        }
        if let (LinkInputs::Delivered { root, .. }, LinkInputs::Delivered { root: r, .. }) = (
            a.take,
            b.take,
        ) {
            self.lemma_same_place(*r, *root);
        }
    }

    /// A link that follows its request's input does so with other tokens too.
    proof fn lemma_late_after(&self, a: StepsToLink, b: StepsToLink)
        requires
            b.parents@.len() == a.parents@.len() && self.after_input(a),
            forall|k: int| 0 <= k < a.parents@.len() ==> #[trigger] b.parent(k) == a.parent(k),
        ensures
            self.after_input(b),
    {
        assert(b.parent(0) == a.parent(0));
        let k = choose|k: int|
            0 <= k < a.parents@.len() && self.fact_of(#[trigger] a.parent(k)).input_done;
        assert(self.fact_of(b.parent(k)).input_done);
        assert forall|k: int| 0 <= k < b.parents@.len() implies self.fact_of(
            #[trigger] b.parent(k),
        ).req == self.fact_of(b.parent(0)).req by {
            assert(self.fact_of(a.parent(k)).req == self.fact_of(a.parent(0)).req);
        }
        assert forall|k: int|
            0 <= k < b.parents@.len() && (#[trigger] self.fact_of(
                b.parent(k),
            )).step is Some implies self.fact_of(b.parent(k)).input_done by {
            assert(self.fact_of(a.parent(k)).step is Some);
        }
    }

    /// The two links work for the same request, and each new step is at the same stage in both.
    proof fn lemma_late_stages(&self, a: StepsToLink, b: StepsToLink)
        requires
            schema_ok(self.schema()) && shape_ok(self.schema(), a) && same_place(
                self.schema(),
                a,
                b,
            ),
        ensures
            self.taker(b) == self.taker(a) && self.completed_input_request(b)
                == self.completed_input_request(a) && self.may_end_at_first_output(b)
                == self.may_end_at_first_output(a),
            forall|j: int| #[trigger] self.stage_after(b, j) == self.stage_after(a, j),
            b.parent(self.schema().rule.across as int) == a.parent(
                self.schema().rule.across as int,
            ),
    {
        self.lemma_late_parents(a, b);
        self.lemma_late_root(a, b);
        reveal(same_place);
        let g = self.schema();
        assert(b.parent(g.input as int) == a.parent(g.input as int) && b.parent(
            g.rule.across as int,
        ) == a.parent(g.rule.across as int) && b.parent(g.rule.within as int) == a.parent(
            g.rule.within as int,
        ));
    }

    /// `b` has the shape of a link, as `a` has.
    proof fn lemma_late_shape(&self, a: StepsToLink, b: StepsToLink)
        requires
            schema_ok(self.schema()) && shape_ok(self.schema(), a) && same_place(
                self.schema(),
                a,
                b,
            ),
        ensures
            shape_ok(self.schema(), b),
    {
        self.lemma_late_parents(a, b);
        reveal(same_place);
        let g = self.schema();
        assert forall|k: int| 0 <= k < b.parents@.len() implies (#[trigger] b.parents@[k]).1@.len()
            == 1 && b.parents@[k].0 == g.edges@[k].id by {
            assert(a.parents@[k].0 == g.edges@[k].id);
        }
    }

    /// Every step that `b` names is live.
    proof fn lemma_late_live(&self, a: StepsToLink, b: StepsToLink)
        requires
            schema_ok(self.schema()) && shape_ok(self.schema(), a) && same_place(
                self.schema(),
                a,
                b,
            ) && self.live_ok(a),
        ensures
            self.live_ok(b),
    {
        self.lemma_late_parents(a, b);
        self.lemma_late_root(a, b);
        reveal(same_place);
        assert forall|k: int| 0 <= k < b.parents@.len() implies self.fact(
            #[trigger] b.parent(k),
        ) is Some by {
            assert(self.fact(a.parent(k)) is Some);
        }
    }

    /// `b` goes on with its request's input, as `a` does.
    proof fn lemma_late_inputs(&self, a: StepsToLink, b: StepsToLink)
        requires
            self.inv() && schema_ok(self.schema()) && shape_ok(self.schema(), a) && same_place(
                self.schema(),
                a,
                b,
            ) && self.live_ok(a) && self.inputs_continue_request(a) && self.parents_ok(a),
        ensures
            self.inputs_continue_request(b),
    {
        hide(Lineage::inv);
        self.lemma_late_parents(a, b);
        self.lemma_late_root(a, b);
        self.lemma_late_stages(a, b);
        reveal(same_place);
        if let LinkInputs::Input { root, lo, hi } = a.take {
            assert forall|k: int| 0 <= k < b.parents@.len() implies began_with(
                self.fact_of(*root).input,
                lo * self.width(),
                self.fact_of(#[trigger] b.parent(k)),
            ) by {
                assert(began_with(
                    self.fact_of(*root).input,
                    lo * self.width(),
                    self.fact_of(a.parent(k)),
                ));
            }
            // It reads the same values.
            self.lemma_reads_late(a, b);
            assert(self.values_ready(b)) by {
                reveal(Lineage::values_ready);
                assert forall|j: int| #[trigger] self.key_new(b, j) == self.key_new(a, j) by {}
            }
        } else {
            self.lemma_late_after(a, b);
        }
    }

    /// The parents of `b` are where the edges ask, as those of `a` are.
    proof fn lemma_late_parents_ok(&self, a: StepsToLink, b: StepsToLink)
        requires
            schema_ok(self.schema()) && shape_ok(self.schema(), a) && same_place(
                self.schema(),
                a,
                b,
            ) && self.parents_ok(a),
        ensures
            self.parents_ok(b),
    {
        self.lemma_late_parents(a, b);
        self.lemma_late_root(a, b);
        self.lemma_late_stages(a, b);
        reveal(same_place);
        if a.take is Parent {
            self.lemma_late_beside(a, b);
        } else {
            assert forall|k: int|
                0 <= k < b.parents@.len() && k != self.input_parent_index(
                    b,
                ) implies self.other_parent_ok(b, #[trigger] b.parent(k), k) by {
                assert(self.other_parent_ok(a, a.parent(k), k));
            }
        }
    }

    /// **What holds of a link holds of it with other tokens**: it may be made, and its steps are
    /// the same ones.
    pub proof fn lemma_late_token(&self, a: StepsToLink, b: StepsToLink)
        requires
            self.inv(),
            shape_ok(self.schema(), a) && self.live_ok(a) && self.inputs_continue_request(a)
                && self.parents_ok(a),
            same_place(self.schema(), a, b),
        ensures
            shape_ok(self.schema(), b) && self.live_ok(b) && self.inputs_continue_request(b)
                && self.parents_ok(b),
            b.parent(self.input_parent_index(b)) == a.parent(self.input_parent_index(a))
                && self.taker(b) == self.taker(a) && new_steps(self.schema(), b) == new_steps(
                self.schema(),
                a,
            ),
            self.completed_input_request(b) == self.completed_input_request(a)
                && self.may_end_at_first_output(b) == self.may_end_at_first_output(a),
            self.output_steps_of(b) == self.output_steps_of(a),
            forall|j: int| #[trigger] self.stage_after(b, j) == self.stage_after(a, j),
            b.parent(self.schema().rule.across as int) == a.parent(
                self.schema().rule.across as int,
            ),
    {
        hide(Lineage::inv);
        hide(shape_ok);
        hide(Lineage::live_ok);
        hide(Lineage::inputs_continue_request);
        hide(Lineage::parents_ok);
        self.lemma_schema();
        self.lemma_late_parents(a, b);
        self.lemma_late_root(a, b);
        self.lemma_late_stages(a, b);
        reveal(same_place);
        self.lemma_late_shape(a, b);
        self.lemma_late_live(a, b);
        self.lemma_late_inputs(a, b);
        self.lemma_late_parents_ok(a, b);
    }

    /// A step that goes on without a token stands beside its predecessor in both links alike.
    proof fn lemma_late_beside(&self, a: StepsToLink, b: StepsToLink)
        requires
            schema_ok(self.schema()) && shape_ok(self.schema(), a) && same_place(
                self.schema(),
                a,
                b,
            ) && a.take is Parent && self.parents_ok(a),
        ensures
            self.parents_ok(b),
    {
        self.lemma_late_parents(a, b);
        reveal(same_place);
        reveal(Lineage::feed_at_root);
        let g = self.schema();
        assert(b.parent(g.input as int) == a.parent(g.input as int) && b.parent(
            g.rule.across as int,
        ) == a.parent(g.rule.across as int) && b.parent(g.rule.within as int) == a.parent(
            g.rule.within as int,
        ) && b.parent(g.chain as int) == a.parent(g.chain as int));
        assert(self.feed_at_root(b)) by {
            if let Some(f) = g.rule.feed {
                assert(b.parent(f.at as int) == a.parent(f.at as int));
            }
        }
        assert forall|k: int| 0 <= k < b.parents@.len() && #[trigger] kept_edge(g, k) implies (
        self.fact_of(b.parent(g.chain as int)).step matches Some(p) ==> self.fact_of(
            b.parent(k),
        ).step == parent(self.step_graph(), p, edge(g, k))) by {
            assert(b.parent(k) == a.parent(k));
        }
    }

    /// Control: a link that brings one more token is another one. It adds one more step, so what
    /// was looked up for the first does not hold for it.
    proof fn control_more_tokens(&self, a: StepsToLink, b: StepsToLink)
        requires
            a.take matches LinkInputs::Fed { token_count: rows, .. }
                && b.take matches LinkInputs::Fed { token_count: n, .. } && n == rows + 1,
        ensures
            !same_place(self.schema(), a, b),
    {
        reveal(same_place);
    }

    /// Control: a token that comes late and is a place of a value is refused: it would be linked as
    /// a fed token, and no fed token may be a place of a value.
    proof fn control_place_token(&self, a: StepsToLink, b: StepsToLink)
        requires
            b.take matches LinkInputs::Fed { token_id: FedToken::Known(v), .. } && !plain_token_ids(
                self.schema(),
                v@,
            ),
        ensures
            !same_place(self.schema(), a, b),
    {
        reveal(same_place);
    }

    /// Control: a piece of a prompt that ends one token later is another piece, and it may be the
    /// one that takes in the last token.
    proof fn control_later_piece(&self, a: StepsToLink, b: StepsToLink)
        requires
            a.take matches LinkInputs::Input { hi, .. } && b.take matches LinkInputs::Input {
                hi: h,
                ..
            } && h == hi + 1,
        ensures
            !same_place(self.schema(), a, b),
    {
        reveal(same_place);
    }
}

} // verus!
