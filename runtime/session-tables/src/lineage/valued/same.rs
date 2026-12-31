//! **Where the values stay as they were**: a link of input tokens adds no holder of a value, a
//! piece that is ready for its values stays ready while every held value stays held, and two
//! sessions of one history give a new step the same values.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::super::requests::*;
use super::*;
use vstd::prelude::*;

verus! {

/// An empty list says nothing of any unit.
pub(in crate::lineage) proof fn lemma_units_none()
    ensures
        steps_by_unit(Seq::empty()) == Map::<(nat, nat), StepId>::empty(),
{
}

impl Lineage {
    /// **The holder of a value is a step of the run whose line has the value.**
    pub(in crate::lineage) proof fn lemma_held_by(&self, k: nat, n: nat)
        ensures
            self.holder(k, n) matches Some(e) ==> step_holds_value(self.known_requests(), e, k, n),
    {
        lemma_holder(self.known_requests().steps, k, n);
    }

    /// **The steps of a link hold no value**: every value has the same holder after the link as
    /// before it.
    pub(in crate::lineage) proof fn lemma_linked_holders(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
    )
        requires
            new.linked(old, l, o),
        ensures
            forall|k: nat, n: nat| #[trigger] new.holder(k, n) == old.holder(k, n),
    {
        let (t, t2, news) = (old.known_requests(), new.known_requests(), old.news(l));
        lemma_push_all_lines(t, old.step_graph_after(l), input_edge(old.schema())->Some_0, news);
        assert(t.steps =~= t2.steps.subrange(0, t.steps.len() as int));
        assert forall|i: int| t.steps.len() <= i < t2.steps.len() implies (
        #[trigger] t2.steps[i]).value is None by {
            assert(t2.steps[t.steps.len() + (i - t.steps.len())].value == news[i
                - t.steps.len()].value);
        }
        assert forall|k: nat, n: nat| #[trigger] new.holder(k, n) == old.holder(k, n) by {
            lemma_holder_later(t.steps, t2.steps, k, n);
        }
    }

    /// **A piece of a prompt that is ready stays ready**: link `b` takes in the same input tokens
    /// in `new` as `a` does in `old`, and every value that a step held in `old` some step holds in
    /// `new`.
    pub(in crate::lineage) proof fn lemma_ready_kept(
        old: Lineage,
        new: Lineage,
        a: StepsToLink,
        b: StepsToLink,
    )
        requires
            old.values_ready(a) && new.schema() == old.schema(),
            b.take matches LinkInputs::Input { root, lo, hi } ==> (
            a.take matches LinkInputs::Input { root: r, lo: x, hi: y } && x == lo && y == hi
                && new.fact_of(*root).input == old.fact_of(*r).input),
            forall|k: nat, n: nat|
                old.holder(k, n) is Some ==> (#[trigger] new.holder(k, n)) is Some,
        ensures
            new.values_ready(b),
    {
        reveal(Lineage::values_ready);
        if let LinkInputs::Input { root, lo, hi } = b.take {
            let vs = old.schema().links();
            assert forall|j: int| #[trigger] new.key_new(b, j) == old.key_new(a, j) by {}
            if old.schema().values@.len() > 0 {
                assert forall|j: int, k: int|
                    0 <= j < hi - lo && 0 <= k < new.schema().values@.len() && #[trigger] number_of(
                        vs,
                        new.key_new(b, j)->0,
                        k,
                    ) is Some implies new.value_step_read_by_new(b, j, k) is Some by {
                    assert(number_of(vs, old.key_new(a, j)->0, k) is Some);
                    assert(old.value_step_read_by_new(a, j, k) is Some);
                }
                assert(new.key_new(b, 0) == old.key_new(a, 0));
                assert(new.group_steps_after_new(b, hi - lo - 1) == old.group_steps_after_new(
                    a,
                    hi - lo - 1,
                ));
            }
        }
    }

    /// Two kinds have two edges, so on one edge a new step reads a value of one kind only.
    proof fn lemma_one_read(&self, l: StepsToLink, j: int, a: int, b: int, e: EdgeId)
        requires
            value_edges_ok(self.schema()),
            self.reads_on(l, j, a, e) && self.reads_on(l, j, b, e),
        ensures
            a == b,
    {
        reveal(value_edges_ok);
        let g = self.schema();
        assert(g.links()[a] == g.values@[a].link() && g.links()[b] == g.values@[b].link());
        if a != b {
            assert(two_apart(g.values@[a], g.values@[b]) || two_apart(g.values@[b], g.values@[a]));
        }
    }

    /// **In two sessions of one history new step `j` of a link has the same parents and the same
    /// group**, if it has the same parents on the graph's own edges.
    pub(in crate::lineage) proof fn lemma_linked_same(
        x: Lineage,
        y: Lineage,
        l: StepsToLink,
        j: int,
    )
        requires
            x.schema() == y.schema() && x.known_requests() == y.known_requests() && value_edges_ok(
                x.schema(),
            ),
            l.take matches LinkInputs::Input { root, .. } ==> x.fact(*root) == y.fact(*root),
            x.parents_after(l, j, l.parents@.len()) == y.parents_after(l, j, l.parents@.len()),
        ensures
            x.linked_parents(l, j) == y.linked_parents(l, j) && x.group_steps_after_new(l, j)
                == y.group_steps_after_new(l, j),
    {
        assert(x.key_new(l, j) == y.key_new(l, j));
        assert forall|k: int| #[trigger]
            x.value_step_read_by_new(l, j, k) == y.value_step_read_by_new(l, j, k) by {}
        assert forall|k: int, e: EdgeId| #[trigger]
            x.reads_on(l, j, k, e) == y.reads_on(l, j, k, e) by {
            assert(x.value_step_read_by_new(l, j, k) == y.value_step_read_by_new(l, j, k));
        }
        let (a, b) = (x.linked_parents(l, j), y.linked_parents(l, j));
        assert forall|e: EdgeId| #[trigger]
            a.contains_key(e) == b.contains_key(e) && (a.contains_key(e) ==> a[e] == b[e]) by {
            if is_value_kind_edge(x.schema(), e) {
                if exists|k: int| #[trigger] x.reads_on(l, j, k, e) {
                    let k = choose|k: int| #[trigger] x.reads_on(l, j, k, e);
                    assert(y.reads_on(l, j, k, e));
                    let k2 = choose|k: int| #[trigger] y.reads_on(l, j, k, e);
                    assert(x.reads_on(l, j, k2, e));
                    x.lemma_one_read(l, j, k, k2, e);
                    assert(x.value_step_read_by_new(l, j, k) == y.value_step_read_by_new(l, j, k));
                }
                if exists|k: int| #[trigger] y.reads_on(l, j, k, e) {
                    let k = choose|k: int| #[trigger] y.reads_on(l, j, k, e);
                    assert(x.reads_on(l, j, k, e));
                }
            }
        }
        assert(a =~= b);
    }
}

} // verus!
