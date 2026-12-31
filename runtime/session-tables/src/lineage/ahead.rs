//! **What a link will do, read off the session before the link is made**: the stage of each new
//! step, that no other link changes it, and that the links of a record leave one step graph and one
//! request record, whatever names their tokens get. A record is checked before its batched requests
//! are linked, so its checks speak of all the states that the links may leave.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, dead_code, reason = "only proofs")
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
use vstd::prelude::*;

verus! {

/// `x` and `y` have the same steps, the same requests and one graph. Their live steps may have
/// other names.
// verus-lint: allow(no-new-open-spec): three equations, read by whoever compares two sessions after the same links
pub open spec fn same_history(x: Lineage, y: Lineage) -> bool {
    x.schema() == y.schema() && x.step_graph() == y.step_graph() && x.requests() == y.requests()
        && x.known_requests() == y.known_requests() && x.step_in_unit() == y.step_in_unit()
}

/// Every step that link `l` names is live in `x` and in `y`, with the same facts.
spec fn named_same(x: Lineage, y: Lineage, l: StepsToLink) -> bool {
    &&& forall|k: int|
        0 <= k < l.parents@.len() ==> x.fact(#[trigger] l.parent(k)) == y.fact(l.parent(k))
    &&& l.take matches LinkInputs::Input { root, .. } ==> x.fact(*root) == y.fact(*root)
    &&& l.take matches LinkInputs::Delivered { root, .. } ==> x.fact(*root) == y.fact(*root)
}

impl Lineage {
    /// **The stage of new step `j` of link `l`**, for a proof outside this module: `stage_after`
    /// and `after_last_input`, opened.
    pub proof fn lemma_stage_after(&self, l: StepsToLink, j: int)
        ensures
            self.stage_after(l, j) == ({
                let g = self.schema().rule;
                match l.take {
                    LinkInputs::Input { root, .. } => if g.input_first
                        && self.consumed_input_tokens(l, j) * self.width() == self.fact_of(
                        *root,
                    ).input.len() {
                        StageId(g.first_stage as nat)
                    } else {
                        StageId(g.input_stage as nat)
                    },
                    LinkInputs::Parent => if !g.input_first && j == 0 && self.after_last_input(l) {
                        StageId(g.first_stage as nat)
                    } else {
                        StageId(g.stage as nat)
                    },
                    LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => StageId(
                        g.stage as nat,
                    ),
                }
            }),
            self.after_last_input(l) == ({
                let f = self.fact_of(l.parent(self.schema().input as int));
                f.input_done && (f.step matches Some(p) && p.0 < self.step_graph().steps.len()
                    && self.step_graph().steps[p.0 as int].stage == StageId(
                    self.schema().rule.input_stage as nat,
                ))
            }),
    {
    }

    /// **The stages that link `l2` will give stay when another link `l` is made.**
    pub proof fn lemma_stage_kept(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        l2: StepsToLink,
    )
        requires
            old.inv(),
            new.linked(old, l, o),
            shape_ok(old.schema(), l2),
            old.live_ok(l2),
        ensures
            forall|j: int| #[trigger] new.stage_after(l2, j) == old.stage_after(l2, j),
    {
        old.lemma_fits(l2);
        Self::lemma_linked_grows(old, new, l, o);
        let t = l2.parent(old.input_parent_index(l2));
        old.lemma_live_parent(l2, old.input_parent_index(l2));
        Self::lemma_fact_kept(old, new, l, o, t);
        if let LinkInputs::Input { root, .. } = l2.take {
            Self::lemma_fact_kept(old, new, l, o, *root);
        }
        if let Some(p) = old.fact_of(t).step {
            old.lemma_step_in_run(t);
            assert(old.step_graph().steps[p.0 as int] == new.step_graph().steps.subrange(
                0,
                old.step_graph().steps.len() as int,
            )[p.0 as int]);
        }
    }

    /// The schema has an input edge, the one that `schema_links` names, and an input token has at
    /// least one byte.
    pub proof fn lemma_input_edge_at(&self)
        requires
            self.inv(),
        ensures
            input_edge(self.schema()) == Some(schema_links(self.schema()).input_edge),
            self.schema().input_form.width > 0,
    {
        reveal(schema_links);
        Lineage::lemma_schema_parts(self.schema());
    }

    /// The parents that new step `j` gets on the first `k` edges can be read off the facts of the
    /// named steps.
    proof fn lemma_parents_same(x: Lineage, y: Lineage, l: StepsToLink, j: int, k: nat)
        requires
            x.schema() == y.schema() && x.step_graph() == y.step_graph(),
            named_same(x, y, l),
            k <= l.parents@.len(),
        ensures
            x.parents_after(l, j, k) == y.parents_after(l, j, k),
        decreases k,
    {
        if k > 0 {
            Self::lemma_parents_same(x, y, l, j, (k - 1) as nat);
            assert(x.fact(l.parent(k - 1)) == y.fact(l.parent(k - 1)));
        }
    }

    /// One link leaves the same step graph and the same requests in two sessions of one history.
    proof fn lemma_after_same(x: Lineage, y: Lineage, l: StepsToLink)
        requires
            x.inv(),
            shape_ok(x.schema(), l),
            same_history(x, y),
            named_same(x, y, l),
        ensures
            x.step_graph_after(l) == y.step_graph_after(l),
            x.record_after(l) == y.record_after(l),
    {
        x.lemma_fits(l);
        let t = l.parent(x.input_parent_index(l));
        assert(x.fact(t) == y.fact(t));
        let n = new_steps(x.schema(), l);
        assert forall|j: int| 0 <= j < n implies #[trigger] x.step_graph_after(
            l,
        ).steps[x.step_graph().steps.len() + j] == y.step_graph_after(
            l,
        ).steps[x.step_graph().steps.len() + j] by {
            Self::lemma_parents_same(x, y, l, j, l.parents@.len());
            Self::lemma_linked_same(x, y, l, j);
            assert(x.stage_after(l, j) == y.stage_after(l, j));
        }
        assert forall|i: int| 0 <= i < x.step_graph_after(l).steps.len() implies x.step_graph_after(
            l,
        ).steps[i] == y.step_graph_after(l).steps[i] by {
            if i >= x.step_graph().steps.len() {
                let j = i - x.step_graph().steps.len();
                assert(x.step_graph_after(l).steps[x.step_graph().steps.len() + j]
                    == y.step_graph_after(l).steps[x.step_graph().steps.len() + j]);
            }
        }
        assert(x.step_graph_after(l).steps =~= y.step_graph_after(l).steps);
        assert(x.news(l) =~= y.news(l)) by {
            assert forall|j: int| 0 <= j < n implies x.new_line(l, j) == y.new_line(l, j) by {
                assert(x.consumed_token_bytes_after(l, j) == y.consumed_token_bytes_after(l, j));
            }
        }
    }
}

/// Two sessions that come from `a` by links know every step that a link over `a` names by the same
/// facts.
proof fn lemma_named_through(
    a: Lineage,
    links: Seq<StepsToLink>,
    x: (Seq<Lineage>, Ragged<StepHandle>),
    y: (Seq<Lineage>, Ragged<StepHandle>),
    n: int,
    l: StepsToLink,
)
    requires
        linked_each(x.0, links, x.1) && linked_each(y.0, links, y.1),
        x.0[0] == a && y.0[0] == a,
        a.live_ok(l),
        0 <= n <= links.len(),
    ensures
        named_same(x.0[n], y.0[n], l),
{
    hide(Lineage::inv);
    hide(Lineage::fact);
    assert forall|k: int| 0 <= k < l.parents@.len() implies x.0[n].fact(#[trigger] l.parent(k))
        == y.0[n].fact(l.parent(k)) by {
        a.lemma_live_parent(l, k);
        lemma_fact_through(x.0, links, x.1, 0, n, l.parent(k));
        lemma_fact_through(y.0, links, y.1, 0, n, l.parent(k));
    }
    if let LinkInputs::Input { root, .. } = l.take {
        lemma_fact_through(x.0, links, x.1, 0, n, *root);
        lemma_fact_through(y.0, links, y.1, 0, n, *root);
    }
    if let LinkInputs::Delivered { root, .. } = l.take {
        lemma_fact_through(x.0, links, x.1, 0, n, *root);
        lemma_fact_through(y.0, links, y.1, 0, n, *root);
    }
}

/// `lemma_turn_same` after the first `n` links.
proof fn lemma_same_through(
    a: Lineage,
    links: Seq<StepsToLink>,
    x: (Seq<Lineage>, Ragged<StepHandle>),
    y: (Seq<Lineage>, Ragged<StepHandle>),
    n: int,
)
    requires
        linked_each(x.0, links, x.1) && linked_each(y.0, links, y.1),
        x.0[0] == a && y.0[0] == a,
        forall|k: int|
            0 <= k < links.len() ==> shape_ok(a.schema(), #[trigger] links[k]) && a.live_ok(
                links[k],
            ),
        0 <= n <= links.len(),
    ensures
        same_history(x.0[n], y.0[n]),
        x.0[n].schema() == a.schema(),
    decreases n,
{
    hide(Lineage::inv);
    hide(Lineage::fact);
    hide(Lineage::step_graph_after);
    hide(Lineage::live_ok);
    if n > 0 {
        let m = n - 1;
        let l = links[m];
        lemma_same_through(a, links, x, y, m);
        let (p, q) = (x.0[m], y.0[m]);
        super::ends::lemma_link_made(x.0, links, x.1, m);
        super::ends::lemma_link_made(y.0, links, y.1, m);
        lemma_named_through(a, links, x, y, m, l);
        Lineage::lemma_after_same(p, q, l);
    }
}

/// The links after the `i`-th keep every step and every line.
pub proof fn lemma_grows_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    k: int,
)
    requires
        linked_each(ls, links, o),
        0 <= i <= k <= links.len(),
    ensures
        ls[i].step_graph().steps.is_prefix_of(ls[k].step_graph().steps),
        ls[i].requests().steps.is_prefix_of(ls[k].requests().steps),
    decreases k - i,
{
    hide(Lineage::linked);
    hide(Lineage::inv);
    hide(Lineage::step_graph);
    hide(Lineage::requests);
    if i < k {
        let m = k - 1;
        lemma_grows_through(ls, links, o, i, m);
        super::ends::lemma_link_made(ls, links, o, m);
        Lineage::lemma_linked_grows(ls[m], ls[k], links[m], o@[m]);
        Lineage::lemma_linked_lines(ls[m], ls[k], links[m], o@[m]);
        lemma_prefix_trans(
            ls[i].step_graph().steps,
            ls[m].step_graph().steps,
            ls[k].step_graph().steps,
        );
        lemma_prefix_trans(ls[i].requests().steps, ls[m].requests().steps, ls[k].requests().steps);
    }
}

/// **The links of a record leave one history**: two sessions that they may leave from the session
/// `a` have the same steps, each with the same parents and the same stage, and the same request
/// record. Only the names of the live steps may differ.
pub proof fn lemma_turn_same(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    b2: Lineage,
    o2: Ragged<StepHandle>,
)
    requires
        linked_in_turn(a, links, b, o),
        linked_in_turn(a, links, b2, o2),
        forall|k: int|
            0 <= k < links.len() ==> shape_ok(a.schema(), #[trigger] links[k]) && a.live_ok(
                links[k],
            ),
    ensures
        same_history(b, b2),
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    let ls2 = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b2, o2);
    assert(linked_each(ls, links, o) && linked_each(ls2, links, o2)) by {
        reveal(linked_each);
    }
    lemma_same_through(a, links, (ls, o), (ls2, o2), links.len() as int);
}

} // verus!
