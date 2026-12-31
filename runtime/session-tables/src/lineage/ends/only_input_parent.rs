//! **A step that takes in a token has one step before it**, whichever edges lead there: on each
//! edge of the graph its parent is the one on the input edge, or it has none.
//!
//! A link that takes in tokens names its request's root on every edge but the input edge. Where
//! only the GPU has the token, it names the step of the input edge on the feed edge too
//! (`other_parent_ok`). This is said of steps that were just linked, so it does not matter what a
//! token that the host reads later does to the feed edge.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;

verus! {

/// Step `s` has on each edge of `g` the parent that it has on the input edge `e`, or none.
#[verifier::opaque]
pub open spec fn only_input_parent(d: StepGraph, g: StepSchema, e: EdgeId, s: StepId) -> bool {
    forall|k: int|
        0 <= k < g.edges@.len() ==> (#[trigger] parent(d, s, edge(g, k)) is Some ==> parent(
            d,
            s,
            edge(g, k),
        ) == parent(d, s, e))
}

/// A list of known parents has one entry for each edge.
pub proof fn lemma_parents_len(d: StepGraph, g: StepSchema, s: StepId, ps: Seq<Option<usize>>)
    requires
        parents_known(d, g, s, ps),
    ensures
        ps.len() == g.edges@.len(),
{
}

/// Step `j` of one link has one step before it, right after the link.
proof fn lemma_link_one_before(a: Lineage, l: StepsToLink, j: int)
    requires
        a.inv() && a.live_ok(l) && shape_ok(a.schema(), l) && a.inputs_continue_request(l)
            && a.parents_ok(l),
        feeds_input_tokens(l),
        0 <= j < new_steps(a.schema(), l),
    ensures
        only_input_parent(
            a.step_graph_after(l),
            a.schema(),
            schema_links(a.schema()).input_edge,
            StepId((a.step_graph().steps.len() + j) as nat),
        ),
{
    let (g, s, ip) = (
        a.schema(),
        StepId((a.step_graph().steps.len() + j) as nat),
        a.input_parent_index(l),
    );
    reveal(schema_links);
    Lineage::lemma_schema_parts(g);
    Lineage::lemma_shape(g, l);
    a.lemma_new_parent_at(l, j, ip);
    // A link of several steps chains on the input edge.
    assert(j > 0 ==> g.edges@[g.input as int].chains);
    assert forall|k: int|
        0 <= k < g.edges@.len() && (#[trigger] parent(
            a.step_graph_after(l),
            s,
            edge(g, k),
        )) is Some implies parent(a.step_graph_after(l), s, edge(g, k)) == parent(
        a.step_graph_after(l),
        s,
        edge(g, g.input as int),
    ) by {
        a.lemma_new_parent_at(l, j, k);
        if k != ip {
            assert(a.other_parent_ok(l, l.parent(k), k));
        }
    }
    reveal(only_input_parent);
}

/// What `linked_at` says of the run's graph: the session before link `i` is right, and the link
/// appended its steps.
proof fn lemma_step_graph_made(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
)
    requires
        linked_at(ls, links, o, i),
    ensures
        ls[i].inv() && ls[i].schema().input < ls[i].schema().edges@.len() && ls[i + 1].step_graph()
            == ls[i].step_graph_after(links[i]),
{
    reveal(linked_at);
    ls[i].lemma_schema();
}

/// `only_input_parent` stays true of a step that is the same in another step graph.
proof fn lemma_one_before_kept(d: StepGraph, d2: StepGraph, g: StepSchema, e: EdgeId, s: StepId)
    requires
        only_input_parent(d, g, e, s),
        s.0 < d.steps.len() && s.0 < d2.steps.len() && d2.steps[s.0 as int] == d.steps[s.0 as int],
    ensures
        only_input_parent(d2, g, e, s),
{
    reveal(only_input_parent);
    assert forall|x: EdgeId| #[trigger] parent(d2, s, x) == parent(d, s, x) by {}
}

/// `only_input_parent` holds of each step that the links `links` added and that took in a token
/// which the engine fed.
pub proof fn lemma_one_before(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    s: StepId,
)
    requires
        linked_in_turn(a, links, b, o),
        forall|k: int| 0 <= k < links.len() ==> may_link(a, #[trigger] links[k]),
        a.step_graph().steps.len() <= s.0 < b.step_graph().steps.len(),
        line(b.requests().steps, s).fed,
    ensures
        only_input_parent(b.step_graph(), a.schema(), schema_links(a.schema()).input_edge, s),
{
    hide(Lineage::inv);
    hide(Lineage::inputs_continue_request);
    hide(Lineage::parents_ok);
    let ls = lemma_states(a, links, b, o);
    let n = links.len() as int;
    let i = lemma_link_of(ls, n, s);
    let (l, c) = (links[i], ls[i]);
    assert(may_link(a, l));
    assert(linked_at(ls, links, o, i));
    lemma_schema_through(ls, links, o, i);
    lemma_live_through(ls, links, o, i, l);
    lemma_fed_line(ls, links, o, i, s);
    lemma_step_through(ls, links, o, i + 1, n, s);
    lemma_step_graph_made(ls, links, o, i);
    lemma_rows_kept(a, c, l);
    let j = s.0 - c.step_graph().steps.len();
    assert(s == StepId((c.step_graph().steps.len() + j) as nat));
    lemma_link_one_before(c, l, j);
    lemma_one_before_kept(
        ls[i + 1].step_graph(),
        b.step_graph(),
        a.schema(),
        schema_links(a.schema()).input_edge,
        s,
    );
}

/// A link that feeds tokens and that session `a` accepts, session `b` accepts too, when both have
/// one graph and one set of facts of the steps that the link names.
proof fn lemma_rows_kept(a: Lineage, b: Lineage, l: StepsToLink)
    requires
        feeds_input_tokens(l),
        a.inputs_continue_request(l) && a.parents_ok(l) && shape_ok(a.schema(), l),
        a.schema() == b.schema() && a.schema().input < a.schema().edges@.len(),
        forall|k: int|
            0 <= k < l.parents@.len() ==> b.fact_of(#[trigger] l.parent(k)) == a.fact_of(
                l.parent(k),
            ),
        l.take matches LinkInputs::Delivered { root, .. } ==> b.fact_of(*root) == a.fact_of(*root),
    ensures
        b.inputs_continue_request(l) && b.parents_ok(l),
{
    Lineage::lemma_shape(a.schema(), l);
    let ip = a.input_parent_index(l);
    assert(b.fact_of(l.parent(ip)) == a.fact_of(l.parent(ip)));
    assert(b.after_input(l)) by {
        assert(b.fact_of(l.parent(0)) == a.fact_of(l.parent(0)));
        let k = choose|k: int|
            0 <= k < l.parents@.len() && a.fact_of(#[trigger] l.parent(k)).input_done;
        assert(b.fact_of(l.parent(k)).input_done);
    }
    assert forall|k: int| 0 <= k < l.parents@.len() && k != ip implies b.other_parent_ok(
        l,
        #[trigger] l.parent(k),
        k,
    ) by {
        assert(a.other_parent_ok(l, l.parent(k), k));
    }
}

} // verus!
