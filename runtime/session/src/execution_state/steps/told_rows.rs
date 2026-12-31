//! **What the library's own stores are told of a record before its steps are linked**
//! ([`asked_ahead`]). Where a step goes on from the one before it on an edge of its own, as a round
//! of a block does, a store is told of each request by the steps along that edge, and not by the
//! chain of its pages. The links say which step that is ([`lemma_asked_row`]), and once they are
//! made the step graph says the same (`proved::told_linked`). Under any other rule the batch goes
//! to the stores as it is.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::submit::{across_told, lemma_link_at, steps_added_below};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::{
        apart_rows::links_next,
        rows::{
            lemma_next_lines, lemma_next_parent, round_said, says_step_before,
            BatchedRequestNumbers,
        },
        writes::{in_turn, links_of},
    },
    names::{edges::session_edges, previous_steps::carries_chain},
};
use coral_runtime_execution::session::control::{
    apart_rows::BatchedRequestSlots, rows::InvocationPart, EngineHandle, OpList,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::rounds_apart;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::told::same_rows;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_input_edge, schema_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{
    batch_steps, first_token_index, lemma_batch_len, lemma_batch_steps, step_numbered,
    told::{lemma_told_ahead, lemma_untold, told_ahead, untold},
    BatchedRequest,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::all_keep;
use coral_runtime_session_tables::lineage::{Lineage, StepSchema, StepsToLink};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// **The batch `b` as the stores are told of it before the `links` are made**, in the lineage `a`.
pub(in crate::execution_state) closed spec fn asked_ahead(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Seq<BatchedRequest>,
) -> Seq<BatchedRequest> {
    match across_told(a, links, batch_steps(b, b.len() as int).len()) {
        None => b,
        Some(before) => Seq::new(
            b.len(),
            |i: int|
                if b[i].count == 1 {
                    told_ahead(
                        a.step_graph(),
                        session_edges(a.schema()).back,
                        before[first_token_index(b, i)],
                        b[i],
                    )
                } else {
                    untold(b[i])
                },
        ),
    }
}

/// Where a step goes on from the one before it on an edge of its own, each batched request runs one
/// step at most: several would all go back to one, and are no chain. And the plan, whose stores
/// have `keeps`, keeps one state a request: a request has one round to go on from.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn one_step_at_most(
    a: Lineage,
    b: Seq<BatchedRequest>,
    keeps: Seq<Option<u32>>,
) -> bool {
    !carries_chain(a.schema()) ==> all_keep(keeps, 1) && forall|i: int|
        0 <= i < b.len() ==> (#[trigger] b[i]).count <= 1
}

/// The links before number `i` add as many steps as lie between the end of the run and the first
/// step of number `i`.
proof fn lemma_added_below(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    i: int,
)
    requires
        links_next(d, parts, xs) && 0 <= i < parts.len(),
    ensures
        xs[i].steps.first == d.step_graph().steps.len() + steps_added_below(d, links_of(parts), i),
        steps_added_below(d, links_of(parts), i + 1) == steps_added_below(d, links_of(parts), i)
            + xs[i].steps.count,
    decreases i,
{
    reveal(links_next);
    assert(links_of(parts)[i] == parts[i].link);
    lemma_next_lines(d, parts[i].link, xs[i].steps.first as int, xs[i].steps);
    if i > 0 {
        lemma_added_below(d, parts, xs, i - 1);
        assert(xs[i].steps.first == xs[i - 1].steps.first + xs[i - 1].steps.count);
    }
}

/// **Row `i` as the store is told of it**: it runs the same step, and the one before it is the
/// round that the numbers of the row name, or none.
pub(in crate::execution_state) proof fn lemma_asked_row(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    b: Seq<BatchedRequest>,
    i: int,
)
    requires
        links_next(d, parts, xs) && b.len() == parts.len() && 0 <= i < b.len(),
        schema_ok(d.schema()) && !carries_chain(d.schema()),
        b[i].wf() && b[i].count == 1 && b[i].first == xs[i].steps.first && b[i].count
            == xs[i].steps.count,
        // The record's steps follow the run's, one after the other.
        batch_steps(b, b.len() as int)[first_token_index(b, i)] == StepId(
            (d.step_graph().steps.len() + first_token_index(b, i)) as nat,
        ),
    ensures
        ({
            let t = asked_ahead(d, links_of(parts), b)[i];
            &&& t.wf() && t.before() == step_numbered(round_said(xs[i].steps.step_before))
            &&& t.first == b[i].first && t.count == b[i].count && t.way == b[i].way
                && t.chain.last() == b[i].chain.last()
        }),
{
    let (n, links, t) = (b.len() as int, links_of(parts), first_token_index(b, i));
    lemma_batch_steps(b, n, i, 0);
    lemma_batch_len(b, n);
    lemma_added_below(d, parts, xs, i);
    assert(t == steps_added_below(d, links, i));
    lemma_link_at(d, links, i, t, links.len() as int);
    let k = d.schema().rule.across as int;
    let before = d.fact_of(links[i].parent(k)).step;
    assert(across_told(d, links, batch_steps(b, n).len())->0[t] == before);
    let said = xs[i].steps.step_before;
    assert(says_step_before(d, links[i], said)) by {
        reveal(links_next);
        assert(links[i] == parts[i].link);
        lemma_next_parent(d, parts[i].link, xs[i].steps);
    }
    // The rule has two edges, so the numbers say the link's parent on the one across.
    lemma_two_edges(d.schema());
    assert(before == step_numbered(round_said(said)));
    lemma_told_ahead(d.step_graph(), session_edges(d.schema()).back, before, b[i]);
}

/// **A record of the request slots `at` touches no store**: it leaves no state, or the rule goes on
/// from rounds and the request slots have no states at all.
pub(in crate::execution_state) open(in crate::execution_state) spec fn touches_no_store<
    O: OpList,
    R: StepRule<O>,
>(h: EngineHandle<O, R>, at: BatchedRequestSlots) -> bool {
    at.without_state || !carries_chain(h.steps().schema()) && h.pages().stores().units() is None
}

/// Entry `i` of the batch as the stores are told of it, where the rule goes on from rounds.
pub(in crate::execution_state) proof fn lemma_asked_at(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Seq<BatchedRequest>,
    i: int,
)
    requires
        !carries_chain(a.schema()) && 0 <= i < b.len(),
    ensures
        asked_ahead(a, links, b).len() == b.len(),
        asked_ahead(a, links, b)[i] == if b[i].count == 1 {
            told_ahead(
                a.step_graph(),
                session_edges(a.schema()).back,
                across_told(a, links, batch_steps(b, b.len() as int).len())->0[first_token_index(
                    b,
                    i,
                )],
                b[i],
            )
        } else {
            untold(b[i])
        },
{
}

/// The stores are told of the same rows, and of none if there is none.
pub(in crate::execution_state) proof fn lemma_asked_rows(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Seq<BatchedRequest>,
)
    ensures
        same_rows(asked_ahead(a, links, b), b),
        b.len() == 0 ==> asked_ahead(a, links, b) == b,
        carries_chain(a.schema()) ==> asked_ahead(a, links, b) == b,
{
    reveal(same_rows);
    if b.len() == 0 {
        assert(asked_ahead(a, links, b) =~= b);
    }
    assert forall|i: int| 0 <= i < b.len() implies (#[trigger] asked_ahead(a, links, b)[i]).first
        == b[i].first && asked_ahead(a, links, b)[i].count == b[i].count && asked_ahead(
        a,
        links,
        b,
    )[i].way == b[i].way by {
        if b[i].count != 1 {
            lemma_untold(a.step_graph(), session_edges(a.schema()).back, b[i]);
        }
    }
}

/// The two ways to say that the rule has an edge of its own for the step before.
pub(in crate::execution_state) proof fn lemma_two_edges(g: StepSchema)
    requires
        schema_ok(g),
    ensures
        rounds_apart(g) == !carries_chain(g),
{
    lemma_input_edge(g);
}

/// `!carries_chain`, computed.
pub(in crate::execution_state) fn follows_rounds<O: OpList, R: StepRule<O>>(
    h: &EngineHandle<O, R>,
) -> (b: bool)
    requires
        h.inv(),
    ensures
        b == !carries_chain(h.steps().schema()),
{
    let g = h.schema();
    proof {
        h.lemma_steps();
        h.steps().lemma_schema();
        lemma_two_edges(*g);
        lemma_input_edge(*g);
    }
    g.edges[g.rule.across].id != g.edges[g.input].id
}

} // verus!
