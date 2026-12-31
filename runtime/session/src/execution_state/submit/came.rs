//! **The batch of a record is still right when its tokens come.** A record may be made ready before
//! a device gave the tokens that its batched requests feed. They then have zeros in their place.
//! Neither what a batched request ends in ([`stages_match_link`]) nor the batch ([`batch_as`])
//! reads a token, so both are those of the batched requests with the right tokens, at the same
//! places.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::{kind_matches_links, rows_ahead, steps_added_below};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
#[cfg(verus_keep_ghost)]
use super::parts::stages_match_link;
use super::parts::BatchedRequestEnds;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::apart_rows::{lemma_link_next, links_next};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{
    lemma_link_with_tokens, link_ready, next_are, next_chain,
};
use coral_runtime_execution::session::control::rows::{
    InvocationPart, BatchedRequestNumbers, BatchedRequestSteps,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::links_of;
use coral_runtime_execution::session::control::{Lineage, StepsToLink};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::gives_as;
use coral_runtime_table_checks::batch::{Batch, OutputSteps};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::same_place;
use coral_spec::serving::links::LinksV;
use vstd::prelude::*;

verus! {

/// Which steps of a batched request give an output depends only on its place.
proof fn lemma_gives_came(d: Lineage, a: StepsToLink, b: StepsToLink, g: OutputSteps)
    requires
        d.inv() && link_ready(d, a) && same_place(d.schema(), a, b),
        gives_as(d, a, g),
    ensures
        gives_as(d, b, g),
{
    d.lemma_late_token(a, b);
    reveal(same_place);
}

/// **What a batched request ends in is the same when its tokens come.**
pub(in crate::execution_state) proof fn lemma_ends_came(
    d: Lineage,
    a: StepsToLink,
    b: StepsToLink,
    links: LinksV,
    e: BatchedRequestEnds,
)
    requires
        d.inv() && link_ready(d, a) && same_place(d.schema(), a, b),
        stages_match_link(d, a, links, e),
    ensures
        stages_match_link(d, b, links, e),
{
    reveal(stages_match_link);
    d.lemma_late_token(a, b);
    lemma_gives_came(d, a, b, e.gives);
}

/// The two lists of links stand at the same places.
spec fn places_same(d: Lineage, a: Seq<StepsToLink>, b: Seq<StepsToLink>) -> bool {
    a.len() == b.len() && forall|i: int|
        0 <= i < a.len() ==> link_ready(d, #[trigger] a[i]) && same_place(d.schema(), a[i], b[i])
}

/// The first `i` links add as many steps with their tokens as without.
proof fn lemma_steps_added_came(d: Lineage, a: Seq<StepsToLink>, b: Seq<StepsToLink>, i: int)
    requires
        d.inv() && places_same(d, a, b) && i <= a.len(),
    ensures
        steps_added_below(d, b, i) == steps_added_below(d, a, i),
    decreases i,
{
    if i > 0 {
        lemma_steps_added_came(d, a, b, i - 1);
        d.lemma_late_token(a[i - 1], b[i - 1]);
    }
}

/// What the record is, read off its links, is the same with their tokens.
proof fn lemma_kind_came(d: Lineage, a: Seq<StepsToLink>, b: Seq<StepsToLink>, t: Batch)
    requires
        d.inv() && places_same(d, a, b),
        kind_matches_links(d, a, SubmittedAs::Tokens(t)),
    ensures
        kind_matches_links(d, b, SubmittedAs::Tokens(t)),
{
    let at = choose|at: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
        rows_ahead(d, a, t, at);
    assert forall|s: int|
        0 <= s < t.requests@.len() && (#[trigger] t.den()[s]).chain.len() > 0 implies {
        let (i, r) = at(s);
        &&& 0 <= i < b.len() && r.first == d.step_graph().steps.len() + steps_added_below(d, b, i)
            && next_are(d, b[i], r.first as int, r) && t.den()[s].chain == next_chain(d, b[i], r)
        &&& t.requests@[s].first == r.first && t.requests@[s].count == r.count && gives_as(
            d,
            b[i],
            t.requests@[s].gives,
        )
    } by {
        let (i, r) = at(s);
        lemma_steps_added_came(d, a, b, i);
        assert(link_ready(d, a[i]) && same_place(d.schema(), a[i], b[i]));
        lemma_link_with_tokens(d, a[i], b[i], r);
        lemma_gives_came(d, a[i], b[i], t.requests@[s].gives);
    }
    assert(rows_ahead(d, b, t, at));
}

/// **The batch is that of the batched requests with their tokens**, each at the same batch index
/// and place.
pub(in crate::execution_state) proof fn lemma_batch_came(
    d: Lineage,
    a: Seq<InvocationPart>,
    b: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    t: Batch,
)
    requires
        d.inv() && links_next(d, a, xs),
        batch_as(d, a, xs, ends, t),
        b.len() == a.len(),
        forall|i: int|
            0 <= i < a.len() ==> (#[trigger] b[i]).batch_index == a[i].batch_index && same_place(
                d.schema(),
                a[i].link,
                b[i].link,
            ),
    ensures
        batch_as(d, b, xs, ends, t),
{
    reveal(batch_as);
    let (la, lb) = (links_of(a), links_of(b));
    assert(places_same(d, la, lb)) by {
        assert forall|i: int| 0 <= i < la.len() implies link_ready(d, #[trigger] la[i])
            && same_place(d.schema(), la[i], lb[i]) by {
            lemma_link_next(d, a, xs, i);
            assert(b[i].batch_index == a[i].batch_index);
        }
    }
    lemma_kind_came(d, la, lb, t);
    if b.len() > 0 {
        assert(b[b.len() - 1].batch_index == a[a.len() - 1].batch_index);
    }
    assert forall|i: int| 0 <= i < b.len() implies {
        let e = t.requests@[(#[trigger] b[i]).batch_index as int];
        b[i].batch_index < t.requests@.len() && e.first == xs[i].steps.first && e.count
            == xs[i].steps.count && e.old == xs[i].steps.previous_step_count && e.gives
            == ends[i].gives && e.chain@ == next_chain(d, b[i].link, xs[i].steps)
    } by {
        assert(a[i].batch_index == b[i].batch_index);
        lemma_link_next(d, a, xs, i);
        lemma_link_with_tokens(d, a[i].link, b[i].link, xs[i].steps);
    }
    assert forall|s: int|
        0 <= s < t.requests@.len() && (forall|i: int|
            0 <= i < b.len() ==> (#[trigger] b[i]).batch_index != s) implies (
    #[trigger] t.requests@[s]).count == 0 && t.requests@[s].old == 0 && t.requests@[s].gives.count
        == 0 by {
        assert forall|i: int| 0 <= i < a.len() implies (#[trigger] a[i]).batch_index != s by {
            assert(b[i].batch_index != s);
        }
    }
}

/// Control: with a batched request at another batch index, the batch is not that of the same
/// record.
proof fn control_another_row(
    d: Lineage,
    a: Seq<InvocationPart>,
    b: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    t: Batch,
)
    requires
        batch_as(d, a, xs, ends, t),
        a.len() == 1 && b.len() == 1 && b[0].batch_index != a[0].batch_index,
    ensures
        !batch_as(d, b, xs, ends, t),
{
    reveal(batch_as);
}

} // verus!
