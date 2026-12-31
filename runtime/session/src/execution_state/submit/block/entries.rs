//! The rows of a batch as entries of the block: which come before one, and that each takes the
//! place that the batch gives it.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{Lineage, StepsToLink};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{
    BatchedRequestNumbers, BatchedRequestSteps, InvocationPart, lemma_next_chain_at,
    lemma_next_first, next_are, next_chain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::taken::batch_len;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{links_of, steps_before_request};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::gives_as;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{BatchedRequest, batch_steps, first_token_index};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::rows_most::{BatchNumbers, lemma_most_steps, most_in};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use super::{
    batch_as, dens, entries_run, entry_ahead, entry_empty, numbered_ahead, placed_to,
    taken_batched_request,
};
#[cfg(verus_keep_ghost)]
use super::super::parts::*;
#[cfg(verus_keep_ghost)]
use super::super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::steps::submit::{
    kind_matches_links, rows_ahead, steps_added_below, steps_between,
};
use vstd::prelude::*;

verus! {

/// The first `n` batched requests alone say what their steps are.
pub(super) proof fn lemma_first_batched_requests(
    a: Seq<BatchedRequest>,
    b: Seq<BatchedRequest>,
    n: int,
)
    requires
        0 <= n <= a.len() && n <= b.len(),
        forall|i: int| 0 <= i < n ==> #[trigger] a[i] == b[i],
    ensures
        batch_steps(a, n) == batch_steps(b, n) && first_token_index(a, n) == first_token_index(
            b,
            n,
        ),
    decreases n,
{
    if n > 0 {
        lemma_first_batched_requests(a, b, n - 1);
        assert(a[n - 1] == b[n - 1]);
    }
}

/// One more entry, which runs the next `x.count` steps or none.
pub(super) proof fn lemma_run_pushed(e: Seq<BatchEntry>, x: BatchEntry, n0: nat, k: int)
    requires
        entries_run(e, n0, k),
        x.count > 0 ==> x.first == n0 + k,
    ensures
        entries_run(e.push(x), n0, k + x.count),
{
    reveal(entries_run);
    let (a, b, n) = (dens(e), dens(e.push(x)), e.len() as int);
    assert forall|i: int| 0 <= i < n implies #[trigger] a[i] == b[i] by {
        assert(e.push(x)[i] == e[i]);
    }
    lemma_first_batched_requests(a, b, n);
    x.lemma_den();
    assert(b[n] == x.den());
    assert(batch_steps(b, n + 1) == batch_steps(b, n) + b[n].steps());
    assert(batch_steps(b, n + 1) =~= steps_between(n0, (n0 + k + x.count) as nat));
}

/// What the count asks of one more entry, `x`, which is well formed: the steps before it are `k`.
pub(super) proof fn lemma_entry_adds(
    e: Seq<BatchEntry>,
    x: BatchEntry,
    m: BatchNumbers,
    n0: nat,
    k: int,
)
    requires
        entries_run(e, n0, k) && most_in(m, e) && x.wf(),
    ensures
        x.outputs_inside() && m.steps == k,
{
    reveal(entries_run);
    reveal(BatchEntry::wf);
    lemma_most_steps(m, e);
}

/// An empty entry is well formed.
pub(super) proof fn lemma_empty_wf(x: BatchEntry)
    requires
        entry_empty(x),
    ensures
        x.wf(),
{
    x.lemma_den();
    reveal(BatchEntry::wf);
    x.lemma_gives();
    reveal(BatchedRequest::wf);
}

/// The entry of a batched request is well formed: its chain ends with the steps that the batched
/// request will get.
pub(super) proof fn lemma_entry_wf(
    d: Lineage,
    p: InvocationPart,
    x: BatchedRequestNumbers,
    gives: OutputSteps,
    e: BatchEntry,
)
    requires
        entry_ahead(d, p, x, gives, e),
        gives_as(d, p.link, gives),
        next_are(d, p.link, x.steps.first as int, x.steps),
        x.steps.first + x.steps.count <= usize::MAX,
    ensures
        e.wf() && e.count >= 1 && e.chain@.len() > 0,
{
    let r = x.steps;
    e.lemma_den();
    lemma_next_first(d, p.link, r.first as int, r);
    lemma_next_chain_at(d, p.link, r, 0);
    reveal(BatchEntry::wf);
    e.lemma_gives();
    reveal(BatchedRequest::wf);
    let c = e.chain@;
    assert forall|i: int| 0 <= i < e.count implies #[trigger] c[c.len() - e.count + i] == StepId(
        (e.first + i) as nat,
    ) by {
        lemma_next_chain_at(d, p.link, r, r.previous_step_count + i);
    }
}

/// One more empty entry, before the batch index of batched request `i`.
pub(super) proof fn lemma_empty_entry_added(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    e: Seq<BatchEntry>,
    i: int,
    x: BatchEntry,
)
    requires
        placed_to(d, parts, xs, ends, e, i),
        entry_empty(x),
    ensures
        placed_to(d, parts, xs, ends, e.push(x), i),
{
    reveal(placed_to);
    lemma_empty_wf(x);
    let b = e.push(x);
    assert forall|s: int| 0 <= s < b.len() implies (taken_batched_request(parts, i, s)
        || entry_empty(#[trigger] b[s])) && b[s].wf() by {
        if s < e.len() {
            assert(b[s] == e[s]);
        }
    }
}

/// The entry of one more batched request, at its batch index.
pub(super) proof fn lemma_row_placed(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    e: Seq<BatchEntry>,
    i: int,
    x: BatchEntry,
)
    requires
        placed_to(d, parts, xs, ends, e, i),
        numbered_ahead(d, parts, xs, ends),
        0 <= i < parts.len() && e.len() == parts[i].batch_index,
        entry_ahead(d, parts[i], xs[i], ends[i].gives, x),
    ensures
        placed_to(d, parts, xs, ends, e.push(x), i + 1),
{
    reveal(placed_to);
    reveal(numbered_ahead);
    lemma_entry_wf(d, parts[i], xs[i], ends[i].gives, x);
    let b = e.push(x);
    assert forall|j: int| 0 <= j < i + 1 implies (#[trigger] parts[j]).batch_index < b.len()
        && entry_ahead(d, parts[j], xs[j], ends[j].gives, b[parts[j].batch_index as int]) by {
        if j < i {
            assert(b[parts[j].batch_index as int] == e[parts[j].batch_index as int]);
        }
    }
    assert forall|s: int| 0 <= s < b.len() implies (taken_batched_request(parts, i + 1, s)
        || entry_empty(#[trigger] b[s])) && b[s].wf() by {
        if s < e.len() {
            assert(b[s] == e[s]);
            if taken_batched_request(parts, i, s) {
                let j = choose|j: int| 0 <= j < i && (#[trigger] parts[j]).batch_index == s;
                assert(parts[j].batch_index == s);
            }
        } else {
            assert(parts[i].batch_index == s);
        }
    }
}

/// The batched requests before number `i` add as many steps as lie between the end of the run and
/// the first step of number `i`.
pub(super) proof fn lemma_steps_before(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    i: int,
)
    requires
        numbered_ahead(d, parts, xs, ends),
        0 <= i <= parts.len(),
    ensures
        steps_added_below(d, links_of(parts), i) == steps_before_request(
            xs,
            d.step_graph().steps.len() as int,
            i,
        ),
        i < parts.len() ==> xs[i].steps.first == d.step_graph().steps.len() + steps_before_request(
            xs,
            d.step_graph().steps.len() as int,
            i,
        ) && xs[i].steps.count >= 1,
    decreases i,
{
    reveal(numbered_ahead);
    if i > 0 {
        lemma_steps_before(d, parts, xs, ends, i - 1);
        let r = xs[i - 1].steps;
        assert(links_of(parts)[i - 1] == parts[i - 1].link);
        lemma_next_first(d, parts[i - 1].link, r.first as int, r);
    }
    if i < parts.len() {
        assert(next_are(d, parts[i].link, xs[i].steps.first as int, xs[i].steps));
        lemma_next_first(d, parts[i].link, xs[i].steps.first as int, xs[i].steps);
        if i > 0 {
            assert(xs[i].steps.first == xs[i - 1].steps.first + xs[i - 1].steps.count);
        }
    }
}

/// **The entries of all batched requests are the batch.**
pub(super) proof fn lemma_batch_placed(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
)
    requires
        numbered_ahead(d, parts, xs, ends),
        placed_to(d, parts, xs, ends, b.requests@, parts.len() as int),
        entries_run(
            b.requests@,
            d.step_graph().steps.len(),
            steps_before_request(xs, d.step_graph().steps.len() as int, parts.len() as int),
        ),
        b.load@ == StepId(0) && b.held@ == d.step_in_unit(),
        parts.len() > 0 && b.requests@.len() == batch_len(parts),
    ensures
        batch_as(d, parts, xs, ends, b),
{
    let (n0, m) = (d.step_graph().steps.len(), parts.len() as int);
    let e = b.requests@;
    b.lemma_batch();
    assert forall|s: int| 0 <= s < e.len() implies #[trigger] b.den()[s] == dens(e)[s] by {
        assert(b.requests@[s] == e[s]);
        e[s].lemma_den();
    }
    assert(b.den() =~= dens(e));
    assert(b.wf()) by {
        reveal(Batch::wf);
        reveal(placed_to);
        reveal(entries_run);
        reveal(numbered_ahead);
        assert(next_are(d, parts[m - 1].link, xs[m - 1].steps.first as int, xs[m - 1].steps));
    }
    let at = |s: int|
        {
            let j = choose|j: int| 0 <= j < m && (#[trigger] parts[j]).batch_index == s;
            (j, xs[j].steps)
        };
    assert(rows_ahead(d, links_of(parts), b, at)) by {
        assert forall|s: int|
            0 <= s < b.requests@.len() && (#[trigger] b.den()[s]).chain.len() > 0 implies {
            let (i, r) = at(s);
            &&& 0 <= i < links_of(parts).len() && r.first == n0 + steps_added_below(
                d,
                links_of(parts),
                i,
            ) && next_are(d, links_of(parts)[i], r.first as int, r)
            &&& b.den()[s].chain == next_chain(d, links_of(parts)[i], r)
            &&& b.requests@[s].first == r.first && b.requests@[s].count == r.count && gives_as(
                d,
                links_of(parts)[i],
                b.requests@[s].gives,
            )
        } by {
            lemma_batched_request_ahead(d, parts, xs, ends, b, s);
        }
    }
    assert(xs.len() == m && b.steps() == steps_between(
        n0,
        (n0 + steps_before_request(xs, n0 as int, xs.len() as int)) as nat,
    )) by {
        reveal(numbered_ahead);
        reveal(entries_run);
    }
    lemma_tokens_ahead(d, links_of(parts), b, at);
    reveal(batch_as);
    assert forall|i: int| 0 <= i < m implies {
        let x = e[(#[trigger] parts[i]).batch_index as int];
        parts[i].batch_index < e.len() && x.way == xs[i].steps_before_state && x.first
            == xs[i].steps.first && x.count == xs[i].steps.count && x.old
            == xs[i].steps.previous_step_count && x.gives == ends[i].gives && x.chain@
            == next_chain(d, parts[i].link, xs[i].steps)
    } by {
        reveal(placed_to);
        assert(entry_ahead(d, parts[i], xs[i], ends[i].gives, e[parts[i].batch_index as int]));
    }
    assert forall|s: int|
        0 <= s < e.len() && (forall|i: int|
            0 <= i < m ==> (#[trigger] parts[i]).batch_index != s) implies (#[trigger] e[s]).count
        == 0 && e[s].old == 0 && e[s].gives.count == 0 by {
        reveal(placed_to);
        assert(!taken_batched_request(parts, m, s));
    }
}

/// What is known of each batch entry makes the batch what the links give.
pub(super) proof fn lemma_tokens_ahead(
    d: Lineage,
    links: Seq<StepsToLink>,
    b: Batch,
    at: spec_fn(int) -> (int, BatchedRequestSteps),
)
    requires
        b.wf() && b.load@ == StepId(0) && b.held@ == d.step_in_unit() && rows_ahead(
            d,
            links,
            b,
            at,
        ),
    ensures
        kind_matches_links(d, links, SubmittedAs::Tokens(b)),
{
}

/// A batched request with a chain is of the part that takes its batch index.
pub(super) proof fn lemma_batched_request_ahead(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    s: int,
)
    requires
        numbered_ahead(d, parts, xs, ends),
        placed_to(d, parts, xs, ends, b.requests@, parts.len() as int),
        0 <= s < b.requests@.len() && b.den()[s].chain.len() > 0,
    ensures
        ({
            let i = choose|j: int| 0 <= j < parts.len() && (#[trigger] parts[j]).batch_index == s;
            let (r, l) = (xs[i].steps, links_of(parts));
            &&& 0 <= i < l.len() && r.first == d.step_graph().steps.len() + steps_added_below(
                d,
                l,
                i,
            ) && next_are(d, l[i], r.first as int, r)
            &&& b.den()[s].chain == next_chain(d, l[i], r)
            &&& b.requests@[s].first == r.first && b.requests@[s].count == r.count && gives_as(
                d,
                l[i],
                b.requests@[s].gives,
            )
        }),
{
    b.lemma_batch();
    assert(b.den()[s].chain == b.requests@[s].chain@);
    reveal(placed_to);
    assert(!entry_empty(b.requests@[s]));
    assert(taken_batched_request(parts, parts.len() as int, s));
    let i = choose|j: int| 0 <= j < parts.len() && (#[trigger] parts[j]).batch_index == s;
    assert(entry_ahead(d, parts[i], xs[i], ends[i].gives, b.requests@[s]));
    lemma_steps_before(d, parts, xs, ends, i);
    reveal(numbered_ahead);
    assert(links_of(parts)[i] == parts[i].link);
}

} // verus!
