//! **The block of a record names the cells that the record took** (`clauses::cells_named`). The
//! batch was made of the foreseen numbers of the batched requests and the pages that their request
//! slots list (`block`), and the engine's entry of the record has the same batched requests. So
//! page `q` of batch index `s` is the page that the request slot has there, in every store.
use super::super::*;
use super::parts::BatchedRequestEnds;
use coral_runtime_execution::session::control::rows::{InvocationPart, BatchedRequestNumbers};
use coral_runtime_execution::session::control::OpList;
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::RequestSlotPages;
use coral_runtime_table_checks::staged_facts::record_cells::BatchPages;
use coral_runtime_session_tables::lineage::StepHandle;
use coral_runtime_session_tables::origins::InvocationCellUse;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{lemma_rows_named, rows_named};
#[cfg(verus_keep_ghost)]
use {
    super::block::batch_as,
    super::super::clauses::*,
    coral_runtime_execution::session::control::rows::{
        lemma_next_before, lemma_next_chain_at, lemma_next_lines, lemma_next_parent,
        lemma_numbers_at, lemma_steps_chain, link_ready, next_are, next_chain, numbers_are,
        steps_are,
    },
    coral_runtime_execution::session::control::apart_rows::{
        lemma_link_next, lemma_links_next, lemma_batched_request_chain, links_next, pages_waited,
        taken_by,
    },
    coral_runtime_execution::session::control::rows::{ChainStore, BatchedRequestSteps},
    coral_runtime_execution::session::control::table_order,
    coral_runtime_execution::session::control::taken::{
        batch_len, cells_of, unused_batched_request, lemma_row_at, lemma_store_place,
        linked_batched_request, request_at_batch_index, chain_store_index,
    },
    coral_runtime_execution::session::control::writes::{links_of, ready},
    coral_runtime_execution::session::sources::{PagedInvocation, PagedRun},
    coral_runtime_execution::session::sources::{
        first_listed_page, lemma_record_batched_requests, page_of, record_batched_requests,
        row_with_steps,
    },
    coral_runtime_table_checks::frame_names::{frame_names, lemma_position_names_step},
    coral_runtime_table_checks::staged_facts::record_check::InvocationCheckInputs,
    coral_runtime_session_tables::lineage::{
        is_chain_to, input_edge, lemma_chain_low, lemma_chain_take, lemma_fact_through,
        lemma_linked_in_turn, linked_each, linked_in_turn, linked_through, shape_ok,
    },
    coral_runtime_session_tables::lineage::{Lineage, StepsToLink},
    coral_spec::execution::plan_verifier::PlanInvocation,
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::ItemKey,
};
use vstd::prelude::*;

verus! {

/// What the block of an invocation was made of, and the links that were then made.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
pub(in crate::execution_state) ghost struct LinkedInvocationContext<'t, O: OpList, R: StepRule<O>> {
    /// The engine before the links and after them.
    pub(in crate::execution_state) h: (EngineHandle<O, R>, EngineHandle<O, R>),
    /// The batched requests.
    pub(in crate::execution_state) parts: Seq<InvocationPart<'t>>,
    /// Their numbers and cells.
    pub(in crate::execution_state) xs: Seq<BatchedRequestNumbers>,
    /// How each ends.
    pub(in crate::execution_state) ends: Seq<BatchedRequestEnds>,
    /// The steps that each link added.
    pub(in crate::execution_state) o: Ragged<StepHandle>,
    /// The batch.
    pub(in crate::execution_state) b: Batch,
    /// Its pages, a list for each chain store.
    pub(in crate::execution_state) pages: Seq<BatchPages<'static>>,
    /// Which cells it took.
    pub(in crate::execution_state) taken: InvocationCellUse,
}

/// The batched requests were ready, and their links are made.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn rows_sent<O: OpList, R: StepRule<O>>(
    x: LinkedInvocationContext<O, R>,
) -> bool {
    let (d0, d1) = (x.h.0.steps(), x.h.1.steps());
    &&& x.h.0.inv() && x.h.1.inv() && links_next(d0, x.parts, x.xs) && table_order(x.parts)
    &&& linked_in_turn(d0, links_of(x.parts), d1, x.o) && x.o@.len() == x.parts.len()
    &&& forall|i: int|
        0 <= i < x.parts.len() ==> steps_are(d1, (#[trigger] x.o@[i]).last(), x.xs[i].steps)
    &&& batch_as(d0, x.parts, x.xs, x.ends, x.b) && cells_taken_match_block(
        x.h.0,
        x.parts,
        x.xs,
        x.pages,
        x.taken,
    )
}

/// The chain of batched request `i` is in the lineage with all links made: it ends at a linked
/// step.
proof fn lemma_chain_there<O: OpList, R: StepRule<O>>(x: LinkedInvocationContext<O, R>, i: int)
    requires
        rows_sent(x),
        0 <= i < x.parts.len(),
    ensures
        ({
            let (d, c) = (x.h.1.steps(), next_chain(x.h.0.steps(), x.parts[i].link, x.xs[i].steps));
            &&& c.len() == x.xs[i].steps.previous_step_count + x.xs[i].steps.count && c.len() > 0
                && c.last().0 < d.step_graph().steps.len()
            &&& input_edge(x.h.0.steps().schema()) matches Some(e) && is_chain_to(
                d.step_graph(),
                c.last(),
                e,
                c,
            )
        }),
{
    reveal(rows_sent);
    let (d0, d1, links) = (x.h.0.steps(), x.h.1.steps(), links_of(x.parts));
    let (l, r, t) = (x.parts[i].link, x.xs[i].steps, x.o@[i].last());
    assert(links[i] == l);
    lemma_link_next(d0, x.parts, x.xs, i);
    x.h.1.lemma_steps();
    lemma_next_lines(d0, l, r.first as int, r);
    lemma_next_chain_at(d0, l, r, 0);
    lemma_batched_request_chain(d0, links, d1, x.o, i, r);
    lemma_linked_in_turn(d0, links, d1, x.o);
    d1.lemma_fact_chain(t);
    d1.lemma_chain_parents(t);
}

/// **The steps that batched request `i` had before its record are linked before the record's own**:
/// they are in the lineage from which the links go on.
proof fn lemma_older_linked<O: OpList, R: StepRule<O>>(
    x: LinkedInvocationContext<O, R>,
    i: int,
    j: int,
)
    requires
        rows_sent(x),
        0 <= i < x.parts.len(),
        0 <= j < x.xs[i].steps.previous_step_count,
    ensures
        next_chain(x.h.0.steps(), x.parts[i].link, x.xs[i].steps)[j].0
            < x.h.0.steps().step_graph().steps.len(),
{
    lemma_chain_there(x, i);
    reveal(rows_sent);
    let (d0, d1) = (x.h.0.steps(), x.h.1.steps());
    let (l, r) = (x.parts[i].link, x.xs[i].steps);
    lemma_link_next(d0, x.parts, x.xs, i);
    lemma_next_before(x.h.0, l, r);
    lemma_next_parent(d0, l, r);
    x.h.0.lemma_steps();
    x.h.1.lemma_steps();
    // The last of them is the step that the link goes on from, which is in the lineage.
    let (p, c, z) = (
        l.parent(d0.input_parent_index(l)),
        next_chain(d0, l, r),
        r.previous_step_count,
    );
    d0.lemma_fits(l);
    d0.lemma_parent_live(l, d0.input_parent_index(l));
    assert(d0.fact_of(p).step is Some);
    d0.lemma_fact_chain(p);
    let (e, last) = (input_edge(d0.schema())->Some_0, c[z - 1]);
    lemma_chain_take(d1.step_graph(), c.last(), e, c, z - 1);
    lemma_chain_low(d1.step_graph(), c.last(), e, c, z - 1);
    lemma_chain_low(d1.step_graph(), last, e, c.take(z as int), j);
}

/// **The pages `p` that the block gives batch index `s` in a store are those that the record took
/// there.** `n`: the steps of the batched request. `store`: the store. `units`: how many pages it
/// has. The pages before the first one listed hold older steps alone, and have no unit.
// verus-lint: allow(no-new-open-spec): three facts of one row in one store, read by this module's proofs
pub(in crate::execution_state) open spec fn block_pages_match_cells(
    store: ChainStore,
    units: int,
    p: BatchPages,
    t: InvocationCellUse,
    s: int,
    n: BatchedRequestSteps,
) -> bool {
    &&& s < p.units@.len() && 0 <= p.first_of(s) * store.size <= n.previous_step_count
    &&& forall|q: int|
        p.first_of(s) <= q && q * store.size < n.previous_step_count + n.count ==> 0
            <= #[trigger] p.page_at(s, q) < units && (t.unit)(store.store.0 as int, s, q)
            == p.page_at(s, q)
    &&& forall|q: int|
        0 <= q < p.first_of(s) ==> #[trigger] (t.unit)(store.store.0 as int, s, q) < 0
}

/// **The record of `parts` takes `t`, and the block gives its batched requests the same pages.**
/// Each has its request's steps with the new ones, and a batch index that no part names has none.
/// The request slots' pages say it (`lemma_request_slots_took`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn cells_taken_match_block<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    pages: Seq<BatchPages>,
    t: InvocationCellUse,
) -> bool {
    &&& t.leaves && t.cells == cells_of(h.chain_stores()) && t.requests.len() == batch_len(parts)
        && pages.len() == h.chain_stores().len()
    &&& forall|i: int|
        0 <= i < parts.len() ==> (#[trigger] parts[i]).batch_index < t.requests.len()
            && t.requests[parts[i].batch_index as int] == linked_batched_request(h, parts, xs, i)
    &&& forall|s: int|
        0 <= s < t.requests.len() && (forall|i: int|
            0 <= i < parts.len() ==> (#[trigger] parts[i]).batch_index != s)
            ==> #[trigger] t.requests[s] == unused_batched_request()
    &&& forall|e: int, i: int|
        0 <= e < pages.len() && 0 <= i < parts.len() ==> block_pages_match_cells(
            h.chain_stores()[e],
            chain_of(h)[e].1,
            #[trigger] pages[e],
            t,
            (#[trigger] parts[i]).batch_index as int,
            xs[i].steps,
        )
    &&& forall|e: int, s: int|
        0 <= e < pages.len() && (forall|i: int|
            0 <= i < parts.len() ==> (#[trigger] parts[i]).batch_index != s)
            ==> #[trigger] pages[e].first_of(s) == 0
}

/// The lists `r` are the pages that the request slots of the batched requests have in store `g`.
/// Batched request `i` is in the request slot `on[i].0`, and lists the pages from that slot's first
/// one on.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn request_slot_pages_listed(
    x: RequestSlotPages,
    g: int,
    on: Seq<(usize, u64)>,
    r: BatchPages,
) -> bool {
    &&& on.len() <= r.units@.len() && forall|i: int|
        0 <= i < on.len() ==> #[trigger] r.units@[i] == x.stores().store(g).list(on[i].0 as int)
    &&& forall|i: int| 0 <= i < on.len() ==> #[trigger] r.first_of(i) == x.first(g, on[i].0 as int)
    &&& forall|s: int| s >= on.len() ==> #[trigger] r.first_of(s) == 0
    &&& r.vouched(x.issuer())
}

/// The lists `rs` are the pages of the batched requests' request slots, one for each chain store of
/// `h`, in the order of the block tables.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn request_slots_paged<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    on: Seq<(usize, u64)>,
    rs: Seq<BatchPages>,
) -> bool {
    rs.len() == h.chain_stores().len() && forall|e: int|
        0 <= e < rs.len() ==> request_slot_pages_listed(
            h.pages(),
            h.chain_stores()[e].store.0 as int,
            on,
            #[trigger] rs[e],
        )
}

/// **Lists that were made of the request slots' pages are still theirs after a wait**
/// (`pages_waited`), and the same engine still vouches for their numbers.
pub(in crate::execution_state) proof fn lemma_request_slots_paged_wait<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
    on: Seq<(usize, u64)>,
    rs: Seq<BatchPages>,
)
    requires
        a.inv() && request_slots_paged(a, on, rs) && b.chain_stores() == a.chain_stores()
            && pages_waited(a.pages(), b.pages()),
        forall|i: int|
            0 <= i < on.len() ==> (#[trigger] on[i]).0
                < a.pages().stores().request_slot_holders().len(),
    ensures
        request_slots_paged(b, on, rs),
{
    reveal(request_slots_paged);
    reveal(RequestSlotPages::same_but_completed);
    a.lemma_pages();
    let (x, y) = (a.pages(), b.pages());
    assert forall|e: int| 0 <= e < rs.len() implies request_slot_pages_listed(
        y,
        b.chain_stores()[e].store.0 as int,
        on,
        #[trigger] rs[e],
    ) by {
        let g = a.chain_stores()[e].store.0 as int;
        assert(request_slot_pages_listed(x, g, on, rs[e]) && g < x.stores().count());
        reveal(request_slot_pages_listed);
        assert forall|i: int| 0 <= i < on.len() implies #[trigger] rs[e].units@[i]
            == y.stores().store(g).list(on[i].0 as int) && rs[e].first_of(i) == y.first(
            g,
            on[i].0 as int,
        ) by {
            assert(on[i].0 < x.stores().request_slot_holders().len());
            assert(y.stores().store(g).list(on[i].0 as int) == x.stores().store(g).list(
                on[i].0 as int,
            ) && y.first(g, on[i].0 as int) == x.first(g, on[i].0 as int));
            assert(rs[e].first_of(i) == x.first(g, on[i].0 as int));
        }
    }
}

/// **The request slots' pages give `cells_taken_match_block`** for batched requests that are in
/// their request slots.
pub(in crate::execution_state) proof fn lemma_request_slots_took<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
    pages: Seq<BatchPages>,
)
    requires
        h.inv() && parts.len() > 0 && ready(h, parts, x) && table_order(parts),
        request_slots_paged(h, x.request_slots.slots_and_last_steps@, pages),
    ensures
        cells_taken_match_block(h, parts, x.requests@, pages, taken_by(h, parts, x)),
{
    let (t, on, xs) = (taken_by(h, parts, x), x.request_slots.slots_and_last_steps@, x.requests@);
    lemma_links_next(h.steps(), parts, xs);
    h.lemma_taken_at(parts, x);
    h.lemma_stores();
    assert forall|e: int, i: int|
        0 <= e < pages.len() && 0 <= i < parts.len() implies block_pages_match_cells(
        h.chain_stores()[e],
        chain_of(h)[e].1,
        #[trigger] pages[e],
        t,
        (#[trigger] parts[i]).batch_index as int,
        xs[i].steps,
    ) by {
        reveal(request_slots_paged);
        reveal(request_slot_pages_listed);
        assert(request_slot_pages_listed(
            h.pages(),
            h.chain_stores()[e].store.0 as int,
            on,
            pages[e],
        ));
        h.lemma_request_slot_page(parts, x, e, i);
        let (g, first) = (
            h.chain_stores()[e].store.0 as int,
            h.pages().first(h.chain_stores()[e].store.0 as int, on[i].0 as int),
        );
        assert(pages[e].units@[i] == h.pages().stores().store(g).list(on[i].0 as int)
            && pages[e].first_of(i) == first);
        assert(h.chain_stores()[e].size > 0);
        assert forall|q: int|
            first <= q && q * h.chain_stores()[e].size < xs[i].steps.previous_step_count
                + xs[i].steps.count implies 0 <= #[trigger] pages[e].page_at(i, q) < chain_of(
            h,
        )[e].1 && (t.unit)(g, i, q) == pages[e].page_at(i, q) by {
            h.lemma_request_slot_page_at(parts, x, e, i, q);
        }
        assert forall|q: int| 0 <= q < first implies #[trigger] (t.unit)(g, i, q) < 0 by {
            vstd::arithmetic::mul::lemma_mul_inequality(
                q,
                first as int,
                h.chain_stores()[e].size as int,
            );
            h.lemma_request_slot_page_at(parts, x, e, i, q);
        }
    }
    assert forall|s: int|
        0 <= s < t.requests.len() && (forall|i: int|
            0 <= i < parts.len() ==> (#[trigger] parts[i]).batch_index
                != s) implies #[trigger] t.requests[s] == unused_batched_request() by {
        assert(parts[s].batch_index == s);
    }
    assert(on.len() == parts.len()) by {
        h.lemma_request_slot_per_batched_request(parts, x);
    }
    assert forall|e: int, s: int|
        0 <= e < pages.len() && (forall|i: int|
            0 <= i < parts.len() ==> (#[trigger] parts[i]).batch_index
                != s) implies #[trigger] pages[e].first_of(s) == 0 by {
        reveal(request_slots_paged);
        reveal(request_slot_pages_listed);
        assert(request_slot_pages_listed(
            h.pages(),
            h.chain_stores()[e].store.0 as int,
            on,
            pages[e],
        ));
        if 0 <= s < parts.len() {
            assert(parts[s].batch_index == s);
        }
    }
    assert(pages.len() == h.chain_stores().len()) by {
        reveal(request_slots_paged);
    }
    reveal(cells_taken_match_block);
}

/// Batched request `i` in store number `e`, of a record that went.
proof fn lemma_batched_request_took<O: OpList, R: StepRule<O>>(
    x: LinkedInvocationContext<O, R>,
    i: int,
    e: int,
)
    requires
        rows_sent(x),
        0 <= e < x.h.0.chain_stores().len() && 0 <= i < x.parts.len(),
    ensures
        block_pages_match_cells(
            x.h.0.chain_stores()[e],
            chain_of(x.h.0)[e].1,
            x.pages[e],
            x.taken,
            x.parts[i].batch_index as int,
            x.xs[i].steps,
        ),
        chain_of(x.h.0)[e].0 == x.h.0.chain_stores()[e].store.0,
{
    reveal(rows_sent);
    reveal(cells_taken_match_block);
}

/// The batched requests of a record that went, as it took them.
proof fn lemma_batched_requests_took<O: OpList, R: StepRule<O>>(x: LinkedInvocationContext<O, R>)
    requires
        rows_sent(x),
    ensures
        x.taken.requests.len() == batch_len(x.parts),
        forall|i: int|
            0 <= i < x.parts.len() ==> (#[trigger] x.parts[i]).batch_index < x.taken.requests.len()
                && x.taken.requests[x.parts[i].batch_index as int] == linked_batched_request(
                x.h.0,
                x.parts,
                x.xs,
                i,
            ),
        forall|s: int|
            0 <= s < x.taken.requests.len() && (forall|i: int|
                0 <= i < x.parts.len() ==> (#[trigger] x.parts[i]).batch_index != s)
                ==> #[trigger] x.taken.requests[s] == unused_batched_request(),
{
    reveal(rows_sent);
    reveal(cells_taken_match_block);
}

/// What `record_batched_requests` asks of batched request `s` in store number `e`, for one whose
/// request has steps.
proof fn lemma_batched_request_shown<O: OpList, R: StepRule<O>>(
    x: LinkedInvocationContext<O, R>,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
    s: int,
    e: int,
)
    requires
        rows_sent(x),
        0 <= e < x.h.0.chain_stores().len() && p.tables.cells.cells == x.h.0.chain_stores()[e].size
            && chain_of(x.h.0)[e] == (w.store, w.units),
        p.taken == x.taken && p.tables.batch == x.b && p.tables.pages == x.pages[e],
        rows_named(st.names, x.b.den()),
        input_edge(x.h.0.steps().schema()) == Some(w.edge),
        0 <= s < x.b.requests@.len() && x.b.wf(),
        entry_batched_request(x, s) && p.taken.requests[s].chain.len() > 0,
    ensures
        row_with_steps(x.h.1.steps().step_graph(), st, p, w, s),
{
    let (b, chain) = (x.b, p.taken.requests[s].chain);
    reveal(entry_batched_request);
    let i = choose|i: int|
        0 <= i < x.parts.len() && (#[trigger] x.parts[i]).batch_index == s && chain == next_chain(
            x.h.0.steps(),
            x.parts[i].link,
            x.xs[i].steps,
        );
    lemma_chain_there(x, i);
    let c = p.tables.cells.cells as int;
    lemma_batched_request_took(x, i, e);
    assert(first_listed_page(p.tables, s) * c <= p.taken.requests[s].old) by {
        lemma_entry_linked(x, i);
        assert(p.taken.requests[s].old == x.xs[i].steps.previous_step_count) by {
            lemma_batched_requests_took(x);
        }
    }
    assert forall|q: int|
        first_listed_page(p.tables, s) <= q && q * p.tables.cells.cells < chain.len() implies 0
        <= #[trigger] page_of(p.tables, s, q) < w.units && (p.taken.unit)(w.store, s, q) == page_of(
        p.tables,
        s,
        q,
    ) by {
        assert(q * p.tables.cells.cells == q * c);
    }
    assert forall|q: int| 0 <= q < first_listed_page(p.tables, s) implies #[trigger] (p.taken.unit)(
        w.store,
        s,
        q,
    ) < 0 by {}
    assert(is_chain_to(x.h.1.steps().step_graph(), chain.last(), w.edge, chain));
    b.lemma_batch();
    assert(b.den()[s].wf() && b.den()[s].chain == chain);
    assert forall|j: int| 0 <= j < chain.len() implies #[trigger] st.names.contains_key(
        ItemKey { group: s, index: j },
    ) && st.names[ItemKey { group: s, index: j }] == chain[j] by {
        lemma_position_names_step(b.den(), StepId(0), s, j);
        lemma_rows_named(st.names, b.den(), ItemKey { group: s, index: j });
    }
    reveal(row_with_steps);
}

/// **One store's batched requests** (`sources::record_batched_requests`), store number `e`, of a
/// record that names the batched requests of its batch.
proof fn lemma_store_batched_requests<O: OpList, R: StepRule<O>>(
    x: LinkedInvocationContext<O, R>,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
    e: int,
)
    requires
        rows_sent(x),
        0 <= e < x.h.0.chain_stores().len() && p.tables.cells.cells == x.h.0.chain_stores()[e].size
            && chain_of(x.h.0)[e] == (w.store, w.units),
        p.taken == x.taken && p.tables.batch == x.b && p.tables.pages == x.pages[e],
        rows_named(st.names, x.b.den()),
        input_edge(x.h.0.steps().schema()) == Some(w.edge),
    ensures
        record_batched_requests(x.h.1.steps().step_graph(), st, p, w),
{
    let (h, step_graph, b, t) = (x.h.0, x.h.1.steps().step_graph(), x.b, p.taken);
    let c = p.tables.cells.cells as int;
    lemma_entry_batched_requests(x);
    assert(c > 0 && (t.cells)(w.store) == c) by {
        reveal(rows_sent);
        reveal(cells_taken_match_block);
        h.lemma_stores();
        assert(h.chain_stores()[e].size > 0);
        lemma_store_place(h.chain_stores(), e);
    }
    assert forall|s: int| 0 <= s < t.requests.len() implies (#[trigger] t.requests[s]).old
        == b.requests@[s].old && t.requests[s].chain.len() == b.requests@[s].old
        + b.requests@[s].count by {
        assert(entry_batched_request(x, s));
        reveal(entry_batched_request);
    }
    assert forall|s: int|
        0 <= s < t.requests.len() && t.requests[s].chain.len()
            > 0 implies #[trigger] row_with_steps(step_graph, st, p, w, s) by {
        assert(entry_batched_request(x, s));
        lemma_batched_request_shown(x, st, p, w, s, e);
    }
    // A batched request without steps is an empty batch entry, which no part names: a linked one
    // has at least one step.
    assert forall|s: int|
        0 <= s < t.requests.len() && t.requests[s].chain.len()
            == 0 implies #[trigger] first_listed_page(p.tables, s) == 0 by {
        if exists|i: int| 0 <= i < x.parts.len() && (#[trigger] x.parts[i]).batch_index == s {
            let i = choose|i: int|
                0 <= i < x.parts.len() && (#[trigger] x.parts[i]).batch_index == s;
            lemma_chain_there(x, i);
            lemma_batched_requests_took(x);
        } else {
            reveal(rows_sent);
            reveal(cells_taken_match_block);
        }
    }
    lemma_record_batched_requests(step_graph, st, p, w);
}

/// Entry `s` of the engine's record is entry `s` of its batch. Linked batched request `i` has its
/// chain in both, and one that no part names has no step.
#[verifier::opaque]
spec fn entry_batched_request<O: OpList, R: StepRule<O>>(
    x: LinkedInvocationContext<O, R>,
    s: int,
) -> bool {
    let (r, e) = (x.taken.requests[s], x.b.requests@[s]);
    &&& r.old == e.old && r.chain.len() == e.old + e.count
    &&& r.chain.len() > 0 ==> r.chain == e.chain@ && exists|i: int|
        0 <= i < x.parts.len() && (#[trigger] x.parts[i]).batch_index == s && r.chain == next_chain(
            x.h.0.steps(),
            x.parts[i].link,
            x.xs[i].steps,
        )
}

/// `entry_batched_request` at the batch index of linked batched request `i`.
proof fn lemma_entry_linked<O: OpList, R: StepRule<O>>(x: LinkedInvocationContext<O, R>, i: int)
    requires
        rows_sent(x),
        0 <= i < x.parts.len(),
    ensures
        entry_batched_request(x, x.parts[i].batch_index as int),
{
    let (h, s) = (x.h.0, x.parts[i].batch_index as int);
    lemma_chain_there(x, i);
    lemma_batched_requests_took(x);
    assert(({
        let e = x.b.requests@[s];
        e.old == x.xs[i].steps.previous_step_count && e.count == x.xs[i].steps.count && e.chain@
            == next_chain(h.steps(), x.parts[i].link, x.xs[i].steps)
    })) by {
        reveal(rows_sent);
        reveal(batch_as);
    }
    reveal(entry_batched_request);
}

/// `entry_batched_request` at a batch index that no part names.
proof fn lemma_entry_free<O: OpList, R: StepRule<O>>(x: LinkedInvocationContext<O, R>, s: int)
    requires
        rows_sent(x),
        0 <= s < x.b.requests@.len(),
        forall|i: int| 0 <= i < x.parts.len() ==> (#[trigger] x.parts[i]).batch_index != s,
    ensures
        entry_batched_request(x, s),
{
    reveal(rows_sent);
    reveal(batch_as);
    lemma_batched_requests_took(x);
    reveal(entry_batched_request);
}

/// **The entry's batched requests are the batch's.**
proof fn lemma_entry_batched_requests<O: OpList, R: StepRule<O>>(x: LinkedInvocationContext<O, R>)
    requires
        rows_sent(x),
    ensures
        x.taken.requests.len() == x.b.requests@.len() && x.b.wf(),
        forall|s: int| 0 <= s < x.b.requests@.len() ==> #[trigger] entry_batched_request(x, s),
{
    lemma_batched_requests_took(x);
    assert(x.taken.requests.len() == x.b.requests@.len() && x.b.wf()) by {
        reveal(rows_sent);
        reveal(batch_as);
    }
    assert forall|s: int| 0 <= s < x.b.requests@.len() implies #[trigger] entry_batched_request(
        x,
        s,
    ) by {
        if exists|i: int| 0 <= i < x.parts.len() && (#[trigger] x.parts[i]).batch_index == s {
            let i = choose|i: int|
                0 <= i < x.parts.len() && (#[trigger] x.parts[i]).batch_index == s;
            lemma_entry_linked(x, i);
        } else {
            lemma_entry_free(x, s);
        }
    }
}

/// **The block of record `k` names the cells that the record took.** `m`: what the block was
/// checked for.
pub(in crate::execution_state) proof fn lemma_cells_sent<O: OpList, R: StepRule<O>, U>(
    x: LinkedInvocationContext<O, R>,
    y: Written<U>,
    m: InvocationCheckInputs,
    k: int,
)
    requires
        rows_sent(x),
        m.cells.len() > 0 ==> {
            &&& m.batch == Some(x.b) && m.pages == x.pages && 0 <= k < y.taken.len()
            &&& plan_cells_match_stores(x.h.0.chain_stores(), m.cells) && y.chain == chain_of(x.h.0)
        },
        k < y.taken.len() ==> y.taken[k] == x.taken,
        y.step_graph == x.h.1.steps().step_graph() && input_edge(x.h.0.steps().schema()) == Some(
            y.edge,
        ),
        rows_named(y.lists.2[k].names, x.b.den()),
        // The record's own steps are numbered after all that were linked before it.
        forall|z: StepId| #[trigger]
            y.lists.2[k].steps.contains(z) ==> x.h.0.steps().step_graph().steps.len() <= z.0,
    ensures
        cells_named(y, m, k),
{
    if m.cells.len() > 0 {
        lemma_entry_batched_requests(x);
        let t = y.taken[k];
        assert forall|s: int|
            0 <= s < t.requests.len() && (#[trigger] t.requests[s]).chain.len()
                > 0 implies t.requests[s].chain.last().0 < y.step_graph.steps.len() by {
            assert(entry_batched_request(x, s));
            reveal(entry_batched_request);
            let i = choose|i: int|
                0 <= i < x.parts.len() && (#[trigger] x.parts[i]).batch_index == s
                    && t.requests[s].chain == next_chain(
                    x.h.0.steps(),
                    x.parts[i].link,
                    x.xs[i].steps,
                );
            lemma_chain_there(x, i);
        }
        assert forall|s: int, i: int|
            0 <= s < t.requests.len() && 0 <= i
                < t.requests[s].old implies !y.lists.2[k].steps.contains(
            #[trigger] t.requests[s].chain[i],
        ) by {
            assert(entry_batched_request(x, s));
            reveal(entry_batched_request);
            let n = choose|n: int|
                0 <= n < x.parts.len() && (#[trigger] x.parts[n]).batch_index == s
                    && t.requests[s].chain == next_chain(
                    x.h.0.steps(),
                    x.parts[n].link,
                    x.xs[n].steps,
                );
            lemma_entry_linked(x, n);
            assert(x.xs[n].steps.previous_step_count == t.requests[s].old) by {
                reveal(rows_sent);
                reveal(batch_as);
            }
            lemma_older_linked(x, n, i);
        }
        reveal(plan_cells_match_stores);
        assert(t.leaves) by {
            reveal(rows_sent);
            reveal(cells_taken_match_block);
        }
        assert forall|e: int| 0 <= e < y.chain.len() implies record_batched_requests(
            y.step_graph,
            bare(y.lists.2[k]),
            PagedInvocation { tables: judged_at(m, e), taken: t },
            PagedRun {
                records: Seq::empty(),
                store: (#[trigger] y.chain[e]).0,
                units: y.chain[e].1,
                edge: y.edge,
            },
        ) by {
            let p = PagedInvocation { tables: judged_at(m, e), taken: t };
            assert(m.cells[e].at.cells == x.h.0.chain_stores()[e].size);
            lemma_store_batched_requests(
                x,
                bare(y.lists.2[k]),
                p,
                PagedRun {
                    records: Seq::empty(),
                    store: y.chain[e].0,
                    units: y.chain[e].1,
                    edge: y.edge,
                },
                e,
            );
        }
    }
}

} // verus!
