//! **What a caller shows of a request before a record copies pages or states of it**
//! (`copied_request_there`), and that a record with these numbers may then be submitted
//! (`lemma_copy_ready`).
//!
//! The caller speaks of places alone: which page of the text lies in which page of the pool, or
//! which unit holds the state after which step. It names no plan, no fact and no layer. The record
//! writes these places at its plan's parameters (`copies::ints_written`), and each fact of the plan
//! uses just such numbers (`copy_numbers::numbers_of`), so all of them are answered at once.
//!
//! What this refuses: a page that another request has; a page of the text in the place of another
//! page; a page that is not full yet; a unit that holds the state of another step.
use super::super::*;
use super::super::copies::{CopiedFrom, CopiedPage};
#[cfg(verus_keep_ghost)]
use super::super::copies::ints_written;
use super::super::copies_written::*;
#[cfg(verus_keep_ghost)]
use super::super::{
    copies_held::{
        lemma_out_of, lemma_declared_offload_held, list_held, out_of, declared_offload_held,
        offload_in_flight,
    },
    offload_has_no_writers::{
        all_settled, lemma_offload_writers_seen, offload_writers_seen, units_settled,
    },
    states_held::{lemma_says_units_held, units_held},
};
#[cfg(verus_keep_ghost)]
use super::super::restored_by_record::{restore_fits, left_there, took};
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
use super::super::steps::propose::CopyOf;
#[cfg(verus_keep_ghost)]
use super::super::steps::propose::{restores_none, copy_named, copy_ready};
use coral_runtime_execution::session::path::open::copies::{CopyPlanContext, CopyOpened};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::{
        counted, in_session::named_run, lemma_runs_no_step, batched_requests_in_step_graph,
        runs_none, staged::ends_staged,
    },
    copied_values_sourced::{numbers_in, page_named, state_named},
    path::{
        groups::lemma_state,
        open::{
            copies::{copy_opened, counts_apart},
            copies_say::{
                lemma_copy_cache, lemma_copy_finds_none, lemma_copy_leaves_none,
                lemma_copy_numbers, lemma_copy_state,
            },
        },
    },
    sources::has_new,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    cell_join::history_below,
    frame_names::{frame_names, lemma_position_names_step},
    served_list::PlacedList,
    staged_facts::{record_params::rows_counted, record_picks::output_count_before},
    store_driver::unit_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{states::state_cells, states_seen::units_since};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::BatchEntry;
#[cfg(verus_keep_ghost)]
use super::copies_read::lemma_stores_len;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::held_ok,
    origins::{no_steps_added, origins_ok, older_steps_held, BatchedRequestChain},
};
use coral_runtime_session_tables::origins::{CellContents, InvocationCellUse};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::per_gpu_counts_hold;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    copy_numbers::{numbers_of, page_at, params_apart, state_at, three},
    restored_unit::by_number,
    page_copies::{lemma_says_number, page_by_params, copies_page_of, says_page},
    recurrent_state_copies::{state_by_params, copies_state_of},
};
use coral_plan_dataflow::{
    copy_numbers::PlanNumbers, page_copies::CopyAt, kept_unit_kind::UnitFacts,
    kept_cache_writes::PagedCacheLayout,
};
use coral_runtime_table_checks::staged_facts::record_params::ParamNames;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::AssertData;
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::{Names, ParamId};
use vstd::prelude::*;

verus! {

/// The request that the pages or states belong to.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
pub(crate) ghost struct RequestShown {
    /// The request: a batch of one batched request that runs no step. Its older steps are what the
    /// record names.
    pub(crate) batch: Batch,
    /// What the cells of the pages hold at this point.
    pub(crate) held: CellContents,
    /// Where the request has its pages: one batched request.
    pub(crate) lies: InvocationCellUse,
}

impl RequestShown {
    /// The request's steps.
    pub(crate) open spec fn chain(self) -> Seq<StepId> {
        self.batch.den()[0].chain
    }
}

/// **The request is one of the run, and each of `pages` lies where it says.** For a page of a store
/// of pages, all its cells hold the steps of that page of the request. For a state, its unit holds
/// the state after the step at position `page`.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn copied_request_there<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    from: CopiedFrom,
    pages: Seq<CopiedPage>,
    request: RequestShown,
) -> bool {
    let (steps, kind, chain) = (
        s.handle.steps(),
        SubmittedAs::Copies(request.batch),
        request.chain(),
    );
    &&& request.batch.wf() && runs_none(request.batch) && batched_requests_in_step_graph(
        steps.step_graph(),
        steps.schema(),
        kind,
    ) && ends_staged(steps.step_graph(), s.links(), kind)
    &&& match from {
        CopiedFrom::Pages { store } => {
            let (x, g, t) = (
                s.handle.chain_stores()[store as int],
                s.handle.chain_stores()[store as int].store.0 as int,
                request.lies,
            );
            &&& store < s.handle.chain_stores().len() && origins_ok(
                s.handle.taken(),
                s.handle.taken().len() as int,
                request.held,
            ) && older_steps_held(request.held, t, g)
            &&& t.requests == seq![BatchedRequestChain { chain, old: chain.len() }] && (t.cells)(g)
                == x.size
            &&& forall|i: int|
                0 <= i < pages.len() ==> (#[trigger] pages[i]).device_place == (t.unit)(
                    g,
                    0,
                    pages[i].page as int,
                ) && pages[i].device_place < x.units && (pages[i].page + 1) * x.size <= chain.len()
        },
        CopiedFrom::States => s.recurrent_states.seen() matches Some(u) && forall|i: int|
            0 <= i < pages.len() ==> (#[trigger] pages[i]).page < chain.len() && (state_cells(u)(
                unit_of(pages[i].device_place as int),
            ) matches Some(p) && chain[pages[i].page as int] == StepId(p as nat)),
    }
}

/// Unit `unit` is one of the library's own store `g`, which holds at least the states `cells`.
pub(in crate::execution_state) open spec fn unit_there<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, g: int, unit: int, cells: CellContents) -> bool {
    &&& 0 <= g < s.own.records().len() && g < s.own.drivers().units().len() && 0 <= unit
        < s.own.drivers().units()[g]
    &&& exists|held: CellContents| #[trigger]
        held_ok(s.own.records()[g], held) && no_steps_added(held, cells)
}

/// **The plan, of which `c` was read, copies out of that store**, with as many positions a page,
/// and each place is one of the store's.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn plan_copies_from_store<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: CopyOpened,
    from: CopiedFrom,
    pages: Seq<CopiedPage>,
) -> bool {
    match from {
        CopiedFrom::Pages { store } => c.store_or_table == store && c.numbers.caches@.len() > 0
            && c.numbers.rows == s.handle.chain_stores()[store as int].size,
        CopiedFrom::States => c.numbers.caches@.len() == 0 && c.numbers.rows == 1 && forall|i: int|
            0 <= i < pages.len() ==> unit_there(
                s,
                c.store_or_table as int,
                (#[trigger] pages[i]).device_place as int,
                state_cells(s.recurrent_states.seen()->0),
            ),
    }
}

/// **So a record of the plan with these numbers may be submitted next.**
pub(in crate::execution_state) proof fn lemma_copy_ready<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: (int, CopyOpened),
    from: CopiedFrom,
    pages: Seq<CopiedPage>,
    request: RequestShown,
    of: CopyOf,
)
    requires
        s.holds() && s.fault is None,
        0 <= c.0 < s.path.view().opened.1.raw.plans@.len() && copy_opened(
            s.copying.over(),
            c.0,
            c.1,
        ),
        copied_request_there(s, from, pages, request) && plan_copies_from_store(
            s,
            c.1,
            from,
            pages,
        ),
        ints_written(c.1.numbers, c.1.rest@, pages, of.ints) && of.batch == request.batch,
        s.path.view().next < u64::MAX && (from is Pages ==> list_held(
            s.handle.pages(),
            offload_in_flight(s.policy.host_cache),
            s.path.view().next as int,
            s.store_of(from),
            pages,
        ) && all_settled(s.handle.pages(), s.store_of(from), pages)),
        from is States ==> units_held(
            s.handle.pages(),
            offload_in_flight(s.policy.host_cache),
            s.path.view().next as int,
            pages,
        ) && units_settled(s.handle.pages(), pages) && units_since(
            s.recurrent_states.seen(),
            s.handle.pages().units(),
        ),
    ensures
        copy_ready(s, c.0, of),
{
    let (p, kind, z) = (s.path.view(), SubmittedAs::Copies(request.batch), s.copied());
    let (k, said, es) = (p.lists.2.len() as int, of.said(c.0), p.opened.1.raw.plans@[c.0].entry@);
    assert(s.state_holds() && s.copying_right()) by {
        s.lemma_copying_right();
    }
    assert(request.batch.wf() && runs_none(request.batch)) by {
        reveal(copied_request_there);
    }
    assert forall|q: nat|
        counted((#[trigger] (named_run(s.session()).param_names)(q)), ints_den(of.ints), kind) by {
        lemma_counts_none(s.copying.over(), c, pages, of, (named_run(s.session()).param_names)(q));
    }
    assert(copy_fits(z, k, said)) by {
        reveal(copy_fits);
        lemma_offload_restores_none(s, c, said);
        assert forall|y: int| 0 <= y < es.len() && page_by_params(#[trigger] es[y]) implies exists|
            n: PageCopyFact,
        | #[trigger]
            page_copied(z, k, said, y, n) by {
            lemma_page_fits(s, c, from, pages, request, of, y);
        }
        assert forall|y: int| 0 <= y < es.len() && state_by_params(#[trigger] es[y]) implies exists|
            n: StateCopyFact,
        | #[trigger]
            state_copied(z, k, said, y, n) by {
            lemma_state_fits(s, c, from, pages, request, of, y);
        }
    }
    assert(restores_none(p.opened.1.raw, c.0)) by {
        lemma_copy_finds_none(s.copying.over(), c.0, c.1);
    }
    lemma_now(s);
    // The plan's numbers name pages of its own store, and of no other.
    assert((c.1.numbers.caches@.len() > 0 <==> from is Pages) && (from is Pages ==> out_of(
        z,
        c.0,
        s.store_of(from),
    ))) by {
        reveal(plan_copies_from_store);
        reveal(copied_request_there);
        if from is Pages {
            lemma_out_of(s, c.0, c.1);
        }
    }
    assert forall|e: int| 0 <= e < z.chain.len() implies 0 <= (#[trigger] z.chain[e]).0 by {
        assert(z.chain[e].0 == s.handle.chain_stores()[e].store.0);
    }
    assert(declared_offload_held(
        z,
        s.handle.pages(),
        offload_in_flight(s.policy.host_cache),
        k,
        said,
        false,
    ) && declared_offload_held(
        z,
        s.handle.pages(),
        offload_in_flight(s.policy.host_cache),
        k,
        said,
        true,
    )) by {
        lemma_declared_offload_held(
            z,
            (s.handle.pages(), offload_in_flight(s.policy.host_cache)),
            (k, s.store_of(from)),
            s.copying.over(),
            c,
            (pages, of.ints),
            said,
        );
        lemma_says_units_held(
            z,
            (s.handle.pages(), offload_in_flight(s.policy.host_cache)),
            k,
            s.copying.over(),
            c,
            (pages, of.ints),
            said,
        );
    }
    assert(offload_writers_seen(z, said, s.collected())) by {
        lemma_offload_writers_seen(
            s,
            s.copying.over(),
            c,
            (s.store_of(from), pages, of.ints),
            said,
        );
    }
    reveal(copied_request_there);
    reveal(copy_named);
    reveal(copy_ready);
}

/// **A record that copies out brings nothing back**: it took no page, and its plan names no place
/// by a number for what it leaves in any of the session's stores.
proof fn lemma_offload_restores_none<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, c: (int, CopyOpened), said: CopySaid)
    requires
        s.state_holds() && s.fault is None && s.copying_right(),
        copy_opened(s.copying.over(), c.0, c.1) && said.plan == c.0,
    ensures
        restore_fits(s.copied(), s.path.view().lists.2.len() as int, said),
{
    let (p, z, x) = (s.path.view(), s.copied(), s.copying.over());
    let (k, n) = (p.lists.2.len() as int, p.opened.1.keys.parts);
    lemma_now(s);
    lemma_copy_leaves_none(x, c.0, c.1);
    assert(z.caches =~= x.caches && z.raw == x.raw && x.state_store_count
        == <L::Kinds as PlacedList>::cells(z.raw, n).len() && forall|g: int| #[trigger]
        (x.state_store_buffers)(g) == <L::Kinds as PlacedList>::cells(z.raw, n)[g]);
    assert forall|g: int| !#[trigger] has_new(took(z, k), g) by {
        reveal(has_new);
    }
    assert forall|a: AssertData, i: int, b: CopyAt|
        0 <= i < z.caches.len() implies !#[trigger] says_page(
        z.raw,
        said.plan,
        a,
        z.caches[i],
        b,
    ) by {
        if says_page(z.raw, said.plan, a, z.caches[i], b) {
            lemma_says_number(z.raw, said.plan, a, z.caches[i], b);
            assert(!by_number(x.raw, c.0, x.caches[i].layout.pool.0));
        }
    }
    assert(own_opened::<L::Kinds, K::Unit>(
        z.raw,
        n,
        s.own.drivers().units(),
        s.own.plans(),
        p.opened.0.spec_plans(),
    ) && s.own.right()) by {
        s.lemma_own_opened();
        s.lemma_own_right();
    }
    assert(z.histories.len() == x.state_store_count) by {
        lemma_stores_len(s);
        <L::Kinds as PlacedList>::lemma_lens(z.raw, n, 0, s.own.drivers().units());
    }
    assert forall|g: int| 0 <= g < z.histories.len() implies #[trigger] (z.came)(
        said,
        g,
        left_there(z, k, g),
    ) by {
        assert(z.histories[g].records.len() == k);
        assert forall|i: int| 0 <= i < (x.state_store_buffers)(g).len() implies !by_number(
            z.raw,
            said.plan,
            #[trigger] <L::Kinds as PlacedList>::cells(z.raw, n)[g][i] as nat,
        ) by {
            assert(!by_number(x.raw, c.0, (x.state_store_buffers)(g)[i] as nat));
        }
        <L::Kinds as PlacedList>::lemma_none_came(z.raw, n, said, s.own.drivers().units(), g);
    }
    reveal(restore_fits);
}

/// The record's numbers say that it runs no step and gives no output.
proof fn lemma_counts_none(
    x: CopyPlanContext,
    c: (int, CopyOpened),
    pages: Seq<CopiedPage>,
    of: CopyOf,
    n: ParamNames,
)
    requires
        copy_opened(x, c.0, c.1) && ints_written(c.1.numbers, c.1.rest@, pages, of.ints),
        of.batch.wf() && runs_none(of.batch),
        n.steps == x.counts.0 && n.picks == x.counts.1 && n.batched_requests == u64::MAX
            && n.buffer_part == u64::MAX,
    ensures
        counted(n, ints_den(of.ints), SubmittedAs::Copies(of.batch)),
{
    let (ks, b) = (c.1.numbers.pages@, of.batch);
    lemma_copy_numbers(x, c.0, c.1);
    lemma_runs_no_step(b);
    b.lemma_batch();
    lemma_none_emits(b);
    assert forall|q: u64|
        (q == n.steps || q == n.picks) && q < of.ints.len() implies #[trigger] of.ints[q as int]
        == 0 by {
        reveal(ints_written);
        if exists|i: int, j: int|
            0 <= i < pages.len() && 0 <= j < 3 && q == #[trigger] three(ks[i])[j] {
            let (i, j) = choose|i: int, j: int|
                0 <= i < pages.len() && 0 <= j < 3 && q == #[trigger] three(ks[i])[j];
            assert(counts_apart(ks[i], x.counts));
            assert(three(ks[i])[0] == ks[i].row && three(ks[i])[1] == ks[i].first && three(ks[i])[2]
                == ks[i].device_unit);
            assert(q == ks[i].row);
        }
    }
    assert(of.ints.len() == c.1.rest@.len()) by {
        reveal(ints_written);
    }
    // No record has so many integers that the largest number of all is the index of one.
    assert(c.1.rest.len() == c.1.rest@.len());
    reveal(rows_counted);
    reveal(per_gpu_counts_hold);
}

/// A batch of one batched request that runs no step gives no output.
pub(in crate::execution_state) proof fn lemma_none_emits(b: Batch)
    requires
        b.wf() && runs_none(b),
    ensures
        output_count_before(b, b.requests@.len() as int) == 0,
{
    assert(b.requests@.len() == 1 && b.requests@[0].count == 0) by {
        reveal(runs_none);
    }
    assert(b.requests@[0].wf()) by {
        reveal(Batch::wf);
    }
    assert(b.requests@[0].emit_count() == 0) by {
        reveal(BatchEntry::wf);
    }
    reveal_with_fuel(output_count_before, 2);
}

/// The numbers of page `i` are at the plan's parameters, and the names give the request's steps by
/// them.
pub(in crate::execution_state) proof fn lemma_page_ints(
    n: PlanNumbers,
    rest: Seq<i64>,
    pages: Seq<CopiedPage>,
    ints: Seq<i64>,
    i: int,
)
    requires
        params_apart(n.pages@, rest.len()) && ints_written(n, rest, pages, ints) && 0 <= i
            < n.pages@.len(),
    ensures
        i < pages.len(),
        ({
            let (k, ints) = (n.pages@[i], ints_den(ints));
            &&& k.row < rest.len() && k.first < rest.len() && k.device_unit < rest.len()
            &&& ints.contains_key(ParamId(k.row as nat)) && ints.contains_key(
                ParamId(k.first as nat),
            ) && ints.contains_key(ParamId(k.device_unit as nat))
            &&& ints[ParamId(k.row as nat)] == 0 && ints[ParamId(k.first as nat)] == pages[i].page
                * n.rows && ints[ParamId(k.device_unit as nat)] == pages[i].device_place
        }),
{
    let t = three(n.pages@[i]);
    assert(t[0] == n.pages@[i].row && t[1] == n.pages@[i].first && t[2] == n.pages@[i].device_unit);
    assert(three(n.pages@[i])[0] < rest.len() && three(n.pages@[i])[1] < rest.len() && three(
        n.pages@[i],
    )[2] < rest.len()) by {
        reveal(params_apart);
    }
    reveal(ints_written);
}

/// The parts of `page_named`, each by itself.
proof fn lemma_names_page(
    ints: IMap<ParamId, int>,
    names: Names,
    c: PagedCacheLayout,
    k: CopyAt,
    store: (int, int),
    t: InvocationCellUse,
    p: int,
)
    requires
        numbers_in(ints, k) && t.requests.len() == 1 && (t.cells)(store.0) == c.rows_per_page && 0
            < c.rows_per_page,
        ints[ParamId(k.row as nat)] == 0,
        0 <= p && ints[ParamId(k.first as nat)] == p * c.rows_per_page,
        (p + 1) * c.rows_per_page <= t.requests[0].old <= t.requests[0].chain.len(),
        ints[ParamId(k.device_unit as nat)] == (t.unit)(store.0, 0, p),
        0 <= ints[ParamId(k.device_unit as nat)] < store.1,
        forall|x: int|
            0 <= x < t.requests[0].old ==> #[trigger] names.contains_key(
                ItemKey { group: 0, index: x },
            ) && names[(ItemKey { group: 0, index: x })] == t.requests[0].chain[x],
    ensures
        page_named(ints, names, c, k, store, t, p),
{
    reveal(page_named);
}

/// Entry fact `y`, about a page.
proof fn lemma_page_fits<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: (int, CopyOpened),
    from: CopiedFrom,
    pages: Seq<CopiedPage>,
    request: RequestShown,
    of: CopyOf,
    y: int,
)
    requires
        s.state_holds() && s.fault is None && s.copying_right(),
        copy_opened(s.copying.over(), c.0, c.1),
        copied_request_there(s, from, pages, request) && plan_copies_from_store(
            s,
            c.1,
            from,
            pages,
        ),
        ints_written(c.1.numbers, c.1.rest@, pages, of.ints) && of.batch == request.batch,
        0 <= y < s.path.view().opened.1.raw.plans@[c.0].entry@.len() && page_by_params(
            s.path.view().opened.1.raw.plans@[c.0].entry@[y],
        ),
    ensures
        exists|n: PageCopyFact| #[trigger]
            page_copied(s.copied(), s.path.view().lists.2.len() as int, of.said(c.0), y, n),
{
    let (p, z, q, n) = (s.path.view(), s.copied(), c.0, c.1.numbers);
    let (dx, k, chain, stores) = (
        p.opened.1.raw,
        p.lists.2.len() as int,
        request.chain(),
        s.handle.chain_stores(),
    );
    assert(numbers_of(dx, q, n) && c.1.rest@.len() == dx.plans@[q].frame.params@.len()) by {
        lemma_copy_numbers(s.copying.over(), q, c.1);
    }
    let w = choose|w: ((int, int), int, int)| #[trigger] page_at(dx, q, y, n, w);
    assert(page_at(dx, q, y, n, w)) by {
        reveal(numbers_of);
        assert(page_by_params(dx.plans@[q].entry@[y]));
    }
    let i = w.2;
    let over = s.copying.over();
    assert(over.caches =~= z.caches && over.cache_tables =~= z.of);
    let j = lemma_copy_cache(over, q, c.1, w.1);
    assert(n.caches@[w.1].rows_per_page == n.rows && 0 < n.rows && params_apart(
        n.pages@,
        c.1.rest@.len(),
    )) by {
        reveal(numbers_of);
    }
    lemma_page_ints(n, c.1.rest@, pages, of.ints, i);
    assert(from is Pages) by {
        reveal(plan_copies_from_store);
    }
    let e = from->store as int;
    let (x, t) = (stores[e], request.lies);
    let store = (x.store.0 as int, x.units as int);
    reveal(plan_copies_from_store);
    reveal(copied_request_there);
    assert(z.chain[e] == store && z.chain.len() == stores.len());
    let m = PageCopyFact {
        serving_entry_fact: w.0,
        cache: j,
        copy_params: n.pages@[i],
        held: request.held,
        request: t,
        page: pages[i].page as int,
    };
    lemma_now(s);
    assert(taken_before(z.taken, k) =~= z.taken);
    let (ints, names) = (ints_den(of.ints), of.said(q).names);
    let b = request.batch.den();
    assert(b.len() == 1 && b[0].wf()) by {
        reveal(runs_none);
        reveal(Batch::wf);
        request.batch.lemma_batch();
    }
    assert(page_named(ints, names, z.caches[j], n.pages@[i], store, t, pages[i].page as int)) by {
        assert forall|r: int| 0 <= r < chain.len() implies #[trigger] names.contains_key(
            ItemKey { group: 0, index: r },
        ) && names[ItemKey { group: 0, index: r }] == chain[r] by {
            lemma_position_names_step(b, StepId(0), 0, r);
        }
        let (c, at, page) = (z.caches[j], n.pages@[i], pages[i].page as int);
        assert(c == n.caches@[w.1].den() && c.rows_per_page == n.rows && x.size == n.rows);
        assert(t.requests.len() == 1 && t.requests[0] == BatchedRequestChain {
            chain,
            old: chain.len(),
        } && (t.cells)(store.0) == c.rows_per_page);
        assert(numbers_in(ints, at) && ints[ParamId(at.row as nat)] == 0 && ints[ParamId(
            at.first as nat,
        )] == page * c.rows_per_page);
        assert((page + 1) * x.size <= chain.len());
        assert((page + 1) * c.rows_per_page <= chain.len());
        assert(ints[ParamId(at.device_unit as nat)] == (t.unit)(store.0, 0, page)
            && pages[i].device_place < store.1);
        lemma_names_page(ints, names, c, at, store, t, page);
    }
    assert(page_copied(z, k, of.said(q), y, m)) by {
        reveal(page_copied);
    }
}

/// What the session keeps of the records so far is of those before the next one.
proof fn lemma_now<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        s.state_holds() && s.fault is None,
    ensures
        s.handle.taken().len() <= s.path.view().lists.2.len() == s.path.view().next,
        forall|g: int|
            0 <= g < s.own.records().len() ==> (#[trigger] s.own.records()[g]).records.len()
                == s.path.view().lists.2.len(),
{
    let (p, d) = (s.path.view(), s.path.startup().served().d());
    assert(path_state(p, d) && numbers_right(s.reads, p, false) && caught_up(
        s.handle,
        s.ran(),
        p.next,
    ) && own_right(s.own, p.next as nat, s.reads.collected() as nat, false)) by {
        s.lemma_path_state_and_numbers();
        s.lemma_caught_up();
        s.lemma_own_right();
    }
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    reveal(numbers_right);
    reveal(caught_up);
    s.own.lemma_records_len();
}

/// Entry fact `y`, about a state.
proof fn lemma_state_fits<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: (int, CopyOpened),
    from: CopiedFrom,
    pages: Seq<CopiedPage>,
    request: RequestShown,
    of: CopyOf,
    y: int,
)
    requires
        s.state_holds() && s.fault is None && s.copying_right(),
        copy_opened(s.copying.over(), c.0, c.1),
        copied_request_there(s, from, pages, request) && plan_copies_from_store(
            s,
            c.1,
            from,
            pages,
        ),
        ints_written(c.1.numbers, c.1.rest@, pages, of.ints) && of.batch == request.batch,
        0 <= y < s.path.view().opened.1.raw.plans@[c.0].entry@.len() && state_by_params(
            s.path.view().opened.1.raw.plans@[c.0].entry@[y],
        ),
    ensures
        exists|n: StateCopyFact| #[trigger]
            state_copied(s.copied(), s.path.view().lists.2.len() as int, of.said(c.0), y, n),
{
    let (p, z, q, n) = (s.path.view(), s.copied(), c.0, c.1.numbers);
    let (dx, k, chain) = (p.opened.1.raw, p.lists.2.len() as int, request.chain());
    let a = dx.plans@[q].entry@[y];
    assert(numbers_of(dx, q, n) && c.1.rest@.len() == dx.plans@[q].frame.params@.len()
        && n.caches@.len() == 0 && (z.store_about)(a) == c.1.store_or_table) by {
        lemma_copy_numbers(s.copying.over(), q, c.1);
        lemma_copy_state(s.copying.over(), q, c.1, y);
    }
    let w = choose|w: ((int, int), UnitFacts, int)| #[trigger] state_at(dx, q, y, n, w);
    assert(state_at(dx, q, y, n, w) && n.rows == 1 && params_apart(n.pages@, c.1.rest@.len())) by {
        reveal(numbers_of);
        assert(state_by_params(dx.plans@[q].entry@[y]));
    }
    let (i, g) = (w.2, c.1.store_or_table as int);
    lemma_page_ints(n, c.1.rest@, pages, of.ints, i);
    assert(from is States) by {
        reveal(plan_copies_from_store);
    }
    let cells = state_cells(s.recurrent_states.seen()->0);
    let (device_place, at) = (pages[i].device_place as int, pages[i].page as int);
    assert(unit_there(s, g, device_place, cells)) by {
        reveal(plan_copies_from_store);
    }
    let held = choose|held: CellContents| #[trigger]
        held_ok(s.own.records()[g], held) && no_steps_added(held, cells);
    assert(at < chain.len() && (cells(unit_of(device_place)) matches Some(v) && chain[at] == StepId(
        v as nat,
    ))) by {
        reveal(copied_request_there);
    }
    assert(held(unit_of(device_place)) == cells(unit_of(device_place))) by {
        reveal(no_steps_added);
    }
    lemma_now(s);
    assert(z.histories[g].records.take(k) =~= z.histories[g].records);
    assert(history_below(z.histories[g], k) == z.histories[g]);
    let (ints, names, b) = (ints_den(of.ints), of.said(q).names, request.batch.den());
    assert(b.len() == 1 && b[0].wf()) by {
        reveal(copied_request_there);
        reveal(runs_none);
        reveal(Batch::wf);
        request.batch.lemma_batch();
    }
    lemma_position_names_step(b, StepId(0), 0, at);
    let m = StateCopyFact { serving_entry_fact: w.0, f: w.1, copy_params: n.pages@[i], held };
    assert(state_named(ints, names, n.pages@[i], z.units[g], held)) by {
        reveal(state_named);
    }
    assert(state_copied(z, k, of.said(q), y, m)) by {
        reveal(state_copied);
    }
}

} // verus!
