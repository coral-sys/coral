//! **A page or a state that a copy takes out has no writer in flight** (`offload_writers_seen`):
//! each record that writes what the copy names was collected before the copy went out. This is
//! `seen_before_shared` for the pairs of a step and a later copy out, so a copy may run on the copy
//! stream, on a queue of its own.
//!
//! The pools say it of each page that they let go (`RequestSlotPages::settled`,
//! `coral_runtime_execution::session::control::prefix_cache::transfers::offload_list_valid`): a
//! page goes only once the last record that was launched when the prefix cache got it is over, and
//! from then on nobody writes it. Here it is said by the records' own numbers: the copy names no
//! page but those of its list (`lemma_offload_writers_seen`), and no record is over that was not
//! collected.
//!
//! For a state the units say it (`RequestSlotPages::settled_unit`): each unit keeps the number of
//! the last record that used it. Which records left a state there is read off the histories of the
//! library's own stores (`states_stamped`).
//!
//! A request that reads the page while the copy runs, or begins after the state, is let in, since
//! nobody writes. These cases are refused: a copy that takes a page whose step still runs, or the
//! state that the last step in flight leaves.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::copies::CopiedPage;
#[cfg(verus_keep_ghost)]
use super::{
    clauses::{
        own_followed, own_stores_match_records, said_as, store_batch, telling, watermark_right,
    },
    copies::ints_written,
    restored_by_record::{restore_fits, left_there, took, unit_of_cache},
    copies_held::out_of,
    copies_written::{copies_go_on, copies_right, copy_fits, said_of, CopiesKept, CopySaid},
    pages_seen::{lemma_named_stay, shared_records_seen, share_page},
    states_held::no_unit,
    pages_named::{
        restores_page, is_copying, named_by, own_store, own_unit, row_lies, said_from, says_out,
        takes_out, named_to_read, written_by,
    },
    proved::copies_fit::lemma_page_ints,
};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    concurrent_copies::PageAt,
    page_restore::page_came,
    path::open::{
        copies::{copy_opened, CopyPlanContext, CopyOpened},
        copies_say::{lemma_copy_numbers, lemma_copy_state},
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    batch_named, tells, cells_of_actions, untouched, RequestStores, SaidWords, StoreDrivers,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    states_seen::{stamps_rise, units_since},
    states_stamped::{lemma_named_stamped, lemma_told_stamped},
    RequestSlotPages,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::{lemma_one_run, CellStep},
    origins::{StoreCell, InvocationCellUse},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::AssertData;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    copy_numbers::{numbers_of, page_at, state_at},
    page_copies::{lemma_device_page_one_place, page_by_params, copies_page_of, says_page, CopyAt},
    recurrent_state_copies::{lemma_device_state_one_place, state_by_params, copies_state_of},
    kept_unit_kind::UnitFacts,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ParamId;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::told::told_batch;
use vstd::prelude::*;

verus! {

/// **Each writer of a page or a state that a record which says `s` copies out is one of the first
/// `seen` records**: `pages_seen::shared_records_seen` of a copy out. It is asked before the record
/// goes out, so it holds also for one that fails while it is submitted.
#[verifier::opaque]
pub(crate) open spec fn offload_writers_seen(z: CopiesKept, s: CopySaid, seen: nat) -> bool {
    forall|j: int, u: PageAt|
        0 <= j < z.kinds.len() && !is_copying(z, j) && #[trigger] written_by(z, j).contains(u)
            && #[trigger] says_out(z, s, u) ==> j < seen
}

/// The pages of the list are settled in the pools, in store `k`, which the copy is from. The caller
/// that submits the record shows this. Nothing is said of a page of another store with that number.
pub(crate) open spec fn all_settled(x: RequestSlotPages, k: int, pages: Seq<CopiedPage>) -> bool {
    forall|i: int| 0 <= i < pages.len() ==> x.settled(k, (#[trigger] pages[i]).device_place as int)
}

/// The units of a list of states are settled: nobody has used one of them since its last record
/// ended.
pub(crate) open spec fn units_settled(x: RequestSlotPages, list: Seq<CopiedPage>) -> bool {
    forall|i: int| 0 <= i < list.len() ==> x.settled_unit((#[trigger] list[i]).device_place as int)
}

/// So `offload_writers_seen` holds for a plan's own numbers, which name no page and no unit but
/// those of the list. `list`: the store of the pages, the pages, and the record's integers.
pub(super) proof fn lemma_offload_writers_seen<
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
    over: CopyPlanContext,
    c: (int, CopyOpened),
    list: (int, Seq<CopiedPage>, Seq<i64>),
    said: CopySaid,
)
    requires
        s.holds() && copy_opened(over, c.0, c.1) && over.raw == s.copied().raw && 0 <= c.0
            < over.raw.plans@.len(),
        ints_written(c.1.numbers, c.1.rest@, list.1, list.2) && said.plan == c.0 && said.ints
            == ints_den(list.2),
        c.1.numbers.caches@.len() > 0 ==> all_settled(s.handle.pages(), list.0, list.1) && out_of(
            s.copied(),
            c.0,
            list.0,
        ),
        // A plan that copies no page copies states.
        c.1.numbers.caches@.len() == 0 ==> units_settled(s.handle.pages(), list.1) && units_since(
            s.recurrent_states.seen(),
            s.handle.pages().units(),
        ),
    ensures
        offload_writers_seen(s.copied(), said, s.collected()),
{
    reveal(offload_writers_seen);
    let (z, q, m) = (s.copied(), c.0, c.1.numbers);
    let (k, pages, ints) = list;
    let es = z.raw.plans@[q].entry@;
    lemma_copy_numbers(over, q, c.1);
    reveal(numbers_of);
    reveal(out_of);
    assert forall|j: int, u: PageAt|
        0 <= j < z.kinds.len() && !is_copying(z, j) && #[trigger] written_by(z, j).contains(u)
            && #[trigger] says_out(z, said, u) implies j < s.collected() by {
        if exists|y: int, of: (int, int), i: int, at: CopyAt|
            0 <= y < es.len() && page_by_params(es[y]) && 0 <= i < z.caches.len() && i < z.of.len()
                && 0 <= z.of[i] < z.chain.len() && #[trigger] copies_page_of(
                z.raw,
                (said.plan, y),
                of,
                z.caches[i],
                at,
            ) && u == (z.chain[z.of[i]].0, said.ints[ParamId(at.device_unit as nat)]) {
            let (y, of, i, at) = choose|y: int, of: (int, int), i: int, at: CopyAt|
                0 <= y < es.len() && page_by_params(es[y]) && 0 <= i < z.caches.len() && i
                    < z.of.len() && 0 <= z.of[i] < z.chain.len() && #[trigger] copies_page_of(
                    z.raw,
                    (said.plan, y),
                    of,
                    z.caches[i],
                    at,
                ) && u == (z.chain[z.of[i]].0, said.ints[ParamId(at.device_unit as nat)]);
            assert(copies_page_of(z.raw, (said.plan, y), of, z.caches[i], at));
            let w = choose|w: ((int, int), int, int)| #[trigger] page_at(z.raw, q, y, m, w);
            assert(page_at(z.raw, q, y, m, w));
            lemma_device_page_one_place(
                z.raw,
                (q, y),
                (of, z.caches[i], at),
                (w.0, m.caches@[w.1].den(), m.pages@[w.2]),
            );
            lemma_page_ints(m, c.1.rest@, pages, ints, w.2);
            assert(z.chain[z.of[i]].0 == k);
            assert(u == (k, pages[w.2].device_place as int));
            assert(s.handle.pages().settled(k, pages[w.2].device_place as int));
            assert(!own_unit(z, j, u, true));
            assert(row_lies(z, j, u, true));
            lemma_writer_collected(s, z, j, u);
        } else {
            let (y, of, f, at) = choose|y: int, of: (int, int), f: UnitFacts, at: CopyAt|
                0 <= y < es.len() && state_by_params(es[y]) && #[trigger] copies_state_of(
                    z.raw,
                    (said.plan, y),
                    of,
                    f,
                    at,
                ) && 0 <= (z.store_about)(es[y]) && u == (
                    own_store((z.store_about)(es[y])),
                    said.ints[ParamId(at.device_unit as nat)],
                );
            assert(copies_state_of(z.raw, (said.plan, y), of, f, at));
            lemma_copy_state(over, q, c.1, y);
            let w = choose|w: ((int, int), UnitFacts, int)| #[trigger] state_at(z.raw, q, y, m, w);
            assert(state_at(z.raw, q, y, m, w));
            lemma_device_state_one_place(z.raw, (q, y), (of, f, at), (w.0, w.1, m.pages@[w.2]));
            lemma_page_ints(m, c.1.rest@, pages, ints, w.2);
            assert(u.0 < 0 && u.1 == pages[w.2].device_place);
            assert(s.handle.pages().settled_unit(pages[w.2].device_place as int));
            assert(!row_lies(z, j, u, true));
            assert(own_unit(z, j, u, false)) by {
                let (g, p) = choose|g: int, p: CellStep|
                    0 <= g < z.histories.len() && u == (own_store(g), p.0.unit)
                        && #[trigger] left_there(z, j, g).leaves(p);
                assert(left_there(z, j, g).leaves(p));
            }
            lemma_state_collected(s, s, j, u);
        }
    }
}

/// **And once the record is on the list there is no end that it should have waited for.** `x`: what
/// the session kept before it, `y`: after it. It is record `n`, says `s`, has no batched request in
/// the pages and did nothing in the library's own stores.
pub(crate) proof fn lemma_out_owes_none(
    x: CopiesKept,
    y: CopiesKept,
    n: int,
    s: CopySaid,
    seen: nat,
    own: bool,
)
    requires
        copies_go_on(x, y) && n == x.kinds.len() && n < y.kinds.len() && is_copying(y, n)
            && copies_right(y) && took(y, n).requests.len() == 0,
        said_of(y.records[n]) == s && offload_writers_seen(x, s, seen) && no_unit(y, n),
    ensures
        shared_records_seen(y, n, seen, own),
{
    reveal(shared_records_seen);
    reveal(offload_writers_seen);
    reveal(no_unit);
    assert forall|j: int|
        0 <= j < n && is_copying(y, j) != is_copying(y, n) && #[trigger] share_page(
            y,
            j,
            n,
            own,
        ) implies j < seen by {
        let u = choose|u: PageAt|
            (u.0 < 0) == own && #[trigger] named_by(y, j).contains(u) && named_by(y, n).contains(u)
                && (written_by(y, j).contains(u) || written_by(y, n).contains(u));
        lemma_no_rows_restore_none(y, n, u);
        assert(!row_lies(y, n, u, false) && !row_lies(y, n, u, true) && !own_unit(y, n, u, false)
            && !own_unit(y, n, u, true));
        assert(takes_out(y, n, u) && written_by(y, j).contains(u));
        lemma_named_stay(x, y, j);
        assert(says_out(x, s, u)) by {
            reveal(copies_go_on);
        }
        assert(written_by(x, j).contains(u) && !is_copying(x, j) && 0 <= j < x.kinds.len());
    }
}

/// The writer of a page that is settled was collected.
proof fn lemma_writer_collected<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, z: CopiesKept, j: int, u: PageAt)
    requires
        s.holds() && z.taken == s.handle.taken() && s.handle.pages().settled(u.0, u.1),
        0 <= j && row_lies(z, j, u, true),
    ensures
        j < s.collected(),
{
    let t = took(z, j);
    let (r, x, cell) = choose|r: int, x: int, cell: int|
        0 <= r < t.requests.len() && 0 <= x < t.requests[r].chain.len() && #[trigger] t.lies(
            r,
            x,
            StoreCell { store: u.0, unit: u.1, cell },
        ) && t.is_new_step(r, x);
    assert(t.requests.len() > 0 && j < z.taken.len());
    let at = StoreCell { store: u.0, unit: u.1, cell };
    assert(t.writes(at)) by {
        reveal(InvocationCellUse::writes);
        assert(t.is_new_step(r, x) && t.lies(r, x, at));
    }
    assert(s.handle.finished_record_count() <= s.collected()) by {
        reveal(ExecutionState::state_holds);
        reveal(watermark_right);
    }
    reveal(coral_runtime_request_state::request_cells::RequestSlotPages::settled);
    assert(s.handle.pages().log().taken[j].writes(at));
}

/// A record that has no batched request in the pages brings none back.
proof fn lemma_no_rows_restore_none(z: CopiesKept, k: int, u: PageAt)
    requires
        copies_right(z) && is_copying(z, k) && took(z, k).requests.len() == 0,
    ensures
        !restores_page(z, k, u),
{
    reveal(copies_right);
    reveal(copy_fits);
    reveal(restore_fits);
    reveal(page_came);
    let s = said_of(z.records[k]);
    assert(copy_fits(z, k, s));
    if restores_page(z, k, u) {
        let (a, i, b) = choose|a: AssertData, i: int, b: CopyAt|
            0 <= i < z.caches.len() && #[trigger] says_page(z.raw, s.plan, a, z.caches[i], b) && u
                == (z.chain[z.of[i]].0, s.ints[ParamId(b.device_unit as nat)]);
        let p = choose|p: int| #[trigger] page_came(s, unit_of_cache(z, i), b, took(z, k), p);
        assert(page_came(s, unit_of_cache(z, i), b, took(z, k), p));
    }
}

/// What record `j` left in the library's own store `g` is what it said there. A record that said
/// nothing left nothing.
pub(super) proof fn lemma_left_said<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(now: ExecutionState<'a, P, L, R, F, B, K, W>, j: int, g: int, p: CellStep)
    requires
        now.holds() && 0 <= j && 0 <= g < now.copied().histories.len() && (left_there(
            now.copied(),
            j,
            g,
        ).leaves(p) || left_there(now.copied(), j, g).reads(p)),
    ensures
        j < now.own.recorded_actions().len(),
        now.own.recorded_actions()[j] matches Some(x) && left_there(now.copied(), j, g)
            == <DriverListOf<L> as StoreDrivers>::lists(x)[g] && <DriverListOf<
            L,
        > as StoreDrivers>::lists(x).len() == now.copied().histories.len(),
{
    assert(now.own.right()) by {
        reveal(ExecutionState::state_holds);
    }
    now.own.lemma_found();
    reveal(tells);
    let h = now.own.records();
    lemma_one_run(ISet::empty(), ISet::empty());
    assert(left_there(now.copied(), j, g) != untouched());
    assert(h[g].records.len() == now.own.recorded_actions().len());
    assert(h[g].records[j] == cells_of_actions::<DriverListOf<L>>(
        now.own.recorded_actions()[j],
        g,
    ));
}

/// **A record was collected if it left a state in a settled unit, read one there, or named the unit
/// as one that a batched request reads.** The unit's number is no lower than that of any record
/// that was told of it, and the units kept it since the session's store saw them. `s`: the session
/// before the copy's record, `now`: after it.
pub(super) proof fn lemma_state_collected<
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
    now: ExecutionState<'a, P, L, R, F, B, K, W>,
    j: int,
    u: PageAt,
)
    requires
        s.holds() && now.holds() && now.handle.pages() == s.handle.pages() && units_since(
            now.recurrent_states.seen(),
            now.handle.pages().units(),
        ),
        s.handle.pages().settled_unit(u.1) && 0 <= j < now.copied().kinds.len() && !is_copying(
            now.copied(),
            j,
        ) && own_unit(now.copied(), j, u, false),
    ensures
        j < s.collected(),
{
    let z = now.copied();
    reveal(RequestSlotPages::settled_unit);
    reveal(units_since);
    let (seen, u1) = (now.recurrent_states.seen()->0, now.handle.pages().units()->0);
    assert(own_followed(
        now.own,
        now.recurrent_states,
        now.handle.states_name(),
        now.handle.steps().step_graph().steps.len(),
    )) by {
        reveal(ExecutionState::state_holds);
    }
    assert(s.handle.finished_record_count() <= s.collected()) by {
        reveal(ExecutionState::state_holds);
        reveal(watermark_right);
    }
    assert(seen.at(u.1).used <= u1.at(u.1).used) by {
        reveal(stamps_rise);
    }
    if named_to_read(z, j, u) {
        let (g, i) = choose|g: int, i: int|
            0 <= g && u.0 == own_store(g) && #[trigger] said_from(z.words, j, g, i) == Some(u.1);
        reveal(SaidWords::are);
        now.own.lemma_words(j);
        assert(z.words.are(j, now.own.words_said(j)) && z.words.get(j, g) is Some);
        assert(now.own.recorded_actions()[j] is Some && z.words.get(j, g) == Some(
            <DriverListOf<L> as RequestStores>::words_of(now.own.recorded_actions()[j]->0)[g],
        ));
        lemma_told_stamped::<DriverListOf<L>>(now.own.recorded_actions(), seen, j, g, i);
        return;
    }
    let (g, p) = choose|g: int, p: CellStep|
        0 <= g < z.histories.len() && u == (own_store(g), p.0.unit) && (#[trigger] left_there(
            z,
            j,
            g,
        ).leaves(p) || left_there(z, j, g).reads(p));
    lemma_left_said(now, j, g, p);
    let (x, plan, units) = (
        now.own.recorded_actions()[j]->0,
        z.records[j].plan as int,
        now.own.drivers().units(),
    );
    assert(own_stores_match_records(
        now.own,
        now.kinds@,
        now.path.view().lists.2,
        telling(now.handle.steps()),
    )) by {
        reveal(ExecutionState::state_holds);
    }
    assert(said_as(now.own, j, z.kinds[j], plan, telling(now.handle.steps()))) by {
        reveal(own_stores_match_records);
    }
    let (batch, keeps) = (
        told_batch(telling(now.handle.steps()), store_batch(z.kinds[j])),
        now.own.keeps(plan),
    );
    assert(batch_named::<DriverListOf<L>>(x, batch, keeps, units));
    assert(g < units.len()) by {
        reveal(batch_named);
    }
    lemma_named_stamped::<DriverListOf<L>>(
        now.own.recorded_actions(),
        seen,
        j,
        (batch, keeps, units),
        g,
        p,
    );
}

/// **Control: a copy that takes a state whose step was not collected yet is refused**: the state
/// after the last step in flight.
proof fn control_running_state(z: CopiesKept, g: int, x: int)
    requires
        0 <= g && !is_copying(z, 0) && is_copying(z, 1) && written_by(z, 0).contains(
            (own_store(g), x),
        ) && named_by(z, 0).contains((own_store(g), x)) && named_by(z, 1).contains(
            (own_store(g), x),
        ),
    ensures
        !shared_records_seen(z, 1, 0, true),
{
    reveal(shared_records_seen);
    if shared_records_seen(z, 1, 0, true) {
        assert(named_by(z, 0).contains((own_store(g), x)));
        assert(share_page(z, 0, 1, true));
    }
}

/// **Control: a copy that takes a page whose step was not collected yet is refused.** The step,
/// record 0, writes the page. The copy, record 1, names it. The host has seen no record end.
proof fn control_running_writer(z: CopiesKept, u: PageAt)
    requires
        u.0 >= 0 && !is_copying(z, 0) && is_copying(z, 1) && written_by(z, 0).contains(u)
            && named_by(z, 0).contains(u) && named_by(z, 1).contains(u),
    ensures
        !shared_records_seen(z, 1, 0, false),
{
    reveal(shared_records_seen);
    if shared_records_seen(z, 1, 0, false) {
        assert(named_by(z, 0).contains(u));
        assert(share_page(z, 0, 1, false));
    }
}

} // verus!
