//! **No step in flight names a page into which a copy back writes** (`lemma_back_owes_none`): each
//! step before the copy that lists the page was collected before the copy went. And none names the
//! unit into which the copy brings a state (`lemma_back_owes_no_state`). So every end that the copy
//! has to wait for was seen (`pages_seen::shared_records_seen`), for the pages and for the states.
//!
//! This follows from the pools (`RequestSlotPages::lemma_fills_own`): the page belongs to the
//! request alone, it was free when the request got it, and no batched request of a step went from
//! the request's slot since. So of the records that are not over, only copies list it. This file
//! shows what the log says of a record that is no copy, and in which page the copy's numbers write.
//!
//! The older pages of the request's text are not among these: the copy's batched request lists
//! them, and the copy neither reads nor writes them (`pages_named::named_by`). The step that wrote
//! one may still run.
//!
//! One case is refused: a step of the same request between the time that the request was taken and
//! the copy.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use super::{
    clauses::{watermark_right, written_right},
    restored_by_record::{restore_fits, left_there, took, unit_of_cache},
    copies_written::{copies_right, copy_fits, said_of, CopiesKept},
    offload_has_no_writers::lemma_state_collected,
    own_state_restored::restored_state_left,
    pages_named::{
        restores_page, is_copying, named_by, own_store, own_unit, row_lies, said_from, takes_out,
        named_to_read, written_by,
    },
    pages_seen::{shared_records_seen, share_page},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    concurrent_copies::PageAt,
    control::OpList,
    control::prefix_cache::transfers::{
        copy_was_restored,
        took::{
            lemma_list_longer, lemma_move_of_state, lemma_new_of_row, restore_fills_only_item,
            restore_record_accesses,
        },
        RestoreContents,
    },
    page_restore::page_came,
    sources::has_new,
    path::open::{
        copies::{CopyPlanContext, CopyOpened},
        copies_say::{lemma_back_leaves_at, lemma_back_numbers},
        offload_plans::{restores_one, RestorePlan},
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    unit_restore::unit_named,
    store_driver::{lemma_one_left, records_longer, RestoredStateAt, SaidWords},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    moved::CopiedPages, states_seen::units_since, RequestSlotPages,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cell_log::takes,
    cells::{lemma_one_run, CellHistory, CellStep},
    origins::{StoreCell, InvocationCellUse},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::AssertData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restore_params::{restore_params_are, finds_at},
    page_copies::{position_by_param_only, lemma_says_number, page_by_params, says_page, CopyAt},
    recurrent_state_copies::state_by_params,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ParamId;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_multiples_vanish, lemma_fundamental_div_mod_converse},
    mul::lemma_mul_is_commutative,
};
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

/// A plan that brings something back finds nothing on the GPU by its record's numbers.
proof fn lemma_restore_reads_no_device_page(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    of: Option<int>,
    y: int,
)
    requires
        restores_one(x, p, b, of) && 0 <= y < x.raw.plans@[b.plan as int].entry@.len(),
    ensures
        !page_by_params(x.raw.plans@[b.plan as int].entry@[y]) && !state_by_params(
            x.raw.plans@[b.plan as int].entry@[y],
        ),
{
    lemma_back_leaves_at(x, p, b, of);
    let a = x.raw.plans@[b.plan as int].entry@[y];
    reveal(restore_params_are);
    reveal(finds_at);
    reveal(position_by_param_only);
    reveal(page_by_params);
    reveal(state_by_params);
}

/// Page `u` of the pools that copy `k` names is one into which its batched request brings a new
/// step.
proof fn lemma_names_what_comes<O: OpList, R: StepRule<O>>(
    z: CopiesKept,
    k: int,
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    u: PageAt,
)
    requires
        copies_right(z) && is_copying(z, k) && z.taken == now.taken() && copy_was_restored(
            old,
            now,
            c,
            (k + 1) as u64,
        ) && 0 <= k < u64::MAX,
        old.pages().sizes().len() == old.pages().stores().count(),
        u.0 >= 0 && u.1 >= 0 && named_by(z, k).contains(u) && !takes_out(z, k, u),
    ensures
        row_lies(z, k, u, true),
{
    lemma_list_longer(old, now, c, (k + 1) as u64);
    let t = took(z, k);
    assert(t == restore_record_accesses(old.pages(), c));
    assert(t.requests.len() == 1);
    assert(!own_unit(z, k, u, false));
    if !row_lies(z, k, u, true) {
        assert(restores_page(z, k, u));
        let e = said_of(z.records[k]);
        let (a, i, b) = choose|a: AssertData, i: int, b: CopyAt|
            0 <= i < z.caches.len() && #[trigger] says_page(z.raw, e.plan, a, z.caches[i], b) && u
                == (z.chain[z.of[i]].0, e.ints[ParamId(b.device_unit as nat)]);
        assert(restore_fits(z, k, e)) by {
            reveal(copies_right);
            reveal(copy_fits);
            assert(z.kinds[k] is Copies);
        }
        let p = choose|p: int| #[trigger] page_came(e, unit_of_cache(z, i), b, t, p);
        assert(page_came(e, unit_of_cache(z, i), b, t, p)) by {
            reveal(restore_fits);
        }
        reveal(page_came);
        let size = unit_of_cache(z, i).cells;
        let x = p * size;
        // The page came for the batched request, so its first position is a new one there.
        assert((t.unit)(u.0, 0, p) == u.1);
        assert(0 < size) by {
            reveal(unit_named);
        }
        assert(t.is_new_step(0, x));
        lemma_div_multiples_vanish(p, size);
        lemma_mul_is_commutative(p, size);
        lemma_fundamental_div_mod_converse(x, size, p, 0);
        let at = StoreCell { store: u.0, unit: u.1, cell: 0 };
        assert(t.lies(0, x, at));
        assert(row_lies(z, k, u, true));
    }
}

/// A listed record that is no copy and has a batched request says so in the log.
proof fn lemma_steps_say<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, j: int)
    requires
        s.holds() && 0 <= j < s.kinds@.len() && j < s.handle.taken().len() && !(
        s.kinds@[j] is Copies) && s.handle.taken()[j].requests.len() > 0,
    ensures
        !s.handle.taken()[j].is_copy,
{
    let x = s.written();
    assert(written_right(x)) by {
        reveal(ExecutionState::state_holds);
    }
    reveal(written_right);
    assert(x.kinds[j] == s.kinds@[j] && x.taken[j] == s.handle.taken()[j]);
}

/// **The copy went after every step that names what it writes.** `s`: the session before its record
/// `k`; `z`: what the session keeps after it; `c`: what came.
pub(super) proof fn lemma_back_owes_none<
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
    now: EngineHandle<L::Ops, R>,
    z: CopiesKept,
    k: int,
    c: RestoreContents,
    b: RestorePlan,
    of: Option<int>,
)
    requires
        s.holds() && k == s.kinds@.len() && k < u64::MAX && copy_was_restored(
            s.handle,
            now,
            c,
            (k + 1) as u64,
        ),
        z.taken == now.taken() && s.kinds@.is_prefix_of(z.kinds) && is_copying(z, k)
            && copies_right(z),
        restores_one(s.copying.over(), s.copying.plans(), b, of) && z.raw == s.copying.over().raw
            && said_of(z.records[k]).plan == b.plan,
    ensures
        shared_records_seen(z, k, s.collected(), false),
{
    reveal(shared_records_seen);
    let (x, l) = (s.handle.pages(), s.handle.taken());
    s.lemma_engine_inv();
    s.handle.lemma_pages();
    x.lemma_parts();
    lemma_list_longer(s.handle, now, c, (k + 1) as u64);
    assert(s.handle.finished_record_count() <= s.collected()) by {
        reveal(ExecutionState::state_holds);
        reveal(watermark_right);
    }
    assert forall|j: int, u: PageAt|
        0 <= j < k && u.0 >= 0 && !is_copying(z, j) && #[trigger] named_by(z, j).contains(u)
            && named_by(z, k).contains(u) implies j < s.collected() by {
        let t = took(z, j);
        assert(!own_unit(z, j, u, false));
        assert(row_lies(z, j, u, false));
        let (r, y, cell) = choose|r: int, y: int, cell: int|
            0 <= r < t.requests.len() && 0 <= y < t.requests[r].chain.len() && #[trigger] t.lies(
                r,
                y,
                StoreCell { store: u.0, unit: u.1, cell },
            );
        assert(t.lies(r, y, StoreCell { store: u.0, unit: u.1, cell }));
        assert(j < l.len() && z.taken[j] == l[j]);
        assert(!takes_out(z, k, u)) by {
            let es = z.raw.plans@[b.plan as int].entry@;
            assert forall|i: int| 0 <= i < es.len() implies !page_by_params(#[trigger] es[i]) by {
                lemma_restore_reads_no_device_page(s.copying.over(), s.copying.plans(), b, of, i);
            }
        }
        lemma_names_what_comes(z, k, s.handle, now, c, u);
        assert(z.kinds[j] == s.kinds@[j]);
        lemma_steps_say(s, j);
        if s.handle.finished_record_count() <= j {
            assert(l[j] == x.log().taken[j]);
            let (v, w) = (
                took(z, k),
                CopiedPages { q: c.request_slot, pages: c.pages, text: c.text, steps: c.steps },
            );
            assert(v == restore_record_accesses(x, c));
            let (m, n, e) = choose|m: int, n: int, e: int|
                0 <= m < v.requests.len() && 0 <= n < v.requests[m].chain.len()
                    && #[trigger] v.lies(m, n, StoreCell { store: u.0, unit: u.1, cell: e })
                    && v.is_new_step(m, n);
            let to = StoreCell { store: u.0, unit: u.1, cell: e };
            assert(m == 0 && v.is_new_step(0, n) && v.lies(0, n, to));
            // A new step lies in the store alone that a page came for, and so far as the pools
            // count.
            assert(c.page_store == Some(u.0)) by {
                assert(has_new(v, u.0)) by {
                    reveal(has_new);
                }
                lemma_new_of_row(s.handle, now, c, (k + 1) as u64, u.0);
            }
            assert(x.may_fill(c.request_slot) && x.places_for(c.request_slot, c.pages, c.steps))
                by {
                reveal(copy_was_restored);
                reveal(restore_fills_only_item);
                reveal(EngineHandle::goes_on_to);
                // The pools count the steps that came as a machine integer.
                assert(c.steps as usize as int == c.steps);
            }
            assert(x.takes_piece(w).is_new_step(0, n) && x.takes_piece(w).lies(0, n, to));
            x.lemma_fills_own(w, n, to, j, (r, y / (t.cells)(u.0)));
            assert(false);
        }
    }
    assert forall|j: int|
        0 <= j < k && is_copying(z, j) != is_copying(z, k) && #[trigger] share_page(
            z,
            j,
            k,
            false,
        ) implies j < s.collected() by {
        let u = choose|u: PageAt|
            (u.0 < 0) == false && #[trigger] named_by(z, j).contains(u) && named_by(z, k).contains(
                u,
            ) && (written_by(z, j).contains(u) || written_by(z, k).contains(u));
        assert(named_by(z, j).contains(u));
    }
}

/// What a copy back says of the caches is in no store of the library's own.
proof fn lemma_pages_are_no_states<O: OpList, R: StepRule<O>>(
    z: CopiesKept,
    k: int,
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    over: (CopyPlanContext, Seq<Option<CopyOpened>>, RestorePlan, Option<int>),
    u: PageAt,
)
    requires
        copies_right(z) && is_copying(z, k) && z.taken == now.taken() && copy_was_restored(
            old,
            now,
            c,
            (k + 1) as u64,
        ) && 0 <= k < u64::MAX,
        restores_one(over.0, over.1, over.2, over.3) && z.raw == over.0.raw && z.caches
            == over.0.caches && said_of(z.records[k]).plan == over.2.plan,
        u.0 < 0,
    ensures
        !restores_page(z, k, u),
{
    if restores_page(z, k, u) {
        let e = said_of(z.records[k]);
        let (a, i, b) = choose|a: AssertData, i: int, b: CopyAt|
            0 <= i < z.caches.len() && #[trigger] says_page(z.raw, e.plan, a, z.caches[i], b) && u
                == (z.chain[z.of[i]].0, e.ints[ParamId(b.device_unit as nat)]);
        lemma_says_number(z.raw, e.plan, a, z.caches[i], b);
        lemma_back_leaves_at(over.0, over.1, over.2, over.3);
        lemma_back_numbers(over.0, over.1, over.2, over.3);
        assert(over.0.caches[i] == z.caches[i]);
        lemma_list_longer(old, now, c, (k + 1) as u64);
        assert(restore_fits(z, k, e)) by {
            reveal(copies_right);
            reveal(copy_fits);
            assert(z.kinds[k] is Copies);
        }
        reveal(restore_fits);
        let p = choose|p: int| #[trigger] page_came(e, unit_of_cache(z, i), b, took(z, k), p);
        assert(page_came(e, unit_of_cache(z, i), b, took(z, k), p));
        reveal(page_came);
        // A batched request has cells in the stores of pages alone.
        assert((restore_record_accesses(old.pages(), c).cells)(u.0) == 0);
        assert(false);
    }
}

/// **What record `j` names of the library's own stores it named before more records went**: `z` has
/// the histories of `y`, and more records after them.
proof fn lemma_named_before(y: CopiesKept, z: CopiesKept, j: int, u: PageAt)
    requires
        records_longer(y.histories, z.histories) && own_unit(z, j, u, false) && 0 <= j,
        forall|g: int| 0 <= g < y.histories.len() ==> j < (#[trigger] y.histories[g]).records.len(),
        j < y.words.len() && SaidWords::grows(y.words, z.words) && is_copying(y, j) == is_copying(
            z,
            j,
        ),
    ensures
        own_unit(y, j, u, false),
{
    if named_to_read(z, j, u) {
        let (g, i) = choose|g: int, i: int|
            0 <= g && u.0 == own_store(g) && #[trigger] said_from(z.words, j, g, i) == Some(u.1);
        reveal(SaidWords::grows);
        assert(y.words.get(j, g) == z.words.get(j, g));
        assert(said_from(y.words, j, g, i) == Some(u.1));
        assert(named_to_read(y, j, u));
        return;
    }
    let (h, q) = choose|h: int, q: CellStep|
        0 <= h < z.histories.len() && u == (own_store(h), q.0.unit) && (#[trigger] left_there(
            z,
            j,
            h,
        ).leaves(q) || left_there(z, j, h).reads(q));
    assert(left_there(y, j, h) == left_there(z, j, h)) by {
        reveal(records_longer);
        let (a, b) = (y.histories[h], z.histories[h]);
        assert(b == (CellHistory { records: b.records, ..a }) && a.records.is_prefix_of(b.records));
        assert(a.records[j] == b.records[j]);
    }
    assert(y.histories.len() == z.histories.len()) by {
        reveal(records_longer);
    }
    assert(left_there(y, j, h).leaves(q) || left_there(y, j, h).reads(q));
}

/// **The copy also went after every step that names the unit into which a state comes.** `at`:
/// where it comes, if one does. No batched request went from the request slot, so the last user of
/// its unit is over; and a unit keeps the number of a record that is no older than any that was
/// told of it.
pub(super) proof fn lemma_back_owes_no_state<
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
    now: EngineHandle<L::Ops, R>,
    z: CopiesKept,
    k: int,
    c: RestoreContents,
    b: RestorePlan,
    at: Option<RestoredStateAt>,
)
    requires
        s.holds() && s.fault is None && k == s.kinds@.len() && k < u64::MAX && copy_was_restored(
            s.handle,
            now,
            c,
            (k + 1) as u64,
        ) && units_since(s.recurrent_states.seen(), s.handle.pages().units()),
        z.taken == now.taken() && s.kinds@.is_prefix_of(z.kinds) && is_copying(z, k)
            && copies_right(z) && records_longer(s.own.records(), z.histories) && SaidWords::grows(
            s.own.words(),
            z.words,
        ),
        restores_one(s.copying.over(), s.copying.plans(), b, c.page_store) && z.raw
            == s.copying.over().raw && z.caches == s.copying.over().caches && said_of(
            z.records[k],
        ).plan == b.plan,
        restored_state_left(z, k, at) && at is Some == c.recurrent_state is Some && at is Some
            == c.page_store is None,
        at matches Some(at) ==> at.unit == c.moves[0].device_place,
    ensures
        shared_records_seen(z, k, s.collected(), true),
{
    reveal(shared_records_seen);
    let y = s.copied();
    assert(s.own.right() && s.own.recorded_actions().len() == k) by {
        s.lemma_said_len();
    }
    s.own.lemma_records_len();
    assert forall|j: int, u: PageAt|
        0 <= j < k && u.0 < 0 && !is_copying(z, j) && #[trigger] named_by(z, j).contains(u)
            && named_by(z, k).contains(u) implies j < s.collected() by {
        lemma_pages_are_no_states(
            z,
            k,
            s.handle,
            now,
            c,
            (s.copying.over(), s.copying.plans(), b, c.page_store),
            u,
        );
        assert(!takes_out(z, k, u)) by {
            let es = z.raw.plans@[b.plan as int].entry@;
            assert forall|i: int| 0 <= i < es.len() implies !page_by_params(#[trigger] es[i])
                && !state_by_params(es[i]) by {
                lemma_restore_reads_no_device_page(
                    s.copying.over(),
                    s.copying.plans(),
                    b,
                    c.page_store,
                    i,
                );
            }
        }
        // The copy names one unit of these stores: the request's own.
        assert(own_unit(z, k, u, false));
        let (g, p) = choose|g: int, p: CellStep|
            0 <= g < z.histories.len() && u == (own_store(g), p.0.unit) && (#[trigger] left_there(
                z,
                k,
                g,
            ).leaves(p) || left_there(z, k, g).reads(p));
        lemma_one_run(ISet::empty(), ISet::empty());
        reveal(restored_state_left);
        assert(at is Some && g == at->0.store);
        lemma_one_left(at->0.unit, at->0.step);
        assert(u.1 == at->0.unit);
        lemma_move_of_state(s.handle, now, c, (k + 1) as u64);
        assert(s.handle.pages().settled_unit(u.1)) by {
            reveal(copy_was_restored);
            reveal(RequestSlotPages::one_state_came);
            assert(c.moves.last() == c.moves[0]);
        }
        // What the step named it had named before the copy went.
        assert(own_unit(z, j, u, false));
        assert(y.histories == s.own.records());
        assert(y.kinds[j] == z.kinds[j]);
        s.own.lemma_words(j);
        lemma_named_before(y, z, j, u);
        lemma_state_collected(s, s, j, u);
    }
    assert forall|j: int|
        0 <= j < k && is_copying(z, j) != is_copying(z, k) && #[trigger] share_page(
            z,
            j,
            k,
            true,
        ) implies j < s.collected() by {
        let u = choose|u: PageAt|
            (u.0 < 0) == true && #[trigger] named_by(z, j).contains(u) && named_by(z, k).contains(u)
                && (written_by(z, j).contains(u) || written_by(z, k).contains(u));
        assert(named_by(z, j).contains(u));
    }
}

/// **Control: a copy back into a page that a step in flight reads is refused.** The step, record 0,
/// names the page; the copy, record 1, writes it; and the host has seen no end.
proof fn control_read_while_filled(z: CopiesKept, u: PageAt)
    requires
        u.0 >= 0 && !is_copying(z, 0) && is_copying(z, 1) && named_by(z, 0).contains(u)
            && !written_by(z, 0).contains(u) && named_by(z, 1).contains(u) && written_by(
            z,
            1,
        ).contains(u),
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
