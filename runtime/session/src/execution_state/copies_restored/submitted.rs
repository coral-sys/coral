//! **What a record that restores a page or a state says of itself is so**
//! (`lemma_restore_submitted_right`), from what the call has in hand when the record went out.
//!
//! There are three parts, each with its own lemma. The record names one batched request, the
//! request's (`lemma_restore_named`). What its plan says by the record's numbers is what came
//! (`lemma_restored_copies_fit`). And each value that it finds in the host's memory was left there
//! by the record that filled the place (`lemma_restore_left`). For the last part the session knows
//! which record filled the place and at which step the page ended (`filled_right`). The step at the
//! end of what comes is that step, and a step has one chain (`lemma_one_chain`), so both records
//! name the same step for each cached position.
//!
//! These cases are refused: a place that another record filled last, since the path says which one
//! did; another page of the right record, which ends at another step; the page at the same
//! positions of another request, since a step has one chain.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::execution_state::{
    restored_by_record::{left_there, unit_of_cache},
    copies_filled::{ends_at, filled_by_copy, filled_right},
    copies_held::takes_none,
    copies_written::{
        CopiesKept, copies_right, restored_values_were_offloaded, copy_fits, CopySaid,
        finds_offloaded_value, has_numbers, row_named, said_of,
    },
    proved::{
        request_named::lemma_request_named,
        copies_kept::with_restore_applied,
        pages_came::{
            restored_steps, lemma_restore_fits, lemma_came_chain, lemma_had_some, says_what_came,
        },
    },
    steps::propose::copy_named,
};
use crate::execution_state::copies_written::OffloadedValue;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::{
        apart_rows::chain_true,
        prefix_cache::transfers::{lemma_one_chain, took::record_names_page},
    },
    names::{
        counted,
        in_session::{kept_for, lemma_ends_lines, named_run},
        named_as, lemma_named_lines, lemma_batched_requests_lines, batched_requests_in_step_graph,
        runs_none,
        staged::{ends_staged, lemma_rows_later},
    },
    path::{
        calls::given::{lemma_later_parts, lemma_pool_units},
        restored_from_slot::restored_from_slot,
        host_cache_slot_table::{restored_from_named_slots, lemma_restored_from_named_slot},
        groups::lemma_state,
        open::{
            copies::{counts_apart, CopyPlanContext, CopyOpened},
            copies_say::{
                lemma_back_finds, lemma_back_leaves_at, lemma_back_numbers, lemma_back_pairs,
                lemma_pairs_by,
            },
            offload_plans::{restores_one, pairs_right, offload_plans_right, OffloadedPage},
        },
        submit::copy::lemma_copy_listed,
    },
    names::in_session::lemma_recorded_lines,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::{Batch, BatchEntry},
    frame_names::{frame_names, lemma_position_names_step, BatchedRequest},
    request_cells::RequestSlotPages,
    staged_facts::{
        record_open::lemma_one_tile,
        record_params::{rows_counted, ParamNames},
    },
    unit_restore::{number_at, unit_key, unit_named, UnitStore},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::per_gpu_counts_hold;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restore_params::{restore_params_are, finds_at, lemma_restore_page_params},
    host_copies::{
        buffer_of, same_copied_value, host_cache_fact, in_piece, leaves_host_value, length_of,
        names_by, page_by, CopyPositionParams,
    },
    restored_unit::by_number,
    page_copies::{
        by_param, position_by_param_only, lemma_says_number, page_by_params, says_page, CopyAt,
    },
    recurrent_state_copies::state_by_params,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, ItemKey, ParamId};
use coral_spec::model::graph::StepId;

verus! {

/// The plan of what was asked.
pub(super) proof fn lemma_plan_asked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, a: Asked) -> (b: RestorePlan)
    requires
        s.restore_matches_host_cache(a),
    ensures
        restores_one(s.copying.over(), s.copying.plans(), b, restored_page_store(a.next))
            && slots_filled_by(b, a.filled_by, a.host_cache_slots@),
        a.plan == b.plan && a.copy_params == b.position_params && a.rest@ == b.rest@
            && a.page_positions == b.positions,
        s.policy.host_cache matches Some(f) && f.filled(
            a.next.kind as int,
            a.next.host_place as int,
        ) == Some(a.filled_by),
{
    reveal(ExecutionState::restore_matches_host_cache);
    let b = choose|b: RestorePlan| #[trigger]
        s.is_restore_plan_for(restored_page_store(a.next), b, a.own) && a.plan == b.plan
            && a.copy_params == b.position_params && a.rest@ == b.rest@ && a.page_positions
            == b.positions && slots_filled_by(b, a.filled_by, a.host_cache_slots@)
            && a.filled_by.step == a.next.step;
    s.lemma_back_reads(restored_page_store(a.next), b, a.own);
    b
}

/// What the call has in hand, in terms of its plan.
pub(super) proof fn lemma_restore_matches_plan<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    now: EngineHandle<L::Ops, R>,
    a: Asked,
    b: RestorePlan,
    c: CopyOf,
    m: RestoreContents,
    record: u64,
)
    requires
        restore_record_as_prepared(old, a, c, m) && copy_was_restored(old.handle, now, m, record),
        restores_one(old.copying.over(), old.copying.plans(), b, restored_page_store(a.next))
            && a.copy_params == b.position_params && a.rest@ == b.rest@ && a.page_positions
            == b.positions,
    ensures
        restore_record_matches_moves(b, c, m),
{
    reveal(restore_record_as_prepared);
    reveal(restore_record_matches_moves);
    lemma_back_numbers(old.copying.over(), old.copying.plans(), b, restored_page_store(a.next));
    reveal(copy_was_restored);
    reveal(EngineHandle::goes_on_to);
}

// ---------------------------------------------------------------- What the record is given
/// **The record as its call wrote it**: its integers are those of what came, and its one batched
/// request is the request up to the last step that comes. The request slot may have further steps,
/// of another store, and the record names none of them.
#[verifier::opaque]
pub(super) open spec fn restore_record_matches_moves(
    b: RestorePlan,
    c: CopyOf,
    m: RestoreContents,
) -> bool {
    &&& c.back == Some(m) && m.moves.len() > 0 && 0 < b.positions <= m.steps <= m.text.len()
    &&& back_ints(
        b.position_params,
        b.rest@,
        m.moves[0].device_place as int,
        m.steps - b.positions,
        c.ints,
    )
    &&& c.batch.wf() && c.batch.den() == seq![
        BatchedRequest { chain: restored_steps(m), first: 0, count: 0, way: None },
    ] && c.batch.held@ == Map::<(nat, nat), StepId>::empty()
}

/// The record's three integers, and the names of the request's steps.
pub(super) proof fn lemma_restore_numbers(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    of: Option<int>,
    c: CopyOf,
    m: RestoreContents,
)
    requires
        restores_one(x, p, b, of) && restore_record_matches_moves(b, c, m),
    ensures
        c.said(b.plan as int).ints.contains_key(ParamId(b.position_params.device_unit as nat))
            && number_at(c.said(b.plan as int), b.position_params.device_unit)
            == m.moves[0].device_place,
        c.said(b.plan as int).ints.contains_key(ParamId(b.position_params.row as nat)) && number_at(
            c.said(b.plan as int),
            b.position_params.row,
        ) == 0,
        c.said(b.plan as int).ints.contains_key(ParamId(b.position_params.first as nat))
            && number_at(c.said(b.plan as int), b.position_params.first) == m.steps - b.positions,
        ({
            let s = c.said(b.plan as int);
            forall|j: int|
                0 <= j < m.steps ==> #[trigger] s.names.contains_key(ItemKey { group: 0, index: j })
                    && s.names[ItemKey { group: 0, index: j }] == m.text[j]
        }),
{
    lemma_restore_names(b, c, m);
    lemma_back_numbers(x, p, b, of);
    reveal(restore_record_matches_moves);
    reveal(back_ints);
    let s = c.said(b.plan as int);
    // Each of the three is a parameter of the plan, and the record's list is as long as the plan's.
    assert(s.ints == ints_den(c.ints) && c.ints.len() == b.rest@.len());
    assert(s.ints.contains_key(ParamId(b.position_params.device_unit as nat)) && number_at(
        s,
        b.position_params.device_unit,
    ) == c.ints[b.position_params.device_unit as int]);
    assert(s.ints.contains_key(ParamId(b.position_params.first as nat)) && number_at(
        s,
        b.position_params.first,
    ) == c.ints[b.position_params.first as int]);
    assert(c.ints[b.position_params.row as int] == b.rest@[b.position_params.row as int]);
    assert(s.ints.contains_key(ParamId(b.position_params.row as nat)) && number_at(
        s,
        b.position_params.row,
    ) == c.ints[b.position_params.row as int]);
    // Each of the three, as it is asked for.
    assert(number_at(s, b.position_params.device_unit) == m.moves[0].device_place);
    assert(number_at(s, b.position_params.row) == 0);
    assert(number_at(s, b.position_params.first) == m.steps - b.positions);
}

/// The record names the steps of the request's text.
proof fn lemma_restore_names(b: RestorePlan, c: CopyOf, m: RestoreContents)
    requires
        restore_record_matches_moves(b, c, m),
    ensures
        ({
            let s = c.said(b.plan as int);
            forall|j: int|
                0 <= j < m.steps ==> #[trigger] s.names.contains_key(ItemKey { group: 0, index: j })
                    && s.names[ItemKey { group: 0, index: j }] == m.text[j]
        }),
{
    reveal(restore_record_matches_moves);
    let (s, d) = (c.said(b.plan as int), c.batch.den());
    assert(d[0].wf()) by {
        c.batch.lemma_batch();
        assert(c.batch.den()[0].wf());
    }
    assert forall|j: int| 0 <= j < m.steps implies #[trigger] s.names.contains_key(
        ItemKey { group: 0, index: j },
    ) && s.names[ItemKey { group: 0, index: j }] == m.text[j] by {
        lemma_position_names_step(d, StepId(0), 0, j);
    }
}

/// None of the three integers counts a batch token or a pick: the record has neither.
proof fn lemma_restore_counts(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    of: Option<int>,
    c: CopyOf,
    m: RestoreContents,
    n: ParamNames,
)
    requires
        restores_one(x, p, b, of) && restore_record_matches_moves(b, c, m) && runs_none(c.batch),
        n.steps == x.counts.0 && n.picks == x.counts.1 && n.batched_requests == u64::MAX
            && n.buffer_part == u64::MAX,
    ensures
        counted(n, ints_den(c.ints), SubmittedAs::Copies(c.batch)),
{
    lemma_back_numbers(x, p, b, of);
    reveal(restore_record_matches_moves);
    reveal(back_ints);
    // No record has so many integers that `u64::MAX` is the number of one.
    assert(b.rest.len() == b.rest@.len());
    coral_runtime_execution::session::names::lemma_runs_no_step(c.batch);
    c.batch.lemma_batch();
    crate::execution_state::proved::copies_fit::lemma_none_emits(c.batch);
    reveal(rows_counted);
    reveal(per_gpu_counts_hold);
}

/// **The record names one batched request of the run, and counts none.**
proof fn lemma_restore_named<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: RestorePlan,
    of: Option<int>,
    c: CopyOf,
    m: RestoreContents,
    record: u64,
)
    requires
        old.state_holds() && restores_one(old.copying.over(), old.copying.plans(), b, of)
            && restore_record_matches_moves(b, c, m) && old.handle.steps().schema().values@.len()
            == 0,
        copy_was_restored(old.handle, new.handle, m, record),
    ensures
        copy_named(old, c),
{
    let kind = SubmittedAs::Copies(c.batch);
    lemma_came_chain(old.handle, new.handle, m, record);
    assert(c.batch.wf() && c.batch.den() == seq![
        BatchedRequest { chain: restored_steps(m), first: 0, count: 0, way: None },
    ] && c.batch.held@ == Map::<(nat, nat), StepId>::empty()) by {
        reveal(restore_record_matches_moves);
    }
    lemma_request_named(old, restored_steps(m), c.batch);
    assert(old.copying_right()) by {
        reveal(ExecutionState::state_holds);
    }
    assert forall|q: nat|
        counted((#[trigger] (named_run(old.session()).param_names)(q)), ints_den(c.ints), kind) by {
        lemma_restore_counts(
            old.copying.over(),
            old.copying.plans(),
            b,
            of,
            c,
            m,
            (named_run(old.session()).param_names)(q),
        );
    }
    reveal(copy_named);
}

// ---------------------------------------------------------------- What came
/// The store of pages of cache `i`: verified startup and the pools name the same one.
proof fn lemma_cache_store<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, i: int)
    requires
        old.state_holds() && 0 <= i < old.copied().caches.len(),
    ensures
        unit_of_cache(old.copied(), i).store == old.copying.over().page_stores[i],
{
    let (p, h, z) = (old.path.view(), old.handle, old.copied());
    assert(path_state(p, old.path.startup().served().d()) && stores_right(
        h,
        p.stores,
        p.opened.0.spec_plans(),
    ) && old.copying_right()) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_pool_units(p, old.path.startup().served().d());
    let (cs, e) = (h.chain_stores(), table_of(p.stores, i));
    assert(chain_at(cs, e, p.stores.1[i])) by {
        reveal(stores_right);
        assert(0 <= i < p.stores.1.len());
    }
    assert(z.of[i] == e && z.chain[e] == (cs[e].store.0 as int, cs[e].units as int));
}

/// **The page of cache `i` that the plan says by the record's numbers is the page that came**, for
/// a cache of the store that the page came for. A cache of another store has no such page: the plan
/// says nothing of it. `at`: that store, and the cache.
proof fn lemma_restore_page<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: RestorePlan,
    c: CopyOf,
    m: RestoreContents,
    record: u64,
    at: (int, int),
)
    requires
        old.state_holds() && restores_one(old.copying.over(), old.copying.plans(), b, Some(at.0))
            && restore_record_matches_moves(b, c, m),
        copy_was_restored(old.handle, new.handle, m, record),
        m.recurrent_state is None && m.page_store == Some(at.0) && old.handle.pages().sizes()[at.0]
            == b.positions,
        0 <= at.1 < old.copied().caches.len() && old.copying.over().page_stores[at.1] == at.0,
    ensures
        record_names_page(
            c.said(b.plan as int),
            unit_of_cache(with_restore_applied(old, new), at.1),
            b.position_params,
            old.handle.pages(),
            m,
        ),
{
    let (g, i) = at;
    let (p, h, x, z) = (
        old.path.view(),
        old.handle,
        old.handle.pages(),
        with_restore_applied(old, new),
    );
    let (s, cs, u) = (c.said(b.plan as int), h.chain_stores(), unit_of_cache(z, i));
    let d = old.path.startup().served().d();
    lemma_restore_numbers(old.copying.over(), old.copying.plans(), b, Some(g), c, m);
    assert(path_state(p, d) && stores_right(h, p.stores, p.opened.0.spec_plans()) && h.inv()
        && old.copying_right()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    lemma_pool_units(p, d);
    let e = table_of(p.stores, i);
    assert(chain_at(cs, e, p.stores.1[i])) by {
        reveal(stores_right);
        assert(0 <= i < p.stores.1.len());
    }
    h.lemma_pages();
    assert(restore_fills_page(x, m, g) && x.inv()) by {
        reveal(copy_was_restored);
        reveal(restore_fills_only_item);
    }
    assert(p.stores.1[i] == g);
    assert(z.of[i] == e && z.chain[e] == (cs[e].store.0 as int, cs[e].units as int));
    assert(cs[e].store.0 == g && u.store == g && u.units == x.stores().store(g).pool().pages());
    assert(old.copying.over().caches =~= z.caches);
    assert(z.caches[i].rows_per_page == b.positions) by {
        lemma_back_leaves_at(old.copying.over(), old.copying.plans(), b, Some(g));
        assert(old.copying.over().caches[i].rows_per_page == b.positions);
    }
    assert(u.cells == x.sizes()[g]);
    lemma_move_of_page(h, new.handle, m, record, g);
    let had = had_in(x, m.request_slot, g);
    lemma_had_some(h, new.handle, m, record, g);
    let device_place = x.page_restore(m.request_slot, m.pages, g, 0).device_place as int;
    assert(m.moves[0].device_place == device_place);
    assert(0 <= device_place < u.units) by {
        reveal(copy_was_restored);
        x.lemma_restore_place_exists(m.request_slot, m.pages, g, 0, m.steps);
    }
    assert(m.steps == had + b.positions);
    assert(unit_named(s, u, b.position_params)) by {
        assert forall|j: int| 0 <= j < u.cells implies s.names.contains_key(
            #[trigger] unit_key(s, b.position_params, j),
        ) by {
            assert(unit_key(s, b.position_params, j) == ItemKey { group: 0, index: had + j });
            assert(s.names.contains_key(ItemKey { group: 0, index: had + j }));
        }
        reveal(unit_named);
    }
    assert forall|j: int| 0 <= j < u.cells implies s.names[#[trigger] unit_key(
        s,
        b.position_params,
        j,
    )] == m.text[had + j] by {
        assert(unit_key(s, b.position_params, j) == ItemKey { group: 0, index: had + j });
        assert(s.names.contains_key(ItemKey { group: 0, index: had + j }));
    }
    reveal(record_names_page);
}

/// **All that the plan says by the record's numbers is what came**, and the record reads nothing on
/// the GPU.
proof fn lemma_restored_copies_fit<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: RestorePlan,
    n: NextRestore,
    c: CopyOf,
    m: RestoreContents,
)
    requires
        old.state_holds() && old.kinds@.len() < u64::MAX,
        restores_one(old.copying.over(), old.copying.plans(), b, restored_page_store(n))
            && restore_record_matches_moves(b, c, m),
        copy_was_restored(old.handle, new.handle, m, (old.kinds@.len() + 1) as u64)
            && copy_matches_next_restore(Some(n), m),
        page_sized(old.handle.pages(), n, b.positions),
        stores_hold_restored(old, new, c.said(b.plan as int)),
    ensures
        copy_fits(with_restore_applied(old, new), old.kinds@.len() as int, c.said(b.plan as int)),
{
    let (z, k, s, x) = (
        with_restore_applied(old, new),
        old.kinds@.len() as int,
        c.said(b.plan as int),
        old.handle.pages(),
    );
    let (d, q, record) = (z.raw, b.plan as int, (old.kinds@.len() + 1) as u64);
    let es = d.plans@[q].entry@;
    assert(old.copying_right()) by {
        reveal(ExecutionState::state_holds);
    }
    let over = old.copying.over();
    assert(over.raw == d && over.caches =~= z.caches);
    lemma_back_leaves_at(over, old.copying.plans(), b, restored_page_store(n));
    reveal(page_sized);
    // The store of each cache: the path and the pools name the same one.
    assert forall|i: int| 0 <= i < z.caches.len() implies #[trigger] unit_of_cache(z, i).store
        == over.page_stores[i] by {
        lemma_cache_store(old, i);
    }
    assert(says_what_came(z, k, s, x, m)) by {
        assert forall|a: AssertData, i: int, t: CopyAt|
            0 <= i < z.caches.len() && #[trigger] says_page(
                d,
                q,
                a,
                z.caches[i],
                t,
            ) implies record_names_page(s, unit_of_cache(z, i), t, x, m) by {
            lemma_says_number(d, q, a, z.caches[i], t);
            assert(by_number(d, q, over.caches[i].layout.pool.0) == (m.page_store == Some(
                over.page_stores[i],
            )));
            lemma_restore_page_params(d, q, a, z.caches[i], t, b.position_params);
            lemma_restore_page(old, new, b, c, m, record, (over.page_stores[i], i));
        }
        assert forall|i: int|
            0 <= i < z.caches.len() && m.page_store == Some(
                unit_of_cache(z, i).store,
            ) implies by_number(d, q, (#[trigger] z.caches[i]).layout.pool.0) by {
            assert(by_number(d, q, over.caches[i].layout.pool.0) == (m.page_store == Some(
                over.page_stores[i],
            )));
        }
        assert(s.plan == q && z.raw == d);
        assert forall|g: int| 0 <= g < z.histories.len() implies #[trigger] (z.came)(
            s,
            g,
            left_there(z, k, g),
        ) by {
            reveal(stores_hold_restored);
            lemma_store_holds_restored(z, k, s, g);
        }
        reveal(says_what_came);
    }
    lemma_restore_fits(old, new, m, record, s);
    lemma_back_takes_none(d, q, b.position_params);
    reveal(copy_fits);
}

/// A plan that restores finds what it copies in the host's memory: none of its facts is about a
/// page or a state on the GPU.
proof fn lemma_back_takes_none(d: DeploymentData, q: int, at: CopyAt)
    requires
        restore_params_are(d, q, at),
    ensures
        takes_none(d, q) && forall|y: int|
            0 <= y < d.plans@[q].entry@.len() ==> !page_by_params(#[trigger] d.plans@[q].entry@[y])
                && !state_by_params(d.plans@[q].entry@[y]),
{
    let es = d.plans@[q].entry@;
    assert forall|y: int| 0 <= y < es.len() implies !page_by_params(#[trigger] es[y])
        && !state_by_params(es[y]) by {
        reveal(restore_params_are);
        reveal(finds_at);
        reveal(position_by_param_only);
        reveal(page_by_params);
        reveal(state_by_params);
    }
    reveal(takes_none);
}

/// **What the record left in each of the library's own stores is what its plan says of it**
/// (`StorePlaced::came`). The call that notes the record in the stores shows this
/// (`own_stores_take_restore`).
#[verifier::opaque]
pub(super) open spec fn stores_hold_restored<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    s: CopySaid,
) -> bool {
    all_stores_hold_restored(with_restore_applied(old, new), old.kinds@.len() as int, s)
}

/// The same, stated of the view that the clauses read. The view is one argument here: a view that
/// is written out in parts meets no trigger.
#[verifier::opaque]
pub(super) open spec fn all_stores_hold_restored(z: CopiesKept, k: int, s: CopySaid) -> bool {
    forall|g: int| 0 <= g < z.histories.len() ==> #[trigger] (z.came)(s, g, left_there(z, k, g))
}

/// The same for one store.
proof fn lemma_store_holds_restored(z: CopiesKept, k: int, s: CopySaid, g: int)
    requires
        all_stores_hold_restored(z, k, s) && 0 <= g < z.histories.len(),
    ensures
        (z.came)(s, g, left_there(z, k, g)),
{
    reveal(all_stores_hold_restored);
}

// ---------------------------------------------------------------- Who left it
/// What the session knows of the record that filled the place, in the terms of this file: its
/// chain, and where the page lies in it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
ghost struct Filler {
    /// The steps of the request that it named.
    chain: Seq<StepId>,
    /// The position of the page's first token, and the one after its last token.
    first: int,
    end: int,
}

/// `r` describes the record `by.record`, for a page of `t.1` cached positions that ends where the
/// text `t.0` ends. The record is of the plan and page that `by` says, has all its integers, and
/// its chain has the steps of the text up to the page's end.
#[verifier::opaque]
spec fn fill_record_matches(
    z: CopiesKept,
    plans: Seq<Option<CopyOpened>>,
    by: FilledBy,
    t: (Seq<StepId>, int),
    r: Filler,
) -> bool {
    let (e, c, (text, positions)) = (
        said_of(z.records[by.record as int]),
        plans[by.plan as int]->0,
        t,
    );
    let at = c.numbers.pages@[by.page_index as int];
    &&& e.plan == by.plan && by.page_index < c.numbers.pages@.len() && by.plan < z.raw.plans@.len()
    &&& forall|p: nat| p < c.rest@.len() ==> #[trigger] e.ints.contains_key(ParamId(p))
    &&& c.rest@.len() == z.raw.plans@[by.plan as int].frame.params@.len() && at.row < c.rest@.len()
        && at.first < c.rest@.len() && e.ints[ParamId(at.row as nat)] == 0
    &&& r.end == r.first + positions == text.len() && r.end <= r.chain.len() && 0 <= r.first
        && e.ints[ParamId(at.first as nat)] == r.first
    &&& forall|i: int| 0 <= i < r.end ==> #[trigger] r.chain[i] == text[i]
    &&& forall|i: int|
        0 <= i < r.chain.len() ==> #[trigger] e.names.contains_key(ItemKey { group: 0, index: i })
            && e.names[ItemKey { group: 0, index: i }] == r.chain[i]
}

/// **The record that filled the place names the page by the same steps**: it is a listed copy of
/// the plan and page that `by` says, its numbers are the page's, and its chain has the same steps
/// as `text` up to the page's end, which is the end of `text`.
proof fn lemma_filler<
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
    w: Served,
    k: int,
    by: FilledBy,
    text: Seq<StepId>,
    positions: int,
) -> (r: Filler)
    requires
        s.holds() && s.is_run(w) && s.fault is None,
        filled_by_copy(s.copied(), s.copying, k, by),
        chain_true(s.handle.steps().step_graph(), s.handle.steps().schema(), text) && text.last()
            == StepId(by.step as nat),
        s.copying.plans()[by.plan as int]->0.numbers.rows == positions && 0 < positions,
    ensures
        by.record < s.kinds@.len() && s.kinds@[by.record as int] is Copies && by.record
            < s.copied().records.len(),
        fill_record_matches(s.copied(), s.copying.plans(), by, (text, positions), r),
{
    let (z, j, p) = (s.copied(), by.record as int, s.path.view());
    let (e, c, h) = (said_of(z.records[j]), s.copying.plans()[by.plan as int]->0, s.session());
    let at = c.numbers.pages@[by.page_index as int];
    let (step_graph, g) = (s.handle.steps().step_graph(), s.handle.steps().schema());
    reveal(filled_by_copy);
    let batch = z.kinds[j]->Copies_0;
    let chain = batch.den()[0].chain;
    let first = e.ints[ParamId(at.first as nat)];
    let v = choose|v: int| #[trigger] ends_at(chain, first, positions, v, StepId(by.step as nat));
    let r = Filler { chain, first, end: first + positions };
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(positions, v, 1);
    assert((v + 1) * positions == v * positions + positions);
    vstd::arithmetic::mul::lemma_mul_nonnegative(v, positions);
    // It is a copy like any other, so its plan is one of them.
    assert(by.plan < z.raw.plans@.len()) by {
        assert(copies_right(z)) by {
            reveal(ExecutionState::state_holds);
        }
        reveal(copies_right);
        assert(copy_fits(z, j, e));
        reveal(copy_fits);
    }
    // How it was named, and that its batched request is a chain of the run.
    assert(named_as(h.lists.2[j], j, h.kinds[j], kept_for(h, j)) && batched_requests_in_step_graph(
        w.r.step_graph,
        g,
        h.kinds[j],
    ) && ends_staged(w.r.step_graph, h.links, h.kinds[j])) by {
        lemma_named_now(s, w, j as nat);
    }
    lemma_named_lines(h.lists.2[j], j, h.kinds[j], kept_for(h, j));
    batch.lemma_batch();
    assert(batch.den()[0].wf());
    assert forall|i: int| 0 <= i < chain.len() implies #[trigger] e.names.contains_key(
        ItemKey { group: 0, index: i },
    ) && e.names[ItemKey { group: 0, index: i }] == chain[i] by {
        lemma_position_names_step(batch.den(), StepId(0), 0, i);
    }
    // The run's steps are the first ones of those that are linked, so its chain is one of the
    // engine's.
    assert(w.r.step_graph.steps.is_prefix_of(step_graph.steps)) by {
        reveal(ExecutionState::is_run);
        assert(s.ran() <= step_graph.steps.len()) by {
            reveal(ExecutionState::state_holds);
            reveal(engine_right);
        }
    }
    lemma_rows_later(w.r.step_graph, step_graph, g, h.links, h.kinds[j]);
    lemma_batched_requests_lines(step_graph, g, h.kinds[j]);
    assert(chain_true(step_graph, g, chain)) by {
        reveal(ends_staged);
        assert(batch.den()[0].chain.len() > 0);
    }
    lemma_one_chain(step_graph, g, chain, r.end - 1, text, text.len() - 1);
    reveal(fill_record_matches);
    r
}

/// The names of listed record `j`, as the run has them.
proof fn lemma_named_now<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, j: nat)
    requires
        s.holds() && s.is_run(w) && j < s.path.view().lists.2.len(),
    ensures
        ({
            let (h, q) = (s.session(), j as int);
            &&& named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q))
                && batched_requests_in_step_graph(
                w.r.step_graph,
                s.handle.steps().schema(),
                h.kinds[q],
            )
            &&& ends_staged(w.r.step_graph, h.links, h.kinds[q])
        }),
{
    let h = s.session();
    assert(names_right(h, w, s.path.view().lists.2.len())) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    lemma_names_right_at(h, w, s.path.view().lists.2.len(), j);
    lemma_recorded_lines(h, w.r, j);
    lemma_ends_lines(h, w.r, j);
}

/// **Each value that the record finds was left there by the record that filled the place**, in one
/// slot that nobody filled since.
proof fn lemma_restore_left<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    b: RestorePlan,
    a: Asked,
    c: CopyOf,
    m: RestoreContents,
)
    requires
        old.holds() && old.is_run(w) && old.fault is None,
        restores_one(old.copying.over(), old.copying.plans(), b, restored_page_store(a.next))
            && restore_record_matches_moves(b, c, m) && slots_filled_by(
            b,
            a.filled_by,
            a.host_cache_slots@,
        ),
        copy_was_restored(old.handle, new.handle, m, (old.kinds@.len() + 1) as u64) && m.last
            == a.filled_by.step,
        old.policy.host_cache matches Some(f) && f.filled(
            a.next.kind as int,
            a.next.host_place as int,
        ) == Some(a.filled_by),
        // The path took the record, and says of each slot that it reads who filled it.
        new.path.view().opened == old.path.view().opened && new.path.view().pools
            == old.path.view().pools && new.path.view().stores == old.path.view().stores,
        old.kinds@.is_prefix_of(new.kinds@) && old.path.view().lists.2.is_prefix_of(
            new.path.view().lists.2,
        ),
        restored_from_named_slots(
            new.path.view(),
            old.kinds@.len() as int,
            b.plan as int,
            a.host_cache_slots@,
        ),
    ensures
        restored_values_were_offloaded(
            new.copied(),
            old.kinds@.len() as int,
            c.said(b.plan as int),
        ),
{
    let (z, zn, k, s) = (
        old.copied(),
        new.copied(),
        old.kinds@.len() as int,
        c.said(b.plan as int),
    );
    let (d, q, by, plans) = (z.raw, b.plan as int, a.filled_by, old.copying.plans());
    let es = d.plans@[q].entry@;
    let kind = a.next.kind as int;
    assert(old.copying_right() && host_places_filled(z, old.copying, old.policy.host_cache)) by {
        reveal(ExecutionState::state_holds);
    }
    assert(filled_by_copy(z, old.copying, kind, by)) by {
        reveal(filled_right);
        assert(old.policy.host_cache->0.filled(kind, a.next.host_place as int) == Some(by));
    }
    lemma_came_chain(old.handle, new.handle, m, (old.kinds@.len() + 1) as u64);
    reveal(slots_filled_by);
    let l = choose|l: int|
        0 <= l < b.offloaded_pages@.len() && (#[trigger] b.offloaded_pages@[l]).plan == by.plan
            && b.offloaded_pages@[l].page == by.page_index && slots_cover_pairs(
            b.offloaded_pages@[l],
            by,
            a.host_cache_slots@,
        );
    let left = b.offloaded_pages@[l];
    assert(0 <= l < b.offloaded_pages@.len() && left.plan == by.plan && left.page == by.page_index
        && slots_cover_pairs(left, by, a.host_cache_slots@));
    assert(pairs_right(old.copying.over(), plans, b, left)
        && plans[left.plan as int]->0.numbers.rows == b.positions && 0 < b.positions && 0 <= q
        < d.plans@.len()) by {
        lemma_back_leaves_at(old.copying.over(), plans, b, restored_page_store(a.next));
        lemma_back_numbers(old.copying.over(), plans, b, restored_page_store(a.next));
        lemma_back_pairs(old.copying.over(), plans, b, restored_page_store(a.next), l);
    }
    let o = by.plan as int;
    let r = lemma_filler(old, w, kind, by, restored_steps(m), b.positions as int);
    assert(zn.records[by.record as int] == z.records[by.record as int] && zn.kinds[by.record as int]
        == z.kinds[by.record as int] && zn.raw == d);
    assert forall|y: int|
        0 <= y < es.len() && position_by_param_only(#[trigger] es[y]) implies exists|
        n: OffloadedValue,
    | #[trigger]
        finds_offloaded_value(zn, k, s, y, n) by {
        assert(host_cache_fact(d, q, es[y]) && es[y].den()->Stores_view.bounds[0].constant
            == b.positions && finds_at(es[y], b.position_params)) by {
            lemma_back_finds(old.copying.over(), plans, b, restored_page_store(a.next), y);
            lemma_back_leaves_at(old.copying.over(), plans, b, restored_page_store(a.next));
            reveal(restore_params_are);
            assert(by_param(es[y])) by {
                reveal(position_by_param_only);
            }
        }
        let n = lemma_value_left(old, new, b, a, c, m, (left, r, y));
        assert(finds_offloaded_value(zn, k, s, y, n));
    }
    reveal(restored_values_were_offloaded);
}

/// One value: the fact of the other plan that left it, the slot, and the step of each cached
/// position. `x`: the pairs of the plan that left it, the record that did, and the entry fact.
proof fn lemma_value_left<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: RestorePlan,
    a: Asked,
    c: CopyOf,
    m: RestoreContents,
    x: (OffloadedPage, Filler, int),
) -> (n: OffloadedValue)
    requires
        ({
            let (left, r, y) = x;
            let (z, zn, k, by, plans) = (
                old.copied(),
                new.copied(),
                old.kinds@.len() as int,
                a.filled_by,
                old.copying.plans(),
            );
            let (d, q) = (z.raw, b.plan as int);
            let es = d.plans@[q].entry@;
            &&& 0 <= q < d.plans@.len() && 0 <= y < es.len() && host_cache_fact(d, q, es[y])
                && es[y].den()->Stores_view.bounds[0].constant == b.positions && finds_at(
                es[y],
                b.position_params,
            ) && 0 < b.positions
            &&& left.plan == by.plan && left.page == by.page_index && slots_cover_pairs(
                left,
                by,
                a.host_cache_slots@,
            ) && pairs_right(old.copying.over(), plans, b, left) && old.copying.over().raw
                == d
            // The record that filled the place.
            &&& by.record < k && zn.raw == d && zn.records[by.record as int]
                == z.records[by.record as int] && zn.kinds[by.record as int] is Copies && k
                <= zn.kinds.len()
            &&& fill_record_matches(
                z,
                plans,
                by,
                (restored_steps(m), b.positions as int),
                r,
            )
            // This record.
            &&& restores_one(old.copying.over(), plans, b, restored_page_store(a.next))
                && restore_record_matches_moves(b, c, m)
        }),
        restored_from_named_slots(
            new.path.view(),
            old.kinds@.len() as int,
            b.plan as int,
            a.host_cache_slots@,
        ) && new.path.view().opened.1.raw == old.copied().raw,
    ensures
        finds_offloaded_value(new.copied(), old.kinds@.len() as int, c.said(b.plan as int), x.2, n),
{
    let (left, r, y) = x;
    let (z, zn, k, s, by, plans) = (
        old.copied(),
        new.copied(),
        old.kinds@.len() as int,
        c.said(b.plan as int),
        a.filled_by,
        old.copying.plans(),
    );
    let (d, q, o, e, co) = (
        z.raw,
        b.plan as int,
        a.filled_by.plan as int,
        said_of(z.records[a.filled_by.record as int]),
        plans[a.filled_by.plan as int]->0,
    );
    let (x, at) = (d.plans@[q].entry@[y], co.numbers.pages@[by.page_index as int]);
    lemma_restore_numbers(old.copying.over(), plans, b, restored_page_store(a.next), c, m);
    assert(m.steps == restored_steps(m).len() && m.steps <= m.text.len()) by {
        reveal(restore_record_matches_moves);
    }
    reveal(fill_record_matches);
    let pair = left.pairs@;
    assert(leaves_host_value(d, (q, o), x, (at.row, at.first), pair) && 0 <= o < d.plans@.len())
        by {
        lemma_pairs_by(old.copying.over(), plans, b, left);
        reveal(page_by);
        assert(left.pairs@ == pair && host_cache_fact(d, q, d.plans@[q].entry@[y]));
    }
    reveal(leaves_host_value);
    let (v, ka, ke) = choose|v: int, ka: CopyPositionParams, ke: CopyPositionParams|
        0 <= v < d.plans@[o].exit@.len() && ke.row == at.row && ke.first == at.first && (
        ke.device_unit matches Some(p) ==> p < d.plans@[o].frame.params@.len())
            && #[trigger] same_copied_value(x.den(), d.plans@[o].exit@[v].den(), ka, ke)
            && pair.contains((buffer_of(x), buffer_of(d.plans@[o].exit@[v]))) && in_piece(
            x.den(),
            length_of(d, q, buffer_of(x))->Some_0,
        ) && length_of(d, q, buffer_of(x)) is Some && length_of(d, q, buffer_of(x)) == length_of(
            d,
            o,
            buffer_of(d.plans@[o].exit@[v]),
        );
    let f = d.plans@[o].exit@[v];
    let bytes = length_of(d, q, buffer_of(x))->Some_0;
    reveal(length_of);
    // How this record names the cached positions: by the plan's own numbers.
    let kb = CopyPositionParams {
        row: b.position_params.row,
        first: b.position_params.first,
        device_unit: None,
    };
    assert(same_copied_value(x.den(), f.den(), kb, ke)) by {
        reveal(finds_at);
        reveal(coral_plan_dataflow::host_copies::positions_named_by);
        reveal(same_copied_value);
    }
    let n = OffloadedValue { from: by.record as int, left: v, ka: kb, ke, bytes: bytes as nat };
    // The slot.
    let (bx, bf) = (buffer_of(x), buffer_of(f));
    let j = choose|j: int| 0 <= j < pair.len() && pair[j] == (bx, bf);
    assert(slot_at(a.host_cache_slots@, by.record, pair[j]));
    let i = choose|i: int|
        0 <= i < a.host_cache_slots@.len() && (#[trigger] a.host_cache_slots@[i]).buffer
            == pair[j].0 && a.host_cache_slots@[i].last_fill == Some((by.record, pair[j].1));
    let t = d.plans@[q].frame;
    lemma_one_tile(t, bx as int);
    lemma_restored_from_named_slot(new.path.view(), k, q, a.host_cache_slots@, i, bytes);
    assert(restored_from_slot(
        new.path.view(),
        (by.record as int, k),
        (BufferId(bx as nat), BufferId(bf as nat)),
        bytes as nat,
    ));
    assert((zn.one_slot)(
        (by.record as int, k),
        (BufferId(bx as nat), BufferId(bf as nat)),
        bytes as nat,
    ));
    // Each cached position.
    assert forall|h: int| 0 <= h < b.positions implies (#[trigger] row_named(s, kb, h)) is Some
        && row_named(s, kb, h) == row_named(e, ke, h) by {
        let key = ItemKey { group: 0, index: r.first + h };
        assert(s.names.contains_key(key) && s.names[key] == m.text[r.first + h]);
        assert(e.names.contains_key(key) && e.names[key] == r.chain[r.first + h]);
        assert(r.chain[r.first + h] == restored_steps(m)[r.first + h] && restored_steps(m)[r.first
            + h] == m.text[r.first + h]);
    }
    assert(has_numbers(s, kb) && has_numbers(e, ke));
    reveal(finds_offloaded_value);
    n
}

// ---------------------------------------------------------------- The record
/// **All that the record says of itself is so** (`restore_submitted_right`): what the call shows
/// before it puts the turn together (`lemma_sent_out`).
pub(super) proof fn lemma_restore_submitted_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Asked, c: CopyOf, m: RestoreContents)
    requires
        t.old.holds() && t.old.is_run(t.w) && t.old.fault is None
            && t.old.restore_matches_host_cache(a),
        restore_record_as_prepared(t.old, a, c, m) && copy_was_restored(
            t.old.handle,
            t.new.handle,
            m,
            (t.old.kinds@.len() + 1) as u64,
        ) && t.old.kinds@.len() < u64::MAX,
        stores_hold_restored(t.old, t.new, c.said(a.plan as int)),
        path_later(t.old.path.view(), t.new.path.view()) && t.old.kinds@.is_prefix_of(t.new.kinds@),
        t.new.fault is None ==> restored_from_named_slots(
            t.new.path.view(),
            t.old.kinds@.len() as int,
            a.plan as int,
            a.host_cache_slots@,
        ),
    ensures
        restore_submitted_right(t, a.plan as int, c),
{
    let (old, new) = (t.old, t.new);
    let b = lemma_plan_asked(old, a);
    let record = (old.kinds@.len() + 1) as u64;
    assert(old.state_holds());
    assert(old.path.view().lists.2.len() == old.kinds@.len()) by {
        reveal(ExecutionState::state_holds);
        reveal(written_right);
    }
    lemma_later_parts(old.path.view(), new.path.view());
    lemma_restore_matches_plan(old, new.handle, a, b, c, m, record);
    reveal(restore_record_as_prepared);
    assert(old.handle.steps().schema().values@.len() == 0) by {
        reveal(ExecutionState::restore_matches_host_cache);
    }
    lemma_restore_named(old, new, b, restored_page_store(a.next), c, m, record);
    lemma_restored_copies_fit(old, new, b, a.next, c, m);
    if new.fault is None {
        lemma_restore_left(old, new, t.w, b, a, c, m);
    }
    assert(takes_none(old.path.view().opened.1.raw, a.plan as int)) by {
        lemma_back_leaves_at(old.copying.over(), old.copying.plans(), b, m.page_store);
        lemma_back_takes_none(old.copying.over().raw, b.plan as int, b.position_params);
        assert(old.copying_right()) by {
            reveal(ExecutionState::state_holds);
        }
    }
    assert(restores_one(old.copying.over(), old.copying.plans(), b, m.page_store) && b.plan
        == a.plan);
    reveal(restore_submitted_right);
}

/// **What the call has in hand**: the record is the one that it wrote for what was asked and came.
#[verifier::opaque]
pub(super) open spec fn restore_record_as_prepared<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, a: Asked, c: CopyOf, m: RestoreContents) -> bool {
    &&& copy_matches_next_restore(Some(a.next), m) && m.last == a.filled_by.step && m.moves.len()
        > 0 && a.page_positions <= m.steps
    &&& page_sized(old.handle.pages(), a.next, a.page_positions)
    &&& c.back == Some(m) && back_ints(
        a.copy_params,
        a.rest@,
        m.moves[0].device_place as int,
        m.steps - a.page_positions,
        c.ints,
    )
    &&& c.batch.wf() && c.batch.den() == seq![
        BatchedRequest { chain: restored_steps(m), first: 0, count: 0, way: None },
    ] && c.batch.held@ == Map::<(nat, nat), StepId>::empty()
}

} // verus!
