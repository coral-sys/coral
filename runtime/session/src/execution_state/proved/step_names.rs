//! **A step names bytes of no page but those of its record's batched requests**
//! (`lemma_step_page`). The lemma is about one op of a record that does not copy, read on its own
//! past, and one byte of a page of a store of pages. The statement for all steps
//! (`concurrent_copies::steps_in_pages`, `lemma_steps_in_pages`) follows where the same is shown of
//! the units of the library's own stores.
//!
//! There are three cases. **The record's plan only proposes**: it reads no page of a listed cache,
//! and may store into none, though it has tables, those of its own batched requests
//! (`lemma_proposing`). **Its plan has no tables** (the load, an update, a record of values): no
//! event of it loads a cell of a pool or stores by a slot, so it names no page at all
//! (`lemma_none_named`). **Its plan has tables**: the op's entry in the log stands on the steps'
//! queue, the record's tables are noted from the submission on, and what they had is what the op
//! finds where it starts (`past_ready`, `pages_on_past`). The pages there are those that the
//! session noted of the record's batched requests.
//!
//! The pools have one address in every record (`CopyGround::lemma_place`). So the bytes of a page,
//! which are stated at record 0's address, are also the ones that the op uses.
//!
//! **Nothing here asks that no two calls race.**
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::{
    clauses::*,
    restored_by_record::took,
    pages_named::{is_copying, named_by, row_lies, written_by},
    steps::lines::startup_facts,
};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{
    page_waits::{read_with_copy_stream, session_pages},
    copy_bytes::lemma_noted_kind,
    copy_ground::CopyGround,
    copy_session::{ground_of, lemma_ground_ready},
    pages_on_past::{
        event_run, lemma_consults_own_pages, pools_read_by_tables, row_stands_for, runs_by,
    },
    past_ready::{lemma_logs_read, lemma_reads_log, reader_of},
    records_upload::{
        past::{lemma_chains_on, noted, runs_steps, tables_logged},
        table_read,
    },
    records_upload_staged::checked_for,
    serving_paged::{lemma_key, lemma_reads},
};
use super::{pages_on_past::Pools, records_upload_staged::Checked};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    concurrent_copies::{pre_and_apart, steps_in_pages, PageAt},
    cache_kept::lemma_event_by_row,
    control::{
        planned::{kept_by_kind, record_planned, works_planned},
    },
    kept_args::{lemma_entry_word_read, lemma_read_buffer},
    names::{
        in_session::lemma_kinds_lines,
        items::record_kind,
        concurrent_page_copies::{
            event_elsewhere, lemma_concurrent_page_copies, lemma_names_no_page,
            lemma_plan_without_tables, allows_concurrent_page_copies, pool_alone,
            other_reads_apart, reads_nothing_in,
        },
    },
    homes::kept::{entry_word_buffer, kept_allocation_ranges_ok},
    opened_ok::{lemma_opened_copies, lemma_opened_plan, opened_ok, plan_ok},
    opened_plans::{
        copy_stream_eligible::{copy_stream_eligible, one_gpu, plan_keeps},
        kept_apart::{by_word, one_place_each},
        pages::{
            finds_pages, lemma_page_rows, pages_opened, pool_read, rows_alike, stores_no_rows,
            tables_stated,
        },
    },
    path::{
        each_table::{lemma_caches_tabled, lemma_plans_tabled, rows_list},
        groups::{
            lemma_path, lemma_state, lemma_state_pages, lemma_state_rows, lemma_state_table,
            path_holds, path_state,
        },
    },
    host_writes::records_placed,
    pool_rows::{lemma_apart_none_written, pool_pages},
    producer::{lemma_holds_run, lemma_steps_shape, plans_accepted, ran_physical, steps_written},
    session_run::{lemma_records_are, lemma_session_runs, session_runs},
    sources::{PagedInvocation, PagedRun},
    weights_sourced::record_ranges_from_open,
    step_pages::{
        lemma_consulted, lemma_none_loaded, lemma_placed_lies, lemma_writes_no_slot, placed,
    },
};
use coral_collections::ragged::Ragged;
use coral_runtime_execution::session::opened_plans::PlanOpened;
use coral_runtime_table_checks::staged_facts::{
    record_check::{InvocationCheckInputs, InvocationPlaces},
    record_params::InvocationParams,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    staged_facts::{
        record_open::places_opened,
        table_of::{caches_on, lemma_cache_written, stores_on},
        table_open::table_opened,
        table_words::{is_table, plan_reads},
    },
    store_served::names_no_number,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::{
    order::{
        parts::lemma_gpu_part_logged,
        two_queues::{off_step_stream, lone_launches},
    },
    record::edges_logged::lemma_gpu_entry_item,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    bounds::{input_bounds_ok, lemma_bounds_unit},
    data::PlanData,
    facts::lemma_event_den,
};
use coral_plan_ir::data::{DeploymentData, EventData, FrameData};
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{rest_apart::event_rest_apart, tiles::run_listed};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::{
    devices::{lemma_contract_den, lemma_unit_contract},
    host_static::entry_words_off_host,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restored_unit::by_number,
    kept_covers::paged,
    kept_named::{found_by_page, kept_placed, named_by_cached_position, reads_pages, PageKey},
    kept_stated::{kept_stated, same_buffer},
    kept_whole::off_host,
    pool_reads::{cells_elsewhere, views_cells},
    proposals::keeps_apart,
    kept_cache_writes::{
        all_plans_write_at_slots, cache_writes_at_slots, caches_listed, event_writes_at_slots,
        lemma_one_cache, names_slots, stores_cached_positions, cached_position_bytes,
    },
};
use coral_plan_dataflow::kept_cache_writes::{PagedCacheLayout, PagedCacheLayoutData};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{accesses_in_frame::contracts_safe, verify::readout_facts};
use coral_spec::execution::kernel_contract::AtomicEvent;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::is_device;
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::StoreCell;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lemma_ops_name_events;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::contract_reads;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::serving::request::Served;
use coral_spec::execution::run::{EventRef, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, buffer_device, contract_of, devices_ok, is_host, launched_on, plan_event,
    seal_physical,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    contract_consults, contract_writes, logged, op_ref, device_ran_logged_calls, parts,
    invocations_args_ok, submission_prefix_rules,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::{ev_of, past_mem, past_op, past_run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::{op_entry_facts_hold, entry_facts_hold_below};
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

pub(in crate::execution_state::proved) mod own_units;

verus! {

// ---------------------------------------------------------------- What is read of the session
/// **What this file reads of the session**: the path, the plans as verified startup found them, and
/// what the trust assumptions say of the ops that ran.
#[verifier::opaque]
spec fn lines_hold<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served) -> bool {
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let raw = p.opened.1.raw;
    // The path and its lists.
    &&& path_holds(p, d, r) && path_state(p, d) && raw.den() == d && opened_ok::<B, K>(
        p.opened.0,
        p.opened.1,
        p.host.0,
    )
    &&& s.kinds@.len() == p.lists.2.len() == r.invocations.len() && written_right(s.written())
        && stores_right(
        s.handle,
        p.stores,
        p.opened.0.spec_plans(),
    )
    // The plans.
    &&& input_bounds_ok(raw) && kept_stated(raw) && kept_placed(raw) && cache_writes_at_slots(raw)
        && entry_words_off_host(d) && plans_right(raw, p.opened.0.spec_plans())
    &&& kept_allocation_ranges_ok(raw, p.homes.allocation_ranges_of_plans())
        && copy_stream_eligible(raw, p.opened.0.spec_plans())
    // What ran.
    &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
        && steps_written(d, r) && device_ran_logged_calls(d, r)
}

/// They hold at a read whose copies go to the copy stream.
proof fn lemma_lines<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_with_copy_stream(s, w, k, ck),
    ensures
        lines_hold(s, w),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    s.path.lemma_view_opened();
    assert(d == s.path.startup().served().d()) by {
        reveal(ExecutionState::is_run);
    }
    assert(s.state_holds() && s.run_holds(w));
    assert(path_state(p, d) && written_right(s.written()) && stores_right(
        s.handle,
        p.stores,
        p.opened.0.spec_plans(),
    ) && plans_right(p.opened.1.raw, p.opened.0.spec_plans())) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::run_holds);
    }
    assert(path_holds(p, d, r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_state(p, d);
    lemma_path(p, d, r);
    lemma_records_are(p.lists.2, r);
    assert(s.kinds@.len() == p.lists.2.len()) by {
        reveal(written_right);
    }
    lemma_opened_copies::<B, K>(p.opened.0, p.opened.1, p.host.0);
    p.homes.lemma_kept(p.opened.1.raw);
    assert(device_ran_logged_calls(d, r)) by {
        reveal(ran_physical);
    }
    assert(cache_writes_at_slots(p.opened.1.raw) && plans_accepted(
        p.opened.1.raw,
        s.path.startup().served().pe(),
    )) by {
        reveal(startup_facts);
    }
    reveal(plans_accepted);
    reveal(lines_hold);
}

// ---------------------------------------------------------------- One op, by the plans' data
/// The event that op `i` runs, as its plan's data has it.
spec fn event_data(raw: DeploymentData, r: Run, i: int) -> EventData {
    let o = r.trace.ops[i];
    raw.contracts@[raw.plans@[r.invocations[o.step as int].plan as int].units@[o.unit as int].contract.0 as int].events@[o.local as int]
}

/// **Op `i` is an event of a listed plan, its record's arguments fit the plan, and its integer
/// facts hold where it starts on its own past.**
#[verifier::opaque]
spec fn op_stands(raw: DeploymentData, r: Run, i: int) -> bool {
    let (o, d) = (r.trace.ops[i], raw.den());
    let st = r.invocations[o.step as int];
    let q = st.plan as int;
    &&& 0 <= i < r.trace.ops.len() && o.step < r.invocations.len() && o.plan == st.plan && q
        < raw.plans@.len() && q < d.plans.len() && o.unit < raw.plans@[q].units@.len()
    &&& o.local
        < raw.contracts@[raw.plans@[q].units@[o.unit as int].contract.0 as int].events@.len()
        && plan_event(d, st.plan, o.unit as int, o.local as int)
    &&& contract_of(d, st.plan, o.unit as int).events[o.local as int] == event_data(raw, r, i).den()
        && d.plans[q].frame == raw.plans@[q].frame.den()
    &&& args_ok(d, st.plan, st.args) && ints_hold(
        event_data(raw, r, i).den().int_pre,
        past_mem(d, r, i),
        st.args,
    )
}

/// Op `i` is an event of a listed plan, with its record's arguments: what a log that keeps the
/// rules says of it.
proof fn lemma_op_there(raw: DeploymentData, r: Run, i: int)
    requires
        input_bounds_ok(raw) && submission_prefix_rules(raw.den(), r) && invocations_args_ok(
            raw.den(),
            r,
        ) && steps_written(raw.den(), r),
        0 <= i < r.trace.ops.len(),
    ensures
        ({
            let (o, d) = (r.trace.ops[i], raw.den());
            let st = r.invocations[o.step as int];
            let q = st.plan as int;
            &&& o.step < r.invocations.len() && o.plan == st.plan && q < raw.plans@.len() && q
                < d.plans.len() && o.unit < raw.plans@[q].units@.len()
            &&& o.local
                < raw.contracts@[raw.plans@[q].units@[o.unit as int].contract.0 as int].events@.len()
                && plan_event(d, st.plan, o.unit as int, o.local as int)
            &&& contract_of(d, st.plan, o.unit as int).events[o.local as int] == event_data(
                raw,
                r,
                i,
            ).den() && d.plans[q].frame == raw.plans@[q].frame.den() && args_ok(d, st.plan, st.args)
        }),
{
    let (o, d) = (r.trace.ops[i], raw.den());
    lemma_ops_name_events(d, r);
    lemma_steps_shape(d, r);
    let k = o.step as int;
    let st = r.invocations[k];
    let q = st.plan as int;
    assert(q < raw.plans@.len() && d.plans.len() == raw.plans@.len() && d.plans[q]
        == raw.plans@[q].den()) by {
        reveal(DeploymentData::den);
    }
    assert(d.plans[q].units.len() == raw.plans@[q].units@.len()) by {
        reveal(PlanData::den);
    }
    assert(st.units[o.unit as int].events.len() == contract_of(
        d,
        st.plan,
        o.unit as int,
    ).events.len());
    lemma_bounds_unit(raw, q, o.unit as int);
    lemma_unit_contract(raw, q, o.unit as int);
    lemma_contract_den(raw.contracts@[raw.plans@[q].units@[o.unit as int].contract.0 as int]);
}

/// Each op below a cut up to which every op met its facts is as `op_stands` says.
proof fn lemma_op_stands(raw: DeploymentData, r: Run, i: int, n: int)
    requires
        input_bounds_ok(raw) && submission_prefix_rules(raw.den(), r) && invocations_args_ok(
            raw.den(),
            r,
        ) && steps_written(raw.den(), r),
        0 <= i <= n < r.trace.ops.len() && pre_and_apart(raw.den(), r, n),
    ensures
        op_stands(raw, r, i),
{
    let d = raw.den();
    lemma_op_there(raw, r, i);
    let past = past_run(d, r);
    assert(past.trace.ops[i] == past_op(d, r, i));
    assert(op_entry_facts_hold(d, past, i)) by {
        reveal(entry_facts_hold_below);
    }
    reveal(op_stands);
}

/// What the op consults and may store, on its own past, are those of its event from the memory
/// where it starts to the one where it ends.
proof fn lemma_op_reads(raw: DeploymentData, r: Run, i: int) -> (m1: Mem)
    requires
        op_stands(raw, r, i),
    ensures
        ({
            let (d, e, args) = (
                raw.den(),
                event_data(raw, r, i).den(),
                r.invocations[r.trace.ops[i].step as int].args,
            );
            &&& contract_consults(d, past_run(d, r), i) == contract_reads(
                e,
                args,
                past_mem(d, r, i),
                m1,
            )
            &&& contract_writes(d, past_run(d, r), i) == views_write_bytes(
                past_mem(d, r, i),
                args,
                e.writes,
            )
        }),
{
    reveal(op_stands);
    let past = past_run(raw.den(), r);
    assert(past.trace.ops[i] == past_op(raw.den(), r, i));
    past.trace.ops[i].event.m1
}

/// **An event of a plan that reads nothing of a pool does not consult the pool**: all else that it
/// consults lies in other tiles than those of pool `b`, and no read of it has a cell there. `at`:
/// the unit and the event, whose data is `e`.
proof fn lemma_event_silent(raw: DeploymentData, q: int, at: (int, int), e: EventData, b: BufferIx)
    requires
        pool_alone(raw, q, b) && event_elsewhere(raw, q, at, b),
        0 <= q < raw.plans@.len() && 0 <= at.0 < raw.plans@[q].units@.len() && 0 <= at.1
            < raw.contracts@[raw.plans@[q].units@[at.0].contract.0 as int].events@.len(),
        e == raw.contracts@[raw.plans@[q].units@[at.0].contract.0 as int].events@[at.1],
    ensures
        other_reads_apart(raw, q, at, b),
        forall|k: int|
            0 <= k < e.den().reads.len() ==> cells_elsewhere(#[trigger] e.den().reads[k], b),
{
    let (u, j) = at;
    lemma_event_den(e);
    assert(other_reads_apart(raw, q, (u, j), b)) by {
        reveal(pool_alone);
    }
    assert forall|k: int| 0 <= k < e.den().reads.len() implies cells_elsewhere(
        #[trigger] e.den().reads[k],
        b,
    ) by {
        reveal(event_elsewhere);
        assert(cells_elsewhere(e.reads@[k].den(), b));
        assert(e.den().reads[k] == e.reads@[k].den());
    }
}

/// **An event of a plan that stores into no cached position** names no slot by any fact.
proof fn lemma_event_no_slot(raw: DeploymentData, q: int, at: (int, int), e: EventData)
    requires
        stores_no_rows(raw, q),
        0 <= q < raw.plans@.len() && 0 <= at.0 < raw.plans@[q].units@.len() && 0 <= at.1
            < raw.contracts@[raw.plans@[q].units@[at.0].contract.0 as int].events@.len(),
        e == raw.contracts@[raw.plans@[q].units@[at.0].contract.0 as int].events@[at.1],
    ensures
        forall|x: int|
            0 <= x < e.den().int_pre.len() ==> !names_slots(#[trigger] e.den().int_pre[x]),
{
    lemma_event_den(e);
    assert forall|x: int| 0 <= x < e.den().int_pre.len() implies !names_slots(
        #[trigger] e.den().int_pre[x],
    ) by {
        reveal(stores_no_rows);
        assert(!names_slots(e.int_pre@[x].den()));
        assert(e.den().int_pre[x] == e.int_pre@[x].den());
    }
}

/// An event that names no slot may store no byte of a cached position.
proof fn lemma_not_stored(
    dq: (Deployment, nat),
    e: AtomicEvent,
    on: (PagedCacheLayout, int),
    mem: (Mem, Args),
    v: int,
    x: Addr,
)
    requires
        args_ok(dq.0, dq.1, mem.1) && ints_hold(e.int_pre, mem.0, mem.1) && event_writes_at_slots(
            dq.0,
            dq.1,
            e,
            on.0,
        ),
        pool_pages(mem.1, dq.0.plans[dq.1 as int].frame, on.0, on.1),
        forall|i: int| 0 <= i < e.int_pre.len() ==> !names_slots(#[trigger] e.int_pre[i]),
        0 <= v < on.1 * on.0.rows_per_page && cached_position_bytes(mem.1, on.0, v).contains(x),
    ensures
        !views_write_bytes(mem.0, mem.1, e.writes).contains(x),
{
    lemma_writes_no_slot(dq, e, on, mem, arbitrary());
}

/// An event without a cell in the pool loads no byte of it.
proof fn lemma_not_loaded(e: AtomicEvent, b: BufferIx, mem: (Mem, Args), x: Addr)
    requires
        forall|k: int| 0 <= k < e.reads.len() ==> cells_elsewhere(#[trigger] e.reads[k], b),
    ensures
        !views_cells(mem.0, mem.1, e.reads, b).contains(x),
{
    lemma_none_loaded(e, b, mem);
}

/// An event that may not store byte `x` of a pool's cached position, and has no read there, does
/// not consult that byte, from whatever memory it starts.
proof fn lemma_silent_reads(
    dq: (Deployment, nat),
    at: (FrameData, EventData, BufferIx),
    on: (PagedCacheLayout, int),
    m: (Mem, Mem, Args),
    v: int,
    x: Addr,
)
    requires
        dq.0.plans[dq.1 as int].frame == at.0.den() && args_ok(dq.0, dq.1, m.2) && ints_hold(
            at.1.den().int_pre,
            m.0,
            m.2,
        ),
        on.0.layout.pool == BufferId(at.2.0 as nat) && pool_pages(m.2, at.0.den(), on.0, on.1),
        at.2.0 < at.0.buffers@.len() && exists|run: Seq<usize>| #[trigger]
            run_listed(at.0, run, at.2.0 as int) && event_rest_apart(at.0, at.1, run, at.2),
        forall|k: int|
            0 <= k < at.1.den().reads.len() ==> cells_elsewhere(
                #[trigger] at.1.den().reads[k],
                at.2,
            ),
        !views_write_bytes(m.0, m.2, at.1.den().writes).contains(x),
        0 <= v < on.1 * on.0.rows_per_page && cached_position_bytes(m.2, on.0, v).contains(x),
    ensures
        !contract_reads(at.1.den(), m.2, m.0, m.1).contains(x),
{
    lemma_not_loaded(at.1.den(), at.2, (m.0, m.2), x);
    if contract_reads(at.1.den(), m.2, m.0, m.1).contains(x) {
        lemma_consulted(dq, at, on, m, v, x);
    }
}

/// **An op whose plan has no tables of pages names no byte of a pool's cached positions.** `on`:
/// the listed caches and one of them, whose store has `on.2` pages; `by`: a cached position of it
/// and a byte of that position.
proof fn lemma_none_named(
    raw: DeploymentData,
    r: Run,
    i: int,
    po: InvocationPlaces,
    on: (Seq<PagedCacheLayoutData>, int, int),
    by: (int, Addr),
)
    requires
        op_stands(raw, r, i) && caches_listed(raw, on.0) && 0 <= on.1 < on.0.len()
            && po.cells@.len() == 0,
        ({
            let (o, d, c) = (r.trace.ops[i], raw.den(), on.0[on.1].den());
            let st = r.invocations[o.step as int];
            &&& allows_concurrent_page_copies(raw, st.plan as int, po) && places_opened(
                raw,
                st.plan as int,
                po,
            )
            &&& event_writes_at_slots(d, st.plan, event_data(raw, r, i).den(), c) && pool_pages(
                st.args,
                d.plans[st.plan as int].frame,
                c,
                on.2,
            )
            &&& 0 <= by.0 < on.2 * c.rows_per_page && cached_position_bytes(
                st.args,
                c,
                by.0,
            ).contains(by.1)
        }),
    ensures
        !contract_consults(raw.den(), past_run(raw.den(), r), i).contains(by.1),
{
    let (o, d) = (r.trace.ops[i], raw.den());
    let st = r.invocations[o.step as int];
    let (q, at, b) = (st.plan as int, (o.unit as int, o.local as int), on.0[on.1].layout.pool);
    let (e, c) = (event_data(raw, r, i), on.0[on.1].den());
    let m1 = lemma_op_reads(raw, r, i);
    reveal(op_stands);
    assert(e == raw.contracts@[raw.plans@[q].units@[at.0].contract.0 as int].events@[at.1]);
    lemma_concurrent_page_copies(raw, q, po, on.0);
    lemma_plan_without_tables(raw, q, po, on.0);
    assert(event_elsewhere(raw, q, at, on.0[on.1].layout.pool));
    lemma_event_silent(raw, q, at, e, b);
    lemma_event_no_slot(raw, q, at, e);
    lemma_not_stored((d, st.plan), e.den(), (c, on.2), (past_mem(d, r, i), st.args), by.0, by.1);
    reveal(other_reads_apart);
    lemma_silent_reads(
        (d, st.plan),
        (raw.plans@[q].frame, e, b),
        (c, on.2),
        (past_mem(d, r, i), m1, st.args),
        by.0,
        by.1,
    );
}

// ---------------------------------------------------------------- Where the op stands in the log
/// **An entry of a record that does not copy is on the steps' queue.**
proof fn lemma_on_steps<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, at: (DeviceId, int), e: EventRef)
    requires
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r),
        !is_host(w.d.devices, at.0) && logged(w.r.logs, at.0, at.1, e),
        !(
        s.session().opened.0.spec_plans()[s.session().lists.2[e.step as int].plan as int].spec_plan_invocation_kind() is Copies),
    ensures
        !off_step_stream(w.r.logs[at.0][at.1]),
{
    let (h, d, r) = (s.session(), w.d, w.r);
    lemma_session_runs(h, s.path.startup().served().pe(), d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    let i = lemma_gpu_entry_item(h.host, h.sides, h.lists, d, r, (at.0, at.1, e));
    // The lists stand in one pair, as the plan's fact has them.
    let (q, l) = (e.step as int, (h.lists.0, h.lists.2));
    assert(works_planned(d, h.sides, h.host, h.opened.0, l));
    assert(record_planned(d, h.sides, h.host, h.opened.0, l.0[q].k, l.1[q], l.0[q].ws)) by {
        reveal(works_planned);
    }
    let ws = l.0[q].ws;
    assert(kept_by_kind(h.opened.0, l.1[q].plan, ws[i])) by {
        reveal(record_planned);
    }
    reveal(kept_by_kind);
    assert(!(ws[i].work is Keep || ws[i].work is RestoreCopy));
}

/// A part of an op is on a listed device.
proof fn lemma_part_listed(raw: DeploymentData, r: Run, i: int, dev: DeviceId)
    requires
        op_stands(raw, r, i) && seal_physical(raw.den()),
        parts(raw.den(), r, op_ref(r.trace.ops[i])).contains(dev),
    ensures
        dev.0 < raw.den().devices.len(),
{
    reveal(op_stands);
    reveal(devices_ok);
    let (o, d) = (r.trace.ops[i], raw.den());
    let (q, u, j): (int, int, int) = (
        r.invocations[o.step as int].plan as int,
        o.unit as int,
        o.local as int,
    );
    let e = contract_of(d, q as nat, u).events[j];
    assert(launched_on(e, dev));
    let l = choose|l: int| 0 <= l < e.launches.len() && (#[trigger] e.launches[l]).device == dev;
    assert(0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
        d,
        q as nat,
        u,
    ).events.len());
    let launch = contract_of(d, q as nat, u).events[j].launches[l];
    assert(launch.device.0 < d.devices.len());
}

/// A buffer that two plans share lies on one device in both.
proof fn lemma_same_home(raw: DeploymentData, q: int, p: int, b: BufferIx)
    requires
        same_buffer(raw, q, p, b.0) && 0 <= q < raw.plans@.len() && 0 <= p < raw.plans@.len(),
    ensures
        ({
            let (f, g, id) = (
                raw.den().plans[p].frame,
                raw.den().plans[q].frame,
                BufferId(b.0 as nat),
            );
            &&& f.buffers.contains_key(id) && f.allocs.contains_key(f.buffers[id].alloc)
                && buffer_device(f, id) == buffer_device(g, id)
        }),
{
    reveal(DeploymentData::den);
    reveal(PlanData::den);
    reveal(FrameData::den);
}

/// A buffer whose words an integer fact of some plan reads is one of plan `p`, on a GPU.
proof fn lemma_word_home(raw: DeploymentData, ats: Ragged<usize>, p: int, b: BufferIx)
    requires
        kept_stated(raw) && entry_words_off_host(raw.den()) && kept_allocation_ranges_ok(raw, ats)
            && table_read(raw, b) && 0 <= p < raw.plans@.len(),
    ensures
        ({
            let (f, id) = (raw.den().plans[p].frame, BufferId(b.0 as nat));
            &&& f.buffers.contains_key(id) && f.allocs.contains_key(f.buffers[id].alloc)
                && !is_host(raw.den().devices, buffer_device(f, id))
        }),
{
    reveal(table_read);
    let (v, z) = choose|v: int, z: int|
        0 <= v < raw.plans@.len() && #[trigger] entry_word_buffer(raw, v, z, b.0);
    lemma_entry_word_read(raw, v, z, b.0);
    let qw = lemma_read_buffer(raw, ats, BufferId(b.0 as nat));
    assert(qw.1 == b.0);
    assert(same_buffer(raw, qw.0, p, qw.1));
    lemma_same_home(raw, qw.0, p, b);
}

/// A record has a buffer of its plan on the device that the plan says, which is a listed one.
proof fn lemma_buffer_home(d: Deployment, q: nat, args: Args, id: BufferId)
    requires
        args_ok(d, q, args) && devices_ok(d) && q < d.plans.len()
            && d.plans[q as int].frame.buffers.contains_key(id)
            && d.plans[q as int].frame.allocs.contains_key(
            d.plans[q as int].frame.buffers[id].alloc,
        ),
    ensures
        args.base[id].device == buffer_device(d.plans[q as int].frame, id) && args.base[id].device.0
            < d.devices.len(),
{
    reveal(devices_ok);
}

/// **The one GPU has each block table that some plan reads by**, in each record.
proof fn lemma_table_here(
    raw: DeploymentData,
    ats: Ragged<usize>,
    r: Run,
    i: int,
    b: BufferIx,
    g: DeviceId,
)
    requires
        op_stands(raw, r, i) && kept_stated(raw) && entry_words_off_host(raw.den())
            && kept_allocation_ranges_ok(raw, ats) && seal_physical(raw.den()),
        one_gpu(raw.den()) && is_device(raw.den(), g) && table_read(raw, b),
    ensures
        r.invocations[r.trace.ops[i].step as int].args.base[BufferId(b.0 as nat)].device == g,
{
    reveal(op_stands);
    let (d, st) = (raw.den(), r.invocations[r.trace.ops[i].step as int]);
    let id = BufferId(b.0 as nat);
    lemma_word_home(raw, ats, st.plan as int, b);
    lemma_buffer_home(d, st.plan, st.args, id);
    assert(is_device(d, st.args.base[id].device));
    reveal(one_gpu);
}

// ---------------------------------------------------------------- What verified startup says of
// the plan
/// `x` are the path's caches, and of each the table of its store.
#[verifier::opaque]
spec fn listed_so<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    x: (Seq<PagedCacheLayoutData>, Seq<usize>),
) -> bool {
    &&& caches_on(p.opened.1.raw, x.0, x.1, rows_list(p.update, p.shapes())) && caches_listed(
        p.opened.1.raw,
        x.0,
    ) && x.0.len() == p.pools.len() && x.1.len() == p.pools.len()
    &&& forall|i: int|
        0 <= i < p.pools.len() ==> (#[trigger] x.0[i]).den() == p.pools[i].0 && x.1[i] as int
            == table_of(p.stores, i)
}

/// There is such a list.
proof fn lemma_pools_of<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment) -> (s:
    Pools)
    requires
        path_state(p, d),
    ensures
        listed_so(p, (s.cs, s.of)),
{
    lemma_state_pages(p, d);
    let x = lemma_caches_tabled(
        p.opened.1.raw,
        p.opened.0.spec_plans(),
        (p.pools, p.stores),
        p.update,
        p.shapes(),
    );
    assert forall|i: int| 0 <= i < p.pools.len() implies (#[trigger] x.0[i]).den() == p.pools[i].0
        && x.1[i] as int == table_of(p.stores, i) by {
        assert(p.stores.0[p.stores.1[i]].table == Some(x.1[i]));
    }
    reveal(listed_so);
    Pools { cs: x.0, of: x.1 }
}

/// **A cache of the list**: a fact of some plan reads it, so every plan stores into it by slots or
/// by its record's numbers, and the fact's key counts its cached positions. `y`: the plan and the
/// fact.
proof fn lemma_cache_read(raw: DeploymentData, y: (int, int), c: PagedCacheLayout) -> (key: PageKey)
    requires
        cache_writes_at_slots(raw) && kept_placed(raw),
        0 <= y.0 < raw.plans@.len() && 0 <= y.1 < raw.plans@[y.0].entry@.len() && paged(
            raw.plans@[y.0].entry@[y.1],
        ) && stores_cached_positions(raw.plans@[y.0].entry@[y.1].den(), c),
    ensures
        all_plans_write_at_slots(raw, c) && pool_read(raw) && 1 <= c.places,
        finds_pages(raw, y.0, y.1, key) && key.rows == c.rows_per_page && named_by_cached_position(
            raw.plans@[y.0].entry@[y.1].den(),
            c.places,
        ),
{
    let a = raw.plans@[y.0].entry@[y.1];
    lemma_reads(raw, y.0, y.1);
    assert(all_plans_write_at_slots(raw, c)) by {
        reveal(cache_writes_at_slots);
        let e = choose|e: PagedCacheLayout|
            stores_cached_positions(a.den(), e) && #[trigger] all_plans_write_at_slots(raw, e);
        lemma_one_cache(a.den(), c, e);
    }
    let key = lemma_key(raw, y.0, y.1, c);
    assert(1 <= c.places) by {
        reveal(named_by_cached_position);
    }
    key
}

/// The table by which a plan finds a page is one that an integer fact of it reads.
proof fn lemma_key_read(raw: DeploymentData, q: int, f: int, key: PageKey)
    requires
        finds_pages(raw, q, f, key) && tables_stated(raw, q),
    ensures
        table_read(raw, BufferIx(key.table)),
{
    let b = BufferIx(key.table);
    reveal(tables_stated);
    let g = choose|g: int| #[trigger] entry_word_buffer(raw, q, g, key.table);
    assert(b.0 == key.table);
    assert(entry_word_buffer(raw, q, g, b.0));
    reveal(table_read);
}

/// **What verified startup found of a plan that runs steps, for its record's tables**
/// (`pools_read_by_tables`).
proof fn lemma_pools_read_by_tables<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    x: Checked,
    s: Pools,
    params: Option<InvocationParams>,
)
    requires
        path_state(p, d) && listed_so(p, (s.cs, s.of)) && x.raw == p.opened.1.raw && 0 <= x.plan
            < x.raw.plans@.len() && x.tables == rows_list(p.update, p.shapes()),
        stores_on(x.uploads_and_places.1.cells@, x.tables) && x.uploads_and_places.1.cells@.len()
            > 0 && places_opened(x.raw, x.plan, x.uploads_and_places.1)
            && allows_concurrent_page_copies(x.raw, x.plan, x.uploads_and_places.1),
        cache_writes_at_slots(x.raw) && kept_placed(x.raw) && pages_opened(x.raw, x.plan, params),
    ensures
        pools_read_by_tables(x, s),
{
    let (raw, q, po) = (x.raw, x.plan, x.uploads_and_places.1);
    assert(caches_on(raw, s.cs, s.of, x.tables) && caches_listed(raw, s.cs)) by {
        reveal(listed_so);
    }
    lemma_state_pages(p, d);
    lemma_plans_tabled(raw, p.opened.0.spec_plans(), (p.pools, p.stores), p.update, p.shapes());
    lemma_concurrent_page_copies(raw, q, po, s.cs);
    assert(po.cells@.len() == x.tables.len()) by {
        reveal(stores_on);
    }
    lemma_state_rows(p);
    assert forall|e: int| 0 <= e < x.tables.len() implies plan_reads(
        raw,
        q,
        #[trigger] x.tables[e],
    ) by {
        lemma_state_table(p, d, e);
        reveal(table_opened);
        reveal(coral_runtime_table_checks::staged_facts::table_words::table_read);
    }
    assert forall|f: int, key: PageKey, e: int|
        0 <= f < raw.plans@[q].entry@.len() && paged(raw.plans@[q].entry@[f])
            && #[trigger] found_by_page(raw.plans@[q].entry@[f].den(), key) && 0 <= e
            < x.tables.len() && #[trigger] is_table(
            x.tables[e],
            BufferIx(key.table),
        ) implies table_read(raw, BufferIx(key.table)) && exists|n: int| #[trigger]
        row_stands_for(n, key.rows as int, po.cells@[e].at.cells as int) by {
        let a = raw.plans@[q].entry@[f];
        assert(finds_pages(raw, q, f, key));
        lemma_key_read(raw, q, f, key);
        assert(exists|c: PagedCacheLayout|
            stores_cached_positions(a.den(), c) && #[trigger] all_plans_write_at_slots(raw, c)) by {
            reveal(cache_writes_at_slots);
        }
        let c = choose|c: PagedCacheLayout|
            stores_cached_positions(a.den(), c) && #[trigger] all_plans_write_at_slots(raw, c);
        let k0 = lemma_key(raw, q, f, c);
        lemma_reads(raw, q, f);
        lemma_page_rows(raw, q, po, (q, f), key, c.places);
        assert(row_stands_for(c.places, key.rows as int, po.cells@[e].at.cells as int));
    }
    reveal(pools_read_by_tables);
}

// ---------------------------------------------------------------- A record that runs steps
/// A record whose plan runs steps is noted by the session as one that runs steps, so its plan reads
/// the pages.
proof fn lemma_steps_kind<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: int)
    requires
        s.holds() && s.is_run(w) && lines_hold(s, w) && 0 <= k < w.r.invocations.len(),
        runs_steps(
            s.path.view().opened.0.spec_plans()[w.r.invocations[k].plan as int].spec_plan_invocation_kind(),
        ) && pool_read(s.path.view().opened.1.raw),
    ensures
        reads_pages(s.path.view().opened.1.raw, w.r.invocations[k].plan as int),
{
    let (h, p) = (s.session(), s.path.view());
    reveal(lines_hold);
    lemma_path(p, w.d, w.r);
    lemma_records_are(p.lists.2, w.r);
    assert(s.run_holds(w));
    assert(names_right(h, w, h.lists.2.len())) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_names_right_at(h, w, h.lists.2.len(), k as nat);
    lemma_kinds_lines(h, k as nat);
    assert(record_kind(s.kinds@[k])
        == p.opened.0.spec_plans()[p.lists.2[k].plan as int].spec_plan_invocation_kind());
    lemma_steps_read_pages(s.written(), k);
}

/// **An op of a record that runs steps finds everything that `runs_by` asks**: its entry on the
/// steps' queue, and what its record was checked with, which is noted. `at`: the op, and the one at
/// which it is asked; `e`: its GPU and its entry there.
proof fn lemma_runs<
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
    k: (nat, Checkpoint<F>),
    at: (int, int),
    e: (DeviceId, int),
) -> (x: Checked)
    requires
        read_with_copy_stream(s, w, k.0, k.1) && lines_hold(s, w) && op_stands(
            s.path.view().opened.1.raw,
            w.r,
            at.0,
        ),
        0 <= at.0 <= at.1 < w.r.trace.ops.len() && pre_and_apart(w.d, w.r, at.1) && is_device(
            w.d,
            e.0,
        ),
        logged(w.r.logs, e.0, e.1, op_ref(w.r.trace.ops[at.0])) && !off_step_stream(
            w.r.logs[e.0][e.1],
        ),
        runs_steps(
            s.path.view().opened.0.spec_plans()[w.r.invocations[w.r.trace.ops[at.0].step as int].plan as int].spec_plan_invocation_kind(),
        ),
    ensures
        runs_by(s.path.view(), w.d, w.r, reader_of(s, at, e), x),
        tables_logged(s.path.view(), w.d, w.r, w.r.trace.ops[at.0].step as int, x) && record_made(
            s.written(),
            w.r.trace.ops[at.0].step as int,
            x.block_and_made.1,
            x.block_and_made.0,
        ),
{
    let (p, d, r, u) = (s.path.view(), w.d, w.r, reader_of(s, at, e));
    let (raw, o) = (p.opened.1.raw, r.trace.ops[at.0]);
    let k0 = o.step as int;
    lemma_logs_read(s, w, k.0, k.1);
    lemma_reads_log(s, w, at, e);
    let x = choose|x: Checked| #[trigger]
        tables_logged(p, d, r, k0, x) && record_made(
            s.written(),
            k0,
            x.block_and_made.1,
            x.block_and_made.0,
        );
    reveal(lines_hold);
    assert(one_gpu(d)) by {
        reveal(copy_stream_eligible);
    }
    assert forall|v: DeviceId| v.0 < d.devices.len() && !#[trigger] is_host(d.devices, v) implies v
        == u.g by {
        assert(is_device(d, v) && is_device(d, u.g));
        reveal(one_gpu);
    }
    lemma_chains_on(p, d, r, u);
    assert(x.raw == raw && x.plan == r.invocations[k0].plan) by {
        reveal(tables_logged);
    }
    assert forall|t: int, b: BufferIx|
        0 <= t < x.tables.len() && #[trigger] is_table(x.tables[t], b) && table_read(
            raw,
            b,
        ) implies event_run(d, r, u).1.1.base[BufferId(b.0 as nat)].device == u.g by {
        lemma_table_here(raw, p.homes.allocation_ranges_of_plans(), r, at.0, b, u.g);
    }
    reveal(op_stands);
    reveal(runs_by);
    x
}

/// The opened plan of op `i`'s record.
spec fn plan_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, i: int) -> PlanOpened<K::Unit> {
    s.path.view().opened.0.spec_plans()[w.r.invocations[w.r.trace.ops[i].step as int].plan as int]
}

/// **Op `i` consults byte `by.1` of cached position `by.0` of cache `on.0`**, by the path's list,
/// at its record's own address. Its plan does not copy and is one that verified startup found fit
/// to run beside a copy (`plan_keeps`), and entry fact `on.1.1` of plan `on.1.0` has the cache's
/// positions.
#[verifier::opaque]
spec fn row_asked<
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
    i: int,
    on: (int, (int, int)),
    by: (int, Addr),
) -> bool {
    let (z, r, raw) = (s.copied(), w.r, s.path.view().opened.1.raw);
    let st = r.invocations[r.trace.ops[i].step as int];
    let (po, c, y, store) = (plan_of(s, w, i), z.caches[on.0], on.1, z.chain[z.of[on.0]]);
    &&& plan_keeps(raw, po, st.plan as int) && !(po.spec_plan_invocation_kind() is Copies)
    &&& 0 <= on.0 < z.caches.len() && 0 < c.rows_per_page && pool_pages(
        st.args,
        w.d.plans[st.plan as int].frame,
        c,
        store.1,
    )
    &&& 0 <= y.0 < raw.plans@.len() && 0 <= y.1 < raw.plans@[y.0].entry@.len() && paged(
        raw.plans@[y.0].entry@[y.1],
    ) && stores_cached_positions(raw.plans@[y.0].entry@[y.1].den(), c)
    &&& 0 <= by.0 < store.1 * c.rows_per_page && cached_position_bytes(st.args, c, by.0).contains(
        by.1,
    ) && contract_consults(w.d, past_run(w.d, r), i).contains(by.1)
}

/// **A page in which the block of record `k` places a position of its batched requests is one that
/// the record is noted to name**, and with `new` one that it is noted to write. `m`: what the block
/// was checked for; `e`: the store, by its block table.
proof fn lemma_row_noted<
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
    k: int,
    m: InvocationCheckInputs,
    e: int,
    page: int,
    new: bool,
)
    requires
        cells_named(s.written(), m, k) && m.cells.len() > 0 && 0 <= e < s.written().chain.len(),
        placed(
            judged_at(m, e).pages,
            judged_at(m, e).batch,
            judged_at(m, e).cells.cells as int,
            new,
        ).contains(page),
    ensures
        ({
            let u = (s.copied().chain[e].0, page);
            row_lies(s.copied(), k, u, new) || u.0 < 0
        }),
{
    let (x, z) = (s.written(), s.copied());
    let store = x.chain[e];
    let pr = PagedInvocation { tables: judged_at(m, e), taken: x.taken[k] };
    let run = PagedRun { records: Seq::empty(), store: store.0, units: store.1, edge: x.edge };
    assert(k < x.taken.len() && coral_runtime_execution::session::sources::record_batched_requests(
        x.step_graph,
        bare(x.lists.2[k]),
        pr,
        run,
    )) by {
        reveal(cells_named);
    }
    let a = lemma_placed_lies(x.step_graph, bare(x.lists.2[k]), pr, run, new, page);
    assert(took(z, k) == x.taken[k] && z.chain == x.chain);
    assert(a.2 == StoreCell { store: store.0, unit: page, cell: a.2.cell });
    assert(took(z, k).lies(a.0, a.1, StoreCell { store: store.0, unit: page, cell: a.2.cell }));
}

/// **What such an op consults of a page lies in one that its record is noted to name, and what it
/// may store there in one that it is noted to write.** `on`: the cache, by the path's list; `by`: a
/// cached position of it and a byte of that position that the op consults.
proof fn lemma_steps_named<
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
    k: (nat, Checkpoint<F>),
    at: (int, int),
    e: (DeviceId, int),
    on: (int, (int, int)),
    by: (int, Addr),
)
    requires
        read_with_copy_stream(s, w, k.0, k.1) && lines_hold(s, w) && op_stands(
            s.path.view().opened.1.raw,
            w.r,
            at.0,
        ),
        0 <= at.0 <= at.1 < w.r.trace.ops.len() && pre_and_apart(w.d, w.r, at.1) && is_device(
            w.d,
            e.0,
        ),
        logged(w.r.logs, e.0, e.1, op_ref(w.r.trace.ops[at.0])) && !off_step_stream(
            w.r.logs[e.0][e.1],
        ),
        row_asked(s, w, at.0, on, by) && runs_steps(plan_of(s, w, at.0).spec_plan_invocation_kind())
            && plan_of(s, w, at.0).spec_table_places().cells@.len() > 0,
    ensures
        ({
            let (z, o) = (s.copied(), w.r.trace.ops[at.0]);
            let u = (z.chain[z.of[on.0]].0, by.0 / z.caches[on.0].rows_per_page as int);
            &&& row_lies(z, o.step as int, u, false) || u.0 < 0
            &&& contract_writes(w.d, past_run(w.d, w.r), at.0).contains(by.1) ==> row_lies(
                z,
                o.step as int,
                u,
                true,
            ) || u.0 < 0
        }),
{
    let (p, z, d, r) = (s.path.view(), s.copied(), w.d, w.r);
    let (raw, o) = (p.opened.1.raw, r.trace.ops[at.0]);
    let (k0, i) = (o.step as int, on.0);
    let st = r.invocations[k0];
    let (q, po, c, y) = (
        st.plan as int,
        p.opened.0.spec_plans()[st.plan as int],
        z.caches[i],
        on.1,
    );
    let store = z.chain[z.of[i]];
    reveal(row_asked);
    let (x, u) = (lemma_runs(s, w, k, at, e), reader_of(s, at, e));
    assert(checked_for(x, st.args) && x.uploads_and_places.1 == po.spec_table_places() && x.tables
        == rows_list(p.update, p.shapes()) && x.raw == raw && x.plan == q && places_opened(
        raw,
        q,
        x.uploads_and_places.1,
    )) by {
        reveal(tables_logged);
    }
    assert(stores_on(x.uploads_and_places.1.cells@, x.tables)) by {
        reveal(checked_for);
    }
    reveal(op_stands);
    assert(path_state(p, d) && opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0)
        && cache_writes_at_slots(raw) && kept_placed(raw) && plans_right(
        raw,
        p.opened.0.spec_plans(),
    ) && raw.den() == d) by {
        reveal(lines_hold);
    }
    lemma_opened_plan::<B, K>(p.opened.0, p.opened.1, p.host.0, q);
    assert(pages_opened(raw, q, po.spec_params()) && names_no_number(raw, q)) by {
        reveal(plans_right);
    }
    let ps = lemma_pools_of(p, d);
    lemma_pools_read_by_tables(p, d, x, ps, po.spec_params());
    assert(i < ps.cs.len() && ps.cs[i].den() == c && ps.of[i] as int == z.of[i]) by {
        reveal(listed_so);
        assert(ps.cs[i].den() == p.pools[i].0);
    }
    // The cache's page has as many cells in the record's tables as its cached positions stand for.
    let key = lemma_cache_read(raw, y, c);
    lemma_steps_kind(s, w, k0);
    assert(z.of[i] < x.tables.len()) by {
        reveal(listed_so);
        lemma_cache_written(raw, ps.cs, ps.of, x.tables, i);
    }
    assert(x.uploads_and_places.1.cells@.len() == x.tables.len()) by {
        reveal(stores_on);
    }
    let t = z.of[i];
    assert(reads_pages(raw, q) && rows_alike(raw, q));
    lemma_page_rows(raw, q, x.uploads_and_places.1, y, key, c.places);
    assert(x.uploads_and_places.1.cells@[t].at.cells == c.places * c.rows_per_page);
    assert(event_writes_at_slots(d, st.plan, event_data(raw, r, at.0).den(), c)) by {
        assert(!by_number(raw, q, c.layout.pool.0)) by {
            reveal(names_no_number);
        }
        lemma_event_by_row(raw, c, q, o.unit as int, o.local as int);
    }
    assert(pool_alone(raw, q, ps.cs[i].layout.pool)) by {
        assert(caches_listed(raw, ps.cs)) by {
            reveal(listed_so);
        }
        lemma_concurrent_page_copies(raw, q, x.uploads_and_places.1, ps.cs);
    }
    let m1 = lemma_op_reads(raw, r, at.0);
    lemma_consults_own_pages(p, d, r, u, x, ps, (i, store.1, (m1, by.0, by.1)));
    // The session noted the same pages of the record's batched requests.
    let (m, page) = (x.block_and_made.1, by.0 / c.rows_per_page as int);
    assert(m.cells.len() > 0 && m.cells == x.uploads_and_places.1.cells@) by {
        reveal(checked_for);
    }
    lemma_row_noted(s, k0, m, t, page, false);
    if contract_writes(d, past_run(d, r), at.0).contains(by.1) {
        lemma_row_noted(s, k0, m, t, page, true);
    }
}

// ---------------------------------------------------------------- The sentence
/// Byte `x` of page `u` is one that op `at.0`, of a record that does not copy, consults on a GPU
/// where it has a part; asked at op `at.1`, up to which every op met its facts and no two race.
pub(super) open spec fn op_asked<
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
    at: (int, int),
    x: Addr,
    u: PageAt,
) -> bool {
    &&& 0 <= at.0 <= at.1 < w.r.trace.ops.len() && pre_and_apart(w.d, w.r, at.1) && !is_copying(
        s.copied(),
        w.r.trace.ops[at.0].step as int,
    )
    &&& !is_host(w.d.devices, x.device) && parts(w.d, w.r, op_ref(w.r.trace.ops[at.0])).contains(
        x.device,
    )
    &&& contract_consults(w.d, past_run(w.d, w.r), at.0).contains(x) && (session_pages(s, w).bytes)(
        x.device,
        u,
    ).contains(x)
}

/// The op's record is noted to name page `u`, and to write it if the op may store byte `x`.
pub(super) open spec fn noted_so<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, i: int, x: Addr, u: PageAt) -> bool {
    let k = w.r.trace.ops[i].step as int;
    k < s.copied().kinds.len() && named_by(s.copied(), k).contains(u) && (contract_writes(
        w.d,
        past_run(w.d, w.r),
        i,
    ).contains(x) ==> written_by(s.copied(), k).contains(u))
}

/// **A step names no page but those that its batched requests list** (`steps_in_pages`). For the
/// pages this is `lemma_step_page`; for the units of the library's own stores, whose store numbers
/// are below 0, the caller shows it.
pub(super) proof fn lemma_steps_in_pages<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_with_copy_stream(s, w, k, ck),
        forall|at: (int, int), x: Addr, u: PageAt| #[trigger]
            op_asked(s, w, at, x, u) && u.0 < 0 ==> noted_so(s, w, at.0, x, u),
    ensures
        steps_in_pages(w.d, w.r, session_pages(s, w)),
{
    let (d, r, z, named) = (w.d, w.r, s.copied(), session_pages(s, w));
    let past = past_run(d, r);
    lemma_ground_ready(s, w, k, ck);
    lemma_lines(s, w, k, ck);
    assert forall|i: int, n: int, x: Addr, u: PageAt|
        0 <= i < r.trace.ops.len() && 0 <= n < r.trace.ops.len() && !named.copies.contains(
            r.trace.ops[i].step as int,
        ) && !is_host(d.devices, x.device) && parts(d, r, op_ref(r.trace.ops[i])).contains(x.device)
            && (i <= n || ev_of(d, r, i).launches.len() > 1) && #[trigger] pre_and_apart(d, r, n)
            && #[trigger] contract_consults(d, past, i).contains(x) && #[trigger] (named.bytes)(
            x.device,
            u,
        ).contains(x) implies named.pages[r.trace.ops[i].step as int].contains(u) && (
    contract_writes(d, past, i).contains(x) ==> named.written[r.trace.ops[i].step as int].contains(
        u,
    )) by {
        assert(i <= n) by {
            lemma_one_launch(s, w, i);
        }
        assert(op_asked(s, w, (i, n), x, u));
        if 0 <= u.0 {
            lemma_step_page(s, w, (k, ck), (i, n), x, u);
        }
        assert(noted_so(s, w, i, x, u));
    }
    reveal(steps_in_pages);
}

/// Each event is one launch where the copies go to the copy stream.
proof fn lemma_one_launch<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, i: int)
    requires
        lines_hold(s, w) && 0 <= i < w.r.trace.ops.len(),
    ensures
        ev_of(w.d, w.r, i).launches.len() == 1,
{
    let (d, r, raw) = (w.d, w.r, s.path.view().opened.1.raw);
    reveal(lines_hold);
    assert(lone_launches(d)) by {
        reveal(copy_stream_eligible);
    }
    lemma_op_there(raw, r, i);
    let o = r.trace.ops[i];
    assert(plan_event(d, o.plan, o.unit as int, o.local as int));
    reveal(lone_launches);
}

/// **A byte of a page belongs to a cached position of a cache of its store, at the address that the
/// pool has in record `k` too.** Returns the cache, the cached position, and an entry fact that has
/// the cache's positions.
proof fn lemma_row_here<S: coral_runtime_table_checks::served_list::PlacedList>(
    g: CopyGround,
    k: int,
    x: Addr,
    u: PageAt,
) -> (t: (int, int, (int, int)))
    requires
        g.ready::<S>() && 0 <= k < g.r.invocations.len() && 0 <= u.0 && g.bytes(
            x.device,
            u,
        ).contains(x),
    ensures
        ({
            let (z, c) = (g.z, g.z.caches[t.0]);
            &&& 0 <= t.0 < z.caches.len() && 0 < c.rows_per_page && u == (
                z.chain[z.of[t.0]].0,
                t.1 / c.rows_per_page as int,
            ) && 0 <= t.1 < z.chain[z.of[t.0]].1 * c.rows_per_page
            &&& cached_position_bytes(g.args(k), c, t.1).contains(x) && g.cache_read(t.0, t.2)
            &&& pool_pages(
                g.args(k),
                z.raw.den().plans[g.r.invocations[k].plan as int].frame,
                c,
                z.chain[z.of[t.0]].1,
            )
        }),
{
    let z = g.z;
    let (i, v) = choose|i: int, v: int|
        0 <= i < z.caches.len() && z.chain[z.of[i]].0 == u.0 && 0 <= u.1 < z.chain[z.of[i]].1
            && z.caches[i].rows_per_page > 0 && 0 <= v && v / z.caches[i].rows_per_page == u.1
            && #[trigger] cached_position_bytes(g.args(0), z.caches[i], v).contains(x);
    let (c, units) = (z.caches[i], z.chain[z.of[i]].1);
    let y = lemma_same_place::<S>(g, i, k);
    assert(cached_position_bytes(g.args(k), c, v) == cached_position_bytes(g.args(0), c, v));
    coral_math::index::lemma_place_of_pages(v, units, c.rows_per_page);
    assert(pool_pages(g.args(k), z.raw.den().plans[g.r.invocations[k].plan as int].frame, c, units))
        by {
        reveal(CopyGround::stores);
    }
    (i, v, y)
}

/// **An op whose plan has no tables of pages consults no byte of a cached position** (`row_asked`).
proof fn lemma_tableless<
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
    i: int,
    on: (int, (int, int)),
    by: (int, Addr),
)
    requires
        lines_hold(s, w) && op_stands(s.path.view().opened.1.raw, w.r, i) && row_asked(
            s,
            w,
            i,
            on,
            by,
        ) && plan_of(s, w, i).spec_table_places().cells@.len() == 0 && !(plan_of(
            s,
            w,
            i,
        ).spec_plan_invocation_kind() is Proposes),
    ensures
        false,
{
    let (p, z, d, r) = (s.path.view(), s.copied(), w.d, w.r);
    let (raw, o) = (p.opened.1.raw, r.trace.ops[i]);
    let st = r.invocations[o.step as int];
    let (q, po, c, units) = (
        st.plan as int,
        plan_of(s, w, i),
        z.caches[on.0],
        z.chain[z.of[on.0]].1,
    );
    reveal(row_asked);
    assert(path_state(p, d) && raw.den() == d && opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0)
        && cache_writes_at_slots(raw) && kept_placed(raw) && plans_right(
        raw,
        p.opened.0.spec_plans(),
    )) by {
        reveal(lines_hold);
    }
    assert(q < raw.plans@.len() && o.unit < raw.plans@[q].units@.len() && o.local < contract_of(
        d,
        st.plan,
        o.unit as int,
    ).events.len() && contract_of(d, st.plan, o.unit as int).events[o.local as int] == event_data(
        raw,
        r,
        i,
    ).den()) by {
        reveal(op_stands);
    }
    let ps = lemma_pools_of(p, d);
    assert(on.0 < ps.cs.len() && ps.cs[on.0].den() == c && caches_listed(raw, ps.cs)) by {
        reveal(listed_so);
        assert(ps.cs[on.0].den() == p.pools[on.0].0);
    }
    lemma_opened_plan::<B, K>(p.opened.0, p.opened.1, p.host.0, q);
    assert(places_opened(raw, q, po.spec_table_places())) by {
        reveal(plan_ok);
    }
    let key = lemma_cache_read(raw, on.1, c);
    lemma_not_by_number(raw, p.opened.0.spec_plans(), q, c.layout.pool.0);
    lemma_event_by_row(raw, c, q, o.unit as int, o.local as int);
    lemma_none_named(raw, r, i, po.spec_table_places(), (ps.cs, on.0, units), by);
}

/// **An op whose plan only proposes consults no byte of a cached position** (`row_asked`). It reads
/// none (`names_no_page`). It may store none, since such a plan leaves alone what any plan finds at
/// its start (`keeps_apart`) or stores into no cached position at all. What the plan keeps for
/// itself lies in no listed cache.
proof fn lemma_proposing<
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
    i: int,
    on: (int, (int, int)),
    by: (int, Addr),
)
    requires
        s.holds() && s.is_run(w) && lines_hold(s, w) && op_stands(
            s.path.view().opened.1.raw,
            w.r,
            i,
        ) && row_asked(s, w, i, on, by) && plan_of(s, w, i).spec_plan_invocation_kind() is Proposes,
        ground_of(s, w).ready::<L::Kinds>() && by_word(s.path.view().opened.1.raw, on.1),
    ensures
        false,
{
    let (p, z, d, r, g) = (s.path.view(), s.copied(), w.d, w.r, ground_of(s, w));
    let (raw, o) = (p.opened.1.raw, r.trace.ops[i]);
    let k0 = o.step as int;
    let st = r.invocations[k0];
    let (q, po, c, units) = (
        st.plan as int,
        plan_of(s, w, i),
        z.caches[on.0],
        z.chain[z.of[on.0]].1,
    );
    let (at, e, m0) = ((o.unit as int, o.local as int), event_data(raw, r, i), past_mem(d, r, i));
    reveal(row_asked);
    assert(path_state(p, d) && raw.den() == d && opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0)
        && cache_writes_at_slots(raw) && kept_placed(raw) && kept_stated(raw) && plans_right(
        raw,
        p.opened.0.spec_plans(),
    )) by {
        reveal(lines_hold);
    }
    let ps = lemma_pools_of(p, d);
    assert(on.0 < ps.cs.len() && ps.cs[on.0].den() == c && caches_listed(raw, ps.cs)) by {
        reveal(listed_so);
        assert(ps.cs[on.0].den() == p.pools[on.0].0);
    }
    let b = ps.cs[on.0].layout.pool;
    let m1 = lemma_op_reads(raw, r, i);
    reveal(op_stands);
    // It reads none.
    lemma_names_no_page(raw, q, ps.cs);
    assert(pool_alone(raw, q, b) && event_elsewhere(raw, q, at, b)) by {
        reveal(reads_nothing_in);
    }
    lemma_event_silent(raw, q, at, e, b);
    // It may store none.
    assert(!views_write_bytes(m0, st.args, e.den().writes).contains(by.1)) by {
        if keeps_apart(raw, q) {
            assert(contracts_safe(d)) by {
                super::slots::lemma_plan_facts(s, w);
                reveal(readout_facts);
            }
            assert(records_placed(d, r, g.h.session_places) && record_ranges_from_open(raw, r, g.h))
                by {
                reveal(CopyGround::records);
            }
            assert(off_host(raw, on.1.0, raw.plans@[on.1.0].entry@[on.1.1])) by {
                reveal(CopyGround::planned);
                reveal(one_place_each);
            }
            lemma_apart_none_written(raw, r, g.h, k0, on.1, (c, units), (at, m0));
            assert(contract_of(d, st.plan, at.0).events[at.1] == e.den());
            assert(cached_position_bytes(r.invocations[k0].args, c, by.0).contains(by.1));
            assert(!views_write_bytes(m0, st.args, e.den().writes).contains(by.1));
        } else {
            assert(stores_no_rows(raw, q)) by {
                reveal(plans_right);
                assert(pages_opened(raw, q, po.spec_params()));
            }
            lemma_event_no_slot(raw, q, at, e);
            lemma_opened_plan::<B, K>(p.opened.0, p.opened.1, p.host.0, q);
            lemma_not_by_number(raw, p.opened.0.spec_plans(), q, c.layout.pool.0);
            let key = lemma_cache_read(raw, on.1, c);
            lemma_event_by_row(raw, c, q, at.0, at.1);
            assert(event_writes_at_slots(d, st.plan, e.den(), c));
            lemma_not_stored((d, st.plan), e.den(), (c, units), (m0, st.args), by.0, by.1);
            assert(!views_write_bytes(m0, st.args, e.den().writes).contains(by.1));
        }
    }
    reveal(other_reads_apart);
    lemma_silent_reads(
        (d, st.plan),
        (raw.plans@[q].frame, e, b),
        (c, units),
        (m0, m1, st.args),
        by.0,
        by.1,
    );
}

/// A plan that does not copy names no buffer by its record's numbers.
proof fn lemma_not_by_number<U>(raw: DeploymentData, opened: Seq<PlanOpened<U>>, q: int, b: nat)
    requires
        plans_right(raw, opened) && 0 <= q < opened.len() && !(
        opened[q].spec_plan_invocation_kind() is Copies),
    ensures
        !by_number(raw, q, b),
{
    assert(names_no_number(raw, q)) by {
        reveal(plans_right);
    }
    reveal(names_no_number);
}

/// **An op whose plan has tables names the page of a byte that it consults (`row_asked`), as its
/// record is noted**: its entry in the log stands on the steps' queue. `at`: the op, and the one at
/// which it is asked.
proof fn lemma_tabled<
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
    k: (nat, Checkpoint<F>),
    at: (int, int),
    on: (int, (int, int)),
    by: (int, Addr),
)
    requires
        read_with_copy_stream(s, w, k.0, k.1) && lines_hold(s, w) && op_stands(
            s.path.view().opened.1.raw,
            w.r,
            at.0,
        ) && row_asked(s, w, at.0, on, by),
        0 <= at.0 <= at.1 < w.r.trace.ops.len() && pre_and_apart(w.d, w.r, at.1),
        !is_host(w.d.devices, by.1.device) && parts(w.d, w.r, op_ref(w.r.trace.ops[at.0])).contains(
            by.1.device,
        ),
        runs_steps(plan_of(s, w, at.0).spec_plan_invocation_kind()) && plan_of(
            s,
            w,
            at.0,
        ).spec_table_places().cells@.len() > 0,
    ensures
        ({
            let (z, o) = (s.copied(), w.r.trace.ops[at.0]);
            let u = (z.chain[z.of[on.0]].0, by.0 / z.caches[on.0].rows_per_page as int);
            &&& row_lies(z, o.step as int, u, false) || u.0 < 0
            &&& contract_writes(w.d, past_run(w.d, w.r), at.0).contains(by.1) ==> row_lies(
                z,
                o.step as int,
                u,
                true,
            ) || u.0 < 0
        }),
{
    let (p, d, r, dev) = (s.path.view(), w.d, w.r, by.1.device);
    let o = r.trace.ops[at.0];
    assert(device_ran_logged_calls(d, r) && submission_prefix_rules(d, r) && invocations_args_ok(
        d,
        r,
    ) && seal_physical(d) && p.opened.1.raw.den() == d) by {
        reveal(lines_hold);
    }
    // What ran on a GPU stands in its log (`device_ran_logged_calls`).
    let m = lemma_gpu_part_logged(d, r, at.0, dev);
    assert(!(plan_of(s, w, at.0).spec_plan_invocation_kind() is Copies)
        && p.lists.2[o.step as int].plan == r.invocations[o.step as int].plan) by {
        lemma_step_listed(s, w, at.0);
    }
    lemma_on_steps(s, w, (dev, m), op_ref(o));
    lemma_part_listed(p.opened.1.raw, r, at.0, dev);
    lemma_steps_named(s, w, k, at, (dev, m), on, by);
}

/// The record of an op is on the session's lists, with the plan that it ran.
proof fn lemma_step_listed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, i: int)
    requires
        lines_hold(s, w) && op_stands(s.path.view().opened.1.raw, w.r, i),
    ensures
        ({
            let (p, k) = (s.path.view(), w.r.trace.ops[i].step as int);
            &&& 0 <= k < w.r.invocations.len() && k < p.lists.2.len() && k < s.copied().kinds.len()
                && p.lists.2[k].plan == w.r.invocations[k].plan
            &&& w.r.invocations[k].plan < p.opened.1.raw.plans@.len() && p.opened.1.raw.plans@.len()
                == p.opened.0.spec_plans().len()
        }),
{
    let p = s.path.view();
    reveal(lines_hold);
    lemma_path(p, w.d, w.r);
    lemma_records_are(p.lists.2, w.r);
    assert(w.r.trace.ops[i].step < w.r.invocations.len()
        && w.r.invocations[w.r.trace.ops[i].step as int].plan < p.opened.1.raw.plans@.len()) by {
        reveal(op_stands);
    }
    lemma_opened_plan::<B, K>(
        p.opened.0,
        p.opened.1,
        p.host.0,
        w.r.invocations[w.r.trace.ops[i].step as int].plan as int,
    );
}

/// **A step names bytes of no page but those of its record's batched requests, and may store into
/// none but those of its new positions** (`concurrent_copies::steps_in_pages`), at one op and for
/// one byte of a page. `at`: the op, and the one up to which every op met its facts and no two
/// race. Beside the read, it needs the ground on which the names of a copy rest (`ground_of`): each
/// cache is read off a fact, and each pool has one address.
pub(super) proof fn lemma_step_page<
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
    k: (nat, Checkpoint<F>),
    at: (int, int),
    x: Addr,
    u: PageAt,
)
    requires
        read_with_copy_stream(s, w, k.0, k.1) && ground_of(s, w).ready::<L::Kinds>() && op_asked(
            s,
            w,
            at,
            x,
            u,
        ) && 0 <= u.0,
    ensures
        noted_so(s, w, at.0, x, u),
{
    let (p, d, r, g, i) = (s.path.view(), w.d, w.r, ground_of(s, w), at.0);
    let (raw, k0) = (p.opened.1.raw, r.trace.ops[i].step as int);
    lemma_lines(s, w, k.0, k.1);
    assert(op_stands(raw, r, i) && raw.den() == d) by {
        reveal(lines_hold);
        lemma_op_stands(raw, r, i, at.1);
    }
    lemma_step_listed(s, w, i);
    // The byte is one of a cached position, at record 0's address, which is also this record's.
    assert(g.bytes(x.device, u).contains(x));
    let (c0, v, y) = lemma_row_here::<L::Kinds>(g, k0, x, u);
    // Its plan does not copy: it only proposes, or keeps to its record's tables, or has none.
    lemma_noted_kind(s, w, k0);
    let (q, po) = (r.invocations[k0].plan as int, plan_of(s, w, i));
    assert(plan_keeps(raw, po, q)) by {
        assert(copy_stream_eligible(raw, p.opened.0.spec_plans())) by {
            reveal(lines_hold);
        }
        reveal(copy_stream_eligible);
    }
    assert(row_asked(s, w, i, (c0, y), (v, x))) by {
        reveal(row_asked);
    }
    if po.spec_plan_invocation_kind() is Proposes {
        lemma_proposing(s, w, i, (c0, y), (v, x));
    } else if po.spec_table_places().cells@.len() == 0 {
        lemma_tableless(s, w, i, (c0, y), (v, x));
    } else {
        lemma_tabled(s, w, k, at, (c0, y), (v, x));
    }
}

/// **A cache's pool has in record `k` the address that it has in record 0**, and some plan's entry
/// fact reads the cache.
proof fn lemma_same_place<S: coral_runtime_table_checks::served_list::PlacedList>(
    g: CopyGround,
    i: int,
    k: int,
) -> (y: (int, int))
    requires
        g.ready::<S>() && 0 <= i < g.z.caches.len() && 0 <= k < g.r.invocations.len(),
    ensures
        g.args(k).base[g.z.caches[i].layout.pool] == g.args(0).base[g.z.caches[i].layout.pool],
        g.cache_read(i, y),
{
    let y = g.lemma_cache_known::<S>(i);
    g.lemma_pool_of(i, y);
    g.lemma_place::<S>(y, k);
    y
}

} // verus!
