//! **The token record's block passes its upload's check** (`lemma_block_checked`): the steps from
//! the copy's log entry to `lemma_upload_facts`.
//!
//! The entry is of an upload item, and that item is a copy unit of the record's plan. If the unit
//! states a fact, it is an upload of the block (`uploads_opened`), with a chain: inbox, slot, GPU
//! buffer. The call names the chain's two ends, and the fill left the block's part in the slot
//! (`lemma_slot_has`). So a memory after the copy has the part at both ends (`lemma_ends_hold`). It
//! also still has the block table's words, since no event of the plan writes them. Then
//! `lemma_upload_facts` gives each fact.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::launches::lemma_built_event;
#[cfg(verus_keep_ghost)]
use super::records_sent::sent_checked;
#[cfg(verus_keep_ghost)]
use super::records_upload::{
    copies_ask_none, lemma_upload_off_host, writes_off_host, ints_within, lemma_ends_hold,
    lemma_rows_apart, lemma_table_logged, lemma_upload_facts, lemma_words_carried, new_cells_apart,
    table_read as buffer_read, uploads_tied,
};
#[cfg(verus_keep_ghost)]
use super::records_upload::{store_checked, words_of};
#[cfg(verus_keep_ghost)]
use super::slots::{lemma_copy_words, lemma_plan_facts, plan_facts};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::{inbox_given, part_item, part_taken};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{lemma_planned_at, runs_subs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::kept::entry_word_buffer;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_args::{lemma_entry_word_read, lemma_read_buffer};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{
    keys_opened, lemma_copy_says_none, opened_ok, plan_ok,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::{kinds_opened, params_opened, plain_opened};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::submit::pass::pass_made;
#[cfg(verus_keep_ghost)]
use super::records_upload::lemma_table_passed;
use super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::plan_takes::opened_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_build_asked, lemma_build_checked, lemma_later_parts, lemma_submit_listed,
    lemma_words_sent,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{build_asks, build_gives};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state, table_kept};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{
    lemma_state_pages, lemma_state_rows, lemma_state_table,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::{
    lemma_plans_tabled, pass_table_index, rows_list, steps_tabled,
};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
use coral_runtime_execution::session::sources::{PagedInvocation, PagedRun};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::{has_bytes, log_left, upload_checked};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::apart_kv::cells_apart::new_steps_apart_from_older;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::apart_kv::slot_fact::lemma_table_fact_loads;
use coral_runtime_table_checks::staged_facts::apart_kv::KvIds;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::block_table::pages_there;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::buffer_holds_words;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{fact_in, params_are};
use coral_runtime_table_checks::staged_facts::record_check::{InvocationCheckInputs, InvocationPlaces};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::block_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{
    judged_for, plan_reads_block_table, step_checked, table_checked,
};
use coral_runtime_table_checks::staged_facts::record_group::StepTableUpdate;
use coral_runtime_table_checks::staged_facts::record_open::UploadChain;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{
    apart_in, chain_ok, cells_opened, lemma_const_bytes, slot_whole,
};
use coral_runtime_table_checks::staged_facts::record_uploads::{BlockUpload, FactFrom};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_uploads::{
    copies_words_to_host, cell_on_host, copies_ask_nothing, copy_states, of_table, stated,
    table_ids, upload_holds, upload_known, upload_opened, uploads_hold, uploads_opened,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::{
    contract_at, table_opened, update_opened, updates_opened,
};
use coral_runtime_table_checks::staged_facts::table_words::SpecTableShape;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_of::stores_on;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_words::{is_table, plan_reads, table_read};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::whole_write::{
    lemma_whole_bytes, lemma_whole_reads, reads_whole, writes_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::contract_check::{contract_safe, facts_are_integer};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::accesses_in_frame::contracts_safe;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::named::lemma_copy_reads_named;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::plan::lemma_copy_planned;
use coral_plan_ir::data::{DeploymentData, FrameData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_unit_contract, lemma_view_den};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::{kept_stated, same_buffer};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::only_upload::never_written;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{lemma_item_parts, occurrence, owner_id};
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, buffer_bytes, buffer_device, cells_in, contract_of, event_on_devices, event_states,
    fact_loads, is_host, launched_on, events_touch_own_devices, may_touch, plan_event,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_footprint, views_write_bytes};
use coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId, Mem, ParamId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, byte_range, same_outside};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::staged_tables::only_upload_writes;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{event_of, is_upload, parts};
use super::slot_fills::FillAt;
#[cfg(verus_keep_ghost)]
use super::slot_fills::lemma_same_range;
#[cfg(verus_keep_ghost)]
use super::uploads_sent::{entry_sent, fill_alone, lemma_slot_has, upload_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_check::plain::{lemma_plain_fact, plain_checked},
    record_writer::plain::{plain_plan, ProposingPlanWriter},
};
use coral_runtime_table_checks::staged_facts::record_check::plain::PlainCheckInputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_writer::plain::facts_placed;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::EventRef;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The copy that the entry is of
/// **Unit `at.1` of plan `at.0` is one copy with a host**, and under the arguments `args` it reads
/// exactly the slot `c.0` and writes exactly the GPU range `c.1`, whatever the memory.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn copy_made(
    raw: DeploymentData,
    at: (int, int),
    args: Args,
    c: (DevRange, DevRange),
) -> bool {
    let (q, u) = at;
    let kd = contract_at(raw, q, u);
    &&& input_bounds_ok(raw) && 0 <= q < raw.plans@.len() && 0 <= u < raw.plans@[q].units@.len()
        && args_ok(raw.den(), q as nat, args)
    &&& contract_of(raw.den(), q as nat, u) == kd.den() && kd.events@.len() == 1
    &&& kd.events@[0].launches@.len() == 1 && kd.events@[0].launches@[0].peer is Some
    &&& forall|m: Mem| #[trigger] views_footprint(m, args, kd.den().events[0].reads) == c.0.addrs()
    &&& forall|m: Mem| #[trigger]
        views_write_bytes(m, args, kd.den().events[0].writes)
            == c.1.addrs()
    // It writes on a GPU, so it is not a copy that brings bytes to the host.
    &&& !copies_words_to_host(raw, q, u)
}

/// A range's bytes, from its first address.
proof fn lemma_range_bytes(r: DevRange)
    ensures
        r.addrs() == byte_range(r.addr(), r.len()),
{
    assert(r.addrs() =~= byte_range(r.addr(), r.len()));
}

/// The upload `qi.1` of listed record `qi.0`, whose copy is `c`, is such a unit of the record's
/// plan, and its one launch is on the item's device.
pub(in crate::execution_state) proof fn lemma_copy_made<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        path_holds(p, d, r) && upload_of(p.lists, qi, c),
        plan_facts(p, d) && input_bounds_ok(p.opened.1.raw),
    ensures
        ({
            let (w, st) = (p.lists.0[qi.0].ws[qi.1], r.invocations[qi.0]);
            &&& copy_made(p.opened.1.raw, (st.plan as int, w.unit as int), st.args, (c.1, c.2))
                && w.local == 0
            &&& contract_of(d, st.plan, w.unit as int).events[0].launches.len() == 1
            &&& contract_of(d, st.plan, w.unit as int).events[0].launches[0].device == owner_id(
                p.sides,
                w.owner,
            )
            &&& contract_of(d, st.plan, w.unit as int).events[0].launches[0].peer matches Some(h)
                && is_host(d.devices, h)
            &&& qi.0 < r.invocations.len()
        }),
{
    let (l, q, i, raw) = (p.lists, qi.0, qi.1, p.opened.1.raw);
    let (w, st) = (l.0[q].ws[i], r.invocations[q]);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(l.2, r);
    assert(runs_subs(r, l.2)) by {
        reveal(runs_subs);
    }
    reveal(upload_of);
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, l, q);
    lemma_built_event((d, r, p.sides), p.host, q as nat, l.0[q].ws, i);
    assert(args_ok(d, st.plan, st.args)) by {
        reveal(built);
    }
    lemma_item_parts(p.sides, q as nat, w);
    let e = occurrence(q as nat, w);
    let ev = event_of(d, r, e);
    let dev = owner_id(p.sides, w.owner);
    reveal(is_upload);
    let (v, u) = (st.plan as int, w.unit as int);
    assert(raw.plans@.len() == d.plans.len() && d.plans[v].units.len()
        == raw.plans@[v].units@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_bounds_unit(raw, v, u);
    lemma_unit_contract(raw, v, u);
    let kd = contract_at(raw, v, u);
    lemma_contract_den(kd);
    let (k2, _, _) = lemma_copy_planned(raw, v, u, st.args, w.local as int);
    assert(kd.den() == k2.den() && w.local == 0);
    lemma_event_den(kd.events@[0]);
    lemma_launch_den(kd.events@[0].launches@[0]);
    assert(ev.launches[0].device == dev) by {
        assert(launched_on(ev, dev));
    }
    reveal(built_item);
    lemma_range_bytes(c.1);
    assert forall|m: Mem| #[trigger]
        views_footprint(m, st.args, kd.den().events[0].reads) == c.1.addrs() by {
        lemma_copy_words::<B>(ev.launches, dev, st.args, c.1, c.2, m);
        lemma_copy_reads_named(k2, st.args, m, c.1.addr(), c.1.len() as int);
    }
    lemma_upload_off_host(d, r, e);
    lemma_off_host(raw, v, u);
    reveal(copy_made);
}

/// A copy whose first event writes in a buffer that is on no host does not bring bytes to the host.
proof fn lemma_off_host(raw: DeploymentData, q: int, u: int)
    requires
        0 <= q < raw.plans@.len() && 0 <= u < raw.plans@[q].units@.len(),
        contract_at(raw, q, u).events@.len() > 0 && writes_off_host(
            raw.den(),
            q as nat,
            contract_at(raw, q, u).den().events[0],
        ),
    ensures
        !copies_words_to_host(raw, q, u),
{
    let d = raw.den();
    let (f, kd) = (raw.plans@[q].frame, contract_at(raw, q, u));
    let v = kd.events@[0];
    lemma_contract_den(kd);
    lemma_event_den(v);
    reveal(DeploymentData::den);
    reveal(PlanData::den);
    let e = kd.den().events[0];
    let (w, b) = choose|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) && !is_host(
            d.devices,
            buffer_device(d.plans[q].frame, b),
        );
    lemma_view_den(v.writes@[w]);
    let us = v.writes@[w].den().write_units;
    let c = choose|c: int| 0 <= c < us.len() && (#[trigger] us[c]).buffer == b;
    let cell = v.writes@[w].write_units@[c];
    assert(us[c] == cell.den());
    if copies_words_to_host(raw, q, u) {
        reveal(copies_words_to_host);
        assert(cell_on_host(raw, f, cell));
        let al = f.buffers@[cell.buffer.0 as int].alloc;
        assert(b == BufferId(cell.buffer.0 as nat) && d.plans[q].frame == f.den());
        assert(buffer_device(f.den(), b) == DeviceId(f.allocs@[al as int].device as nat)) by {
            reveal(FrameData::den);
        }
        assert(d.devices[f.allocs@[al as int].device as int]
            == raw.devices@[f.allocs@[al as int].device as int].den());
        assert(is_host(d.devices, buffer_device(d.plans[q].frame, b)));
    }
}

// ---------------------------------------------------------------- Its two ends are the chain's
/// Two ranges of the same length, more than 0, one inside the other, start at one address.
proof fn lemma_same_start(a: Addr, b: Addr, n: nat)
    requires
        0 < n && byte_range(b, n).subset_of(byte_range(a, n)),
    ensures
        a == b,
{
    let last = addr_plus(b, n - 1);
    assert(byte_range(b, n).contains(b) && byte_range(b, n).contains(last));
    assert(byte_range(a, n).contains(b) && byte_range(a, n).contains(last));
}

/// The chain's slot and its GPU buffer are there, `len` bytes each.
proof fn lemma_chain_buffers(raw: DeploymentData, q: int, ch: UploadChain, args: Args)
    requires
        chain_ok(raw, q, ch) && 0 <= q < raw.plans@.len() && args_ok(raw.den(), q as nat, args),
    ensures
        0 < ch.len && args.base.contains_key(BufferId(ch.slot.0 as nat)) && args.base.contains_key(
            BufferId(ch.dev.0 as nat),
        ),
        buffer_bytes(args, raw.den().plans[q].frame, BufferId(ch.slot.0 as nat)) == byte_range(
            args.base[BufferId(ch.slot.0 as nat)],
            ch.len as nat,
        ),
{
    reveal(chain_ok);
    reveal(slot_whole);
    lemma_const_bytes(raw, q as nat, args, ch.dev.0, ch.len as int);
    lemma_const_bytes(raw, q as nat, args, ch.slot.0, ch.len as int);
}

/// The copy's two ranges start where its unit's whole read and whole write do.
pub(super) proof fn lemma_whole_ends(
    raw: DeploymentData,
    at: (int, int),
    ch: UploadChain,
    args: Args,
    c: (DevRange, DevRange),
)
    requires
        copy_made(raw, at, args, c) && c.0.len() == c.1.len() && 0 < ch.len,
        writes_whole(contract_at(raw, at.0, at.1), ch.dev, ch.len as int) && reads_whole(
            contract_at(raw, at.0, at.1),
            ch.slot,
            ch.len as int,
        ),
        args.base.contains_key(BufferId(ch.slot.0 as nat)) && args.base.contains_key(
            BufferId(ch.dev.0 as nat),
        ),
    ensures
        c.0.addr() == args.base[BufferId(ch.slot.0 as nat)] && c.1.addr() == args.base[BufferId(
            ch.dev.0 as nat,
        )] && c.0.len() == ch.len,
{
    let kd = contract_at(raw, at.0, at.1);
    let (m, n): (Mem, int) = (arbitrary(), ch.len as int);
    let (from, to) = (args.base[BufferId(ch.slot.0 as nat)], args.base[BufferId(ch.dev.0 as nat)]);
    lemma_contract_den(kd);
    lemma_range_bytes(c.0);
    lemma_range_bytes(c.1);
    assert(kd.den().events[0] == kd.events@[0].den() && views_footprint(
        m,
        args,
        kd.den().events[0].reads,
    ) == c.0.addrs() && views_write_bytes(m, args, kd.den().events[0].writes) == c.1.addrs()) by {
        reveal(copy_made);
    }
    lemma_whole_bytes(kd, ch.dev, n, m, args);
    lemma_same_range(c.1.addr(), c.1.len(), to, n as nat);
    lemma_whole_reads(kd, ch.slot, n, m, args);
    lemma_same_start(c.0.addr(), from, n as nat);
}

/// **A copy unit writes no byte of a buffer that only another unit writes.**
proof fn lemma_copy_misses(
    raw: DeploymentData,
    at: (int, int),
    args: Args,
    c: (DevRange, DevRange),
    by: (int, BufferId),
)
    requires
        copy_made(raw, at, args, c) && copies_ask_nothing(raw, at.0),
        only_upload_writes(raw.den(), at.0 as nat, by.0, 0, by.1) && by.0 != at.1,
    ensures
        c.1.addrs().disjoint(buffer_bytes(args, raw.den().plans[at.0].frame, by.1)),
{
    let ((q, unit), d) = (at, raw.den());
    let m: Mem = arbitrary();
    lemma_copy_event(raw, at, args, c, m);
    reveal(only_upload_writes);
    assert(views_write_bytes(m, args, contract_of(d, q as nat, unit).events[0].writes)
        == c.1.addrs());
}

/// The copy's event is one of the plan, asks nothing before it and writes the copy's range.
proof fn lemma_copy_event(
    raw: DeploymentData,
    at: (int, int),
    args: Args,
    c: (DevRange, DevRange),
    m: Mem,
)
    requires
        copy_made(raw, at, args, c) && copies_ask_nothing(raw, at.0),
    ensures
        0 <= at.0 && plan_event(raw.den(), at.0 as nat, at.1, 0) && args_ok(
            raw.den(),
            at.0 as nat,
            args,
        ),
        ints_hold(contract_of(raw.den(), at.0 as nat, at.1).events[0].int_pre, m, args),
        views_write_bytes(m, args, contract_of(raw.den(), at.0 as nat, at.1).events[0].writes)
            == c.1.addrs(),
{
    reveal(copy_made);
    lemma_contract_den(contract_at(raw, at.0, at.1));
    lemma_unit_there(raw, at.0, at.1);
    lemma_event_asks_nothing(raw, at.0, at.1, m, args);
}

/// **The copy goes from the chain's slot to the chain's GPU buffer**, each whole, and the two share
/// no byte.
pub(in crate::execution_state) proof fn lemma_chain_ends(
    raw: DeploymentData,
    q: int,
    of: (InvocationPlaces, BlockUpload, UploadChain),
    args: Args,
    c: (DevRange, DevRange),
)
    requires
        copy_made(raw, (q, of.1.unit as int), args, c) && c.0.len() == c.1.len(),
        upload_opened(raw, q, of.0, of.1, of.2) && copies_ask_nothing(raw, q),
    ensures
        ({
            let (slot, dev) = (BufferId(of.1.slot.0 as nat), BufferId(of.1.dev.0 as nat));
            &&& args.base.contains_key(slot) && c.0.addr() == args.base[slot]
            &&& args.base.contains_key(dev) && c.1.addr() == args.base[dev]
        }),
        0 < of.2.len && c.0.len() == of.2.len && c.0.addrs().disjoint(c.1.addrs()),
{
    let (_, u, ch) = of;
    let (unit, slot) = (u.unit as int, BufferId(of.1.slot.0 as nat));
    assert(chain_ok(raw, q, ch) && ch.by == (u.unit, 0usize) && ch.dev == u.dev && ch.slot
        == u.slot) by {
        reveal(upload_opened);
    }
    assert(0 <= q < raw.plans@.len() && args_ok(raw.den(), q as nat, args)) by {
        reveal(copy_made);
    }
    lemma_chain_buffers(raw, q, ch, args);
    assert(writes_whole(contract_at(raw, q, unit), ch.dev, ch.len as int) && reads_whole(
        contract_at(raw, q, unit),
        ch.slot,
        ch.len as int,
    ) && only_upload_writes(raw.den(), q as nat, ch.from as int, 0, slot) && ch.from != unit) by {
        reveal(chain_ok);
    }
    lemma_whole_ends(raw, (q, unit), ch, args, c);
    // The slot's one writer is the fill, which is another unit.
    lemma_copy_misses(raw, (q, unit), args, c, (ch.from as int, slot));
    lemma_range_bytes(c.0);
}

/// A copy to a GPU has no integer fact before it, so every memory meets them.
proof fn lemma_event_asks_nothing(raw: DeploymentData, q: int, unit: int, m: Mem, args: Args)
    requires
        copies_ask_nothing(raw, q),
        0 <= unit < raw.plans@[q].units@.len(),
        contract_at(raw, q, unit).events@.len() == 1 && contract_at(
            raw,
            q,
            unit,
        ).events@[0].launches@.len() == 1,
        contract_at(raw, q, unit).events@[0].launches@[0].peer is Some && !copies_words_to_host(
            raw,
            q,
            unit,
        ),
    ensures
        ints_hold(contract_at(raw, q, unit).den().events[0].int_pre, m, args),
{
    let kd = contract_at(raw, q, unit);
    reveal(copies_ask_nothing);
    assert(raw.plans@[q].units@[unit] == raw.plans@[q].units@[unit]);
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
}

// ---------------------------------------------------------------- The bytes that it stages
/// **The slot has the block's part**: the chain's fill is the plan's, alone at its slot, and the
/// record's inbox has the part.
pub(in crate::execution_state) proof fn lemma_part_staged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    of: (InvocationPlaces, BlockUpload, UploadChain),
    block: Seq<u8>,
)
    requires
        path_holds(p, p.opened.1.raw.den(), r) && upload_of(p.lists, qi, c),
        0 <= r.invocations[qi.0].plan < p.opened.1.raw.plans@.len(),
        upload_opened(p.opened.1.raw, r.invocations[qi.0].plan as int, of.0, of.1, of.2),
        c.1.addr() == r.invocations[qi.0].args.base[BufferId(of.1.slot.0 as nat)] && c.1.len()
            == of.2.len,
        inbox_given(p.lists.0[qi.0].frame, p.lists.0[qi.0].ws, of.0.parts@, block),
    ensures
        of.1.part.start <= of.1.part.end <= block.len(),
        c.3 == block.subrange(of.1.part.start as int, of.1.part.end as int),
{
    let (places, u, ch) = of;
    let (raw, st, x) = (p.opened.1.raw, r.invocations[qi.0], p.lists.0[qi.0]);
    let f = FillAt {
        d: raw,
        at: (st.plan as int, ch.from as int),
        slot: u.slot,
        inbox: u.part.buffer,
        n: ch.len as int,
        args: st.args,
    };
    reveal(upload_opened);
    assert(fill_alone(f)) by {
        reveal(chain_ok);
        reveal(fill_alone);
        assert(f.n / 4 == ch.fill);
    }
    assert(part_taken(x.frame, x.ws, u.part, block)) by {
        reveal(inbox_given);
        let k = places.parts@.index_of(u.part);
        assert(places.parts@[k] == u.part);
    }
    assert(u.part.start <= u.part.end <= block.len()) by {
        reveal(part_taken);
        reveal(part_item);
    }
    lemma_slot_has(p, raw.den(), r, qi, c, f, (u.part, block));
}

// ---------------------------------------------------------------- What the record was checked for
/// What verified startup and the record check have of the token record. `q`: its plan. `us`: the
/// uploads of its block, and the plan's places. `of`: the block and what it was checked for.
/// `tables`: the block tables, one for each store of pages. `parts`: what the step's update left of
/// each.
pub(in crate::execution_state) ghost struct Checked {
    pub(crate) raw: DeploymentData,
    pub(crate) plan: int,
    pub(crate) uploads_and_places: (Seq<BlockUpload>, InvocationPlaces),
    pub(crate) block_and_made: (Seq<u8>, InvocationCheckInputs),
    pub(crate) tables: Seq<SpecTableShape>,
    pub(crate) parts: Seq<Option<StepTableUpdate>>,
}

/// The record's check at its own plan, and its arguments within the plan's ranges.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn checked_for(x: Checked, args: Args) -> bool {
    let (block, made) = x.block_and_made;
    &&& 0 <= x.plan < x.raw.plans@.len() && uploads_opened(
        x.raw,
        x.plan,
        x.uploads_and_places.1,
        x.uploads_and_places.0,
    ) && uploads_hold(block, made.params, x.raw.contracts@, x.uploads_and_places.0)
    &&& block_checked(block, made) && made.parts == x.uploads_and_places.1.parts@ && made.cells
        == x.uploads_and_places.1.cells@ && made.requests_param
        == x.uploads_and_places.1.requests_param
    &&& args.ints == ints_den(made.params) && ints_within(x.raw, x.plan, args)
    &&& stores_on(x.uploads_and_places.1.cells@, x.tables) && forall|e: int|
        0 <= e < x.uploads_and_places.1.cells@.len() ==> store_checked(
            x.raw,
            x.plan,
            made,
            e,
            #[trigger] x.tables[e],
            words_of(x.parts, e),
        )
}

/// The arguments of a record that fit its plan lie in the plan's ranges.
pub(in crate::execution_state) proof fn lemma_ints_within(raw: DeploymentData, q: int, args: Args)
    requires
        0 <= q < raw.plans@.len() && args_ok(raw.den(), q as nat, args),
    ensures
        ints_within(raw, q, args),
{
    reveal(ints_within);
    reveal(PlanData::den);
    reveal(FrameData::den);
    reveal(DeploymentData::den);
    let f = raw.den().plans[q].frame;
    assert(f == raw.plans@[q].frame.den());
    assert forall|p: ParamId|
        p.0 < raw.plans@[q].frame.params@.len() implies #[trigger] args.ints.contains_key(p)
        && args.ints[p] <= raw.plans@[q].frame.params@[p.0 as int].1 by {
        assert(f.params.contains_key(p));
    }
}

/// `Checked` of the token record, from the submission.
pub(in crate::execution_state) open spec fn checked_of<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> Checked {
    let p = t.old.path.view();
    let po = p.opened.0.spec_plans()[s.at.plan as int];
    Checked {
        raw: p.opened.1.raw,
        plan: s.at.plan as int,
        uploads_and_places: (po.spec_uploads(), po.spec_table_places()),
        block_and_made: (s.c.record().block(), s.c.record().made()),
        tables: rows_list(p.update, p.shapes()),
        parts: s.c.tables(),
    }
}

/// **What the record check says of the block**, for the record's own plan: its places, the facts of
/// its uploads, and the block table's words.
proof fn lemma_judged<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned() && submitted(t, s) && uploads_tied(t, s),
    ensures
        ({
            let x = checked_of(t, s);
            let p = t.old.path.view();
            let made = x.block_and_made.1;
            &&& p.opened.0.spec_plans()[x.plan].spec_params() is Some && block_checked(
                x.block_and_made.0,
                made,
            ) && uploads_hold(
                x.block_and_made.0,
                made.params,
                x.raw.contracts@,
                x.uploads_and_places.0,
            )
            &&& made.parts == x.uploads_and_places.1.parts@ && made.cells
                == x.uploads_and_places.1.cells@ && made.requests_param
                == x.uploads_and_places.1.requests_param
            // A plan with cells has them for each block table, and for no other.
            &&& made.cells.len() == 0 || made.cells.len() == p.tables.len()
            &&& path_state(p, t.w.d) && table_kept(s.tables.0, p.sides.live(), p.tables)
                && build_gives((p, p), (s.tables.0, s.tables.0), s.g, Ok(s.c))
        }),
{
    let p = t.old.path.view();
    let x = checked_of(t, s);
    let made = x.block_and_made.1;
    assert(build_gives((p, p), (s.tables.0, s.tables.0), s.g, Ok(s.c)) && *s.g.places
        == x.uploads_and_places.1 && p.opened.0.spec_plans()[x.plan].spec_params() is Some) by {
        reveal(sent_record);
    }
    assert(table_kept(s.tables.0, p.sides.live(), p.tables)) by {
        reveal(sent_path);
    }
    lemma_build_checked((p, p), (s.tables.0, s.tables.0), s.g, s.c);
    assert(block_checked(x.block_and_made.0, made)) by {
        reveal(step_checked);
    }
    assert(uploads_hold(x.block_and_made.0, made.params, x.raw.contracts@, x.uploads_and_places.0))
        by {
        reveal(judged_for);
        reveal(uploads_tied);
    }
    assert(made.parts == x.uploads_and_places.1.parts@ && made.cells
        == x.uploads_and_places.1.cells@ && made.requests_param
        == x.uploads_and_places.1.requests_param) by {
        reveal(judged_for);
    }
    assert(t.old.run_holds(t.w));
    assert(path_holds(p, t.w.d, t.w.r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, t.w.d, t.w.r);
    lemma_plan_there(t, s);
    lemma_opened_plan(p, t.w.d, x.plan);
    lemma_state_rows(p);
    assert(made.cells.len() == 0 || made.cells.len() == p.tables.len()) by {
        reveal(stores_on);
    }
}

/// **What the record's build says of block table `e`**, if the plan has cells in its store: the
/// words that the table holds after the record's own updates list each batched request's pages.
pub(super) proof fn lemma_judged_table<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, e: int)
    requires
        t.turned() && submitted(t, s) && uploads_tied(t, s),
        0 <= e < s.c.record().made().cells.len(),
    ensures
        e < t.old.path.view().tables.len() && s.c.tables()[e] is Some,
        ({
            let x = checked_of(t, s);
            let words = words_of(x.parts, e);
            pages_there(words, x.tables[e].width, x.block_and_made.1.pages[e].units) && words.len()
                == x.tables[e].width * x.tables[e].rows
        }),
{
    let (p, x, m) = (t.old.path.view(), checked_of(t, s), s.c.record().made());
    lemma_judged(t, s);
    lemma_state_rows(p);
    lemma_build_checked((p, p), (s.tables.0, s.tables.0), s.g, s.c);
    assert(plan_reads_block_table(m, e));
    lemma_words_sent(p, s.tables.0, s.g, s.c, e);
    assert(table_checked(m, e, s.c.updates()@[e], s.c.tables()[e])) by {
        reveal(step_checked);
    }
    reveal(table_checked);
    vstd::arithmetic::mul::lemma_mul_is_commutative(x.tables[e].width, x.tables[e].rows);
}

/// **The block was checked for the record's own plan**, and the record that is on the list has its
/// parameters and its inbox.
pub(super) proof fn lemma_checked_for<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, k: int)
    requires
        t.turned() && submitted(t, s) && on_list(t, s) && uploads_tied(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r) && t.w2.d == t.w.d,
        k == t.old.path.view().lists.2.len() + s.updates() && k < t.new.path.view().lists.2.len(),
        s.c.record().made().cells.len() > 0 ==> new_cells_apart(s.taken),
    ensures
        ({
            let (p, x, st) = (t.new.path.view(), checked_of(t, s), t.w2.r.invocations[k]);
            &&& checked_for(x, st.args) && st.plan == x.plan && x.raw == p.opened.1.raw
            &&& inbox_given(
                p.lists.0[k].frame,
                p.lists.0[k].ws,
                x.uploads_and_places.1.parts@,
                x.block_and_made.0,
            )
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w2.r);
    let (x, plan, made) = (checked_of(t, s), s.at.plan as int, s.c.record().made());
    assert(t.old.run_holds(t.w));
    assert(path_holds(p0, d, t.w.r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p0, d, t.w.r);
    lemma_path(p1, d, r);
    lemma_state(p0, d);
    lemma_state(p1, d);
    reveal(sent_path);
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    lemma_later_parts(p0, p1);
    lemma_records_are(p1.lists.2, r);
    lemma_listed_number(p1.host, p1.sides, p1.lists, d);
    lemma_plan_there(t, s);
    lemma_judged(t, s);
    lemma_opened_plan(p0, d, plan);
    let st = r.invocations[k];
    assert(st.plan == plan && st.args.ints == ints_den(made.params));
    assert(args_ok(d, st.plan, st.args)) by {
        lemma_planned_args(p1, d, r, k);
    }
    lemma_ints_within(x.raw, plan, st.args);
    assert forall|e: int| 0 <= e < x.uploads_and_places.1.cells@.len() implies store_checked(
        x.raw,
        plan,
        made,
        e,
        #[trigger] x.tables[e],
        words_of(x.parts, e),
    ) by {
        lemma_judged_table(t, s, e);
        lemma_table_reads(p0, d, plan, e);
        if made.batch is Some {
            lemma_rows_new(t, s, k, e);
        }
        reveal(store_checked);
    }
    reveal(checked_for);
}

/// **What verified startup found of plan `q`, a plan that has parameters and does not only
/// propose**: the uploads of its block, and that each of its stores finds its pages in the block
/// table with the store's number.
pub(in crate::execution_state) proof fn lemma_opened_plan<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
)
    requires
        path_state(p, d) && 0 <= q < p.opened.0.spec_plans().len() && p.opened.0.spec_plans().len()
            == p.opened.1.raw.plans@.len(),
        p.opened.0.spec_plans()[q].spec_params() is Some && !(
        p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Proposes),
    ensures
        uploads_opened(
            p.opened.1.raw,
            q,
            p.opened.0.spec_plans()[q].spec_table_places(),
            p.opened.0.spec_plans()[q].spec_uploads(),
        ),
        stores_on(
            p.opened.0.spec_plans()[q].spec_table_places().cells@,
            rows_list(p.update, p.shapes()),
        ),
{
    let raw = p.opened.1.raw;
    lemma_state(p, d);
    lemma_state_pages(p, d);
    lemma_plans_tabled(raw, p.opened.0.spec_plans(), (p.pools, p.stores), p.update, p.shapes());
    assert(plan_ok::<B, K>(
        p.opened.0.spec_plans()[q],
        p.opened.1,
        p.host.0,
        p.opened.0.spec_hosts(),
        q,
    )) by {
        reveal(opened_ok);
    }
    assert(uploads_opened(
        raw,
        q,
        p.opened.0.spec_plans()[q].spec_table_places(),
        p.opened.0.spec_plans()[q].spec_uploads(),
    )) by {
        reveal(plan_ok);
    }
}

/// **Plan `q` reads block table `e` by the table's own width.**
proof fn lemma_table_reads<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    e: int,
)
    requires
        path_state(p, d) && 0 <= q < p.opened.1.raw.plans@.len() && 0 <= e < p.tables.len(),
    ensures
        plan_reads(p.opened.1.raw, q, rows_list(p.update, p.shapes())[e]) && 0 <= rows_list(
            p.update,
            p.shapes(),
        )[e].width,
{
    let (raw, size) = (p.opened.1.raw, p.tables[e].shape);
    lemma_state_table(p, d, e);
    lemma_state_rows(p);
    reveal(table_opened);
    reveal(table_read);
    assert(update_opened(raw, p.update@[e][0], size.0, size.1)) by {
        reveal(updates_opened);
    }
    reveal(update_opened);
}

/// The token record's plan is one of the deployment's.
proof fn lemma_plan_there<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        submitted(t, s) && path_state(t.old.path.view(), t.w.d),
    ensures
        ({
            let p = t.old.path.view();
            &&& 0 <= s.at.plan < p.opened.0.spec_plans().len() && p.opened.0.spec_plans().len()
                == p.opened.1.raw.plans@.len()
            &&& p.opened.1.raw.den() == t.w.d && input_bounds_ok(p.opened.1.raw)
            &&& !(p.opened.0.spec_plans()[s.at.plan as int].spec_plan_invocation_kind() is Proposes)
        }),
{
    let p = t.old.path.view();
    assert(build_asks(p, s.g, s.at.plan as int) && !(record_kind(s.kind) is Proposes)
        && record_kind(s.kind)
        == p.opened.0.spec_plans()[s.at.plan as int].spec_plan_invocation_kind()) by {
        reveal(sent_record);
    }
    lemma_build_asked(p, s.g, s.at.plan as int);
    lemma_state(p, t.w.d);
    reveal(opened_ok);
}

/// A listed record's arguments fit its plan.
pub(in crate::execution_state) proof fn lemma_planned_args<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r) && 0 <= q < p.lists.0.len(),
    ensures
        args_ok(d, r.invocations[q].plan, r.invocations[q].args),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    assert(runs_subs(r, p.lists.2)) by {
        reveal(runs_subs);
    }
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, q);
    reveal(built);
}

/// **No new step of the record goes to a cell of an older step of one of its batched requests in
/// store `e`**, by the store's pages of the block (`cells_named`).
proof fn lemma_rows_new<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, k: int, e: int)
    requires
        t.turned() && submitted(t, s) && on_list(t, s),
        path_state(t.old.path.view(), t.w.d) && path_state(t.new.path.view(), t.w.d),
        k == t.old.path.view().next + s.updates(),
        0 <= e < s.c.record().made().cells.len() && s.c.record().made().batch is Some,
        new_cells_apart(s.taken),
    ensures
        new_steps_apart_from_older(
            s.c.record().made().pages[e],
            s.c.record().made().batch->0,
            s.c.record().made().cells[e].at.cells as int,
        ),
{
    let (x, made) = (t.new.written(), s.c.record().made());
    assert(cells_named(x, made, k)) by {
        reveal(sent_record);
    }
    assert(x.taken[k] == s.taken) by {
        reveal(sent_links);
        assert(t.old.handle.taken().len() <= t.old.path.view().next) by {
            assert(t.old.state_holds()) by {
                reveal(ExecutionState::holds);
            }
            reveal(ExecutionState::state_holds);
            reveal(caught_up);
        }
    }
    let rec = PagedInvocation { tables: judged_at(made, e), taken: x.taken[k] };
    let run = PagedRun {
        records: Seq::empty(),
        store: x.chain[e].0,
        units: x.chain[e].1,
        edge: x.edge,
    };
    assert(coral_runtime_execution::session::sources::record_batched_requests(
        x.step_graph,
        bare(x.lists.2[k]),
        rec,
        run,
    ));
    lemma_rows_apart(x.step_graph, bare(x.lists.2[k]), rec, run);
}

// ---------------------------------------------------------------- The page table after the copy
/// **A table fact of the copy reads the block table on the copy's own GPU**: an event states facts
/// about buffers on its launch's device and on its peer, a host, and the block table lies on no
/// host.
proof fn lemma_table_device(
    raw: DeploymentData,
    at: (int, int),
    args: Args,
    on: (int, BufferIx),
    g: DeviceId,
)
    requires
        copy_launches_on(raw, at, args, g),
        0 <= on.0 < stated(raw.contracts@, raw.plans@[at.0].units@[at.1].contract.0 as int).len(),
        fact_loads(
            stated(raw.contracts@, raw.plans@[at.0].units@[at.1].contract.0 as int)[on.0].den(),
            BufferId(on.1.0 as nat),
        ),
        !is_host(raw.den().devices, args.base[BufferId(on.1.0 as nat)].device),
    ensures
        args.base[BufferId(on.1.0 as nat)].device == g,
{
    let (q, u) = at;
    let (d, kd, b) = (raw.den(), contract_at(raw, q, u), BufferId(on.1.0 as nat));
    reveal(copy_launches_on);
    let e = contract_of(d, q as nat, u).events[0];
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    assert(e.int_post[on.0] == kd.events@[0].int_post@[on.0].den());
    assert(event_states(e, b)) by {
        assert(fact_loads(e.int_post[on.0], b));
    }
    assert(event_on_devices(d.plans[q].frame, e));
    let x = args.base[b].device;
    assert(may_touch(e, x));
    if launched_on(e, x) {
        let l = choose|l: int| 0 <= l < e.launches.len() && (#[trigger] e.launches[l]).device == x;
        assert(l == 0);
    }
}

/// Unit `at.1` of plan `at.0` launches once, on GPU `g`, with a host as its peer.
#[verifier::opaque]
spec fn copy_launches_on(raw: DeploymentData, at: (int, int), args: Args, g: DeviceId) -> bool {
    let d = raw.den();
    let e = contract_of(d, at.0 as nat, at.1).events[0];
    &&& 0 <= at.0 < d.plans.len() && 0 <= at.1 < d.plans[at.0].units.len() && args_ok(
        d,
        at.0 as nat,
        args,
    ) && events_touch_own_devices(d)
    &&& contract_of(d, at.0 as nat, at.1) == contract_at(raw, at.0, at.1).den() && contract_at(
        raw,
        at.0,
        at.1,
    ).events@.len() == 1
    &&& e.launches.len() == 1 && e.launches[0].device == g && (e.launches[0].peer matches Some(h)
        && is_host(d.devices, h))
}

/// The one event of a unit writes no byte of a buffer that nothing in the plan writes:
/// `never_written` at that event.
proof fn lemma_event_misses(d: Deployment, at: (nat, int), args: Args, m: Mem, b: BufferId)
    requires
        never_written(d, at.0, b) && plan_event(d, at.0, at.1, 0) && args_ok(d, at.0, args),
        ints_hold(contract_of(d, at.0, at.1).events[0].int_pre, m, args),
    ensures
        views_write_bytes(m, args, contract_of(d, at.0, at.1).events[0].writes).disjoint(
            buffer_bytes(args, d.plans[at.0 as int].frame, b),
        ),
{
    reveal(never_written);
}

/// **The table's words are still there after the copy**: the log left them before it, and no event
/// of the plan writes the table's buffer.
proof fn lemma_words_kept(
    raw: DeploymentData,
    at: (int, int),
    args: Args,
    c: (DevRange, DevRange),
    bw: (BufferIx, Seq<u32>),
    m: (Mem, Mem, Mem),
)
    requires
        copies_ask_nothing(raw, at.0) && copy_made(raw, at, args, c),
        never_written(raw.den(), at.0 as nat, BufferId(bw.0.0 as nat)) && args.base.contains_key(
            BufferId(bw.0.0 as nat),
        ),
        buffer_bytes(args, raw.den().plans[at.0].frame, BufferId(bw.0.0 as nat)) == byte_range(
            args.base[BufferId(bw.0.0 as nat)],
            (4 * bw.1.len()) as nat,
        ),
        // `m`: what the log left, a memory before the copy that has it, and one after the copy.
        buffer_holds_words(m.0, args, bw.0, bw.1) && has_bytes(m.1, m.0) && same_outside(
            m.1,
            m.2,
            c.1.addrs(),
        ),
    ensures
        buffer_holds_words(m.2, args, bw.0, bw.1),
{
    let (b, words) = bw;
    let (q, unit) = at;
    let id = BufferId(b.0 as nat);
    let m0: Mem = arbitrary();
    lemma_copy_event(raw, (q, unit), args, c, m0);
    lemma_event_misses(raw.den(), (q as nat, unit), args, m0, id);
    assert(c.1.addrs().disjoint(byte_range(args.base[id], (4 * words.len()) as nat)));
    assert forall|a: Addr| #[trigger]
        m.0.bytes.contains_key(a) && byte_range(args.base[id], (4 * words.len()) as nat).contains(
            a,
        ) implies m.2.bytes.contains_key(a) && m.2.bytes[a] == m.0.bytes[a] by {
        reveal(has_bytes);
        assert(!c.1.addrs().contains(a) && c.1.addrs().complement().contains(a));
        assert(m.0.bytes.dom().contains(a));
    }
    lemma_words_carried(m.0, m.2, args, b, words);
}

/// **The table's words are still there after the token record's copy** (`lemma_words_kept`).
proof fn lemma_words_after(
    x: Checked,
    unit: int,
    args: Args,
    c: (DevRange, DevRange),
    bw: (BufferIx, Seq<u32>),
    m: (Mem, Mem, Mem),
)
    requires
        checked_for(x, args) && copy_made(x.raw, (x.plan, unit), args, c),
        never_written(x.raw.den(), x.plan as nat, BufferId(bw.0.0 as nat))
            && args.base.contains_key(BufferId(bw.0.0 as nat)),
        buffer_bytes(args, x.raw.den().plans[x.plan].frame, BufferId(bw.0.0 as nat)) == byte_range(
            args.base[BufferId(bw.0.0 as nat)],
            (4 * bw.1.len()) as nat,
        ),
        // `m`: what the log left, a memory before the copy that has it, and one after the copy.
        buffer_holds_words(m.0, args, bw.0, bw.1) && has_bytes(m.1, m.0) && same_outside(
            m.1,
            m.2,
            c.1.addrs(),
        ),
    ensures
        buffer_holds_words(m.2, args, bw.0, bw.1),
{
    assert(copies_ask_nothing(x.raw, x.plan)) by {
        reveal(checked_for);
        reveal(uploads_opened);
    }
    lemma_words_kept(x.raw, (x.plan, unit), args, c, bw, m);
}

// ---------------------------------------------------------------- The join
/// The facts of an upload are those of its unit's contract.
proof fn lemma_unit_states(
    raw: DeploymentData,
    q: int,
    us: (Seq<BlockUpload>, InvocationPlaces),
    i: int,
)
    requires
        uploads_opened(raw, q, us.1, us.0) && 0 <= i < us.0.len(),
    ensures
        contract_at(raw, q, us.0[i].unit as int).events@[0].int_post@ == stated(
            raw.contracts@,
            us.0[i].contract as int,
        ),
{
    reveal(uploads_opened);
    assert(upload_known(raw, q, us.1, us.0[i]));
    reveal(upload_known);
    reveal(upload_opened);
}

/// **Every fact after the copy holds** of a memory that has the part at both ends and the block
/// table's words.
pub(in crate::execution_state) proof fn lemma_facts_after(x: Checked, i: int, m: Mem, args: Args)
    requires
        checked_for(x, args) && 0 <= i < x.uploads_and_places.0.len(),
        coral_runtime_table_checks::staged_facts::record_check::block_in(
            m,
            args,
            coral_runtime_table_checks::staged_facts::record_uploads::upload_ends(
                x.uploads_and_places.0[i],
            ),
            x.block_and_made.0,
        ),
        forall|n: int, e: int|
            0 <= n < x.uploads_and_places.0[i].from@.len() && 0 <= e
                < x.uploads_and_places.1.cells@.len() ==> (
            #[trigger] x.uploads_and_places.0[i].from@[n] matches FactFrom::Table(ids) ==> (
            is_table(#[trigger] x.tables[e], ids.block) ==> buffer_holds_words(
                m,
                args,
                ids.block,
                words_of(x.parts, e),
            ))),
        contract_at(x.raw, x.plan, x.uploads_and_places.0[i].unit as int).events@.len() == 1,
        facts_are_integer(
            contract_at(x.raw, x.plan, x.uploads_and_places.0[i].unit as int).den().events[0],
        ),
    ensures
        ints_hold(
            contract_at(
                x.raw,
                x.plan,
                x.uploads_and_places.0[i].unit as int,
            ).den().events[0].int_post,
            m,
            args,
        ),
{
    let (raw, u) = (x.raw, x.uploads_and_places.0[i]);
    let kd = contract_at(raw, x.plan, u.unit as int);
    reveal(checked_for);
    lemma_upload_facts(
        m,
        args,
        raw,
        (x.plan, x.tables),
        (x.uploads_and_places.0, i, x.uploads_and_places.1),
        x.block_and_made,
        x.parts,
    );
    let facts = stated(raw.contracts@, u.contract as int);
    assert(kd.events@[0].int_post@ == facts) by {
        lemma_unit_states(raw, x.plan, x.uploads_and_places, i);
    }
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    let post = kd.den().events[0].int_post;
    reveal(facts_are_integer);
    assert forall|n: int| 0 <= n < post.len() implies !(post[n] is Stores)
        && coral_spec::execution::memory::holds(
        coral_spec::model::eval::no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] post[n],
        IMap::empty(),
    ) by {
        assert(post[n] == facts[n].den());
        assert(fact_in(m, args, facts[n]));
        reveal(fact_in);
    }
}

/// **Named premise: an integer entry fact of some plan reads the block table by which plan `q`
/// writes a cache**, so that table has one address in every record. Verified startup's check of the
/// plans gives it (`tables_stated`).
pub(in crate::execution_state) open spec fn written_page_tables_have_fact(
    raw: DeploymentData,
    q: int,
) -> bool {
    forall|ids: KvIds| #[trigger] apart_in(raw, q, ids) ==> buffer_read(raw, ids.block)
}

/// The premises of `lemma_block_checked`.
// verus-lint: allow(bytes): the copy's code and the slot's bytes, as the log and the record keep them
spec fn block_copied<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Sending<'t, L::Ops, R>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
) -> bool {
    &&& t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s) && uploads_tied(t, s)
    &&& path_holds(t.new.path.view(), t.w2.d, t.w2.r) && written_right(t.new.written())
        && entry_sent(t, at, qi, c)
    &&& qi.0 == t.old.path.view().lists.2.len() + s.updates()
    &&& s.c.record().made().cells.len() > 0 ==> new_cells_apart(s.taken)
    &&& kept_stated(t.old.path.view().opened.1.raw) && written_page_tables_have_fact(
        t.old.path.view().opened.1.raw,
        s.at.plan as int,
    )
}

/// **The token record's block passes**: `uploads_hold` gives the facts about the staged words, and
/// the cells with the table's words give the others.
pub(in crate::execution_state) proof fn lemma_block_checked<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Sending<'t, L::Ops, R>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        t.turned(),
        submitted(t, s),
        run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        written_right(t.new.written()),
        entry_sent(t, at, qi, c),
        qi.0 == t.old.path.view().lists.2.len() + s.updates(),
        on_list(t, s),
        uploads_tied(t, s),
        s.c.record().made().cells.len() > 0 ==> new_cells_apart(s.taken),
        kept_stated(t.old.path.view().opened.1.raw),
        written_page_tables_have_fact(t.old.path.view().opened.1.raw, s.at.plan as int),
    ensures
        sent_checked(t.w2.d, t.w2.r, at, c),
{
    let (p, d, r) = (t.new.path.view(), t.w2.d, t.w2.r);
    let (w, st, x) = (p.lists.0[qi.0].ws[qi.1], r.invocations[qi.0], checked_of(t, s));
    let (raw, q, unit) = (x.raw, x.plan, w.unit as int);
    lemma_grounded(t, s, at, qi, c);
    let kd = contract_at(raw, q, unit);
    let e = contract_of(d, st.plan, unit).events[0];
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    if e.int_post.len() == 0 {
        reveal(upload_checked);
    } else {
        let i = lemma_unit_uploads(x, unit, st.args, (c.1, c.2));
        lemma_upload_passes(t, s, at, qi, c, i);
    }
}

/// A copy unit that states a fact is an upload of the block.
pub(in crate::execution_state) proof fn lemma_unit_uploads(
    x: Checked,
    unit: int,
    args: Args,
    c: (DevRange, DevRange),
) -> (i: int)
    requires
        checked_for(x, args) && copy_made(x.raw, (x.plan, unit), args, c),
        contract_at(x.raw, x.plan, unit).events@[0].int_post@.len() > 0,
    ensures
        0 <= i < x.uploads_and_places.0.len() && x.uploads_and_places.0[i].unit == unit,
{
    reveal(checked_for);
    reveal(copy_made);
    reveal(uploads_opened);
    assert(copy_states(x.raw, x.plan, unit));
    choose|i: int|
        0 <= i < x.uploads_and_places.0.len() && (#[trigger] x.uploads_and_places.0[i]).unit == unit
}

/// **What each step of the proof from the entry on uses**: the block's check at the record, and the
/// copy that the entry is of, on the entry's GPU.
// verus-lint: allow(bytes): the copy's code and the slot's bytes, as the log and the record keep them
spec fn grounded<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Sending<'t, L::Ops, R>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
) -> bool {
    let (p, d, x, st) = (t.new.path.view(), t.w2.d, checked_of(t, s), t.w2.r.invocations[qi.0]);
    let (raw, q, unit) = (x.raw, x.plan, p.lists.0[qi.0].ws[qi.1].unit as int);
    &&& checked_for(x, st.args) && st.plan == q && raw == p.opened.1.raw && raw.den() == d && t.w2.d
        == t.w.d && path_state(p, d)
    &&& inbox_given(
        p.lists.0[qi.0].frame,
        p.lists.0[qi.0].ws,
        x.uploads_and_places.1.parts@,
        x.block_and_made.0,
    )
    &&& readout_facts(raw) && copies_ask_nothing(raw, q) && 0 <= q < raw.plans@.len() && args_ok(
        d,
        q as nat,
        st.args,
    )
    &&& copy_made(raw, (q, unit), st.args, (c.1, c.2)) && copy_launches_on(
        raw,
        (q, unit),
        st.args,
        at.0,
    )
    &&& contract_at(raw, q, unit).events@.len() == 1 && contract_of(d, q as nat, unit).events[0]
        == contract_at(raw, q, unit).den().events[0]
    &&& facts_are_integer(contract_at(raw, q, unit).den().events[0])
    &&& c.1.len() == c.2.len() && c.3.len() == c.1.len() && p.lists.0[qi.0].ws[qi.1].local == 0
}

/// Every fact that an event of a plan states is an integer fact (`contracts_safe`).
pub(in crate::execution_state) proof fn lemma_unit_integer(raw: DeploymentData, q: int, unit: int)
    requires
        readout_facts(raw) && 0 <= q < raw.den().plans.len() && 0 <= unit
            < raw.den().plans[q].units.len(),
        contract_of(raw.den(), q as nat, unit) == contract_at(raw, q, unit).den() && contract_at(
            raw,
            q,
            unit,
        ).den().events.len() > 0,
    ensures
        facts_are_integer(contract_at(raw, q, unit).den().events[0]),
{
    reveal(contracts_safe);
    assert(contract_safe(raw.den(), q as nat, unit as nat));
    reveal(contract_safe);
}

/// The premises of `lemma_block_checked` give `grounded`.
proof fn lemma_grounded<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Sending<'t, L::Ops, R>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        block_copied(t, s, at, qi, c),
    ensures
        grounded(t, s, at, qi, c),
{
    let (p, d, r) = (t.new.path.view(), t.w2.d, t.w2.r);
    let (x, args, w) = (checked_of(t, s), r.invocations[qi.0].args, p.lists.0[qi.0].ws[qi.1]);
    let (raw, q, unit) = (x.raw, x.plan, w.unit as int);
    assert(d == t.w.d) by {
        reveal(run_later);
    }
    lemma_checked_for(t, s, qi.0);
    assert(t.old.state_holds()) by {
        reveal(ExecutionState::holds);
    }
    lemma_plan_facts(t.old, t.w);
    lemma_path(p, d, r);
    lemma_copy_made(p, d, r, qi, c);
    assert(copies_ask_nothing(raw, q)) by {
        reveal(checked_for);
        reveal(uploads_opened);
    }
    assert(contract_at(raw, q, unit).events@.len() == 1 && contract_of(d, q as nat, unit)
        == contract_at(raw, q, unit).den() && 0 <= q < raw.plans@.len() && 0 <= unit
        < raw.plans@[q].units@.len() && args_ok(d, q as nat, args)) by {
        reveal(copy_made);
    }
    lemma_unit_there(raw, q, unit);
    lemma_contract_den(contract_at(raw, q, unit));
    lemma_unit_integer(raw, q, unit);
    reveal(copy_launches_on);
}

/// **Upload `i` of the block passes at the copy of its entry.**
proof fn lemma_upload_passes<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Sending<'t, L::Ops, R>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    i: int,
)
    requires
        block_copied(t, s, at, qi, c),
        0 <= i < checked_of(t, s).uploads_and_places.0.len() && checked_of(
            t,
            s,
        ).uploads_and_places.0[i].unit == t.new.path.view().lists.0[qi.0].ws[qi.1].unit,
    ensures
        upload_checked(
            contract_of(
                t.w2.d,
                t.w2.r.invocations[qi.0].plan,
                checked_of(t, s).uploads_and_places.0[i].unit as int,
            ).events[0],
            t.w2.r.invocations[qi.0].args,
            c.1,
            c.2,
            c.3,
            log_left(t.w2.d, t.w2.r, at.0, at.1),
        ),
{
    let (p, d, r) = (t.new.path.view(), t.w2.d, t.w2.r);
    let (st, x) = (r.invocations[qi.0], checked_of(t, s));
    let (raw, q, u, args) = (x.raw, x.plan, x.uploads_and_places.0[i], st.args);
    let unit = u.unit as int;
    lemma_grounded(t, s, at, qi, c);
    let e = contract_of(d, st.plan, unit).events[0];
    let held = log_left(d, r, at.0, at.1);
    assert(upload_known(raw, q, x.uploads_and_places.1, x.uploads_and_places.0[i])
        && copies_ask_nothing(raw, q)) by {
        reveal(checked_for);
        reveal(uploads_opened);
    }
    reveal(upload_known);
    let ch = choose|ch: UploadChain| upload_opened(raw, q, x.uploads_and_places.1, u, ch);
    lemma_chain_ends(raw, q, (x.uploads_and_places.1, u, ch), args, (c.1, c.2));
    lemma_part_staged(p, r, qi, c, (x.uploads_and_places.1, u, ch), x.block_and_made.0);
    assert forall|m0: Mem, m1: Mem|
        #![trigger ints_hold(e.int_pre, m0, args), ints_hold(e.int_post, m1, args)]
        ints_hold(e.int_pre, m0, args) && holds_at(m0, c.1@, c.3) && has_bytes(m0, held)
            && same_outside(m0, m1, c.2.addrs()) && holds_at(m1, c.2@, c.3) implies ints_hold(
        e.int_post,
        m1,
        args,
    ) by {
        lemma_ends_hold((m0, m1), args, u, x.block_and_made.0, (c.1, c.2, c.3));
        assert forall|n: int, e: int|
            0 <= n < u.from@.len() && 0 <= e < x.uploads_and_places.1.cells@.len() implies (
        #[trigger] u.from@[n] matches FactFrom::Table(ids) ==> (is_table(
            #[trigger] x.tables[e],
            ids.block,
        ) ==> buffer_holds_words(m1, args, ids.block, words_of(x.parts, e)))) by {
            if let FactFrom::Table(ids) = u.from@[n] {
                if is_table(x.tables[e], ids.block) {
                    lemma_table_fact(t, s, at, qi, c, (i, n, e));
                    lemma_words_after(
                        x,
                        unit,
                        args,
                        (c.1, c.2),
                        (ids.block, words_of(x.parts, e)),
                        (held, m0, m1),
                    );
                }
            }
        }
        lemma_facts_after(x, i, m1, args);
    }
    reveal(upload_checked);
}

/// The deployment has each plan and unit that the plan data has.
pub(in crate::execution_state) proof fn lemma_unit_there(raw: DeploymentData, q: int, u: int)
    requires
        0 <= q < raw.plans@.len() && 0 <= u < raw.plans@[q].units@.len(),
    ensures
        q < raw.den().plans.len() && u < raw.den().plans[q].units.len(),
{
    reveal(DeploymentData::den);
    reveal(PlanData::den);
}

/// **A block table lies on no host**: an integer entry fact of some plan reads it, each such buffer
/// is on a GPU, and it is the same buffer in every plan.
proof fn lemma_table_off_host<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    raw: DeploymentData,
    q: int,
    args: Args,
    b: BufferIx,
)
    requires
        path_state(p, raw.den()) && p.opened.1.raw == raw && readout_facts(raw),
        kept_stated(raw) && buffer_read(raw, b),
        0 <= q < raw.plans@.len() && args_ok(raw.den(), q as nat, args),
    ensures
        !is_host(raw.den().devices, args.base[BufferId(b.0 as nat)].device),
{
    let (d, id) = (raw.den(), BufferId(b.0 as nat));
    lemma_state(p, d);
    p.homes.lemma_kept(raw);
    reveal(buffer_read);
    let (v, x) = choose|v: int, x: int|
        0 <= v < raw.plans@.len() && #[trigger] entry_word_buffer(raw, v, x, b.0);
    lemma_entry_word_read(raw, v, x, b.0);
    let qw = lemma_read_buffer(raw, p.homes.allocation_ranges_of_plans(), id);
    assert(same_buffer(raw, qw.0, q, qw.1));
    reveal(DeploymentData::den);
    reveal(PlanData::den);
    reveal(FrameData::den);
    let (f, g) = (raw.plans@[q].frame, raw.plans@[qw.0].frame);
    assert(d.plans[q].frame == f.den() && d.plans[qw.0].frame == g.den());
    assert(f.den().buffers.contains_key(id) && g.den().buffers.contains_key(id));
    assert(buffer_device(f.den(), id) == buffer_device(g.den(), id));
}

/// No copy from a host to a GPU asks anything before it, in a plan of batch records, of one request
/// or that only proposes (`uploads_opened`), or in one that copies (`says_no_word`).
pub(super) proof fn lemma_copies_ask_none<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p, d) && p.opened.1.raw.den() == d && input_bounds_ok(p.opened.1.raw),
    ensures
        copies_ask_none(p, d),
{
    let raw = p.opened.1.raw;
    let (o, c) = (p.opened.0, p.opened.1);
    lemma_state(p, d);
    reveal(opened_ok);
    reveal(copies_ask_none);
    assert forall|v: int, u: int|
        0 <= v < d.plans.len() && v != c.load_plan && !(
        o.spec_plans()[v].spec_plan_invocation_kind() is Update) && 0 <= u
            < d.plans[v].units.len() implies {
        let e = (#[trigger] contract_of(d, v as nat, u)).events[0];
        contract_of(d, v as nat, u).events.len() > 0 && e.launches.len() > 0
            && e.launches[0].peer is Some && writes_off_host(d, v as nat, e) ==> e.int_pre.len()
            == 0
    } by {
        assert(raw.plans@.len() == d.plans.len() && d.plans[v].units.len()
            == raw.plans@[v].units@.len()) by {
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        assert(plan_ok::<B, K>(o.spec_plans()[v], c, p.host.0, o.spec_hosts(), v));
        lemma_bounds_unit(raw, v, u);
        lemma_unit_contract(raw, v, u);
        let kd = contract_at(raw, v, u);
        lemma_contract_den(kd);
        if kd.events@.len() > 0 {
            lemma_event_den(kd.events@[0]);
            if kd.events@[0].launches@.len() > 0 {
                lemma_launch_den(kd.events@[0].launches@[0]);
            }
        }
        if o.spec_plans()[v].spec_plan_invocation_kind() is Copies {
            if kd.events@.len() > 0 {
                lemma_copy_says_none::<B, K>(o, c, p.host.0, v, (u, 0));
            }
        } else {
            assert(uploads_opened(
                raw,
                v,
                o.spec_plans()[v].spec_table_places(),
                o.spec_plans()[v].spec_uploads(),
            )) by {
                reveal(plan_ok);
                reveal(params_opened);
                reveal(keys_opened);
                reveal(kinds_opened);
                reveal(plain_opened);
                reveal(ProposingPlanWriter::writes_for);
                assert(o.spec_plans()[v].spec_plan_invocation_kind() == opened_kind(
                    raw,
                    v,
                    v == c.load_plan,
                    o.spec_plans()[v].spec_one_request(),
                ));
            }
            reveal(uploads_opened);
            reveal(copies_ask_nothing);
            assert(raw.plans@[v].units@[u] == raw.plans@[v].units@[u]);
            if kd.events@.len() > 0 && writes_off_host(d, v as nat, kd.den().events[0]) {
                lemma_off_host(raw, v, u);
            }
        }
    }
}

/// **The block table that fact `on.1` of upload `on.0` reads, that of store `on.2`, has the step's
/// words of that table in what the log left**, and no event of the plan writes it.
proof fn lemma_table_fact<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Sending<'t, L::Ops, R>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    on: (int, int, int),
)
    requires
        block_copied(t, s, at, qi, c),
        0 <= on.0 < checked_of(t, s).uploads_and_places.0.len() && checked_of(
            t,
            s,
        ).uploads_and_places.0[on.0].unit == t.new.path.view().lists.0[qi.0].ws[qi.1].unit,
        0 <= on.1 < checked_of(t, s).uploads_and_places.0[on.0].from@.len() && checked_of(
            t,
            s,
        ).uploads_and_places.0[on.0].from@[on.1] is Table,
        0 <= on.2 < checked_of(t, s).uploads_and_places.1.cells@.len() && is_table(
            checked_of(t, s).tables[on.2],
            checked_of(t, s).uploads_and_places.0[on.0].from@[on.1]->Table_0.block,
        ),
    ensures
        ({
            let (x, d, st) = (checked_of(t, s), t.w2.d, t.w2.r.invocations[qi.0]);
            let b = x.uploads_and_places.0[on.0].from@[on.1]->Table_0.block;
            let id = BufferId(b.0 as nat);
            &&& buffer_holds_words(
                log_left(d, t.w2.r, at.0, at.1),
                st.args,
                b,
                words_of(x.parts, on.2),
            ) && st.args.base.contains_key(id) && never_written(d, x.plan as nat, id)
            &&& buffer_bytes(st.args, d.plans[x.plan].frame, id) == byte_range(
                st.args.base[id],
                (4 * words_of(x.parts, on.2).len()) as nat,
            )
        }),
{
    let (p0, p, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let (st, x) = (r.invocations[qi.0], checked_of(t, s));
    let (raw, q, u) = (x.raw, x.plan, x.uploads_and_places.0[on.0]);
    let (ids, unit) = (u.from@[on.1]->Table_0, u.unit as int);
    let id = BufferId(ids.block.0 as nat);
    lemma_grounded(t, s, at, qi, c);
    let e = on.2;
    lemma_judged(t, s);
    lemma_judged_table(t, s, e);
    lemma_state_rows(p0);
    assert(upload_known(raw, q, x.uploads_and_places.1, u) && x.block_and_made.1.cells
        == x.uploads_and_places.1.cells@) by {
        reveal(checked_for);
        reveal(uploads_opened);
        assert(upload_known(raw, q, x.uploads_and_places.1, x.uploads_and_places.0[on.0]));
    }
    reveal(upload_known);
    let ch = choose|ch: UploadChain| upload_opened(raw, q, x.uploads_and_places.1, u, ch);
    let facts = stated(raw.contracts@, u.contract as int);
    assert(on.1 < facts.len() && of_table(facts[on.1].den(), ids) && table_ids(
        raw,
        q,
        x.uploads_and_places.1,
        ids,
        ch,
    ) && u.contract == raw.plans@[q].units@[unit].contract.0) by {
        reveal(upload_opened);
    }
    assert(apart_in(raw, q, ids)) by {
        reveal(table_ids);
        reveal(cells_opened);
    }
    assert(buffer_read(raw, ids.block));
    lemma_table_fact_loads(ids, facts[on.1].den());
    lemma_table_off_host(p, raw, q, st.args, ids.block);
    lemma_table_device(raw, (q, unit), st.args, (on.1, ids.block), at.0);
    lemma_copies_ask_none(p, d);
    lemma_table_logged(e, t, s, at, qi, c, ids.block);
}

// ---------------------------------------------------------------- A pass
/// **The table that a fact of a pass reads, before the pass's copy**: the GPU's log left the words
/// that the pass was checked with, nothing in the plan writes the table, and it is as long as its
/// buffer.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn table_there(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    k: int,
    b: BufferIx,
    words: Seq<u32>,
) -> bool {
    let (st, id) = (r.invocations[k], BufferId(b.0 as nat));
    &&& buffer_holds_words(log_left(d, r, at.0, at.1), st.args, b, words)
        && st.args.base.contains_key(id) && never_written(d, st.plan, id)
    &&& buffer_bytes(st.args, d.plans[st.plan as int].frame, id) == byte_range(
        st.args.base[id],
        (4 * words.len()) as nat,
    )
}

/// The table is there for every fact of unit `unit`'s uploads that the block alone does not decide.
#[verifier::opaque]
pub(super) open spec fn tables_there(
    d: Deployment,
    r: Run,
    made: PlainCheckInputs,
    at: (DeviceId, int),
    k: int,
    unit: int,
) -> bool {
    forall|x: int, n: int|
        0 <= x < made.plan.uploads.len() && made.plan.uploads[x].unit == unit && 0 <= n
            < made.plan.uploads[x].from@.len() ==> (
        #[trigger] made.plan.uploads[x].from@[n] matches FactFrom::Table(ids) ==> table_there(
            d,
            r,
            at,
            k,
            ids.block,
            made.words,
        ))
}

/// **Each table that a copy of a pass speaks of is there** (`lemma_table_passed`). Verified startup
/// allows a fact that the block does not decide only about the engine's own table of the store
/// that has the passes' positions (`pass_tabled`). Without a table there is no such fact.
pub(super) proof fn lemma_tables_there<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Passing,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        t.turned() && passed_out(t, s) && s.copy is None && pass_listed(t) && t.w2.d == t.w.d,
        path_holds(t.new.path.view(), t.w2.d, t.w2.r) && t.new.path.view().opened
            == t.old.path.view().opened,
        entry_sent(t, at, qi, c) && qi.0 == t.old.path.view().lists.2.len()
            && t.w2.r.invocations[qi.0].plan == s.plan,
        t.new.path.view().opened.1.raw.den() == t.w2.d && plan_facts(t.new.path.view(), t.w2.d),
        input_bounds_ok(t.new.path.view().opened.1.raw) && readout_facts(
            t.new.path.view().opened.1.raw,
        ),
        c.1.len() == c.2.len() && c.3.len() == c.1.len(),
        kept_stated(t.old.path.view().opened.1.raw) && written_page_tables_have_fact(
            t.old.path.view().opened.1.raw,
            s.plan as int,
        ),
    ensures
        tables_there(
            t.w2.d,
            t.w2.r,
            s.made,
            at,
            qi.0,
            t.new.path.view().lists.0[qi.0].ws[qi.1].unit as int,
        ),
{
    let (p0, p, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let (raw, st, unit) = (
        p.opened.1.raw,
        r.invocations[qi.0],
        p.lists.0[qi.0].ws[qi.1].unit as int,
    );
    let (q, us, places) = (st.plan as int, s.made.plan.uploads, s.made.plan.places);
    let ti = pass_table_index(p0.stores.0);
    lemma_path(p, d, r);
    lemma_copy_made(p, d, r, qi, c);
    lemma_copies_ask_none(p, d);
    lemma_state_rows(p0);
    assert(pass_made(p0, s.plan as int, s.made) && plain_checked(s.block, s.made)) by {
        reveal(passed_out);
        reveal(pass_sent);
    }
    assert(uploads_opened(raw, q, places, us) && facts_placed(us, s.made.plan.table)) by {
        reveal(plain_checked);
        reveal(plain_plan);
    }
    assert(contract_at(raw, q, unit).events@.len() == 1 && contract_of(d, q as nat, unit)
        == contract_at(raw, q, unit).den() && 0 <= q < raw.plans@.len() && 0 <= unit
        < raw.plans@[q].units@.len() && args_ok(d, q as nat, st.args)) by {
        reveal(copy_made);
    }
    lemma_unit_there(raw, q, unit);
    lemma_contract_den(contract_at(raw, q, unit));
    assert(copy_launches_on(raw, (q, unit), st.args, at.0)) by {
        reveal(copy_launches_on);
    }
    assert forall|x: int, n: int|
        0 <= x < us.len() && us[x].unit == unit && 0 <= n < us[x].from@.len() implies (
    #[trigger] us[x].from@[n] matches FactFrom::Table(ids) ==> table_there(
        d,
        r,
        at,
        qi.0,
        ids.block,
        s.made.words,
    )) by {
        if let FactFrom::Table(ids) = us[x].from@[n] {
            assert(is_table(s.made.plan.table, ids.block)) by {
                reveal(facts_placed);
            }
            if !(0 <= ti < p0.tables.len()) {
                reveal(is_table);
                assert(false);
            }
            assert(upload_known(raw, q, places, us[x])) by {
                reveal(uploads_opened);
            }
            reveal(upload_known);
            let ch = choose|ch: UploadChain| upload_opened(raw, q, places, us[x], ch);
            let facts = stated(raw.contracts@, us[x].contract as int);
            assert(n < facts.len() && of_table(facts[n].den(), ids) && table_ids(
                raw,
                q,
                places,
                ids,
                ch,
            ) && us[x].contract == raw.plans@[q].units@[unit].contract.0) by {
                reveal(upload_opened);
            }
            assert(apart_in(raw, q, ids)) by {
                reveal(table_ids);
                reveal(cells_opened);
            }
            assert(buffer_read(raw, ids.block));
            lemma_table_fact_loads(ids, facts[n].den());
            lemma_table_off_host(p, raw, q, st.args, ids.block);
            lemma_table_device(raw, (q, unit), st.args, (n, ids.block), at.0);
            lemma_table_passed(ti, t, s, at, qi, c, ids.block);
            reveal(table_there);
        }
    }
    reveal(tables_there);
}

/// **An upload of a pass has the facts that its copy states**: its block was checked for every one
/// of them (`plain_checked`), and where one is left to a block table, the table is there
/// (`lemma_tables_there`).
pub(super) proof fn lemma_plain_entry<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    of: (PlainCheckInputs, Seq<u8>),
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        path_holds(p, d, r) && 0 <= qi.0 && upload_of(p.lists, qi, c) && p.opened.1.raw.den() == d,
        plan_facts(p, d) && input_bounds_ok(p.opened.1.raw) && readout_facts(p.opened.1.raw),
        plain_checked(of.1, of.0) && of.0.plan.d == p.opened.1.raw && of.0.plan.q
            == r.invocations[qi.0].plan,
        tables_there(d, r, of.0, at, qi.0, p.lists.0[qi.0].ws[qi.1].unit as int),
        r.invocations[qi.0].args.ints == ints_den(of.0.params),
        inbox_given(p.lists.0[qi.0].frame, p.lists.0[qi.0].ws, of.0.plan.places.parts@, of.1),
        c.1.len() == c.2.len() && c.3.len() == c.1.len(),
        r.logs[at.0][at.1]->Op_at == (EventRef {
            step: qi.0 as nat,
            unit: p.lists.0[qi.0].ws[qi.1].unit as nat,
            local: p.lists.0[qi.0].ws[qi.1].local as nat,
        }),
    ensures
        super::records_sent::sent_checked(d, r, at, c),
{
    let (made, block) = of;
    let (raw, st, w, us) = (
        p.opened.1.raw,
        r.invocations[qi.0],
        p.lists.0[qi.0].ws[qi.1],
        made.plan.uploads,
    );
    let (q, unit, args) = (st.plan as int, w.unit as int, st.args);
    lemma_copy_made(p, d, r, qi, c);
    assert(uploads_opened(raw, q, made.plan.places, us)) by {
        reveal(plain_checked);
        reveal(plain_plan);
    }
    assert(contract_at(raw, q, unit).events@.len() == 1 && contract_of(d, q as nat, unit)
        == contract_at(raw, q, unit).den() && 0 <= q < raw.plans@.len() && 0 <= unit
        < raw.plans@[q].units@.len() && args_ok(d, q as nat, args)) by {
        reveal(copy_made);
    }
    let kd = contract_at(raw, q, unit);
    let e = contract_of(d, st.plan, unit).events[0];
    lemma_unit_there(raw, q, unit);
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    lemma_unit_integer(raw, q, unit);
    if e.int_post.len() == 0 {
        reveal(upload_checked);
        return;
    }
    let i = choose|i: int| 0 <= i < us.len() && (#[trigger] us[i]).unit == unit;
    assert(0 <= i < us.len() && us[i].unit == unit && upload_known(raw, q, made.plan.places, us[i])
        && copies_ask_nothing(raw, q)) by {
        reveal(uploads_opened);
        assert(copy_states(raw, q, unit)) by {
            reveal(copy_made);
        }
    }
    let u = us[i];
    reveal(upload_known);
    let ch = choose|ch: UploadChain| upload_opened(raw, q, made.plan.places, u, ch);
    lemma_chain_ends(raw, q, (made.plan.places, u, ch), args, (c.1, c.2));
    lemma_part_staged(p, r, qi, c, (made.plan.places, u, ch), block);
    lemma_unit_states(raw, q, (us, made.plan.places), i);
    let held = log_left(d, r, at.0, at.1);
    assert forall|m0: Mem, m1: Mem|
        #![trigger ints_hold(e.int_pre, m0, args), ints_hold(e.int_post, m1, args)]
        ints_hold(e.int_pre, m0, args) && holds_at(m0, c.1@, c.3) && has_bytes(m0, held)
            && same_outside(m0, m1, c.2.addrs()) && holds_at(m1, c.2@, c.3) implies ints_hold(
        e.int_post,
        m1,
        args,
    ) by {
        lemma_ends_hold((m0, m1), args, u, block, (c.1, c.2, c.3));
        assert forall|n: int| 0 <= n < u.from@.len() implies (
        #[trigger] u.from@[n] matches FactFrom::Table(ids) ==> buffer_holds_words(
            m1,
            args,
            ids.block,
            made.words,
        )) by {
            if let FactFrom::Table(ids) = u.from@[n] {
                assert(table_there(d, r, at, qi.0, ids.block, made.words)) by {
                    reveal(tables_there);
                    assert(us[i].from@[n] is Table);
                }
                reveal(table_there);
                lemma_words_kept(
                    raw,
                    (q, unit),
                    args,
                    (c.1, c.2),
                    (ids.block, made.words),
                    (held, m0, m1),
                );
            }
        }
        lemma_plain_facts_after(of, i, m1, args, unit);
    }
    reveal(upload_checked);
}

/// Every fact after a copy of a pass holds of a memory that has the block's part at both ends and
/// the words of the table that a fact reads (`lemma_plain_fact`).
proof fn lemma_plain_facts_after(
    of: (PlainCheckInputs, Seq<u8>),
    i: int,
    m: Mem,
    args: Args,
    unit: int,
)
    requires
        plain_checked(of.1, of.0) && 0 <= i < of.0.plan.uploads.len(),
        forall|n: int|
            0 <= n < of.0.plan.uploads[i].from@.len() ==> (
            #[trigger] of.0.plan.uploads[i].from@[n] matches FactFrom::Table(ids)
                ==> buffer_holds_words(m, args, ids.block, of.0.words)),
        coral_runtime_table_checks::staged_facts::record_check::block_in(
            m,
            args,
            coral_runtime_table_checks::staged_facts::record_uploads::upload_ends(
                of.0.plan.uploads[i],
            ),
            of.1,
        ),
        args.ints == ints_den(of.0.params),
        contract_at(of.0.plan.d, of.0.plan.q, unit).events@.len() == 1,
        contract_at(of.0.plan.d, of.0.plan.q, unit).events@[0].int_post@ == stated(
            of.0.plan.d.contracts@,
            of.0.plan.uploads[i].contract as int,
        ),
        facts_are_integer(contract_at(of.0.plan.d, of.0.plan.q, unit).den().events[0]),
    ensures
        ints_hold(contract_at(of.0.plan.d, of.0.plan.q, unit).den().events[0].int_post, m, args),
{
    let kd = contract_at(of.0.plan.d, of.0.plan.q, unit);
    let facts = stated(of.0.plan.d.contracts@, of.0.plan.uploads[i].contract as int);
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    let post = kd.den().events[0].int_post;
    reveal(facts_are_integer);
    assert forall|n: int| 0 <= n < post.len() implies !(post[n] is Stores)
        && coral_spec::execution::memory::holds(
        coral_spec::model::eval::no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] post[n],
        IMap::empty(),
    ) by {
        assert(post[n] == facts[n].den());
        assert(params_are(of.0.params, args)) by {
            reveal(params_are);
        }
        assert(n < facts.len() && facts.len() == of.0.plan.uploads[i].from@.len()) by {
            reveal(plain_checked);
            reveal(plain_plan);
            reveal(uploads_hold);
            assert(upload_holds(of.1, of.0.params, facts, of.0.plan.uploads[i]));
            reveal(upload_holds);
        }
        lemma_plain_fact(of.1, of.0, i, n, m, args);
        reveal(fact_in);
    }
}

} // verus!
