//! **What the path's groups refuse, and what they must not refuse**: planted false cases, each
//! refused by the clause that it breaks, and ordinary cases that must hold.
#[cfg(verus_keep_ghost)]
use {
    super::*,
    crate::session::control::inbox_given::part_item,
    crate::session::host_writes::buffer_written,
    crate::session::path::table_slots::{lemma_table_within, table_update_slot_count},
    coral_runtime_table_checks::staged_facts::table_open::ints_opened,
    coral_runtime_plugin::plugin::arena::offsets_apart,
    coral_plan_ir::data::LaunchData,
    coral_runtime_plugin::plugin::backend::packs,
    coral_spec::execution::plan_verifier::{buffer_bytes, contract_of, plan_event},
    coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes},
    coral_spec::execution::memory::{Args, Mem, ParamId},
    coral_spec::execution::run::launches_on,
};
use vstd::prelude::*;

verus! {

/// A list whose second record runs the load plan again is refused.
proof fn lemma_second_load_refused(d: Deployment, l: Seq<SubmittedInvocation>, load: int)
    requires
        l.len() >= 2 && l[1].plan == load,
    ensures
        !load_plan_only_loads(d, l, load),
{
    reveal(load_plan_only_loads);
    assert(l[1].plan == load);
}

/// A list whose first record is not the load is refused.
proof fn lemma_step_first_refused(d: Deployment, l: Seq<SubmittedInvocation>, load: int)
    requires
        l.len() >= 1 && l[0].plan != load,
    ensures
        !load_plan_only_loads(d, l, load),
{
    reveal(load_plan_only_loads);
    assert(l[0].plan != load);
}

/// A plan whose records may not be submitted launch by launch is refused if a launch of one lies in
/// no slice.
proof fn lemma_launch_left_out_refused<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
)
    requires
        !x.loose && x.slices@.len() > 0 && runs_grouped(raw, q, devs, x, rec),
        0 <= i < rec.2.len() && rec.2[i].work is Launch,
        forall|n: int|
            0 <= n < x.slices@.len() ==> !((#[trigger] x.slices@[n]).lo <= i < x.slices@[n].hi),
    ensures
        !plan_replays(raw, q, devs, graphs, x),
{
    reveal(plan_replays);
    reveal(slices_cover);
    if plan_replays(raw, q, devs, graphs, x) {
        assert(slices_cover(rec.2, x.slices@));
        assert(rec.2[i].work is Launch);
    }
}

/// **A collective in no slice is refused**, whether or not the plan's records may be submitted
/// launch by launch: the grouped list has all collectives of one GPU before the first of the other
/// GPU.
proof fn lemma_loose_collective_refused<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    i: int,
)
    requires
        x.slices@.len() > 0 && 0 <= i < x.events.events@.len()
            && x.events.events@[i].doing is Launch,
        table_open::joins(table_open::contract_at(raw, q, x.events.events@[i].unit as int)),
        forall|n: int|
            0 <= n < x.slices@.len() ==> !((#[trigger] x.slices@[n]).lo <= i < x.slices@[n].hi),
    ensures
        !plan_replays(raw, q, devs, graphs, x),
{
    reveal(plan_replays);
    reveal(pieces_in);
    reveal(in_slice);
}

/// Two slices in the wrong order are refused, and so are two that share an event.
proof fn lemma_slices_out_of_order_refused(
    raw: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    a: RunAt,
    b: RunAt,
)
    requires
        a.lo < a.hi && b.lo < b.hi && a.lo <= b.lo,
    ensures
        !pieces_in(raw, q, pe, seq![b, a]),
        a.hi > b.lo ==> !pieces_in(raw, q, pe, seq![a, b]),
{
    reveal(pieces_in);
    let (ba, ab) = (seq![b, a], seq![a, b]);
    assert(ba[0].hi > ba[1].lo && ab[0] == a && ab[1] == b);
}

/// **Must hold**: a list of three launches may be submitted as a piece, a launch and a piece, if
/// the middle one is in no slice and is not a collective.
proof fn lemma_piece_launch_piece(
    raw: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    a: RunAt,
    b: RunAt,
)
    requires
        pe.len() == 3 && a.lo == 0 && a.hi == 1 && b.lo == 2 && b.hi == 3,
        !table_open::joins(table_open::contract_at(raw, q, pe[1].unit as int)),
    ensures
        pieces_in(raw, q, pe, seq![a, b]),
{
    reveal(pieces_in);
    reveal(in_slice);
    let at = seq![a, b];
    assert(at[0].lo <= 0 < at[0].hi && at[1].lo <= 2 < at[1].hi);
}

/// A slice whose graph is in the row of a GPU that did not capture it is refused.
proof fn lemma_other_gpus_graph_refused<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    n: int,
)
    requires
        0 <= n < x.slices@.len() && runs_grouped(raw, q, devs, x, rec),
        !graphs@[x.slices@[n].dev as int][x.slices@[n].graph as int].of(
            devs[x.slices@[n].dev as int].view(),
        ),
    ensures
        !plan_replays(raw, q, devs, graphs, x),
{
    reveal(plan_replays);
    if plan_replays(raw, q, devs, graphs, x) {
        assert(slice_fits(devs, graphs, rec, x.slices@[n]));
        reveal(slice_fits);
    }
}

/// What a capture returns for the one event `p` of plan `q` that graph `g` holds, on handle `b`:
/// the launches on the event's GPU, and calls that are right for every record that has the
/// capture's buffers in place.
spec fn captured_one<B: Backend>(
    raw: DeploymentData,
    q: int,
    x: PlanRuns,
    p: PlanEvent,
    b: B,
    g: RunGraph<B>,
) -> bool {
    let lds = event_data(raw, q, p.unit as int, p.local as int).launches@.map_values(
        |l: LaunchData| l.den(),
    );
    let dev = b.view().device;
    &&& p.doing is Launch && p.owner is Device && dev == DeviceId(owner_device_id(p.owner) as nat)
    &&& g.of(b.view()) && g.run().len() == 1 && g.run()[0].ix == launches_on(lds, dev)
    &&& forall|f: InvocationFrame, m: Mem|
        places_kept(x.places@, f.bases@) && params_fit(raw.plans@[q].frame, frame_args(f))
            ==> #[trigger] packs(lds, dev, frame_args(f), m, g.run()[0].calls)
}

/// **Must hold**: a plan of one launch on each of two GPUs, each captured as a graph of its own.
/// Its two slices replay every record.
proof fn lemma_two_gpus_replay<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    opened: OpenedPlans<K::Unit>,
)
    requires
        raw.plans@.len() == 1 && raw.plans@[0].captured is Some && devs.len() == 2
            && devs[0].view().device != devs[1].view().device,
        graphs_owned(graphs, devs) && captures_live(devs) && graphs@[0].len() == 1
            && graphs@[1].len() == 1,
        x.events.events@.len() == 2 && x.slices@.len() == 2,
        x.slices@[0] == (RunAt { lo: 0, hi: 1, dev: 0, graph: 0, last: true }) && x.slices@[1] == (
        RunAt { lo: 1, hi: 2, dev: 1, graph: 0, last: true }),
        captured_one(raw, 0, x, x.events.events@[0], devs[0], graphs@[0][0]),
        captured_one(raw, 0, x, x.events.events@[1], devs[1], graphs@[1][0]),
        list_grouped(
            raw,
            0,
            opened.spec_plans()[0].spec_plan_host_reads(),
            opened.spec_plans()[0].spec_events().events@,
            x.events.events@,
        ),
        launches_kept(raw, 0, x.events.events@, x.launches@) && places_once(x.places@),
    ensures
        graphs_right::<B, K>(raw, devs, graphs, seq![x], opened),
{
    reveal(graphs_right);
    reveal(eager_unsliced);
    reveal(plan_replays);
    assert(graphs@.len() == 2) by {
        reveal(graphs_owned);
    }
    let pe = x.events.events@;
    assert(pieces_in(raw, 0, pe, x.slices@)) by {
        reveal(pieces_in);
        reveal(in_slice);
        assert forall|i: int| 0 <= i < pe.len() implies in_slice(x.slices@, i) by {
            assert(x.slices@[i].lo <= i < x.slices@[i].hi);
        }
    }
    assert forall|rec: (nat, InvocationFrame, Seq<EventWork>)| #[trigger]
        runs_grouped(raw, 0, devs, x, rec) implies (x.loose || slices_cover(rec.2, x.slices@))
        && forall|n: int|
        0 <= n < x.slices@.len() ==> slice_fits(devs, graphs, rec, #[trigger] x.slices@[n]) by {
        let ws = rec.2;
        reveal(runs_grouped);
        reveal(item_of);
        assert(item_of(raw, 0, devs, pe[0], ws[0]) && item_of(raw, 0, devs, pe[1], ws[1]));
        assert(ws[0].owner == LogOwner::Device(0usize) && ws[1].owner == LogOwner::Device(1usize));
        assert(slices_cover(ws, x.slices@)) by {
            reveal(slices_cover);
            assert forall|i: int|
                0 <= i < ws.len() && (#[trigger] ws[i]).work is Launch implies exists|n: int|
                0 <= n < x.slices@.len() && (#[trigger] x.slices@[n]).lo <= i < x.slices@[n].hi by {
                assert(x.slices@[i].lo <= i < x.slices@[i].hi);
            }
        }
        assert forall|n: int| 0 <= n < x.slices@.len() implies slice_fits(
            devs,
            graphs,
            rec,
            #[trigger] x.slices@[n],
        ) by {
            let (g, b, ls) = (graphs@[n][0], devs[n], ws[n].work->Launch_0);
            assert(captured_one(raw, 0, x, pe[n], b, g));
            g.lemma_of(b.view());
            assert(keeps_after(ws, n, g.run().len(), g.before())) by {
                reveal(keeps_after);
            }
            assert(run_of_record(rec, n, g.run(), b.view().device)) by {
                reveal(run_of_record);
                assert(ls@ == event_data(raw, 0, pe[n].unit as int, pe[n].local as int).launches@);
            }
            reveal(slice_fits);
        }
    }
    assert(slices_launch(devs, pe, x.slices@)) by {
        reveal(slices_launch);
        assert forall|n: int, i: int|
            0 <= n < x.slices@.len() && x.slices@[n].lo <= i < x.slices@[n].hi implies (
        #[trigger] pe[i]).doing is Launch && pe[i].owner is Device && devs[(
        #[trigger] x.slices@[n]).dev as int].view().device == DeviceId(
            owner_device_id(pe[i].owner) as nat,
        ) by {
            assert(i == n && captured_one(raw, 0, x, pe[n], devs[n], graphs@[n][0]));
        }
    }
    assert(seq![x][0] == x);
}

/// **A slice over an event that is not a launch on its GPU is refused**, such as a fill or another
/// GPU's launch: a record's list would omit that event's entry. `at`: the plan, the slice and the
/// event.
proof fn lemma_slice_of_another_refused<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    runs: Seq<PlanRuns>,
    opened: OpenedPlans<K::Unit>,
    at: (int, int, int),
)
    requires
        ({
            let (q, n, i) = at;
            0 <= q < runs.len() && 0 <= n < runs[q].slices@.len() && runs[q].slices@[n].lo <= i
                < runs[q].slices@[n].hi
        }),
        ({
            let (q, n, i) = at;
            let p = runs[q].events.events@[i];
            !(p.doing is Launch) || devs[runs[q].slices@[n].dev as int].view().device != DeviceId(
                owner_device_id(p.owner) as nat,
            )
        }),
    ensures
        !graphs_right::<B, K>(raw, devs, graphs, runs, opened),
{
    let (q, n, i) = at;
    reveal(graphs_right);
    reveal(slices_launch);
    if graphs_right::<B, K>(raw, devs, graphs, runs, opened) {
        assert(slices_launch(devs, runs[q].events.events@, runs[q].slices@));
        assert(runs[q].slices@[n].hi <= runs[q].events.events@.len());
    }
}

/// **Must hold**: a plan without a slice, such as one for which no graph was captured.
proof fn lemma_no_slices<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
)
    requires
        x.slices@.len() == 0,
    ensures
        plan_replays(raw, q, devs, graphs, x),
{
    reveal(plan_replays);
}

/// A slot that is both free and in use is refused.
proof fn lemma_slot_twice_refused<B: Backend>(
    raw: DeploymentData,
    free: Seq<TransferSlots<B>>,
    busy: Seq<DevRange>,
    given: Seq<DevRange>,
    made: Seq<AllocationRange>,
    i: int,
    j: int,
)
    requires
        0 <= i < free_ranges(free).len() && 0 <= j < busy.len() && free_ranges(free)[i] == busy[j],
    ensures
        !slots_owned(raw, free, busy, given, made),
{
    reveal(slots_owned);
    reveal(all_apart);
    let (fr, all) = (free_ranges(free), free_ranges(free) + busy);
    assert(all[i] == fr[i] && all[fr.len() + j] == busy[j]);
    if slots_owned(raw, free, busy, given, made) {
        assert(all[i].len() > 0);
        assert(offsets_apart(all[i], all[fr.len() + j]));
    }
}

/// With depth two, one free slot for the whole table and none in use are too few: of two steps that
/// each send the whole table, the second would find none.
proof fn lemma_one_whole_table_slot_refused<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    next: nat,
    d: int,
    q: int,
)
    requires
        of.2.len() > 0 && free_slot_count(free[d], 4 * (of.2[0].1 * of.2[0].0), false) == 1,
        0 <= d < devs.len() && 0 <= q < of.0.plans@.len() && q != of.1,
    ensures
        !slots_enough(of, devs, free, (Seq::empty(), Seq::empty()), (2, next)),
{
    reveal(slots_enough);
    reveal(enough_for);
    reveal(max_submission_slots);
    reveal(table_update_slot_count);
    reveal(out_slots);
    let n = 4 * (of.2[0].1 * of.2[0].0);
    lemma_table_within(of.2, 0, n);
    let used = (
        Seq::<InFlightSubmission<B>>::empty(),
        Seq::<((nat, int), FinishedReadback<B>)>::empty(),
    );
    let x = devs[d].view().device.0 as u64;
    if slots_enough(of, devs, free, used, (2, next)) {
        assert(enough_for(of, devs, free, used, (2, next), (d, n, q)));
        assert(max_submission_slots(of, q, x, n, false) >= 1);
        assert(2 * max_submission_slots(of, q, x, n, false) >= 2);
        assert(out_slots(of.0.den(), used.0, d, n, false) == 0);
    }
}

/// A submission that is `light` and holds a staging slot is refused: `depth` steps beside it would
/// find too few.
proof fn lemma_copy_with_a_slot_refused<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    d: int,
    n: int,
)
    requires
        used.0.len() > 0 && used.0[0].light && 0 <= d < devs.len() && flying_slots(
            used.0[0].tickets_by_record@,
            d,
            n,
            false,
        ) > 0,
    ensures
        !slots_enough(of, devs, free, used, at),
{
    reveal(slots_enough);
    reveal(crate::session::path::outs::holds_none);
}

/// A deployment with only the load plan is refused: the counts are of the other plans, so none
/// would cover the load's own slots.
proof fn lemma_load_alone_refused<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
)
    requires
        of.0.plans@.len() == 1,
    ensures
        !slots_enough(of, devs, free, used, at),
{
    reveal(slots_enough);
}

/// A submission of two records whose first one reads something back is refused: its outboxes would
/// belong to two records.
proof fn lemma_two_read_back_refused<B: Backend>(d: Deployment, out: Seq<InFlightSubmission<B>>)
    requires
        out.len() > 0 && out[0].tickets_by_record@.len() == 2
            && out[0].tickets_by_record@[0].reads@.len() > 0,
    ensures
        !reads_last(d, out),
{
    reveal(reads_last);
}

/// A load plan that reads something back is refused, since no outbox is counted for its record.
proof fn lemma_load_reads_back_refused<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    x: u64,
    n: int,
)
    requires
        plan_slot_count(of.0, of.1, x, n, true) > 0,
    ensures
        !slots_enough(of, devs, free, used, at),
{
    reveal(slots_enough);
}

/// A record with a readback, of a plan without a host read, is refused: nothing would read its
/// outbox.
proof fn lemma_unread_outbox_refused<U>(o: OpenedPlans<U>, p: int, ws: Seq<EventWork>)
    requires
        o.spec_plans()[p].spec_plan_host_reads().len() == 0 && listed_events(
            ws,
            true,
            ws.len() as int,
        ).len() > 0,
    ensures
        !read_lands(o, p, ws),
{
    reveal(read_lands);
}

/// A plan whose host read runs on the home host of a GPU is refused.
proof fn lemma_read_on_home_row_refused<B: Backend, U>(
    o: OpenedPlans<U>,
    sides: Sides<B>,
    lists: PathLists,
    p: int,
    x: int,
    d: int,
)
    requires
        0 <= p < o.spec_plans().len() && 0 <= x < o.spec_plans()[p].spec_read_hosts().len() && 0
            <= d < sides.devices().len(),
        DeviceId(o.spec_hosts()[o.spec_plans()[p].spec_read_hosts()[x] as int] as nat)
            == sides.devices()[d].view().host,
    ensures
        !host_reads_right(o, sides, lists),
{
    reveal(host_reads_right);
    let (host_index, dev) = (o.spec_plans()[p].spec_read_hosts()[x], sides.devices()[d]);
    assert(DeviceId(o.spec_hosts()[host_index as int] as nat) == dev.view().host);
}

/// A listed read by a unit that verified startup did not list as a read is refused.
proof fn lemma_other_unit_read_refused<B: Backend, U>(
    o: OpenedPlans<U>,
    sides: Sides<B>,
    lists: PathLists,
    q: int,
)
    requires
        0 <= q < lists.1.len(),
        !plan_meet::read_of(
            o.spec_plans()[lists.2[lists.1[q].at.step as int].plan as int].spec_plan_host_reads(),
            lists.1[q].at.unit as int,
        ),
    ensures
        !host_reads_right(o, sides, lists),
{
    reveal(host_reads_right);
}

/// A record that ends with a host unit is refused: no later upload takes its bytes, so nothing
/// would show that the unit had finished.
proof fn lemma_last_fill_refused(ws: Seq<EventWork>)
    requires
        ws.len() > 0 && ws.last().work is Host,
    ensures
        !host_units_have_uploads(ws),
{
    reveal(host_units_have_uploads);
    assert(ws[ws.len() - 1].work is Host);
}

/// A free slot is refused if it is on another host than a buffer for which it would stand.
proof fn lemma_other_row_refused(
    raw: DeploymentData,
    x: u64,
    r: DevRange,
    back: bool,
    q: int,
    b: int,
)
    requires
        0 <= q < raw.plans@.len() && !copies_plan(raw, q) && takes_slot(
            raw,
            q,
            x,
            r.len() as int,
            back,
            b,
        ),
        r.device() != DeviceId(
            raw.plans@[q].frame.allocs@[raw.plans@[q].frame.buffers@[b].alloc as int].device as nat,
        ),
    ensures
        !on_its_row(raw, x, r, back),
{
    reveal(on_its_row);
}

/// A record whose first event is a host unit is refused if the host keeps other bytes of it
/// than the record says, or fewer bytes than its slot has.
proof fn lemma_other_left_refused<B: Backend>(
    sides: Sides<B>,
    x: InvocationSubmission,
    j: usize,
    n: nat,
)
    requires
        x.placed.len() >= 1 && x.ws.len() >= 1 && x.ws[0].work is Host && x.placed[0] == (
            LogOwner::Host(j),
            n,
        ),
        j < sides.hosts().len() && n < sides.hosts()[j as int].ran().len(),
        sides.hosts()[j as int].ran()[n as int] matches HostWorkEntry::Unit { after, .. } && (after
            != x.left.get(0) || after.len() != x.ws[0].work->Host_dst.len()),
    ensures
        !hosts_ran(sides, seq![x], Seq::empty()),
{
    reveal(hosts_ran);
    reveal(unit_ran);
    assert(seq![x][0] == x);
    assert(!unit_ran(sides, x, 0));
}

/// An update that is noted although its token record was not submitted whole is refused.
proof fn lemma_noted_early_refused(
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    next: nat,
    i: int,
)
    requires
        0 <= i < tables.0.len(),
        tables.1[i] >= next || !sent_whole(records.0, tables.1[i] as int),
    ensures
        !table_updates_sent_whole(tables, records, next),
{
    reveal(table_updates_sent_whole);
    if table_updates_sent_whole(tables, records, next) {
        assert(update_of(tables.0[i].update));
    }
}

// ---------------------------------------------------------------- The block table's updates
/// Item `n` of record `x` is a host unit that reads exactly `bytes`, at address `at`.
// verus-lint: allow(bytes): a run's host bytes, as `part_taken` takes them
spec fn unit_reads(x: InvocationSubmission, n: int, at: Addr, bytes: Seq<u8>) -> bool {
    0 <= n < x.ws.len() && (x.ws[n].work matches Doing::Host { from, .. } && from.range().addr()
        == at && from.range().len() == bytes.len() && from@ == bytes)
}

/// The address of the inbox of copy `c` of `u` in record `x`.
spec fn inbox_at(x: InvocationSubmission, u: UpdatePlan, c: int) -> Addr {
    frame_args(x.frame).base[BufferId(u.copies@[c].inbox.0 as nat)]
}

/// A host unit that reads the whole inbox with the run's bytes satisfies `bytes_taken`.
proof fn lemma_unit_takes(x: InvocationSubmission, n: int, b: BufferIx, bytes: Seq<u8>)
    requires
        frame_args(x.frame).base.contains_key(BufferId(b.0 as nat)) && bytes.len() <= usize::MAX,
        unit_reads(x, n, frame_args(x.frame).base[BufferId(b.0 as nat)], bytes),
    ensures
        bytes_taken(x.frame, x.ws, b, bytes),
{
    let p = InboxPart { buffer: b, start: 0, end: bytes.len() as usize };
    assert(part_item(x.frame, x.ws, p, bytes, n)) by {
        reveal(part_item);
        assert(bytes.subrange(0, bytes.len() as int) =~= bytes);
    }
    reveal(part_taken);
    reveal(bytes_taken);
    assert(part_taken(x.frame, x.ws, p, bytes));
}

/// `bytes_taken` implies that a host unit reads the buffer, with those bytes.
proof fn lemma_taken_unit(x: InvocationSubmission, b: BufferIx, bytes: Seq<u8>) -> (n: int)
    requires
        bytes_taken(x.frame, x.ws, b, bytes),
    ensures
        unit_reads(x, n, frame_args(x.frame).base[BufferId(b.0 as nat)], bytes),
{
    reveal(bytes_taken);
    reveal(part_taken);
    reveal(part_item);
    let p = choose|p: InboxPart|
        p.buffer == b && p.start == 0 && p.end == bytes.len() && #[trigger] part_taken(
            x.frame,
            x.ws,
            p,
            bytes,
        );
    let n = choose|n: int| #[trigger] part_item(x.frame, x.ws, p, bytes, n);
    assert(bytes.subrange(0, bytes.len() as int) =~= bytes);
    n
}

/// The update plan that sent run `j` of noted update `i`, if `update_given` holds.
proof fn lemma_given_by(
    update: Seq<UpdatePlan>,
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    i: int,
    j: int,
) -> (x: int)
    requires
        update_given(update, tables, records),
        0 <= i < tables.0.len() && 0 <= j < tables.0[i].update.sent.len(),
    ensures
        0 <= x < update.len(),
        run_sent_by_plan(
            update[x],
            tables.0[i].update.width,
            tables.0[i].update.sent[j],
            records.0[record_of_noted_run(tables, i, j)],
            records.1[record_of_noted_run(tables, i, j)].plan,
        ),
{
    reveal(update_given);
    let run = tables.0[i].update.sent[j];
    assert(run_sent(
        update,
        tables.0[i].update.width,
        run,
        records.0[record_of_noted_run(tables, i, j)],
        records.1[record_of_noted_run(tables, i, j)].plan,
    ));
    reveal(run_sent);
    choose|x: int|
        0 <= x < update.len() && run_sent_by_plan(
            #[trigger] update[x],
            tables.0[i].update.width,
            run,
            records.0[record_of_noted_run(tables, i, j)],
            records.1[record_of_noted_run(tables, i, j)].plan,
        )
}

/// Record `x` has 0 as the first word of its run, for every update plan.
spec fn first_word_zero(update: Seq<UpdatePlan>, x: InvocationSubmission) -> bool {
    forall|p: int|
        0 <= p < update.len() ==> frame_args(x.frame).ints[ParamId(
            (#[trigger] update[p]).first.0 as nat,
        )] == 0
}

/// So its integers are not those of a run that starts at row 28, for any update plan.
proof fn lemma_zero_not_run(
    raw: DeploymentData,
    update: Seq<UpdatePlan>,
    load: usize,
    size: (int, int),
    x: InvocationSubmission,
)
    requires
        table_opened(raw, update, load, Some(size)) && 0 < size.1 * 28 <= i64::MAX
            && first_word_zero(update, x),
    ensures
        forall|p: int|
            0 <= p < update.len() ==> frame_args(x.frame).ints != ints_den(
                run_ints(#[trigger] update[p], size.1, 28),
            ),
{
    assert forall|p: int| 0 <= p < update.len() implies frame_args(x.frame).ints != ints_den(
        run_ints(#[trigger] update[p], size.1, 28),
    ) by {
        let u = update[p];
        assert(u.first.0 < u.ints@.len()) by {
            reveal(table_opened);
            reveal(updates_opened);
            assert(update_opened(raw, update[p], size.0, size.1));
            reveal(update_opened);
            reveal(ints_opened);
        }
        assert(run_ints(u, size.1, 28)[u.first.0 as int] == (size.1 * 28) as i64);
        assert(ints_den(run_ints(u, size.1, 28))[ParamId(u.first.0 as nat)] == size.1 * 28);
    }
}

/// The run of rows 28 to 31, with the right bytes on every GPU but sent to row 0 and after: the
/// record's integer for the first word is 0. `run_sent_by_plan` refuses it, since these are not the
/// run's integers for any update plan.
proof fn lemma_run_to_row_zero_refused(
    raw: DeploymentData,
    update: Seq<UpdatePlan>,
    load: usize,
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    i: int,
    j: int,
)
    requires
        0 <= i < tables.0.len() && 0 <= j < tables.0[i].update.sent.len(),
        table_opened(raw, update, load, Some((tables.0[i].rows, tables.0[i].update.width))),
        tables.0[i].update.sent[j].spec_first_row() == 28
            && tables.0[i].update.sent[j].spec_row_count() == 4,
        0 < tables.0[i].update.width * 28 <= i64::MAX,
        ({
            let x = records.0[record_of_noted_run(tables, i, j)];
            first_word_zero(update, x) && forall|p: int, c: int|
                0 <= p < update.len() && 0 <= c < update[p].copies@.len() ==> bytes_taken(
                    x.frame,
                    x.ws,
                    (#[trigger] update[p].copies@[c]).inbox,
                    tables.0[i].update.sent[j].spec_bytes(),
                )
        }),
    ensures
        forall|p: int|
            0 <= p < update.len() ==> frame_args(
                records.0[record_of_noted_run(tables, i, j)].frame,
            ).ints != ints_den(run_ints(#[trigger] update[p], tables.0[i].update.width, 28)),
        !update_given(update, tables, records),
{
    let (x, w) = (records.0[record_of_noted_run(tables, i, j)], tables.0[i].update.width);
    lemma_zero_not_run(raw, update, load, (tables.0[i].rows, w), x);
    if update_given(update, tables, records) {
        let p = lemma_given_by(update, tables, records, i, j);
        reveal(run_sent_by_plan);
        assert(frame_args(x.frame).ints == ints_den(run_ints(update[p], w, 28)));
    }
}

/// The right rows, but byte `odd.0` of the run is `odd.1`, which is wrong, so a request would read
/// another page. `bytes_taken` for the first copy refuses it.
proof fn lemma_other_word_refused(
    raw: DeploymentData,
    update: Seq<UpdatePlan>,
    load: usize,
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    at: (int, int),
    odd: (int, u8),
)
    requires
        0 <= at.0 < tables.0.len() && 0 <= at.1 < tables.0[at.0].update.sent.len(),
        table_opened(raw, update, load, Some((tables.0[at.0].rows, tables.0[at.0].update.width))),
        ({
            let (x, bytes) = (
                records.0[record_of_noted_run(tables, at.0, at.1)],
                tables.0[at.0].update.sent[at.1].spec_bytes(),
            );
            &&& 0 <= odd.0 < bytes.len() && odd.1 != bytes[odd.0]
            &&& forall|m: int|
                0 <= m < x.ws.len() ==> ((#[trigger] x.ws[m]).work matches Doing::Host { from, .. }
                    ==> from@ == bytes.update(odd.0, odd.1))
        }),
    ensures
        forall|p: int|
            0 <= p < update.len() ==> !bytes_taken(
                records.0[record_of_noted_run(tables, at.0, at.1)].frame,
                records.0[record_of_noted_run(tables, at.0, at.1)].ws,
                (#[trigger] update[p]).copies@[0].inbox,
                tables.0[at.0].update.sent[at.1].spec_bytes(),
            ),
        !update_given(update, tables, records),
{
    let (x, bytes) = (
        records.0[record_of_noted_run(tables, at.0, at.1)],
        tables.0[at.0].update.sent[at.1].spec_bytes(),
    );
    assert forall|p: int| 0 <= p < update.len() implies !bytes_taken(
        x.frame,
        x.ws,
        (#[trigger] update[p]).copies@[0].inbox,
        bytes,
    ) by {
        if bytes_taken(x.frame, x.ws, update[p].copies@[0].inbox, bytes) {
            let m = lemma_taken_unit(x, update[p].copies@[0].inbox, bytes);
            assert(x.ws[m].work is Host);
            assert(bytes.update(odd.0, odd.1)[odd.0] == odd.1);
        }
    }
    if update_given(update, tables, records) {
        let p = lemma_given_by(update, tables, records, at.0, at.1);
        reveal(run_sent_by_plan);
        assert(update[p].copies@.len() > 0) by {
            reveal(table_opened);
            reveal(updates_opened);
            assert(update_opened(raw, update[p], tables.0[at.0].rows, tables.0[at.0].update.width));
            reveal(update_opened);
        }
        assert(bytes_taken(x.frame, x.ws, update[p].copies@[0].inbox, bytes));
    }
}

/// On two GPUs, a record that gives the run's bytes only to the first GPU's copy. The second GPU's
/// inbox gets other bytes, such as the older words, or no unit reads it. `bytes_taken` for the
/// second copy refuses it.
proof fn lemma_one_gpu_filled_refused(
    update: Seq<UpdatePlan>,
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    i: int,
    j: int,
)
    requires
        0 <= i < tables.0.len() && 0 <= j < tables.0[i].update.sent.len(),
        ({
            let (x, bytes) = (
                records.0[record_of_noted_run(tables, i, j)],
                tables.0[i].update.sent[j].spec_bytes(),
            );
            forall|p: int|
                0 <= p < update.len() ==> {
                    &&& (#[trigger] update[p]).copies@.len() == 2 && bytes_taken(
                        x.frame,
                        x.ws,
                        update[p].copies@[0].inbox,
                        bytes,
                    )
                    &&& forall|m: int|
                        0 <= m < x.ws.len() ==> !#[trigger] unit_reads(
                            x,
                            m,
                            inbox_at(x, update[p], 1),
                            bytes,
                        )
                }
        }),
    ensures
        forall|p: int|
            0 <= p < update.len() ==> !bytes_taken(
                records.0[record_of_noted_run(tables, i, j)].frame,
                records.0[record_of_noted_run(tables, i, j)].ws,
                (#[trigger] update[p]).copies@[1].inbox,
                tables.0[i].update.sent[j].spec_bytes(),
            ),
        !update_given(update, tables, records),
{
    let (x, bytes) = (
        records.0[record_of_noted_run(tables, i, j)],
        tables.0[i].update.sent[j].spec_bytes(),
    );
    assert forall|p: int| 0 <= p < update.len() implies !bytes_taken(
        x.frame,
        x.ws,
        (#[trigger] update[p]).copies@[1].inbox,
        bytes,
    ) by {
        if bytes_taken(x.frame, x.ws, update[p].copies@[1].inbox, bytes) {
            let m = lemma_taken_unit(x, update[p].copies@[1].inbox, bytes);
            assert(unit_reads(x, m, inbox_at(x, update[p], 1), bytes));
        }
    }
    if update_given(update, tables, records) {
        let p = lemma_given_by(update, tables, records, i, j);
        reveal(run_sent_by_plan);
        assert(bytes_taken(x.frame, x.ws, update[p].copies@[1].inbox, bytes));
    }
}

/// **Must hold**: rows 28 to 31 changed, and one record of the update plan for four rows sends them
/// to two GPUs, with a host unit for each inbox.
proof fn lemma_two_gpus_updated(
    update: Seq<UpdatePlan>,
    t: StepTableUpdate,
    token: nat,
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    p: int,
    units: (int, int),
)
    requires
        t.update.sent.len() == 1 && t.update.sent[0].spec_first_row() == 28
            && t.update.sent[0].spec_row_count() == 4 && 1 <= token,
        0 <= p < update.len() && update[p].rows == 4 && update[p].copies@.len() == 2,
        ({
            let (x, bytes) = (records.0[token - 1], t.update.sent[0].spec_bytes());
            let has = frame_args(x.frame).base;
            &&& records.1[token - 1].plan == update[p].plan && bytes.len() <= usize::MAX
            &&& frame_args(x.frame).ints == ints_den(run_ints(update[p], t.update.width, 28))
            &&& has.contains_key(BufferId(update[p].copies@[0].inbox.0 as nat)) && has.contains_key(
                BufferId(update[p].copies@[1].inbox.0 as nat),
            )
            &&& unit_reads(x, units.0, inbox_at(x, update[p], 0), bytes) && unit_reads(
                x,
                units.1,
                inbox_at(x, update[p], 1),
                bytes,
            )
        }),
    ensures
        update_given(update, (seq![t], seq![token], seq![(token - 1) as nat]), records),
{
    let tables = (seq![t], seq![token], seq![(token - 1) as nat]);
    let (x, u) = (records.0[token - 1], update[p]);
    assert(run_sent_by_plan(u, t.update.width, t.update.sent[0], x, records.1[token - 1].plan)) by {
        reveal(run_sent_by_plan);
        lemma_unit_takes(x, units.0, u.copies@[0].inbox, t.update.sent[0].spec_bytes());
        lemma_unit_takes(x, units.1, u.copies@[1].inbox, t.update.sent[0].spec_bytes());
        assert forall|c: int| 0 <= c < u.copies@.len() implies bytes_taken(
            x.frame,
            x.ws,
            (#[trigger] u.copies@[c]).inbox,
            t.update.sent[0].spec_bytes(),
        ) by {
            assert(c == 0 || c == 1);
        }
    }
    reveal(update_given);
    assert(tables.0[0] == t && record_of_noted_run(tables, 0, 0) == token - 1);
    assert(run_sent(update, t.update.width, t.update.sent[0], x, records.1[token - 1].plan)) by {
        reveal(run_sent);
    }
}

/// A first update that relies on what the GPUs hold is refused: it might send nothing, and what
/// they hold is unknown.
proof fn lemma_first_held_refused(tables: Seq<StepTableUpdate>, records: Seq<nat>, firsts: Seq<nat>)
    requires
        tables.len() > 0 && tables[0].update.held,
    ensures
        !tables_chain((tables, records, firsts)),
{
    reveal(tables_chain);
    assert(tables[0].update.held);
}

/// Two updates whose records overlap are refused: record 4 is the first one's token record, and the
/// two runs of the second one would be records 4 and 5.
proof fn lemma_runs_overlap_refused(tables: Seq<StepTableUpdate>, firsts: Seq<nat>)
    requires
        tables.len() == 2 && tables[1].update.sent.len() == 2 && firsts.len() == 2 && firsts[1]
            == 4,
    ensures
        !tables_chain((tables, seq![4, 6], firsts)),
{
    reveal(tables_chain);
    if tables_chain((tables, seq![4, 6], firsts)) {
        assert(tables[0].update.after == tables[1].update.before);
        assert(seq![4nat, 6nat][0] == 4 && seq![4nat, 6nat][1] == 6);
    }
}

/// A live path without a table state, between two calls, is refused.
proof fn lemma_no_table_refused(tables: Seq<TableNotes>)
    ensures
        !table_kept(None, true, tables),
{
    reveal(table_kept);
}

/// A buffer of another plan lies at the home that plan `t.0` has for the block table, and some
/// event of that other plan may store in it. This is refused, also if the other plan does not name
/// the table. `table_opened` alone would accept it.
proof fn lemma_scratch_on_table_refused(
    of: (DeploymentData, int, Option<(int, int)>),
    update: Seq<UpdatePlan>,
    homes: (Ragged<usize>, Seq<AllocationRange>),
    w: (int, int),
    t: (int, int),
)
    requires
        beside_updates(of.0, of.1, update, w.0, w.1) && is_table(
            of.0,
            table_open::rows_of(update, of.2).buffers,
            t.0,
            t.1,
        ),
        buffer_allocation(of.0, homes, w.0, w.1) == buffer_allocation(of.0, homes, t.0, t.1)
            && buffer_allocation(of.0, homes, t.0, t.1).size > 0,
        !never_written(of.0.den(), w.0 as nat, BufferId(w.1 as nat)),
    ensures
        !table_range_unshared_by_plan(of, update, homes),
{
    reveal(table_range_unshared_by_plan);
}

/// The same if the plan does not say that it writes the buffer: event `e` (unit, event) writes past
/// the end of another buffer and stores byte `x` in this one. Refused.
proof fn lemma_store_past_end_refused(
    of: (DeploymentData, int, Option<(int, int)>),
    update: Seq<UpdatePlan>,
    homes: (Ragged<usize>, Seq<AllocationRange>),
    w: (int, int),
    t: (int, int),
    e: (int, int),
    ran: (Args, Mem, Addr),
)
    requires
        beside_updates(of.0, of.1, update, w.0, w.1) && is_table(
            of.0,
            table_open::rows_of(update, of.2).buffers,
            t.0,
            t.1,
        ),
        buffer_allocation(of.0, homes, w.0, w.1) == buffer_allocation(of.0, homes, t.0, t.1)
            && buffer_allocation(of.0, homes, t.0, t.1).size > 0,
        !buffer_written(of.0.den(), w.0 as nat, BufferId(w.1 as nat)),
        ({
            let (d, q, (args, m, x)) = (of.0.den(), w.0 as nat, ran);
            let ev = contract_of(d, q, e.0).events[e.1];
            &&& plan_event(d, q, e.0, e.1) && args_ok(d, q, args) && ints_hold(ev.int_pre, m, args)
            &&& views_write_bytes(m, args, ev.writes).contains(x) && buffer_bytes(
                args,
                d.plans[q as int].frame,
                BufferId(w.1 as nat),
            ).contains(x)
        }),
    ensures
        !table_range_unshared_by_plan(of, update, homes),
{
    let (d, q, (args, m, x)) = (of.0.den(), w.0 as nat, ran);
    assert(!never_written(d, q, BufferId(w.1 as nat))) by {
        reveal(never_written);
        let bytes = views_write_bytes(m, args, contract_of(d, q, e.0).events[e.1].writes);
        assert(bytes.contains(x));
    }
    lemma_scratch_on_table_refused(of, update, homes, w, t);
}

/// **Must hold**: a deployment without a block table, wherever its plans write.
proof fn lemma_no_table_no_home(
    raw: DeploymentData,
    load: int,
    update: Seq<UpdatePlan>,
    homes: (Ragged<usize>, Seq<AllocationRange>),
)
    ensures
        table_range_unshared_by_plan((raw, load, None), update, homes),
{
    reveal(table_range_unshared_by_plan);
    reveal(is_table);
}

/// A noted table with a word equal to the number of pages in the pool is refused, whether a run
/// sent the word or not: it names no page.
proof fn lemma_no_page_refused(
    tables: Seq<StepTableUpdate>,
    shape: Option<(int, int)>,
    pool: int,
    i: int,
    w: int,
)
    requires
        0 <= i < tables.len() && 0 <= w < tables[i].update.after.len() && tables[i].update.after[w]
            == pool,
    ensures
        !words_below(tables[i].update.after, pool) && !tables_shaped(tables, shape, pool),
{
    reveal(tables_shaped);
    reveal(words_below);
    assert(tables[i].update.after[w] == pool);
}

/// The first run of a submission that failed, so of an update that was not noted: rows 28 to 31,
/// sent to row 0 and after. It is refused by the integers too.
proof fn lemma_unnoted_to_row_zero_refused(
    raw: DeploymentData,
    update: Seq<UpdatePlan>,
    load: usize,
    size: (int, int),
    runs: Seq<TableRun>,
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    k: int,
)
    requires
        runs.len() > 0 && k + 1 == records.1.len() && runs[0].spec_first_row() == 28
            && runs[0].spec_row_count() == 4,
        table_opened(raw, update, load, Some(size)) && 0 < size.1 * 28 <= i64::MAX,
        first_word_zero(update, records.0[k]),
    ensures
        !runs_given(update, size.1, runs, records, k),
{
    lemma_zero_not_run(raw, update, load, size, records.0[k]);
    reveal(runs_given);
    if runs_given(update, size.1, runs, records, k) {
        assert(run_sent(update, size.1, runs[0], records.0[k + 0], records.1[k + 0].plan));
        reveal(run_sent);
        reveal(run_sent_by_plan);
    }
}

/// An update plan that opened as a plan of tokens is refused: its records would run steps without a
/// name.
proof fn lemma_update_of_tokens_refused<U>(
    plans: Seq<PlanOpened<U>>,
    update: Seq<UpdatePlan>,
    x: int,
)
    requires
        0 <= x < update.len() && plans[update[x].plan as int].spec_plan_invocation_kind() is Tokens,
    ensures
        !update_plans_have_kind(plans, update),
{
    reveal(update_plans_have_kind);
}

/// A plan of tokens without a writer is refused: no step of it could be built.
proof fn lemma_no_writer_refused<U>(
    raw: DeploymentData,
    plans: Seq<PlanOpened<U>>,
    writers: Seq<Option<PlanBlockWriter>>,
    q: int,
)
    requires
        0 <= q < writers.len() && writers[q] is None
            && plans[q].spec_plan_invocation_kind() is Tokens,
    ensures
        !writers_right(raw, plans, writers),
{
    reveal(writers_right);
}

/// If a submission was waited for and has no outbox left to read, its records must count as seen.
/// Otherwise it is refused.
proof fn lemma_unseen_gap_refused<B: Backend>(
    d: Deployment,
    sides: Sides<B>,
    lists: PathLists,
    at: (nat, nat),
    first: nat,
)
    requires
        sides.live() && at.0 < first,
    ensures
        !seen_right(d, sides, lists, at, (0, first)),
{
    reveal(seen_right);
}

/// **Must hold**: a path that ended in a later call still says that every record it counted was
/// submitted whole, including record 0.
proof fn lemma_ended_keeps_whole<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
        !p.sides.live() && p.next >= 1 && p.lists.0.len() == p.next + 1,
    ensures
        sent_whole(p.lists.0, 0),
        p.names.loaded() && facts_given(d, r, p.sides.ran(), p.load),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    assert(sent_whole(p.lists.0, 0));
}

} // verus!
