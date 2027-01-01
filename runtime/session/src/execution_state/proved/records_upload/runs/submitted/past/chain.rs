//! A copy that a chain sends: its entry, its upload and its launch, and the channel by which the
//! block's part arrives at the chain's GPU buffer (`lemma_part_channel`).
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::{staged_copy, StagedCopy};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::block_stays::part_len;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::cache_slots::{lemma_part_sized, part_arrives};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{
    exits_of, lemma_exits_on_hosts, lemma_planned_cover,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_listed_steps;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::lemma_whole_record_logged;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::record_pos::record_pos;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::inbox_given;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::channel::{
    channel, content, lemma_send, lemma_start, Patch, StagedRegion,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::last_stager::leaves;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{
    part_copy, fill_states, lemma_part_off_host, part_opened, slot_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::whole_write::{lemma_whole_bytes, writes_whole};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::events_in_order;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::built_of::lemma_events_in_order_lines;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records_upload_staged::{
    copy_made, lemma_copy_made, lemma_whole_ends,
};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::upload_item::lemma_restore_upload_states_no_fact;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::uploads_sent::lemma_upload_sent;
#[cfg(verus_keep_ghost)]
use super::{
    Reader, chain_before, copy_ref, entry_of_record, lemma_between_is_own, lemma_copy_before,
    lemma_item_on_gpu, lemma_own_leaves, lemma_own_rests, lemma_path_ordered, lemma_reader_item,
    lemma_same_gpu_row, lemma_upload_is_one, path_read, reads_log,
};
#[cfg(verus_keep_ghost)]
use super::super::*;
use vstd::prelude::*;

verus! {

/// What the run has of record `q`, without how its units follow each other (`invocation_shape_ok`):
/// what a proof reads that asks for the record's arguments.
pub(super) proof fn lemma_args_are<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r) && 0 <= q < p.lists.0.len(),
    ensures
        q < r.invocations.len() && r.invocations[q].plan < d.plans.len() && args_ok(
            d,
            r.invocations[q].plan,
            r.invocations[q].args,
        ),
        p.lists.2[q].plan == r.invocations[q].plan && p.lists.0[q].k == q,
{
    lemma_record_args(p, d, r, q);
}

/// **The copy that a chain's item makes, and that its entry staged it on the steps' queue.** `w`:
/// the item of record `k` and its entry on GPU `g` (`lemma_chain_logged`). `cp`: the code, the
/// slot, the place on the GPU and the slot's bytes.
pub(super) proof fn lemma_chain_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
    kw: (int, (int, int)),
    c: StagedCopy,
) -> (cp: (Seq<u8>, DevRange, DevRange, Seq<u8>))
    requires
        path_read(p, d, r) && !is_host(d.devices, g) && 0 <= kw.0 < p.lists.0.len() && part_copy(
            p.opened.1.raw,
            r.invocations[kw.0].plan as int,
            c,
        ),
        ({
            let (x, (i, n)) = (p.lists.0[kw.0], kw.1);
            &&& 0 <= i < x.placed.len() && i < x.ws.len() && x.ws[i].unit == c.upload
                && x.ws[i].local == 0 && owner_id(p.sides, x.ws[i].owner) == g && from_host(
                x.ws[i].work,
            ) && x.placed[i] == (x.ws[i].owner, n as nat)
            &&& r.logs.contains_key(g) && 0 <= n < r.logs[g].len() && entry_has(
                r.logs[g][n],
                EventRef { step: kw.0 as nat, unit: c.upload as nat, local: 0 },
            )
        }),
    ensures
        ({
            let s = r.logs[g][kw.1.1];
            &&& s is Op && s->Op_staged == Some(staged_mem(cp.2, cp.3)) && !off_step_stream(s)
            &&& s->Op_at == (EventRef { step: kw.0 as nat, unit: c.upload as nat, local: 0 })
        }),
        upload_of(p.lists, (kw.0, kw.1.0), cp) && cp.1.len() == cp.2.len() && cp.3.len()
            == cp.2.len(),
{
    let (k, (i, n)) = kw;
    let (qi, x, ent, q) = ((k, i), p.lists.0[k], r.logs[g][n], r.invocations[k].plan as int);
    let w = x.ws[i];
    let e = EventRef { step: k as nat, unit: c.upload as nat, local: 0 };
    // The entry is the item's own: a replay holds only launches, and the item is not a launch.
    lemma_item_parts(p.sides, k as nat, w);
    let q2 = lemma_logged_item(p, d, r, (g, n), e);
    assert(from_host(p.lists.0[q2.0].ws[q2.1].work)) by {
        lemma_item_event(p, d, r, qi);
        lemma_item_event(p, d, r, q2);
    }
    lemma_own_staged(p, g, q2, ent);
    lemma_one_item(p, d, r, qi, q2);
    assert(ent is Op && own_entry(p, g, qi, ent) && ent->Op_at == e) by {
        reveal(entry_has);
    }
    // The plan of a chain has a unit that fills a slot, so the copy is not out of a host cache
    // slot.
    if w.work is RestoreCopy {
        lemma_sent_back_is_restore_upload(p, d, r, qi);
        lemma_restore_upload_states_no_fact(p, d, r, qi);
        assert(fill_states(p.opened.1.raw, q, c.fill as int, c.slot, c.inbox, (c.len as int / 4)))
            by {
            reveal(part_copy);
            reveal(staged_copy);
        }
        crate::execution_state::proved::serving_names::lemma_fill_says(
            p.opened.1.raw,
            q,
            c.fill as int,
            c.slot,
            c.inbox,
            (c.len as int / 4),
        );
    }
    lemma_own_staged(p, g, qi, ent);
    let (dst, fill) = (w.work->Upload_dst, w.work->Upload_fill as int);
    let cp = (B::copy_code(), x.ws[fill].work->Host_dst, dst, x.left.get(fill));
    assert(upload_of(p.lists, qi, cp)) by {
        reveal(upload_of);
    }
    assert(cp.1.len() == cp.2.len()) by {
        lemma_item_event(p, d, r, qi);
    }
    cp
}

/// **The part of the block that chain `c` brings arrives at the chain's GPU buffer by the
/// chain's copy, and stays there up to the reader's entry.** The copy's entry sends the part as
/// one whole patch (`lemma_upload_sent`), and every later entry is of the reader's record, whose
/// plan writes the buffer only by that copy (`lemma_own_rests`). The reader's own entry leaves the
/// buffer too. `part` of `block` is what the record's host units were given at the chain's inbox,
/// one of the parts `parts`.
pub(in crate::execution_state) proof fn lemma_part_channel<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    c: StagedCopy,
    part: (Seq<InboxPart>, InboxPart, Seq<u8>),
) -> (ps: Seq<Patch>)
    requires
        reads_log(p, d, r, u) && chain_before(p, r, u, c),
        part_opened(p.opened.1.raw, r.invocations[r.trace.ops[u.i].step as int].plan as int, part.1)
            && part.1.buffer == c.inbox && part.0.contains(part.1),
        inbox_given(
            p.lists.0[r.trace.ops[u.i].step as int].frame,
            p.lists.0[r.trace.ops[u.i].step as int].ws,
            part.0,
            part.2,
        ),
    ensures
        ({
            let (args, dev) = (
                r.invocations[r.trace.ops[u.i].step as int].args,
                BufferId(c.dst.0 as nat),
            );
            let g = StagedRegion { gpu: u.g, at: args.base[dev], len: c.len as nat };
            &&& args.base.contains_key(dev) && part.1.start <= part.1.end <= part.2.len()
                && part_len(part.1) == c.len
            &&& channel(d, r, g, u.m, ps) && content(ps, g.len) == Some(
                part.2.subrange(part.1.start as int, part.1.end as int),
            )
            &&& forall|t: int|
                0 <= t < g.len ==> leaves(d, r, r.logs[u.g][u.m], #[trigger] addr_plus(g.at, t))
        }),
{
    let k = r.trace.ops[u.i].step as int;
    let (raw, st) = (p.opened.1.raw, r.invocations[k]);
    let (q, dev) = (st.plan as int, BufferId(c.dst.0 as nat));
    let w = lemma_chain_logged(p, d, r, u, c);
    let cp = lemma_chain_item(p, d, r, u.g, (k, w), c);
    assert(copy_made(raw, (q, c.upload as int), st.args, (cp.1, cp.2))) by {
        lemma_copy_made(p, d, r, (k, w.0), cp);
    }
    lemma_whole_ends(raw, (q, c.upload as int), c, st.args, (cp.1, cp.2));
    assert(args_ok(d, q as nat, st.args) && 0 <= q < raw.plans@.len() && raw.den() == d) by {
        lemma_args_are(p, d, r, k);
        reveal(DeploymentData::den);
    }
    lemma_part_sized(raw, q, st.args, part.1, c);
    let base = st.args.base[dev];
    assert(base.device == u.g) by {
        lemma_chain_device(raw, d, q, st.args, c);
        lemma_upload_lands(p, d, r, (k, w.0), cp, u.g);
    }
    let pt = lemma_upload_sent(p, r, (k, w.0), cp, c, part, (u.g, w.1));
    assert(addr_plus(base, 0) == base);
    let g = StagedRegion { gpu: u.g, at: base, len: c.len as nat };
    lemma_start(d, r, g, w.1);
    lemma_send(d, r, g, w.1, Seq::empty(), pt);
    let ps = Seq::empty().push(pt);
    assert(content(ps, g.len) == Some(pt.bytes)) by {
        assert(ps.last() == pt);
    }
    assert(only_upload_writes(d, q as nat, c.upload as int, 0, dev) && buffer_bytes(
        st.args,
        d.plans[q].frame,
        dev,
    ) == byte_range(base, c.len as nat)) by {
        reveal(DeploymentData::den);
        reveal(part_copy);
        reveal(staged_copy);
        lemma_const_bytes(raw, q as nat, st.args, c.dst.0, c.len as int);
    }
    lemma_reader_item(p, d, r, (u.g, u.m), op_ref(r.trace.ops[u.i]));
    lemma_own_rests(p, d, r, (g, ps), k, (dev, (c.upload as int, 0)), (w.1 + 1, u.m));
    ps
}

/// **At a record's own events, the part that chain `c` of record `k` brings arrives at the
/// chain's GPU buffer by the chain's copy** (`part_arrives`). The record was sent whole, so the
/// copy has its entry on the GPU's log (`lemma_copy_placed`), which sends the part as one whole
/// patch (`lemma_upload_sent`). Where the record stands is right after that entry, and every other
/// entry of the record there leaves the buffer: of all the plan's events only the copy writes it.
/// `part` of `block` is what the record's host units were given at the chain's inbox, one of the
/// parts `parts`.
pub(in crate::execution_state) proof fn lemma_part_arrives<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
    c: StagedCopy,
    part: (Seq<InboxPart>, InboxPart, Seq<u8>),
) -> (mp: (int, Seq<Patch>))
    requires
        path_read(p, d, r) && copies_ask_none(p, d),
        0 < k < p.lists.0.len() && !is_update(p, r, k) && p.lists.0[k].placed.len()
            == p.lists.0[k].ws.len(),
        part_copy(p.opened.1.raw, r.invocations[k].plan as int, c),
        part_opened(p.opened.1.raw, r.invocations[k].plan as int, part.1) && part.1.buffer
            == c.inbox && part.0.contains(part.1),
        inbox_given(p.lists.0[k].frame, p.lists.0[k].ws, part.0, part.2),
    ensures
        part_arrives(d, r, (k, mp.0), (part.1, part.2), (c, mp.1)),
{
    reveal(part_arrives);
    let (raw, st) = (p.opened.1.raw, r.invocations[k]);
    let (q, dev) = (st.plan as int, BufferId(c.dst.0 as nat));
    assert(args_ok(d, q as nat, st.args) && 0 <= q < raw.plans@.len() && raw.den() == d) by {
        lemma_args_are(p, d, r, k);
        reveal(DeploymentData::den);
    }
    lemma_part_sized(raw, q, st.args, part.1, c);
    let base = st.args.base[dev];
    let gd = base.device;
    let by = EventRef { step: k as nat, unit: c.upload as nat, local: 0 };
    lemma_chain_device(raw, d, q, st.args, c);
    lemma_chain_event(p, d, r, gd, k, c);
    let w = lemma_copy_placed(p, d, r, gd, by);
    let cp = lemma_chain_item(p, d, r, gd, (k, w), c);
    assert(copy_made(raw, (q, c.upload as int), st.args, (cp.1, cp.2))) by {
        lemma_copy_made(p, d, r, (k, w.0), cp);
    }
    lemma_whole_ends(raw, (q, c.upload as int), c, st.args, (cp.1, cp.2));
    let pt = lemma_upload_sent(p, r, (k, w.0), cp, c, part, (gd, w.1));
    assert(addr_plus(base, 0) == base);
    let g = StagedRegion { gpu: gd, at: base, len: c.len as nat };
    lemma_start(d, r, g, w.1);
    lemma_send(d, r, g, w.1, Seq::empty(), pt);
    let ps = Seq::empty().push(pt);
    assert(content(ps, g.len) == Some(pt.bytes)) by {
        assert(ps.last() == pt);
    }
    assert(only_upload_writes(d, q as nat, c.upload as int, 0, dev) && buffer_bytes(
        st.args,
        d.plans[q].frame,
        dev,
    ) == byte_range(base, c.len as nat)) by {
        reveal(part_copy);
        reveal(staged_copy);
        lemma_const_bytes(raw, q as nat, st.args, c.dst.0, c.len as int);
    }
    lemma_path_ordered(p, d, r);
    let s = r.logs[gd][w.1];
    assert forall|f: EventRef| #[trigger] entry_has(s, f) implies f == by by {
        reveal(entry_has);
    }
    assert forall|t: int, f: EventRef, j: int|
        0 <= t < r.logs[gd].len() && t != w.1 && #[trigger] entry_has(r.logs[gd][t], f) && f.step
            == k && 0 <= j < g.len implies leaves(
        d,
        r,
        r.logs[gd][t],
        #[trigger] addr_plus(base, j),
    ) by {
        lemma_reader_item(p, d, r, (gd, t), f);
        assert forall|e2: EventRef| #[trigger] entry_has(r.logs[gd][t], e2) implies e2.step == k
            && !(e2.unit == c.upload && e2.local == 0) by {
            if e2.unit == c.upload && e2.local == 0 {
                assert(e2 == by);
                assert(logged(r.logs, gd, t, by) && logged(r.logs, gd, w.1, by));
                reveal(logs_ordered);
            }
        }
        assert(entry_of_record(r, (gd, t), k, (c.upload as int, 0)));
        assert(byte_range(base, c.len as nat).contains(addr_plus(base, j)));
        lemma_own_leaves(p, d, r, (gd, t), k, (dev, (c.upload as int, 0)), addr_plus(base, j));
    }
    assert(record_pos(r, gd, w.1 + 1, k as nat)) by {
        reveal(record_pos);
        assert forall|t: int, f: EventRef|
            0 <= t < w.1 + 1 && #[trigger] entry_has(r.logs[gd][t], f) implies f.step <= k by {
            if t < w.1 {
                assert(logged(r.logs, gd, t, f) && logged(r.logs, gd, w.1, by));
                reveal(logs_ordered);
            }
        }
        assert forall|t: int, f: EventRef|
            w.1 + 1 <= t < r.logs[gd].len() && #[trigger] entry_has(r.logs[gd][t], f) implies f.step
            >= k by {
            assert(logged(r.logs, gd, t, f) && logged(r.logs, gd, w.1, by));
            reveal(logs_ordered);
        }
    }
    (w.1 + 1, ps)
}

/// **The copy `by` of a record sent whole has its entry on GPU `g`'s log**, placed by the copy's
/// item. `w`: the item and the entry.
proof fn lemma_copy_placed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
    by: EventRef,
) -> (w: (int, int))
    requires
        path_read(p, d, r) && !is_host(d.devices, g),
        0 <= by.step < p.lists.0.len() && p.lists.0[by.step as int].placed.len()
            == p.lists.0[by.step as int].ws.len(),
        is_event(d, r, by) && is_upload(d, r, by) && parts(d, r, by).contains(g),
    ensures
        ({
            let x = p.lists.0[by.step as int];
            &&& 0 <= w.0 < x.placed.len() && w.0 < x.ws.len() && x.ws[w.0].unit == by.unit
                && x.ws[w.0].local == by.local && owner_id(p.sides, x.ws[w.0].owner) == g
            &&& x.placed[w.0] == (x.ws[w.0].owner, w.1 as nat) && from_host(x.ws[w.0].work)
        }),
        r.logs.contains_key(g) && 0 <= w.1 < r.logs[g].len() && entry_has(r.logs[g][w.1], by),
{
    let (q, s) = (by.step as int, p.sides);
    let rec = p.lists.0[q];
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_planned_cover(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2));
    lemma_exits_on_hosts::<B, K>(p.opened.0, p.opened.1, p.host.0);
    lemma_listed_steps(d, r, p.lists.2);
    lemma_whole_record_logged(p.host, p.sides, p.lists, exits_of(p.opened.0), d, r, (by, g));
    let n = choose|n: int| #[trigger] logged(r.logs, g, n, by);
    let j = lemma_gpu_row(p, d, r, g);
    let owner = LogOwner::Device(j);
    lemma_record_args(p, d, r, q);
    assert(launched_on(
        contract_of(d, r.invocations[q].plan, by.unit as int).events[by.local as int],
        s.devices()[j as int].view().device,
    ));
    assert(has_item(rec.ws, by.unit as int, by.local as int, owner)) by {
        reveal(built);
        assert(owner == LogOwner::Device((j as int) as usize));
    }
    let i0 = choose|i0: int|
        0 <= i0 < rec.ws.len() && (#[trigger] rec.ws[i0]).unit == by.unit && rec.ws[i0].local
            == by.local && rec.ws[i0].owner == owner;
    lemma_item_parts(s, q as nat, rec.ws[i0]);
    lemma_item_event(p, d, r, (q, i0));
    assert(by == occurrence(q as nat, rec.ws[i0]) && from_host(rec.ws[i0].work));
    lemma_listed_number(p.host, s, p.lists, d);
    lemma_listed_logged(p.host, s, p.lists, d);
    lemma_submission_logged(s, p.lists.0, q, i0);
    let n0 = rec.placed[i0].1 as int;
    assert(entry_has(r.logs[g][n0], by));
    (i0, n0)
}

/// A chain's GPU buffer lies on a listed device that is no host.
pub(super) proof fn lemma_chain_device(
    raw: DeploymentData,
    d: Deployment,
    q: int,
    args: Args,
    c: StagedCopy,
)
    requires
        raw.den() == d && part_copy(raw, q, c) && 0 <= q < raw.plans@.len() && args_ok(
            d,
            q as nat,
            args,
        ),
    ensures
        ({
            let x = args.base[BufferId(c.dst.0 as nat)].device;
            x.0 < d.devices.len() && !is_host(d.devices, x)
        }),
{
    lemma_part_off_host(raw, q, c);
    assert(const_len(raw.plans@[q].frame, c.dst.0 as int, c.len as int)) by {
        reveal(part_copy);
        reveal(staged_copy);
    }
    lemma_base_device(raw, q as nat, args, c.dst, c.len as int);
    let x = device_of(raw.plans@[q].frame, c.dst.0);
    assert(x < d.devices.len() && !is_host(d.devices, DeviceId(x as nat))) by {
        reveal(DeploymentData::den);
        assert(d.devices[x as int] == raw.devices@[x as int].den());
    }
}

/// An event has one item in a GPU's log, so two items of one record that are in that log for one
/// event are the same item.
pub(super) proof fn lemma_one_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    a: (int, int),
    b: (int, int),
)
    requires
        path_holds(p, d, r) && a.0 == b.0 && 0 <= a.0 < p.lists.0.len(),
        0 <= a.1 < p.lists.0[a.0].placed.len() && a.1 < p.lists.0[a.0].ws.len() && 0 <= b.1
            < p.lists.0[a.0].placed.len() && b.1 < p.lists.0[a.0].ws.len(),
        occurrence(a.0 as nat, p.lists.0[a.0].ws[a.1]) == occurrence(
            a.0 as nat,
            p.lists.0[a.0].ws[b.1],
        ),
        owner_id(p.sides, p.lists.0[a.0].ws[a.1].owner) == owner_id(
            p.sides,
            p.lists.0[a.0].ws[b.1].owner,
        ),
        !is_host(d.devices, owner_id(p.sides, p.lists.0[a.0].ws[a.1].owner)),
    ensures
        a.1 == b.1,
{
    let x = p.lists.0[a.0];
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_listed_entries(p.host, p.sides, p.lists, d);
    lemma_item_on_gpu(p, d, r, a);
    lemma_item_on_gpu(p, d, r, b);
    lemma_item_parts(p.sides, a.0 as nat, x.ws[b.1]);
    lemma_listed_logged(p.host, p.sides, p.lists, d);
    lemma_submission_logged(p.sides, p.lists.0, a.0, a.1);
    coral_runtime_runner::runner::record::built_of::lemma_owner_in_lines(p.sides, x.ws[b.1].owner);
    lemma_same_gpu_row(p, d, r, x.ws[a.1].owner, x.ws[b.1].owner->Device_0);
    assert(events_in_order(x.k, x.ws));
    lemma_events_in_order_lines(a.0 as nat, x.ws);
    if a.1 < b.1 {
        assert(ref_lt(occurrence(a.0 as nat, x.ws[a.1]), occurrence(a.0 as nat, x.ws[b.1])));
    } else if b.1 < a.1 {
        assert(ref_lt(occurrence(a.0 as nat, x.ws[b.1]), occurrence(a.0 as nat, x.ws[a.1])));
    }
}

/// An item that sends a kept slot back (`RestoreCopy`) is a copy out of a host cache slot.
pub(super) proof fn lemma_sent_back_is_restore_upload<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
)
    requires
        path_holds(p, d, r) && 0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].ws.len(),
        p.lists.0[qi.0].ws[qi.1].work is RestoreCopy,
    ensures
        ({
            let w = p.lists.0[qi.0].ws[qi.1];
            !coral_runtime_execution::session::rules::uploads_staged::no_kept_source(
                d,
                r.invocations[qi.0].plan,
                w.unit as int,
                w.local as int,
            )
        }),
{
    let w = p.lists.0[qi.0].ws[qi.1];
    crate::execution_state::proved::upload_item::lemma_item_matches_event(p, d, r, qi);
    lemma_record_args(p, d, r, qi.0);
    lemma_item_parts(p.sides, p.lists.0[qi.0].k, w);
    reveal(coral_runtime_execution::session::rules::uploads_staged::copy_matches_event);
}

/// If an event has one launch, on GPU `g`, each byte that it writes and that is on no host is on
/// `g`.
pub(super) proof fn lemma_one_launch_lands(
    d: Deployment,
    r: Run,
    e: EventRef,
    m: Mem,
    x: Addr,
    g: DeviceId,
)
    requires
        events_touch_own_devices(d) && copy_peers_host(d) && is_event(d, r, e) && args_ok(
            d,
            r.invocations[e.step as int].plan,
            r.invocations[e.step as int].args,
        ),
        event_of(d, r, e).launches.len() == 1 && event_of(d, r, e).launches[0].device == g
            && !is_host(d.devices, x.device),
        views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes).contains(
            x,
        ),
    ensures
        x.device == g,
{
    lemma_part_there(d, r, e, m, x);
}

/// The destination of an upload lies on the GPU of its item: the upload writes buffers of its one
/// launch, which is on that GPU, and the destination is on no host.
pub(super) proof fn lemma_upload_lands<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    g: DeviceId,
)
    requires
        path_read(p, d, r) && upload_of(p.lists, qi, c) && !is_host(d.devices, g) && 0 < c.2.len(),
        owner_id(p.sides, p.lists.0[qi.0].ws[qi.1].owner) == g,
        !is_host(d.devices, c.2.addr().device),
    ensures
        c.2.addr().device == g,
{
    let (w, st, x) = (p.lists.0[qi.0].ws[qi.1], r.invocations[qi.0], c.2.addr());
    let (e, m) = (occurrence(qi.0 as nat, w), arbitrary::<Mem>());
    assert(0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].ws.len()) by {
        reveal(upload_of);
    }
    lemma_item_parts(p.sides, qi.0 as nat, w);
    assert(is_event(d, r, e) && args_ok(d, st.plan, st.args)) by {
        lemma_record_args(p, d, r, qi.0);
        lemma_item_event(p, d, r, qi);
    }
    assert(event_of(d, r, e).launches.len() == 1 && event_of(d, r, e).launches[0].device == g) by {
        lemma_copy_made(p, d, r, qi, c);
    }
    assert(views_write_bytes(m, st.args, event_of(d, r, e).writes) == c.2.addrs()) by {
        lemma_item_event(p, d, r, qi);
        reveal(upload_of);
    }
    assert(c.2.addrs().contains(x));
    lemma_one_launch_lands(d, r, e, m, x, g);
}

/// The copy that a chain names is an event of the record, an upload, with a part on the GPU that
/// has the chain's buffer.
pub(super) proof fn lemma_chain_event<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
    k: int,
    c: StagedCopy,
)
    requires
        path_read(p, d, r) && 0 <= k < p.lists.0.len() && part_copy(
            p.opened.1.raw,
            r.invocations[k].plan as int,
            c,
        ),
        r.invocations[k].args.base[BufferId(c.dst.0 as nat)].device == g && !is_host(d.devices, g),
    ensures
        ({
            let by = EventRef { step: k as nat, unit: c.upload as nat, local: 0 };
            is_event(d, r, by) && is_upload(d, r, by) && parts(d, r, by).contains(g)
        }),
{
    let (raw, st, by) = (
        p.opened.1.raw,
        r.invocations[k],
        EventRef { step: k as nat, unit: c.upload as nat, local: 0 },
    );
    let (q, v) = (st.plan as int, c.upload as int);
    let kd = contract_at(raw, q, v);
    let (base, m0) = (st.args.base[BufferId(c.dst.0 as nat)], arbitrary::<Mem>());
    lemma_args_are(p, d, r, k);
    assert(raw.plans@.len() == d.plans.len() && d.plans[q].units.len()
        == raw.plans@[q].units@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert(writes_whole(kd, c.dst, c.len as int) && const_len(
        raw.plans@[q].frame,
        c.dst.0 as int,
        c.len as int,
    ) && 0 < c.len && 0usize == 0 && v < raw.plans@[q].units@.len()) by {
        reveal(part_copy);
        reveal(staged_copy);
        reveal(slot_whole);
    }
    assert(kd.events@.len() == 1 && contract_of(d, st.plan, v) == kd.den() && is_event(d, r, by)
        && is_upload(d, r, by)) by {
        reveal(part_copy);
        reveal(staged_copy);
        lemma_record_args(p, d, r, k);
        lemma_upload_is_one(raw, d, r, by);
    }
    assert(event_of(d, r, by) == kd.events@[0].den()) by {
        lemma_contract_den(kd);
        lemma_event_den(kd.events@[0]);
    }
    lemma_const_bytes(raw, q as nat, st.args, c.dst.0, c.len as int);
    lemma_whole_bytes(kd, c.dst, c.len as int, m0, st.args);
    assert(byte_range(base, c.len as nat).contains(base));
    lemma_part_there(d, r, by, m0, base);
}

/// **The copy of a chain is in the log before the reader**, and from its entry up to the reader the
/// log has only entries of the reader's record. `w`: the copy's item and its entry.
pub(super) proof fn lemma_chain_logged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    c: StagedCopy,
) -> (w: (int, int))
    requires
        reads_log(p, d, r, u) && chain_before(p, r, u, c),
    ensures
        ({
            let k = r.trace.ops[u.i].step as int;
            let x = p.lists.0[k];
            &&& 0 <= k < p.lists.0.len() && 0 <= w.0 < x.placed.len() && w.0 < x.ws.len()
                && x.ws[w.0].unit == c.upload && x.ws[w.0].local == 0
            &&& owner_id(p.sides, x.ws[w.0].owner) == u.g && from_host(x.ws[w.0].work)
                && x.placed[w.0] == (x.ws[w.0].owner, w.1 as nat)
            &&& r.logs.contains_key(u.g) && 0 <= w.1 < u.m && entry_has(
                r.logs[u.g][w.1],
                EventRef { step: k as nat, unit: c.upload as nat, local: 0 },
            )
            &&& forall|m: int|
                w.1 < m <= u.m ==> #[trigger] entry_of_record(r, (u.g, m), k, (c.upload as int, 0))
            &&& forall|m: int|
                w.1 <= m <= u.m ==> #[trigger] entry_of_record(r, (u.g, m), k, (-1, -1))
        }),
{
    let (e, by) = (op_ref(r.trace.ops[u.i]), copy_ref(r, u, c));
    let k = e.step as int;
    assert(k < p.lists.0.len()) by {
        let (a0, b0, c0) = lemma_reader_item(p, d, r, (u.g, u.m), e);
    }
    lemma_chain_event(p, d, r, u.g, k, c);
    let w = lemma_copy_before(p, d, r, (u.g, u.m), e, by);
    lemma_between_is_own(p, d, r, (u.g, u.m), e, (w.1, by));
    assert forall|m: int| w.1 <= m <= u.m implies #[trigger] entry_of_record(
        r,
        (u.g, m),
        k,
        (-1, -1),
    ) by {
        if m == w.1 {
            let (a1, b1, c1) = lemma_reader_item(p, d, r, (u.g, m), by);
        } else {
            assert(entry_of_record(r, (u.g, m), k, (c.upload as int, 0)));
        }
    }
    w
}

} // verus!
