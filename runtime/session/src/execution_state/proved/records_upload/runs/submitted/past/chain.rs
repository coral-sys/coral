//! A copy that a chain sends: its entries, its uploads and its launch, one after the other, and
//! that each is logged.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::block_stays::part_len;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::cache_slots::lemma_part_sized;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::{part_item, part_taken};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_fit::log_there::lemma_left_on_past;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::byte_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{
    UploadChain, chain_ok, fill_states, lemma_chain_off_host, part_opened, slot_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::whole_write::{
    lemma_whole_bytes, reads_whole, writes_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::events_in_order;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::built_of::lemma_events_in_order_lines;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_mem;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records_upload_staged::{
    copy_made, lemma_copy_made, lemma_whole_ends,
};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::slot_fills::FillAt;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::upload_item::lemma_restore_upload_states_no_fact;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::uploads_sent::{fill_alone, lemma_slot_has};
#[cfg(verus_keep_ghost)]
use super::{
    LoggedChainCopy, Reader, chain_before, chain_there, copy_ref, entry_of_record,
    lemma_between_is_own, lemma_copy_before, lemma_item_on_gpu, lemma_kept_between,
    lemma_own_leaves, lemma_reader_item, lemma_same_gpu_row, lemma_upload_is_one, path_read,
    reads_log,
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

/// The entry of a chain's copy is its item's own.
pub(super) proof fn lemma_chain_entry<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
    a: LoggedChainCopy,
)
    requires
        path_holds(p, d, r) && !is_host(d.devices, g) && chain_there(p, r, g, a),
    ensures
        r.logs[g][a.n] is Op && own_entry(p, g, (a.k, a.i), r.logs[g][a.n]),
        r.logs[g][a.n]->Op_at == (EventRef {
            step: a.k as nat,
            unit: a.c.by.0 as nat,
            local: a.c.by.1 as nat,
        }),
{
    let (qi, ent, w) = ((a.k, a.i), r.logs[g][a.n], p.lists.0[a.k].ws[a.i]);
    let e = EventRef { step: a.k as nat, unit: a.c.by.0 as nat, local: a.c.by.1 as nat };
    lemma_item_parts(p.sides, a.k as nat, w);
    let q2 = lemma_logged_item(p, d, r, (g, a.n), e);
    // A replay holds only launches, and the item is not a launch.
    assert(from_host(p.lists.0[q2.0].ws[q2.1].work)) by {
        lemma_item_event(p, d, r, qi);
        lemma_item_event(p, d, r, q2);
    }
    lemma_own_staged(p, g, q2, ent);
    lemma_one_item(p, d, r, qi, q2);
    reveal(entry_has);
}

/// The plan of a chain has a unit that fills a slot, so none of its copies is out of a host cache
/// slot.
pub(super) proof fn lemma_chain_uploads<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
    a: LoggedChainCopy,
)
    requires
        path_read(p, d, r) && chain_there(p, r, g, a),
    ensures
        p.lists.0[a.k].ws[a.i].work is Upload,
{
    let (qi, w, c, q) = ((a.k, a.i), p.lists.0[a.k].ws[a.i], a.c, r.invocations[a.k].plan as int);
    if w.work is RestoreCopy {
        lemma_sent_back_is_restore_upload(p, d, r, qi);
        lemma_restore_upload_states_no_fact(p, d, r, qi);
        assert(fill_states(p.opened.1.raw, q, c.from as int, c.slot, c.inbox, c.fill as int)) by {
            reveal(chain_ok);
        }
        crate::execution_state::proved::serving_names::lemma_fill_says(
            p.opened.1.raw,
            q,
            c.from as int,
            c.slot,
            c.inbox,
            c.fill as int,
        );
    }
}

/// **The copy that a chain's item makes, and that its entry staged it.** `cp`: the code, the slot,
/// the place on the GPU and the slot's bytes.
pub(super) proof fn lemma_chain_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
    a: LoggedChainCopy,
) -> (cp: (Seq<u8>, DevRange, DevRange, Seq<u8>))
    requires
        path_read(p, d, r) && !is_host(d.devices, g) && chain_there(p, r, g, a),
    ensures
        ({
            let s = r.logs[g][a.n];
            &&& s is Op && s->Op_staged == Some(staged_mem(cp.2, cp.3)) && !off_step_stream(s)
            &&& s->Op_at == (EventRef {
                step: a.k as nat,
                unit: a.c.by.0 as nat,
                local: a.c.by.1 as nat,
            })
        }),
        upload_of(p.lists, (a.k, a.i), cp) && cp.1.len() == cp.2.len() && cp.3.len() == cp.2.len(),
{
    let (qi, x) = ((a.k, a.i), p.lists.0[a.k]);
    let w = x.ws[a.i];
    lemma_chain_entry(p, d, r, g, a);
    lemma_chain_uploads(p, d, r, g, a);
    lemma_own_staged(p, g, qi, r.logs[g][a.n]);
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

/// The two ends of a chain's copy are the chain's slot and its GPU buffer.
pub(super) proof fn lemma_chain_ends<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    a: LoggedChainCopy,
    cp: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        path_read(p, d, r) && upload_of(p.lists, (a.k, a.i), cp) && cp.1.len() == cp.2.len(),
        0 <= a.k < p.lists.0.len() && p.lists.0[a.k].ws[a.i].unit == a.c.by.0 && chain_ok(
            p.opened.1.raw,
            r.invocations[a.k].plan as int,
            a.c,
        ),
    ensures
        ({
            let (args, c) = (r.invocations[a.k].args, a.c);
            &&& args.base.contains_key(BufferId(c.slot.0 as nat)) && args.base.contains_key(
                BufferId(c.dev.0 as nat),
            ) && 0 < c.len
            &&& cp.1.addr() == args.base[BufferId(c.slot.0 as nat)] && cp.2.addr()
                == args.base[BufferId(c.dev.0 as nat)] && cp.1.len() == c.len
        }),
{
    let (raw, st, c) = (p.opened.1.raw, r.invocations[a.k], a.c);
    let (q, v) = (st.plan as int, c.by.0 as int);
    assert(args_ok(raw.den(), q as nat, st.args) && 0 <= q < raw.plans@.len()) by {
        lemma_args_are(p, d, r, a.k);
        reveal(DeploymentData::den);
    }
    assert(copy_made(raw, (q, v), st.args, (cp.1, cp.2))) by {
        lemma_copy_made(p, d, r, (a.k, a.i), cp);
    }
    assert(const_len(raw.plans@[q].frame, c.dev.0 as int, c.len as int) && const_len(
        raw.plans@[q].frame,
        c.slot.0 as int,
        c.len as int,
    ) && 0 < c.len) by {
        reveal(chain_ok);
        reveal(slot_whole);
    }
    assert(writes_whole(contract_at(raw, q, v), c.dev, c.len as int) && reads_whole(
        contract_at(raw, q, v),
        c.slot,
        c.len as int,
    )) by {
        reveal(chain_ok);
    }
    lemma_const_bytes(raw, q as nat, st.args, c.dev.0, c.len as int);
    lemma_const_bytes(raw, q as nat, st.args, c.slot.0, c.len as int);
    lemma_whole_ends(raw, (q, v), c, st.args, (cp.1, cp.2));
}

/// **The entry of a chain's copy staged the block's part at the first bytes of the GPU's buffer.**
pub(super) proof fn lemma_chain_staged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
    a: LoggedChainCopy,
    block: Seq<u8>,
)
    requires
        path_read(p, d, r) && !is_host(d.devices, g) && chain_there(p, r, g, a),
        part_taken(p.lists.0[a.k].frame, p.lists.0[a.k].ws, a.part, block),
    ensures
        ({
            let (s, args, dev) = (
                r.logs[g][a.n],
                r.invocations[a.k].args,
                BufferId(a.c.dev.0 as nat),
            );
            &&& s is Op && s->Op_staged is Some && !off_step_stream(s) && s->Op_at == (EventRef {
                step: a.k as nat,
                unit: a.c.by.0 as nat,
                local: a.c.by.1 as nat,
            })
            &&& args.base.contains_key(dev) && args.base[dev].device == g && a.part.start
                <= a.part.end <= block.len() && part_len(a.part) == a.c.len
            &&& forall|t: int|
                0 <= t < a.c.len ==> byte_in(
                    s->Op_staged->Some_0,
                    #[trigger] addr_plus(args.base[dev], t),
                    block[a.part.start + t],
                )
        }),
{
    let (raw, st, c, qi) = (p.opened.1.raw, r.invocations[a.k], a.c, (a.k, a.i));
    let (q, ent, base) = (st.plan as int, r.logs[g][a.n], st.args.base[BufferId(c.dev.0 as nat)]);
    let cp = lemma_chain_item(p, d, r, g, a);
    lemma_chain_ends(p, d, r, a, cp);
    assert(args_ok(d, q as nat, st.args) && 0 <= q < raw.plans@.len()) by {
        lemma_args_are(p, d, r, a.k);
        reveal(DeploymentData::den);
    }
    // The bytes are the part's.
    let f = FillAt {
        d: raw,
        at: (q, c.from as int),
        slot: c.slot,
        inbox: c.inbox,
        n: c.len as int,
        args: st.args,
    };
    assert(fill_alone(f)) by {
        reveal(chain_ok);
        reveal(fill_alone);
        assert(f.n / 4 == c.fill);
    }
    lemma_part_sized(raw, q, st.args, a.part, c);
    assert(a.part.start <= a.part.end <= block.len()) by {
        reveal(part_taken);
        reveal(part_item);
    }
    lemma_slot_has(p, d, r, qi, cp, f, (a.part, block));
    assert(base.device == g) by {
        lemma_chain_device(raw, d, q, st.args, c);
        lemma_upload_lands(p, d, r, qi, cp, g);
    }
    assert forall|t: int| 0 <= t < c.len implies byte_in(
        ent->Op_staged->Some_0,
        #[trigger] addr_plus(base, t),
        block[a.part.start + t],
    ) by {
        assert(cp.2.addrs().contains(addr_plus(base, t)));
        assert(cp.3[t] == block[a.part.start + t]);
    }
}

/// A chain's GPU buffer lies on a listed device that is no host.
pub(super) proof fn lemma_chain_device(
    raw: DeploymentData,
    d: Deployment,
    q: int,
    args: Args,
    c: UploadChain,
)
    requires
        raw.den() == d && chain_ok(raw, q, c) && 0 <= q < raw.plans@.len() && args_ok(
            d,
            q as nat,
            args,
        ),
    ensures
        ({
            let x = args.base[BufferId(c.dev.0 as nat)].device;
            x.0 < d.devices.len() && !is_host(d.devices, x)
        }),
{
    lemma_chain_off_host(raw, q, c);
    assert(const_len(raw.plans@[q].frame, c.dev.0 as int, c.len as int)) by {
        reveal(chain_ok);
    }
    lemma_base_device(raw, q as nat, args, c.dev, c.len as int);
    let x = device_of(raw.plans@[q].frame, c.dev.0);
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

/// **A byte that the log had left at entry `n0` is there where the reader starts**, if two things
/// hold. Every entry from `n0` to the reader's is of the reader's record. And that record's plan
/// writes the buffer only by event `of.1`, which is in none of these entries.
pub(super) proof fn lemma_byte_to_reader<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    n0: int,
    of: (BufferId, (int, int)),
    x: Addr,
)
    requires
        reads_log(p, d, r, u) && 0 <= n0 <= u.m,
        ({
            let st = r.invocations[r.trace.ops[u.i].step as int];
            &&& only_upload_writes(d, st.plan, of.1.0, of.1.1, of.0) && buffer_bytes(
                st.args,
                d.plans[st.plan as int].frame,
                of.0,
            ).contains(x)
        }),
        forall|m: int|
            n0 <= m <= u.m ==> #[trigger] entry_of_record(
                r,
                (u.g, m),
                r.trace.ops[u.i].step as int,
                of.1,
            ),
        log_left(d, r, u.g, n0).bytes.contains_key(x),
    ensures
        past_mem(d, r, u.i).bytes.contains_key(x) && past_mem(d, r, u.i).bytes[x] == log_left(
            d,
            r,
            u.g,
            n0,
        ).bytes[x],
{
    let e = op_ref(r.trace.ops[u.i]);
    let k = e.step as int;
    let (a, b, c) = lemma_reader_item(p, d, r, (u.g, u.m), e);
    lemma_kept_between(p, d, r, (u.g, (n0, u.m)), k, of, x);
    assert(entry_of_record(r, (u.g, u.m), k, of.1));
    lemma_own_leaves(p, d, r, (u.g, u.m), k, of, x);
    lemma_left_on_past(d, r, u.ran, u.side, (u.i, u.n), (u.g, u.m), x);
}

/// The copy that a chain names is an event of the record, an upload, with a part on the GPU that
/// has the chain's buffer.
pub(super) proof fn lemma_chain_event<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
    k: int,
    c: UploadChain,
)
    requires
        path_read(p, d, r) && 0 <= k < p.lists.0.len() && chain_ok(
            p.opened.1.raw,
            r.invocations[k].plan as int,
            c,
        ),
        r.invocations[k].args.base[BufferId(c.dev.0 as nat)].device == g && !is_host(d.devices, g),
    ensures
        ({
            let by = EventRef { step: k as nat, unit: c.by.0 as nat, local: c.by.1 as nat };
            is_event(d, r, by) && is_upload(d, r, by) && parts(d, r, by).contains(g)
        }),
{
    let (raw, st, by) = (
        p.opened.1.raw,
        r.invocations[k],
        EventRef { step: k as nat, unit: c.by.0 as nat, local: c.by.1 as nat },
    );
    let (q, v) = (st.plan as int, c.by.0 as int);
    let kd = contract_at(raw, q, v);
    let (base, m0) = (st.args.base[BufferId(c.dev.0 as nat)], arbitrary::<Mem>());
    lemma_args_are(p, d, r, k);
    assert(raw.plans@.len() == d.plans.len() && d.plans[q].units.len()
        == raw.plans@[q].units@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert(writes_whole(kd, c.dev, c.len as int) && const_len(
        raw.plans@[q].frame,
        c.dev.0 as int,
        c.len as int,
    ) && 0 < c.len && c.by.1 == 0 && v < raw.plans@[q].units@.len()) by {
        reveal(chain_ok);
        reveal(slot_whole);
    }
    assert(kd.events@.len() == 1 && contract_of(d, st.plan, v) == kd.den() && is_event(d, r, by)
        && is_upload(d, r, by)) by {
        reveal(chain_ok);
        lemma_record_args(p, d, r, k);
        lemma_upload_is_one(raw, d, r, by);
    }
    assert(event_of(d, r, by) == kd.events@[0].den()) by {
        lemma_contract_den(kd);
        lemma_event_den(kd.events@[0]);
    }
    lemma_const_bytes(raw, q as nat, st.args, c.dev.0, c.len as int);
    lemma_whole_bytes(kd, c.dev, c.len as int, m0, st.args);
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
    c: UploadChain,
    part: InboxPart,
) -> (a: LoggedChainCopy)
    requires
        reads_log(p, d, r, u) && chain_before(p, r, u, c),
        part_opened(p.opened.1.raw, r.invocations[r.trace.ops[u.i].step as int].plan as int, part)
            && part.buffer == c.inbox,
    ensures
        a.k == r.trace.ops[u.i].step && a.k < p.lists.0.len() && a.c == c && a.part == part
            && chain_there(p, r, u.g, a) && a.n < u.m,
        forall|m: int|
            a.n < m <= u.m ==> #[trigger] entry_of_record(
                r,
                (u.g, m),
                a.k,
                (c.by.0 as int, c.by.1 as int),
            ),
        forall|m: int| a.n <= m <= u.m ==> #[trigger] entry_of_record(r, (u.g, m), a.k, (-1, -1)),
{
    let (e, by) = (op_ref(r.trace.ops[u.i]), copy_ref(r, u, c));
    let k = e.step as int;
    assert(k < p.lists.0.len()) by {
        let (a0, b0, c0) = lemma_reader_item(p, d, r, (u.g, u.m), e);
    }
    lemma_chain_event(p, d, r, u.g, k, c);
    let w = lemma_copy_before(p, d, r, (u.g, u.m), e, by);
    lemma_between_is_own(p, d, r, (u.g, u.m), e, (w.1, by));
    let a = LoggedChainCopy { k, i: w.0, n: w.1, c, part };
    assert forall|m: int| a.n <= m <= u.m implies #[trigger] entry_of_record(
        r,
        (u.g, m),
        a.k,
        (-1, -1),
    ) by {
        if m == a.n {
            let (a1, b1, c1) = lemma_reader_item(p, d, r, (u.g, m), by);
        } else {
            assert(entry_of_record(r, (u.g, m), a.k, (c.by.0 as int, c.by.1 as int)));
        }
    }
    a
}

} // verus!
