//! **A record's block stays as it was sent.** What the block is is known before anything runs
//! (`CheckedBlock`), together with what its words say. This file says which memories have it, for
//! the finished records of a run.
//!
//! `lemma_block_stays`: the host block holds the bytes in every memory of every record. The fill
//! finished, so its source held the bytes it was given when the fill started. No op stores into a
//! source, so the bytes were there all along. The block is the source of what a record's upload
//! sends; its arrival at a device is the copy's channel (`cache_slots::parts_arrive`).
//!
//! One fact of the session is named, and it speaks of one log entry: `block_given` (each part of
//! the block was given to a host unit of the record, with the range of the part's own buffer as its
//! source).
//!
//! **Nothing that helps to prove `unfinished_physical` may use this file.** The lemmas about a run
//! assume it, and that no op stores into a source (`sources_named_ok`) rests on every op staying
//! within its contract's bytes.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::staged_facts::byte_in,
    coral_runtime_table_checks::staged_facts::record_check::{block_in, part_in_memory},
    coral_runtime_plugin::plugin::host::{host_works_did, sources_named_ok},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::*,
    coral_spec::execution::run::written::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    holds_at, HostWorkEntry, host_entries_own, host_work_did, source_byte, sources_apart,
};
#[cfg(verus_keep_ghost)]
use {
    coral_theorems::execution::run::unfinished_run::*,
    coral_theorems::execution::run::written::unstored::*,
    coral_theorems::execution::run::written::*, coral_theorems::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the session says
/// The number of bytes of part `p`.
// verus-lint: allow(no-new-open-spec): one difference, read with `parts_inside`
pub open spec fn part_len(p: InboxPart) -> int {
    p.end - p.start
}

/// The place of part `p`: the first bytes of its buffer.
// verus-lint: allow(no-new-open-spec): one range
pub open spec fn part_place(args: Args, p: InboxPart) -> ISet<Addr> {
    byte_range(args.base[BufferId(p.buffer.0 as nat)], part_len(p) as nat)
}

/// Entry `n` of the log of host `h` gave part `p` of the block to a unit of record `i`,
/// whose source is the part's place.
#[verifier::opaque]
pub open spec fn part_given(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    p: InboxPart,
    block: Seq<u8>,
    at: (DeviceId, int, EventRef),
) -> bool {
    let (h, n, e) = at;
    let args = r.invocations[i].args;
    &&& is_host(d.devices, h) && logged(r.logs, h, n, e) && ran.contains_key((h, n))
    &&& e.step == i && e.unit < r.invocations[i].units.len() && e.local
        < r.invocations[i].units[e.unit as int].events.len()
    &&& p.start <= p.end <= block.len()
    &&& args.base.contains_key(BufferId(p.buffer.0 as nat))
    &&& ran[(h, n)] matches HostWorkEntry::Unit { src, from, .. } && from == block.subrange(
        p.start as int,
        p.end as int,
    ) && src.len == part_len(p) && src.addr() == args.base[BufferId(p.buffer.0 as nat)]
}

/// **Named fact, from the submission.** Every part of record `i`'s block was given to a host unit
/// of the record.
#[verifier::opaque]
pub open spec fn block_given(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
) -> bool {
    forall|x: int|
        0 <= x < parts.len() ==> exists|at: (DeviceId, int, EventRef)| #[trigger]
            part_given(d, r, ran, i, #[trigger] parts[x], block, at)
}

// ---------------------------------------------------------------- The host block
/// If two memories agree on the part's place and the first holds the part, so does the second.
proof fn lemma_part_moves(m0: Mem, m1: Mem, args: Args, p: InboxPart, block: Seq<u8>)
    requires
        part_in_memory(m0, args, p, block),
        agree_on(m0, m1, part_place(args, p)),
        p.start <= p.end <= block.len(),
    ensures
        part_in_memory(m1, args, p, block),
{
    reveal(part_in_memory);
    let a = args.base[BufferId(p.buffer.0 as nat)];
    assert forall|k: int| p.start <= k < p.end implies byte_in(
        m1,
        addr_plus(a, k - p.start),
        #[trigger] block[k],
    ) by {
        assert(byte_in(m0, addr_plus(a, k - p.start), block[k]));
        assert(part_place(args, p).contains(addr_plus(a, k - p.start)));
    }
}

/// The source of a finished host unit held, when the unit started, the bytes that the unit was
/// given. `hn` is its log entry, `x` its op.
proof fn lemma_unit_was_given(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    hn: (DeviceId, int),
    x: int,
)
    requires
        submission_prefix_rules(d, r),
        host_works_did(d, r, ran),
        is_host(d.devices, hn.0),
        ran.contains_key(hn),
        ran[hn] is Unit,
        0 <= x < r.trace.ops.len(),
        logged(r.logs, hn.0, hn.1, op_ref(r.trace.ops[x])),
        finished(r.trace.ops[x]),
    ensures
        holds_at(r.trace.ops[x].event.m0, ran[hn]->Unit_src, ran[hn]->Unit_from),
{
    assert(host_work_did(ran[hn], r.trace.ops[x], true)) by {
        reveal(host_works_did);
        assert(ran.contains_key((hn.0, hn.1)));
    }
    reveal(host_work_did);
}

/// No op of the trace stores into the source of a unit that was given as many bytes as its source
/// has.
proof fn lemma_source_unstored(
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    hn: (DeviceId, int),
)
    requires
        sources_named_ok(r, ran),
        ran.contains_key(hn),
        ran[hn] matches HostWorkEntry::Unit { src, from, .. } && from.len() == src.len,
    ensures
        unstored(r.trace, ran[hn]->Unit_src.addrs()),
{
    reveal(unstored);
    reveal(sources_named_ok);
    let s = ran[hn]->Unit_src.addrs();
    assert forall|y: int, a: Addr| 0 <= y < r.trace.ops.len() && #[trigger] s.contains(a) implies !(
    #[trigger] r.trace.ops[y]).event.stores.contains(a) by {
        assert(source_byte(ran[hn], a) is Some);
    }
}

/// If a range at the part's place holds the part's bytes, the memory holds the part.
// verus-lint: allow(bytes): what `holds_at` says of the unit's source
proof fn lemma_range_part(
    m: Mem,
    args: Args,
    src: MemRange,
    from: Seq<u8>,
    p: InboxPart,
    block: Seq<u8>,
)
    requires
        holds_at(m, src, from),
        p.start <= p.end <= block.len(),
        from == block.subrange(p.start as int, p.end as int),
        args.base.contains_key(BufferId(p.buffer.0 as nat)),
        src.addr() == args.base[BufferId(p.buffer.0 as nat)],
    ensures
        part_in_memory(m, args, p, block),
{
    reveal(part_in_memory);
    reveal(holds_at);
    let a = args.base[BufferId(p.buffer.0 as nat)];
    assert forall|j: int| p.start <= j < p.end implies byte_in(
        m,
        addr_plus(a, j - p.start),
        #[trigger] block[j],
    ) by {
        assert(from[j - p.start] == block[j]);
        assert(addr_plus(a, j - p.start) == Addr {
            device: src.device(),
            offset: src.base() + (j - p.start),
        });
        assert(m.bytes[Addr { device: src.device(), offset: src.base() + (j - p.start) }] == from[j
            - p.start]);
    }
}

/// Finds the op of event `e` of a finished record. Also gives the two run-level facts that the next
/// lemma reads.
proof fn lemma_fill_op(d: Deployment, r: Run, k: nat, e: EventRef) -> (x: int)
    requires
        unfinished_physical(d, r, k),
        e.step <= k,
        e.unit < r.invocations[e.step as int].units.len(),
        e.local < r.invocations[e.step as int].units[e.unit as int].events.len(),
    ensures
        0 <= x < r.trace.ops.len(),
        op_ref(r.trace.ops[x]) == e,
        finished(r.trace.ops[x]),
        submission_prefix_rules(d, r),
        contracts_apart(d, r),
        device_trace_wf(r.trace),
{
    lemma_unfinished(d, r, k);
    lemma_event_op_of(d, r, k, e)
}

/// The fill of part `p` started from a memory that held it, and no op stores into its place, so the
/// trace's first memory holds it. `c`: the record, the part and the block.
proof fn lemma_part_first(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
    c: (int, InboxPart, Seq<u8>),
    at: (DeviceId, int, EventRef),
)
    requires
        unfinished_physical(d, r, k),
        0 <= c.0 <= k,
        host_works_did(d, r, ran),
        sources_named_ok(r, ran),
        sources_apart(ran),
        host_entries_own(d, r),
        part_given(d, r, ran, c.0, c.1, c.2, at),
    ensures
        unstored(r.trace, part_place(r.invocations[c.0].args, c.1)),
        part_in_memory(r.trace.mem0, r.invocations[c.0].args, c.1, c.2),
        c.1.start <= c.1.end <= c.2.len(),
{
    let (h, n, e) = at;
    let (p, block, args) = (c.1, c.2, r.invocations[c.0].args);
    let w = ran[(h, n)];
    assert(e.step == c.0 && is_host(d.devices, h) && logged(r.logs, h, n, e) && ran.contains_key(
        (h, n),
    ) && w is Unit && e.unit < r.invocations[c.0].units.len() && e.local
        < r.invocations[c.0].units[e.unit as int].events.len()) by {
        reveal(part_given);
    }
    let x = lemma_fill_op(d, r, k, e);
    lemma_unit_was_given(d, r, ran, (h, n), x);
    assert(p.start <= p.end <= block.len() && w->Unit_from == block.subrange(
        p.start as int,
        p.end as int,
    ) && w->Unit_src.len == part_len(p) && args.base.contains_key(BufferId(p.buffer.0 as nat))
        && w->Unit_src.addr() == args.base[BufferId(p.buffer.0 as nat)]) by {
        reveal(part_given);
    }
    let m = r.trace.ops[x].event.m0;
    assert(w->Unit_src.addrs() =~= part_place(args, p));
    lemma_source_unstored(r, ran, (h, n));
    lemma_device_trace_unstored(r.trace, part_place(args, p), x);
    lemma_range_part(m, args, w->Unit_src, w->Unit_from, p, block);
    lemma_part_moves(m, r.trace.mem0, args, p, block);
}

/// Finds the finished op of event `e` of a finished record.
pub proof fn lemma_event_op_of(d: Deployment, r: Run, k: nat, e: EventRef) -> (x: int)
    requires
        invocations_complete(d, r, k as int),
        e.step <= k,
        e.step < r.invocations.len(),
        e.unit < r.invocations[e.step as int].units.len(),
        e.local < r.invocations[e.step as int].units[e.unit as int].events.len(),
    ensures
        0 <= x < r.trace.ops.len(),
        op_ref(r.trace.ops[x]) == e,
        finished(r.trace.ops[x]),
{
    reveal(invocations_complete);
    assert(has_op(r, e.step as int, e.unit as int, e.local as int));
    reveal(has_op);
    let x = choose|x: int|
        0 <= x < r.trace.ops.len() && #[trigger] r.trace.ops[x].step == e.step
            && r.trace.ops[x].unit == e.unit && r.trace.ops[x].local == e.local;
    assert(r.trace.ops[x].step <= k);
    x
}

/// Occurrence `e` is an event of the run's records.
// verus-lint: allow(no-new-open-spec): three bounds
pub open spec fn in_records(r: Run, e: EventRef) -> bool {
    &&& e.step < r.invocations.len()
    &&& e.unit < r.invocations[e.step as int].units.len()
    &&& e.local < r.invocations[e.step as int].units[e.unit as int].events.len()
}

/// **The host block holds what the check read, in every memory of every record**: at the start and
/// the end of each event, under the arguments of the record it was sent for.
pub proof fn lemma_block_stays(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    bodies: BodyValues,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    at: (nat, int),
    sent: (Seq<InboxPart>, Seq<u8>),
)
    requires
        unfinished_physical(d, r, at.0),
        0 <= at.1 <= at.0,
        plans_run(d, l),
        r.invocations == written(d, l, r.trace, bodies),
        host_works_did(d, r, ran),
        sources_named_ok(r, ran),
        sources_apart(ran),
        host_entries_own(d, r),
        block_given(d, r, ran, at.1, sent.0, sent.1),
    ensures
        forall|e: EventRef| #[trigger]
            in_records(r, e) ==> {
                let ev = r.invocations[e.step as int].units[e.unit as int].events[e.local as int];
                block_in(ev.m0, r.invocations[at.1].args, sent.0, sent.1) && block_in(
                    ev.m1,
                    r.invocations[at.1].args,
                    sent.0,
                    sent.1,
                )
            },
{
    let ((k, i), (parts, block)) = (at, sent);
    lemma_unfinished(d, r, k);
    lemma_written_shape(d, l, r.trace, bodies);
    assert forall|e: EventRef| #[trigger] in_records(r, e) implies {
        let ev = r.invocations[e.step as int].units[e.unit as int].events[e.local as int];
        block_in(ev.m0, r.invocations[i].args, parts, block) && block_in(
            ev.m1,
            r.invocations[i].args,
            parts,
            block,
        )
    } by {
        let ev = r.invocations[e.step as int].units[e.unit as int].events[e.local as int];
        let args = r.invocations[i].args;
        assert forall|x: int| 0 <= x < parts.len() implies part_in_memory(
            ev.m0,
            args,
            #[trigger] parts[x],
            block,
        ) && part_in_memory(ev.m1, args, parts[x], block) by {
            reveal(block_given);
            let g = choose|g: (DeviceId, int, EventRef)| #[trigger]
                part_given(d, r, ran, i, parts[x], block, g);
            lemma_part_first(d, r, ran, k, (i, parts[x], block), g);
            lemma_written_unstored(d, l, r.trace, bodies, part_place(args, parts[x]), e);
            lemma_part_moves(r.trace.mem0, ev.m0, args, parts[x], block);
            lemma_part_moves(r.trace.mem0, ev.m1, args, parts[x], block);
        }
        reveal(block_in);
    }
}

/// `lemma_block_stays` at the record's own start and end.
pub proof fn lemma_block_at_ends(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    bodies: BodyValues,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    at: (nat, int),
    sent: (Seq<InboxPart>, Seq<u8>),
)
    requires
        unfinished_physical(d, r, at.0),
        0 <= at.1 <= at.0,
        plans_run(d, l),
        r.invocations == written(d, l, r.trace, bodies),
        host_works_did(d, r, ran),
        sources_named_ok(r, ran),
        sources_apart(ran),
        host_entries_own(d, r),
        block_given(d, r, ran, at.1, sent.0, sent.1),
    ensures
        block_in(invocation_entry(r.invocations[at.1]), r.invocations[at.1].args, sent.0, sent.1),
        block_in(invocation_exit(r.invocations[at.1]), r.invocations[at.1].args, sent.0, sent.1),
{
    lemma_block_stays(d, l, bodies, r, ran, at, sent);
    lemma_unfinished(d, r, at.0);
    lemma_written_shape(d, l, r.trace, bodies);
    let st = r.invocations[at.1];
    assert(invocation_shape_ok(d, st));
    let z = st.units.len() - 1;
    assert(event_chain_ok(st.units[0]) && event_chain_ok(st.units[z]));
    assert(in_records(r, EventRef { step: at.1 as nat, unit: 0, local: 0 }));
    assert(in_records(
        r,
        EventRef {
            step: at.1 as nat,
            unit: z as nat,
            local: (st.units[z].events.len() - 1) as nat,
        },
    ));
}

/// **The host's inbox holds the block throughout record `st`**: at its entry and exit, and before
/// and after each event.
#[verifier::opaque]
pub open spec fn block_all_along(
    st: PlanInvocation,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
) -> bool {
    &&& block_in(invocation_entry(st), st.args, parts, block) && block_in(
        invocation_exit(st),
        st.args,
        parts,
        block,
    )
    &&& forall|u: int, e: int|
        #![trigger st.units[u].events[e]]
        0 <= u < st.units.len() && 0 <= e < st.units[u].events.len() ==> block_in(
            st.units[u].events[e].m0,
            st.args,
            parts,
            block,
        ) && block_in(st.units[u].events[e].m1, st.args, parts, block)
}

// ---------------------------------------------------------------- A device's staged op
/// A finished op of a device did what a staged op does (`staged_ok`).
pub proof fn lemma_staged_op(d: Deployment, r: Run, x: int)
    requires
        staged_ops_ok(d, r),
        0 <= x < r.trace.ops.len(),
        !op_on_host(d, r.trace.ops[x]),
        finished(r.trace.ops[x]),
    ensures
        staged_ok(r.trace.ops[x]),
{
    reveal(staged_ops_ok);
    assert(r.trace.ops[x] == r.trace.ops[x]);
}

} // verus!
