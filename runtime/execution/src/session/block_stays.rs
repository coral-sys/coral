//! **A record's block stays as it was sent.** What the block is is known before anything runs
//! (`CheckedBlock`), together with what holds in every memory that has the block's bytes. This file
//! says which memories have them, for the finished records of a run.
//!
//! `lemma_block_stays`: the host block holds the bytes in every memory of every record. The fill
//! finished, so its source held the bytes it was given when the fill started. No op stores into a
//! source, so the bytes were there all along.
//!
//! `lemma_copy_stays`: a device's copy holds the same bytes at every event after its upload, up to
//! the record's end. The upload stored them, and no other event of the plan writes that buffer.
//! Nothing is claimed of a unit before the upload: with two devices, one device's units may come
//! before the other's upload. A binding that reads its words in the host block needs no upload, and
//! `lemma_block_stays` covers it at every unit.
//!
//! `lemma_copy_equal`: in one memory the two are `bytes_equal`, which
//! `cell_facts::lemma_cells_copied` requires.
//!
//! Two facts of the session are named, and each speaks of one log entry or one op: `block_given`
//! (each part of the block was given to a host unit of the record, with the range of the part's own
//! buffer as its source) and `part_sent` (the upload's staged bytes are those of that part).
//!
//! **Nothing that helps to prove `unfinished_physical` may use this file.** The lemmas about a run
//! assume it, and that no op stores into a source (`sources_named_ok`) rests on every op staying
//! within its contract's bytes.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::staged_facts::equal::{bytes_equal, same_byte},
    coral_runtime_table_checks::staged_facts::byte_in,
    coral_runtime_table_checks::staged_facts::record_check::{block_in, part_in_memory},
    coral_runtime_plugin::plugin::backend::DevRange,
    coral_runtime_plugin::plugin::host::{host_works_did, sources_named_ok},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::*,
    coral_spec::execution::run::staged_tables::only_upload_writes,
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
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
use coral_plan_ir::ids::BufferIx;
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

/// One part of a record's block, and the device buffer that it is uploaded to.
pub ghost struct SentPart {
    /// The record.
    pub record: int,
    /// The part.
    pub part: InboxPart,
    /// The block.
    pub block: Seq<u8>,
    /// The device's buffer.
    pub to: BufferIx,
}

/// **Named fact, from the staging slots.** Op `o` of the trace is the record's upload at `(u0,
/// j0)`, it is no host work, and the bytes staged for it are the part's, for the first bytes of the
/// device's buffer. It holds because the staged bytes are what the last fill of the slot left there
/// (the runner's log entry says so), and the fill leaves its source's bytes, which `block_given`
/// names.
#[verifier::opaque]
pub open spec fn part_sent(d: Deployment, r: Run, c: SentPart, at: (int, int, int)) -> bool {
    let (o, u0, j0) = at;
    let (i, p, block, to) = (c.record, c.part, c.block, c.to);
    let args = r.invocations[i].args;
    &&& 0 <= o < r.trace.ops.len()
    &&& r.trace.ops[o].step == i && r.trace.ops[o].unit == u0 && r.trace.ops[o].local == j0
    &&& 0 <= u0 < r.invocations[i].units.len() && 0 <= j0 < r.invocations[i].units[u0].events.len()
    &&& !op_on_host(d, r.trace.ops[o])
    &&& p.start <= p.end <= block.len()
    &&& args.base.contains_key(BufferId(to.0 as nat))
    &&& r.trace.ops[o].staged matches Some(s) && forall|j: int|
        0 <= j < part_len(p) ==> byte_in(
            s,
            #[trigger] addr_plus(args.base[BufferId(to.0 as nat)], j),
            block[p.start + j],
        )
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
/// trace's first memory holds it.
proof fn lemma_part_first(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
    c: SentPart,
    at: (DeviceId, int, EventRef),
)
    requires
        unfinished_physical(d, r, k),
        0 <= c.record <= k,
        host_works_did(d, r, ran),
        sources_named_ok(r, ran),
        sources_apart(ran),
        host_entries_own(d, r),
        part_given(d, r, ran, c.record, c.part, c.block, at),
    ensures
        unstored(r.trace, part_place(r.invocations[c.record].args, c.part)),
        part_in_memory(r.trace.mem0, r.invocations[c.record].args, c.part, c.block),
        c.part.start <= c.part.end <= c.block.len(),
{
    let (h, n, e) = at;
    let (p, block, args) = (c.part, c.block, r.invocations[c.record].args);
    let w = ran[(h, n)];
    assert(e.step == c.record && is_host(d.devices, h) && logged(r.logs, h, n, e)
        && ran.contains_key((h, n)) && w is Unit && e.unit < r.invocations[c.record].units.len()
        && e.local < r.invocations[c.record].units[e.unit as int].events.len()) by {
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
            lemma_part_first(
                d,
                r,
                ran,
                k,
                SentPart { record: i, part: parts[x], block, to: parts[x].buffer },
                g,
            );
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

// ---------------------------------------------------------------- A device's copy
/// Memory `m` holds part `p` of the block at the first bytes of buffer `to`.
// verus-lint: allow(no-new-open-spec): `part_in_memory`, for the part in another buffer
pub open spec fn copy_in(m: Mem, args: Args, p: InboxPart, to: BufferIx, block: Seq<u8>) -> bool {
    part_in_memory(m, args, InboxPart { buffer: to, start: p.start, end: p.end }, block)
}

/// The record's memory before event `j` of unit `u` (after its last event, the unit's end).
spec fn mem_before(st: PlanInvocation, u: int, j: int) -> Mem {
    if j < st.units[u].events.len() {
        st.units[u].events[j].m0
    } else {
        exit(st.units[u])
    }
}

/// What the induction along the record needs: its events met their contracts, and only the upload
/// writes the copy's place.
#[verifier::opaque]
spec fn copy_ctx(d: Deployment, st: PlanInvocation, c: InboxPart, up: (int, int)) -> bool {
    &&& invocation_physical(d, st)
    &&& only_upload_writes(d, st.plan, up.0, up.1, BufferId(c.buffer.0 as nat))
    &&& c.start <= c.end
    &&& part_place(st.args, c).subset_of(
        buffer_bytes(st.args, d.plans[st.plan as int].frame, BufferId(c.buffer.0 as nat)),
    )
}

/// The shape of the record, and that the copy's part is well formed.
proof fn lemma_ctx_shape(d: Deployment, st: PlanInvocation, c: InboxPart, up: (int, int))
    requires
        copy_ctx(d, st, c, up),
    ensures
        invocation_shape_ok(d, st),
        c.start <= c.end,
{
    reveal(copy_ctx);
    reveal(invocation_physical);
}

/// An event other than the upload stores nothing into the copy.
proof fn lemma_misses(
    d: Deployment,
    st: PlanInvocation,
    c: InboxPart,
    up: (int, int),
    u: int,
    j: int,
)
    requires
        copy_ctx(d, st, c, up),
        0 <= u < st.units.len(),
        0 <= j < st.units[u].events.len(),
        (u, j) != up,
    ensures
        agree_on(st.units[u].events[j].m0, st.units[u].events[j].m1, part_place(st.args, c)),
{
    reveal(copy_ctx);
    reveal(invocation_physical);
    let ev = st.units[u].events[j];
    let ce = contract_of(d, st.plan, u).events[j];
    let b = BufferId(c.buffer.0 as nat);
    assert(event_ok(ce, st.args, ev));
    assert(ints_hold(ce.int_pre, ev.m0, st.args));
    assert(event_chain_ok(st.units[u]));
    assert(plan_event(d, st.plan, u, j));
    assert(views_write_bytes(ev.m0, st.args, ce.writes).disjoint(
        buffer_bytes(st.args, d.plans[st.plan as int].frame, b),
    )) by {
        reveal(only_upload_writes);
    }
    assert forall|x: Addr| #[trigger] part_place(st.args, c).contains(x) implies (
    ev.m0.bytes.contains_key(x) <==> ev.m1.bytes.contains_key(x)) && (ev.m0.bytes.contains_key(x)
        ==> ev.m0.bytes[x] == ev.m1.bytes[x]) by {
        assert(!ev.stores.contains(x));
        assert(ev.stores.complement().contains(x));
    }
}

/// The copy is unchanged from event `at.1` to event `at.2` of unit `at.0`, after the upload.
proof fn lemma_walk_events(
    d: Deployment,
    st: PlanInvocation,
    c: InboxPart,
    up: (int, int),
    at: (int, int, int),
    block: Seq<u8>,
)
    requires
        copy_ctx(d, st, c, up),
        0 <= at.0 < st.units.len(),
        0 <= at.1 <= at.2 <= st.units[at.0].events.len(),
        at.0 == up.0 ==> up.1 < at.1,
        c.end <= block.len(),
        part_in_memory(mem_before(st, at.0, at.1), st.args, c, block),
    ensures
        part_in_memory(mem_before(st, at.0, at.2), st.args, c, block),
    decreases at.2 - at.1,
{
    let (u, j1, j2) = at;
    if j1 < j2 {
        lemma_ctx_shape(d, st, c, up);
        assert(event_chain_ok(st.units[u]));
        lemma_misses(d, st, c, up, u, j1);
        let ev = st.units[u].events[j1];
        lemma_part_moves(ev.m0, ev.m1, st.args, c, block);
        if j1 + 1 < st.units[u].events.len() {
            assert(st.units[u].events[j1].m1 == st.units[u].events[j1 + 1].m0);
        }
        lemma_walk_events(d, st, c, up, (u, j1 + 1, j2), block);
    }
}

/// The copy is unchanged from right after the upload to event `at.1` of unit `at.0`.
proof fn lemma_walk_units(
    d: Deployment,
    st: PlanInvocation,
    c: InboxPart,
    up: (int, int),
    at: (int, int),
    block: Seq<u8>,
)
    requires
        copy_ctx(d, st, c, up),
        0 <= up.0 <= at.0 < st.units.len(),
        0 <= up.1 < st.units[up.0].events.len(),
        0 <= at.1 <= st.units[at.0].events.len(),
        at.0 == up.0 ==> up.1 < at.1,
        c.end <= block.len(),
        part_in_memory(st.units[up.0].events[up.1].m1, st.args, c, block),
    ensures
        part_in_memory(mem_before(st, at.0, at.1), st.args, c, block),
    decreases at.0,
{
    let (u, j) = at;
    lemma_ctx_shape(d, st, c, up);
    assert(event_chain_ok(st.units[u]));
    if u == up.0 {
        if up.1 + 1 < st.units[u].events.len() {
            assert(st.units[u].events[up.1].m1 == st.units[u].events[up.1 + 1].m0);
        }
        lemma_walk_events(d, st, c, up, (u, up.1 + 1, j), block);
    } else {
        let v = u - 1;
        lemma_walk_units(d, st, c, up, (v, st.units[v].events.len() as int), block);
        assert(exit(st.units[v]) == entry(st.units[v + 1]));
        lemma_walk_events(d, st, c, up, (u, 0, j), block);
    }
}

/// Right after the upload, the copy holds the part.
proof fn lemma_upload_leaves(d: Deployment, r: Run, k: nat, c: SentPart, at: (int, int, int))
    requires
        unfinished_physical(d, r, k),
        0 <= c.record <= k,
        part_sent(d, r, c, at),
    ensures
        copy_in(
            r.invocations[c.record].units[at.1].events[at.2].m1,
            r.invocations[c.record].args,
            c.part,
            c.to,
            c.block,
        ),
{
    lemma_unfinished(d, r, k);
    reveal(part_sent);
    let (x, u0, j0) = at;
    let (i, p, block, to) = (c.record, c.part, c.block, c.to);
    let o = r.trace.ops[x];
    let y = lemma_event_op_of(d, r, k, op_ref(o));
    lemma_ops_name_events(d, r);
    assert(x == y);
    let e = r.invocations[i].units[u0].events[j0];
    assert(e.m1 == apply(e.m0, o.event)) by {
        reveal(invocations_replay_through);
    }
    assert(staged_ok(o)) by {
        lemma_staged_op(d, r, x);
    }
    lemma_staged_part(
        e.m0,
        o,
        r.invocations[i].args,
        InboxPart { buffer: to, start: p.start, end: p.end },
        block,
    );
}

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

/// A staged op's event ends with the staged part in place.
proof fn lemma_staged_part(m0: Mem, o: DeviceOp, args: Args, y: InboxPart, block: Seq<u8>)
    requires
        staged_ok(o),
        args.base.contains_key(BufferId(y.buffer.0 as nat)),
        o.staged matches Some(s) && forall|j: int|
            0 <= j < part_len(y) ==> byte_in(
                s,
                #[trigger] addr_plus(args.base[BufferId(y.buffer.0 as nat)], j),
                block[y.start + j],
            ),
    ensures
        part_in_memory(apply(m0, o.event), args, y, block),
{
    reveal(staged_ok);
    reveal(part_in_memory);
    let a = args.base[BufferId(y.buffer.0 as nat)];
    let s = o.staged->Some_0;
    assert forall|j: int| y.start <= j < y.end implies byte_in(
        apply(m0, o.event),
        addr_plus(a, j - y.start),
        #[trigger] block[j],
    ) by {
        assert(byte_in(s, addr_plus(a, j - y.start), block[y.start + (j - y.start)]));
        assert(s.bytes.contains_key(addr_plus(a, j - y.start)));
    }
}

/// **A device's copy holds what was sent, from its upload to the record's end**: at every later
/// event, and at the record's exit.
pub proof fn lemma_copy_stays(d: Deployment, r: Run, k: nat, c: SentPart, at: (int, int, int))
    requires
        unfinished_physical(d, r, k),
        0 <= c.record <= k,
        part_sent(d, r, c, at),
        only_upload_writes(d, r.invocations[c.record].plan, at.1, at.2, BufferId(c.to.0 as nat)),
        byte_range(
            r.invocations[c.record].args.base[BufferId(c.to.0 as nat)],
            part_len(c.part) as nat,
        ).subset_of(
            buffer_bytes(
                r.invocations[c.record].args,
                d.plans[r.invocations[c.record].plan as int].frame,
                BufferId(c.to.0 as nat),
            ),
        ),
    ensures
        forall|u: int, j: int|
            at.1 <= u < r.invocations[c.record].units.len() && 0 <= j
                < r.invocations[c.record].units[u].events.len() && (u == at.1 ==> at.2 < j)
                ==> copy_in(
                (#[trigger] r.invocations[c.record].units[u].events[j]).m0,
                r.invocations[c.record].args,
                c.part,
                c.to,
                c.block,
            ),
        copy_in(
            invocation_exit(r.invocations[c.record]),
            r.invocations[c.record].args,
            c.part,
            c.to,
            c.block,
        ),
{
    let (i, p, block, to) = (c.record, c.part, c.block, c.to);
    let st = r.invocations[i];
    let y = InboxPart { buffer: to, start: p.start, end: p.end };
    let up = (at.1, at.2);
    lemma_unfinished(d, r, k);
    lemma_finished_invocations(d, r, k);
    lemma_upload_leaves(d, r, k, c, at);
    assert(0 <= up.0 < st.units.len() && 0 <= up.1 < st.units[up.0].events.len() && y.start <= y.end
        <= block.len()) by {
        reveal(part_sent);
    }
    assert(copy_ctx(d, st, y, up)) by {
        reveal(copy_ctx);
        assert(invocation_physical(d, r.invocations[i]));
    }
    assert forall|u: int, j: int|
        at.1 <= u < st.units.len() && 0 <= j < st.units[u].events.len() && (u == at.1 ==> at.2
            < j) implies copy_in((#[trigger] st.units[u].events[j]).m0, st.args, p, to, block) by {
        lemma_walk_units(d, st, y, up, (u, j), block);
    }
    let z = st.units.len() - 1;
    lemma_walk_units(d, st, y, up, (z, st.units[z].events.len() as int), block);
}

/// **The host block and a device's copy are equal bytes** in a memory that holds both, as
/// `lemma_cells_copied` requires.
pub proof fn lemma_copy_equal(m: Mem, args: Args, p: InboxPart, to: BufferIx, block: Seq<u8>)
    requires
        part_in_memory(m, args, p, block),
        copy_in(m, args, p, to, block),
        p.start <= p.end <= block.len(),
    ensures
        bytes_equal(m, args, p.buffer.0, to.0, part_len(p)),
{
    reveal(part_in_memory);
    reveal(bytes_equal);
    assert forall|j: int| 0 <= j < part_len(p) implies #[trigger] same_byte(
        m,
        args,
        p.buffer.0,
        to.0,
        j,
    ) by {
        let v = block[p.start + j];
        assert(byte_in(
            m,
            addr_plus(args.base[BufferId(p.buffer.0 as nat)], (p.start + j) - p.start),
            v,
        ));
        assert(byte_in(m, addr_plus(args.base[BufferId(to.0 as nat)], (p.start + j) - p.start), v));
    }
}

} // verus!
