//! **At every event that states a cache fact, the device's slot table is the one that the record
//! check read** (`slots_checked`, which `cache_kept::lemma_row_kept` requires). Three facts are
//! combined here.
//!
//! Verified startup (`places_opened`): each fact of the plan that names the rows of a write is a
//! cache fact over a device block. One upload writes that block, before the fact's event, and the
//! tables lie at the same words of the block and of the inbox.
//!
//! The record check (`block_checked`): the block's own words, at the tables' columns, say the
//! batch's tables.
//!
//! **Named, for the caller to prove** (`parts_arrive`): the inbox's part arrives at each device
//! block by a channel, up to where the record stands on the block's GPU. `lemma_part_copied` lands
//! it at every event after the upload and at the record's end
//! (`at_point::lemma_record_region_after`), as the part in the device block's buffer; the
//! placement lemma reads the tables' words there.
#[cfg(verus_keep_ghost)]
use {
    super::block_stays::part_len,
    super::concurrent_copies::copies_off_staged,
    super::block_stays::in_records,
    super::host_meets::planned::logs_there::at_point::{
        before_point, lemma_record_region_after, mem_at_point,
    },
    coral_runtime_staged_copies::channel::{channel, content, Patch, StagedRegion},
    coral_runtime_staged_copies::log::last_stager::leaves,
    coral_runtime_staged_copies::log::record_pos::record_pos,
    coral_runtime_table_checks::staged_facts::byte_in,
    coral_spec::execution::run::host_static::copy_peers_host,
    super::cache_kept::{slots_at, slots_checked, slots_if},
    coral_runtime_table_checks::batch::Batch,
    coral_runtime_table_checks::staged_facts::apart_kv::{KvIds, kv_fact},
    coral_runtime_table_checks::staged_facts::cell_facts::{lemma_cells_copied, tables_in},
    coral_runtime_table_checks::staged_facts::written::{
        cells::cells_of, placed_words::cells_place,
    },
    coral_runtime_table_checks::staged_facts::record_cells::{
        CellTables, BatchPages, WindowAt, cells_at, cells_say,
    },
    coral_runtime_table_checks::staged_facts::record_check::{
        InboxPart, InvocationCheckInputs, InvocationPlaces, block_cells_say, block_checked,
        block_in, part_in_memory, parts_apart, parts_cover,
    },
    coral_runtime_table_checks::staged_facts::record_open::*,
    coral_plan_verifier::const_len::{const_len, lemma_const_bytes},
    coral_plan_verifier::staged_copy::{staged_copy, StagedCopy},
    coral_runtime_table_checks::staged_facts::table_of::{blocks_on, rows_apart, stores_on},
    coral_runtime_table_checks::staged_facts::table_words::{is_table, SpecTableShape},
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit, unit_in_range},
    coral_plan_ir::data::{
        AssertData, ContractData, DeploymentData, EventData, FrameData, PlanData,
    },
    coral_plan_dataflow::kept_cache_writes::names_slots,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use {coral_theorems::execution::run::unfinished_run::*, coral_theorems::execution::run::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **Named fact, from the log.** For every device block of record `n`'s plan that a chain of copies
/// links to an inbox, the inbox's part arrives at the block by a channel (`part_arrives`). The
/// run's copies are as the landing at the record's events asks.
#[verifier::opaque]
pub open spec fn parts_arrive(
    dx: DeploymentData,
    r: Run,
    n: int,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
) -> bool {
    &&& copy_peers_host(dx.den()) && copies_off_staged(dx.den(), r)
    &&& forall|c: StagedCopy, x: int|
        #![trigger part_copy(dx, r.invocations[n].plan as int, c), parts[x]]
        part_copy(dx, r.invocations[n].plan as int, c) && 0 <= x < parts.len() && parts[x].buffer
            == c.inbox ==> exists|m: int, ps: Seq<Patch>| #[trigger]
            part_arrives(dx.den(), r, (n, m), (parts[x], block), (c, ps))
}

/// **Part `pb.0` of block `pb.1` arrives at the device block of chain `cp.0` of record `nm.0`**:
/// the channel `cp.1` up to `nm.1`, where the record stands on the block's GPU, holds the part.
/// The entry before `nm.1` holds the chain's upload alone, and every other entry of the record
/// there leaves the block.
// verus-lint: allow(bytes): the block that the record was sent, compared whole
#[verifier::opaque]
pub open spec fn part_arrives(
    d: Deployment,
    r: Run,
    nm: (int, int),
    pb: (InboxPart, Seq<u8>),
    cp: (StagedCopy, Seq<Patch>),
) -> bool {
    let ((n, m), (p, block), (c, ps)) = (nm, pb, cp);
    let (args, id) = (r.invocations[n].args, BufferId(c.dst.0 as nat));
    let g = StagedRegion { gpu: args.base[id].device, at: args.base[id], len: c.len as nat };
    &&& args.base.contains_key(id) && p.start <= p.end <= block.len()
    &&& 0 < m && record_pos(r, g.gpu, m, n as nat)
    &&& forall|f: EventRef| #[trigger]
        entry_has(r.logs[g.gpu][m - 1], f) ==> f == EventRef {
            step: n as nat,
            unit: c.upload as nat,
            local: 0,
        }
    &&& forall|t: int, f: EventRef, j: int|
        0 <= t < r.logs[g.gpu].len() && t != m - 1 && #[trigger] entry_has(r.logs[g.gpu][t], f)
            && f.step == n && 0 <= j < g.len ==> leaves(
            d,
            r,
            r.logs[g.gpu][t],
            #[trigger] addr_plus(g.at, j),
        )
    &&& channel(d, r, g, m, ps) && content(ps, g.len) == Some(
        block.subrange(p.start as int, p.end as int),
    )
}

/// Every event of record `n` starts from a memory that holds the block at its parts
/// (`block_stays::lemma_block_stays`).
#[verifier::opaque]
pub open spec fn block_everywhere(r: Run, n: int, parts: Seq<InboxPart>, block: Seq<u8>) -> bool {
    forall|u: int, j: int|
        0 <= u < r.invocations[n].units.len() && 0 <= j < r.invocations[n].units[u].events.len()
            ==> block_in(
            (#[trigger] r.invocations[n].units[u].events[j]).m0,
            r.invocations[n].args,
            parts,
            block,
        )
}

/// The tables of `t` at their places on the device, in the block that the fact `ids` names.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn device_tables(t: CellTables, ids: KvIds) -> CellTables {
    let window = match (ids.first, t.window) {
        (Some(first), Some(x)) => Some(WindowAt { first, ..x }),
        _ => None,
    };
    CellTables { starts: ids.starts, lens: ids.lens, slots: ids.slots, window, ..t }
}

/// A fact of the deployment's plan is the one in the plan's data.
pub proof fn lemma_fact_den(dx: DeploymentData, q: int, at: (int, int, int))
    requires
        input_bounds_ok(dx),
        0 <= q < dx.den().plans.len(),
        0 <= at.0 < dx.den().plans[q].units.len(),
        0 <= at.1 < contract_of(dx.den(), q as nat, at.0).events.len(),
        0 <= at.2 < contract_of(dx.den(), q as nat, at.0).events[at.1].int_pre.len(),
    ensures
        q < dx.plans@.len() && at.0 < dx.plans@[q].units@.len(),
        ({
            let k = dx.contracts@[dx.plans@[q].units@[at.0].contract.0 as int];
            &&& at.1 < k.events@.len() && at.2 < k.events@[at.1].int_pre@.len()
            &&& contract_of(dx.den(), q as nat, at.0).events[at.1].int_pre[at.2]
                == k.events@[at.1].int_pre@[at.2].den()
        }),
{
    reveal(PlanData::den);
    reveal(ContractData::den);
    reveal(EventData::den);
    lemma_bounds_unit(dx, q, at.0);
    let c = dx.plans@[q].units@[at.0].contract;
    assert(dx.den().plans[q].units[at.0] == dx.plans@[q].units@[at.0].den());
    assert(dx.den().contracts.contains_key(ContractId(c.0 as nat)));
}

/// The chain of the cache fact at `at`, and the store `x.2` whose slots it names, as verified
/// startup found them.
pub proof fn lemma_fact_chain(
    dx: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int, int),
) -> (x: (KvIds, StagedCopy, int))
    requires
        input_bounds_ok(dx),
        places_opened(dx, q, po),
        0 <= q < dx.den().plans.len(),
        0 <= at.0 < dx.den().plans[q].units.len(),
        0 <= at.1 < contract_of(dx.den(), q as nat, at.0).events.len(),
        0 <= at.2 < contract_of(dx.den(), q as nat, at.0).events[at.1].int_pre.len(),
        names_slots(contract_of(dx.den(), q as nat, at.0).events[at.1].int_pre[at.2]),
    ensures
        contract_of(dx.den(), q as nat, at.0).events[at.1].int_pre[at.2] == kv_fact(x.0),
        0 <= x.2 < po.cells@.len() && po.cells@[x.2].blocks@.contains(x.0.block),
        cells_opened(dx, q, po.cells@[x.2].at, x.0, x.1),
        stands_before((x.1.upload, 0usize), at.0, at.1),
        part_of(po.parts@, po.cells@[x.2].at.slots.buf),
{
    lemma_fact_den(dx, q, at);
    let f = dx.contracts@[dx.plans@[q].units@[at.0].contract.0 as int].events@[at.1].int_pre@[at.2];
    assert(names_slots(f.den()));
    reveal(places_opened);
    assert(apart_at(dx, q, po.cells@, po.requests_param, at.0, at.1, at.2)) by {
        reveal(cells_everywhere);
    }
    reveal(apart_at);
    let e = choose|e: int|
        0 <= e < po.cells@.len() && apart_of(
            dx,
            q,
            #[trigger] po.cells@[e],
            po.requests_param,
            (at.0, at.1, at.2),
        );
    reveal(apart_of);
    let (ids, c) = choose|ids: KvIds, c: StagedCopy|
        f.den() == kv_fact(ids) && po.cells@[e].blocks@.contains(ids.block)
            && #[trigger] cells_opened(dx, q, po.cells@[e].at, ids, c) && stands_before(
            (c.upload, 0usize),
            at.0,
            at.1,
        );
    (ids, c, e)
}

/// The inbox's part is as long as the device block, whose length is the same under any arguments.
pub proof fn lemma_part_sized(dx: DeploymentData, q: int, args: Args, p: InboxPart, c: StagedCopy)
    requires
        0 <= q < dx.plans@.len(),
        args_ok(dx.den(), q as nat, args),
        part_copy(dx, q, c),
        part_opened(dx, q, p),
        p.buffer == c.inbox,
    ensures
        part_len(p) == c.len,
        byte_range(args.base[BufferId(c.dst.0 as nat)], part_len(p) as nat).subset_of(
            buffer_bytes(args, dx.den().plans[q].frame, BufferId(c.dst.0 as nat)),
        ),
{
    reveal(part_copy);
    reveal(const_len);
    lemma_const_bytes(dx, q as nat, args, c.dst.0, c.len as int);
}

/// **The tables lie at the same places in the device block and in the inbox**: the device's tables
/// are the inbox's, in the device block's buffer.
pub proof fn lemma_tables_placed(
    dx: DeploymentData,
    q: int,
    t: CellTables,
    ids: KvIds,
    c: StagedCopy,
)
    requires
        cells_opened(dx, q, t, ids, c),
    ensures
        part_copy(dx, q, c),
        device_tables(t, ids) == tables_in(t, c.dst.0),
        t.starts.buf == c.inbox.0 && t.lens.buf == c.inbox.0 && t.slots.buf == c.inbox.0,
        t.window matches Some(w) ==> w.first.buf == c.inbox.0,
        t.slot_kind == ids.slot_kind,
        tokens_most(dx, q, t, ids.token_count_param.0),
{
    reveal(cells_opened);
    reveal(cells_placed);
    reveal(tables_in);
    assert(device_tables(t, ids).window == tables_in(t, c.dst.0).window);
}

/// A record has at most as many live rows as its tables have token rows.
pub proof fn lemma_live_most(dx: DeploymentData, q: int, args: Args, t: CellTables, p: u64)
    requires
        0 <= q < dx.plans@.len(),
        args_ok(dx.den(), q as nat, args),
        tokens_most(dx, q, t, p),
    ensures
        args.ints.contains_key(ParamId(p as nat)),
        args.ints[ParamId(p as nat)] <= t.tokens,
{
    reveal(FrameData::den);
    reveal(PlanData::den);
    let f = dx.den().plans[q].frame;
    assert(f == dx.plans@[q].frame.den());
    assert(f.params.contains_key(ParamId(p as nat)));
}

/// **The device block of chain `c` holds the inbox's part of record `kn.1`'s block from its upload
/// to the record's end**, as a part in the device block's buffer. `p` is that part.
pub proof fn lemma_part_copied(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    sent: (InvocationPlaces, Seq<u8>),
    c: StagedCopy,
) -> (p: InboxPart)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        places_opened(dx, r.invocations[kn.1].plan as int, sent.0),
        part_copy(dx, r.invocations[kn.1].plan as int, c),
        part_of(sent.0.parts@, c.inbox.0),
        parts_arrive(dx, r, kn.1, sent.0.parts@, sent.1),
    ensures
        sent.0.parts@.contains(p) && p.buffer == c.inbox,
        part_len(p) == c.len && p.start <= p.end <= sent.1.len(),
        forall|u: int, j: int|
            0 <= u < r.invocations[kn.1].units.len() && 0 <= j
                < r.invocations[kn.1].units[u].events.len() && stands_before(
                (c.upload, 0usize),
                u,
                j,
            ) ==> part_in_memory(
                (#[trigger] r.invocations[kn.1].units[u].events[j]).m0,
                r.invocations[kn.1].args,
                InboxPart { buffer: c.dst, ..p },
                sent.1,
            ),
        part_in_memory(
            invocation_exit(r.invocations[kn.1]),
            r.invocations[kn.1].args,
            InboxPart { buffer: c.dst, ..p },
            sent.1,
        ),
{
    let ((k, n), (po, block)) = (kn, sent);
    let (d, st) = (dx.den(), r.invocations[n]);
    let q = st.plan as int;
    reveal(part_of);
    let x = choose|x: int|
        0 <= x < po.parts@.len() && (#[trigger] po.parts@[x]).buffer.0 == c.inbox.0;
    let p = po.parts@[x];
    assert(p.buffer == c.inbox);
    assert(part_opened(dx, q, p)) by {
        reveal(places_opened);
    }
    lemma_part_sized(dx, q, st.args, p, c);
    assert(part_copy(dx, q, c) && po.parts@[x].buffer == c.inbox);
    let (m, ps) = choose|m: int, ps: Seq<Patch>| #[trigger]
        part_arrives(d, r, (n, m), (p, block), (c, ps));
    assert(part_arrives(d, r, (n, m), (p, block), (c, ps)) && copy_peers_host(d)
        && copies_off_staged(d, r)) by {
        reveal(parts_arrive);
    }
    assert(p.start <= p.end <= block.len()) by {
        reveal(part_arrives);
    }
    let y = InboxPart { buffer: c.dst, ..p };
    lemma_upload_unit(dx, r, kn, c);
    assert forall|u: int, j: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() && stands_before(
            (c.upload, 0usize),
            u,
            j,
        ) implies part_in_memory((#[trigger] st.units[u].events[j]).m0, st.args, y, block) by {
        let pt = (EventRef { step: n as nat, unit: u as nat, local: j as nat }, false);
        lemma_copy_at(d, r, k, (n, m), (p, block), (c, ps), pt);
    }
    let l = st.units.len() - 1;
    let z = EventRef {
        step: n as nat,
        unit: l as nat,
        local: (st.units[l].events.len() - 1) as nat,
    };
    lemma_copy_at(d, r, k, (n, m), (p, block), (c, ps), (z, true));
    p
}

/// The record's copy is one of its units, and its last unit has an event that ends the record.
proof fn lemma_upload_unit(dx: DeploymentData, r: Run, kn: (nat, int), c: StagedCopy)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        part_copy(dx, r.invocations[kn.1].plan as int, c),
    ensures
        ({
            let st = r.invocations[kn.1];
            let l = st.units.len() - 1;
            &&& kn.1 < r.invocations.len()
            &&& c.upload < st.units.len() && st.units[l].events.len() >= 1
            &&& invocation_exit(st) == st.units[l].events.last().m1
        }),
{
    let ((k, n), d) = (kn, dx.den());
    let st = r.invocations[n];
    lemma_unfinished(d, r, k);
    lemma_finished_invocations(d, r, k);
    assert(invocation_shape_ok(d, st)) by {
        assert(invocation_physical(d, r.invocations[n]));
        reveal(invocation_physical);
    }
    assert(c.upload < st.units.len()) by {
        reveal(part_copy);
        reveal(staged_copy);
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert(event_chain_ok(st.units[st.units.len() - 1]));
}

/// **The part is in the device block at a point of record `nm.0` after its copy**: the copy's
/// channel lands there (`at_point::lemma_record_region_after`).
// verus-lint: allow(bytes): the block that the record was sent, compared whole
proof fn lemma_copy_at(
    d: Deployment,
    r: Run,
    k: nat,
    nm: (int, int),
    pb: (InboxPart, Seq<u8>),
    cp: (StagedCopy, Seq<Patch>),
    pt: (EventRef, bool),
)
    requires
        unfinished_physical(d, r, k),
        copy_peers_host(d) && copies_off_staged(d, r),
        0 <= nm.0 <= k && pt.0.step == nm.0 && in_records(r, pt.0),
        before_point(EventRef { step: nm.0 as nat, unit: cp.0.upload as nat, local: 0 }, pt),
        part_arrives(d, r, nm, pb, cp),
        part_len(pb.0) == cp.0.len,
    ensures
        part_in_memory(
            mem_at_point(r, pt),
            r.invocations[nm.0].args,
            InboxPart { buffer: cp.0.dst, ..pb.0 },
            pb.1,
        ),
{
    let ((n, m), (p, block), (c, ps)) = (nm, pb, cp);
    reveal(part_arrives);
    let base = r.invocations[n].args.base[BufferId(c.dst.0 as nat)];
    let g = StagedRegion { gpu: base.device, at: base, len: c.len as nat };
    lemma_record_region_after(d, r, k, g, m, ps, pt);
    lemma_read_part(
        mem_at_point(r, pt),
        r.invocations[n].args,
        InboxPart { buffer: c.dst, ..p },
        block,
    );
}

/// A memory that reads the part's bytes at its buffer's first byte holds the part.
// verus-lint: allow(bytes): the block that the record was sent, compared whole
proof fn lemma_read_part(m: Mem, args: Args, p: InboxPart, block: Seq<u8>)
    requires
        args.base.contains_key(BufferId(p.buffer.0 as nat)),
        p.start <= p.end <= block.len(),
        read_bytes(m, args.base[BufferId(p.buffer.0 as nat)], part_len(p) as nat) == Some(
            block.subrange(p.start as int, p.end as int),
        ),
    ensures
        part_in_memory(m, args, p, block),
{
    reveal(part_in_memory);
    let a = args.base[BufferId(p.buffer.0 as nat)];
    assert forall|k: int| p.start <= k < p.end implies byte_in(
        m,
        addr_plus(a, k - p.start),
        #[trigger] block[k],
    ) by {
        assert(m.bytes.contains_key(addr_plus(a, k - p.start)));
        assert(block.subrange(p.start as int, p.end as int)[k - p.start] == block[k]);
    }
}

/// **The device's slot table is the checked one at every event of a finished record that states a
/// cache fact of store `on.1`** (`slots_checked`). The block `made.0` of record `kn.1` passed the
/// record check as `made.1`, at the places `po` that verified startup read from its plan. `on`: the
/// cells per page, the store, and the block tables of all stores.
pub proof fn lemma_slots_checked(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    po: InvocationPlaces,
    made: (Seq<u8>, InvocationCheckInputs),
    on: (int, int, Seq<SpecTableShape>),
    by: (BatchPages, Batch),
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        places_opened(dx, r.invocations[kn.1].plan as int, po),
        stores_on(po.cells@, on.2) && rows_apart(on.2) && 0 <= on.1 < on.2.len(),
        block_checked(made.0, made.1),
        made.1.parts == po.parts@ && made.1.cells == po.cells@,
        on.1 < po.cells@.len() ==> po.cells@[on.1].at.cells == on.0 && by.0 == made.1.pages[on.1]
            && made.1.batch == Some(by.1),
        parts_arrive(dx, r, kn.1, po.parts@, made.0),
    ensures
        slots_checked(dx.den(), r, kn.1, (on.0, on.2[on.1]), by),
{
    let (k, n) = kn;
    let d = dx.den();
    let st = r.invocations[n];
    let q = st.plan as int;
    lemma_finished_invocations(d, r, k);
    assert(invocation_physical(d, r.invocations[n]));
    assert(invocation_shape_ok(d, st) && invocation_args_ok(d, st)) by {
        reveal(invocation_physical);
    }
    assert(q < dx.plans@.len());
    let (s, t) = (on.1, on.2[on.1]);
    assert forall|u: int, j: int, i: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() && 0 <= i < contract_of(
            d,
            st.plan,
            u,
        ).events[j].int_pre.len() && names_slots(
            #[trigger] contract_of(d, st.plan, u).events[j].int_pre[i],
        ) implies exists|it: (KvIds, CellTables)| #[trigger]
        slots_if(d, r, n, (u, j, i), it, (on.0, t), by) by {
        let (ids, c, e) = lemma_fact_chain(dx, q, po, (u, j, i));
        let at = po.cells@[e].at;
        let it = (ids, device_tables(at, ids));
        if is_table(t, ids.block) {
            assert(e == s) by {
                reveal(stores_on);
                reveal(blocks_on);
                reveal(rows_apart);
                assert(is_table(on.2[e], ids.block));
            }
            let m = st.units[u].events[j].m0;
            assert(cells_place(made.1.parts, at) is Some && cells_say(
                Some(cells_of(made.0, cells_place(made.1.parts, at)->0)),
                by.0,
                by.1,
                at,
            ) && parts_apart(made.1.parts) && parts_cover(made.1.parts, made.0.len() as int)) by {
                reveal(block_checked);
                reveal(block_cells_say);
            }
            lemma_tables_placed(dx, q, at, ids, c);
            let p = lemma_part_copied(dx, r, kn, (po, made.0), c);
            lemma_cells_copied(m, st.args, made.1.parts, made.0, at, p, c.dst);
            lemma_live_most(dx, q, st.args, at, ids.token_count_param.0);
            assert(slots_at(d, r, n, (u, j, i), it, by)) by {
                reveal(slots_at);
            }
        }
        assert(slots_if(d, r, n, (u, j, i), it, (on.0, t), by)) by {
            reveal(slots_if);
        }
    }
    reveal(slots_checked);
}

} // verus!
