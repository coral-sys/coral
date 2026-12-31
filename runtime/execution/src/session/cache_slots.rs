//! **At every event that states a cache fact, the device's slot table is the one that the record
//! check read** (`slots_checked`, which `cache_kept::lemma_row_kept` requires). Four facts are
//! combined here.
//!
//! Verified startup (`places_opened`): each fact of the plan that names the rows of a write is a
//! cache fact over a device block. One upload writes that block, before the fact's event, and the
//! tables lie at the same words of the block and of the inbox.
//!
//! The record check (`block_checked`): every memory that holds the block at its parts holds the
//! batch's tables.
//!
//! `block_stays::lemma_block_stays`: the inbox holds the block at every event.
//!
//! `block_stays::lemma_copy_stays`: the device block holds what was sent, from its upload on.
//!
//! **Named, for the caller to prove** (`blocks_sent`): the upload of each device block staged the
//! bytes of its inbox's part.
#[cfg(verus_keep_ghost)]
use {
    super::block_stays::{
        SentPart, copy_in, lemma_copy_equal, lemma_copy_stays, part_len, part_place, part_sent,
    },
    super::cache_kept::{slots_at, slots_checked, slots_if},
    coral_runtime_table_checks::staged_facts::equal::bytes_equal,
    coral_runtime_table_checks::batch::Batch,
    coral_runtime_table_checks::staged_facts::apart_kv::{KvIds, kv_fact},
    coral_runtime_table_checks::staged_facts::cell_facts::{
        blocks_equal, lemma_cells_copied, same_tables_at,
    },
    coral_runtime_table_checks::staged_facts::record_cells::{
        CellTables, BatchPages, WindowAt, cells_match,
    },
    coral_runtime_table_checks::staged_facts::record_check::{
        InboxPart, InvocationCheckInputs, InvocationPlaces, block_checked, block_in,
        part_in_memory, stores_match,
    },
    coral_runtime_table_checks::staged_facts::record_open::*,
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
    coral_spec::execution::run::staged_tables::only_upload_writes,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use {coral_theorems::execution::run::unfinished_run::*, coral_theorems::execution::run::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **Named fact, from the staging slots.** For every device block of record `n`'s plan that a chain
/// of copies links to an inbox, the block's one upload staged the bytes of that inbox's part.
#[verifier::opaque]
pub open spec fn blocks_sent(
    dx: DeploymentData,
    r: Run,
    n: int,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
) -> bool {
    forall|c: UploadChain, x: int|
        #![trigger chain_ok(dx, r.invocations[n].plan as int, c), parts[x]]
        chain_ok(dx, r.invocations[n].plan as int, c) && 0 <= x < parts.len() && parts[x].buffer
            == c.inbox ==> exists|o: int| #[trigger]
            part_sent(
                dx.den(),
                r,
                SentPart { record: n, part: parts[x], block, to: c.dev },
                (o, c.by.0 as int, c.by.1 as int),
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
) -> (x: (KvIds, UploadChain, int))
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
        stands_before(x.1.by, at.0, at.1),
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
    let (ids, c) = choose|ids: KvIds, c: UploadChain|
        f.den() == kv_fact(ids) && po.cells@[e].blocks@.contains(ids.block)
            && #[trigger] cells_opened(dx, q, po.cells@[e].at, ids, c) && stands_before(
            c.by,
            at.0,
            at.1,
        );
    (ids, c, e)
}

/// The inbox's part is as long as the device block, whose length is the same under any arguments.
pub proof fn lemma_part_sized(dx: DeploymentData, q: int, args: Args, p: InboxPart, c: UploadChain)
    requires
        0 <= q < dx.plans@.len(),
        args_ok(dx.den(), q as nat, args),
        chain_ok(dx, q, c),
        part_opened(dx, q, p),
        p.buffer == c.inbox,
    ensures
        part_len(p) == c.len,
        byte_range(args.base[BufferId(c.dev.0 as nat)], part_len(p) as nat).subset_of(
            buffer_bytes(args, dx.den().plans[q].frame, BufferId(c.dev.0 as nat)),
        ),
{
    reveal(chain_ok);
    reveal(const_len);
    lemma_const_bytes(dx, q as nat, args, c.dev.0, c.len as int);
}

/// The tables lie at the same places in the device block and in the inbox.
pub proof fn lemma_tables_placed(
    dx: DeploymentData,
    q: int,
    t: CellTables,
    ids: KvIds,
    c: UploadChain,
)
    requires
        cells_opened(dx, q, t, ids, c),
    ensures
        chain_ok(dx, q, c),
        same_tables_at(t, device_tables(t, ids), c.len as int),
        t.starts.buf == c.inbox.0 && t.lens.buf == c.inbox.0 && t.slots.buf == c.inbox.0,
        ids.starts.buf == c.dev.0 && ids.lens.buf == c.dev.0 && ids.slots.buf == c.dev.0,
        t.window matches Some(w) ==> w.first.buf == c.inbox.0,
        device_tables(t, ids).window matches Some(w) ==> w.first.buf == c.dev.0,
        t.slot_kind == ids.slot_kind,
        tokens_most(dx, q, t, ids.token_count_param.0),
{
    reveal(cells_opened);
    reveal(cells_placed);
    assert(4 * c.up <= c.len) by {
        reveal(chain_ok);
    }
    let there = device_tables(t, ids);
    lemma_place_copied(t.starts, there.starts, t.kind, t.requests + 1, c);
    lemma_place_copied(t.lens, there.lens, t.kind, t.requests as int, c);
    lemma_place_copied(t.slots, there.slots, t.slot_kind, t.tokens as int, c);
    if let (Some(a), Some(b)) = (t.window, there.window) {
        lemma_place_copied(a.first, b.first, t.kind, t.requests as int, c);
    }
    reveal(same_tables_at);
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
/// to the record's end.** `p` is that part.
pub(crate) proof fn lemma_part_copied(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    sent: (InvocationPlaces, Seq<u8>),
    c: UploadChain,
) -> (p: InboxPart)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        places_opened(dx, r.invocations[kn.1].plan as int, sent.0),
        chain_ok(dx, r.invocations[kn.1].plan as int, c),
        part_of(sent.0.parts@, c.inbox.0),
        blocks_sent(dx, r, kn.1, sent.0.parts@, sent.1),
    ensures
        sent.0.parts@.contains(p) && p.buffer == c.inbox,
        part_len(p) == c.len && p.start <= p.end <= sent.1.len(),
        forall|u: int, j: int|
            0 <= u < r.invocations[kn.1].units.len() && 0 <= j
                < r.invocations[kn.1].units[u].events.len() && stands_before(c.by, u, j)
                ==> copy_in(
                (#[trigger] r.invocations[kn.1].units[u].events[j]).m0,
                r.invocations[kn.1].args,
                p,
                c.dev,
                sent.1,
            ),
        copy_in(invocation_exit(r.invocations[kn.1]), r.invocations[kn.1].args, p, c.dev, sent.1),
{
    let ((k, n), (po, block)) = (kn, sent);
    let st = r.invocations[n];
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
    let s = SentPart { record: n, part: p, block, to: c.dev };
    let o = choose|o: int| #[trigger] part_sent(dx.den(), r, s, (o, c.by.0 as int, c.by.1 as int));
    assert(part_sent(dx.den(), r, s, (o, c.by.0 as int, c.by.1 as int))) by {
        reveal(blocks_sent);
        assert(chain_ok(dx, r.invocations[n].plan as int, c) && po.parts@[x].buffer == c.inbox);
    }
    assert(only_upload_writes(
        dx.den(),
        st.plan,
        c.by.0 as int,
        c.by.1 as int,
        BufferId(c.dev.0 as nat),
    )) by {
        reveal(chain_ok);
    }
    lemma_copy_stays(dx.den(), r, k, s, (o, c.by.0 as int, c.by.1 as int));
    assert(p.start <= p.end <= block.len()) by {
        reveal(part_sent);
    }
    p
}

/// **The device block of chain `c` holds the inbox's bytes at the start of an event after its
/// upload**, if the inbox is a part of record `kn.1`'s block. So the kernels read on the device the
/// very table that the check judged in the inbox.
pub(crate) proof fn lemma_inbox_copied(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    sent: (InvocationPlaces, Seq<u8>),
    at: (int, int),
    c: UploadChain,
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        places_opened(dx, r.invocations[kn.1].plan as int, sent.0),
        chain_ok(dx, r.invocations[kn.1].plan as int, c),
        part_of(sent.0.parts@, c.inbox.0),
        blocks_sent(dx, r, kn.1, sent.0.parts@, sent.1),
        block_everywhere(r, kn.1, sent.0.parts@, sent.1),
        0 <= at.0 < r.invocations[kn.1].units.len(),
        0 <= at.1 < r.invocations[kn.1].units[at.0].events.len(),
        stands_before(c.by, at.0, at.1),
    ensures
        bytes_equal(
            r.invocations[kn.1].units[at.0].events[at.1].m0,
            r.invocations[kn.1].args,
            c.inbox.0,
            c.dev.0,
            c.len as int,
        ),
{
    let ((_, n), (po, block)) = (kn, sent);
    let st = r.invocations[n];
    let m = st.units[at.0].events[at.1].m0;
    let p = lemma_part_copied(dx, r, kn, sent, c);
    assert(copy_in(r.invocations[n].units[at.0].events[at.1].m0, st.args, p, c.dev, block));
    assert(part_in_memory(m, st.args, p, block)) by {
        reveal(block_everywhere);
        reveal(block_in);
        let x = choose|x: int| 0 <= x < po.parts@.len() && po.parts@[x] == p;
        assert(po.parts@[x] == p);
    }
    lemma_copy_equal(m, st.args, p, c.dev, block);
}

/// **The device block of chain `of.0` holds the batch's tables at the start of an event after its
/// upload.** The inbox, a part of record `kn.1`'s block, has the tables `of.1`, and the device
/// block has `of.2` at the same words.
pub(crate) proof fn lemma_tables_copied(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    sent: (InvocationPlaces, Seq<u8>),
    at: (int, int),
    of: (UploadChain, CellTables, CellTables),
    by: (BatchPages, Batch),
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        places_opened(dx, r.invocations[kn.1].plan as int, sent.0),
        chain_ok(dx, r.invocations[kn.1].plan as int, of.0),
        same_tables_at(of.1, of.2, of.0.len as int),
        of.1.starts.buf == of.0.inbox.0 && of.1.lens.buf == of.0.inbox.0 && of.1.slots.buf
            == of.0.inbox.0,
        of.2.starts.buf == of.0.dev.0 && of.2.lens.buf == of.0.dev.0 && of.2.slots.buf
            == of.0.dev.0,
        of.1.window matches Some(w) ==> w.first.buf == of.0.inbox.0,
        of.2.window matches Some(w) ==> w.first.buf == of.0.dev.0,
        part_of(sent.0.parts@, of.0.inbox.0),
        blocks_sent(dx, r, kn.1, sent.0.parts@, sent.1),
        block_everywhere(r, kn.1, sent.0.parts@, sent.1),
        0 <= at.0 < r.invocations[kn.1].units.len(),
        0 <= at.1 < r.invocations[kn.1].units[at.0].events.len(),
        stands_before(of.0.by, at.0, at.1),
        cells_match(
            r.invocations[kn.1].units[at.0].events[at.1].m0,
            r.invocations[kn.1].args,
            by.0,
            by.1,
            of.1,
        ),
    ensures
        cells_match(
            r.invocations[kn.1].units[at.0].events[at.1].m0,
            r.invocations[kn.1].args,
            by.0,
            by.1,
            of.2,
        ),
{
    let (c, t, there) = of;
    lemma_inbox_copied(dx, r, kn, sent, at, c);
    reveal(blocks_equal);
    lemma_cells_copied(
        r.invocations[kn.1].units[at.0].events[at.1].m0,
        r.invocations[kn.1].args,
        by.0,
        by.1,
        t,
        (there, c.len as int),
    );
}

/// **The device block of chain `of.0` holds the batch's tables at the record's end too**:
/// `lemma_tables_copied` in the memory at the record's exit, if the inbox still holds the block
/// there.
pub proof fn lemma_tables_at_exit(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    sent: (InvocationPlaces, Seq<u8>),
    of: (UploadChain, CellTables, CellTables),
    by: (BatchPages, Batch),
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        places_opened(dx, r.invocations[kn.1].plan as int, sent.0),
        chain_ok(dx, r.invocations[kn.1].plan as int, of.0),
        same_tables_at(of.1, of.2, of.0.len as int),
        of.1.starts.buf == of.0.inbox.0 && of.1.lens.buf == of.0.inbox.0 && of.1.slots.buf
            == of.0.inbox.0,
        of.2.starts.buf == of.0.dev.0 && of.2.lens.buf == of.0.dev.0 && of.2.slots.buf
            == of.0.dev.0,
        of.1.window matches Some(w) ==> w.first.buf == of.0.inbox.0,
        of.2.window matches Some(w) ==> w.first.buf == of.0.dev.0,
        part_of(sent.0.parts@, of.0.inbox.0),
        blocks_sent(dx, r, kn.1, sent.0.parts@, sent.1),
        block_in(
            invocation_exit(r.invocations[kn.1]),
            r.invocations[kn.1].args,
            sent.0.parts@,
            sent.1,
        ),
        cells_match(
            invocation_exit(r.invocations[kn.1]),
            r.invocations[kn.1].args,
            by.0,
            by.1,
            of.1,
        ),
    ensures
        cells_match(
            invocation_exit(r.invocations[kn.1]),
            r.invocations[kn.1].args,
            by.0,
            by.1,
            of.2,
        ),
{
    let ((k, n), (po, block)) = (kn, sent);
    let (c, t, there) = of;
    let st = r.invocations[n];
    let q = st.plan as int;
    let m = invocation_exit(r.invocations[n]);
    reveal(part_of);
    let x = choose|x: int|
        0 <= x < po.parts@.len() && (#[trigger] po.parts@[x]).buffer.0 == c.inbox.0;
    let p = po.parts@[x];
    assert(p.buffer == c.inbox);
    assert(part_opened(dx, q, p)) by {
        reveal(places_opened);
    }
    lemma_part_sized(dx, q, st.args, p, c);
    let s = SentPart { record: n, part: p, block, to: c.dev };
    let o = choose|o: int| #[trigger] part_sent(dx.den(), r, s, (o, c.by.0 as int, c.by.1 as int));
    assert(part_sent(dx.den(), r, s, (o, c.by.0 as int, c.by.1 as int))) by {
        reveal(blocks_sent);
        assert(chain_ok(dx, r.invocations[n].plan as int, c) && po.parts@[x].buffer == c.inbox);
    }
    assert(only_upload_writes(
        dx.den(),
        st.plan,
        c.by.0 as int,
        c.by.1 as int,
        BufferId(c.dev.0 as nat),
    )) by {
        reveal(chain_ok);
    }
    lemma_copy_stays(dx.den(), r, k, s, (o, c.by.0 as int, c.by.1 as int));
    assert(copy_in(m, st.args, p, c.dev, block));
    assert(part_in_memory(m, st.args, p, block)) by {
        reveal(block_in);
    }
    assert(p.start <= p.end <= block.len()) by {
        reveal(part_sent);
    }
    lemma_copy_equal(m, st.args, p, c.dev, block);
    reveal(blocks_equal);
    lemma_cells_copied(m, st.args, by.0, by.1, t, (there, c.len as int));
}

/// At an event after the upload the device block holds the inbox's bytes, so the device has the
/// checked tables too.
proof fn lemma_device_cells(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    sent: (InvocationPlaces, Seq<u8>),
    at: (int, int),
    of: (KvIds, UploadChain, CellTables),
    by: (BatchPages, Batch),
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        places_opened(dx, r.invocations[kn.1].plan as int, sent.0),
        cells_opened(dx, r.invocations[kn.1].plan as int, of.2, of.0, of.1),
        part_of(sent.0.parts@, of.2.slots.buf),
        blocks_sent(dx, r, kn.1, sent.0.parts@, sent.1),
        block_everywhere(r, kn.1, sent.0.parts@, sent.1),
        0 <= at.0 < r.invocations[kn.1].units.len(),
        0 <= at.1 < r.invocations[kn.1].units[at.0].events.len(),
        stands_before(of.1.by, at.0, at.1),
        cells_match(
            r.invocations[kn.1].units[at.0].events[at.1].m0,
            r.invocations[kn.1].args,
            by.0,
            by.1,
            of.2,
        ),
    ensures
        cells_match(
            r.invocations[kn.1].units[at.0].events[at.1].m0,
            r.invocations[kn.1].args,
            by.0,
            by.1,
            device_tables(of.2, of.0),
        ),
{
    let (ids, c, t) = of;
    lemma_tables_placed(dx, r.invocations[kn.1].plan as int, t, ids, c);
    lemma_tables_copied(dx, r, kn, sent, at, (c, t, device_tables(t, ids)), by);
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
        block_everywhere(r, kn.1, po.parts@, made.0),
        blocks_sent(dx, r, kn.1, po.parts@, made.0),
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
            assert(cells_match(m, st.args, by.0, by.1, at)) by {
                reveal(block_checked);
                reveal(block_everywhere);
                reveal(stores_match);
                assert(block_in(m, st.args, made.1.parts, made.0));
            }
            lemma_device_cells(dx, r, kn, (po, made.0), (u, j), (ids, c, at), by);
            lemma_tables_placed(dx, q, at, ids, c);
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
