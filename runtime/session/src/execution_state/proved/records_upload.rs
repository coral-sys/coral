//! **The token record's block passes its upload's check** (`lemma_block_checked`), the third part
//! of `records_sent`.
//!
//! A token record stages a block for its batch and copies it to each GPU. The plan states integer
//! facts after the copy. Most of them read only staged words, and the record check evaluated them
//! on the block's own bytes (`uploads_hold`). Three of them also read the block table, which
//! earlier records put on the GPU. They follow from the cells that the block was checked with
//! (`cells_match`) and from the table's words, which the GPU's log left before the copy
//! (`lemma_table_logged`).
//!
//! The record may have failed half way, so nothing here asks that it ended.
//!
//! Two facts are named premises, since each is read off the session in one place: that the block
//! was checked for the uploads of the record's own plan (`uploads_tied`), and that no new step is
//! in an older one's cell (`new_cells_apart`).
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
use coral_runtime_execution::session::path::view::PathView;
use coral_runtime_execution::session::sources::{PagedInvocation, PagedRun};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::sources::{first_listed_page, page_of, record_batched_requests};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::last_stager::{leaves, lemma_left_leaves, stages};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::{lemma_left_staged, log_left};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::apart_kv::cells_apart::{
    lemma_kv_fact_cells, new_steps_apart_from_older, old_cell,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::apart_kv::slot_fact::{
    lemma_slot_fact_in, slot_fact, slot_given,
};
use coral_runtime_table_checks::staged_facts::apart_kv::KvIds;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::apart_kv::kv_fact;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::block_table::pages_there;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::cell_facts::no_new_step;
use coral_runtime_table_checks::staged_facts::device_table::TableUpdate;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::{
    holds_words, in_run, in_runs, buffer_holds_words, run_right, update_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{byte_in, fact_in, params_are};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::{
    buffer_word, lemma_word_of_bytes, table_word,
};
use coral_runtime_table_checks::staged_facts::record_cells::CellTables;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::{
    cached_position_of_step, cells_match, first_matches, request_fits, slots_match, tokens_before,
    BatchPages, WindowAt,
};
use coral_runtime_table_checks::staged_facts::record_check::{
    InboxPart, InvocationCheckInputs, InvocationPlaces,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{
    block_checked, block_in, part_in_memory, parts_apart, stores_match,
};
use coral_runtime_table_checks::staged_facts::record_open::UploadChain;
use coral_runtime_table_checks::staged_facts::record_group::StepTableUpdate;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{
    apart_in, cells_opened, cells_placed, tokens_most,
};
use coral_runtime_table_checks::staged_facts::record_uploads::{BlockUpload, FactFrom};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_uploads::{
    lemma_upload_table, of_table, stated, table_ids, upload_ends, upload_holds, upload_known,
    upload_opened, uploads_hold, uploads_opened,
};
use coral_runtime_table_checks::staged_facts::table_words::SpecTableShape;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_of::{blocks_on, stores_on};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_words::{cache_fits, is_table, plan_reads};
use coral_runtime_session_tables::origins::{StoreCell, InvocationCellUse};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_plan_ir::data::DeploymentData;
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_units::paged_read::TableAt;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
use coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId, Mem, ParamId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, byte_range, decode_word, read_bytes, word_width};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::kept::entry_word_buffer;
use coral_spec::execution::plan_verifier::{Deployment, PlanInvocation};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{buffer_device, cells_in, contract_of, is_host};
use coral_spec::execution::kernel_contract::AtomicEvent;
use coral_spec::model::graph::StepGraph;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::same_outside;
use coral_spec::execution::run::{EventRef, Run, Submission};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{event_of, is_upload};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
    lemma_mod_bound,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_nonnegative};
use vstd::prelude::*;

pub(in crate::execution_state) mod own_words;
mod runs;
#[cfg(verus_keep_ghost)]
pub(in crate::execution_state) use runs::submitted::lemma_table_logged;
pub(in crate::execution_state) use runs::submitted::past;
#[cfg(verus_keep_ghost)]
pub(in crate::execution_state) use runs::submitted::passed::lemma_table_passed;

verus! {

// ---------------------------------------------------------------- Named premises
/// **Named premise: the uploads that the block was checked for are those of the record's own
/// plan**, as verified startup found them. It comes from `sent_record`, like `places` and `leaves`.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn uploads_tied<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    let p = t.old.path.view();
    s.g.uploads.contracts@ == p.opened.1.raw.contracts@ && s.g.uploads.list@
        == p.opened.0.spec_plans()[s.at.plan as int].spec_uploads()
}

/// **No new step of a record is in a cell that holds an older step of one of its batched
/// requests.** `lemma_new_cells` proves it of every record that was submitted, from the pages' log
/// (`origins::sourced`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn new_cells_apart(x: InvocationCellUse) -> bool {
    forall|s: int, i: int, r: int, y: int, at: StoreCell|
        x.is_new_step(s, i) && #[trigger] x.lies(s, i, at) && 0 <= r < x.requests.len() && 0 <= y
            < x.requests[r].old ==> !#[trigger] x.lies(r, y, at)
}

// ---------------------------------------------------------------- The facts of one upload, at one
// memory
/// The tables `t` of the inbox, as they are in the GPU buffer `dev`.
spec fn tables_at(t: CellTables, dev: BufferIx) -> CellTables {
    CellTables {
        starts: TableAt { buf: dev.0, at: t.starts.at },
        lens: TableAt { buf: dev.0, at: t.lens.at },
        slots: TableAt { buf: dev.0, at: t.slots.at },
        window: match t.window {
            Some(x) => Some(WindowAt { first: TableAt { buf: dev.0, at: x.first.at }, ..x }),
            None => None,
        },
        ..t
    }
}

/// The place of buffer `b` on a device of its own, above the device of `a`. There the memory of
/// `lemma_block_somewhere` keeps the parts that are not in the copy.
spec fn far(a: Addr, b: BufferId) -> Addr {
    Addr { device: DeviceId(a.device.0 + 1 + b.0), offset: 0 }
}

/// The part of the block that `beside` puts on device `v`.
spec fn far_part(a: Addr, parts: Seq<InboxPart>, v: DeviceId) -> int {
    choose|i: int|
        0 <= i < parts.len() && far(a, BufferId((#[trigger] parts[i]).buffer.0 as nat)).device == v
}

/// `m` on the devices up to that of `a`, and on the devices above it the block's parts, each on a
/// device of its own.
// verus-lint: allow(bytes): the block whose parts the memory holds
spec fn beside(m: Mem, a: Addr, parts: Seq<InboxPart>, block: Seq<u8>) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| x.device.0 > a.device.0 || m.bytes.contains_key(x),
            |x: Addr|
                if x.device.0 > a.device.0 {
                    block[parts[far_part(a, parts, x.device)].start + x.offset]
                } else {
                    m.bytes[x]
                },
        ),
    }
}

/// The arguments that put the inbox `inbox` at `a` and each other buffer on a device of its own.
spec fn beside_args(args: Args, a: Addr, inbox: BufferId) -> Args {
    Args {
        ints: args.ints,
        base: IMap::new(
            |b: BufferId| true,
            |b: BufferId|
                if b == inbox {
                    a
                } else {
                    far(a, b)
                },
        ),
    }
}

/// **A memory that has one part of the block at `a` can be extended to one that has every part at
/// its inbox** and is the same on the device of `a`.
proof fn lemma_block_somewhere(
    m: Mem,
    args: Args,
    u: BlockUpload,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
)
    requires
        block_in(m, args, upload_ends(u), block),
        parts.contains(u.part),
        parts_apart(parts),
    ensures
        ({
            let a = args.base[BufferId(u.dev.0 as nat)];
            block_in(
                beside(m, a, parts, block),
                beside_args(args, a, BufferId(u.part.buffer.0 as nat)),
                parts,
                block,
            )
        }),
{
    let a = args.base[BufferId(u.dev.0 as nat)];
    let inbox = BufferId(u.part.buffer.0 as nat);
    let (m2, args2) = (beside(m, a, parts, block), beside_args(args, a, inbox));
    reveal(block_in);
    reveal(part_in_memory);
    reveal(parts_apart);
    let k = parts.index_of(u.part);
    assert(0 <= k < parts.len() && parts[k] == u.part);
    assert forall|i: int| 0 <= i < parts.len() implies part_in_memory(
        m2,
        args2,
        #[trigger] parts[i],
        block,
    ) by {
        let p = parts[i];
        let b = BufferId(p.buffer.0 as nat);
        assert forall|t: int| p.start <= t < p.end implies byte_in(
            m2,
            addr_plus(args2.base[b], t - p.start),
            #[trigger] block[t],
        ) by {
            let x = addr_plus(args2.base[b], t - p.start);
            if i == k {
                assert(part_in_memory(m, args, upload_ends(u)[0], block));
                assert(byte_in(m, addr_plus(a, t - p.start), block[t]));
            } else {
                assert(b != inbox) by {
                    if i < k {
                        assert(parts[i].buffer != parts[k].buffer);
                    } else {
                        assert(parts[k].buffer != parts[i].buffer);
                    }
                }
                let j = far_part(a, parts, x.device);
                assert(far(a, BufferId(parts[i].buffer.0 as nat)).device == x.device);
                assert(0 <= j < parts.len() && far(a, BufferId(parts[j].buffer.0 as nat)).device
                    == x.device);
                assert(parts[j].buffer.0 == parts[i].buffer.0);
                if j < i {
                    assert(parts[j].buffer != parts[i].buffer);
                } else if i < j {
                    assert(parts[i].buffer != parts[j].buffer);
                }
            }
        }
    }
}

/// Two buffers at one address have the same words, in memories that agree on that device.
proof fn lemma_word_moved(
    m: (Mem, Mem),
    args: (Args, Args),
    b: (BufferIx, BufferIx),
    kind: WordKindData,
    i: int,
)
    requires
        args.0.base.contains_key(BufferId(b.0.0 as nat)) && args.1.base.contains_key(
            BufferId(b.1.0 as nat),
        ),
        args.0.base[BufferId(b.0.0 as nat)] == args.1.base[BufferId(b.1.0 as nat)],
        forall|x: Addr|
            #![trigger m.0.bytes.contains_key(x)]
            #![trigger m.1.bytes.contains_key(x)]
            x.device == args.0.base[BufferId(b.0.0 as nat)].device ==> m.0.bytes.contains_key(x)
                == m.1.bytes.contains_key(x) && (m.0.bytes.contains_key(x) ==> m.0.bytes[x]
                == m.1.bytes[x]),
    ensures
        buffer_word(m.0, args.0, b.0, kind, i) == buffer_word(m.1, args.1, b.1, kind, i),
{
    let a = args.0.base[BufferId(b.0.0 as nat)];
    let w = word_width(kind.den());
    lemma_word_of_bytes(m.0, args.0, b.0, kind, i);
    lemma_word_of_bytes(m.1, args.1, b.1, kind, i);
    let x = addr_plus(a, w * i);
    let (r0, r1) = (read_bytes(m.0, x, w), read_bytes(m.1, x, w));
    assert forall|k: int| 0 <= k < w implies m.0.bytes.contains_key(#[trigger] addr_plus(x, k))
        == m.1.bytes.contains_key(addr_plus(x, k)) && (m.0.bytes.contains_key(addr_plus(x, k))
        ==> m.0.bytes[addr_plus(x, k)] == m.1.bytes[addr_plus(x, k)]) by {}
    if r0 is Some {
        assert forall|k: int| 0 <= k < w implies #[trigger] m.1.bytes.contains_key(
            addr_plus(x, k),
        ) by {
            assert(m.0.bytes.contains_key(addr_plus(x, k)));
        }
        assert(r0->0 =~= r1->0);
    } else {
        let k = choose|k: int| 0 <= k < w && !#[trigger] m.0.bytes.contains_key(addr_plus(x, k));
        assert(!m.1.bytes.contains_key(addr_plus(x, k)));
    }
}

/// **The cells of store `e` that a block was checked with are in the GPU's copy of the block**: a
/// memory that has the copied part has the store's three tables there. It need not have the other
/// parts.
proof fn lemma_cells_in_copy(
    m: Mem,
    args: Args,
    u: BlockUpload,
    block: Seq<u8>,
    made: InvocationCheckInputs,
    e: int,
)
    requires
        block_checked(block, made),
        0 <= e < made.cells.len(),
        made.parts.contains(u.part),
        made.cells[e].at.starts.buf == u.part.buffer.0 && made.cells[e].at.lens.buf
            == u.part.buffer.0 && made.cells[e].at.slots.buf == u.part.buffer.0,
        made.cells[e].at.window matches Some(w) ==> w.first.buf == u.part.buffer.0,
        block_in(m, args, upload_ends(u), block),
    ensures
        made.batch is Some && cells_match(
            m,
            args,
            made.pages[e],
            made.batch->0,
            tables_at(made.cells[e].at, u.dev),
        ),
{
    let (t, inbox) = (made.cells[e].at, u.part.buffer);
    let a = args.base[BufferId(u.dev.0 as nat)];
    let (m2, args2) = (
        beside(m, a, made.parts, block),
        beside_args(args, a, BufferId(inbox.0 as nat)),
    );
    reveal(block_checked);
    lemma_block_somewhere(m, args, u, made.parts, block);
    let (batch, pages, there) = (made.batch->0, made.pages[e], tables_at(t, u.dev));
    assert(cells_match(m2, args2, pages, batch, t)) by {
        reveal(stores_match);
    }
    assert(args.base.contains_key(BufferId(u.dev.0 as nat))) by {
        reveal(block_in);
        reveal(part_in_memory);
        assert(part_in_memory(m, args, upload_ends(u)[0], block));
    }
    assert forall|kind: WordKindData, i: int| #[trigger]
        buffer_word(m, args, u.dev, kind, i) == buffer_word(m2, args2, inbox, kind, i) by {
        lemma_word_moved((m2, m), (args2, args), (inbox, u.dev), kind, i);
    }
    lemma_cells_moved((m2, args2), (m, args), pages, batch, (t, u.dev));
}

/// The cells match in another memory that has the same words.
proof fn lemma_cells_moved(
    x: (Mem, Args),
    y: (Mem, Args),
    pages: BatchPages,
    batch: Batch,
    t: (CellTables, BufferIx),
)
    requires
        cells_match(x.0, x.1, pages, batch, t.0),
        t.0.starts.buf == t.0.lens.buf && t.0.slots.buf == t.0.lens.buf && (t.0.window matches Some(
            w,
        ) ==> w.first.buf == t.0.lens.buf),
        forall|kind: WordKindData, i: int| #[trigger]
            buffer_word(y.0, y.1, t.1, kind, i) == buffer_word(
                x.0,
                x.1,
                BufferIx(t.0.lens.buf),
                kind,
                i,
            ),
    ensures
        cells_match(y.0, y.1, pages, batch, tables_at(t.0, t.1)),
{
    let (here, there) = (t.0, tables_at(t.0, t.1));
    reveal(cells_match);
    assert forall|s: int| 0 <= s <= there.requests implies #[trigger] table_word(
        y.0,
        y.1,
        there.starts,
        there.kind,
        s,
    ) == Some(tokens_before(batch, s)) by {
        assert(table_word(x.0, x.1, here.starts, here.kind, s) == Some(tokens_before(batch, s)));
    }
    assert forall|s: int| 0 <= s < there.requests implies #[trigger] table_word(
        y.0,
        y.1,
        there.lens,
        there.kind,
        s,
    ) == table_word(x.0, x.1, here.lens, here.kind, s) by {}
    assert forall|k: int| 0 <= k < there.tokens implies #[trigger] table_word(
        y.0,
        y.1,
        there.slots,
        there.slot_kind,
        k,
    ) == table_word(x.0, x.1, here.slots, here.slot_kind, k) by {}
    assert forall|s: int| 0 <= s < there.requests implies #[trigger] first_matches(
        y.0,
        y.1,
        pages,
        there,
        s,
    ) by {
        assert(first_matches(x.0, x.1, pages, here, s));
        reveal(first_matches);
        if let Some(w) = here.window {
            assert(table_word(x.0, x.1, w.first, here.kind, s) == buffer_word(
                x.0,
                x.1,
                BufferIx(here.lens.buf),
                here.kind,
                w.first.at + s,
            ));
        }
    }
    assert forall|s: int| 0 <= s < batch.requests@.len() implies request_fits(
        pages,
        s,
        #[trigger] batch.requests@[s],
        there,
    ) && slots_match(y.0, y.1, pages, batch, there, s, batch.requests@[s].count as int) by {
        assert(request_fits(pages, s, batch.requests@[s], here) && slots_match(
            x.0,
            x.1,
            pages,
            batch,
            here,
            s,
            batch.requests@[s].count as int,
        ));
        reveal(request_fits);
        reveal(slots_match);
    }
}

/// The words of block table `e` after the step's update.
// verus-lint: allow(no-new-open-spec): one lookup
pub(in crate::execution_state) open spec fn words_of(
    parts: Seq<Option<StepTableUpdate>>,
    e: int,
) -> Seq<u32> {
    parts[e]->0.update.after
}

/// **What the check has of store `e`**, for plan `q`. The plan reads the store's block table `t` by
/// its width. The table's `words` after the step's update list the pages that the block was checked
/// with for the store. No new step of the record goes to a cell of an older step of one of its
/// batched requests there.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn store_checked(
    raw: DeploymentData,
    q: int,
    made: InvocationCheckInputs,
    e: int,
    t: SpecTableShape,
    words: Seq<u32>,
) -> bool {
    &&& plan_reads(raw, q, t) && 0 <= t.width
    &&& pages_there(words, t.width, made.pages[e].units) && words.len() == t.width * t.rows
    &&& made.batch is Some ==> new_steps_apart_from_older(
        made.pages[e],
        made.batch->0,
        made.cells[e].at.cells as int,
    )
}

/// The store that a table fact of plan `q` is about: its cells are the fact's, and so is its block
/// table.
proof fn lemma_store_of(
    raw: DeploymentData,
    q: int,
    places: InvocationPlaces,
    ids: KvIds,
    c: UploadChain,
    ts: Seq<SpecTableShape>,
) -> (e: int)
    requires
        table_ids(raw, q, places, ids, c) && stores_on(places.cells@, ts),
    ensures
        0 <= e < places.cells@.len() == ts.len() && cells_opened(
            raw,
            q,
            places.cells@[e].at,
            ids,
            c,
        ) && is_table(ts[e], ids.block),
        places.requests_param == Some(ids.reqs.0),
{
    reveal(table_ids);
    let e = choose|e: int|
        0 <= e < places.cells@.len() && #[trigger] cells_opened(raw, q, places.cells@[e].at, ids, c)
            && places.cells@[e].blocks@.contains(ids.block);
    reveal(stores_on);
    reveal(blocks_on);
    assert(blocks_on(places.cells@[e].blocks@, ts[e]));
    let b = places.cells@[e].blocks@;
    assert(b[b.index_of(ids.block)] == ids.block);
    e
}

/// **What the table facts of an upload rest on, at one memory**: the batch's tables in the copy,
/// and the words of the block table of the fact's own store, which list the pages that the block
/// was checked with there. `on`: the plan, the store and its block table. `of`: the block and what
/// it was checked for.
proof fn lemma_table_given(
    m: Mem,
    args: Args,
    raw: DeploymentData,
    on: (int, int, SpecTableShape),
    at: (InvocationPlaces, BlockUpload, KvIds, UploadChain),
    of: (Seq<u8>, InvocationCheckInputs),
    words: Seq<u32>,
)
    requires
        0 <= on.1 < at.0.cells@.len() && cells_opened(raw, on.0, at.0.cells@[on.1].at, at.2, at.3)
            && at.3.dev == at.1.dev && at.3.inbox == at.1.part.buffer,
        at.0.requests_param == Some(at.2.reqs.0),
        store_checked(raw, on.0, of.1, on.1, on.2, words) && is_table(on.2, at.2.block),
        block_checked(of.0, of.1),
        of.1.parts == at.0.parts@ && of.1.cells == at.0.cells@ && of.1.requests_param
            == at.0.requests_param,
        at.0.parts@.contains(at.1.part) && block_in(m, args, upload_ends(at.1), of.0),
        args.ints == ints_den(of.1.params) && ints_within(raw, on.0, args),
        buffer_holds_words(m, args, at.2.block, words),
    ensures
        of.1.batch is Some && new_steps_apart_from_older(
            of.1.pages[on.1],
            of.1.batch->0,
            of.1.cells[on.1].at.cells as int,
        ),
        slot_given(
            m,
            args,
            at.2,
            (of.1.pages[on.1], of.1.batch->0, tables_at(of.1.cells[on.1].at, at.1.dev)),
            words,
        ),
        args.ints[ParamId(at.2.token_count_param.0 as nat)] <= of.1.cells[on.1].at.tokens,
        at.2.width * of.1.batch->0.requests@.len() <= words.len(),
        at.2.cells == of.1.cells[on.1].at.cells,
{
    let ((q, e, table), (places, u, ids, c), (block, made)) = (on, at, of);
    let (live, reqs) = (ParamId(ids.token_count_param.0 as nat), ParamId(ids.reqs.0 as nat));
    let ps = raw.plans@[q].frame.params@;
    reveal(store_checked);
    let t = places.cells@[e].at;
    assert(apart_in(raw, q, ids) && cells_placed(raw, q, t, ids, c)) by {
        reveal(cells_opened);
    }
    reveal(cells_placed);
    lemma_upload_table(raw, q, table, ids);
    lemma_cells_in_copy(m, args, u, block, made, e);
    let batch = made.batch->0;
    assert(made.params[ids.reqs.0 as int] == batch.requests@.len() && ids.reqs.0
        < made.params.len()) by {
        reveal(block_checked);
    }
    assert(ids.token_count_param.0 < ps.len() && t.tokens as int
        == ps[ids.token_count_param.0 as int].1) by {
        reveal(tokens_most);
    }
    assert(cache_fits(ids, ps, table));
    assert(ids.reqs.0 < ps.len() && ps[ids.reqs.0 as int].1 <= table.rows);
    lemma_int_within(raw, q, args, ids.token_count_param);
    lemma_int_within(raw, q, args, ids.reqs);
    assert(args.ints.contains_key(live) && args.ints[live] <= ps[ids.token_count_param.0 as int].1);
    assert(args.ints.contains_key(reqs) && args.ints[reqs] <= ps[ids.reqs.0 as int].1);
    assert(batch.requests@.len() <= table.rows);
    vstd::arithmetic::mul::lemma_mul_inequality(
        batch.requests@.len() as int,
        table.rows,
        table.width,
    );
    vstd::arithmetic::mul::lemma_mul_is_commutative(table.width, table.rows);
    vstd::arithmetic::mul::lemma_mul_is_commutative(table.width, batch.requests@.len() as int);
    reveal(slot_given);
}

/// One integer of the arguments is at most the top of its range.
proof fn lemma_int_within(raw: DeploymentData, q: int, args: Args, p: ParamIx)
    requires
        ints_within(raw, q, args),
        p.0 < raw.plans@[q].frame.params@.len(),
    ensures
        args.ints.contains_key(ParamId(p.0 as nat)),
        args.ints[ParamId(p.0 as nat)] <= raw.plans@[q].frame.params@[p.0 as int].1,
{
    reveal(ints_within);
    let x = ParamId(p.0 as nat);
    assert(x.0 < raw.plans@[q].frame.params@.len());
    assert(args.ints.contains_key(x));
}

/// Each integer of the arguments is at most the top of the plan's range for it.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn ints_within(
    raw: DeploymentData,
    q: int,
    args: Args,
) -> bool {
    forall|p: ParamId|
        p.0 < raw.plans@[q].frame.params@.len() ==> #[trigger] args.ints.contains_key(p)
            && args.ints[p] <= raw.plans@[q].frame.params@[p.0 as int].1
}

/// **Every fact that an upload states of the block holds of a memory that has the copied part at
/// both ends**: the facts about staged words by the record check (`uploads_hold`), and those about
/// the block table by the cells and the table's words.
pub(super) proof fn lemma_upload_facts(
    m: Mem,
    args: Args,
    raw: DeploymentData,
    on: (int, Seq<SpecTableShape>),
    us: (Seq<BlockUpload>, int, InvocationPlaces),
    of: (Seq<u8>, InvocationCheckInputs),
    parts: Seq<Option<StepTableUpdate>>,
)
    requires
        uploads_opened(raw, on.0, us.2, us.0) && 0 <= us.1 < us.0.len(),
        uploads_hold(of.0, of.1.params, raw.contracts@, us.0),
        block_checked(of.0, of.1),
        of.1.parts == us.2.parts@ && of.1.cells == us.2.cells@ && of.1.requests_param
            == us.2.requests_param,
        block_in(m, args, upload_ends(us.0[us.1]), of.0),
        args.ints == ints_den(of.1.params) && ints_within(raw, on.0, args),
        // What the block table facts add, store by store. A plan without cells states none.
        stores_on(us.2.cells@, on.1),
        forall|e: int|
            0 <= e < us.2.cells@.len() ==> store_checked(
                raw,
                on.0,
                of.1,
                e,
                #[trigger] on.1[e],
                words_of(parts, e),
            ),
        forall|i: int, e: int|
            0 <= i < us.0[us.1].from@.len() && 0 <= e < us.2.cells@.len() ==> (
            #[trigger] us.0[us.1].from@[i] matches FactFrom::Table(ids) ==> (is_table(
                #[trigger] on.1[e],
                ids.block,
            ) ==> buffer_holds_words(m, args, ids.block, words_of(parts, e)))),
    ensures
        forall|i: int|
            0 <= i < stated(raw.contracts@, us.0[us.1].contract as int).len() ==> fact_in(
                m,
                args,
                #[trigger] stated(raw.contracts@, us.0[us.1].contract as int)[i],
            ),
{
    let u = us.0[us.1];
    let facts = stated(raw.contracts@, u.contract as int);
    reveal(uploads_opened);
    assert(upload_known(raw, on.0, us.2, us.0[us.1]));
    reveal(upload_known);
    let c = choose|c: UploadChain| upload_opened(raw, on.0, us.2, u, c);
    reveal(upload_opened);
    assert forall|i: int| 0 <= i < facts.len() implies fact_in(m, args, #[trigger] facts[i]) by {
        match u.from@[i] {
            FactFrom::Table(ids) => {
                assert(table_ids(raw, on.0, us.2, ids, c) && of_table(facts[i].den(), ids));
                let e = lemma_store_of(raw, on.0, us.2, ids, c, on.1);
                let ws = words_of(parts, e);
                assert(on.1[e] == on.1[e] && buffer_holds_words(m, args, ids.block, ws));
                lemma_table_given(m, args, raw, (on.0, e, on.1[e]), (us.2, u, ids, c), of, ws);
                let cells = (of.1.pages[e], of.1.batch->0, tables_at(of.1.cells[e].at, u.dev));
                if facts[i].den() == kv_fact(ids) {
                    lemma_kv_fact_cells(m, args, ids, cells, ws, facts[i]);
                } else if facts[i].den() == slot_fact(ids, false) {
                    lemma_slot_fact_in(m, args, (ids, false), cells, ws, facts[i]);
                } else {
                    lemma_slot_fact_in(m, args, (ids, true), cells, ws, facts[i]);
                }
            },
            _ => {
                reveal(uploads_hold);
                assert(params_are(of.1.params, args)) by {
                    reveal(params_are);
                }
                assert(upload_holds(
                    of.0,
                    of.1.params,
                    stated(raw.contracts@, us.0[us.1].contract as int),
                    us.0[us.1],
                ));
                reveal(upload_holds);
            },
        }
    }
}

// ---------------------------------------------------------------- What the memories around the
// copy hold
/// **After the copy a memory has the block's part at both ends**: in the slot, which the copy
/// leaves as it is, and in the GPU buffer. `c`: the slot, the destination and the staged bytes.
/// `m`: a memory before the copy and one after it.
pub(in crate::execution_state) proof fn lemma_ends_hold(
    m: (Mem, Mem),
    args: Args,
    u: BlockUpload,
    block: Seq<u8>,
    c: (DevRange, DevRange, Seq<u8>),
)
    requires
        args.base.contains_key(BufferId(u.slot.0 as nat)) && c.0.addr() == args.base[BufferId(
            u.slot.0 as nat,
        )],
        args.base.contains_key(BufferId(u.dev.0 as nat)) && c.1.addr() == args.base[BufferId(
            u.dev.0 as nat,
        )],
        u.part.start <= u.part.end <= block.len() && c.2 == block.subrange(
            u.part.start as int,
            u.part.end as int,
        ),
        c.0.addrs().disjoint(c.1.addrs()),
        holds_at(m.0, c.0@, c.2) && holds_at(m.1, c.1@, c.2) && same_outside(m.0, m.1, c.1.addrs()),
    ensures
        block_in(m.1, args, upload_ends(u), block),
{
    let ends = upload_ends(u);
    reveal(block_in);
    reveal(part_in_memory);
    reveal(holds_at);
    assert(c.0.device() == c.0@.device() && c.0.base() == c.0@.base());
    assert(c.1.device() == c.1@.device() && c.1.base() == c.1@.base());
    assert forall|i: int| 0 <= i < ends.len() implies part_in_memory(
        m.1,
        args,
        #[trigger] ends[i],
        block,
    ) by {
        let (p, r) = (
            ends[i],
            if i == 0 {
                c.1
            } else {
                c.0
            },
        );
        let b = BufferId(p.buffer.0 as nat);
        assert(r.addr() == args.base[b]);
        assert forall|k: int| p.start <= k < p.end implies byte_in(
            m.1,
            addr_plus(args.base[b], k - p.start),
            #[trigger] block[k],
        ) by {
            let x = Addr { device: r.device(), offset: r.base() + (k - p.start) };
            assert(x == addr_plus(args.base[b], k - p.start));
            assert(c.2[k - p.start] == block[k]);
            if i == 0 {
                assert(m.1.bytes[x] == c.2[k - p.start]);
            } else {
                assert(m.0.bytes[x] == c.2[k - p.start]);
                assert(c.0.addrs().contains(x));
                assert(c.1.addrs().complement().contains(x));
            }
        }
    }
}

/// **Words that a memory has, a larger memory has too**: `m` has every byte of the table that `h`
/// has.
pub(super) proof fn lemma_words_carried(h: Mem, m: Mem, args: Args, b: BufferIx, words: Seq<u32>)
    requires
        buffer_holds_words(h, args, b, words),
        args.base.contains_key(BufferId(b.0 as nat)),
        forall|x: Addr| #[trigger]
            h.bytes.contains_key(x) && byte_range(
                args.base[BufferId(b.0 as nat)],
                (4 * words.len()) as nat,
            ).contains(x) ==> m.bytes.contains_key(x) && m.bytes[x] == h.bytes[x],
    ensures
        buffer_holds_words(m, args, b, words),
{
    reveal(buffer_holds_words);
    let a = args.base[BufferId(b.0 as nat)];
    assert forall|i: int| 0 <= i < words.len() implies #[trigger] buffer_word(
        m,
        args,
        b,
        WordKindData::I32,
        i,
    ) == Some(words[i] as int) by {
        assert(buffer_word(h, args, b, WordKindData::I32, i) == Some(words[i] as int));
        lemma_word_of_bytes(h, args, b, WordKindData::I32, i);
        lemma_word_of_bytes(m, args, b, WordKindData::I32, i);
        let x = addr_plus(a, 4 * i);
        assert(word_width(WordKindData::I32.den()) == 4);
        let bs = read_bytes(h, x, 4)->0;
        assert(read_bytes(h, x, 4) is Some && decode_word(WordKindData::I32.den(), bs)
            == words[i] as int);
        assert forall|k: int| 0 <= k < 4 implies #[trigger] m.bytes.contains_key(addr_plus(x, k))
            && m.bytes[addr_plus(x, k)] == bs[k] by {
            assert(h.bytes.contains_key(addr_plus(x, k)));
            assert(byte_range(a, (4 * words.len()) as nat).contains(addr_plus(x, k)));
        }
        lemma_four_read(m, args, b, i, bs);
    }
}

/// **No new step is in a cell of an older one, by the pages that the block was checked with**: the
/// record's batched requests and units are the batch's (`record_batched_requests`), and what it
/// took has no such cell.
pub(super) proof fn lemma_rows_apart(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
)
    requires
        record_batched_requests(step_graph, st, p, w),
        p.taken.leaves && new_cells_apart(p.taken),
    ensures
        new_steps_apart_from_older(p.tables.pages, p.tables.batch, p.tables.cells.cells as int),
{
    let (t, u, batch, c) = (p.taken, p.tables.pages, p.tables.batch, p.tables.cells.cells as int);
    reveal(record_batched_requests);
    reveal(new_steps_apart_from_older);
    reveal(no_new_step);
    assert forall|r: int, y: int|
        0 <= r < batch.requests@.len() && c * u.first_of(r) <= y
            < batch.requests@[r].old implies no_new_step(
        u,
        batch,
        c,
        #[trigger] old_cell(u, c, r, y),
    ) by {
        assert forall|s: int, i: int|
            0 <= s < batch.requests@.len() && 0 <= i
                < batch.requests@[s].count implies #[trigger] cached_position_of_step(
            u,
            s,
            batch.requests@[s],
            c,
            i,
        ) != old_cell(u, c, r, y) by {
            let x = batch.requests@[s].old + i;
            assert(t.requests[s].old == batch.requests@[s].old && t.requests[r].old
                == batch.requests@[r].old);
            // A new step lies after the pages that have left, which hold older ones alone.
            assert(first_listed_page(p.tables, s) * c <= t.requests[s].old);
            lemma_mul_is_commutative(c, u.first_of(r));
            lemma_mul_nonnegative(c, u.first_of(r));
            lemma_page_listed(step_graph, st, p, w, s, x);
            lemma_page_listed(step_graph, st, p, w, r, y);
            let at = StoreCell { store: w.store, unit: u.page_at(s, x / c), cell: x % c };
            assert(t.is_new_step(s, x) && t.lies(s, x, at));
            if cached_position_of_step(u, s, batch.requests@[s], c, i) == old_cell(u, c, r, y) {
                lemma_mod_bound(x, c);
                lemma_mod_bound(y, c);
                lemma_fundamental_div_mod_converse(
                    u.page_at(s, x / c) * c + x % c,
                    c,
                    u.page_at(s, x / c),
                    x % c,
                );
                lemma_fundamental_div_mod_converse(
                    u.page_at(r, y / c) * c + y % c,
                    c,
                    u.page_at(r, y / c),
                    y % c,
                );
                assert(t.lies(r, y, at));
                reveal(new_cells_apart);
                assert(false);
            }
        }
    }
}

/// The unit that the record took for the page of position `x` of batched request `s`, one that the
/// batched request lists, is the page that the block lists.
proof fn lemma_page_listed(
    step_graph: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
    s: int,
    x: int,
)
    requires
        record_batched_requests(step_graph, st, p, w),
        0 <= s < p.tables.batch.requests@.len() && 0 <= x < p.tables.batch.requests@[s].old
            + p.tables.batch.requests@[s].count,
        first_listed_page(p.tables, s) * p.tables.cells.cells <= x,
    ensures
        (p.taken.unit)(w.store, s, x / (p.tables.cells.cells as int)) == p.tables.pages.page_at(
            s,
            x / (p.tables.cells.cells as int),
        ),
        p.tables.pages.page_at(s, x / (p.tables.cells.cells as int)) >= 0,
        (p.taken.cells)(w.store) == p.tables.cells.cells && p.tables.cells.cells > 0,
        s < p.taken.requests.len() && x < p.taken.requests[s].chain.len(),
{
    let c = p.tables.cells.cells as int;
    reveal(record_batched_requests);
    lemma_fundamental_div_mod(x, c);
    lemma_mod_bound(x, c);
    lemma_div_pos_is_pos(x, c);
    lemma_mul_is_commutative(c, x / c);
    assert((x / c) * c <= x);
    assert(first_listed_page(p.tables, s) <= x / c) by {
        vstd::arithmetic::div_mod::lemma_div_is_ordered(first_listed_page(p.tables, s) * c, x, c);
        vstd::arithmetic::div_mod::lemma_div_multiples_vanish(first_listed_page(p.tables, s), c);
        lemma_mul_is_commutative(first_listed_page(p.tables, s), c);
    }
    assert(p.taken.requests[s].old == p.tables.batch.requests@[s].old);
    assert((p.taken.unit)(w.store, s, x / c) == page_of(p.tables, s, x / c));
}

// ---------------------------------------------------------------- The words that a GPU's log left
/// **A byte that entry `w` of the steps' queue staged on GPU `g`, and that every later entry
/// leaves, is in what the log left**, as it was staged.
proof fn lemma_left_has(d: Deployment, r: Run, at: (DeviceId, int), w: int, x: Addr)
    requires
        0 <= w < at.1,
        x.device == at.0,
        stages(r.logs[at.0][w], x) && !off_step_stream(r.logs[at.0][w]),
        forall|m: int| w < m < at.1 ==> leaves(d, r, #[trigger] r.logs[at.0][m], x),
    ensures
        log_left(d, r, at.0, at.1).bytes.contains_key(x),
        log_left(d, r, at.0, at.1).bytes[x] == r.logs[at.0][w]->Op_staged->Some_0.bytes[x],
    decreases at.1,
{
    let (g, n) = (at.0, at.1 - 1);
    if w < n {
        lemma_left_has(d, r, (g, n), w, x);
        assert(leaves(d, r, r.logs[g][n], x));
        lemma_left_leaves(d, r, g, n, x);
    } else {
        lemma_left_staged(d, r, g, n, x);
    }
}

/// Byte `b` of word `i` of the buffer at `a`, four bytes a word.
spec fn word_byte(a: Addr, i: int, b: int) -> Addr {
    addr_plus(a, 4 * i + b)
}

/// Entry `s` staged the four bytes `bs` as word `i` of the buffer at `a`.
// verus-lint: allow(bytes): the four bytes of one staged word
spec fn staged_as(s: Submission, a: Addr, i: int, bs: Seq<u8>) -> bool {
    bs.len() == 4 && forall|b: int|
        0 <= b < 4 ==> stages(s, word_byte(a, i, b)) && s->Op_staged->Some_0.bytes[word_byte(
            a,
            i,
            b,
        )] == #[trigger] bs[b]
}

/// **Word `i` of the buffer at `a` was staged by entry `w`, as `v`, and every later entry before
/// `at.1` leaves it.**
#[verifier::opaque]
spec fn word_staged(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    a: Addr,
    i: int,
    w: int,
    v: u32,
) -> bool {
    &&& 0 <= w < at.1 && !off_step_stream(r.logs[at.0][w])
    &&& exists|bs: Seq<u8>| #[trigger]
        staged_as(r.logs[at.0][w], a, i, bs) && decode_word(WordKindData::I32.den(), bs) == v
    &&& forall|m: int, b: int|
        w < m < at.1 && 0 <= b < 4 ==> leaves(
            d,
            r,
            #[trigger] r.logs[at.0][m],
            #[trigger] word_byte(a, i, b),
        )
}

/// What the log left has a word that was so staged.
proof fn lemma_buffer_untouched(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    args: Args,
    b: BufferIx,
    iw: (int, int),
    v: u32,
)
    requires
        args.base.contains_key(BufferId(b.0 as nat)) && args.base[BufferId(b.0 as nat)].device
            == at.0,
        word_staged(d, r, at, args.base[BufferId(b.0 as nat)], iw.0, iw.1, v),
    ensures
        buffer_word(log_left(d, r, at.0, at.1), args, b, WordKindData::I32, iw.0) == Some(v as int),
{
    let (i, w) = iw;
    let a = args.base[BufferId(b.0 as nat)];
    let m = log_left(d, r, at.0, at.1);
    reveal(word_staged);
    let bs = choose|bs: Seq<u8>| #[trigger]
        staged_as(r.logs[at.0][w], a, i, bs) && decode_word(WordKindData::I32.den(), bs) == v;
    let x = addr_plus(a, 4 * i);
    assert forall|t: int| 0 <= t < 4 implies #[trigger] m.bytes.contains_key(addr_plus(x, t))
        && m.bytes[addr_plus(x, t)] == bs[t] by {
        assert(addr_plus(x, t) == word_byte(a, i, t));
        assert(bs[t] == bs[t]);
        assert forall|n: int| w < n < at.1 implies leaves(
            d,
            r,
            #[trigger] r.logs[at.0][n],
            word_byte(a, i, t),
        ) by {}
        lemma_left_has(d, r, at, w, word_byte(a, i, t));
    }
    lemma_four_read(m, args, b, i, bs);
}

/// If a memory has four bytes at word `i`, the word has their value.
proof fn lemma_four_read(m: Mem, args: Args, b: BufferIx, i: int, bs: Seq<u8>)
    requires
        args.base.contains_key(BufferId(b.0 as nat)) && bs.len() == 4,
        forall|t: int|
            0 <= t < 4 ==> #[trigger] m.bytes.contains_key(
                addr_plus(addr_plus(args.base[BufferId(b.0 as nat)], 4 * i), t),
            ) && m.bytes[addr_plus(addr_plus(args.base[BufferId(b.0 as nat)], 4 * i), t)] == bs[t],
    ensures
        buffer_word(m, args, b, WordKindData::I32, i) == Some(
            decode_word(WordKindData::I32.den(), bs),
        ),
{
    let x = addr_plus(args.base[BufferId(b.0 as nat)], 4 * i);
    lemma_word_of_bytes(m, args, b, WordKindData::I32, i);
    assert(word_width(WordKindData::I32.den()) == 4);
    let read = read_bytes(m, x, 4);
    assert(read is Some);
    assert forall|t: int| 0 <= t < 4 implies #[trigger] read->0[t] == bs[t] by {
        assert(m.bytes.contains_key(addr_plus(x, t)));
    }
    assert(read->0 =~= bs);
}

// ---------------------------------------------------------------- Which run a word of the table is
// from
/// The updates of a table of `len` words, `width` words a row, follow one another: the first sends
/// the whole table, and each later one starts from the words that the one before it left.
#[verifier::opaque]
spec fn updates_chained(us: Seq<TableUpdate>, width: int, len: int) -> bool {
    &&& 0 < width
    &&& forall|h: int|
        0 <= h < us.len() ==> update_of(#[trigger] us[h]) && us[h].width == width
            && us[h].after.len() == len && (us[h].held <==> h > 0) && (h > 0 ==> us[h].before
            == us[h - 1].after)
}

/// Of the runs in the first `h + 1` updates, run `o` is the last that has word `i`: no other run of
/// its update has it, and no run of a later update.
#[verifier::opaque]
spec fn last_run(us: Seq<TableUpdate>, width: int, h: int, i: int, o: (int, int)) -> bool {
    &&& 0 <= o.0 <= h && 0 <= o.1 < us[o.0].sent.len()
    &&& in_run(us[o.0].sent[o.1], width, i) && us[o.0].after[i] == us[h].after[i]
    &&& forall|h2: int, j2: int|
        o.0 <= h2 <= h && 0 <= j2 < us[h2].sent.len() && !(h2 == o.0 && j2 == o.1) ==> !in_run(
            #[trigger] us[h2].sent[j2],
            width,
            i,
        )
}

/// **Every word of the table is from some run**: the last one that has it, in this update or an
/// earlier one, and the word has that run's value.
proof fn lemma_last_run(us: Seq<TableUpdate>, width: int, len: int, h: int, i: int) -> (o: (
    int,
    int,
))
    requires
        updates_chained(us, width, len),
        0 <= h < us.len() && 0 <= i < len,
    ensures
        last_run(us, width, h, i, o),
    decreases h,
{
    reveal(updates_chained);
    reveal(last_run);
    reveal(in_runs);
    let u = us[h];
    assert(update_of(u));
    reveal(update_of);
    let n = u.sent.len() as int;
    if in_runs(u.sent, width, n, i) {
        let x = choose|x: int|
            0 <= x < n && x < u.sent.len() && in_run(#[trigger] u.sent[x], width, i);
        assert forall|j: int| 0 <= j < u.sent.len() && j != x implies !in_run(
            #[trigger] u.sent[j],
            width,
            i,
        ) by {
            lemma_one_run(
                u,
                width,
                if j < x {
                    (j, x)
                } else {
                    (x, j)
                },
                i,
            );
        }
        (h, x)
    } else {
        assert(u.held && u.after[i] == u.before[i]);
        let o = lemma_last_run(us, width, len, h - 1, i);
        assert forall|h2: int, j2: int|
            o.0 <= h2 <= h && 0 <= j2 < us[h2].sent.len() && !(h2 == o.0 && j2
                == o.1) implies !in_run(#[trigger] us[h2].sent[j2], width, i) by {
            if h2 == h && in_run(us[h2].sent[j2], width, i) {
                assert(in_runs(u.sent, width, n, i));
            }
        }
        o
    }
}

/// No word is in two runs of one update.
proof fn lemma_one_run(u: TableUpdate, width: int, x: (int, int), i: int)
    requires
        update_of(u) && 0 < width,
        0 <= x.0 < x.1 < u.sent.len(),
    ensures
        !(in_run(u.sent[x.0], width, i) && in_run(u.sent[x.1], width, i)),
{
    reveal(update_of);
    let (a, b) = (u.sent[x.0], u.sent[x.1]);
    assert(a.spec_first_row() + a.spec_row_count() <= b.spec_first_row());
    vstd::arithmetic::mul::lemma_mul_inequality(
        a.spec_first_row() + a.spec_row_count(),
        b.spec_first_row(),
        width,
    );
    vstd::arithmetic::mul::lemma_mul_is_distributive_add(
        width,
        a.spec_first_row(),
        a.spec_row_count(),
    );
    vstd::arithmetic::mul::lemma_mul_is_commutative(width, a.spec_first_row() + a.spec_row_count());
    vstd::arithmetic::mul::lemma_mul_is_commutative(width, b.spec_first_row());
}

/// What the walk over one GPU's log reads: the updates in order, the token record that follows
/// each, and the table on that GPU.
ghost struct TableLog {
    /// The updates. The last one is this step's.
    us: Seq<TableUpdate>,
    /// For each update, the token record that follows it.
    ks: Seq<int>,
    /// For each update, its first record. Its runs have one record each from there on.
    fs: Seq<int>,
    /// How many words a row of the table has.
    width: int,
    /// How many words the table has.
    len: int,
    /// The table's first byte.
    base: Addr,
    /// The upload of each run.
    up: spec_fn((int, int)) -> EventRef,
}

impl TableLog {
    /// The record of run `o.1` of update `o.0`.
    spec fn rec(self, o: (int, int)) -> int {
        self.fs[o.0] + o.1
    }

    /// Run `o` is one of the updates'.
    spec fn has(self, o: (int, int)) -> bool {
        0 <= o.0 < self.us.len() && 0 <= o.1 < self.us[o.0].sent.len()
    }

    /// The first byte of run `o`'s place.
    spec fn place(self, o: (int, int)) -> Addr {
        addr_plus(self.base, 4 * (self.width * self.us[o.0].sent[o.1].spec_first_row()))
    }
}

/// Entry `m` of `g`'s log, on the steps' queue, staged run `o` at its place, and nothing else.
#[verifier::opaque]
spec fn run_entry(r: Run, g: DeviceId, m: int, t: TableLog, o: (int, int)) -> bool {
    let (s, bytes) = (r.logs[g][m], t.us[o.0].sent[o.1].spec_bytes());
    &&& t.has(o) && s is Op && s->Op_staged is Some && s->Op_at == (t.up)(o) && !off_step_stream(s)
    &&& forall|x: Addr| #[trigger]
        s->Op_staged->Some_0.bytes.contains_key(x) <==> byte_range(
            t.place(o),
            bytes.len(),
        ).contains(x)
    &&& forall|k: int|
        0 <= k < bytes.len() ==> s->Op_staged->Some_0.bytes[addr_plus(t.place(o), k)]
            == #[trigger] bytes[k]
}

/// Entry `m` leaves every byte of the table as it is.
#[verifier::opaque]
spec fn entry_misses(d: Deployment, r: Run, g: DeviceId, m: int, t: TableLog) -> bool {
    forall|x: Addr| #[trigger]
        byte_range(t.base, (4 * t.len) as nat).contains(x) ==> leaves(d, r, r.logs[g][m], x)
}

/// **The GPU's log and the updates**: before entry `at.1` there is an entry for each run, which
/// staged the run at its place. Each entry after a run's leaves the table as it is, or is that of a
/// later record's run.
#[verifier::opaque]
spec fn table_log(d: Deployment, r: Run, at: (DeviceId, int), t: TableLog) -> bool {
    &&& t.us.len() > 0 && t.ks.len() == t.us.len() && t.fs.len() == t.us.len() && updates_chained(
        t.us,
        t.width,
        t.len,
    ) && t.base.device == at.0
    &&& forall|h: int, l: int| 0 <= h < l < t.us.len() ==> #[trigger] t.ks[h] < #[trigger] t.fs[l]
    &&& forall|h: int| 0 <= h < t.us.len() ==> #[trigger] t.fs[h] + t.us[h].sent.len() <= t.ks[h]
    &&& forall|o: (int, int)| #[trigger]
        t.has(o) ==> exists|w: int| 0 <= w < at.1 && #[trigger] run_entry(r, at.0, w, t, o)
    &&& forall|w: int, o: (int, int), m: int|
        0 <= w < m < at.1 && #[trigger] run_entry(r, at.0, w, t, o) ==> #[trigger] entry_misses(
            d,
            r,
            at.0,
            m,
            t,
        ) || exists|o2: (int, int)| #[trigger] run_entry(r, at.0, m, t, o2) && t.rec(o) < t.rec(o2)
}

/// The run of a later record is of a later update, or a later run of the same update.
proof fn lemma_later_run(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    t: TableLog,
    o: (int, int),
    o2: (int, int),
)
    requires
        table_log(d, r, at, t),
        t.has(o) && t.has(o2) && t.rec(o) < t.rec(o2),
    ensures
        o.0 <= o2.0 && o != o2,
{
    reveal(table_log);
    if o2.0 < o.0 {
        assert(t.ks[o2.0] < t.fs[o.0] && t.fs[o2.0] + t.us[o2.0].sent.len() <= t.ks[o2.0]);
    }
}

/// Byte `k` of a run, where its entry staged it.
proof fn lemma_run_byte(r: Run, at: (DeviceId, int), t: TableLog, o: (int, int), k: int)
    requires
        run_entry(r, at.0, at.1, t, o),
        0 <= k < t.us[o.0].sent[o.1].spec_bytes().len(),
    ensures
        stages(r.logs[at.0][at.1], addr_plus(t.place(o), k)),
        r.logs[at.0][at.1]->Op_staged->Some_0.bytes[addr_plus(t.place(o), k)]
            == t.us[o.0].sent[o.1].spec_bytes()[k],
{
    let (s, bytes, a) = (r.logs[at.0][at.1], t.us[o.0].sent[o.1].spec_bytes(), t.place(o));
    reveal(run_entry);
    assert(byte_range(a, bytes.len()).contains(addr_plus(a, k)));
    assert(s->Op_staged->Some_0.bytes.contains_key(addr_plus(a, k)));
    assert(s->Op_staged->Some_0.bytes[addr_plus(a, k)] == bytes[k]);
}

/// Word `i` of the table was staged by the entry of the last run that has it, and every later entry
/// leaves it.
proof fn lemma_run_word(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    t: TableLog,
    i: int,
    o: (int, int),
    w: int,
)
    requires
        table_log(d, r, at, t),
        0 <= i < t.len,
        last_run(t.us, t.width, t.us.len() - 1, i, o),
        0 <= w < at.1 && run_entry(r, at.0, w, t, o),
    ensures
        word_staged(d, r, at, t.base, i, w, t.us.last().after[i]),
{
    let run = t.us[o.0].sent[o.1];
    let (first, count) = (t.width * run.spec_first_row(), t.width * run.spec_row_count());
    let k = i - first;
    assert(0 <= o.0 < t.us.len() && in_run(run, t.width, i) && t.us[o.0].after[i]
        == t.us.last().after[i] && t.has(o)) by {
        reveal(last_run);
    }
    assert(holds_words(run.spec_bytes(), first, count, t.us[o.0].after)) by {
        reveal(table_log);
        reveal(updates_chained);
        reveal(update_of);
        assert(update_of(t.us[o.0]) && run_right(
            t.us[o.0].sent[o.1],
            t.us[o.0].width,
            t.us[o.0].after,
        ));
    }
    let bs = run.spec_bytes().subrange(4 * k, 4 * k + 4);
    assert(run.spec_bytes().len() == 4 * count && decode_word(WordKindData::I32.den(), bs)
        == t.us[o.0].after[first + k]) by {
        reveal(holds_words);
    }
    assert(staged_as(r.logs[at.0][w], t.base, i, bs)) by {
        assert forall|b: int| 0 <= b < 4 implies stages(r.logs[at.0][w], word_byte(t.base, i, b))
            && r.logs[at.0][w]->Op_staged->Some_0.bytes[word_byte(t.base, i, b)]
            == #[trigger] bs[b] by {
            lemma_run_byte(r, (at.0, w), t, o, 4 * k + b);
            assert(word_byte(t.base, i, b) == addr_plus(t.place(o), 4 * k + b));
            assert(bs[b] == run.spec_bytes()[4 * k + b]);
        }
    }
    assert forall|m: int, b: int| w < m < at.1 && 0 <= b < 4 implies leaves(
        d,
        r,
        #[trigger] r.logs[at.0][m],
        #[trigger] word_byte(t.base, i, b),
    ) by {
        lemma_entry_leaves(d, r, at, t, (i, b), o, (w, m));
    }
    assert(!off_step_stream(r.logs[at.0][w])) by {
        reveal(run_entry);
    }
    reveal(word_staged);
}

/// An entry after that of the last run that has word `i` leaves each byte of the word as it is.
proof fn lemma_entry_leaves(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    t: TableLog,
    ib: (int, int),
    o: (int, int),
    wm: (int, int),
)
    requires
        table_log(d, r, at, t),
        0 <= ib.0 < t.len && 0 <= ib.1 < 4,
        last_run(t.us, t.width, t.us.len() - 1, ib.0, o),
        0 <= wm.0 < wm.1 < at.1 && run_entry(r, at.0, wm.0, t, o),
    ensures
        leaves(d, r, r.logs[at.0][wm.1], word_byte(t.base, ib.0, ib.1)),
{
    let (i, b) = ib;
    let (w, m) = wm;
    let x = word_byte(t.base, i, b);
    if entry_misses(d, r, at.0, m, t) {
        reveal(entry_misses);
        assert(byte_range(t.base, (4 * t.len) as nat).contains(x));
    } else {
        assert(exists|o2: (int, int)| #[trigger]
            run_entry(r, at.0, m, t, o2) && t.rec(o) < t.rec(o2)) by {
            reveal(table_log);
        }
        let o2 = choose|o2: (int, int)| #[trigger]
            run_entry(r, at.0, m, t, o2) && t.rec(o) < t.rec(o2);
        assert(t.has(o) && t.has(o2)) by {
            reveal(run_entry);
        }
        lemma_later_run(d, r, at, t, o, o2);
        let run = t.us[o2.0].sent[o2.1];
        assert(!in_run(run, t.width, i)) by {
            reveal(last_run);
        }
        assert(run.spec_bytes().len() == 4 * (t.width * run.spec_row_count())) by {
            reveal(table_log);
            reveal(updates_chained);
            reveal(update_of);
            assert(update_of(t.us[o2.0]) && run_right(
                t.us[o2.0].sent[o2.1],
                t.us[o2.0].width,
                t.us[o2.0].after,
            ));
            reveal(holds_words);
        }
        reveal(run_entry);
        assert(!byte_range(t.place(o2), run.spec_bytes().len()).contains(x));
    }
}

/// **The log left the words after the last update in the table.**
proof fn lemma_log_words(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    t: TableLog,
    args: Args,
    b: BufferIx,
)
    requires
        table_log(d, r, at, t),
        args.base.contains_key(BufferId(b.0 as nat)) && args.base[BufferId(b.0 as nat)] == t.base,
    ensures
        buffer_holds_words(log_left(d, r, at.0, at.1), args, b, t.us.last().after),
{
    let n = t.us.len() - 1;
    assert(0 <= n && t.us.last().after.len() == t.len && updates_chained(t.us, t.width, t.len)
        && t.base.device == at.0) by {
        reveal(table_log);
        reveal(updates_chained);
        assert(t.us[n].after.len() == t.len);
    }
    reveal(buffer_holds_words);
    assert forall|i: int| 0 <= i < t.us.last().after.len() implies #[trigger] buffer_word(
        log_left(d, r, at.0, at.1),
        args,
        b,
        WordKindData::I32,
        i,
    ) == Some(t.us.last().after[i] as int) by {
        let o = lemma_last_run(t.us, t.width, t.len, n, i);
        assert(t.has(o)) by {
            reveal(last_run);
        }
        assert(exists|w: int| 0 <= w < at.1 && #[trigger] run_entry(r, at.0, w, t, o)) by {
            reveal(table_log);
        }
        let w = choose|w: int| 0 <= w < at.1 && #[trigger] run_entry(r, at.0, w, t, o);
        lemma_run_word(d, r, at, t, i, o, w);
        lemma_buffer_untouched(d, r, at, args, b, (i, w), t.us.last().after[i]);
    }
}

/// **Named premise: an integer entry fact of some plan reads the table's buffer**, so the buffer
/// has one address in every record. Verified startup's check of the plans gives it
/// (`tables_stated`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn table_read(raw: DeploymentData, b: BufferIx) -> bool {
    exists|q: int, x: int| 0 <= q < raw.plans@.len() && #[trigger] entry_word_buffer(raw, q, x, b.0)
}

/// Event `e` of plan `q` writes in a buffer that is on no host. An upload does so, and a copy that
/// brings bytes to the host does not.
// verus-lint: allow(no-new-open-spec): a clause of the core's `is_upload`, named
pub(in crate::execution_state) open spec fn writes_off_host(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
) -> bool {
    exists|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) && !is_host(
            d.devices,
            buffer_device(d.plans[q as int].frame, b),
        )
}

/// An upload writes in a buffer that is on no host.
pub(in crate::execution_state) proof fn lemma_upload_off_host(d: Deployment, r: Run, e: EventRef)
    requires
        is_upload(d, r, e),
    ensures
        writes_off_host(d, r.invocations[e.step as int].plan, event_of(d, r, e)),
{
    reveal(is_upload);
}

/// **Named premise: a copy to a GPU asks nothing before it**, in every plan that is neither an
/// update plan nor the load. `uploads_opened` gives it (`copies_ask_nothing`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn copies_ask_none<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
) -> bool {
    forall|v: int, u: int|
        0 <= v < d.plans.len() && v != p.opened.1.load_plan && !(
        p.opened.0.spec_plans()[v].spec_plan_invocation_kind() is Update) && 0 <= u
            < d.plans[v].units.len() ==> {
            let e = (#[trigger] contract_of(d, v as nat, u)).events[0];
            contract_of(d, v as nat, u).events.len() > 0 && e.launches.len() > 0
                && e.launches[0].peer is Some && writes_off_host(d, v as nat, e) ==> e.int_pre.len()
                == 0
        }
}

} // verus!
