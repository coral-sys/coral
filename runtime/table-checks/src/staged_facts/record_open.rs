//! **Where a record's tables lie, from the plan, found once for each plan when the session opens**
//! (`open_places`). The record check judges a block at places that must be the plan's; otherwise it
//! would prove nothing of the plan's facts. The writer, which the check judges, never gives them.
//! What is found is stated in the plan's own terms:
//!
//! - the parts: each is an inbox of the plan, a host buffer that no event writes, and is as long as
//!   its buffer;
//! - the cells: the starts, lengths and slots that the cache write's `Apart` fact names on a device
//!   (`read_kv_ids`), at the same words of the inbox that the plan's copies make equal to the
//!   device's (the upload gives the word pairs from a slot, the fill those from the inbox). The
//!   device block and the slot are written by those copies alone, the device block is as long as
//!   the inbox, and its upload comes before every event that states a cache fact over it.
use super::apart_kv::{read_kv_ids, may_name_slots, KvIds};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{proposals::proposes, kept_cache_writes::names_slots};
use coral_plan_dataflow::proposals::proposes_x;
use super::record_cells::{CellTables, WindowAt};
use super::record_check::{InboxPart, InvocationPlaces, StoreCells};
use super::record_exits::{open_count, open_picks};
use super::record_open_aux_inputs::open_aux_inputs;
#[cfg(verus_keep_ghost)]
use super::{record_aux_inputs::aux_inputs_opened, record_open_groups::tables_in};
use super::record_open_feed::open_feed;
use super::rows_param::open_requests_param;
use super::whole_write::{check_reads_whole, check_writes_whole};
use super::exit_lens::{open_entry_lens, open_exit_lens};
use coral_collections::ragged::Ragged;
use coral_plan_devices::copy::check_is_host;

use coral_plan_devices::copy::host::pair_of;

use coral_plan_ir::data::{kind_width, AssertData, ContractData, DeploymentData};
use coral_plan_dataflow::kept_covers::paged_x;
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;

use coral_plan_units::paged_read::TableAt;
use vstd::prelude::*;
use super::copy_chains::{open_staged_copy, CopyChains, CopyFault};
use coral_plan_analysis::event_tiles::EventTiles;
use coral_plan_verifier::only_upload::find_one_writer;
use coral_plan_verifier::staged_copy::StagedCopy;
use coral_plan_verifier::const_len::find_const_len;
use coral_plan_ir::plugin::links::is_client_leaf_exec;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_ir::data::ViewData,
    coral_plan_dataflow::kept_covers::paged,
    super::apart_kv::kv_fact,
    super::record_exits::{exits_counted, exits_picked},
    super::record_open_feed::feed_opened,
    super::rows_param::batched_requests_named,
    super::exit_lens::{paged_entries_read_stores, exits_read_cache_lengths},
    coral_plan_devices::copy::lemma_upload_off_host,
    coral_plan_ir::facts::pair_den,
    coral_plan_verifier::only_upload::never_written,
    coral_plan_verifier::staged_copy::staged_copy,
    super::whole_write::{lemma_whole_unit, reads_whole, writes_whole},
    vstd::arithmetic::mul::lemma_mul_nonnegative,
    coral_plan_verifier::const_len::const_len,
    coral_plan_ir::data::FrameData,
    coral_spec::execution::memory::{word_width, BufferId, MemAssert},
};

pub use fault::PlanPlacesFault;

/// Why a plan's places are refused at open, in a module of its own: Verus generates accessors for
/// its data variants.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why `open_places` refused a plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlanPlacesFault {
    /// Two cache facts name one block table and different starts, lengths, slots, kinds or
    /// sizes (up to each rank's device buffer): one store of pages has one place for them. Or
    /// two stores have pages of different sizes, or an upload states a cache fact over cells
    /// that no event of the plan has.
    CellsDiffer,
    /// The starts, lengths, slots and first pages do not share one device buffer.
    CellsSplit,
    /// No event writes the device buffer, or its upload does not write it from its first byte.
    NoChain,
    /// A table lies past the bytes that the copy moves.
    PastPairs,
    /// The device block's one writer is no upload of whole words from the first byte of a slot, or
    /// another event writes it too.
    Writers,
    /// The length of an inbox, a slot or a device block is not a constant of the frame, or not the
    /// copy's. Or the upload does not write the whole device block, or the fill the whole slot.
    Length,
    /// The slot does not lie on a host.
    SlotRow,
    /// The upload does not read the whole slot and nothing else, or the slot's one writer is not an
    /// earlier copy of as many bytes from a buffer that no event writes, which states the slot
    /// equal to that inbox, both ways.
    Fill,
    /// An event states a cache fact over a device block that is not uploaded yet.
    ApartBeforeUpload,
    /// The inbox of the cells' tables is no part of the block (it does not lie on a host).
    CellsOutside,
    /// A parameter that the cells' sizes come from has no range in the frame, or one past 32
    /// bits; or the number of cells in a page is not positive or does not fit 32 bits.
    Sizes,
    /// An `Apart` fact names the cached positions of a write (`names_slots`) and does not have
    /// the cache write's form (`read_kv_ids` does not know it).
    UnknownApart,
    /// Two facts keyed by the batched request (cache facts by their bound on the requests,
    /// entry and exit facts by `1 * dim(r)`) bound it by different parameters, or one of them
    /// bounds it by no parameter (`open_requests_param`).
    RequestsParam,
    /// An exit fact that names batch tokens reads its token index neither as `pt[0]` nor as one
    /// pick table's word at entry `pt[0]`, or two such exit facts disagree (`open_picks`), or,
    /// with a pick table, they do not count their outputs by one parameter (`open_count`).
    ExitIndex,
    /// A paged exit fact's length guard is not over the lengths table of a cache fact on its
    /// device, or its batched request is not bounded by the requests parameter
    /// (`open_exit_lens`).
    ExitLens,
    /// A paged entry fact's guard on the old cached positions is not over the cells' lengths
    /// and starts tables, of their kind (`open_entry_lens`). Or, where old pages may leave, an
    /// entry or exit fact about kept pages holds no request.
    EntryLens,
    /// An upload of a plan whose records run steps takes no part of the block, or has no word pair
    /// to say what it copies (`open_uploads`).
    UploadApart,
    /// An upload states a cache fact that no event of the plan asks for, over another page
    /// table or by another width, or with another bound on the requests than that of the plan's
    /// batched requests (`open_uploads`).
    UploadTable,
    /// This unit's copy with a host asks for a fact before it runs (`open_uploads`). If no
    /// memory met that fact, the statement of what the plan never writes would say nothing of
    /// this copy.
    UploadAsks { unit: usize },
    /// An upload states a fact that reads a word it does not stage, and that is not one of the
    /// cache write's three over the page table (`open_uploads`): nothing would show that it
    /// holds.
    UploadFact,
    /// A port that reads kept outputs does not count its members and name them by one i32 word
    /// for each batch token. A plan with only one of the two tables is refused here
    /// (`open_feed`).
    FeedForm,
    /// A table of the feed is in no part of the block and no copy fills it from one before the
    /// unit, or two units read it from two places.
    FeedPlace,
    /// A port that reads an auxiliary input of a request does not count its members and name
    /// its unit by one i32 word for each batch token. Or the ports of the plan read two kinds,
    /// a table of theirs is in no part of the block, or two units read it from two places
    /// (`open_aux_inputs`).
    ValueTables,
    /// The same for the words by which batch tokens are computed together: the end of a token's
    /// group, its request and its position. Or a plan that has them also has a unit for tokens
    /// that are each alone in their group.
    GroupTables,
    /// This entry fact, by its place among the plan's, names a value by other words than those
    /// that the plan's ports read, or a value of another kind, or more batch tokens than the
    /// tables have (`kept_values_kind::reads_value_tables`).
    ValueFact(usize),
    /// A plan has a port that reads kept outputs and no entry fact about them, or the reverse,
    /// or the facts do not count their entries by one parameter.
    FeedKept,
}

} // verus!
}

verus! {

/// **Copy `c` brings a part of the block to a device block, whole**: it is plan `q`'s
/// (`staged_copy`), to the device block's first byte, and the device block is as long as the part.
/// The upload reads the whole slot and writes the whole device block (`writes_whole`). The fill
/// states that the slot equals the inbox (`fill_states`) and writes the whole slot, on a host
/// (`slot_whole`). The device block and the inbox are as long as the copy, a constant of the frame.
#[verifier::opaque]
pub open spec fn part_copy(d: DeploymentData, q: int, c: StagedCopy) -> bool {
    let k = d.contracts@[d.plans@[q].units@[c.upload as int].contract.0 as int];
    &&& staged_copy(d, q, c) && c.first is None && c.dst_len == c.len
    &&& writes_whole(k, c.dst, c.len as int) && reads_whole(k, c.slot, c.len as int)
    &&& fill_states(d, q, c.fill as int, c.slot, c.inbox, c.len as int / 4)
    &&& slot_whole(d, q, c.fill as int, c.slot, c.len as int)
    &&& const_len(d.plans@[q].frame, c.dst.0 as int, c.len as int) && const_len(
        d.plans@[q].frame,
        c.inbox.0 as int,
        c.len as int,
    )
}

/// **The device block of a part's copy lies on a listed device that is no host.**
pub proof fn lemma_part_off_host(d: DeploymentData, q: int, c: StagedCopy)
    requires
        part_copy(d, q, c),
    ensures
        ({
            let f = d.plans@[q].frame;
            &&& c.dst.0 < f.buffers@.len() && f.buffers@[c.dst.0 as int].alloc < f.allocs@.len()
            &&& f.allocs@[f.buffers@[c.dst.0 as int].alloc as int].device < d.devices@.len()
            &&& !(
            d.devices@[f.allocs@[f.buffers@[c.dst.0 as int].alloc as int].device as int].kind is Host)
        }),
{
    reveal(part_copy);
    reveal(staged_copy);
    let k = d.contracts@[d.plans@[q].units@[c.upload as int].contract.0 as int];
    let (w, u) = lemma_upload_off_host(d.devices@, d.plans@[q].frame, k);
    lemma_whole_unit(k, c.dst, c.len as int, w, u);
}

/// Unit `u` of plan `q` is a host's fill of slot `slot` from `inbox`: its one event has no entry
/// fact and states that the two are equal over their first `n` words, the pair both ways.
#[verifier::opaque]
pub open spec fn fill_states(
    d: DeploymentData,
    q: int,
    u: int,
    slot: BufferIx,
    inbox: BufferIx,
    n: int,
) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    &&& 0 <= u < d.plans@[q].units@.len() && k.events@.len() == 1 && k.events@[0].int_pre@.len()
        == 0
    &&& exists|i: int|
        0 <= i < k.events@[0].int_post@.len() && (#[trigger] k.events@[0].int_post@[i]).den()
            == pair_den(slot, inbox, n)
    &&& exists|i: int|
        0 <= i < k.events@[0].int_post@.len() && (#[trigger] k.events@[0].int_post@[i]).den()
            == pair_den(inbox, slot, n)
}

/// Slot `slot` lies on a host, is `len` bytes long, more than none, and unit `u` of plan `q` writes
/// it whole.
#[verifier::opaque]
pub open spec fn slot_whole(d: DeploymentData, q: int, u: int, slot: BufferIx, len: int) -> bool {
    &&& on_host(d, d.plans@[q].frame, slot.0 as int) && const_len(
        d.plans@[q].frame,
        slot.0 as int,
        len,
    ) && 0 < len
    &&& writes_whole(d.contracts@[d.plans@[q].units@[u].contract.0 as int], slot, len)
}

/// The upload `by` comes before event `j` of unit `u`.
// verus-lint: allow(no-new-open-spec): one comparison of two places, compared whole
pub open spec fn stands_before(by: (usize, usize), u: int, j: int) -> bool {
    by.0 < u || (by.0 == u && by.1 < j)
}

/// `t` has as many batch tokens as parameter `p` of plan `q` counts at the most.
// verus-lint: allow(no-new-open-spec): one parameter's upper end, compared whole
pub open spec fn tokens_most(d: DeploymentData, q: int, t: CellTables, p: u64) -> bool {
    p < d.plans@[q].frame.params@.len() && t.tokens as int == d.plans@[q].frame.params@[p as int].1
}

/// Plan `q` states the cache fact with ids `ids` in some unit's entry facts.
#[verifier::opaque]
pub open spec fn apart_in(d: DeploymentData, q: int, ids: KvIds) -> bool {
    let p = d.plans@[q];
    exists|u: int, j: int, i: int|
        0 <= u < p.units@.len() && 0 <= j
            < d.contracts@[p.units@[u].contract.0 as int].events@.len() && 0 <= i
            < d.contracts@[p.units@[u].contract.0 as int].events@[j].int_pre@.len() && (
        #[trigger] d.contracts@[p.units@[u].contract.0 as int].events@[j].int_pre@[i]).den()
            == kv_fact(ids)
}

/// `count` words of `kind` from word `at` lie in the first `len` bytes.
// verus-lint: allow(no-new-open-spec): one inequality, compared whole
pub open spec fn within_copy(at: int, count: int, kind: WordKindData, len: int) -> bool {
    0 <= at && 0 <= count && (at + count) * word_width(kind.den()) <= len
}

/// The tables of the cache fact with ids `ids` lie on device block `c.dst`, and each place of `t`
/// is the same table at the same word of the copy's inbox, inside the copied bytes, with the sizes
/// of the plan.
#[verifier::opaque]
pub open spec fn cells_placed(
    d: DeploymentData,
    q: int,
    t: CellTables,
    ids: KvIds,
    c: StagedCopy,
) -> bool {
    &&& ids.starts.buf == c.dst.0 && ids.lens.buf == c.dst.0 && ids.slots.buf == c.dst.0
    &&& match (ids.first, t.window) {
        (None, None) => true,
        (Some(f), Some(w)) => {
            &&& f.buf == c.dst.0 && w.first == TableAt { buf: c.inbox.0, at: f.at }
            &&& within_copy(f.at as int, t.requests as int, ids.kind, c.len as int)
        },
        _ => false,
    }
    &&& t.starts == TableAt { buf: c.inbox.0, at: ids.starts.at } && t.lens == TableAt {
        buf: c.inbox.0,
        at: ids.lens.at,
    }
    &&& t.slots == TableAt { buf: c.inbox.0, at: ids.slots.at }
    &&& t.kind == ids.kind && t.slot_kind == ids.slot_kind && t.cells as int == ids.cells
    &&& tokens_most(d, q, t, ids.token_count_param.0)
    &&& within_copy(ids.starts.at as int, t.requests + 1, ids.kind, c.len as int)
    &&& within_copy(ids.lens.at as int, t.requests as int, ids.kind, c.len as int)
    &&& within_copy(ids.slots.at as int, t.tokens as int, ids.slot_kind, c.len as int)
}

/// **The cells' places are the plan's**: the cache fact `ids` is stated, and its tables lie at `t`
/// by a chain of the plan's copies.
#[verifier::opaque]
pub open spec fn cells_opened(
    d: DeploymentData,
    q: int,
    t: CellTables,
    ids: KvIds,
    c: StagedCopy,
) -> bool {
    apart_in(d, q, ids) && part_copy(d, q, c) && cells_placed(d, q, t, ids, c)
}

/// Contract `k`'s first event states the word pair `(x, y, n)`.
fn states_pair(k: &ContractData, x: BufferIx, y: BufferIx, n: i64) -> (r: bool)
    requires
        k.events@.len() > 0,
    ensures
        r ==> exists|i: int|
            0 <= i < k.events@[0].int_post@.len() && (#[trigger] k.events@[0].int_post@[i]).den()
                == pair_den(x, y, n as int),
{
    let post = &k.events[0].int_post;
    let mut i: usize = 0;
    while i < post.len()
        invariant
            k.events@.len() > 0,
            *post == k.events@[0].int_post,
            i <= post@.len(),
        decreases post@.len() - i,
    {
        if let Some((a, b, m)) = pair_of(&post[i]) {
            if a.0 == x.0 && b.0 == y.0 && m == n {
                assert(k.events@[0].int_post@[i as int].den() == pair_den(x, y, n as int));
                return true;
            }
        }
        i += 1;
    }
    false
}

/// `fill_states`, decided.
pub fn check_fill_states(
    d: &DeploymentData,
    q: usize,
    u: usize,
    slot: BufferIx,
    inbox: BufferIx,
    n: i64,
) -> (r: bool)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
    ensures
        r ==> fill_states(*d, q as int, u as int, slot, inbox, n as int),
{
    proof {
        coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        reveal(fill_states);
    }
    let c = d.plans[q].units[u].contract.0;
    let nk = d.contracts.len();
    assert(c < nk as u64);
    let k = &d.contracts[c as usize];
    k.events.len() == 1 && k.events[0].int_pre.is_empty() && states_pair(k, slot, inbox, n)
        && states_pair(k, inbox, slot, n)
}

/// `slot_whole`, decided; refused by name.
pub fn check_slot_whole(d: &DeploymentData, q: usize, u: usize, slot: BufferIx, len: usize) -> (r:
    Result<(), PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
    ensures
        r is Ok ==> slot_whole(*d, q as int, u as int, slot, len as int),
{
    proof {
        coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        reveal(slot_whole);
    }
    let f = &d.plans[q].frame;
    if slot.0 >= f.buffers.len() as u64 || f.buffers[slot.0 as usize].alloc
        >= f.allocs.len() as u64 {
        return Err(PlanPlacesFault::Length);
    }
    if !check_is_host(
        d.devices.as_slice(),
        f.allocs[f.buffers[slot.0 as usize].alloc as usize].device,
    ) {
        return Err(PlanPlacesFault::SlotRow);
    }
    let c = d.plans[q].units[u].contract.0;
    let nk = d.contracts.len();
    assert(c < nk as u64);
    match find_const_len(f, slot.0 as usize) {
        Some(n) if n == len && 0 < len && check_writes_whole(
            &d.contracts[c as usize],
            slot,
            len,
        ) => Ok(()),
        _ => Err(PlanPlacesFault::Length),
    }
}

/// **The copy of a block part to device block `dev`**: the device block's one writer is an upload
/// of the plan's copies (`open_staged_copy`) to its first byte, and the whole of it. The upload
/// reads the whole slot; the fill states the slot equal to the inbox and writes it whole. `listed`
/// are the plan's events.
pub(super) fn find_part_copy(
    d: &DeploymentData,
    q: usize,
    dev: BufferIx,
    listed: &EventTiles,
    steps: &mut u64,
) -> (r: Result<StagedCopy, PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        listed.are_of(d.plans@[q as int], d.contracts@),
    ensures
        r matches Ok(c) ==> c.dst == dev && part_copy(*d, q as int, c),
{
    if dev.0 > usize::MAX as u64 {
        return Err(PlanPlacesFault::Writers);
    }
    let u = match find_one_writer(d, q, dev.0 as usize, listed, steps) {
        Ok(Some((u, 0))) => u,
        Ok(None) => return Err(PlanPlacesFault::NoChain),
        _ => return Err(PlanPlacesFault::Writers),
    };
    let c = match open_staged_copy(d, q, u, listed, steps) {
        Ok(c) => c,
        Err(CopyFault::Upload | CopyFault::Writers) => return Err(PlanPlacesFault::Writers),
        Err(CopyFault::Fill) => return Err(PlanPlacesFault::Fill),
        Err(_) => return Err(PlanPlacesFault::Length),
    };
    if c.dst.0 != dev.0 || c.first.is_some() {
        return Err(PlanPlacesFault::NoChain);
    }
    if c.dst_len != c.len {
        return Err(PlanPlacesFault::Length);
    }
    proof {
        coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        reveal(staged_copy);
    }
    let ci = d.plans[q].units[u].contract.0;
    let nk = d.contracts.len();
    assert(ci < nk as u64);
    let k = &d.contracts[ci as usize];
    if !check_writes_whole(k, dev, c.len) {
        return Err(PlanPlacesFault::Length);
    }
    if !check_reads_whole(k, c.slot, c.len) || !check_fill_states(
        d,
        q,
        c.fill,
        c.slot,
        c.inbox,
        (c.len / 4) as i64,
    ) {
        return Err(PlanPlacesFault::Fill);
    }
    check_slot_whole(d, q, c.fill, c.slot, c.len)?;
    proof {
        reveal(part_copy);
    }
    Ok(c)
}

/// `within_copy`, decided.
pub fn check_within_copy(at: i64, count: i64, kind: WordKindData, len: usize) -> (r: bool)
    ensures
        r == within_copy(at as int, count as int, kind, len as int),
{
    let end = at as i128 + count as i128;
    0 <= at && 0 <= count && match kind_width(&kind) {
        1 => end <= len as i128,
        4 => 4 * end <= len as i128,
        _ => 8 * end <= len as i128,
    }
}

/// The upper end of parameter `p`'s range in plan `q`'s frame, if it is a count that fits 32 bits.
pub fn param_hi(d: &DeploymentData, q: usize, p: u64) -> (r: Option<u32>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(n) ==> p < d.plans@[q as int].frame.params@.len() && n as int
            == d.plans@[q as int].frame.params@[p as int].1,
{
    let ps = &d.plans[q].frame.params;
    if p >= ps.len() as u64 {
        return None;
    }
    let hi = ps[p as usize].1;
    if hi < 0 || hi > u32::MAX as i64 {
        return None;
    }
    Some(hi as u32)
}

/// How many positions one kept row of the fact stands for. A row is named by the last of them, so
/// the number in its name is one less.
// verus-lint: allow(no-new-open-spec): one number of a plan's fact, read as stated
pub open spec fn places_named(a: MemAssert) -> int {
    a->Stores_target.index.linear.constant + 1
}

/// If fact `a` is about a value in kept pages, its box has `most` positions at least: its rows
/// times the positions that each stands for.
// verus-lint: allow(no-new-open-spec): one bound of a plan's fact, read as stated
pub open spec fn box_holds(a: AssertData, most: int) -> bool {
    paged(a) && (a.den() matches MemAssert::Stores { view, .. } && view.bounds.len() == 5)
        ==> places_named(a.den()) * a.den()->Stores_view.bounds[0].constant >= most
}

/// **Every entry and exit fact of plan `q` about kept pages speaks of `most` positions at least**,
/// so a request of at most that length lies whole in each.
#[verifier::opaque]
pub open spec fn boxes_hold(d: DeploymentData, q: int, most: int) -> bool {
    &&& forall|x: int|
        0 <= x < d.plans@[q].entry@.len() ==> box_holds(#[trigger] d.plans@[q].entry@[x], most)
    &&& forall|y: int|
        0 <= y < d.plans@[q].exit@.len() ==> box_holds(#[trigger] d.plans@[q].exit@[y], most)
}

/// The least number of positions that a fact of `l` about kept pages speaks of, and no more than
/// `most`. `None` if a fact has fewer than 0 rows, or if a row stands for no position or for more
/// than an `i64` counts: such a fact holds no request.
fn least_of(l: &[AssertData], most: u32) -> (r: Option<u32>)
    ensures
        r matches Some(r) ==> r <= most && forall|x: int|
            0 <= x < l@.len() ==> box_holds(#[trigger] l@[x], r as int),
{
    let mut least = most;
    let mut x: usize = 0;
    while x < l.len()
        invariant
            x <= l@.len() && least <= most,
            forall|y: int| 0 <= y < x ==> box_holds(#[trigger] l@[y], least as int),
        decreases l@.len() - x,
    {
        if let AssertData::Stores { view, target } = &l[x] {
            if view.bounds.len() == 5 && paged_x(&l[x]) {
                let (items, places) = (
                    view.bounds[0].constant,
                    target.index.linear.constant.checked_add(1)?,
                );
                if items < 0 || places < 1 {
                    return None;
                }
                proof {
                    lemma_mul_nonnegative(places as int, items as int);
                }
                // A box with more positions than an `i64` counts holds every request.
                if let Some(all) = places.checked_mul(items) {
                    if all < least as i64 {
                        least = all as u32;
                    }
                }
            }
        }
        proof {
            reveal(AssertData::den);
            reveal(ViewData::den);
        }
        x += 1;
    }
    Some(least)
}

/// The least number of positions that a fact of plan `q` about kept pages speaks of.
fn least_box(d: &DeploymentData, q: usize) -> (r: Option<u32>)
    requires
        q < d.plans@.len(),
{
    let p = &d.plans[q];
    least_of(p.exit.as_slice(), least_of(p.entry.as_slice(), u32::MAX)?)
}

/// `boxes_hold`, decided.
fn check_boxes_hold(d: &DeploymentData, q: usize, most: u32) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> boxes_hold(*d, q as int, most as int),
{
    let p = &d.plans[q];
    let (Some(a), Some(b)) = (
        least_of(p.entry.as_slice(), u32::MAX),
        least_of(p.exit.as_slice(), u32::MAX),
    ) else {
        return false;
    };
    if a < most || b < most {
        return false;
    }
    proof {
        reveal(boxes_hold);
        assert forall|x: int| 0 <= x < p.entry@.len() implies box_holds(
            #[trigger] d.plans@[q as int].entry@[x],
            most as int,
        ) by {
            assert(box_holds(p.entry@[x], a as int));
        }
        assert forall|y: int| 0 <= y < p.exit@.len() implies box_holds(
            #[trigger] d.plans@[q as int].exit@[y],
            most as int,
        ) by {
            assert(box_holds(p.exit@[y], b as int));
        }
    }
    true
}

/// The cells' places from one cache fact `ids`: its tables on one device block, that block's chain
/// to an inbox, and the plan's sizes from the frame.
pub(super) fn cells_from(
    d: &DeploymentData,
    q: usize,
    ids: KvIds,
    cs: &mut CopyChains,
    steps: &mut u64,
) -> (r: Result<(CellTables, StagedCopy), PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok((t, c)) ==> part_copy(*d, q as int, c) && cells_placed(
            *d,
            q as int,
            t,
            ids,
            c,
        ),
{
    if ids.starts.buf != ids.slots.buf || ids.lens.buf != ids.slots.buf {
        return Err(PlanPlacesFault::CellsSplit);
    }
    let c = cs.chain(d, q, BufferIx(ids.slots.buf), steps)?;
    let (requests, tokens) = match (
        param_hi(d, q, ids.reqs.0),
        param_hi(d, q, ids.token_count_param.0),
    ) {
        (Some(r), Some(t)) => (r, t),
        _ => return Err(PlanPlacesFault::Sizes),
    };
    if ids.cells <= 0 || ids.cells > u32::MAX as i64 {
        return Err(PlanPlacesFault::Sizes);
    }
    let (r1, rr, tk) = (requests as i64 + 1, requests as i64, tokens as i64);
    if !check_within_copy(ids.starts.at, r1, ids.kind, c.len) || !check_within_copy(
        ids.lens.at,
        rr,
        ids.kind,
        c.len,
    ) || !check_within_copy(ids.slots.at, tk, ids.slot_kind, c.len) {
        return Err(PlanPlacesFault::PastPairs);
    }
    let window = match ids.first {
        Some(f) => {
            if f.buf != ids.slots.buf {
                return Err(PlanPlacesFault::CellsSplit);
            }
            if !check_within_copy(f.at, rr, ids.kind, c.len) {
                return Err(PlanPlacesFault::PastPairs);
            }
            let Some(most) = least_box(d, q) else {
                return Err(PlanPlacesFault::EntryLens);
            };
            Some(WindowAt { first: TableAt { buf: c.inbox.0, at: f.at }, most })
        },
        None => None,
    };
    let t = CellTables {
        starts: TableAt { buf: c.inbox.0, at: ids.starts.at },
        lens: TableAt { buf: c.inbox.0, at: ids.lens.at },
        slots: TableAt { buf: c.inbox.0, at: ids.slots.at },
        kind: ids.kind,
        slot_kind: ids.slot_kind,
        requests,
        tokens,
        cells: ids.cells as u32,
        window,
    };
    proof {
        reveal(cells_placed);
    }
    Ok((t, c))
}

/// Whether two kinds are the same.
pub(super) fn kind_eq(a: WordKindData, b: WordKindData) -> (r: bool)
    ensures
        r == (a == b),
{
    matches!(
        (a, b),
        (WordKindData::U8, WordKindData::U8) | (WordKindData::U32, WordKindData::U32) | (WordKindData::I32, WordKindData::I32) | (
            WordKindData::U64,
            WordKindData::U64,
        ) | (WordKindData::I64, WordKindData::I64)
    )
}

/// Whether two places of the cells are the same.
pub(super) fn same_tables(a: &CellTables, b: &CellTables) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    a.starts.buf == b.starts.buf && a.starts.at == b.starts.at && a.lens.buf == b.lens.buf
        && a.lens.at == b.lens.at && a.slots.buf == b.slots.buf && a.slots.at == b.slots.at
        && kind_eq(a.kind, b.kind) && kind_eq(a.slot_kind, b.slot_kind) && a.requests == b.requests
        && a.tokens == b.tokens && a.cells == b.cells && match (a.window, b.window) {
        (None, None) => true,
        (Some(x), Some(y)) => x.first.buf == y.first.buf && x.first.at == y.first.at && x.most
            == y.most,
        _ => false,
    }
}

/// Fact `(u, j, i)` of plan `q` is a cache fact over the store `s`: it reads that store's block
/// table, its tables are the store's, by a chain of its own whose upload comes before event `j` of
/// unit `u`, and parameter `rows` bounds its requests.
#[verifier::opaque]
pub open spec fn apart_of(
    d: DeploymentData,
    q: int,
    s: StoreCells,
    requests_param: Option<u64>,
    at: (int, int, int),
) -> bool {
    let k = d.contracts@[d.plans@[q].units@[at.0].contract.0 as int];
    exists|ids: KvIds, c: StagedCopy|
        k.events@[at.1].int_pre@[at.2].den() == kv_fact(ids) && requests_param == Some(ids.reqs.0)
            && s.blocks@.contains(ids.block) && #[trigger] cells_opened(d, q, s.at, ids, c)
            && stands_before((c.upload, 0usize), at.0, at.1)
}

/// The fact at `(u, j, i)` of plan `q`, if it names the cached positions of a write
/// (`names_slots`), is a cache fact over one of the stores `cells`, whose requests `rows` bounds.
#[verifier::opaque]
pub open spec fn apart_at(
    d: DeploymentData,
    q: int,
    cells: Seq<StoreCells>,
    requests_param: Option<u64>,
    u: int,
    j: int,
    i: int,
) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    names_slots(k.events@[j].int_pre@[i].den()) ==> exists|e: int|
        0 <= e < cells.len() && apart_of(d, q, #[trigger] cells[e], requests_param, (u, j, i))
}

/// **Every fact of plan `q` that names the cached positions of a write is a cache fact over one of
/// the stores `cells`**, whose requests `rows` bounds, each at its rank's chain to the store's
/// inbox. Without a store, the plan states no such fact. Any other `Apart` fact is judged on the
/// words of each record (`two_families`).
#[verifier::opaque]
pub open spec fn cells_everywhere(
    d: DeploymentData,
    q: int,
    cells: Seq<StoreCells>,
    requests_param: Option<u64>,
) -> bool {
    let p = d.plans@[q];
    forall|u: int, j: int, i: int|
        0 <= u < p.units@.len() && 0 <= j
            < d.contracts@[p.units@[u].contract.0 as int].events@.len() && 0 <= i
            < d.contracts@[p.units@[u].contract.0 as int].events@[j].int_pre@.len()
            ==> #[trigger] apart_at(d, q, cells, requests_param, u, j, i)
}

/// **No block table belongs to two stores.** A plan that only proposes may have several passes over
/// one store, each with cells of its own.
#[verifier::opaque]
pub open spec fn blocks_apart(cells: Seq<StoreCells>) -> bool {
    forall|e: int, f: int, b: BufferIx|
        0 <= e < f < cells.len() && #[trigger] cells[e].blocks@.contains(b) ==> !(
        #[trigger] cells[f].blocks@.contains(b))
}

/// **The pages of every store have the same number of cells.**
#[verifier::opaque]
pub open spec fn cells_alike(cells: Seq<StoreCells>) -> bool {
    forall|e: int| 0 <= e < cells.len() ==> (#[trigger] cells[e]).at.cells == cells[0].at.cells
}

/// `b` lists the stores of `a` at their places, each with its cells and its block tables, and may
/// list more.
#[verifier::opaque]
spec fn lists_more(a: Seq<StoreCells>, b: Seq<StoreCells>) -> bool {
    a.len() <= b.len() && forall|e: int|
        0 <= e < a.len() ==> (#[trigger] b[e]).at == a[e].at && forall|x: BufferIx|
            a[e].blocks@.contains(x) ==> #[trigger] b[e].blocks@.contains(x)
}

/// What holds of a place with some stores listed holds with more of them. Without a store it holds
/// for any bound on the requests.
proof fn lemma_apart_more(
    d: DeploymentData,
    q: int,
    a: (Seq<StoreCells>, Option<u64>),
    b: (Seq<StoreCells>, Option<u64>),
    at: (int, int, int),
)
    requires
        apart_at(d, q, a.0, a.1, at.0, at.1, at.2),
        lists_more(a.0, b.0),
        a.0.len() == 0 || a.1 == b.1,
    ensures
        apart_at(d, q, b.0, b.1, at.0, at.1, at.2),
{
    reveal(apart_at);
    reveal(lists_more);
    reveal(apart_of);
    let k = d.contracts@[d.plans@[q].units@[at.0].contract.0 as int];
    if names_slots(k.events@[at.1].int_pre@[at.2].den()) {
        let e = choose|e: int| 0 <= e < a.0.len() && apart_of(d, q, #[trigger] a.0[e], a.1, at);
        assert(b.0[e].at == a.0[e].at);
        assert(apart_of(d, q, b.0[e], b.1, at));
    }
}

/// The store on the list whose cells are `t`.
pub(super) fn store_with(cells: &[StoreCells], t: &CellTables) -> (r: Option<usize>)
    ensures
        r matches Some(e) ==> e < cells@.len() && cells@[e as int].at == *t,
{
    let mut e: usize = 0;
    while e < cells.len()
        decreases cells@.len() - e,
    {
        if same_tables(&cells[e].at, t) {
            return Some(e);
        }
        e += 1;
    }
    None
}

/// Whether block table `b` belongs to a store on the list other than `but`.
fn block_elsewhere(cells: &[StoreCells], b: BufferIx, but: usize) -> (r: bool)
    ensures
        !r ==> forall|e: int|
            0 <= e < cells@.len() && e != but ==> !(#[trigger] cells@[e].blocks@.contains(b)),
{
    let mut e: usize = 0;
    while e < cells.len()
        invariant
            e <= cells@.len(),
            forall|x: int| 0 <= x < e && x != but ==> !(#[trigger] cells@[x].blocks@.contains(b)),
        decreases cells@.len() - e,
    {
        if e != but && has_block(cells[e].blocks.as_slice(), b) {
            return true;
        }
        e += 1;
    }
    false
}

/// Whether `b` is among `bs`.
pub(super) fn has_block(bs: &[BufferIx], b: BufferIx) -> (r: bool)
    ensures
        r == bs@.contains(b),
{
    let mut i: usize = 0;
    while i < bs.len()
        invariant
            i <= bs@.len(),
            forall|x: int| 0 <= x < i ==> bs@[x] != b,
        decreases bs@.len() - i,
    {
        if bs[i].0 == b.0 {
            assert(bs@[i as int] == b);
            return true;
        }
        i += 1;
    }
    false
}

/// A list with one more buffer has that buffer and those from before.
proof fn lemma_block_added(x: Seq<BufferIx>, b: BufferIx)
    ensures
        x.push(b).contains(b),
        forall|z: BufferIx| x.contains(z) ==> #[trigger] x.push(b).contains(z),
        forall|z: BufferIx| #[trigger] x.push(b).contains(z) ==> z == b || x.contains(z),
{
    let y = x.push(b);
    assert(y[x.len() as int] == b);
    assert forall|z: BufferIx| x.contains(z) implies #[trigger] y.contains(z) by {
        let i = choose|i: int| 0 <= i < x.len() && x[i] == z;
        assert(y[i] == z);
    }
    assert forall|z: BufferIx| #[trigger] y.contains(z) implies z == b || x.contains(z) by {
        let i = choose|i: int| 0 <= i < y.len() && y[i] == z;
        if i < x.len() {
            assert(x[i] == z);
        }
    }
}

/// **Puts a cache fact's store on the list**: the one whose cells are `t`, or a new one after the
/// others, with the block table `b`. Refused if `b` belongs to another store, except in a plan of
/// `passes`, each of which has its own cells over the one table. The answer is the store's place on
/// the list.
fn list_store(cells: &mut Vec<StoreCells>, t: CellTables, b: BufferIx, passes: bool) -> (r: Result<
    usize,
    PlanPlacesFault,
>)
    requires
        passes || blocks_apart(old(cells)@),
    ensures
        r matches Ok(e) ==> {
            &&& e < final(cells)@.len() && final(cells)@[e as int].at == t
                && final(cells)@[e as int].blocks@.contains(b)
            &&& (passes || blocks_apart(final(cells)@)) && lists_more(old(cells)@, final(cells)@)
        },
{
    let ghost was = cells@;
    let e = match store_with(cells.as_slice(), &t) {
        Some(e) => e,
        None => cells.len(),
    };
    if !passes && block_elsewhere(cells.as_slice(), b, e) {
        return Err(PlanPlacesFault::CellsDiffer);
    }
    if e == cells.len() {
        cells.push(StoreCells { at: t, blocks: vec![b] });
        proof {
            let x = cells@[e as int].blocks@;
            assert(x[0] == b);
            assert(forall|y: BufferIx| x.contains(y) ==> y == b);
        }
    } else if !has_block(cells[e].blocks.as_slice(), b) {
        let s = &mut cells[e];
        s.blocks.push(b);
        proof {
            let (x, y) = (was[e as int].blocks@, cells@[e as int].blocks@);
            assert(y == x.push(b));
            lemma_block_added(x, b);
        }
    }
    proof {
        reveal(lists_more);
        reveal(blocks_apart);
        assert(forall|f: int| 0 <= f < was.len() && f != e ==> #[trigger] cells@[f] == was[f]);
    }
    Ok(e)
}

/// **The stores' cells, from the plan's cache facts**, in the order in which the plan states them;
/// no store when the plan states none. Every fact that names the cached positions of a write must
/// be a cache fact (`read_kv_ids`). Two belong to one store if their tables have the same
/// places up to their rank's device block. Each names its rank's block table, which belongs to no
/// other store. Each is chained to its store's inbox, with the tables inside the copied words,
/// after the upload of that block.
fn open_cells(d: &DeploymentData, q: usize, cs: &mut CopyChains, steps: &mut u64) -> (r: Result<
    (Vec<StoreCells>, Option<u64>),
    PlanPlacesFault,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(t) ==> cells_everywhere(*d, q as int, t.0@, t.1) && (proposes(*d, q as int)
            || blocks_apart(t.0@)) && (t.0@.len() > 0 ==> t.1 is Some),
{
    let p = &d.plans[q];
    let mut cells: Vec<StoreCells> = Vec::new();
    let mut requests_param: Option<u64> = None;
    let passes = proposes_x(d, q, steps);
    proof {
        reveal(blocks_apart);
    }
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            cs.of(*d, q as int),
            passes == proposes(*d, q as int) && (passes || blocks_apart(cells@)) && (cells@.len()
                > 0 ==> requests_param is Some),
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            forall|u2: int, j2: int, i2: int|
                0 <= u2 < u && 0 <= j2 < d.contracts@[p.units@[u2].contract.0 as int].events@.len()
                    && 0 <= i2
                    < d.contracts@[p.units@[u2].contract.0 as int].events@[j2].int_pre@.len()
                    ==> #[trigger] apart_at(*d, q as int, cells@, requests_param, u2, j2, i2),
        decreases p.units@.len() - u,
    {
        proof {
            coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        }
        let ci = p.units[u].contract.0;
        let nk = d.contracts.len();
        assert(ci < nk as u64);
        let k = &d.contracts[ci as usize];
        let mut j: usize = 0;
        while j < k.events.len()
            invariant
                cs.of(*d, q as int),
                passes == proposes(*d, q as int) && (passes || blocks_apart(cells@)) && (
                cells@.len() > 0 ==> requests_param is Some),
                input_bounds_ok(*d),
                q < d.plans@.len(),
                *p == d.plans@[q as int],
                u < p.units@.len(),
                ci == p.units@[u as int].contract.0,
                *k == d.contracts@[ci as int],
                j <= k.events@.len(),
                forall|u2: int, j2: int, i2: int|
                    (0 <= u2 < u && 0 <= j2
                        < d.contracts@[p.units@[u2].contract.0 as int].events@.len()) || (u2 == u
                        && 0 <= j2 < j) ==> (0 <= i2
                        < d.contracts@[p.units@[u2].contract.0 as int].events@[j2].int_pre@.len()
                        ==> #[trigger] apart_at(*d, q as int, cells@, requests_param, u2, j2, i2)),
            decreases k.events@.len() - j,
        {
            let pre = &k.events[j].int_pre;
            let mut i: usize = 0;
            while i < pre.len()
                invariant
                    cs.of(*d, q as int),
                    passes == proposes(*d, q as int) && (passes || blocks_apart(cells@)) && (
                    cells@.len() > 0 ==> requests_param is Some),
                    input_bounds_ok(*d),
                    q < d.plans@.len(),
                    *p == d.plans@[q as int],
                    u < p.units@.len(),
                    ci == p.units@[u as int].contract.0,
                    *k == d.contracts@[ci as int],
                    j < k.events@.len(),
                    *pre == k.events@[j as int].int_pre,
                    i <= pre@.len(),
                    forall|u2: int, j2: int, i2: int|
                        (0 <= u2 < u && 0 <= j2
                            < d.contracts@[p.units@[u2].contract.0 as int].events@.len()) || (u2
                            == u && 0 <= j2 < j) || (u2 == u && j2 == j && i2 < i) ==> (0 <= i2
                            < d.contracts@[p.units@[u2].contract.0 as int].events@[j2].int_pre@.len()
                            ==> #[trigger] apart_at(
                            *d,
                            q as int,
                            cells@,
                            requests_param,
                            u2,
                            j2,
                            i2,
                        )),
                decreases pre@.len() - i,
            {
                let ghost before = (cells@, requests_param);
                match read_kv_ids(&pre[i]) {
                    Some(ids) => {
                        let (t, c) = cells_from(d, q, ids, cs, steps)?;
                        if c.upload > u || (c.upload == u && j == 0) {
                            return Err(PlanPlacesFault::ApartBeforeUpload);
                        }
                        if let Some(r0) = requests_param {
                            if ids.reqs.0 != r0 {
                                return Err(PlanPlacesFault::RequestsParam);
                            }
                        }
                        let e = list_store(&mut cells, t, ids.block, passes)?;
                        requests_param = Some(ids.reqs.0);
                        proof {
                            reveal(apart_in);
                            reveal(cells_opened);
                            assert(d.contracts@[p.units@[u as int].contract.0 as int].events@[j as int].int_pre@[i as int].den()
                                == kv_fact(ids));
                            assert(apart_in(*d, q as int, ids));
                            assert(cells_opened(*d, q as int, t, ids, c));
                            assert forall|u2: int, j2: int, i2: int|
                                (0 <= u2 < u && 0 <= j2
                                    < d.contracts@[p.units@[u2].contract.0 as int].events@.len())
                                    || (u2 == u && 0 <= j2 < j) || (u2 == u && j2 == j && i2
                                    < i) implies (0 <= i2
                                < d.contracts@[p.units@[u2].contract.0 as int].events@[j2].int_pre@.len()
                                ==> #[trigger] apart_at(
                                *d,
                                q as int,
                                cells@,
                                requests_param,
                                u2,
                                j2,
                                i2,
                            )) by {
                                if 0 <= i2
                                    < d.contracts@[p.units@[u2].contract.0 as int].events@[j2].int_pre@.len() {
                                    assert(apart_at(*d, q as int, before.0, before.1, u2, j2, i2));
                                    lemma_apart_more(
                                        *d,
                                        q as int,
                                        before,
                                        (cells@, requests_param),
                                        (u2, j2, i2),
                                    );
                                }
                            }
                            assert(apart_of(
                                *d,
                                q as int,
                                cells@[e as int],
                                requests_param,
                                (u as int, j as int, i as int),
                            )) by {
                                reveal(apart_of);
                            }
                            reveal(apart_at);
                            assert(apart_at(
                                *d,
                                q as int,
                                cells@,
                                requests_param,
                                u as int,
                                j as int,
                                i as int,
                            ));
                        }
                    },
                    None => {
                        if may_name_slots(&pre[i]) {
                            return Err(PlanPlacesFault::UnknownApart);
                        }
                        proof {
                            reveal(apart_at);
                            assert(apart_at(
                                *d,
                                q as int,
                                cells@,
                                requests_param,
                                u as int,
                                j as int,
                                i as int,
                            ));
                        }
                    },
                }
                i += 1;
            }
            j += 1;
        }
        u += 1;
    }
    proof {
        reveal(cells_everywhere);
    }
    Ok((cells, requests_param))
}

/// Buffer `b` lies on a host of the deployment.
// verus-lint: allow(no-new-open-spec): one lookup, compared whole
pub open spec fn on_host(d: DeploymentData, f: FrameData, b: int) -> bool {
    0 <= b < f.buffers@.len() && f.buffers@[b].alloc < f.allocs@.len()
        && f.allocs@[f.buffers@[b].alloc as int].device < d.devices@.len()
        && d.devices@[f.allocs@[f.buffers@[b].alloc as int].device as int].kind is Host
}

/// **Part `p` is an inbox of plan `q`**: a host buffer that no event of the plan writes, and the
/// part is as long as the buffer.
// verus-lint: allow(no-new-open-spec): the three facts of a part, unfolded by the record's users
pub open spec fn part_opened(d: DeploymentData, q: int, p: InboxPart) -> bool {
    &&& never_written(d.den(), q as nat, BufferId(p.buffer.0 as nat))
    &&& on_host(d, d.plans@[q].frame, p.buffer.0 as int)
    &&& const_len(d.plans@[q].frame, p.buffer.0 as int, p.end - p.start)
}

/// Buffer `b` belongs to a part.
#[verifier::opaque]
pub open spec fn part_of(parts: Seq<InboxPart>, b: u64) -> bool {
    exists|i: int| 0 <= i < parts.len() && (#[trigger] parts[i]).buffer.0 == b
}

/// **The places are the plan's.** Every part is an inbox of the plan. For the plan's facts and
/// ports:
///
/// - Every cache fact has the cells' tables at the words of an inbox, a part of the block, that the
///   plan's copies make equal to its device's; `r.requests_param` bounds its requests. With no
///   cells, the plan states no fact that names the cached positions of a write.
/// - Every entry and exit fact keyed by the batched request bounds it by that parameter
///   (`batched_requests_named`).
/// - If the plan's records give outputs (`r.gives`), every exit fact that names batch tokens, at a
///   place that no word names, reads its token index as the pick table `r.picks` says, and without
///   a pick table `r.every_step` is set (`exits_picked`). With a pick table it counts its outputs
///   by `r.picks_param` (`exits_counted`).
/// - Every paged exit fact reads its lengths where a cache fact on its device does, and
///   `r.requests_param` bounds its batched request (`exits_read_cache_lengths`). Every paged entry
///   fact reads its lengths and starts in `r.cells` (`paged_entries_read_stores`).
/// - Every port that reads an output kept from an earlier record reads its count and its entry in
///   `r.feed` (`feed_opened`). Every port that reads an auxiliary input or a group reads the tables
///   of `r.aux_inputs` (`aux_inputs_opened`).
///
/// Not stated: that the parts are all of the plan's inboxes. An inbox outside them is never filled
/// from this block.
#[verifier::opaque]
pub open spec fn places_opened(d: DeploymentData, q: int, r: InvocationPlaces) -> bool {
    &&& forall|i: int| 0 <= i < r.parts@.len() ==> part_opened(d, q, #[trigger] r.parts@[i])
    &&& cells_everywhere(d, q, r.cells@, r.requests_param) && (proposes(d, q) || blocks_apart(
        r.cells@,
    )) && cells_alike(r.cells@)
    &&& forall|e: int|
        0 <= e < r.cells@.len() ==> part_of(r.parts@, (#[trigger] r.cells@[e]).at.slots.buf)
    &&& forall|e: int|
        0 <= e < r.cells@.len() ==> ((#[trigger] r.cells@[e]).at.window matches Some(x)
            ==> boxes_hold(d, q, x.most as int))
    &&& batched_requests_named(d.den(), q, r.requests_param)
    &&& exits_counted(d.den(), q, r.picks, r.picks_param) && (r.picks_param is Some
        ==> r.picks is Some)
    &&& r.gives ==> exits_picked(d.den(), q, r.picks, r.every_step)
    &&& !r.gives ==> r.picks is None && !r.every_step
    &&& exits_read_cache_lengths(d, q, r.requests_param)
    &&& paged_entries_read_stores(d, q, r.cells@, r.requests_param)
    &&& aux_inputs_opened(d, q, r.aux_inputs) && (r.aux_inputs matches Some(f) ==> tables_in(
        r.parts@,
        f,
    ))
    &&& feed_opened(d, q, r.feed) && (r.feed matches Some(f) ==> part_of(r.parts@, f.has.buf)
        && part_of(r.parts@, f.src.buf))
}

/// `part_of`, decided.
pub fn check_is_part(parts: &[InboxPart], b: u64) -> (r: bool)
    ensures
        r ==> part_of(parts@, b),
{
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len(),
        decreases parts@.len() - i,
    {
        if parts[i].buffer.0 == b {
            proof {
                reveal(part_of);
                assert(parts@[i as int].buffer.0 == b);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Whether buffer `b` is the second buffer of some pair that the plan states.
fn paired_into(pairs: &[(BufferIx, BufferIx, i64)], b: u64) -> (r: bool) {
    let mut k: usize = 0;
    while k < pairs.len()
        decreases pairs@.len() - k,
    {
        if pairs[k].1.0 == b {
            return true;
        }
        k += 1;
    }
    false
}

/// Whether a client-leaf entry fact of plan `q` has its first cell in buffer `b`.
fn leaf_reads_buffer(d: &DeploymentData, q: usize, b: u64) -> bool
    requires
        q < d.plans@.len(),
{
    let entry = &d.plans[q].entry;
    let mut x: usize = 0;
    while x < entry.len()
        decreases entry@.len() - x,
    {
        if let coral_plan_ir::data::AssertData::Stores { view, target } = &entry[x] {
            if target.node.sub == 0 && !view.cells.is_empty() && view.cells[0].buffer.0 == b
                && is_client_leaf_exec(&d.reference_graph, target.node.base.0) {
                return true;
            }
        }
        x += 1;
    }
    false
}

/// **The block's parts**: in buffer order, every host buffer of the plan that no event writes and
/// that a copy's pairs name as a source or a client-leaf fact reads, each as long as its buffer.
fn open_parts(d: &DeploymentData, q: usize, cs: &mut CopyChains, steps: &mut u64) -> (r: Result<
    Vec<InboxPart>,
    PlanPlacesFault,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(ps) ==> forall|i: int|
            0 <= i < ps@.len() ==> part_opened(*d, q as int, #[trigger] ps@[i]),
{
    let f = &d.plans[q].frame;
    let mut parts: Vec<InboxPart> = Vec::new();
    let mut next: usize = 0;
    let mut b: usize = 0;
    while b < f.buffers.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *f == d.plans@[q as int].frame,
            cs.of(*d, q as int),
            b <= f.buffers@.len(),
            forall|i: int|
                0 <= i < parts@.len() ==> part_opened(*d, q as int, #[trigger] parts@[i]),
        decreases f.buffers@.len() - b,
    {
        let x = &f.buffers[b];
        let host = x.alloc < f.allocs.len() as u64 && check_is_host(
            d.devices.as_slice(),
            f.allocs[x.alloc as usize].device,
        );
        if host && (paired_into(cs.pairs(), b as u64) || leaf_reads_buffer(d, q, b as u64)) {
            if let Ok(None) = cs.one_writer(d, q, b, steps) {
                let n = match find_const_len(f, b) {
                    Some(n) => n,
                    None => return Err(PlanPlacesFault::Length),
                };
                if n > usize::MAX - next {
                    return Err(PlanPlacesFault::Length);
                }
                let p = InboxPart { buffer: BufferIx(b as u64), start: next, end: next + n };
                proof {
                    assert(p.buffer.0 as nat == b as nat);
                    assert(part_opened(*d, q as int, p));
                }
                parts.push(p);
                next += n;
            }
        }
        b += 1;
    }
    Ok(parts)
}

/// **Where a record's tables lie in its block, from plan `q`**, found once when the session opens:
/// its parts (the plan's inboxes) and its cells (the cache fact's tables at their inbox words).
/// Refused by name is a plan
///
/// - whose cache facts disagree;
/// - whose tables have no chain of copies to an inbox, or lie past the copied words;
/// - whose inbox has no constant length, or another length than its device block;
/// - that states a cache fact before the upload of its tables;
/// - that states a fact that names the cached positions of a write (`names_slots`) and does not
///   have the cache write's form;
/// - whose exit facts name batch tokens, at a place that no word names, in another way than by
///   `pt[0]` or by one pick table's word at entry `pt[0]` (`open_picks`).
///
/// A part that no table reads is not refused here. The record check refuses a record with a part
/// that neither a table nor a checked client leaf reads (`find_unjudged_part`).
pub fn open_places(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<
    InvocationPlaces,
    PlanPlacesFault,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r matches Ok(p) ==> places_opened(*d, q as int, p) && p.gives,
{
    open_places_of(d, q, true, &mut CopyChains::of_plan(d, q), steps)
}

/// The same, with what the plan's copies say in `cs`, for a plan whose records give outputs
/// (`gives`) or do not. If they do not, no exit fact is read for an output: a value or a state of a
/// request lies where a number or a word of the record says, and the kinds of the library's stores
/// answer for these facts (`check_left`).
pub fn open_places_of(
    d: &DeploymentData,
    q: usize,
    gives: bool,
    cs: &mut CopyChains,
    steps: &mut u64,
) -> (r: Result<InvocationPlaces, PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(p) ==> places_opened(*d, q as int, p) && p.gives == gives,
{
    let parts = open_parts(d, q, cs, steps)?;
    let (cells, from) = open_cells(d, q, cs, steps)?;
    let ghost stated = from;
    let mut e: usize = 0;
    while e < cells.len()
        invariant
            cs.of(*d, q as int),
            e <= cells@.len(),
            q < d.plans@.len(),
            forall|x: int| 0 <= x < e ==> part_of(parts@, (#[trigger] cells@[x]).at.slots.buf),
            forall|x: int|
                0 <= x < e ==> ((#[trigger] cells@[x]).at.window matches Some(w) ==> boxes_hold(
                    *d,
                    q as int,
                    w.most as int,
                )),
            forall|x: int| 0 <= x < e ==> (#[trigger] cells@[x]).at.cells == cells@[0].at.cells,
        decreases cells@.len() - e,
    {
        if cells[e].at.cells != cells[0].at.cells {
            return Err(PlanPlacesFault::CellsDiffer);
        }
        if !check_is_part(parts.as_slice(), cells[e].at.slots.buf) {
            return Err(PlanPlacesFault::CellsOutside);
        }
        if let Some(w) = &cells[e].at.window {
            if !check_boxes_hold(d, q, w.most) {
                return Err(PlanPlacesFault::Sizes);
            }
        }
        e += 1;
    }
    // A plan without a cache fact gets no bound on the requests from one.
    let from = if cells.is_empty() {
        None
    } else {
        from
    };
    let requests_param = match open_requests_param(d, q, from) {
        Some(p) => p,
        None => return Err(PlanPlacesFault::RequestsParam),
    };
    let (picks, every_step) = if gives {
        match open_picks(d, q, steps) {
            Some(p) => p,
            None => return Err(PlanPlacesFault::ExitIndex),
        }
    } else {
        (None, false)
    };
    open_exit_lens(d, q, requests_param)?;
    open_entry_lens(d, q, cells.as_slice(), requests_param)?;
    let picks_param = match open_count(d, q, &picks) {
        Some(p) => p,
        None => return Err(PlanPlacesFault::ExitIndex),
    };
    let feed = open_feed(d, q, parts.as_slice(), cs)?;
    let aux_inputs = open_aux_inputs(d, q, parts.as_slice(), cs)?;
    let r = InvocationPlaces {
        parts,
        cells,
        picks,
        gives,
        every_step,
        requests_param,
        picks_param,
        feed,
        aux_inputs,
        recurrent_states: Vec::new(),
        copies: Ragged::new(),
    };
    proof {
        assert(cells_everywhere(*d, q as int, cells@, requests_param)) by {
            reveal(cells_everywhere);
            reveal(lists_more);
            let p = d.plans@[q as int];
            assert forall|u: int, j: int, i: int|
                0 <= u < p.units@.len() && 0 <= j
                    < d.contracts@[p.units@[u].contract.0 as int].events@.len() && 0 <= i
                    < d.contracts@[p.units@[u].contract.0 as int].events@[j].int_pre@.len() implies #[trigger] apart_at(
            *d, q as int, cells@, requests_param, u, j, i) by {
                assert(apart_at(*d, q as int, cells@, stated, u, j, i));
                lemma_apart_more(
                    *d,
                    q as int,
                    (cells@, stated),
                    (cells@, requests_param),
                    (u, j, i),
                );
            }
        }
        reveal(cells_alike);
        reveal(places_opened);
    }
    Ok(r)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::least_of;
    use coral_graph_ir::data::NodeIdData;
    use coral_plan_ir::data::{
        AffineData, AssertData, CellData, LinearData, TargetData, VarData, ViewData, WordData,
    };
    use coral_graph_ir::ids::NodeIx;
    use coral_plan_ir::ids::BufferIx;
    use coral_spec::model::value::WordKindData::I32;

    fn number(constant: i64) -> LinearData {
        LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        }
    }

    fn plain(linear: LinearData) -> AffineData {
        AffineData {
            linear,
            words: vec![],
        }
    }

    /// A fact about `rows` kept rows, each of which stands for `places` positions, in the pages
    /// that a block table names.
    fn kept(requests: i64, places: i64) -> AssertData {
        let dim = |c: i64, d: u64| (c, VarData::Dim(d));
        let page = LinearData {
            constant: 0,
            terms: vec![dim(16, 2), dim(1, 3)],
            stride_terms: vec![],
        };
        let word = WordData {
            buffer: BufferIx(1),
            kind: I32,
            index: page,
        };
        let cell = CellData {
            buffer: BufferIx(0),
            offset: AffineData {
                linear: number(0),
                words: vec![(64, word)],
            },
            width: 1,
        };
        let bounds = vec![
            number(requests),
            number(8),
            number(2),
            number(16),
            number(4),
        ];
        let name = LinearData {
            constant: places - 1,
            terms: vec![dim(places, 0)],
            stride_terms: vec![],
        };
        AssertData::Stores {
            view: ViewData {
                rank: 5,
                bounds,
                guards: vec![],
                cells: vec![cell],
                write_units: vec![],
                codec: 0,
                lane: number(0),
            },
            target: TargetData {
                node: NodeIdData {
                    base: NodeIx(0),
                    sub: 0,
                },
                group: plain(number(0)),
                index: plain(name),
                element: plain(number(0)),
                pin: None,
            },
        }
    }

    /// **A row that stands for 128 positions counts for all of them**: 4,096 such rows hold a
    /// request of 524,288 tokens, and the least of a plan's facts is counted in positions.
    #[test]
    fn a_fact_speaks_of_the_positions_that_its_rows_stand_for() {
        assert_eq!(least_of(&[kept(4_096, 1)], u32::MAX), Some(4_096));
        assert_eq!(least_of(&[kept(4_096, 128)], u32::MAX), Some(524_288));
        assert_eq!(
            least_of(&[kept(4_096, 128), kept(131_072, 4)], u32::MAX),
            Some(524_288)
        );
        assert_eq!(
            least_of(&[kept(4_096, 128), kept(300_000, 1)], u32::MAX),
            Some(300_000),
            "the least of them"
        );
        assert_eq!(
            least_of(&[kept(i64::MAX, 128)], 7),
            Some(7),
            "more than a number counts"
        );
        assert_eq!(least_of(&[kept(-1, 128)], u32::MAX), None, "a box below 0");
        assert_eq!(
            least_of(&[kept(4_096, 0)], u32::MAX),
            None,
            "rows that stand for no position"
        );
        assert_eq!(
            least_of(&[kept(0, 128)], u32::MAX),
            Some(0),
            "no row holds no word"
        );
        assert_eq!(
            least_of(&[kept(-1, -1)], u32::MAX),
            None,
            "two numbers below 0 are no room, though their product is above it"
        );
        assert_eq!(
            least_of(&[kept(1 << 40, 128)], u32::MAX),
            Some(u32::MAX),
            "above 32 bits, and no overflow"
        );
        let (mut far, mut other) = (kept(4_096, 1), kept(4_096, 1));
        if let AssertData::Stores { target, .. } = &mut far {
            target.index.linear.constant = i64::MAX;
        }
        assert_eq!(
            least_of(&[far], u32::MAX),
            None,
            "a name with no number behind it"
        );
        if let AssertData::Stores { view, .. } = &mut other {
            view.bounds.pop();
        }
        assert_eq!(
            least_of(&[other, kept(8_192, 1)], u32::MAX),
            Some(8_192),
            "a fact of another form is not asked"
        );
    }
}
