//! **The facts that a record's uploads state of its block, checked before it goes out.** A plan's
//! upload copies a part of the block to a GPU and names facts that hold after it: a token id is in
//! range, slots are distinct, starts are in order. The kernels rely on them. `check_uploads`
//! evaluates each of them on the block's own bytes, and its conclusion is about every memory that
//! has these bytes where the copy puts them (`uploads_hold`).
//!
//! Two kinds of fact are not evaluated. Each is recognized by its form once, at open
//! (`open_uploads`). Any fact of another form that the staged bytes do not decide refuses the plan
//! or the block.
//!
//! - The two halves of the copy's own word equality, between its slot and its GPU buffer: both hold
//!   the same bytes (`FactFrom::Copy`).
//! - The cache write's facts that read the page table, which stays on the GPU: `kv_fact` and the
//!   two `slot_fact`s (`FactFrom::Table`). **`uploads_hold` does not say these.** They follow from
//!   the cells that the record was checked with (`cells_say`) and the table's words:
//!   `lemma_kv_fact_cells` and `lemma_slot_fact_in`.
//!
//! Every GPU takes the same block and states the same facts of its own copy. The facts of the first
//! upload of a part are evaluated. Those of each later upload of the same part are compared at open
//! with the first one's, with the GPU buffer renamed (`fact_renamed`). If they are the same, they
//! are not evaluated, so a step's cost does not grow with the number of GPUs. If they are not, they
//! are evaluated like the first.
use super::apart_kv::{read_kv_ids, kv_fact_data, slot_fact::slot_fact_matches, KvIds};
#[cfg(verus_keep_ghost)]
use {
    super::apart_kv::{kv_fact, slot_fact::slot_fact},
    super::equal::{bytes_equal, equality_half, lemma_equality_in, lemma_half, same_byte},
    super::eval::{byte_in, params_are, staged_in},
    super::{decided, fact_in, lemma_decided},
    super::fact_renamed::{fact_renamed, lemma_renamed, same_place},
    super::record_check::{block_in, lemma_block_staged, part_in_memory, parts_inside, tables_are},
    super::record_open::{apart_in, cells_opened, part_copy},
    super::table_words::{cache_fits, is_table, lemma_cache_reads, plan_reads, SpecTableShape},
    coral_plan_ir::bounds::input_bounds_ok,
    coral_spec::execution::memory::{addr_plus, Args, BufferId, Mem, MemAssert},
};
use super::record_check::{InboxPart, InvocationPlaces};
use super::copy_chains::{same_copy, CopyChains};
use super::record_open::{cells_from, has_block, store_with, PlanPlacesFault};
use coral_plan_verifier::staged_copy::StagedCopy;
use super::fact_renamed::check_fact_renamed;
use super::{decide, FactCause, FactVerdict, FactScratch, StagedTable};
use coral_plan_devices::copy::host::pair_of;
use coral_plan_ir::data::{AffineData, AssertData, ContractData, DeploymentData, DeviceKindData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{CellData, FrameData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::int_pass::int_fact_eq;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

pub use from::FactFrom;

/// What makes a fact true, in a module of its own: Verus generates accessors for its data variant,
/// which carry no documentation.
mod from {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::super::apart_kv::KvIds;
    use vstd::prelude::*;

    verus! {

/// What makes a fact true that an upload states of a record's block.
#[derive(Clone, Copy)]
pub enum FactFrom {
    /// The block's bytes: the record check evaluates the fact on them, for each record.
    Block,
    /// The copy: its slot and its GPU buffer have the same words. This is known at open.
    Copy,
    /// The page table and the record's cells: `lemma_kv_fact_cells` or `lemma_slot_fact_in`, for
    /// the cache write with these ids. The record check does not say it.
    Table(KvIds),
}

} // verus!
}

verus! {

/// One upload of a plan that takes a part of a record's block to a GPU.
pub struct BlockUpload {
    /// The plan's unit; its one event is the copy.
    pub unit: usize,
    /// The unit's contract, whose first event states the facts (`stated`).
    pub contract: usize,
    /// The part of the block, which the inbox holds.
    pub part: InboxPart,
    /// The slot that the copy reads.
    pub slot: BufferIx,
    /// The GPU buffer that it writes.
    pub dev: BufferIx,
    /// What makes each fact true, in the event's order.
    pub from: Vec<FactFrom>,
    /// The first upload of the same part, by its place in the list, if this is a later one that
    /// states the same facts with the GPU buffer renamed. Then this one is not evaluated.
    pub like: Option<usize>,
}

/// The facts that hold after an upload with contract `k`.
// verus-lint: allow(no-new-open-spec): a name for one list of the plan
pub open spec fn stated(ks: Seq<ContractData>, k: int) -> Seq<AssertData> {
    ks[k].events@[0].int_post@
}

/// Where the part's bytes are when the copy ends: in the slot, as before, and in the GPU buffer.
// verus-lint: allow(no-new-open-spec): the two places, which `block_in` takes
pub open spec fn upload_ends(u: BlockUpload) -> Seq<InboxPart> {
    seq![InboxPart { buffer: u.dev, ..u.part }, InboxPart { buffer: u.slot, ..u.part }]
}

/// Every fact of upload `u`, except those of the page table, holds in every memory that has the
/// block's bytes where the copy leaves them, under the record's parameters.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn upload_holds(
    bytes: Seq<u8>,
    params: Seq<i64>,
    facts: Seq<AssertData>,
    u: BlockUpload,
) -> bool {
    &&& facts.len() == u.from@.len()
    &&& forall|m: Mem, args: Args, i: int| #[trigger]
        block_in(m, args, upload_ends(u), bytes) && params_are(params, args) && 0 <= i < facts.len()
            && !(u.from@[i] is Table) ==> fact_in(m, args, #[trigger] facts[i])
}

/// **What the record check says of the facts of a record's uploads**: each upload of the block has
/// all its facts, except those of the page table. No memory of the run is named, since the check
/// runs before there is one.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn uploads_hold(
    bytes: Seq<u8>,
    params: Seq<i64>,
    ks: Seq<ContractData>,
    us: Seq<BlockUpload>,
) -> bool {
    forall|x: int|
        0 <= x < us.len() ==> #[trigger] upload_holds(
            bytes,
            params,
            stated(ks, us[x].contract as int),
            us[x],
        )
}

/// Upload `u` has the facts of `v`, another upload of the same part, with the GPU buffer renamed:
/// each fact of `u` that the block's bytes decide is `v`'s at the same position, and they decide
/// that one too.
#[verifier::opaque]
pub open spec fn upload_like(ks: Seq<ContractData>, v: BlockUpload, u: BlockUpload) -> bool {
    let (fv, fu) = (stated(ks, v.contract as int), stated(ks, u.contract as int));
    &&& v.like is None && v.part == u.part && v.dev != v.slot
    &&& v.from@.len() == fv.len() && fv.len() == fu.len() && u.from@.len() == fu.len()
    &&& forall|i: int|
        0 <= i < fu.len() && #[trigger] u.from@[i] is Block ==> v.from@[i] is Block && fact_renamed(
            fv[i].den(),
            fu[i].den(),
            BufferId(v.dev.0 as nat),
            BufferId(u.dev.0 as nat),
        )
}

/// Upload `u` has a contract with an event, and says of each fact what makes it true. Those of the
/// copy are its word equality.
#[verifier::opaque]
pub open spec fn upload_fits(ks: Seq<ContractData>, u: BlockUpload) -> bool {
    let facts = stated(ks, u.contract as int);
    &&& u.contract < ks.len() && ks[u.contract as int].events@.len() > 0 && u.from@.len()
        == facts.len()
    &&& forall|i: int|
        0 <= i < u.from@.len() && #[trigger] u.from@[i] is Copy ==> of_copy(facts[i], u)
}

/// **What the check needs of the list**, from verified startup (`uploads_opened`): apart from the
/// facts of the page table, a fact that it does not evaluate is given by the copy or by the
/// evaluation of the first upload of the same part.
#[verifier::opaque]
pub open spec fn uploads_ordered(ks: Seq<ContractData>, us: Seq<BlockUpload>) -> bool {
    &&& forall|x: int| 0 <= x < us.len() ==> upload_fits(ks, #[trigger] us[x])
    &&& forall|x: int|
        0 <= x < us.len() ==> ((#[trigger] us[x]).like matches Some(y) ==> y < x && upload_like(
            ks,
            us[y as int],
            us[x],
        ))
}

/// `f` is one of the cache write's facts that read the page table, with ids `ids`.
// verus-lint: allow(no-new-open-spec): three forms of one kernel's facts, compared whole
pub open spec fn of_table(f: MemAssert, ids: KvIds) -> bool {
    f == kv_fact(ids) || f == slot_fact(ids, false) || f == slot_fact(ids, true)
}

/// `f` is one half of the word equality of upload `u`: its GPU buffer has the slot's words, over
/// the part's bytes.
#[verifier::opaque]
pub open spec fn of_copy(f: AssertData, u: BlockUpload) -> bool {
    exists|n: i64| #[trigger] equality_half(f, u.dev.0, u.slot.0, n, u.part.end - u.part.start)
}

/// The ids `ids` belong to a cache fact that the plan's own events ask for, over the cells of the
/// places `r` by chain `c`, with the parameter of `r` for the batched requests. So its page table
/// is the one that the plan's cache writes name (`lemma_upload_table`), and its batched requests
/// are the record's.
#[verifier::opaque]
pub open spec fn table_ids(
    d: DeploymentData,
    q: int,
    r: InvocationPlaces,
    ids: KvIds,
    c: StagedCopy,
) -> bool {
    &&& exists|e: int|
        0 <= e < r.cells@.len() && #[trigger] cells_opened(d, q, r.cells@[e].at, ids, c)
            && r.cells@[e].blocks@.contains(ids.block)
    &&& r.requests_param == Some(ids.reqs.0)
}

/// **A fact that the record check leaves to the page table reads the engine's own page table**, by
/// its width, in `i32` words, and its batched requests are rows of the table. The premises come
/// from elsewhere: `apart_in` is part of `table_ids`, `plan_reads` is part of verified startup's
/// `table_read`, and `stores_on` says that the fact is over this table.
pub proof fn lemma_upload_table(d: DeploymentData, q: int, t: SpecTableShape, ids: KvIds)
    requires
        apart_in(d, q, ids),
        plan_reads(d, q, t),
        is_table(t, ids.block),
    ensures
        cache_fits(ids, d.plans@[q].frame.params@, t),
{
    reveal(apart_in);
    let p = d.plans@[q];
    let (u, j, i) = choose|u: int, j: int, i: int|
        0 <= u < p.units@.len() && 0 <= j
            < d.contracts@[p.units@[u].contract.0 as int].events@.len() && 0 <= i
            < d.contracts@[p.units@[u].contract.0 as int].events@[j].int_pre@.len() && (
        #[trigger] d.contracts@[p.units@[u].contract.0 as int].events@[j].int_pre@[i]).den()
            == kv_fact(ids);
    lemma_cache_reads(d, q, t, (u, j, i), ids);
}

/// **Upload `u` is the plan's**: `c` is its chain, from an inbox that is a part of the block, by
/// the slot, to the GPU buffer. Each of its facts that the check does not evaluate has the form
/// that is noted: the copy's, or the cache write's over the plan's own page table (`table_ids`).
#[verifier::opaque]
pub open spec fn upload_opened(
    d: DeploymentData,
    q: int,
    r: InvocationPlaces,
    u: BlockUpload,
    c: StagedCopy,
) -> bool {
    let facts = stated(d.contracts@, u.contract as int);
    &&& part_copy(d, q, c) && c.upload == u.unit && c.dst == u.dev && c.slot == u.slot && c.inbox
        == u.part.buffer
    &&& u.contract == d.plans@[q].units@[u.unit as int].contract.0
    &&& r.parts@.contains(u.part) && u.part.end - u.part.start == c.len
    &&& u.from@.len() == facts.len()
    &&& forall|i: int|
        0 <= i < facts.len() ==> match #[trigger] u.from@[i] {
            FactFrom::Block => true,
            FactFrom::Copy => of_copy(facts[i], u),
            FactFrom::Table(ids) => of_table(facts[i].den(), ids) && table_ids(d, q, r, ids, c),
        }
}

/// Some chain of plan `q` makes upload `u` the plan's (`upload_opened`).
#[verifier::opaque]
pub open spec fn upload_known(
    d: DeploymentData,
    q: int,
    r: InvocationPlaces,
    u: BlockUpload,
) -> bool {
    exists|c: StagedCopy| upload_opened(d, q, r, u, c)
}

/// Cell `c` of frame `f` lies in a buffer on a host.
// verus-lint: allow(no-new-open-spec): the device of a buffer, read off the plan's data
pub open spec fn cell_on_host(d: DeploymentData, f: FrameData, c: CellData) -> bool {
    let b = c.buffer.0;
    b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len() && {
        let x = f.allocs@[f.buffers@[b as int].alloc as int].device;
        x < d.devices@.len() && d.devices@[x as int].kind is Host
    }
}

/// The first event of unit `u` of plan `q` writes only in buffers on hosts. Such a copy moves
/// bytes to a host, and takes none of the record's block to a GPU.
#[verifier::opaque]
pub open spec fn copies_words_to_host(d: DeploymentData, q: int, u: int) -> bool {
    let ws = d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[0].writes@;
    forall|w: int, c: int|
        0 <= w < ws.len() && 0 <= c < ws[w].write_units@.len() ==> cell_on_host(
            d,
            d.plans@[q].frame,
            #[trigger] ws[w].write_units@[c],
        )
}

/// Unit `u` of plan `q` is a copy from a host to a GPU (its first launch has a peer, and it copies
/// nothing to a host) that states a fact after it. A copy to a host is not meant: it states that
/// its words arrive as they are, which its own bytes make true, and no staged byte decides that.
// verus-lint: allow(no-new-open-spec): the units whose facts a record owes, read off the plan's data
pub open spec fn copy_states(d: DeploymentData, q: int, u: int) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    k.events@.len() > 0 && k.events@[0].launches@.len() > 0
        && k.events@[0].launches@[0].peer is Some && k.events@[0].int_post@.len() > 0
        && !copies_words_to_host(d, q, u)
}

/// **Every copy of plan `q` that takes bytes to a GPU asks nothing of the memory before it.** What
/// a plan never writes (`never_written`) is said of the memories that an event's `int_pre` admits.
/// For a copy with an `int_pre` that no memory meets, that would say nothing.
#[verifier::opaque]
pub open spec fn copies_ask_nothing(d: DeploymentData, q: int) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> {
            let k = d.contracts@[(#[trigger] d.plans@[q].units@[u]).contract.0 as int];
            k.events@.len() > 0 && k.events@[0].launches@.len() > 0
                && k.events@[0].launches@[0].peer is Some && !copies_words_to_host(d, q, u)
                ==> k.events@[0].int_pre@.len() == 0
        }
}

/// **The uploads are all those of plan `q` that state facts**: each is the plan's, and every copy
/// to a GPU that states a fact is one of them, so it takes a part of the block. No copy to a GPU
/// asks anything of the memory before it.
#[verifier::opaque]
pub open spec fn uploads_opened(
    d: DeploymentData,
    q: int,
    r: InvocationPlaces,
    us: Seq<BlockUpload>,
) -> bool {
    &&& forall|x: int| 0 <= x < us.len() ==> upload_known(d, q, r, #[trigger] us[x])
    &&& uploads_ordered(d.contracts@, us)
    &&& copies_ask_nothing(d, q)
    &&& forall|u: int|
        0 <= u < d.plans@[q].units@.len() && #[trigger] copy_states(d, q, u) ==> exists|x: int|
            0 <= x < us.len() && (#[trigger] us[x]).unit == u
}

/// The uploads of a record's plan, as the record check takes them.
#[derive(Clone, Copy)]
pub struct BlockUploads<'a> {
    /// The deployment's contracts, whose events state the facts.
    pub contracts: &'a [ContractData],
    /// The uploads (`open_uploads`).
    pub list: &'a [BlockUpload],
}

impl BlockUploads<'_> {
    /// The list meets what verified startup says of it (`uploads_ordered`).
    // verus-lint: allow(no-new-open-spec): the premise at the two lists
    pub open spec fn wf(self) -> bool {
        uploads_ordered(self.contracts@, self.list@)
    }
}

/// The two buffers of the first word pair that the facts state: the one that is written and the one
/// that is read.
fn first_pair(facts: &[AssertData]) -> Option<(BufferIx, BufferIx)> {
    let mut i: usize = 0;
    while i < facts.len()
        decreases facts@.len() - i,
    {
        if let Some((x, y, _)) = pair_of(&facts[i]) {
            return Some((x, y));
        }
        i += 1;
    }
    None
}

/// Whether the words of `a` lie in the buffers `x` and `y`.
fn words_in(a: &AffineData, x: BufferIx, y: BufferIx) -> bool {
    let mut i: usize = 0;
    while i < a.words.len()
        decreases a.words@.len() - i,
    {
        let b = a.words[i].1.buffer.0;
        if b != x.0 && b != y.0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether the staged bytes of `x` and `y` can decide `f`: a fact about integers whose words lie in
/// them, and for an `Apart` fact only if both families have one coordinate. Nothing rests on the
/// answer: a fact that the bytes do not decide refuses its record.
fn staged_only(f: &AssertData, x: BufferIx, y: BufferIx) -> bool {
    match f {
        AssertData::AllHold { guards, conclusion, .. } => term_staged(
            guards.as_slice(),
            conclusion,
            x,
            y,
        ),
        AssertData::Distinct { guards, value, .. } => term_staged(guards.as_slice(), value, x, y),
        AssertData::Apart { left, right } => left.rank == 1 && right.rank == 1 && term_staged(
            left.guards.as_slice(),
            &left.value,
            x,
            y,
        ) && term_staged(right.guards.as_slice(), &right.value, x, y),
        AssertData::Stores { .. } => false,
    }
}

/// Whether the words of the guards and of the term lie in `x` or `y`.
fn term_staged(guards: &[AffineData], last: &AffineData, x: BufferIx, y: BufferIx) -> bool {
    let mut i: usize = 0;
    while i < guards.len()
        decreases guards@.len() - i,
    {
        if !words_in(&guards[i], x, y) {
            return false;
        }
        i += 1;
    }
    words_in(last, x, y)
}

/// `x` is what makes fact `f` of the copy with chain `c` true, where the cache writes of the
/// block's stores have the ids `ids`.
#[verifier::opaque]
pub open spec fn fact_source_right(
    x: FactFrom,
    f: AssertData,
    c: StagedCopy,
    ids: Seq<KvIds>,
) -> bool {
    match x {
        FactFrom::Block => true,
        FactFrom::Copy => exists|n: i64| #[trigger]
            equality_half(f, c.dst.0, c.slot.0, n, c.len as int),
        FactFrom::Table(y) => of_table(f.den(), y) && ids.contains(y),
    }
}

/// The ids in the list `ids` whose cache write states `f` of the page table.
fn known_ids(f: &AssertData, ids: &[KvIds]) -> (r: Option<KvIds>)
    ensures
        r matches Some(y) ==> of_table(f.den(), y) && ids@.contains(y),
{
    let mut n: usize = 0;
    while n < ids.len()
        invariant
            n <= ids@.len(),
        decreases ids@.len() - n,
    {
        let x = ids[n];
        let kv = x.cells > i64::MIN && x.starts.at < i64::MAX && int_fact_eq(f, &kv_fact_data(&x));
        if kv || slot_fact_matches(f, &x, false) || slot_fact_matches(f, &x, true) {
            assert(ids@[n as int] == x);
            return Some(x);
        }
        n += 1;
    }
    None
}

/// What makes fact `f` of the upload with chain `c` true, where the cache writes of the block's
/// stores have the ids `ids`.
fn fact_from(f: &AssertData, c: &StagedCopy, ids: &[KvIds]) -> (r: Option<FactFrom>)
    ensures
        r matches Some(x) ==> fact_source_right(x, *f, *c, ids@),
{
    proof {
        reveal(fact_source_right);
    }
    if let Some((x, y, n)) = pair_of(f) {
        if n >= 0 && 4 * n as i128 <= c.len as i128 && ((x.0 == c.dst.0 && y.0 == c.slot.0) || (x.0
            == c.slot.0 && y.0 == c.dst.0)) {
            proof {
                lemma_half(*f, c.dst.0, c.slot.0, n, c.len as int);
            }
            return Some(FactFrom::Copy);
        }
    }
    if let Some(x) = known_ids(f, ids) {
        return Some(FactFrom::Table(x));
    }
    if staged_only(f, c.dst, c.slot) {
        Some(FactFrom::Block)
    } else {
        None
    }
}

/// Whether each fact of `u` that the block's bytes decide is `v`'s at the same position, with the
/// GPU buffer renamed (`upload_like`).
fn check_upload_like(ks: &[ContractData], v: &BlockUpload, u: &BlockUpload) -> (r: bool)
    requires
        upload_fits(ks@, *v) && upload_fits(ks@, *u),
        v.like is None && v.part == u.part && v.dev != v.slot,
    ensures
        r ==> upload_like(ks@, *v, *u),
{
    proof {
        reveal(upload_fits);
    }
    let (fv, fu) = (&ks[v.contract].events[0].int_post, &ks[u.contract].events[0].int_post);
    if fv.len() != fu.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < fu.len()
        invariant
            i <= fu@.len() == fv@.len(),
            fv@ == stated(ks@, v.contract as int) && fu@ == stated(ks@, u.contract as int),
            v.from@.len() == fv@.len() && u.from@.len() == fu@.len(),
            forall|k: int|
                0 <= k < i && #[trigger] u.from@[k] is Block ==> v.from@[k] is Block
                    && fact_renamed(
                    fv@[k].den(),
                    fu@[k].den(),
                    BufferId(v.dev.0 as nat),
                    BufferId(u.dev.0 as nat),
                ),
        decreases fu@.len() - i,
    {
        if let FactFrom::Block = u.from[i] {
            let same = check_fact_renamed(&fv[i], &fu[i], v.dev, u.dev);
            if !matches!(v.from[i], FactFrom::Block) || !same {
                return false;
            }
        }
        i += 1;
    }
    proof {
        reveal(upload_like);
    }
    true
}

/// The first upload of `us` that takes `part`.
fn first_of(us: &[BlockUpload], part: InboxPart) -> (r: Option<usize>)
    ensures
        r matches Some(y) ==> y < us@.len() && us@[y as int].part == part
            && us@[y as int].like is None,
{
    let mut y: usize = 0;
    while y < us.len()
        invariant
            y <= us@.len(),
        decreases us@.len() - y,
    {
        let p = us[y].part;
        if p.buffer.0 == part.buffer.0 && p.start == part.start && p.end == part.end
            && us[y].like.is_none() {
            return Some(y);
        }
        y += 1;
    }
    None
}

/// A half of the copy's word equality over the chain's bytes is one over the part's bytes.
proof fn lemma_of_copy(f: AssertData, c: StagedCopy, ids: Seq<KvIds>, u: BlockUpload)
    requires
        fact_source_right(FactFrom::Copy, f, c, ids),
        u.dev == c.dst && u.slot == c.slot && u.part.end - u.part.start == c.len,
    ensures
        of_copy(f, u),
{
    reveal(of_copy);
    reveal(fact_source_right);
    let n = choose|n: i64| #[trigger] equality_half(f, c.dst.0, c.slot.0, n, c.len as int);
    assert(equality_half(f, u.dev.0, u.slot.0, n, u.part.end - u.part.start));
}

/// The part of the block that inbox `b` holds, if it has `n` bytes.
fn part_at(parts: &[InboxPart], b: BufferIx, n: usize) -> (r: Option<InboxPart>)
    ensures
        r matches Some(p) ==> parts@.contains(p) && p.buffer == b && p.end - p.start == n,
{
    let mut i: usize = 0;
    while i < parts.len()
        decreases parts@.len() - i,
    {
        let p = parts[i];
        if p.buffer.0 == b.0 && p.start <= p.end && p.end - p.start == n {
            return Some(p);
        }
        i += 1;
    }
    None
}

/// Whether an event of plan `q` asks for the cache fact of `ids` before it runs.
fn asks_fact(d: &DeploymentData, q: usize, ids: &KvIds) -> (r: bool)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r ==> apart_in(*d, q as int, *ids),
{
    if ids.cells == i64::MIN || ids.starts.at == i64::MAX {
        return false;
    }
    let want = kv_fact_data(ids);
    let units = &d.plans[q].units;
    let mut u: usize = 0;
    while u < units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *units == d.plans@[q as int].units,
            want.den() == kv_fact(*ids),
        decreases units@.len() - u,
    {
        proof {
            coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        }
        let ci = units[u].contract.0;
        let nk = d.contracts.len();
        assert(ci < nk as u64);
        let events = &d.contracts[ci as usize].events;
        let mut j: usize = 0;
        while j < events.len()
            invariant
                q < d.plans@.len(),
                *units == d.plans@[q as int].units,
                want.den() == kv_fact(*ids),
                u < units@.len(),
                ci == units@[u as int].contract.0,
                *events == d.contracts@[ci as int].events,
            decreases events@.len() - j,
        {
            let pre = &events[j].int_pre;
            let mut i: usize = 0;
            while i < pre.len()
                invariant
                    q < d.plans@.len(),
                    *units == d.plans@[q as int].units,
                    want.den() == kv_fact(*ids),
                    u < units@.len(),
                    ci == units@[u as int].contract.0,
                    *events == d.contracts@[ci as int].events,
                    j < events@.len(),
                    *pre == events@[j as int].int_pre,
                decreases pre@.len() - i,
            {
                if int_fact_eq(&pre[i], &want) {
                    proof {
                        reveal(apart_in);
                        let p = d.plans@[q as int];
                        assert(d.contracts@[p.units@[u as int].contract.0 as int].events@[j as int].int_pre@[i as int].den()
                            == kv_fact(*ids));
                    }
                    return true;
                }
                i += 1;
            }
            j += 1;
        }
        u += 1;
    }
    false
}

/// The ids of each cache write whose facts are among `facts`. They are over the plan's own places
/// and the upload's chain, both in `at`: the ids of a cache fact that an event of the plan asks
/// for, with the places' parameter for the batched requests. One upload takes the whole block, so
/// it states the facts of every store whose tables lie there.
fn ids_of(
    d: &DeploymentData,
    q: usize,
    facts: &[AssertData],
    at: (&InvocationPlaces, &StagedCopy),
    cs: &mut CopyChains,
    steps: &mut u64,
) -> (r: Result<Vec<KvIds>, PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        part_copy(*d, q as int, *at.1),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(l) ==> forall|n: int|
            0 <= n < l@.len() ==> table_ids(*d, q as int, *at.0, #[trigger] l@[n], *at.1),
{
    let mut l: Vec<KvIds> = Vec::new();
    let mut i: usize = 0;
    while i < facts.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            part_copy(*d, q as int, *at.1),
            cs.of(*d, q as int),
            forall|n: int|
                0 <= n < l@.len() ==> table_ids(*d, q as int, *at.0, #[trigger] l@[n], *at.1),
        decreases facts@.len() - i,
    {
        if let Some(ids) = read_kv_ids(&facts[i]) {
            let (t2, c2) = cells_from(d, q, ids, cs, steps)?;
            let of = match store_with(at.0.cells.as_slice(), &t2) {
                Some(e) => e,
                None => return Err(PlanPlacesFault::CellsDiffer),
            };
            if !same_copy(&c2, at.1) || !has_block(at.0.cells[of].blocks.as_slice(), ids.block) {
                return Err(PlanPlacesFault::CellsDiffer);
            }
            let requests = match at.0.requests_param {
                Some(p) => p == ids.reqs.0,
                None => false,
            };
            let asked = asks_fact(d, q, &ids);
            if !requests || !asked {
                return Err(PlanPlacesFault::UploadTable);
            }
            proof {
                reveal(cells_opened);
                assert(cells_opened(*d, q as int, at.0.cells@[of as int].at, ids, *at.1));
                reveal(table_ids);
            }
            l.push(ids);
        }
        i += 1;
    }
    Ok(l)
}

/// The upload of unit `at.0`, whose contract has number `at.1`.
fn open_upload(
    d: &DeploymentData,
    q: usize,
    places: &InvocationPlaces,
    at: (usize, usize),
    cs: &mut CopyChains,
    steps: &mut u64,
) -> (r: Result<BlockUpload, PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        at.0 < d.plans@[q as int].units@.len() && at.1
            == d.plans@[q as int].units@[at.0 as int].contract.0,
        at.1 < d.contracts@.len() && d.contracts@[at.1 as int].events@.len() > 0,
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(x) ==> x.unit == at.0 && x.contract == at.1 && x.like is None && upload_fits(
            d.contracts@,
            x,
        ) && upload_known(*d, q as int, *places, x),
{
    proof {
        reveal(upload_fits);
        reveal(upload_known);
    }
    let (u, k) = at;
    let facts = d.contracts[k].events[0].int_post.as_slice();
    let Some((dev, slot)) = first_pair(facts) else {
        return Err(PlanPlacesFault::UploadApart);
    };
    let c = cs.chain(d, q, dev, steps)?;
    if c.upload != u || c.slot.0 != slot.0 {
        return Err(PlanPlacesFault::UploadApart);
    }
    let Some(part) = part_at(places.parts.as_slice(), c.inbox, c.len) else {
        return Err(PlanPlacesFault::UploadApart);
    };
    let ids = ids_of(d, q, facts, (places, &c), cs, steps)?;
    let mut from: Vec<FactFrom> = Vec::new();
    let mut i: usize = 0;
    while i < facts.len()
        invariant
            i <= facts@.len(),
            from@.len() == i,
            forall|k: int|
                0 <= k < i ==> fact_source_right(#[trigger] from@[k], facts@[k], c, ids@),
            cs.of(*d, q as int),
        decreases facts@.len() - i,
    {
        match fact_from(&facts[i], &c, ids.as_slice()) {
            Some(x) => from.push(x),
            None => return Err(PlanPlacesFault::UploadFact),
        }
        i += 1;
    }
    let x = BlockUpload { unit: u, contract: k, part, slot: c.slot, dev: c.dst, from, like: None };
    proof {
        assert(facts@ == stated(d.contracts@, k as int));
        assert(upload_opened(*d, q as int, *places, x, c)) by {
            reveal(upload_opened);
            assert forall|i: int| 0 <= i < facts@.len() implies match #[trigger] x.from@[i] {
                FactFrom::Block => true,
                FactFrom::Copy => of_copy(facts@[i], x),
                FactFrom::Table(ids) => of_table(facts@[i].den(), ids) && table_ids(
                    *d,
                    q as int,
                    *places,
                    ids,
                    c,
                ),
            } by {
                assert(fact_source_right(from@[i], facts@[i], c, ids@));
                reveal(fact_source_right);
                if from@[i] is Copy {
                    lemma_of_copy(facts@[i], c, ids@, x);
                }
                if let FactFrom::Table(y) = from@[i] {
                    lemma_one_of(*d, q as int, *places, ids@, y, c);
                }
            }
        }
        assert(upload_fits(d.contracts@, x)) by {
            assert forall|i: int|
                0 <= i < x.from@.len() && #[trigger] x.from@[i] is Copy implies of_copy(
                facts@[i],
                x,
            ) by {
                assert(fact_source_right(from@[i], facts@[i], c, ids@));
                lemma_of_copy(facts@[i], c, ids@, x);
            }
        }
    }
    Ok(x)
}

/// What holds of the ids of every store holds of one of them.
proof fn lemma_one_of(
    d: DeploymentData,
    q: int,
    r: InvocationPlaces,
    ids: Seq<KvIds>,
    y: KvIds,
    c: StagedCopy,
)
    requires
        ids.contains(y),
        forall|n: int| 0 <= n < ids.len() ==> table_ids(d, q, r, #[trigger] ids[n], c),
    ensures
        table_ids(d, q, r, y, c),
{
    let n = choose|n: int| 0 <= n < ids.len() && ids[n] == y;
    assert(table_ids(d, q, r, ids[n], c));
}

/// Checks `copies_ask_nothing`: the first copy to a GPU that asks something is refused by its unit.
fn check_copies(d: &DeploymentData, q: usize) -> (r: Result<(), PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> copies_ask_nothing(*d, q as int),
{
    let units = &d.plans[q].units;
    let mut u: usize = 0;
    while u < units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            u <= units@.len(),
            *units == d.plans@[q as int].units,
            forall|v: int|
                0 <= v < u ==> {
                    let k = d.contracts@[(
                    #[trigger] d.plans@[q as int].units@[v]).contract.0 as int];
                    k.events@.len() > 0 && k.events@[0].launches@.len() > 0
                        && k.events@[0].launches@[0].peer is Some && !copies_words_to_host(
                        *d,
                        q as int,
                        v,
                    ) ==> k.events@[0].int_pre@.len() == 0
                },
        decreases units@.len() - u,
    {
        proof {
            coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        }
        let ci = units[u].contract.0;
        let nk = d.contracts.len();
        assert(ci < nk as u64);
        let events = &d.contracts[ci as usize].events;
        if !events.is_empty() && !events[0].launches.is_empty()
            && events[0].launches[0].peer.is_some() && !events[0].int_pre.is_empty()
            && !check_unit_copies_to_host(d, q, u) {
            return Err(PlanPlacesFault::UploadAsks { unit: u });
        }
        u += 1;
    }
    proof {
        reveal(copies_ask_nothing);
    }
    Ok(())
}

/// Whether unit `u` copies bytes to a host. `true` proves `copies_words_to_host`; `false` proves
/// nothing.
fn check_unit_copies_to_host(d: &DeploymentData, q: usize, u: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len(),
        d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].events@.len() > 0,
    ensures
        r ==> copies_words_to_host(*d, q as int, u as int),
{
    let f = &d.plans[q].frame;
    let ci = d.plans[q].units[u].contract.0;
    proof {
        reveal(copies_words_to_host);
    }
    let nk = d.contracts.len();
    assert(ci < nk as u64);
    let ws = &d.contracts[ci as usize].events[0].writes;
    let mut w: usize = 0;
    while w < ws.len()
        invariant
            w <= ws@.len(),
            ws@
                == d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].events@[0].writes@,
            *f == d.plans@[q as int].frame,
            forall|x: int, c: int|
                0 <= x < w && 0 <= c < ws@[x].write_units@.len() ==> cell_on_host(
                    *d,
                    *f,
                    #[trigger] ws@[x].write_units@[c],
                ),
        decreases ws@.len() - w,
    {
        let cells = &ws[w].write_units;
        let mut c: usize = 0;
        while c < cells.len()
            invariant
                w < ws@.len() && *cells == ws@[w as int].write_units,
                c <= cells@.len(),
                *f == d.plans@[q as int].frame,
                forall|x: int, y: int|
                    0 <= x < w && 0 <= y < ws@[x].write_units@.len() ==> cell_on_host(
                        *d,
                        *f,
                        #[trigger] ws@[x].write_units@[y],
                    ),
                forall|y: int|
                    0 <= y < c ==> cell_on_host(*d, *f, #[trigger] ws@[w as int].write_units@[y]),
            decreases cells@.len() - c,
        {
            let b = cells[c].buffer.0;
            if b >= f.buffers.len() as u64 {
                return false;
            }
            let a = f.buffers[b as usize].alloc;
            if a >= f.allocs.len() as u64 {
                return false;
            }
            let x = f.allocs[a as usize].device;
            if x >= d.devices.len() as u64
                || !matches!(d.devices[x as usize].kind, DeviceKindData::Host) {
                return false;
            }
            c += 1;
        }
        w += 1;
    }
    true
}

/// **The uploads that take a record's block of plan `q` to the GPUs, with what makes each of their
/// facts true**, found once at open. A plan is refused by name if one of its copies states a fact
/// and takes no part of the block, or states a fact that no staged byte decides and that is not one
/// of the cache write's over the page table: nothing could show that it holds.
pub fn open_uploads(
    d: &DeploymentData,
    q: usize,
    places: &InvocationPlaces,
    cs: &mut CopyChains,
    steps: &mut u64,
) -> (r: Result<Vec<BlockUpload>, PlanPlacesFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(us) ==> uploads_opened(*d, q as int, *places, us@),
{
    check_copies(d, q)?;
    let units = &d.plans[q].units;
    let mut us: Vec<BlockUpload> = Vec::new();
    let mut u: usize = 0;
    proof {
        reveal(uploads_ordered);
    }
    while u < units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            u <= units@.len(),
            *units == d.plans@[q as int].units,
            cs.of(*d, q as int),
            uploads_ordered(d.contracts@, us@),
            forall|x: int|
                0 <= x < us@.len() ==> upload_known(*d, q as int, *places, #[trigger] us@[x]),
            forall|v: int|
                0 <= v < u && #[trigger] copy_states(*d, q as int, v) ==> exists|x: int|
                    0 <= x < us@.len() && (#[trigger] us@[x]).unit == v,
        decreases units@.len() - u,
    {
        proof {
            coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        }
        let ci = units[u].contract.0;
        let nk = d.contracts.len();
        assert(ci < nk as u64);
        let k = ci as usize;
        let events = &d.contracts[k].events;
        let ghost before = us@;
        if !events.is_empty() && !events[0].launches.is_empty()
            && events[0].launches[0].peer.is_some() && !events[0].int_post.is_empty()
            && !check_unit_copies_to_host(d, q, u) {
            let mut x = open_upload(d, q, places, (u, k), cs, steps)?;
            let ghost x0 = x;
            if let Some(y) = first_of(us.as_slice(), x.part) {
                proof {
                    reveal(uploads_ordered);
                    assert(upload_fits(d.contracts@, us@[y as int]));
                }
                // A GPU whose copy states other facts of the part, because it runs other layers,
                // has its own evaluated.
                if us[y].dev.0 != us[y].slot.0 && check_upload_like(
                    d.contracts.as_slice(),
                    &us[y],
                    &x,
                ) {
                    x.like = Some(y);
                }
            }
            proof {
                lemma_like_set(*d, q as int, *places, x0, x);
            }
            us.push(x);
            proof {
                lemma_uploads_ordered_push(d.contracts@, before, x);
                assert(us@ == before.push(x));
                assert(us@[before.len() as int].unit == u);
                assert forall|k: int| 0 <= k < us@.len() implies upload_known(
                    *d,
                    q as int,
                    *places,
                    #[trigger] us@[k],
                ) by {
                    if k < before.len() {
                        assert(us@[k] == before[k]);
                    }
                }
            }
        }
        proof {
            assert forall|v: int|
                0 <= v < u + 1 && #[trigger] copy_states(*d, q as int, v) implies exists|x: int|
                0 <= x < us@.len() && (#[trigger] us@[x]).unit == v by {
                if v < u {
                    lemma_listed_still(before, us@, v);
                }
            }
        }
        u += 1;
    }
    proof {
        reveal(uploads_opened);
    }
    Ok(us)
}

/// A unit that is in a list is also in a longer list that begins with it.
proof fn lemma_listed_still(a: Seq<BlockUpload>, b: Seq<BlockUpload>, v: int)
    requires
        a.len() <= b.len() && forall|x: int| 0 <= x < a.len() ==> #[trigger] b[x] == a[x],
        exists|x: int| 0 <= x < a.len() && (#[trigger] a[x]).unit == v,
    ensures
        exists|x: int| 0 <= x < b.len() && (#[trigger] b[x]).unit == v,
{
    let x = choose|x: int| 0 <= x < a.len() && (#[trigger] a[x]).unit == v;
    assert(b[x] == a[x]);
}

/// A half of one upload's word equality is also one of another upload with the same buffers and
/// part.
proof fn lemma_same_copy(f: AssertData, a: BlockUpload, b: BlockUpload)
    requires
        of_copy(f, a),
        a.dev == b.dev && a.slot == b.slot && a.part == b.part,
    ensures
        of_copy(f, b),
{
    reveal(of_copy);
    let n = choose|n: i64| #[trigger]
        equality_half(f, a.dev.0, a.slot.0, n, a.part.end - a.part.start);
    assert(equality_half(f, b.dev.0, b.slot.0, n, b.part.end - b.part.start));
}

/// Setting `like` of an upload changes nothing that is said of it.
proof fn lemma_like_set(
    d: DeploymentData,
    q: int,
    r: InvocationPlaces,
    a: BlockUpload,
    b: BlockUpload,
)
    requires
        b == (BlockUpload { like: b.like, ..a }),
        upload_known(d, q, r, a),
        upload_fits(d.contracts@, a),
    ensures
        upload_known(d, q, r, b),
        upload_fits(d.contracts@, b),
        forall|v: BlockUpload| #[trigger]
            upload_like(d.contracts@, v, a) ==> upload_like(d.contracts@, v, b),
{
    reveal(upload_known);
    reveal(upload_fits);
    reveal(upload_opened);
    reveal(upload_like);
    let c = choose|c: StagedCopy| upload_opened(d, q, r, a, c);
    let facts = stated(d.contracts@, a.contract as int);
    assert forall|i: int| 0 <= i < facts.len() && #[trigger] b.from@[i] is Copy implies of_copy(
        facts[i],
        b,
    ) by {
        assert(a.from@[i] is Copy && of_copy(facts[i], a));
        lemma_same_copy(facts[i], a, b);
    }
    assert(upload_opened(d, q, r, b, c)) by {
        assert forall|i: int| 0 <= i < facts.len() implies match #[trigger] b.from@[i] {
            FactFrom::Block => true,
            FactFrom::Copy => of_copy(facts[i], b),
            FactFrom::Table(ids) => of_table(facts[i].den(), ids) && table_ids(d, q, r, ids, c),
        } by {
            assert(a.from@[i] == b.from@[i]);
            if a.from@[i] is Copy {
                lemma_same_copy(facts[i], a, b);
            }
        }
    }
}

/// The list stays in order when one more upload is added.
proof fn lemma_uploads_ordered_push(ks: Seq<ContractData>, us: Seq<BlockUpload>, x: BlockUpload)
    requires
        uploads_ordered(ks, us),
        upload_fits(ks, x),
        x.like matches Some(y) ==> y < us.len() && upload_like(ks, us[y as int], x),
    ensures
        uploads_ordered(ks, us.push(x)),
{
    reveal(uploads_ordered);
    let n = us.push(x);
    assert forall|k: int| 0 <= k < n.len() implies upload_fits(ks, #[trigger] n[k]) by {
        if k < us.len() {
            assert(n[k] == us[k]);
        }
    }
    assert forall|k: int| 0 <= k < n.len() implies ((#[trigger] n[k]).like matches Some(y) ==> y < k
        && upload_like(ks, n[y as int], n[k])) by {
        if k < us.len() {
            assert(n[k] == us[k]);
        }
    }
}

/// Why a block is refused: this fact of this unit does not hold of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UploadFault {
    /// The plan's unit.
    pub unit: usize,
    /// The fact, by its position after the unit's event.
    pub fact: usize,
    /// Why.
    pub cause: FactCause,
}

/// **Evaluates each fact of the block's uploads** that the staged bytes decide, once for all GPUs
/// that state the same facts. It allocates nothing once `scratch` has grown.
pub fn check_uploads(
    block: &[u8],
    params: &[i64],
    ks: &[ContractData],
    us: &[BlockUpload],
    scratch: &mut FactScratch,
) -> (r: Result<(), UploadFault>)
    requires
        uploads_ordered(ks@, us@),
    ensures
        r is Ok ==> uploads_hold(block@, params@, ks@, us@),
{
    proof {
        reveal(uploads_ordered);
    }
    let mut x: usize = 0;
    while x < us.len()
        invariant
            x <= us@.len(),
            uploads_ordered(ks@, us@),
            forall|y: int|
                0 <= y < x && (#[trigger] us@[y]).like is None ==> upload_holds(
                    block@,
                    params@,
                    stated(ks@, us@[y].contract as int),
                    us@[y],
                ),
        decreases us@.len() - x,
    {
        if us[x].like.is_none() {
            proof {
                reveal(uploads_ordered);
                assert(upload_fits(ks@, us@[x as int]));
            }
            check_upload(block, params, ks, &us[x], scratch)?;
        }
        x += 1;
    }
    proof {
        reveal(uploads_hold);
        assert forall|x: int| 0 <= x < us@.len() implies #[trigger] upload_holds(
            block@,
            params@,
            stated(ks@, us@[x].contract as int),
            us@[x],
        ) by {
            reveal(uploads_ordered);
            assert(upload_fits(ks@, us@[x]));
            if let Some(y) = us@[x].like {
                assert(upload_like(ks@, us@[y as int], us@[x]));
                assert(us@[y as int].like is None) by {
                    reveal(upload_like);
                }
                lemma_like_holds(block@, params@, ks@, us@[y as int], us@[x]);
            }
        }
    }
    Ok(())
}

/// Fact `i` of upload `u` holds in every memory with the block at the upload's two ends.
// verus-lint: allow(bytes): the block's bytes, as `upload_holds` has them
#[verifier::opaque]
pub open spec fn one_fact_holds(
    bytes: Seq<u8>,
    params: Seq<i64>,
    facts: Seq<AssertData>,
    u: BlockUpload,
    i: int,
) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        block_in(m, args, upload_ends(u), bytes) && params_are(params, args) ==> fact_in(
            m,
            args,
            facts[i],
        )
}

/// **Checks one fact alone**, as [`check_uploads`] does: fact `i` of upload `u`, evaluated on the
/// block's bytes.
pub fn check_fact(
    block: &[u8],
    params: &[i64],
    ks: &[ContractData],
    u: &BlockUpload,
    i: usize,
    scratch: &mut FactScratch,
) -> (r: Result<(), UploadFault>)
    requires
        upload_fits(ks@, *u),
    ensures
        r is Ok ==> one_fact_holds(block@, params@, stated(ks@, u.contract as int), *u, i as int),
{
    proof {
        reveal(upload_fits);
    }
    let facts = &ks[u.contract].events[0].int_post;
    if u.part.end < u.part.start || u.part.end > block.len() || i >= facts.len() {
        return Err(UploadFault { unit: u.unit, fact: i, cause: FactCause::NoValue });
    }
    let bytes = slice_subrange(block, u.part.start, u.part.end);
    let tables = [
        StagedTable { buffer: u.dev, offset: 0, bytes },
        StagedTable { buffer: u.slot, offset: 0, bytes },
    ];
    let staged: &[StagedTable] = &tables;
    match decide(&facts[i], &[], params, staged, scratch) {
        Ok(FactVerdict::Decided) => {},
        Ok(_) => return Err(UploadFault { unit: u.unit, fact: i, cause: FactCause::NotProved }),
        Err(cause) => return Err(UploadFault { unit: u.unit, fact: i, cause }),
    }
    proof {
        assert(facts@ == stated(ks@, u.contract as int));
        reveal(one_fact_holds);
        assert forall|m: Mem, args: Args| #[trigger]
            block_in(m, args, upload_ends(*u), block@) && params_are(params@, args) implies fact_in(
            m,
            args,
            facts@[i as int],
        ) by {
            lemma_ends_staged(m, args, *u, block@, staged@);
            lemma_decided(params@, staged@, facts@[i as int], m, args);
        }
    }
    Ok(())
}

/// Checks the facts of one upload, as `check_uploads` does.
fn check_upload(
    block: &[u8],
    params: &[i64],
    ks: &[ContractData],
    u: &BlockUpload,
    scratch: &mut FactScratch,
) -> (r: Result<(), UploadFault>)
    requires
        upload_fits(ks@, *u),
    ensures
        r is Ok ==> upload_holds(block@, params@, stated(ks@, u.contract as int), *u),
{
    proof {
        reveal(upload_fits);
    }
    if u.part.end < u.part.start || u.part.end > block.len() {
        return Err(UploadFault { unit: u.unit, fact: 0, cause: FactCause::NoValue });
    }
    let facts = &ks[u.contract].events[0].int_post;
    let bytes = slice_subrange(block, u.part.start, u.part.end);
    let tables = [
        StagedTable { buffer: u.dev, offset: 0, bytes },
        StagedTable { buffer: u.slot, offset: 0, bytes },
    ];
    let staged: &[StagedTable] = &tables;
    let mut i: usize = 0;
    while i < facts.len()
        invariant
            i <= facts@.len(),
            facts@.len() == u.from@.len(),
            forall|k: int|
                0 <= k < i && #[trigger] u.from@[k] is Block ==> decided(
                    params@,
                    staged@,
                    facts@[k],
                ),
        decreases facts@.len() - i,
    {
        if let FactFrom::Block = u.from[i] {
            match decide(&facts[i], &[], params, staged, scratch) {
                Ok(FactVerdict::Decided) => {},
                Ok(_) => return Err(
                    UploadFault { unit: u.unit, fact: i, cause: FactCause::NotProved },
                ),
                Err(cause) => return Err(UploadFault { unit: u.unit, fact: i, cause }),
            }
        }
        i += 1;
    }
    proof {
        assert(facts@ == stated(ks@, u.contract as int));
        lemma_upload_holds(block@, params@, facts@, *u, staged@);
    }
    Ok(())
}

/// The list `ts` is the two ends of upload `u`, as staged tables.
// verus-lint: allow(bytes): the part's bytes at both ends
spec fn ends_staged(ts: Seq<StagedTable>, u: BlockUpload, bytes: Seq<u8>) -> bool {
    &&& ts.len() == 2 && ts[0].buffer == u.dev && ts[1].buffer == u.slot && ts[0].offset == 0
        && ts[1].offset == 0
    &&& u.part.start <= u.part.end <= bytes.len()
    &&& ts[0].bytes@ == bytes.subrange(u.part.start as int, u.part.end as int) && ts[1].bytes@
        == ts[0].bytes@
}

/// A memory with the block's part at both ends holds the two staged tables.
proof fn lemma_ends_staged(m: Mem, args: Args, u: BlockUpload, bytes: Seq<u8>, ts: Seq<StagedTable>)
    requires
        ends_staged(ts, u, bytes),
        block_in(m, args, upload_ends(u), bytes),
    ensures
        staged_in(m, args, ts),
{
    reveal(tables_are);
    reveal(parts_inside);
    lemma_block_staged(m, args, upload_ends(u), bytes, ts);
}

/// **An upload's facts, from the evaluation**: the staged bytes decide those of the block, and the
/// copy's own hold of any bytes.
proof fn lemma_upload_holds(
    bytes: Seq<u8>,
    params: Seq<i64>,
    facts: Seq<AssertData>,
    u: BlockUpload,
    ts: Seq<StagedTable>,
)
    requires
        ends_staged(ts, u, bytes),
        facts.len() == u.from@.len(),
        forall|k: int|
            0 <= k < facts.len() && #[trigger] u.from@[k] is Block ==> decided(
                params,
                ts,
                facts[k],
            ),
        forall|k: int|
            0 <= k < facts.len() && #[trigger] u.from@[k] is Copy ==> of_copy(facts[k], u),
    ensures
        upload_holds(bytes, params, facts, u),
{
    reveal(upload_holds);
    assert forall|m: Mem, args: Args, i: int| #[trigger]
        block_in(m, args, upload_ends(u), bytes) && params_are(params, args) && 0 <= i < facts.len()
            && !(u.from@[i] is Table) implies fact_in(m, args, #[trigger] facts[i]) by {
        lemma_ends_staged(m, args, u, bytes, ts);
        if u.from@[i] is Block {
            lemma_decided(params, ts, facts[i], m, args);
        } else {
            lemma_copy_in(m, args, facts[i], u, bytes);
        }
    }
}

/// **The facts of a later GPU, from the evaluation of the first one's.** A memory with the part at
/// `u`'s two buffers also has it at `v`'s, under arguments that put `v`'s buffers where `u`'s are.
/// The facts of `v` hold there, and those of `u` are the same facts of the same place.
pub(super) proof fn lemma_like_holds(
    bytes: Seq<u8>,
    params: Seq<i64>,
    ks: Seq<ContractData>,
    v: BlockUpload,
    u: BlockUpload,
)
    requires
        upload_like(ks, v, u),
        upload_fits(ks, u),
        upload_holds(bytes, params, stated(ks, v.contract as int), v),
    ensures
        upload_holds(bytes, params, stated(ks, u.contract as int), u),
{
    reveal(upload_fits);
    let (fv, fu) = (stated(ks, v.contract as int), stated(ks, u.contract as int));
    reveal(upload_like);
    reveal(upload_holds);
    assert forall|m: Mem, args: Args, i: int| #[trigger]
        block_in(m, args, upload_ends(u), bytes) && params_are(params, args) && 0 <= i < fu.len()
            && !(u.from@[i] is Table) implies fact_in(m, args, #[trigger] fu[i]) by {
        if u.from@[i] is Block {
            let a1 = lemma_moved(m, args, bytes, params, v, u);
            assert(v.from@[i] is Block);
            assert(fact_in(m, a1, fv[i]));
            lemma_renamed(
                m,
                a1,
                args,
                fv[i],
                fu[i],
                (BufferId(v.dev.0 as nat), BufferId(u.dev.0 as nat)),
            );
        } else {
            lemma_copy_in(m, args, fu[i], u, bytes);
        }
    }
}

/// The arguments that put `v`'s two buffers where `args` puts `u`'s.
proof fn lemma_moved(
    m: Mem,
    args: Args,
    bytes: Seq<u8>,
    params: Seq<i64>,
    v: BlockUpload,
    u: BlockUpload,
) -> (a1: Args)
    requires
        block_in(m, args, upload_ends(u), bytes),
        params_are(params, args),
        v.part == u.part && v.dev != v.slot,
    ensures
        block_in(m, a1, upload_ends(v), bytes),
        params_are(params, a1),
        same_place(a1, args, BufferId(v.dev.0 as nat), BufferId(u.dev.0 as nat)),
{
    let (vd, vs) = (BufferId(v.dev.0 as nat), BufferId(v.slot.0 as nat));
    let (ud, us) = (BufferId(u.dev.0 as nat), BufferId(u.slot.0 as nat));
    let a1 = Args {
        ints: args.ints,
        base: args.base.insert(vs, args.base[us]).insert(vd, args.base[ud]),
    };
    reveal(block_in);
    reveal(part_in_memory);
    reveal(params_are);
    let (ev, eu) = (upload_ends(v), upload_ends(u));
    assert(part_in_memory(m, args, eu[0], bytes) && part_in_memory(m, args, eu[1], bytes));
    assert(vd != vs);
    assert(a1.base[vd] == args.base[ud] && a1.base[vs] == args.base[us]);
    assert forall|i: int| 0 <= i < ev.len() implies part_in_memory(
        m,
        a1,
        #[trigger] ev[i],
        bytes,
    ) by {
        assert(part_in_memory(m, args, eu[i], bytes));
    }
    a1
}

/// The copy's own word equality holds of the block's bytes at both ends.
pub(super) proof fn lemma_copy_in(m: Mem, args: Args, f: AssertData, u: BlockUpload, bytes: Seq<u8>)
    requires
        of_copy(f, u),
        block_in(m, args, upload_ends(u), bytes),
    ensures
        fact_in(m, args, f),
{
    reveal(of_copy);
    let n = choose|n: i64| #[trigger]
        equality_half(f, u.dev.0, u.slot.0, n, u.part.end - u.part.start);
    let (d, s) = (BufferId(u.dev.0 as nat), BufferId(u.slot.0 as nat));
    let len = u.part.end - u.part.start;
    reveal(block_in);
    reveal(part_in_memory);
    let e = upload_ends(u);
    assert(part_in_memory(m, args, e[0], bytes) && part_in_memory(m, args, e[1], bytes));
    assert(bytes_equal(m, args, u.dev.0, u.slot.0, len)) by {
        reveal(bytes_equal);
        assert forall|j: int| 0 <= j < len implies #[trigger] same_byte(
            m,
            args,
            u.dev.0,
            u.slot.0,
            j,
        ) by {
            let k = u.part.start + j;
            assert(byte_in(m, addr_plus(args.base[d], k - u.part.start), bytes[k]));
            assert(byte_in(m, addr_plus(args.base[s], k - u.part.start), bytes[k]));
        }
    }
    lemma_equality_in(m, args, f, u.dev.0, u.slot.0, n, len);
}

} // verus!
