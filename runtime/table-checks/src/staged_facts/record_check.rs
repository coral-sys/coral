//! **What a checked block of a record is** ([`CheckedBlock`], `block_checked`): the one value that
//! an inbox takes, and all that is known of its bytes. The places of the block's parts and of its
//! tables come from the plan ([`InvocationPlaces`]), never from a writer. Such a block is made in
//! two ways: `written::plan` proves it of a batch's block as it is written, and `last_record` reads
//! the block of a record of one request back.
//!
//! What it concludes of the tables is said of the block's own words: each table's meaning applied
//! to the words at the table's place in the block (`written::placed_words`). A memory that holds
//! the block's parts has those words there, by one placement lemma for each kind of table. Only the
//! client leaves are said of every memory that holds the block (`block_in`), under the record's
//! parameters.
use super::kept_block::kept::ColumnEnds;
use super::record_cells::CellTables;
pub use super::record_cells::{LentLists, BatchPages};
use super::leaves::LeafCheckInputs;
use super::record_aux_inputs::{AuxiliaryInputTables, TokenAuxiliaryInput};
#[cfg(verus_keep_ghost)]
use super::record_aux_inputs::{aux_say, every_batch_token_alone, no_value_read, of_kind, room_of};
use super::record_feed::{FeedAt, FeedGiven};
use super::record_states::{has_state, StoreCopies, SpecUnitWords, StoreTables};
use super::record_picks::PicksAt;
use crate::batch::Batch;
pub use coral_collections::ragged::Ragged;
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::eval::{byte_in, staged_in, table_in},
    super::record_cells::cells_say,
    super::record_feed::feed_say,
    super::StagedTable,
    coral_plan_ir::data::AssertData,
    super::record_states::{
        all_stated, intermediate_states_match_table, lives_counted, no_store, room, states_in,
        units_say,
    },
    super::record_picks::{output_count_before, picks_match},
    super::written::{
        aux_inputs::aux_of,
        cells::cells_of,
        placed_words::{aux_in, block_words, cells_place, feed_in, state_place},
        states::store_words_of,
    },
    super::eval::params_are,
    crate::frame_names::last_step::InvocationBatch,
    crate::frame_names::BatchedRequest,
    super::leaves::{client_fact, leaf_carried, leaf_fact_ok, made_env},
    coral_spec::model::graph::OperatorGraph,
    coral_spec::execution::memory::{addr_plus, Args, BufferId, Mem},
};

pub mod built_of;
pub mod plain;
pub mod plain_pages;

pub use fault::InvocationFault;

/// Why a block is refused, in a module of its own: Verus generates accessors for its data variants,
/// which carry no documentation, so the module allows that and holds nothing else.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::super::leaves::LeafCause;
    use vstd::prelude::*;

    verus! {

/// Why the block of an invocation of one request is refused (`last_record`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InvocationFault {
    /// The plan's parts do not cover the block in order, with no gap and no overlap.
    Parts,
    /// The part at this index holds no table that a check reads, so nobody would judge its
    /// bytes.
    Unjudged(u32),
    /// The record is a batch of tokens. Or it is of one request and the plan's places need a
    /// batch: a cache table, a pick table, a feed table, what a store says, or a parameter that
    /// counts batched requests, picks or kept outputs. Or it takes the request's input in, and
    /// so gives no output, on a plan that hands every row to the host.
    Keys,
    /// A client leaf fact does not hold of the block (`check_leaves`), at the entry fact named.
    Leaves(LeafCause, u32),
    /// The client leaf fact named is carried from an earlier record, yet its first cell lies in a
    /// part of this block.
    CarriedInBlock(u32),
}

} // verus!
}

verus! {

/// One part of a record's block: bytes `start .. end` of it go to host buffer `buffer`, from that
/// buffer's first byte on.
#[derive(Clone, Copy)]
pub struct InboxPart {
    /// The host buffer (an inbox of the plan).
    pub buffer: BufferIx,
    /// The part's first byte in the block.
    pub start: usize,
    /// The byte after its last.
    pub end: usize,
}

/// **The cells of one store of pages in a plan's records**: where their starts, lengths and slots
/// lie in the block, and the block table by which the plan finds the store's pages, with a buffer
/// for each GPU. Two stores have different pages and so different slots, and their tables lie at
/// different places.
pub struct StoreCells {
    /// The starts, lengths and slots.
    pub at: CellTables,
    /// The buffers of the block table.
    pub blocks: Vec<BufferIx>,
}

/// Where an invocation's block goes and where its tables lie, from the plan.
pub struct InvocationPlaces {
    /// The parts of the block, in order: one host buffer for each kind of inbox, such as the batch
    /// tokens' and the picks'.
    pub parts: Vec<InboxPart>,
    /// The starts, lengths and slots of each store of pages, as words of those buffers, by the
    /// number of its block table; empty for a plan that keeps no cache.
    pub cells: Vec<StoreCells>,
    /// The pick table, for a plan that samples only some of its batch tokens.
    pub picks: Option<PicksAt>,
    /// The plan's records give outputs. Those of a plan that computes values do not: its exit facts
    /// name its steps too, but what they state stays in a unit of the device (`open_places`).
    pub gives: bool,
    /// The plan hands every batch token's output to the host by its token index (it has an exit
    /// fact for the tokens and no pick table), so every new token of every batched request must
    /// give an output.
    pub every_step: bool,
    /// The parameter that bounds the batched requests in the plan's facts (`open_requests_param`).
    /// The record's arguments set it to the number of batched requests. `None`: no fact is keyed by
    /// the batched request.
    pub requests_param: Option<u64>,
    /// The parameter that counts the outputs where there is a pick table (`open_count`). The
    /// record's arguments set it to the number of outputs in the batch.
    pub picks_param: Option<u64>,
    /// The feed table, for a plan whose tokens may take their input on the GPU from an earlier
    /// output.
    pub feed: Option<FeedAt>,
    /// The tables of the values that tokens read, and of the tokens that are computed together.
    pub aux_inputs: Option<AuxiliaryInputTables>,
    /// For each store that keeps a value for each request, the tables with the batched requests'
    /// units and starts; `None` where the plan does not have the store.
    pub recurrent_states: Vec<Option<StoreTables>>,
    /// For each store, the copies of those tables that GPUs read: at least one for a store that the
    /// plan has (`stores_opened`). A record is judged by the inbox alone.
    pub copies: StoreCopies,
}

/// **Every batched request runs a token, and each token that it runs gives an output**, so output
/// `i` is that of batch token `i`. It does not say that a batched request runs only one token.
#[verifier::opaque]
pub open spec fn steps_all_give(b: Batch) -> bool {
    forall|s: int|
        0 <= s < b.requests@.len() ==> 1 <= (#[trigger] b.requests@[s]).count
            == b.requests@[s].emit_count()
}

/// Then the outputs of batched request `s` are those of all its new tokens, from the first one on.
pub proof fn lemma_steps_all_give(b: Batch, s: int)
    requires
        b.wf() && steps_all_give(b),
        0 <= s < b.requests@.len(),
    ensures
        b.requests@[s].emit_first() == 0 && 1 <= b.requests@[s].count
            == b.requests@[s].emit_count(),
{
    reveal(steps_all_give);
    reveal(Batch::wf);
    reveal(crate::batch::BatchEntry::wf);
    assert(b.requests@[s].wf());
}

/// **Output `i` of the record is that of its batch token `i`.** Either every new token of every
/// batched request gives an output, or the record runs one request's one step, which is its only
/// row and its only output. A record that takes an input in gives no output. For a record of one
/// request, the plan's parameter that counts the batched requests must also be 1, so that no exit
/// fact speaks of an output 1 that no step made. The record's parameters give that (`counts_ok`),
/// not this check.
#[verifier::opaque]
pub open spec fn tokens_are_outputs(made: InvocationCheckInputs) -> bool {
    match made.batch {
        Some(b) => steps_all_give(b),
        None => made.leaves.batch matches InvocationBatch::Last(r) && r.last is Some,
    }
}

/// The first batched request that runs no token, or that runs one without an output.
pub(super) fn find_request_without_output(batch: &Batch) -> (r: Option<usize>)
    ensures
        r is None ==> steps_all_give(*batch),
{
    let mut s: usize = 0;
    while s < batch.requests.len()
        invariant
            s <= batch.requests@.len(),
            forall|k: int|
                0 <= k < s ==> 1 <= (#[trigger] batch.requests@[k]).count
                    == batch.requests@[k].emit_count(),
        decreases batch.requests@.len() - s,
    {
        let all = batch.requests[s].count >= 1 && batch.requests[s].outputs().1
            == batch.requests[s].count;
        if !all {
            return Some(s);
        }
        s += 1;
    }
    proof {
        reveal(steps_all_give);
    }
    None
}

/// **The parts cover bytes `0 .. n` in order**, with no gap and no overlap; no parts cover the
/// empty block.
#[verifier::opaque]
pub open spec fn parts_cover(parts: Seq<InboxPart>, n: int) -> bool {
    &&& parts.len() == 0 ==> n == 0
    &&& parts.len() > 0 ==> parts[0].start == 0 && parts.last().end == n
    &&& forall|i: int| 0 <= i < parts.len() ==> (#[trigger] parts[i]).start <= parts[i].end
    &&& forall|i: int| 0 <= i < parts.len() - 1 ==> (#[trigger] parts[i]).end == parts[i + 1].start
}

/// **No two parts go to one buffer.** Each part lies at the first bytes of its buffer. So no memory
/// could hold two parts of one buffer (unless their bytes agreed), and a conclusion over every
/// memory that holds them would say nothing.
#[verifier::opaque]
pub open spec fn parts_apart(parts: Seq<InboxPart>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < parts.len() ==> (#[trigger] parts[i]).buffer != (#[trigger] parts[j]).buffer
}

/// The starts, the lengths or the slots of the store lie in buffer `b`. The word for the first page
/// that a batched request lists lies in the buffer of the starts (`record_open::cells_placed`).
// verus-lint: allow(no-new-open-spec): three comparisons
pub open spec fn cells_use(c: StoreCells, b: u64) -> bool {
    c.at.starts.buf == b || c.at.lens.buf == b || c.at.slots.buf == b
}

/// **The starts, lengths and slots of every store are the batch's**, each against the batched
/// requests' pages in that store (`pages[e]` for store `e`): the store's tables lie in parts of the
/// block, and the block's words there (`cells_of` at the tables' columns) say what `cells_say`
/// asks.
#[verifier::opaque]
pub open spec fn block_cells_say(
    bytes: Seq<u8>,
    parts: Seq<InboxPart>,
    pages: Seq<BatchPages>,
    b: Batch,
    cells: Seq<StoreCells>,
) -> bool {
    forall|e: int|
        0 <= e < cells.len() ==> (cells_place(parts, (#[trigger] cells[e]).at) matches Some(w)
            && cells_say(Some(cells_of(bytes, w)), pages[e], b, cells[e].at))
}

/// **What the block says of its batch tokens' auxiliary inputs, `tokens`, for a plan with the
/// tables `f`**: the tables lie in parts of the block and the block's words there say what
/// `aux_say` asks, the plan has room for the batch tokens, and each value that a token reads is of
/// the plan's kind. Without tables of values no token reads one, and without tables of groups each
/// token is computed alone.
#[verifier::opaque]
pub open spec fn block_aux_say(
    bytes: Seq<u8>,
    parts: Seq<InboxPart>,
    f: Option<AuxiliaryInputTables>,
    tokens: Seq<TokenAuxiliaryInput>,
) -> bool {
    &&& f matches Some(x) ==> {
        &&& aux_in(parts, bytes, x) matches Some(w) && aux_say(w, room_of(x), tokens)
        &&& tokens.len() <= x.tokens
        &&& x.values matches Some(v) ==> of_kind(tokens, v.kind)
    }
    &&& !(f matches Some(x) && x.values is Some) ==> no_value_read(tokens)
    &&& !(f matches Some(x) && x.groups is Some) ==> every_batch_token_alone(tokens)
}

/// **Each store's tables have the words that it gave, in the block.** `at`: by store, its tables in
/// the plan, or none where the plan does not read the store. `words`: by store. The tables lie in
/// parts of the block, the block's words there (`store_words_of` at the tables' columns) say what
/// `units_say` asks, and the batched requests leave states on the way exactly if the plan has the
/// table for them.
#[verifier::opaque]
pub open spec fn block_units_say(
    bytes: Seq<u8>,
    parts: Seq<InboxPart>,
    at: Seq<Option<StoreTables>>,
    words: Seq<SpecUnitWords>,
    batch: Seq<BatchedRequest>,
) -> bool {
    forall|g: int|
        0 <= g < at.len() ==> (#[trigger] at[g] matches Some(t) ==> {
            &&& g < words.len() && words[g].reads.len() == batch.len()
            &&& state_place(parts, t) matches Some(w) && units_say(
                Some(store_words_of(bytes, w)),
                words[g],
                batch,
                room(t.inbox),
            )
            &&& intermediate_states_match_table(t.inbox.cut is Some, batch)
        })
}

/// **Some table or leaf that a check reads lies in part `p`'s buffer**, so its bytes are judged. It
/// is a table of the cells, the picks, the feed or a store, or a client leaf (`leaf_bufs`). Bytes
/// of a judged part that no table or leaf reads, between them or past the words in use, are
/// compared with nothing.
pub closed spec fn part_judged(
    p: InboxPart,
    cells: Seq<StoreCells>,
    picks: Option<PicksAt>,
    feed: Option<FeedAt>,
    recurrent_states: Seq<Option<StoreTables>>,
    leaf_bufs: Seq<u64>,
) -> bool {
    ||| exists|e: int| 0 <= e < cells.len() && cells_use(#[trigger] cells[e], p.buffer.0)
    ||| (picks matches Some(k) && k.at.buf == p.buffer.0)
    ||| (feed matches Some(f) && (f.has.buf == p.buffer.0 || f.src.buf == p.buffer.0))
    ||| states_in(recurrent_states, p.buffer.0)
    ||| leaf_bufs.contains(p.buffer.0)
}

/// Every part is judged.
#[verifier::opaque]
pub open spec fn parts_judged(
    parts: Seq<InboxPart>,
    cells: Seq<StoreCells>,
    picks: Option<PicksAt>,
    feed: Option<FeedAt>,
    recurrent_states: Seq<Option<StoreTables>>,
    leaf_bufs: Seq<u64>,
) -> bool {
    forall|i: int|
        0 <= i < parts.len() ==> part_judged(
            #[trigger] parts[i],
            cells,
            picks,
            feed,
            recurrent_states,
            leaf_bufs,
        )
}

/// Memory `m` holds part `p` of `block` at the first bytes of its buffer.
#[verifier::opaque]
pub open spec fn part_in_memory(m: Mem, args: Args, p: InboxPart, block: Seq<u8>) -> bool {
    let b = BufferId(p.buffer.0 as nat);
    &&& args.base.contains_key(b)
    &&& forall|k: int|
        p.start <= k < p.end ==> byte_in(
            m,
            addr_plus(args.base[b], k - p.start),
            #[trigger] block[k],
        )
}

/// **Memory `m` holds the block's bytes at its parts**, under `args`.
#[verifier::opaque]
pub open spec fn block_in(m: Mem, args: Args, parts: Seq<InboxPart>, block: Seq<u8>) -> bool {
    forall|i: int| 0 <= i < parts.len() ==> part_in_memory(m, args, #[trigger] parts[i], block)
}

/// The staged tables are the block's parts, each at offset 0 of its buffer.
#[verifier::opaque]
pub open spec fn tables_are(ts: Seq<StagedTable>, parts: Seq<InboxPart>, block: Seq<u8>) -> bool {
    &&& ts.len() == parts.len()
    &&& forall|i: int|
        0 <= i < ts.len() ==> (#[trigger] ts[i]).buffer == parts[i].buffer && ts[i].offset == 0
            && ts[i].bytes@ == block.subrange(parts[i].start as int, parts[i].end as int)
}

/// **A memory that holds the block at its parts holds the tables the checks read.**
pub(super) proof fn lemma_block_staged(
    m: Mem,
    args: Args,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
    ts: Seq<StagedTable>,
)
    requires
        block_in(m, args, parts, block),
        tables_are(ts, parts, block),
        parts_inside(parts, block.len() as int),
    ensures
        staged_in(m, args, ts),
{
    reveal(parts_inside);
    reveal(block_in);
    reveal(part_in_memory);
    reveal(staged_in);
    reveal(table_in);
    reveal(tables_are);
    assert forall|i: int| 0 <= i < ts.len() implies table_in(m, args, #[trigger] ts[i]) by {
        let (t, p) = (ts[i], parts[i]);
        assert(part_in_memory(m, args, p, block));
        let b = BufferId(t.buffer.0 as nat);
        assert forall|k: int| 0 <= k < t.bytes@.len() implies byte_in(
            m,
            addr_plus(args.base[b], t.offset + k),
            #[trigger] t.bytes@[k],
        ) by {
            assert(t.bytes@[k] == block[p.start + k]);
            assert(byte_in(
                m,
                addr_plus(args.base[b], (p.start + k) - p.start),
                block[p.start + k],
            ));
        }
    }
}

/// Whether part `p`'s buffer is none of those of the first `i` parts.
fn buffer_new(parts: &[InboxPart], i: usize, p: InboxPart) -> (r: bool)
    requires
        i <= parts@.len(),
    ensures
        r == forall|k: int| 0 <= k < i ==> (#[trigger] parts@[k]).buffer != p.buffer,
{
    let mut k: usize = 0;
    while k < i
        invariant
            i <= parts@.len(),
            k <= i,
            forall|j: int| 0 <= j < k ==> (#[trigger] parts@[j]).buffer != p.buffer,
        decreases i - k,
    {
        if parts[k].buffer.0 == p.buffer.0 {
            return false;
        }
        k += 1;
    }
    true
}

/// Every part lies inside the block.
#[verifier::opaque]
pub open spec fn parts_inside(parts: Seq<InboxPart>, n: int) -> bool {
    forall|i: int| 0 <= i < parts.len() ==> (#[trigger] parts[i]).start <= parts[i].end <= n
}

/// The first `i` parts lie one after the other from byte 0 up to `next`, inside `n` bytes, each in
/// a buffer of its own.
#[verifier::opaque]
spec fn parts_upto(parts: Seq<InboxPart>, i: int, next: int, n: int) -> bool {
    &&& 0 <= i <= parts.len() && next <= n
    &&& i == 0 ==> next == 0
    &&& i > 0 ==> parts[0].start == 0 && next == parts[i - 1].end
    &&& forall|k: int| 0 <= k < i ==> (#[trigger] parts[k]).start <= parts[k].end <= n
    &&& forall|k: int| 0 <= k < i - 1 ==> (#[trigger] parts[k]).end == parts[k + 1].start
    &&& forall|k: int, j: int|
        0 <= k < j < i ==> (#[trigger] parts[k]).buffer != (#[trigger] parts[j]).buffer
}

/// Whether the parts cover bytes `0 .. n` in order, each in a buffer of its own.
pub(super) fn parts_ok(parts: &[InboxPart], n: usize) -> (r: bool)
    ensures
        r ==> parts_cover(parts@, n as int) && parts_apart(parts@) && parts_inside(
            parts@,
            n as int,
        ),
{
    let mut next: usize = 0;
    let mut i: usize = 0;
    proof {
        reveal(parts_upto);
    }
    while i < parts.len()
        invariant
            i <= parts@.len(),
            parts_upto(parts@, i as int, next as int, n as int),
        decreases parts@.len() - i,
    {
        let p = parts[i];
        if p.start != next || p.end < p.start || p.end > n || !buffer_new(parts, i, p) {
            return false;
        }
        proof {
            lemma_parts_step(parts@, i as int, next as int, n as int);
        }
        next = p.end;
        i += 1;
    }
    if next != n {
        return false;
    }
    proof {
        lemma_parts_end(parts@, n as int);
    }
    true
}

/// One more part, starting where the last ended, inside the block, in a buffer of its own.
proof fn lemma_parts_step(parts: Seq<InboxPart>, i: int, next: int, n: int)
    requires
        parts_upto(parts, i, next, n) && i < parts.len(),
        parts[i].start == next && parts[i].start <= parts[i].end <= n,
        forall|k: int| 0 <= k < i ==> (#[trigger] parts[k]).buffer != parts[i].buffer,
    ensures
        parts_upto(parts, i + 1, parts[i].end as int, n),
{
    reveal(parts_upto);
    assert forall|k: int, j: int| 0 <= k < j < i + 1 implies (#[trigger] parts[k]).buffer != (
    #[trigger] parts[j]).buffer by {
        if j == i {
            assert(parts[k].buffer != parts[i].buffer);
        }
    }
}

/// All parts up to byte `n` give the three conclusions.
proof fn lemma_parts_end(parts: Seq<InboxPart>, n: int)
    requires
        parts_upto(parts, parts.len() as int, n, n),
    ensures
        parts_cover(parts, n) && parts_apart(parts) && parts_inside(parts, n),
{
    reveal(parts_upto);
    reveal(parts_cover);
    reveal(parts_apart);
    reveal(parts_inside);
}

/// What a block was checked for: the plan's parts and tables, the batch and its pages.
pub ghost struct InvocationCheckInputs {
    /// The parts of the block.
    pub parts: Seq<InboxPart>,
    /// The starts, lengths and slots of each store of pages.
    pub cells: Seq<StoreCells>,
    /// The pick table, if the plan samples some rows.
    pub picks: Option<PicksAt>,
    /// The feed table, if tokens of the plan may read their input on the GPU.
    pub feed: Option<FeedAt>,
    /// The tables of the values that tokens read, if the plan has some.
    pub aux_inputs: Option<AuxiliaryInputTables>,
    /// What the session said of each batch token for them.
    pub token_aux_inputs: Seq<TokenAuxiliaryInput>,
    /// For each store, the tables with the batched requests' units.
    pub recurrent_states: Seq<Option<StoreTables>>,
    /// What each store said of the batched requests.
    pub words: Seq<SpecUnitWords>,
    /// Whether the plan hands every batch token's output to the host by its token index.
    pub every_step: bool,
    /// The parameter that bounds the batched requests.
    pub requests_param: Option<u64>,
    /// The parameter that counts the outputs.
    pub picks_param: Option<u64>,
    /// The record's parameter list.
    pub params: Seq<i64>,
    /// The record's batch; `None` for a record of one request.
    pub batch: Option<Batch>,
    /// Which batch tokens read their input on the GPU, and which steps the kept outputs belong to;
    /// `None` where the caller gives neither.
    pub fed: Option<FeedGiven>,
    /// For each store of pages, the pages of each batched request, in order.
    pub pages: Seq<BatchPages<'static>>,
    /// The buffers that are read by the client-leaf facts that this record checks (those that are
    /// not carried).
    pub leaf_bufs: Seq<u64>,
    /// For each of them, the position of such a fact.
    pub leaf_facts: Seq<int>,
    /// What the leaves were checked for.
    pub leaves: LeafCheckInputs,
    /// The client-leaf facts carried from an earlier record, by position.
    pub carried: Seq<usize>,
}

/// **The record's client leaves hold of every memory that holds the block**, under the record's
/// parameters: each client-leaf fact not carried holds at every point of its box (`leaf_fact_ok`),
/// and each carried one names an earlier record's step.
#[verifier::opaque]
pub open spec fn leaves_hold(bytes: Seq<u8>, made: InvocationCheckInputs) -> bool {
    let l = made.leaves;
    &&& forall|m: Mem, args: Args, x: int| #[trigger]
        block_in(m, args, made.parts, bytes) && params_are(made.params, args) && 0 <= x
            < l.facts.len() && client_fact(l.graph, l.facts[x]) && !made.carried.contains(
            x as usize,
        ) ==> leaf_fact_ok(made_env(l, m, args), #[trigger] l.facts[x].den())
    &&& forall|k: int| 0 <= k < made.carried.len() ==> #[trigger] made.carried[k] < l.facts.len()
    &&& forall|m: Mem, args: Args, k: int| #[trigger]
        block_in(m, args, made.parts, bytes) && params_are(made.params, args) && 0 <= k
            < made.carried.len() ==> leaf_carried(
            made_env(l, m, args),
            l.batch,
            l.facts[#[trigger] made.carried[k] as int].den(),
        )
}

/// Entry fact `x` of `facts` is a client fact under `g`, not carried, and its view's first cell
/// lies in buffer `b`.
// verus-lint: allow(no-new-open-spec): one fact's kind, carrying and buffer, compared whole
pub open spec fn leaf_judges(
    facts: Seq<AssertData>,
    g: OperatorGraph,
    carried: Seq<usize>,
    x: int,
    b: u64,
) -> bool {
    &&& 0 <= x < facts.len() && client_fact(g, facts[x]) && !carried.contains(x as usize)
    &&& facts[x] matches AssertData::Stores { view, .. } && view.cells@.len() > 0
        && view.cells@[0].buffer.0 == b
}

/// **A client-leaf fact that this record checks reads every buffer that judges a part by its
/// leaves**, so "judged" means that this record compared its bytes.
#[verifier::opaque]
pub open spec fn bufs_judged(made: InvocationCheckInputs) -> bool {
    &&& made.leaf_facts.len() == made.leaf_bufs.len()
    &&& forall|i: int|
        0 <= i < made.leaf_bufs.len() ==> #[trigger] leaf_judges(
            made.leaves.facts,
            made.leaves.graph,
            made.carried,
            made.leaf_facts[i],
            made.leaf_bufs[i],
        )
}

/// The client-leaf fact at `x` of `facts`, if its view has a cell, has its first cell in no part's
/// buffer.
#[verifier::opaque]
pub open spec fn fact_outside(facts: Seq<AssertData>, parts: Seq<InboxPart>, x: int) -> bool {
    match facts[x] {
        AssertData::Stores { view, .. } => view.cells@.len() > 0 ==> forall|i: int|
            0 <= i < parts.len() ==> (#[trigger] parts[i]).buffer.0 != view.cells@[0].buffer.0,
        _ => true,
    }
}

/// **No carried fact has its first cell in a part of this block**: a fact carried from an earlier
/// record reads bytes that record staged, so this block must not hold them. (A client leaf's view
/// has one cell, so its first cell is its cell.)
#[verifier::opaque]
pub open spec fn carried_outside(made: InvocationCheckInputs) -> bool {
    forall|k: int|
        0 <= k < made.carried.len() ==> fact_outside(
            made.leaves.facts,
            made.parts,
            #[trigger] made.carried[k] as int,
        )
}

/// **The parameters hold the batch's counts**: the rows parameter is the number of batched
/// requests, the picks parameter the number of outputs, and the kept outputs' parameter the number
/// of entries that the last record left.
// verus-lint: allow(no-new-open-spec): three entries compared, unfolded by the builder's clause
pub open spec fn params_counted(made: InvocationCheckInputs) -> bool {
    &&& made.requests_param matches Some(p) ==> (made.batch matches Some(b) && p < made.params.len()
        && made.params[p as int] == b.requests@.len())
    &&& made.picks_param matches Some(p) ==> (made.batch matches Some(b) && p < made.params.len()
        && made.params[p as int] == output_count_before(b, b.requests@.len() as int))
    &&& made.feed matches Some(f) ==> (made.fed matches Some(x) && f.prev < made.params.len()
        && made.params[f.prev as int] == x.prev.len())
}

/// **What the check concludes of a block.** It covers its parts, each in a buffer of its own, and
/// every part is judged. The block's words hold the batch's starts, lengths, slots and pick table,
/// the feed table of the batch tokens' parents, what the session said of the tokens' values and
/// groups, and the words that each store gave for the batched requests, each at the table's place;
/// and every memory that holds it at its parts has, under the record's parameters, its client
/// leaves. Where the plan hands every batch token's output to the host, every new token of every
/// batched request gives an output. The parameters count the batched requests and the outputs, and
/// the batched requests that the kernels run for each store, and the batch is one that the store's
/// tables can speak of.
#[verifier::opaque]
pub open spec fn block_checked(bytes: Seq<u8>, made: InvocationCheckInputs) -> bool {
    &&& parts_cover(made.parts, bytes.len() as int)
    &&& parts_apart(made.parts)
    &&& parts_judged(
        made.parts,
        made.cells,
        made.picks,
        made.feed,
        made.recurrent_states,
        made.leaf_bufs,
    ) && bufs_judged(made) && carried_outside(made)
    &&& made.cells.len() > 0 ==> made.cells.len() <= made.pages.len() && (made.batch matches Some(b)
        && block_cells_say(bytes, made.parts, made.pages, b, made.cells))
    &&& made.picks matches Some(k) ==> (made.batch matches Some(b) && block_words(
        made.parts,
        bytes,
        k.at,
        k.kind,
        k.entries as nat,
    ) matches Some(ws) && picks_match(ws, b))
    &&& made.feed matches Some(f) ==> (made.fed matches Some(x) && feed_in(
        made.parts,
        bytes,
        f,
    ) matches Some(fw) && feed_say(fw, x.ups, x.prev))
    &&& block_aux_say(bytes, made.parts, made.aux_inputs, made.token_aux_inputs)
    &&& match made.batch {
        Some(b) => block_units_say(bytes, made.parts, made.recurrent_states, made.words, b.den()),
        None => no_store(made.recurrent_states),
    }
    &&& made.every_step ==> tokens_are_outputs(made)
    &&& params_counted(made)
    &&& (made.batch matches Some(b) ==> lives_counted(
        made.recurrent_states,
        made.params,
        b.requests@.len() as int,
    ) && all_stated(made.recurrent_states, b.den()))
    &&& leaves_hold(bytes, made)
}

/// **A record's inbox block of which all of `block_checked` is known**: the only value that fills
/// an inbox. It remembers what it was made for (`made`), so that submission can ask that it belongs
/// to this record.
pub struct CheckedBlock {
    bytes: Vec<u8>,
    /// The place of the plan to which this block belongs, and where its used words end: with these
    /// it goes back. `None`: the block is no plan's kept one.
    lent: Option<(usize, ColumnEnds)>,
    parts: Vec<InboxPart>,
    params: Vec<i64>,
    carried: Vec<usize>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: what the block was checked for"))]
    made: Ghost<InvocationCheckInputs>,
}

impl CheckedBlock {
    /// The block's bytes.
    pub closed spec fn block(self) -> Seq<u8> {
        self.bytes@
    }

    /// The plan that lent the block, by its place, and where the used words end.
    pub closed spec fn lent(self) -> Option<(usize, ColumnEnds)> {
        self.lent
    }

    /// What it was checked for.
    pub closed spec fn made(self) -> InvocationCheckInputs {
        self.made@
    }

    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        &&& self.parts@ == self.made@.parts
        &&& self.params@ == self.made@.params
        &&& self.carried@ == self.made@.carried
        &&& block_checked(self.bytes@, self.made@)
    }

    /// The bytes, and what the check concluded of them.
    pub fn bytes(&self) -> (r: &[u8])
        ensures
            r@ == self.block(),
            block_checked(self.block(), self.made()),
    {
        proof {
            use_type_invariant(self);
        }
        self.bytes.as_slice()
    }

    /// **A block that is right as it was written** (`written::plan`): what the check would conclude
    /// of its bytes is proved, or was asked of the block where no law gives it.
    pub(super) fn of_written(
        bytes: Vec<u8>,
        lent: (usize, ColumnEnds),
        parts: Vec<InboxPart>,
        params: Vec<i64>,
        made: Ghost<InvocationCheckInputs>,
    ) -> (c: Self)
        requires
            block_checked(bytes@, made@) && parts@ == made@.parts && params@ == made@.params
                && made@.carried.len() == 0,
        ensures
            c.block() == bytes@ && c.made() == made@ && c.lent() == Some(lent),
    {
        let carried: Vec<usize> = Vec::new();
        assert(carried@ =~= made@.carried);
        CheckedBlock { bytes, lent: Some(lent), parts, params, carried, made }
    }

    /// A block that was read back word by word (`last_record`), of a record whose facts may be
    /// carried.
    pub(super) fn of_read(
        bytes: Vec<u8>,
        parts: Vec<InboxPart>,
        params: Vec<i64>,
        carried: Vec<usize>,
        made: Ghost<InvocationCheckInputs>,
    ) -> (c: Self)
        requires
            block_checked(bytes@, made@) && parts@ == made@.parts && params@ == made@.params
                && carried@ == made@.carried,
        ensures
            c.block() == bytes@ && c.made() == made@ && c.lent() is None,
    {
        CheckedBlock { bytes, lent: None, parts, params, carried, made }
    }

    /// The bytes themselves, so that their memory can be used again, and which plan lent the block.
    /// What the check concluded of them ends here.
    pub fn into_bytes(self) -> (r: (Vec<u8>, Option<(usize, ColumnEnds)>))
        ensures
            r.0@ == self.block() && r.1 == self.lent(),
    {
        (self.bytes, self.lent)
    }

    /// The record's parameters the block was checked under: the record's arguments must be these.
    pub fn params(&self) -> (r: &[i64])
        ensures
            r@ == self.made().params,
    {
        proof {
            use_type_invariant(self);
        }
        self.params.as_slice()
    }

    /// The client-leaf facts carried from an earlier record, by position.
    pub fn carried(&self) -> (r: &[usize])
        ensures
            r@ == self.made().carried,
    {
        proof {
            use_type_invariant(self);
        }
        self.carried.as_slice()
    }

    /// The parts: which bytes go to which host buffer.
    pub fn parts(&self) -> (r: &[InboxPart])
        ensures
            r@ == self.made().parts,
    {
        proof {
            use_type_invariant(self);
        }
        self.parts.as_slice()
    }
}

/// Whether `b` is in `bufs`.
fn has_buf(bufs: &[u64], b: u64) -> (r: bool)
    ensures
        r ==> bufs@.contains(b),
{
    let mut k: usize = 0;
    while k < bufs.len()
        invariant
            k <= bufs@.len(),
        decreases bufs@.len() - k,
    {
        if bufs[k] == b {
            proof {
                assert(bufs@[k as int] == b);
            }
            return true;
        }
        k += 1;
    }
    false
}

/// Whether the starts, the lengths or the slots of some store lie in buffer `b`.
fn has_cells(cells: &[StoreCells], b: u64) -> (r: bool)
    ensures
        r ==> exists|e: int| 0 <= e < cells@.len() && cells_use(#[trigger] cells@[e], b),
{
    let mut e: usize = 0;
    while e < cells.len()
        decreases cells@.len() - e,
    {
        let t = &cells[e].at;
        if t.starts.buf == b || t.lens.buf == b || t.slots.buf == b {
            assert(cells_use(cells@[e as int], b));
            return true;
        }
        e += 1;
    }
    false
}

/// The first part that no check reads, if any.
pub(super) fn find_unjudged_part(places: &InvocationPlaces, leaf_bufs: &[u64]) -> (r: Option<usize>)
    ensures
        r is None ==> parts_judged(
            places.parts@,
            places.cells@,
            places.picks,
            places.feed,
            places.recurrent_states@,
            leaf_bufs@,
        ),
        r matches Some(i) ==> i < places.parts@.len(),
{
    let parts = places.parts.as_slice();
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len() && parts@ == places.parts@,
            forall|k: int|
                0 <= k < i ==> part_judged(
                    #[trigger] parts@[k],
                    places.cells@,
                    places.picks,
                    places.feed,
                    places.recurrent_states@,
                    leaf_bufs@,
                ),
        decreases parts@.len() - i,
    {
        let b = parts[i].buffer.0;
        let by_cells = has_cells(places.cells.as_slice(), b);
        let by_picks = match &places.picks {
            Some(k) => k.at.buf == b,
            None => false,
        };
        let by_feed = match &places.feed {
            Some(f) => f.has.buf == b || f.src.buf == b,
            None => false,
        };
        if !by_cells && !by_picks && !by_feed && !has_state(places.recurrent_states.as_slice(), b)
            && !has_buf(leaf_bufs, b) {
            return Some(i);
        }
        i += 1;
    }
    proof {
        reveal(parts_judged);
    }
    None
}

/// A copy of the parts.
pub(super) fn copy_parts(parts: &[InboxPart]) -> (r: Vec<InboxPart>)
    ensures
        r@ == parts@,
{
    let mut r: Vec<InboxPart> = Vec::new();
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len(),
            r@ == parts@.take(i as int),
        decreases parts@.len() - i,
    {
        r.push(parts[i]);
        proof {
            assert(r@ =~= parts@.take(i + 1));
        }
        i += 1;
    }
    proof {
        assert(parts@.take(parts@.len() as int) =~= parts@);
    }
    r
}

/// A copy of a list of words.
pub(super) fn copy_words<T: Copy>(xs: &[T]) -> (r: Vec<T>)
    ensures
        r@ == xs@,
{
    let mut r: Vec<T> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            r@ == xs@.take(i as int),
        decreases xs@.len() - i,
    {
        r.push(xs[i]);
        proof {
            assert(r@ =~= xs@.take(i + 1));
        }
        i += 1;
    }
    proof {
        assert(xs@.take(xs@.len() as int) =~= xs@);
    }
    r
}

} // verus!
