//! **How a plan's inbox block is written, found once for each plan at open**
//! ([`open_block_writer`]): for each table and each client leaf, its first byte in the block, its
//! row length and its number format ([`PlanBlockWriter`]). All of it is read off the verified plan
//! (`InvocationPlaces` and the entry facts), so the step's writer (`kept_block`) asks no model code
//! where a word goes.
//!
//! A table that nothing knows would stay zero. `open_block_writer` refuses such a plan: every byte
//! that the plan reads from an inbox, or from what its copies make of one, must be a byte that some
//! writer fills ([`WriterFault::Unwritten`]). It also refuses a read whose place cannot be bounded,
//! or that lies in a copy which is not stated equal to its inbox ([`WriterFault::Unplaced`]).
//! `record_reads` has the walk over the reads.
//!
//! A kernel may ask of a word only that it be at least some number, such as the size of a list that
//! has room to spare. No table and no leaf fills such a word. The writer takes the number from the
//! fact that the plan's copy states, and writes it in every record ([`ConstWriteSpec`]). Verified
//! startup asks that the fact follows from the number (`written::const_laws`).
//!
//! **This refusal is tested, not proved, and no proof uses it**: `for_plan` says nothing of it. It
//! is asked only of a deployment that `verify_deployment` accepted, and rests on that check for one
//! thing: an event's views and facts are what its launches do. The head of `record_reads` says what
//! the refusal does not cover.
use super::opened::{EntryKind, OpenedPlan};
#[cfg(verus_keep_ghost)]
use super::record_cells::CellTables;
use super::record_check::{InboxPart, InvocationPlaces, StoreCells};
use super::record_aux_inputs::AuxiliaryInputTables;
use super::record_feed::FeedAt;
use super::record_group_lists::GroupsListPlan;
use super::record_lens_before::LensBeforePlan;
use super::record_picks::PicksAt;
use super::record_reads::{check_reads, extreme};
use super::record_window::WindowWritePlan;
use super::record_write_beside::SplitListTable;
use super::record_write_runs::RunsWritePlan;
#[cfg(verus_keep_ghost)]
use super::record_write_states::states_for;
use super::record_write_states::{open_states_plan, StateWritePlan};
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, LinearData, TargetData, VarData, ViewData,
};
use coral_spec::model::value::WordKindData;
use coral_plan_input_tables::column::Column;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::paged_read::TableAt;
use coral_plan_ir::terms::kind_eq;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {coral_plan_ir::bounds::input_bounds_ok, coral_spec::execution::memory::word_width};

pub use fault::{BlocksCause, WriteFault, WriterFault};
use coral_plan_ir::data::kind_width;

pub mod plain;

/// Why a plan has no writer, and why a record is not written, in a module of its own: Verus
/// generates accessors for the data variants, which carry no documentation, so the module allows
/// that and holds nothing else.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_plan_ir::ids::BufferIx;
    use vstd::prelude::*;

    verus! {

/// What is wrong with what a plan says of a list of blocks (`record_run_facts`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlocksCause {
    /// Only one half of an equality is stated.
    Half,
    /// The runs of batch tokens that are cut into blocks are not those of a store's starts, the
    /// only ones that the writer knows.
    Runs,
    /// No fact says that the first block of the first run stands at place 0, so the record
    /// check could not notice a list that is shifted.
    First,
    /// No fact says that the last block stands inside the list.
    Last,
    /// Two facts give one word two meanings, or another writer fills the word too.
    Twice,
    /// A step of the class can have `most` blocks, and the list has `places` places.
    Places { most: u64, places: u64 },
}

/// Why `open_block_writer` refused a plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WriterFault {
    /// The plan reads byte `at` of inbox `buffer` (or of a copy of it), and no writer fills that
    /// byte.
    Unwritten { buffer: BufferIx, at: usize },
    /// The plan reads this buffer, an inbox or a copy of one, at a place that its own bounds do
    /// not limit. Or the buffer is a copy that is not stated equal to its inbox, the plan reads
    /// it anywhere, and the inbox has a byte that no writer fills.
    Unplaced { buffer: BufferIx },
    /// A table of the engine's does not lie inside this buffer's part of the block.
    Outside { buffer: BufferIx },
    /// The client leaf at this entry fact does not have a form that the writer can fill: rows
    /// of whole numbers, each after the one before it, keyed by the token index, by the
    /// position in the input or by the pick table (`leaf_spec`).
    Leaf { fact: usize },
    /// The plan reads this buffer at `rows` rows with bytes between them that no writer fills,
    /// and these are more rows than verified startup looks at one by one.
    Rows { buffer: BufferIx, rows: i64 },
    /// The plan's copies ask that word `word` of this buffer be at least a number that does not
    /// fit the word, or they ask it of two words that share a byte.
    Constant { buffer: BufferIx, word: u64 },
    /// A list of blocks, one of whose tables begins at byte `at` of the block.
    Blocks { at: usize, cause: BlocksCause },
    /// The plan's unit `unit` states that a number below 0 is 0 or more, so no record of the
    /// plan would pass. A step with more batch tokens than its kernel takes states this.
    Never { unit: usize },
    /// The plan runs steps or states values, so the caller's plain words are not for it
    /// (`plain::open_plain_writer`).
    Serves,
    /// The copy of this unit states a fact, given by its position, that a page table on the GPU
    /// decides. That table is not the engine's block table, or the plan reads it in another way
    /// (`plain::open_plain_writer`).
    PageTable { unit: usize, fact: usize },
    /// This read of the plan, which only proposes, finds cached positions that an earlier
    /// record left, and no table of the record's block says from which position on they are the
    /// request's own (`first_positions::names_first_position`).
    NoFirstPosition { unit: usize, event: usize, read: usize },
    /// This table of first positions, by its place in the list that `first_positions_of` gives,
    /// does not serve: no copy of the block fills it, or the lengths that end its reads are not
    /// those of a pass, or the reads that go by it find their pages in another table than the
    /// engine's.
    FirstPositionsTable { table: usize },
    /// The plan, which only proposes, reads this buffer in host memory before a unit of its own
    /// wrote there, and the record's block does not fill it. Another record may have left what
    /// stands there. `None`: what the plan reads could not be listed.
    HostWords { buffer: Option<BufferIx> },
    /// This event of the plan, which only proposes, looks a token up and could take it from
    /// either of two tables of the record's block (`token_tables::token_tables`).
    Tokens { unit: usize, event: usize },
    /// No copy of the block fills this table of tokens, given by its place in the list that
    /// `token_tables_of` gives.
    TokenTable { table: usize },
    /// The plan, which only proposes, keeps cached positions for later records. No table of its
    /// block is known from which it looks up its tokens, and it looks one up before the
    /// positions of its first pass are written. So nothing could say of which tokens such a
    /// position is made.
    NoTokens,
    /// This event of the plan, which only proposes, looks a token up before its first pass
    /// writes a position that it keeps, and does so not, or not only, in the table that the
    /// session checks against the text (`token_tables::first_pass_held`).
    FirstTokens { unit: usize, event: usize },
    /// The same as `FirstTokens`, but only because of the 16-bit numbers that this event reads
    /// beside that table: every token of the model fits in 16 bits, so one of them could be the
    /// token.
    NarrowTokens { unit: usize, event: usize },
    /// Later records count the cached positions of the plan's first pass, but that pass does
    /// not store what this write of a proposing plan keeps for them
    /// (`first_fills::first_pass_fills`). `None`: the plan has the tables of a cache write, and
    /// no copy states which pass is first, or it does by lengths that it does not bring.
    FirstPassLacks { unstored: Option<coral_plan_dataflow::first_fills::Unstored> },
}

/// Why a writer did not write a record. The block that it leaves must not be used.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WriteFault {
    /// The word at this byte of the block lies past the block's end.
    Outside { at: usize },
    /// The number for the word at this byte of the block does not fit the word.
    Word { at: usize },
    /// The record has more batched requests, batch tokens or outputs than the plan has room
    /// for.
    NoRoom,
    /// The request gives no value, or one of another length, for the client leaf at this entry
    /// fact, at this row of it.
    Value { fact: usize, item: usize },
    /// This run of plain words does not lie in the part of its buffer, if it starts at byte
    /// `at` of the block, where the run before it ended.
    Run { run: usize, at: usize },
    /// The plain words end at this byte, before the block does.
    Missing { at: usize },
}

} // verus!
}

verus! {

/// Where the starts, the lengths and the slots go. Each `_at` is a byte of the block.
#[derive(Clone, Copy)]
pub struct CellsWritePlan {
    /// The first of `rows + 1` starts.
    pub starts_at: usize,
    /// The first of `rows` lengths.
    pub lens_at: usize,
    /// The first of `tokens` slots.
    pub slots_at: usize,
    /// The kind of the starts and the lengths.
    pub kind: WordKindData,
    /// The kind of the slot words.
    pub slot_kind: WordKindData,
    /// How many batched requests there is room for.
    pub requests: u32,
    /// How many batch tokens there is room for.
    pub tokens: u32,
    /// Cells of a page.
    pub cells: u32,
    /// The first of `rows` words that name the first page that each batched request lists, in a
    /// store whose old pages may leave.
    pub first_at: Option<usize>,
}

/// Where the pick table goes.
#[derive(Clone, Copy)]
pub struct PicksWritePlan {
    /// Its first byte in the block.
    pub at: usize,
    /// The kind of its words.
    pub kind: WordKindData,
    /// How many entries it has.
    pub entries: u32,
}

/// Where the feed table goes. Its words are 32-bit signed ones (`FeedAt`).
#[derive(Clone, Copy)]
pub struct FeedWritePlan {
    /// The first byte of `has` in the block.
    pub has_at: usize,
    /// The first byte of `src` in the block.
    pub src_at: usize,
    /// The words of each part: one for each batch token of the class.
    pub tokens: u32,
}

/// Where the tables go that say which values the batch tokens read. Their words are 32-bit signed
/// ones (`ValueTables`).
#[derive(Clone, Copy)]
pub struct ValuesWritePlan {
    /// The first byte of `has` in the block.
    pub has_at: usize,
    /// The first byte of `unit`.
    pub unit_at: usize,
    /// The first byte of `at`, for a plan that has it.
    pub at_at: Option<usize>,
}

/// Where the tables go that say which batch tokens are computed together (`GroupTables`).
#[derive(Clone, Copy)]
pub struct GroupsWritePlan {
    /// The first byte of `high` in the block.
    pub high_at: usize,
    /// The first byte of `req`.
    pub req_at: usize,
    /// The first byte of `pos`.
    pub pos_at: usize,
}

/// Where a plan's tables of values and of groups go.
#[derive(Clone, Copy)]
pub struct AuxiliaryInputWritePlan {
    /// Of the values.
    pub values: Option<ValuesWritePlan>,
    /// Of the groups.
    pub groups: Option<GroupsWritePlan>,
    /// The words of each table: one for each batch token of the class.
    pub tokens: u32,
}

/// A word that has the same number in every record: the least that the plan's copies ask of it. The
/// plan says nothing else of the word.
#[derive(Clone, Copy)]
pub struct ConstWriteSpec {
    /// Its first byte in the block.
    pub at: usize,
    /// Its kind.
    pub kind: WordKindData,
    /// The number.
    pub value: i64,
}

/// Where one client leaf goes. Element `j` of row `r` is the word at byte `span_start + r *
/// row_stride + j * elem_stride` of the block. A row may be shorter than its stride. The leaf does
/// not write the bytes between two rows, and `record_reads` counts them as bytes that no writer
/// fills.
pub struct LeafWriteSpec {
    /// The leaf's entry fact, by position.
    pub fact_index: usize,
    /// The client input.
    pub node: NodeIdData,
    /// The first byte of the leaf's part of the block.
    pub part_start: usize,
    /// The leaf's first byte in its buffer.
    pub base_off: usize,
    /// The bytes from a row's first one to the next row's.
    pub row_stride: usize,
    /// The bytes of an element.
    pub elem_stride: usize,
    /// The elements of a row.
    pub elem_count: usize,
    /// The kind of the words.
    pub kind: WordKindData,
    /// The leaf has a row for each output of the record (entry `r` of the pick table names its
    /// batch token), not for each batch token.
    pub picked_only: bool,
    /// The leaf's first byte in the block.
    pub span_start: usize,
    /// The byte after the last row's last element, for the most rows that the plan has room for.
    pub span_end: usize,
}

/// **How one plan's inbox block is written**, from the verified plan alone. The places themselves
/// stay in the plan's `InvocationPlaces`, and `for_plan` ties the two.
pub struct PlanBlockWriter {
    /// The bytes of the block: the end of its last part, or 0.
    pub block_len: usize,
    /// Each part of the block, in order: its buffer, its first byte and the byte after its last.
    pub part_starts: Vec<(BufferIx, usize, usize)>,
    /// The starts, lengths and slots of each store of pages.
    pub cells_plans: Vec<CellsWritePlan>,
    /// The pick table, for a plan that samples only some of its batch tokens.
    pub picks_plan: Option<PicksWritePlan>,
    /// The feed table, for a plan whose steps may take their token from the step before them on the
    /// GPU.
    pub feed_plan: Option<FeedWritePlan>,
    /// The tables of the values that batch tokens read and of the tokens that are computed
    /// together, for a plan that has them.
    pub aux_inputs_plan: Option<AuxiliaryInputWritePlan>,
    /// The words of each store that the plan has.
    pub states_plan: Vec<StateWritePlan>,
    /// The lists of blocks that the plan's kernels read. `for_plan` says nothing of them: the
    /// plan's facts say what is in them, and the check of the block evaluates these facts.
    pub runs_plan: RunsWritePlan,
    /// The lists that divide a step's requests between two kernels, for a plan that takes pieces of
    /// prompts together with requests that have proposed tokens. As with the lists of blocks, the
    /// plan's facts say what is in them.
    pub beside_plan: Vec<SplitListTable>,
    /// Each client leaf that the plan reads in a part of the block, in the order of the entry
    /// facts. A leaf that the plan reads elsewhere, in memory that an earlier record filled, is not
    /// in this block.
    pub leaves_plan: Vec<LeafWriteSpec>,
    /// The two extra words of each store that is read a window back (`record_window`).
    pub windows_plan: Vec<WindowWritePlan>,
    /// The groups of a record, as each kernel that takes them lists them (`record_group_lists`).
    /// `for_plan` says nothing of them: the plan's facts say what is in them, and are checked on
    /// each finished block.
    pub groups_plan: Vec<GroupsListPlan>,
    /// How long each request was before the record, for a plan that counts by it what it leaves in
    /// the pages (`record_lens_before`). As with the groups, the plan's facts say what is in it,
    /// and are checked on each finished block.
    pub lens_before_plan: Vec<LensBeforePlan>,
    /// Each word that takes a constant. No other writer fills a byte of such a word.
    pub consts_plan: Vec<ConstWriteSpec>,
}

/// The `n` words of `kind` from word `t.at` of buffer `t.buf` on are the bytes of the block from
/// `from` on, inside part `p`.
pub(super) open(super) spec fn lies_in(
    p: InboxPart,
    t: TableAt,
    kind: WordKindData,
    n: int,
    from: int,
) -> bool {
    &&& p.buffer.0 == t.buf && t.at >= 0
    &&& from == p.start + t.at * word_width(kind.den())
    &&& from + n * word_width(kind.den()) <= p.end
}

/// The `n` words of `kind` from word `t.at` of buffer `t.buf` on are the bytes of the block from
/// `from` on, inside one of `parts`.
#[verifier::opaque]
pub(super) open(super) spec fn placed(
    parts: Seq<InboxPart>,
    t: TableAt,
    kind: WordKindData,
    n: int,
    from: int,
) -> bool {
    exists|i: int| 0 <= i < parts.len() && #[trigger] lies_in(parts[i], t, kind, n, from)
}

/// `w` writes the tables `t` where they lie, with their kinds and sizes.
pub(super) open(super) spec fn cells_for(
    w: CellsWritePlan,
    t: CellTables,
    parts: Seq<InboxPart>,
) -> bool {
    &&& w.kind == t.kind && w.slot_kind == t.slot_kind && w.requests == t.requests && w.tokens
        == t.tokens && w.cells == t.cells
    &&& placed(parts, t.starts, t.kind, t.requests + 1, w.starts_at as int)
    &&& placed(parts, t.lens, t.kind, t.requests as int, w.lens_at as int)
    &&& placed(parts, t.slots, t.slot_kind, t.tokens as int, w.slots_at as int)
    &&& match (w.first_at, t.window) {
        (None, None) => true,
        (Some(at), Some(x)) => placed(parts, x.first, t.kind, t.requests as int, at as int),
        _ => false,
    }
}

/// Writer `i` writes the tables of store `i`, for the first `n` stores.
pub(super) open(super) spec fn stores_for(
    ws: Seq<CellsWritePlan>,
    cells: Seq<StoreCells>,
    parts: Seq<InboxPart>,
    n: int,
) -> bool {
    ws.len() == n && n <= cells.len() && forall|i: int|
        0 <= i < n ==> cells_for(#[trigger] ws[i], cells[i].at, parts)
}

/// `w` writes the pick table `t` where it lies.
pub(super) open(super) spec fn picks_for(
    w: Option<PicksWritePlan>,
    t: Option<PicksAt>,
    parts: Seq<InboxPart>,
) -> bool {
    match (w, t) {
        (None, None) => true,
        (Some(w), Some(t)) => w.kind == t.kind && w.entries == t.entries && placed(
            parts,
            t.at,
            t.kind,
            t.entries as int,
            w.at as int,
        ),
        _ => false,
    }
}

/// `w` writes both parts of the feed table `t` where they lie.
pub(super) open(super) spec fn feed_for(
    w: Option<FeedWritePlan>,
    t: Option<FeedAt>,
    parts: Seq<InboxPart>,
) -> bool {
    match (w, t) {
        (None, None) => true,
        (Some(w), Some(t)) => {
            &&& w.tokens == t.tokens
            &&& placed(parts, t.has, WordKindData::I32, t.tokens as int, w.has_at as int)
            &&& placed(parts, t.src, WordKindData::I32, t.tokens as int, w.src_at as int)
        },
        _ => false,
    }
}

/// `w` writes the tables `t` of values and of groups where they lie.
pub(super) open(super) spec fn aux_inputs_for(
    w: Option<AuxiliaryInputWritePlan>,
    t: Option<AuxiliaryInputTables>,
    parts: Seq<InboxPart>,
) -> bool {
    match (w, t) {
        (None, None) => true,
        (Some(w), Some(t)) => {
            let n = t.tokens as int;
            &&& w.tokens == t.tokens
            &&& match (w.values, t.values) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    &&& placed(parts, b.has, WordKindData::I32, n, a.has_at as int) && placed(
                        parts,
                        b.unit,
                        WordKindData::I32,
                        n,
                        a.unit_at as int,
                    )
                    &&& match (a.at_at, b.at) {
                        (None, None) => true,
                        (Some(x), Some(y)) => placed(parts, y, WordKindData::I32, n, x as int),
                        _ => false,
                    }
                },
                _ => false,
            }
            &&& match (w.groups, t.groups) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    &&& placed(parts, b.high, WordKindData::I32, n, a.high_at as int) && placed(
                        parts,
                        b.req,
                        WordKindData::I32,
                        n,
                        a.req_at as int,
                    )
                    &&& placed(parts, b.pos, WordKindData::I32, n, a.pos_at as int)
                },
                _ => false,
            }
        },
        _ => false,
    }
}

/// The part `p` is of the buffer in which the first cell of view `v` lies.
spec fn holds_view(p: InboxPart, v: ViewData) -> bool {
    v.cells@.len() > 0 && p.buffer == v.cells@[0].buffer
}

/// `s` lies in part `p`, from the byte that view `v`'s first cell names at its first point.
spec fn span_in(s: LeafWriteSpec, p: InboxPart, v: ViewData) -> bool {
    &&& holds_view(p, v) && s.part_start == p.start
    &&& v.cells@[0].offset.linear.constant == s.base_off
    &&& s.span_start == s.part_start + s.base_off && s.span_start <= s.span_end <= p.end
}

/// How many bytes `n` rows take, from the first byte of the first to the end of the last: `row`
/// bytes for each row, `step` bytes from one row to the next.
spec fn items_len(n: int, step: int, item_bytes: int) -> int {
    if n <= 0 {
        0
    } else {
        (n - 1) * step + item_bytes
    }
}

/// The rows of `s`, each of `elem_count` whole words, share no byte: each begins a whole number of
/// words after the one before it, and at or after its end. The leaf ends with its last row. The
/// distance from row to row is a number in the offset of the fact's cell, or the length of a row.
spec fn items_placed(s: LeafWriteSpec, v: ViewData) -> bool {
    &&& s.elem_stride == word_width(s.kind.den())
    &&& s.elem_count * s.elem_stride <= s.row_stride && s.row_stride as int % s.elem_stride as int
        == 0
    &&& exists|n: int|
        s.span_end == s.span_start + #[trigger] items_len(
            n,
            s.row_stride as int,
            s.elem_count * s.elem_stride,
        )
    &&& v.cells@.len() > 0 && (s.row_stride == s.elem_count * s.elem_stride || has_step(
        v.cells@[0].offset.linear,
        s.row_stride as int,
    ))
}

/// **If the rows follow one another without a gap, `items_placed` asks only for the element's width
/// and that the leaf ends with a row**, and nothing of the distance.
proof fn lemma_packed_items(s: LeafWriteSpec, v: ViewData)
    requires
        v.cells@.len() > 0 && s.row_stride == s.elem_count * s.elem_stride,
    ensures
        items_placed(s, v) <==> s.elem_stride == word_width(s.kind.den()) && exists|n: int|
            s.span_end == s.span_start + #[trigger] items_len(
                n,
                s.row_stride as int,
                s.row_stride as int,
            ),
        forall|n: int|
            0 <= n ==> #[trigger] items_len(n, s.row_stride as int, s.row_stride as int) == n
                * s.row_stride,
{
    let own = s.row_stride as int;
    if s.elem_stride > 0 {
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
            s.elem_count as int,
            s.elem_stride as int,
        );
    }
    assert forall|n: int| 0 <= n implies #[trigger] items_len(n, own, own) == n * own by {
        vstd::arithmetic::mul::lemma_mul_is_distributive_sub_other_way(own, n, 1);
        vstd::arithmetic::mul::lemma_mul_basics(own);
    }
}

/// `step` is the coefficient of one of `l`'s terms. It is not said of which coordinate: the check
/// of the block judges each word.
spec fn has_step(l: LinearData, step: int) -> bool {
    exists|t: int| 0 <= t < l.terms@.len() && (#[trigger] l.terms@[t]).0 == step
}

/// `s` fits the entry fact that it names: that fact's node, the first byte of its cell, and its
/// rows.
#[verifier::opaque]
spec fn leaf_for(s: LeafWriteSpec, parts: Seq<InboxPart>, facts: Seq<AssertData>) -> bool {
    &&& s.fact_index < facts.len()
    &&& facts[s.fact_index as int] matches AssertData::Stores { view, target } && s.node.den()
        == target.node.den() && exists|i: int|
        0 <= i < parts.len() && #[trigger] span_in(s, parts[i], view) && items_placed(s, view)
}

/// Entry fact `a` says what is stored in an inbox of `parts`.
#[verifier::opaque]
spec fn stores_in(parts: Seq<InboxPart>, a: AssertData) -> bool {
    a matches AssertData::Stores { view, .. } && exists|i: int|
        0 <= i < parts.len() && #[trigger] holds_view(parts[i], view)
}

/// Some leaf in `leaves` is for entry fact `x`.
#[verifier::opaque]
pub open spec fn has_leaf(leaves: Seq<LeafWriteSpec>, x: int) -> bool {
    exists|i: int| 0 <= i < leaves.len() && (#[trigger] leaves[i]).fact_index == x
}

/// Each leaf fits its entry fact, and each of the first `n` entry facts that says what is stored in
/// an inbox has a leaf.
#[verifier::opaque]
spec fn leaves_for(
    leaves: Seq<LeafWriteSpec>,
    parts: Seq<InboxPart>,
    facts: Seq<AssertData>,
    n: int,
) -> bool {
    &&& forall|i: int| 0 <= i < leaves.len() ==> #[trigger] leaf_for(leaves[i], parts, facts)
    &&& forall|x: int| 0 <= x < n && #[trigger] stores_in(parts, facts[x]) ==> has_leaf(leaves, x)
}

/// The end of the last part, or 0.
spec fn end_of(parts: Seq<InboxPart>) -> int {
    if parts.len() == 0 {
        0
    } else {
        parts.last().end as int
    }
}

/// `list` is the parts, in order.
#[verifier::opaque]
spec fn parts_listed(list: Seq<(BufferIx, usize, usize)>, parts: Seq<InboxPart>) -> bool {
    list =~= parts.map_values(|p: InboxPart| (p.buffer, p.start, p.end))
}

impl PlanBlockWriter {
    /// **The writer belongs to the plan with these places and entry facts.** Its parts are theirs.
    /// The cells, the picks, the feed table, the words of each store and the tables of values and
    /// of groups go where `places` has them, with the same kinds and sizes. Each leaf is for the
    /// entry fact that it names, inside that fact's part, and every entry fact that says what is
    /// stored in an inbox has a leaf.
    ///
    /// It does **not** say that a leaf's rows are those that its fact is keyed by (`picked_only`),
    /// that no two writers fill one byte, that a constant is the number that the plan asks for,
    /// that `span_end` is the last row's end, or that every word that the plan reads is written.
    /// Verified startup checks the rest (`BlockBuilder::open`), and refuses the plan where the
    /// answer is no.
    pub closed spec fn for_plan(&self, places: InvocationPlaces, facts: Seq<AssertData>) -> bool {
        &&& self.block_len == end_of(places.parts@) && parts_listed(
            self.part_starts@,
            places.parts@,
        )
        &&& stores_for(self.cells_plans@, places.cells@, places.parts@, places.cells@.len() as int)
        &&& picks_for(self.picks_plan, places.picks, places.parts@)
        &&& feed_for(self.feed_plan, places.feed, places.parts@) && aux_inputs_for(
            self.aux_inputs_plan,
            places.aux_inputs,
            places.parts@,
        )
        &&& states_for(
            self.states_plan@,
            places.recurrent_states@,
            places.parts@,
            places.recurrent_states@.len() as int,
        )
        &&& leaves_for(self.leaves_plan@, places.parts@, facts, facts.len() as int)
    }

    /// Where the writer of the plan with these places writes its tables.
    pub(super) proof fn lemma_places(&self, places: InvocationPlaces, facts: Seq<AssertData>)
        requires
            self.for_plan(places, facts),
        ensures
            stores_for(self.cells_plans@, places.cells@, places.parts@, places.cells@.len() as int),
            picks_for(self.picks_plan, places.picks, places.parts@) && feed_for(
                self.feed_plan,
                places.feed,
                places.parts@,
            ),
            aux_inputs_for(self.aux_inputs_plan, places.aux_inputs, places.parts@),
            states_for(
                self.states_plan@,
                places.recurrent_states@,
                places.parts@,
                places.recurrent_states@.len() as int,
            ),
    {
    }
}

// ---------------------------------------------------------------- Where each writer writes
/// The first byte in the block of `n` words of `kind` from word `t.at` of buffer `t.buf`.
pub(super) fn place(parts: &[InboxPart], t: TableAt, kind: WordKindData, n: u64) -> (r: Result<
    usize,
    WriterFault,
>)
    ensures
        r matches Ok(from) ==> placed(parts@, t, kind, n as int, from as int),
{
    let refused = WriterFault::Outside { buffer: BufferIx(t.buf) };
    let mut i: usize = 0;
    while i < parts.len()
        decreases parts@.len() - i,
    {
        let p = parts[i];
        if p.buffer.0 == t.buf && t.at >= 0 && p.start <= p.end {
            let room = (p.end - p.start) as u64;
            let (off, len) = match (
                (t.at as u64).checked_mul(kind_width(&kind)),
                n.checked_mul(kind_width(&kind)),
            ) {
                (Some(off), Some(len)) if off <= room && len <= room - off => (off, len),
                _ => return Err(refused),
            };
            let from = p.start + off as usize;
            proof {
                reveal(placed);
                assert(lies_in(parts@[i as int], t, kind, n as int, from as int));
            }
            return Ok(from);
        }
        i += 1;
    }
    Err(refused)
}

/// Where the cells' tables of each store go.
fn open_cells_plans(parts: &[InboxPart], cells: &[StoreCells]) -> (r: Result<
    Vec<CellsWritePlan>,
    WriterFault,
>)
    ensures
        r matches Ok(w) ==> stores_for(w@, cells@, parts@, cells@.len() as int),
{
    let mut ws: Vec<CellsWritePlan> = Vec::new();
    let mut i: usize = 0;
    while i < cells.len()
        invariant
            i <= cells@.len() && stores_for(ws@, cells@, parts@, i as int),
        decreases cells@.len() - i,
    {
        let t = &cells[i].at;
        let first_at = match t.window {
            Some(x) => Some(place(parts, x.first, t.kind, t.requests as u64)?),
            None => None,
        };
        ws.push(
            CellsWritePlan {
                starts_at: place(parts, t.starts, t.kind, t.requests as u64 + 1)?,
                lens_at: place(parts, t.lens, t.kind, t.requests as u64)?,
                slots_at: place(parts, t.slots, t.slot_kind, t.tokens as u64)?,
                kind: t.kind,
                slot_kind: t.slot_kind,
                requests: t.requests,
                tokens: t.tokens,
                cells: t.cells,
                first_at,
            },
        );
        i += 1;
    }
    Ok(ws)
}

/// Where the pick table goes, if there is one.
fn open_picks_plan(parts: &[InboxPart], picks: &Option<PicksAt>) -> (r: Result<
    Option<PicksWritePlan>,
    WriterFault,
>)
    ensures
        r matches Ok(w) ==> picks_for(w, *picks, parts@),
{
    let Some(t) = picks else {
        return Ok(None);
    };
    Ok(
        Some(
            PicksWritePlan {
                at: place(parts, t.at, t.kind, t.entries as u64)?,
                kind: t.kind,
                entries: t.entries,
            },
        ),
    )
}

/// Where the feed table goes, if there is one.
fn open_feed_plan(parts: &[InboxPart], feed: &Option<FeedAt>) -> (r: Result<
    Option<FeedWritePlan>,
    WriterFault,
>)
    ensures
        r matches Ok(w) ==> feed_for(w, *feed, parts@),
{
    let Some(t) = feed else {
        return Ok(None);
    };
    let has_at = place(parts, t.has, WordKindData::I32, t.tokens as u64)?;
    let src_at = place(parts, t.src, WordKindData::I32, t.tokens as u64)?;
    Ok(Some(FeedWritePlan { has_at, src_at, tokens: t.tokens }))
}

/// Where the tables of values and of groups go, if there are any.
fn open_aux_inputs_plan(parts: &[InboxPart], aux_inputs: &Option<AuxiliaryInputTables>) -> (r:
    Result<Option<AuxiliaryInputWritePlan>, WriterFault>)
    ensures
        r matches Ok(w) ==> aux_inputs_for(w, *aux_inputs, parts@),
{
    let Some(t) = aux_inputs else {
        return Ok(None);
    };
    let n = t.tokens as u64;
    let values = match &t.values {
        Some(v) => Some(
            ValuesWritePlan {
                has_at: place(parts, v.has, WordKindData::I32, n)?,
                unit_at: place(parts, v.unit, WordKindData::I32, n)?,
                at_at: match v.at {
                    Some(x) => Some(place(parts, x, WordKindData::I32, n)?),
                    None => None,
                },
            },
        ),
        None => None,
    };
    let groups = match &t.groups {
        Some(g) => Some(
            GroupsWritePlan {
                high_at: place(parts, g.high, WordKindData::I32, n)?,
                req_at: place(parts, g.req, WordKindData::I32, n)?,
                pos_at: place(parts, g.pos, WordKindData::I32, n)?,
            },
        ),
        None => None,
    };
    Ok(Some(AuxiliaryInputWritePlan { values, groups, tokens: t.tokens }))
}

/// The parts as the writer lists them.
fn list_parts(parts: &[InboxPart]) -> (r: Vec<(BufferIx, usize, usize)>)
    ensures
        parts_listed(r@, parts@),
{
    let mut r: Vec<(BufferIx, usize, usize)> = Vec::new();
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len(),
            r@.len() == i,
            forall|k: int|
                0 <= k < i ==> #[trigger] r@[k] == (
                    parts@[k].buffer,
                    parts@[k].start,
                    parts@[k].end,
                ),
        decreases parts@.len() - i,
    {
        r.push((parts[i].buffer, parts[i].start, parts[i].end));
        i += 1;
    }
    proof {
        reveal(parts_listed);
    }
    r
}

/// The place in the list of the part that goes to buffer `b`.
fn part_to(parts: &[InboxPart], b: BufferIx) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < parts@.len() && parts@[i as int].buffer == b,
        r is None ==> forall|i: int| 0 <= i < parts@.len() ==> (#[trigger] parts@[i]).buffer != b,
{
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] parts@[k]).buffer != b,
        decreases parts@.len() - i,
    {
        if parts[i].buffer.0 == b.0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------- The client leaves
/// The number that `a` is, if it is one.
fn number(a: &AffineData) -> (r: Option<i64>) {
    if a.words.is_empty() && a.linear.terms.is_empty() && a.linear.stride_terms.is_empty() {
        Some(a.linear.constant)
    } else {
        None
    }
}

/// `(c, d)` if `l` is `c + dim(d)`.
pub(super) fn dim_plus(l: &LinearData) -> (r: Option<(i64, u64)>) {
    if l.terms.len() != 1 || !l.stride_terms.is_empty() || l.terms[0].0 != 1 {
        return None;
    }
    match &l.terms[0].1 {
        VarData::Dim(d) => Some((l.constant, *d)),
        _ => None,
    }
}

/// The coordinate by which a leaf's index names its row. With `false` it is the row itself, with
/// `true` the entry of the pick table that names it.
fn item_dim(index: &AffineData, picks: &Option<PicksAt>) -> (r: Option<(u64, bool)>) {
    if index.words.is_empty() {
        return match dim_plus(&index.linear) {
            Some((0, d)) => Some((d, false)),
            _ => None,
        };
    }
    let l = &index.linear;
    let Some(k) = picks else {
        return None;
    };
    if index.words.len() != 1 || index.words[0].0 != 1 || l.constant != 0 || !l.terms.is_empty()
        || !l.stride_terms.is_empty() {
        return None;
    }
    let w = &index.words[0].1;
    match dim_plus(&w.index) {
        Some((at, d)) if at == k.at.at && w.buffer.0 == k.at.buf && kind_eq(
            &w.kind,
            &k.kind,
        ) => Some((d, true)),
        _ => None,
    }
}

/// How a leaf's fact names its elements.
struct LeafKeys {
    /// The coordinate of the row.
    item: u64,
    /// The row is an entry of the pick table.
    picked: bool,
    /// The coordinate of the element, and how many there are; `None`: the row is one element.
    elem: Option<u64>,
    count: u64,
}

/// The keys of a leaf's fact: group -2 (the batch tokens) or 0 (the positions of the input), no
/// pin, no guard.
fn leaf_keys(view: &ViewData, target: &TargetData, picks: &Option<PicksAt>) -> (r: Option<
    LeafKeys,
>) {
    match number(&target.group) {
        Some(g) if g == 0 || g == -2 => {},
        _ => return None,
    }
    if target.pin.is_some() || !view.guards.is_empty() || !target.element.words.is_empty() {
        return None;
    }
    let (item, picked) = item_dim(&target.index, picks)?;
    if let Some(0) = number(&target.element) {
        return Some(LeafKeys { item, picked, elem: None, count: 1 });
    }
    match dim_plus(&target.element.linear) {
        Some((0, e)) if e != item && e < view.bounds.len() as u64 => {
            let b = &view.bounds[e as usize];
            if b.constant < 1 || !b.terms.is_empty() || !b.stride_terms.is_empty() {
                return None;
            }
            Some(LeafKeys { item, picked, elem: Some(e), count: b.constant as u64 })
        },
        _ => None,
    }
}

/// How many bytes after the start of one row of a leaf the next one begins, from the offset of the
/// leaf's cell. The offset must be a number, plus that many bytes for each row, plus `elem` bytes
/// for each element. A coordinate that takes only one value may be left out. For a leaf of one row
/// it is the row's own length, `row`. `None`: the offset has another form, or the distance is
/// smaller than the row, so that two rows would share bytes, or it is no whole number of words.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn item_step(offset: &AffineData, k: &LeafKeys, items: i64, item_bytes: u64, elem: u64) -> (r:
    Option<u64>)
    requires
        0 < elem && item_bytes as int % elem as int == 0,
    ensures
        r matches Some(s) ==> item_bytes <= s && s as int % elem as int == 0 && (s == item_bytes
            || has_step(offset.linear, s as int)),
        items <= 1 && r is Some ==> r == Some(item_bytes),
{
    if !offset.words.is_empty() || !offset.linear.stride_terms.is_empty() || offset.linear.constant
        < 0 {
        return None;
    }
    let (mut step, mut by_elem): (Option<u64>, bool) = (None, false);
    let ts = &offset.linear.terms;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            0 < elem && *ts == offset.linear.terms,
            step matches Some(s) ==> item_bytes <= s && s as int % elem as int == 0 && has_step(
                offset.linear,
                s as int,
            ),
        decreases ts@.len() - i,
    {
        let c = ts[i].0;
        let d = match &ts[i].1 {
            VarData::Dim(d) => *d,
            _ => return None,
        };
        if c < 0 {
            return None;
        }
        if d == k.item && step.is_none() && item_bytes <= c as u64 && c as u64 % elem == 0 {
            assert(offset.linear.terms@[i as int].0 == c);
            step = Some(c as u64);
        } else if k.elem == Some(d) && !by_elem && c as u64 == elem {
            by_elem = true;
        } else {
            return None;
        }
        i += 1;
    }
    if !by_elem && k.count > 1 {
        None
    } else if items <= 1 {
        Some(item_bytes)
    } else {
        step
    }
}

/// The number of `items_len`, if it fits a `u64`.
fn compute_items_len(items: u64, step: u64, item_bytes: u64) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == items_len(items as int, step as int, item_bytes as int),
        r matches Some(n) ==> items > 1 ==> step <= n,
{
    if items == 0 {
        return Some(0);
    }
    let before = (items - 1).checked_mul(step)?;
    proof {
        if items > 1 {
            vstd::arithmetic::mul::lemma_mul_inequality(1, items - 1, step as int);
        }
    }
    before.checked_add(item_bytes)
}

/// The writer of the client leaf that entry fact `x` names in part `p`. `view` and `target` are the
/// fact's, and its words are of kind `word`. Refused by name: a leaf whose elements have bytes
/// between them or whose rows share bytes (`item_step`), whose fact has a guard or a pin, or whose
/// rows are named in another way than by the token index, the position in the input or the pick
/// table.
fn leaf_spec(
    x: usize,
    view: &ViewData,
    target: &TargetData,
    word: WordKindData,
    p: InboxPart,
    picks: &Option<PicksAt>,
    params: &[(i64, i64)],
) -> (r: Result<LeafWriteSpec, WriterFault>)
    requires
        holds_view(p, *view),
    ensures
        r matches Ok(s) ==> {
            &&& s.fact_index == x && s.node.den() == target.node.den() && span_in(s, p, *view)
            &&& items_placed(s, *view)
        },
{
    let refused = Err(WriterFault::Leaf { fact: x });
    let Some(k) = leaf_keys(view, target, picks) else {
        return refused;
    };
    if k.item >= view.bounds.len() as u64 || p.start > p.end {
        return refused;
    }
    let none: [LinearData; 0] = [];
    let Some(items) = extreme(&view.bounds[k.item as usize], &none, params, true) else {
        return refused;
    };
    let (width, room) = (kind_width(&word), (p.end - p.start) as u64);
    let item_bytes = match k.count.checked_mul(width) {
        Some(n) if n <= room && k.count <= room => n,
        _ => return refused,
    };
    let offset = &view.cells[0].offset;
    if items < 0 || view.cells[0].width != width {
        return refused;
    }
    proof {
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(k.count as int, width as int);
    }
    let Some(step) = item_step(offset, &k, items, item_bytes, width) else {
        return refused;
    };
    let base = offset.linear.constant;
    let len = match compute_items_len(items as u64, step, item_bytes) {
        Some(n) if 0 <= base && base as u64 <= room && n <= room - base as u64 => n,
        _ => return refused,
    };
    let start = p.start + base as usize;
    let s = LeafWriteSpec {
        fact_index: x,
        node: NodeIdData { base: target.node.base, sub: target.node.sub },
        part_start: p.start,
        base_off: base as usize,
        row_stride: step as usize,
        elem_stride: width as usize,
        elem_count: k.count as usize,
        kind: word,
        picked_only: k.picked,
        span_start: start,
        span_end: start + len as usize,
    };
    assert(span_in(s, p, *view));
    assert(items_placed(s, *view)) by {
        let own = s.elem_count * s.elem_stride;
        assert(step <= room && own == item_bytes && s.row_stride == step);
        assert(s.span_end == s.span_start + items_len(items as int, s.row_stride as int, own));
        assert(*offset == view.cells@[0].offset);
    }
    Ok(s)
}

/// The list of leaves stays right when the next entry fact and its leaf are added.
proof fn lemma_leaf_next(
    leaves: Seq<LeafWriteSpec>,
    s: LeafWriteSpec,
    parts: Seq<InboxPart>,
    facts: Seq<AssertData>,
    x: int,
)
    requires
        leaves_for(leaves, parts, facts, x),
        leaf_for(s, parts, facts),
        s.fact_index == x,
    ensures
        leaves_for(leaves.push(s), parts, facts, x + 1),
{
    reveal(leaves_for);
    reveal(has_leaf);
    let more = leaves.push(s);
    assert(more[leaves.len() as int].fact_index == x);
    assert forall|y: int| 0 <= y < x + 1 && #[trigger] stores_in(parts, facts[y]) implies has_leaf(
        more,
        y,
    ) by {
        if y < x {
            let i = choose|i: int| 0 <= i < leaves.len() && (#[trigger] leaves[i]).fact_index == y;
            assert(more[i] == leaves[i]);
        }
    }
}

/// The list of leaves stays right for one more entry fact, if that says nothing of an inbox.
proof fn lemma_no_leaf(
    leaves: Seq<LeafWriteSpec>,
    parts: Seq<InboxPart>,
    facts: Seq<AssertData>,
    x: int,
)
    requires
        leaves_for(leaves, parts, facts, x),
        !stores_in(parts, facts[x]),
    ensures
        leaves_for(leaves, parts, facts, x + 1),
{
    reveal(leaves_for);
}

/// The part of the block about whose content entry fact `a` speaks.
fn stored_part(parts: &[InboxPart], a: &AssertData) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < parts@.len() && a is Stores && holds_view(
            parts@[i as int],
            a->view,
        ),
        r is None ==> !stores_in(parts@, *a),
{
    proof {
        reveal(stores_in);
    }
    match a {
        AssertData::Stores { view, .. } => if view.cells.is_empty() {
            None
        } else {
            part_to(parts, view.cells[0].buffer)
        },
        _ => None,
    }
}

/// The byte at which offset `c` starts, for a refusal; 0 if it is no byte's number.
fn first_byte(c: i64) -> (r: usize) {
    if c < 0 || c as u64 > usize::MAX as u64 {
        0
    } else {
        c as usize
    }
}

/// The writers of the client leaves, in the order of the entry facts. An entry fact that says that
/// an inbox stores anything else refuses the plan, since no writer fills it.
fn open_leaves(
    facts: &[AssertData],
    opened: &OpenedPlan,
    places: &InvocationPlaces,
    params: &[(i64, i64)],
) -> (r: Result<Vec<LeafWriteSpec>, WriterFault>)
    requires
        opened.wf(),
        opened.facts() == facts@,
    ensures
        r matches Ok(ls) ==> leaves_for(ls@, places.parts@, facts@, facts@.len() as int),
{
    let parts = places.parts.as_slice();
    let mut leaves: Vec<LeafWriteSpec> = Vec::new();
    let mut x: usize = 0;
    proof {
        opened.lemma_len();
        reveal(leaves_for);
    }
    while x < facts.len()
        invariant
            x <= facts@.len(),
            parts@ == places.parts@,
            opened.kinds().len() == facts@.len(),
            leaves_for(leaves@, parts@, facts@, x as int),
        decreases facts@.len() - x,
    {
        if let (Some(i), AssertData::Stores { view, target }) = (
            stored_part(parts, &facts[x]),
            &facts[x],
        ) {
            let word = match opened.kind(x) {
                EntryKind::ClientLeaf { word } => word,
                EntryKind::Other => return Err(
                    WriterFault::Unwritten {
                        buffer: parts[i].buffer,
                        at: first_byte(view.cells[0].offset.linear.constant),
                    },
                ),
            };
            let s = leaf_spec(x, view, target, word, parts[i], &places.picks, params)?;
            proof {
                reveal(leaf_for);
                assert(span_in(s, parts@[i as int], *view));
                lemma_leaf_next(leaves@, s, parts@, facts@, x as int);
            }
            leaves.push(s);
        } else {
            proof {
                lemma_no_leaf(leaves@, parts@, facts@, x as int);
            }
        }
        x += 1;
    }
    Ok(leaves)
}

/// **Plan `q`'s writer**, for a plan whose tables are all the engine's: [`open_tables_writer`] and
/// then [`with_reads`]. It is made once at open, after the plan's places (`open_places`) and its
/// entry facts (`open_plan`).
pub fn open_block_writer(
    d: &DeploymentData,
    q: usize,
    places: &InvocationPlaces,
    opened: &OpenedPlan,
) -> (r: Result<PlanBlockWriter, WriterFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        opened.wf(),
        opened.facts() == d.plans@[q as int].entry@,
    ensures
        r matches Ok(w) ==> w.for_plan(*places, d.plans@[q as int].entry@),
{
    let w = open_tables_writer(d, q, places, opened)?;
    with_reads(d, q, places, w, &[])
}

/// **The writer of the engine's own tables and of the leaves of plan `q`**, without the check of
/// what the plan reads. A plugin that writes tables beside them uses it to find its own, and
/// [`with_reads`] then goes on. Refused by name: a client leaf in a form that no writer writes, and
/// a table outside its part.
pub fn open_tables_writer(
    d: &DeploymentData,
    q: usize,
    places: &InvocationPlaces,
    opened: &OpenedPlan,
) -> (r: Result<PlanBlockWriter, WriterFault>)
    requires
        q < d.plans@.len(),
        opened.wf(),
        opened.facts() == d.plans@[q as int].entry@,
    ensures
        r matches Ok(w) ==> w.for_plan(*places, d.plans@[q as int].entry@),
{
    let p = &d.plans[q];
    let parts = places.parts.as_slice();
    let block_len = if parts.is_empty() {
        0
    } else {
        parts[parts.len() - 1].end
    };
    Ok(
        PlanBlockWriter {
            block_len,
            part_starts: list_parts(parts),
            cells_plans: open_cells_plans(parts, places.cells.as_slice())?,
            picks_plan: open_picks_plan(parts, &places.picks)?,
            feed_plan: open_feed_plan(parts, &places.feed)?,
            aux_inputs_plan: open_aux_inputs_plan(parts, &places.aux_inputs)?,
            states_plan: open_states_plan(parts, places.recurrent_states.as_slice())?,
            leaves_plan: open_leaves(
                p.entry.as_slice(),
                opened,
                places,
                p.frame.params.as_slice(),
            )?,
            windows_plan: Vec::new(),
            groups_plan: Vec::new(),
            lens_before_plan: Vec::new(),
            runs_plan: RunsWritePlan { lists: Vec::new(), tables: Vec::new() },
            beside_plan: Vec::new(),
            consts_plan: Vec::new(),
        },
    )
}

/// **The writer `w` with all that the plan's reads name beside its tables**: the words of a window,
/// the groups, the older lengths, the lists of blocks, the lists that divide the requests, and the
/// constants. `beside` has the columns that a plugin's writer fills. Refused by name: a plan that
/// reads a word of an inbox that no writer fills, or whose reads cannot be placed.
pub fn with_reads(
    d: &DeploymentData,
    q: usize,
    places: &InvocationPlaces,
    w: PlanBlockWriter,
    beside: &[Column],
) -> (r: Result<PlanBlockWriter, WriterFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        w.for_plan(*places, d.plans@[q as int].entry@),
    ensures
        r matches Ok(x) ==> x.for_plan(*places, d.plans@[q as int].entry@) && x.block_len
            == w.block_len && x.states_plan == w.states_plan && x.part_starts == w.part_starts,
{
    let mut w = w;
    let found = check_reads(d, q, places, &w, beside)?;
    w.windows_plan = found.windows;
    w.groups_plan = found.groups;
    w.lens_before_plan = found.lens_before;
    w.runs_plan = found.runs;
    w.beside_plan = found.beside;
    w.consts_plan = found.consts;
    Ok(w)
}

} // verus!
