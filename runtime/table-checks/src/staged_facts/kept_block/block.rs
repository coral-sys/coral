//! **The whole block, column by column** (`ReusedBlock::write`). A plan's columns are one list
//! ([`BlockColumn`]), made at verified startup, and no two of them have a byte in common. A step
//! goes through the list once. Between two records only this is known of the block: after the end
//! that a column had in the last record stand its empty words (`ends_are`).
use super::aux_inputs::write_aux_inputs;
use super::beside::write_beside;
use super::cells::{write_firsts, write_lens, write_lens_before, write_slots, write_starts};
use super::feed::write_feed;
use super::groups::write_groups;
use super::leaf::write_leaf;
use super::lists::write_list;
use super::picks::write_picks;
use super::rows::BatchSource;
use super::whole::write_whole;
use super::units::{write_part, write_reads, write_units};
use super::windows::{write_listed, write_lows};
#[cfg(verus_keep_ghost)]
use super::{
    aux_inputs::aux_inputs_room,
    beside::{beside_is, beside_room},
    cells::{firsts_are, request_room},
    feed::feed_room,
    whole::{lemma_whole_alike, whole_is, whole_room},
    leaf::{first_of, leaf_is, lemma_leaf_stays, request_input_written},
    lists::{lemma_list_stays, list_is, list_room},
    units::{lemma_part_unit, kept_units_column_matches, reads_are, reads_fit, units_fit},
    windows::{lemma_lows_stay, listed_are, listed_room, lows_are},
    writer::{lemma_none_written, lemma_one_written},
};
#[cfg(verus_keep_ghost)]
use super::super::{
    record_aux_inputs::column_says,
    record_cells::{lemma_next_tokens, lens_before_say, lens_say, slot_words_say, tokens_before},
    record_feed::{feed_token_is, feed_words_are, feeding_step_of},
    record_picks::{output_count_before, lemma_emitting, picks_match, picks_rest},
    record_states::{starts_say, state_read_at, units_listed},
    written::cells::lemma_starts_rise,
};
use coral_plan_input_tables::column::Column;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{
        apart, lemma_column_stays, lemma_only_same, lemma_words_of, lemma_words_same, only,
        word_of, words_of,
    },
    layout::laid_out,
    table::{empty_from, lemma_empty_stays},
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::table_writer::only_columns;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

#[allow(
    missing_docs,
    reason = "verus! makes methods for the fields of the cases, without docs"
)]
mod what {
    use super::super::super::record_write_beside::SplitListTable;
    use super::super::super::record_write_runs::{RunList, RunTable};
    use super::super::units::{ReadWord, UnitAsks};
    use super::super::aux_inputs::AuxiliaryInputColumn;
    use super::super::super::record_feed::FeedColumn;
    use super::super::groups::GroupWord;
    use vstd::prelude::*;
    verus! {

/// What a column says.
#[derive(Clone, Copy)]
pub enum ColumnContent {
    /// How many steps stand before each batched request of the record, and the total.
    Starts,
    /// How many steps the request of each batched request has after the record.
    Lens,
    /// How many it had before the record.
    LensBefore,
    /// The first page that each batched request lists in a store.
    Firsts(usize),
    /// The cell of each step in a store, with pages of so many cells.
    Slots(usize, u32),
    /// The step of each output.
    Picks,
    /// An element of a client input: which input, whether it has an entry for each output
    /// instead of each step, and which element.
    Leaf(usize, bool, usize),
    /// All elements of a client input that has one row: which input, and how many.
    Whole(usize, usize),
    /// One of the words that each batched request reads in a store of units.
    Read(usize, ReadWord),
    /// The units of a store that the batched requests write.
    Unit(usize, UnitAsks),
    /// One part of these units, where there is a table for each unit that a batched request
    /// writes: the number says which of the units.
    Part(usize, UnitAsks, u32),
    /// The table of a store's states on the way, with so many words. Every word is written in
    /// every record.
    Cut(usize, usize),
    /// How many positions the pages that each batched request lists in a store hold, with pages
    /// of so many cells.
    Listed(usize, u32),
    /// The first position that each step reads, in a store whose steps read so many back.
    Low(u32),
    /// A table of a list of blocks, and how the list is cut.
    List(RunTable, RunList),
    /// A list that splits the requests between two kernels.
    Beside(SplitListTable),
    /// One of the two words of the feed table.
    Feed(FeedColumn),
    /// One of the words of the values that batch tokens read, or of the batch tokens that are
    /// computed together.
    AuxiliaryInput(AuxiliaryInputColumn),
    /// One of the lists of the record's groups, of so many words. What it says is checked on
    /// the finished block.
    Groups(GroupWord, usize),
    /// The same number in every record. It is written with the first one and stays.
    Word(i64),
}

} // verus!
}
pub use what::ColumnContent;

verus! {

/// A column and what it says.
#[derive(Clone, Copy)]
pub struct BlockColumn {
    /// Where it lies.
    pub at: Column,
    /// What it says.
    pub what: ColumnContent,
}

/// How many places of each kind a record uses.
#[derive(Clone, Copy)]
pub struct Used {
    /// Its batched requests.
    pub requests: usize,
    /// Its steps.
    pub steps: usize,
    /// Its outputs.
    pub outputs: usize,
}

/// The columns of a plan's tables.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn columns(ts: Seq<BlockColumn>) -> Seq<Column> {
    ts.map_values(|t: BlockColumn| t.at)
}

/// How many places the batch uses: batched requests, steps and outputs.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn used_by<R: BatchSource>(batch: &R) -> (int, int, int) {
    let n = batch.batch().requests@.len() as int;
    (n, tokens_before(batch.batch(), n), output_count_before(batch.batch(), n))
}

/// The number of words of a column that every record writes in full; 0 for any other column.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn always_used(w: ColumnContent) -> int {
    match w {
        ColumnContent::List(t, _) => t.n as int,
        ColumnContent::Whole(_, n) => n as int,
        ColumnContent::Cut(_, n) => n as int,
        ColumnContent::Beside(t) => t.n as int,
        _ => 0,
    }
}

/// How many of the column's words a record that used `u` writes. A list of blocks, a whole input,
/// the table of states on the way and a list that splits the requests are written in full in each
/// record.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn places_of(w: ColumnContent, u: (int, int, int)) -> int {
    match w {
        ColumnContent::Starts
        | ColumnContent::Lens
        | ColumnContent::LensBefore
        | ColumnContent::Firsts(_)
        | ColumnContent::Read(_, _)
        | ColumnContent::Listed(_, _)
        | ColumnContent::Part(_, _, _) => u.0,
        ColumnContent::Slots(_, _)
        | ColumnContent::Low(_)
        | ColumnContent::Feed(_)
        | ColumnContent::AuxiliaryInput(_)
        | ColumnContent::Leaf(_, false, _) => u.1,
        ColumnContent::Picks | ColumnContent::Leaf(_, true, _) => u.2,
        ColumnContent::Unit(_, x) => u.0 * x.keeps,
        // Written in full in each record that runs a step.
        ColumnContent::Groups(_, n) => if u.1 > 0 {
            n as int
        } else {
            0
        },
        ColumnContent::List(_, _)
        | ColumnContent::Whole(_, _)
        | ColumnContent::Cut(_, _)
        | ColumnContent::Word(_)
        | ColumnContent::Beside(_) => always_used(w),
    }
}

/// The empty word, which stands after the words that a record wrote.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn empty_of(w: ColumnContent, u: (int, int, int)) -> int {
    match w {
        ColumnContent::Starts => u.1,
        ColumnContent::Slots(_, _) => -1,
        ColumnContent::Word(v) => v as int,
        _ => 0,
    }
}

/// Where the column's words end in a record that used `u`, and its empty word there.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn column_end(w: ColumnContent, u: (int, int, int)) -> (int, int) {
    (places_of(w, u), empty_of(w, u))
}

/// Column `t` ends where a record that used `u` left it.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn column_ends_at(b: Seq<u8>, t: BlockColumn, u: (int, int, int)) -> bool {
    let (end, empty) = column_end(t.what, u);
    0 <= end <= t.at.n && 0 <= u.1 <= i32::MAX && empty_from(b, t.at, end, empty)
}

/// Each column ends where a record that used `u` left it, except column `late.0`, which has
/// `late.1` words.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn ends_are(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    u: (int, int, int),
    late: (int, int),
) -> bool {
    late_ends(b, ts, late) && forall|i: int|
        0 <= i < ts.len() && i != late.0 ==> #[trigger] column_ends_at(b, ts[i], u)
}

/// Column `t` has room for the batch, and the batch's numbers fit its words.
#[verifier::opaque]
pub open spec fn room_in<R: BatchSource>(t: BlockColumn, source: &R) -> bool {
    let (batch, n) = (source.batch(), source.batch().requests@.len() as int);
    let signed = t.at.kind == WordKindData::I32 || t.at.kind == WordKindData::I64;
    &&& tokens_before(batch, n) <= i32::MAX
    &&& match t.what {
        ColumnContent::Starts => n < t.at.n,
        ColumnContent::Lens => n <= t.at.n && forall|s: int|
            0 <= s < n ==> (#[trigger] batch.requests@[s]).old + batch.requests@[s].count
                <= i32::MAX,
        ColumnContent::LensBefore => n <= t.at.n && forall|s: int|
            0 <= s < n ==> (#[trigger] batch.requests@[s]).old <= i32::MAX,
        ColumnContent::Firsts(e) => n <= t.at.n && e < source.stores() && forall|s: int|
            0 <= s < n ==> #[trigger] source.pages(e as int).first_of(s) <= i32::MAX,
        ColumnContent::Slots(e, cells) => {
            &&& signed && e < source.stores() && cells > 0 && tokens_before(batch, n) <= t.at.n
            &&& forall|s: int|
                0 <= s < n ==> #[trigger] request_room(
                    source.pages(e as int),
                    batch,
                    s,
                    cells as int,
                    t.at.kind,
                )
        },
        ColumnContent::Picks => output_count_before(batch, n) <= t.at.n,
        ColumnContent::Leaf(x, picked, j) => {
            &&& first_of(batch, picked, n) <= t.at.n && j < source.leaf_elems(x as int)
            &&& source.has_input(x as int, picked) && source.leaf_fits(x as int, t.at.kind)
        },
        ColumnContent::Read(g, w) => g < source.unit_stores() && source.said(g as int).reads.len()
            == n <= t.at.n && reads_fit(source.said(g as int).reads, w, t.at.kind),
        ColumnContent::Unit(g, x) => {
            let said = source.said(g as int);
            &&& g < source.unit_stores() && said.reads.len() == n && said.writes.len() == n
                * x.keeps <= t.at.n && units_fit(said.writes, t.at.kind)
            &&& x.one_step ==> forall|s: int|
                0 <= s < n ==> (#[trigger] batch.requests@[s]).count == 1
            &&& x.one_cell ==> forall|s: int| (#[trigger] state_read_at(said.reads, s)).1 == 0
            &&& forall|s: int| 0 <= s < n ==> (#[trigger] batch.requests@[s]).way is None
        },
        ColumnContent::Part(g, x, j) => {
            let said = source.said(g as int);
            &&& g < source.unit_stores() && said.reads.len() == n <= t.at.n && j < x.keeps
                && said.writes.len() == n * x.keeps && units_fit(said.writes, t.at.kind)
            &&& forall|s: int| 0 <= s < n ==> (#[trigger] batch.requests@[s]).way is Some
            &&& x.one_step ==> forall|s: int|
                0 <= s < n ==> (#[trigger] batch.requests@[s]).count == 1
            &&& x.one_cell ==> forall|s: int| (#[trigger] state_read_at(said.reads, s)).1 == 0
        },
        ColumnContent::Cut(g, m) => g < source.unit_stores() && source.said(g as int).cuts.len()
            == m == t.at.n && units_fit(source.said(g as int).cuts, t.at.kind),
        ColumnContent::Listed(e, cells) => n <= t.at.n && e < source.stores() && forall|s: int|
            0 <= s < n ==> #[trigger] listed_room(batch, source.pages(e as int), cells as int, s),
        ColumnContent::Low(_) => tokens_before(batch, n) <= t.at.n && forall|s: int|
            0 <= s < n ==> (#[trigger] batch.requests@[s]).old + batch.requests@[s].count
                <= i32::MAX,
        ColumnContent::List(x, l) => list_room(t.at, x, l, batch),
        ColumnContent::Whole(x, n) => whole_room(t.at, source, x as int, n as int),
        ColumnContent::Beside(x) => beside_room(t.at, x, source),
        ColumnContent::Feed(_) => t.at.kind == WordKindData::I32 && feed_room(
            source.fed(),
            tokens_before(batch, n),
            t.at.n as int,
        ),
        ColumnContent::AuxiliaryInput(w) => t.at.kind == WordKindData::I32 && aux_inputs_room(
            source.token_aux_inputs(),
            w,
            tokens_before(batch, n),
            t.at.n as int,
        ),
        ColumnContent::Groups(_, words) => t.at.kind == WordKindData::I32 && words == t.at.n
            && tokens_before(batch, n) > 0,
        ColumnContent::Word(_) => true,
    }
}

/// **Column `t` says what the batch says**, including its empty words.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open(super) spec fn says<R: BatchSource>(b: Seq<u8>, t: BlockColumn, batch: &R) -> bool {
    match t.what {
        ColumnContent::Starts => starts_say(words_of(b, t.at), batch.batch().den(), t.at.n - 1),
        ColumnContent::Lens => lens_say(words_of(b, t.at), batch.batch(), t.at.n as int),
        ColumnContent::LensBefore => lens_before_say(
            words_of(b, t.at),
            batch.batch(),
            t.at.n as int,
        ),
        ColumnContent::Firsts(e) => firsts_are(b, t.at, batch.pages(e as int), batch.batch()),
        ColumnContent::Slots(e, cells) => slot_words_say(
            words_of(b, t.at),
            batch.pages(e as int),
            batch.batch(),
            cells as int,
            t.at.n as int,
        ),
        ColumnContent::Picks => picks_match(words_of(b, t.at), batch.batch()),
        ColumnContent::Leaf(x, picked, j) => leaf_is(b, t.at, batch, (x as int, picked, j as int)),
        ColumnContent::Read(g, w) => reads_are(b, t.at, batch.said(g as int).reads, w),
        ColumnContent::Unit(g, _) => units_listed(
            words_of(b, t.at),
            batch.said(g as int).writes,
            t.at.n as int,
        ),
        ColumnContent::Part(g, x, j) => kept_units_column_matches(
            b,
            t.at,
            batch.said(g as int).writes,
            x.keeps as int,
            j as int,
        ),
        ColumnContent::Cut(g, _) => units_listed(
            words_of(b, t.at),
            batch.said(g as int).cuts,
            t.at.n as int,
        ),
        ColumnContent::Listed(e, cells) => listed_are(
            b,
            t.at,
            batch.pages(e as int),
            batch.batch(),
            cells as int,
        ),
        ColumnContent::Low(back) => lows_are(b, t.at, batch.batch(), back as int),
        ColumnContent::List(x, l) => list_is(b, t.at, x, l, batch.batch()),
        ColumnContent::Whole(x, _) => whole_is(b, t.at, batch, x as int),
        ColumnContent::Beside(x) => beside_is(b, t.at, x, batch),
        ColumnContent::Feed(w) => batch.fed() matches Some(x) && feed_words_are(
            words_of(b, t.at),
            x.ups,
            x.prev,
            w,
        ),
        ColumnContent::AuxiliaryInput(w) => column_says(
            words_of(b, t.at),
            t.at.n as int,
            batch.token_aux_inputs(),
            w,
        ),
        ColumnContent::Groups(_, _) => true,
        ColumnContent::Word(v) => empty_from(b, t.at, 0, v as int),
    }
}

/// **Writes the table of one column.** Of what the last record left, only its end is known.
fn write_table<R: BatchSource>(b: &mut [u8], t: &BlockColumn, batch: &R, was: &Used)
    requires
        batch.wf() && t.at.wf(old(b)@.len() as int) && room_in(*t, batch) && kind_allowed(*t),
        forall|s: int|
            0 <= s < batch.batch().requests@.len()
                ==> #[trigger] batch.batch().requests@[s].outputs_inside(),
        column_ends_at(old(b)@, *t, (was.requests as int, was.steps as int, was.outputs as int)),
    ensures
        says(final(b)@, *t, batch),
        only(old(b)@, final(b)@, t.at) && final(b)@.len() == old(b)@.len(),
{
    proof {
        reveal(room_in);
        reveal(whole_room);
        reveal(column_ends_at);
        reveal(says);
    }
    match t.what {
        ColumnContent::Starts => {
            write_starts(b, &t.at, batch, (was.requests, was.steps));
        },
        ColumnContent::Lens => write_lens(b, &t.at, batch, was.requests),
        ColumnContent::LensBefore => write_lens_before(b, &t.at, batch, was.requests),
        ColumnContent::Firsts(e) => write_firsts(b, &t.at, e, batch, was.requests),
        ColumnContent::Slots(e, cells) => write_slots(b, &t.at, e, batch, cells, was.steps),
        ColumnContent::Picks => {
            write_picks(b, &t.at, batch, was.outputs);
        },
        ColumnContent::Leaf(x, picked, j) => {
            write_leaf(
                b,
                &t.at,
                batch,
                (x, picked, j),
                if picked {
                    was.outputs
                } else {
                    was.steps
                },
            );
        },
        ColumnContent::Read(g, w) => write_reads(b, &t.at, batch.reads_of(g), w, was.requests),
        ColumnContent::Unit(g, x) => write_units(
            b,
            &t.at,
            batch.units_written_in(g),
            was.requests * x.keeps as usize,
        ),
        ColumnContent::Part(g, x, j) => write_part(
            b,
            &t.at,
            batch.units_written_in(g),
            batch.request_count(),
            (x.keeps as usize, j as usize),
            was.requests,
        ),
        ColumnContent::Cut(g, n) => write_units(b, &t.at, batch.request_cuts(g), n),
        ColumnContent::Feed(w) => {
            let Some(x) = batch.feed() else {
                proof {
                    reveal(feed_room);
                }
                return;
            };
            proof {
                reveal(feed_room);
            }
            write_feed(b, &t.at, &x, w, was.steps)
        },
        ColumnContent::AuxiliaryInput(w) => {
            let x = batch.token_aux_inputs_exec();
            proof {
                reveal(aux_inputs_room);
            }
            write_aux_inputs(b, &t.at, x, w, was.steps)
        },
        ColumnContent::Groups(w, _) => write_groups(b, &t.at, batch, &w),
        ColumnContent::Listed(e, cells) => write_listed(b, &t.at, e, batch, cells, was.requests),
        ColumnContent::Low(back) => write_lows(b, &t.at, batch, back, was.steps),
        ColumnContent::List(x, l) => write_list(b, &t.at, &x, &l, batch),
        ColumnContent::Whole(x, _) => write_whole(b, &t.at, batch, x),
        ColumnContent::Beside(x) => write_beside(b, &t.at, &x, batch),
        ColumnContent::Word(_) => {
            proof {
                lemma_only_same(b@, t.at);
            }
        },
    }
}

/// Each word of `c` is the same in both blocks.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
spec fn same_words(old: Seq<u8>, new: Seq<u8>, c: Column) -> bool {
    forall|k: int| 0 <= k < c.n ==> #[trigger] word_of(new, c, k) == word_of(old, c, k)
}

/// What a column says depends on its own words alone.
proof fn lemma_says_stays<R: BatchSource>(old: Seq<u8>, new: Seq<u8>, t: BlockColumn, source: &R)
    requires
        says(old, t, source) && same_words(old, new, t.at) && room_in(t, source),
    ensures
        says(new, t, source),
{
    reveal(says);
    reveal(room_in);
    reveal(empty_from);
    let (batch, n) = (source.batch(), source.batch().requests@.len() as int);
    match t.what {
        ColumnContent::Starts
        | ColumnContent::Lens
        | ColumnContent::LensBefore
        | ColumnContent::Slots(_, _)
        | ColumnContent::Picks
        | ColumnContent::Feed(_)
        | ColumnContent::AuxiliaryInput(_)
        | ColumnContent::Unit(_, _)
        | ColumnContent::Cut(_, _) => lemma_words_same(old, new, t.at),
        ColumnContent::Low(back) => lemma_lows_stay(old, new, t.at, batch, back as int, n),
        ColumnContent::List(x, l) => lemma_list_stays(old, new, t.at, x, l, batch),
        ColumnContent::Beside(_) => reveal(beside_is),
        ColumnContent::Leaf(x, picked, j) => lemma_leaf_stays(
            old,
            new,
            t.at,
            source,
            (x as int, picked, j as int),
            n,
        ),
        _ => {},
    }
}

/// A column of element `l.2` of client input `l.0` says what `leaf_is` asks.
pub(super) proof fn lemma_leaf_says<R: BatchSource>(
    b: Seq<u8>,
    t: BlockColumn,
    source: &R,
    l: (usize, bool, usize),
)
    requires
        says(b, t, source) && t.what == ColumnContent::Leaf(l.0, l.1, l.2),
    ensures
        leaf_is(b, t.at, source, (l.0 as int, l.1, l.2 as int)),
{
    reveal(says);
}

/// Words of `c` that are `v` from word `end` on are its empty words there.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_ends_by_words(b: Seq<u8>, c: Column, end: int, v: int)
    requires
        forall|k: int| end <= k < c.n ==> #[trigger] words_of(b, c)[k] == v,
    ensures
        empty_from(b, c, end, v),
{
    reveal(empty_from);
    lemma_words_of(b, c);
    assert forall|k: int| end <= k < c.n && 0 <= k implies #[trigger] word_of(b, c, k) == v by {
        assert(words_of(b, c)[k] == word_of(b, c, k));
    }
}

/// A column that says what the batch says ends where the batch ends.
proof fn lemma_says_ends<R: BatchSource>(b: Seq<u8>, t: BlockColumn, source: &R)
    requires
        says(b, t, source) && room_in(t, source),
    ensures
        column_ends_at(b, t, used_by(source)),
{
    reveal(says);
    reveal(room_in);
    reveal(column_ends_at);
    let (batch, n) = (source.batch(), source.batch().requests@.len() as int);
    lemma_starts_rise(batch, 0, n);
    lemma_emitting(batch, 0, n);
    match t.what {
        ColumnContent::Feed(w) => {
            reveal(feed_room);
            reveal(feed_words_are);
            lemma_words_of(b, t.at);
            let (ws, x) = (words_of(b, t.at), source.fed()->0);
            assert forall|k: int| tokens_before(batch, n) <= k < t.at.n implies #[trigger] ws[k]
                == 0 by {
                assert(feed_token_is(ws[k], feeding_step_of(x.ups, k), x.prev, w));
            }
            lemma_ends_by_words(b, t.at, tokens_before(batch, n), 0);
        },
        ColumnContent::AuxiliaryInput(_) => {
            reveal(aux_inputs_room);
            reveal(column_says);
            lemma_ends_by_words(b, t.at, tokens_before(batch, n), 0);
        },
        ColumnContent::Lens => {
            reveal(lens_say);
            lemma_ends_by_words(b, t.at, n, 0);
        },
        ColumnContent::LensBefore => {
            reveal(lens_before_say);
            lemma_ends_by_words(b, t.at, n, 0);
        },
        ColumnContent::Slots(_, _) => {
            reveal(slot_words_say);
            lemma_ends_by_words(b, t.at, tokens_before(batch, n), -1);
        },
        ColumnContent::Groups(_, _) => {
            reveal(empty_from);
        },
        ColumnContent::Picks => {
            reveal(picks_match);
            reveal(picks_rest);
            lemma_words_of(b, t.at);
            lemma_ends_by_words(b, t.at, output_count_before(batch, n), 0);
        },
        ColumnContent::Starts => {
            reveal(starts_say);
            batch.lemma_batch();
            lemma_ends_by_words(b, t.at, n, tokens_before(batch, n));
        },
        ColumnContent::Firsts(_)
        | ColumnContent::Read(_, _)
        | ColumnContent::Listed(_, _)
        | ColumnContent::Cut(_, _) => {
            reveal(empty_from);
        },
        ColumnContent::Unit(_, x) => {
            reveal(units_listed);
            lemma_ends_by_words(b, t.at, n * x.keeps, 0);
        },
        ColumnContent::Part(g, x, j) => {
            reveal(empty_from);
            assert forall|k: int| n <= k < t.at.n implies #[trigger] word_of(b, t.at, k) == 0 by {
                lemma_part_unit(source.said(g as int).writes, n, x.keeps as int, k, j as int);
            }
        },
        ColumnContent::List(_, _) => {
            reveal(empty_from);
            reveal(list_room);
        },
        ColumnContent::Whole(_, _) => {
            reveal(empty_from);
            reveal(whole_room);
        },
        ColumnContent::Beside(_) => {
            reveal(empty_from);
            reveal(beside_room);
        },
        _ => {},
    }
}

/// The column whose words are written later, `late.0`, ends after `late.1` words; a number past the
/// last column names none.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which the writer fills; the end of one column, by a name
pub open(super) spec fn late_ends(b: Seq<u8>, ts: Seq<BlockColumn>, late: (int, int)) -> bool {
    0 <= late.0 < ts.len() ==> column_ends_at(b, ts[late.0], (0, late.1, 0))
}

/// The two halves of a block while it is written: the columns before `k` say what the batch says,
/// and the others end where the last record left them. Column `late.0` stays as it was.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
spec fn half_way<R: BatchSource>(
    b: Seq<u8>,
    ts: Seq<BlockColumn>,
    batch: &R,
    was: (int, int, int),
    k: int,
    late: (int, int),
) -> bool {
    &&& forall|i: int| 0 <= i < k && i != late.0 ==> says(b, #[trigger] ts[i], batch)
    &&& forall|i: int| k <= i < ts.len() && i != late.0 ==> column_ends_at(b, #[trigger] ts[i], was)
    &&& late_ends(b, ts, late)
}

/// Writing one column leaves every other one as it is.
pub(super) proof fn lemma_others_stay<R: BatchSource>(
    old: Seq<u8>,
    new: Seq<u8>,
    ts: Seq<BlockColumn>,
    batch: &R,
    k: int,
    i: int,
)
    requires
        laid_out(columns(ts), old.len() as int) && only(old, new, ts[k].at) && 0 <= k < ts.len()
            && 0 <= i < ts.len() && i != k,
    ensures
        says(old, ts[i], batch) && room_in(ts[i], batch) ==> says(new, ts[i], batch),
        forall|was: (int, int, int)| #[trigger]
            column_ends_at(old, ts[i], was) ==> column_ends_at(new, ts[i], was),
{
    reveal(laid_out);
    let (c, d) = (columns(ts)[k], columns(ts)[i]);
    assert(apart(c, d) && d.wf(old.len() as int));
    assert forall|x: int| 0 <= x < d.n implies #[trigger] word_of(new, d, x) == word_of(
        old,
        d,
        x,
    ) by {
        lemma_column_stays(old, new, c, d, x);
    }
    if says(old, ts[i], batch) && room_in(ts[i], batch) {
        lemma_says_stays(old, new, ts[i], batch);
    }
    assert forall|was: (int, int, int)| #[trigger]
        column_ends_at(old, ts[i], was) implies column_ends_at(new, ts[i], was) by {
        reveal(column_ends_at);
        let (end, empty) = column_end(ts[i].what, was);
        lemma_empty_stays(old, new, c, d, end, empty);
    }
}

/// One column more.
proof fn lemma_half_next<R: BatchSource>(
    old: Seq<u8>,
    new: Seq<u8>,
    ts: Seq<BlockColumn>,
    batch: &R,
    was: (int, int, int),
    at: (int, (int, int)),
)
    requires
        half_way(old, ts, batch, was, at.0, at.1) && 0 <= at.0 < ts.len() && at.0 != at.1.0,
        laid_out(columns(ts), old.len() as int) && only(old, new, ts[at.0].at),
        says(new, ts[at.0], batch),
        forall|i: int| 0 <= i < ts.len() && i != at.1.0 ==> room_in(#[trigger] ts[i], batch),
    ensures
        half_way(new, ts, batch, was, at.0 + 1, at.1),
{
    let (k, late) = at;
    assert forall|i: int| 0 <= i < k + 1 && i != late.0 implies says(
        new,
        #[trigger] ts[i],
        batch,
    ) by {
        if i < k {
            lemma_others_stay(old, new, ts, batch, k, i);
        }
    }
    assert forall|i: int| k + 1 <= i < ts.len() && i != late.0 implies column_ends_at(
        new,
        #[trigger] ts[i],
        was,
    ) by {
        lemma_others_stay(old, new, ts, batch, k, i);
    }
    if 0 <= late.0 < ts.len() {
        lemma_others_stay(old, new, ts, batch, k, late.0);
    }
}

/// How many batched requests, steps and outputs the record has.
fn count<R: BatchSource>(source: &R) -> (u: Used)
    requires
        source.wf(),
        tokens_before(source.batch(), source.batch().requests@.len() as int) <= i32::MAX,
        forall|s: int|
            0 <= s < source.batch().requests@.len()
                ==> #[trigger] source.batch().requests@[s].outputs_inside(),
    ensures
        used_by(source) == (u.requests as int, u.steps as int, u.outputs as int),
{
    let n = source.request_count();
    let ghost batch = source.batch();
    let mut u = Used { requests: n, steps: 0, outputs: 0 };
    let mut s: usize = 0;
    proof {
        lemma_starts_rise(batch, 0, n as int);
    }
    while s < n
        invariant
            source.wf() && batch == source.batch() && n == batch.requests@.len() && s <= n
                && u.requests == n,
            u.steps == tokens_before(batch, s as int) && u.outputs == output_count_before(
                batch,
                s as int,
            ) && u.outputs <= u.steps,
            tokens_before(batch, n as int) <= i32::MAX,
            forall|s: int| 0 <= s < n ==> #[trigger] batch.requests@[s].outputs_inside(),
        decreases n - s,
    {
        proof {
            lemma_next_tokens(batch, s as int);
            lemma_starts_rise(batch, 0, s as int);
            lemma_starts_rise(batch, s + 1, n as int);
            assert(batch.requests@[s as int].outputs_inside());
        }
        u.steps += source.steps(s).1;
        u.outputs += source.outputs(s).1;
        s += 1;
    }
    u
}

/// **Writes the block of one record** over the last one's: each table says what the batch says,
/// including its empty words. Column `late` stays as it was, with `words` words, since its words
/// are written elsewhere (`write_late`). A number past the last column names none.
pub(super) fn write_block<R: BatchSource>(
    b: &mut [u8],
    ts: &[BlockColumn],
    batch: &R,
    was: &Used,
    late: usize,
    Ghost(words): Ghost<int>,
) -> (now: Used)
    requires
        batch.wf() && laid_out(columns(ts@), old(b)@.len() as int),
        tokens_before(batch.batch(), batch.batch().requests@.len() as int) <= i32::MAX,
        forall|s: int|
            0 <= s < batch.batch().requests@.len()
                ==> #[trigger] batch.batch().requests@[s].outputs_inside(),
        forall|i: int|
            0 <= i < ts@.len() && i != late ==> room_in(#[trigger] ts@[i], batch) && kind_allowed(
                ts@[i],
            ),
        ends_are(
            old(b)@,
            ts@,
            (was.requests as int, was.steps as int, was.outputs as int),
            (late as int, words),
        ),
    ensures
        final(b)@.len() == old(b)@.len(),
        forall|i: int|
            0 <= i < ts@.len() && i != late ==> says(final(b)@, #[trigger] ts@[i], batch),
        used_by(batch) == (now.requests as int, now.steps as int, now.outputs as int),
        ends_are(final(b)@, ts@, used_by(batch), (late as int, words)) && only_columns(
            old(b)@,
            final(b)@,
            columns(ts@),
        ),
{
    proof {
        reveal(laid_out);
        lemma_none_written(b@, columns(ts@));
    }
    let ghost u = (was.requests as int, was.steps as int, was.outputs as int);
    let mut k: usize = 0;
    while k < ts.len()
        invariant
            k <= ts@.len() && batch.wf() && b@.len() == old(b)@.len() && laid_out(
                columns(ts@),
                b@.len() as int,
            ),
            forall|s: int|
                0 <= s < batch.batch().requests@.len()
                    ==> #[trigger] batch.batch().requests@[s].outputs_inside(),
            forall|i: int|
                0 <= i < ts@.len() && i != late ==> room_in(#[trigger] ts@[i], batch)
                    && kind_allowed(ts@[i]),
            u == (was.requests as int, was.steps as int, was.outputs as int) && half_way(
                b@,
                ts@,
                batch,
                u,
                k as int,
                (late as int, words),
            ) && only_columns(old(b)@, b@, columns(ts@)),
        decreases ts@.len() - k,
    {
        if k != late {
            let ghost mid = b@;
            proof {
                reveal(laid_out);
                assert(columns(ts@)[k as int].wf(b@.len() as int));
                assert(room_in(ts@[k as int], batch) && kind_allowed(ts@[k as int])
                    && column_ends_at(b@, ts@[k as int], u));
            }
            write_table(b, &ts[k], batch, was);
            proof {
                lemma_half_next(mid, b@, ts@, batch, u, (k as int, (late as int, words)));
                lemma_one_written(old(b)@, mid, b@, columns(ts@), k as int);
            }
        }
        k += 1;
    }
    proof {
        assert forall|i: int| 0 <= i < ts@.len() && i != late implies #[trigger] column_ends_at(
            b@,
            ts@[i],
            used_by(batch),
        ) by {
            lemma_says_ends(b@, ts@[i], batch);
        }
    }
    count(batch)
}

/// **Writes the words of the late column** over the `was` words that the last record with such
/// words left there. The column then says element 0 of the input that `rows` has at place 0,
/// including its empty words, and the other columns stay as they are. `now`: how many steps the
/// batch has. `u`: where the other columns end.
pub(super) fn write_late<R: BatchSource>(
    b: &mut [u8],
    ts: &[BlockColumn],
    late: usize,
    batch: &R,
    was: usize,
    now: usize,
    Ghost(u): Ghost<(int, int, int)>,
)
    requires
        batch.wf() && laid_out(columns(ts@), old(b)@.len() as int) && late < ts@.len() && ends_are(
            old(b)@,
            ts@,
            u,
            (late as int, was as int),
        ),
        room_in(
            BlockColumn { at: ts@[late as int].at, what: ColumnContent::Leaf(0, false, 0) },
            batch,
        ) && used_by(batch).1 == now,
        forall|s: int|
            0 <= s < batch.batch().requests@.len()
                ==> #[trigger] batch.batch().requests@[s].outputs_inside(),
        ts@[late as int].what matches ColumnContent::Leaf(_, false, 0),
    ensures
        final(b)@.len() == old(b)@.len() && only(old(b)@, final(b)@, ts@[late as int].at),
        says(
            final(b)@,
            BlockColumn { at: ts@[late as int].at, what: ColumnContent::Leaf(0, false, 0) },
            batch,
        ),
        ends_are(final(b)@, ts@, u, (late as int, now as int)),
{
    let t = BlockColumn { at: ts[late].at, what: ColumnContent::Leaf(0, false, 0) };
    let ghost old = b@;
    proof {
        reveal(laid_out);
        assert(columns(ts@)[late as int].wf(b@.len() as int));
        assert(column_ends_at(b@, t, (0, was as int, 0))) by {
            reveal(column_ends_at);
            assert(column_ends_at(b@, ts@[late as int], (0, was as int, 0)));
        }
    }
    write_table(b, &t, batch, &Used { requests: 0, steps: was, outputs: 0 });
    proof {
        lemma_says_ends(b@, t, batch);
        assert(column_ends_at(b@, ts@[late as int], (0, now as int, 0))) by {
            reveal(column_ends_at);
        }
        assert forall|i: int| 0 <= i < ts@.len() && i != late implies #[trigger] column_ends_at(
            b@,
            ts@[i],
            u,
        ) by {
            lemma_others_stay(old, b@, ts@, batch, late as int, i);
            assert(column_ends_at(old, ts@[i], u));
        }
    }
}

// ---------------------------------------------------------------- Rows that differ in one input
/// `a` says the same of its input `x.0` as `b` says of its input `x.1`.
#[verifier::opaque]
pub open spec fn input_alike<R: BatchSource, S: BatchSource>(a: &R, b: &S, x: (int, int)) -> bool {
    &&& a.batch() == b.batch() && a.leaf_elems(x.0) == b.leaf_elems(x.1)
    &&& forall|p: bool| #[trigger] a.has_input(x.0, p) == b.has_input(x.1, p)
    &&& forall|k: WordKindData| #[trigger] a.leaf_fits(x.0, k) == b.leaf_fits(x.1, k)
    &&& forall|s: int, i: int, j: int| #[trigger] a.leaf_at(x.0, s, i, j) == b.leaf_at(x.1, s, i, j)
}

/// The two say the same of the batch, the pages, the units, the feed and the values that batch
/// tokens read, and of every input but `late`.
#[verifier::opaque]
pub open spec fn batches_alike<R: BatchSource, S: BatchSource>(a: &R, b: &S, late: int) -> bool {
    &&& a.batch() == b.batch() && a.stores() == b.stores() && a.unit_stores() == b.unit_stores()
        && a.fed() == b.fed() && a.token_aux_inputs() == b.token_aux_inputs()
    &&& forall|e: int| #[trigger] a.pages(e) == b.pages(e)
    &&& forall|g: int| #[trigger] a.said(g) == b.said(g)
    &&& forall|x: int| x != late ==> #[trigger] input_alike(a, b, (x, x))
}

/// If two inputs are alike, a column that says the one also says the other.
pub(super) proof fn lemma_input_says<R: BatchSource, S: BatchSource>(
    b: Seq<u8>,
    c: Column,
    sources: (&R, &S),
    x: (usize, usize),
    of: (bool, usize),
)
    requires
        input_alike(sources.0, sources.1, (x.0 as int, x.1 as int)),
    ensures
        says(b, BlockColumn { at: c, what: ColumnContent::Leaf(x.0, of.0, of.1) }, sources.0)
            ==> says(
            b,
            BlockColumn { at: c, what: ColumnContent::Leaf(x.1, of.0, of.1) },
            sources.1,
        ),
        room_in(BlockColumn { at: c, what: ColumnContent::Leaf(x.0, of.0, of.1) }, sources.0)
            ==> room_in(
            BlockColumn { at: c, what: ColumnContent::Leaf(x.1, of.0, of.1) },
            sources.1,
        ),
{
    reveal(input_alike);
    reveal(says);
    reveal(room_in);
    reveal(request_input_written);
    let (l, m) = ((x.0 as int, of.0, of.1 as int), (x.1 as int, of.0, of.1 as int));
    if says(b, BlockColumn { at: c, what: ColumnContent::Leaf(x.0, of.0, of.1) }, sources.0) {
        assert forall|s: int|
            0 <= s < sources.1.batch().requests@.len() implies #[trigger] request_input_written(
            b,
            c,
            sources.1,
            m,
            s,
        ) by {
            assert(request_input_written(b, c, sources.0, l, s));
        }
    }
}

/// A column that is not of input `late` says the same of both.
pub(super) proof fn lemma_says_alike<R: BatchSource, S: BatchSource>(
    b: Seq<u8>,
    t: BlockColumn,
    x: &R,
    y: &S,
    late: int,
)
    requires
        batches_alike(x, y, late) && !(t.what matches ColumnContent::Leaf(i, _, _) && i == late)
            && !(t.what matches ColumnContent::Whole(i, _) && i == late),
    ensures
        says(b, t, x) ==> says(b, t, y),
        room_in(t, x) ==> room_in(t, y),
{
    reveal(batches_alike);
    if let ColumnContent::Leaf(i, p, j) = t.what {
        assert(input_alike(x, y, (i as int, i as int)));
        lemma_input_says(b, t.at, (x, y), (i, i), (p, j));
        assert(t == (BlockColumn { at: t.at, what: ColumnContent::Leaf(i, p, j) }));
    } else if let ColumnContent::Whole(i, _) = t.what {
        assert(input_alike(x, y, (i as int, i as int)));
        lemma_whole_alike(b, t.at, x, y, i as int);
        reveal(says);
        reveal(room_in);
    } else {
        reveal(says);
        reveal(room_in);
        match t.what {
            ColumnContent::Firsts(e) => assert(x.pages(e as int) == y.pages(e as int)),
            ColumnContent::Slots(e, _) => assert(x.pages(e as int) == y.pages(e as int)),
            ColumnContent::Listed(e, _) => assert(x.pages(e as int) == y.pages(e as int)),
            ColumnContent::Read(g, _) => assert(x.said(g as int) == y.said(g as int)),
            ColumnContent::Unit(g, _) => assert(x.said(g as int) == y.said(g as int)),
            ColumnContent::Part(g, _, _) => assert(x.said(g as int) == y.said(g as int)),
            ColumnContent::Cut(g, _) => assert(x.said(g as int) == y.said(g as int)),
            ColumnContent::Beside(l) => {
                assert(x.said(l.store as int) == y.said(l.store as int));
                reveal(beside_is);
                reveal(beside_room);
            },
            _ => {},
        }
    }
}

// ---------------------------------------------------------------- Which columns may be of bytes
/// The column has words of 32 bits at least, or is one of a client input. A request's number, a
/// length or a cell does not fit a byte. For an input it is shown that each number fits a word of
/// the column (`leaf_fits`).
// verus-lint: allow(no-new-open-spec): three cases of a column, which its writer unfolds
pub open spec fn kind_allowed(t: BlockColumn) -> bool {
    t.what is Leaf || t.what is Whole || !(t.at.kind is U8)
}

/// `kind_allowed`, decided.
pub(super) fn check_kind_allowed(t: &BlockColumn) -> (r: bool)
    ensures
        r == kind_allowed(*t),
{
    matches!(t.what, ColumnContent::Leaf(_, _, _) | ColumnContent::Whole(_, _))
        || !matches!(t.at.kind, WordKindData::U8)
}

} // verus!
