//! **The block table on the device is the engine's.** The kernels follow the table's words, row by
//! row, to a request's pages. A step sends a few runs of whole rows, one record for each run, and
//! the device keeps the rest from record to record.
//!
//! An update ([`TableUpdate`]) says what it sends (`update_of`): runs of new words, and the old
//! words everywhere else. A deployment has a copy on each GPU, and each record writes all of them.
//! That a GPU's copy holds the last update's words is proved of the running session, from the logs:
//! the runs arrive as patches of a channel (`records_upload::lemma_runs_content` in the session
//! crate).
#[cfg(verus_keep_ghost)]
use {super::page_words::buffer_word, coral_spec::execution::memory::decode_word};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use super::table_runs::RUNS_MOST;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;

verus! {

/// Buffer `b` holds the table's words `words`, an `i32` each.
#[verifier::opaque]
pub open spec fn buffer_holds_words(m: Mem, args: Args, b: BufferIx, words: Seq<u32>) -> bool {
    forall|i: int|
        0 <= i < words.len() ==> #[trigger] buffer_word(m, args, b, WordKindData::I32, i) == Some(
            words[i] as int,
        )
}

/// Word `i` of the table.
// verus-lint: allow(no-new-open-spec): the table `page_words` calls `want`
pub open spec fn copy_word(words: Seq<u32>) -> spec_fn(int) -> int {
    |i: int| words[i] as int
}

/// One run of the table's rows, as a record of an update sends it. The engine writes it from the
/// table's words, and nothing changes it afterwards.
pub struct TableRun {
    table: usize,
    row: usize,
    rows: usize,
    bytes: Vec<u8>,
}

impl TableRun {
    /// The table that it belongs to, by its number among the session's.
    pub closed spec fn spec_table(self) -> int {
        self.table as int
    }

    /// The first row.
    pub closed spec fn spec_first_row(self) -> int {
        self.row as int
    }

    /// How many rows.
    pub closed spec fn spec_row_count(self) -> int {
        self.rows as int
    }

    /// Their words' bytes.
    pub closed spec fn spec_bytes(self) -> Seq<u8> {
        self.bytes@
    }

    /// The rows `row .. row + rows` of table `table`, whose words are `bytes`.
    pub(super) fn new(table: usize, row: usize, rows: usize, bytes: Vec<u8>) -> (r: TableRun)
        ensures
            r.spec_table() == table && r.spec_first_row() == row && r.spec_row_count() == rows
                && r.spec_bytes() == bytes@,
    {
        TableRun { table, row, rows, bytes }
    }

    /// The table that it belongs to.
    pub fn table(&self) -> (r: usize)
        ensures
            r == self.spec_table(),
    {
        self.table
    }

    /// The first row.
    pub fn row(&self) -> (r: usize)
        ensures
            r == self.spec_first_row(),
    {
        self.row
    }

    /// How many rows.
    pub fn rows(&self) -> (r: usize)
        ensures
            r == self.spec_row_count(),
    {
        self.rows
    }

    /// Their words, an `i32` each.
    // verus-lint: allow(bytes): the run is host bytes, as an upload takes them
    pub fn bytes(&self) -> (r: &[u8])
        ensures
            r@ == self.spec_bytes(),
    {
        self.bytes.as_slice()
    }
}

/// `bytes` are the words `first .. first + count` of `words`, one little-endian `i32` each.
#[verifier::opaque]
pub open spec fn holds_words(bytes: Seq<u8>, first: int, count: int, words: Seq<u32>) -> bool {
    &&& bytes.len() == 4 * count && 0 <= first && first + count <= words.len()
    &&& forall|k: int|
        0 <= k < count ==> decode_word(
            WordKindData::I32.den(),
            #[trigger] bytes.subrange(4 * k, 4 * k + 4),
        ) == words[first + k]
}

/// Every run belongs to table `t`.
#[verifier::opaque]
pub open spec fn of_table(ws: Seq<TableRun>, t: int) -> bool {
    forall|x: int| 0 <= x < ws.len() ==> (#[trigger] ws[x]).spec_table() == t
}

/// The run `w` sends the words that `words` has at its rows, of `width` words each.
// verus-lint: allow(no-new-open-spec): the opaque sentence at the run's fields
pub open spec fn run_right(w: TableRun, width: int, words: Seq<u32>) -> bool {
    holds_words(w.spec_bytes(), width * w.spec_first_row(), width * w.spec_row_count(), words)
}

/// The run has word `i`.
// verus-lint: allow(no-new-open-spec): one range
pub open spec fn in_run(w: TableRun, width: int, i: int) -> bool {
    width * w.spec_first_row() <= i < width * w.spec_first_row() + width * w.spec_row_count()
}

/// One of the first `k` runs has word `i`.
#[verifier::opaque]
pub open spec fn in_runs(ws: Seq<TableRun>, width: int, k: int, i: int) -> bool {
    exists|x: int| 0 <= x < k && x < ws.len() && in_run(#[trigger] ws[x], width, i)
}

/// An update of the copies on the devices, as it is sent.
pub ghost struct TableUpdate {
    /// The words that the last update left.
    pub before: Seq<u32>,
    /// The words that this one leaves.
    pub after: Seq<u32>,
    /// The words of a row.
    pub width: int,
    /// The devices hold `before`; otherwise nothing is known of what they hold.
    pub held: bool,
    /// The runs, one a record, in the order they go out.
    pub sent: Seq<TableRun>,
}

/// **The update sends what changed.** The runs are few and in order, and no two of them meet. Each
/// has the new words of its rows. A word in no run is the same as before, on devices that hold the
/// words from before. To devices that do not hold them it sends the whole table, in one run.
#[verifier::opaque]
pub open spec fn update_of(u: TableUpdate) -> bool {
    &&& u.after.len() == u.before.len() && u.sent.len() <= RUNS_MOST
    &&& forall|x: int| 0 <= x < u.sent.len() ==> run_right(#[trigger] u.sent[x], u.width, u.after)
    &&& forall|x: int, y: int|
        0 <= x < y < u.sent.len() ==> (#[trigger] u.sent[x]).spec_first_row()
            + u.sent[x].spec_row_count() <= (#[trigger] u.sent[y]).spec_first_row()
    &&& forall|i: int|
        0 <= i < u.after.len() && !#[trigger] in_runs(u.sent, u.width, u.sent.len() as int, i)
            ==> u.held && u.after[i] == u.before[i]
    &&& !u.held ==> u.sent.len() == 1
}

} // verus!
