//! **The block table on the device is the engine's.** The kernels follow the table's words, row by
//! row, to a request's pages. A step sends a few runs of whole rows, one record for each run, and
//! the device keeps the rest from record to record.
//!
//! `copied_words_below` is what a device holds after the first `k` records of an update
//! ([`TableUpdate`]). It begins as the words before the update (`lemma_update_begins`), whatever
//! leaves the table alone keeps it (`lemma_copied_words_unchanged`), and after the last record it
//! is the words after the update (`lemma_update_done`). A deployment has a copy on each GPU, and
//! each record writes all of them. That each record's upload advances the copy by one run is proved
//! of the running session, from the logs: `execution_state/needs_proof/table_held.rs` in the
//! session crate follows the copy on each GPU over the whole run (`lemma_table_held`).
#[cfg(verus_keep_ghost)]
use {super::page_words::buffer_word, coral_spec::execution::memory::decode_word};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use super::table_runs::RUNS_MOST;
use coral_plan_ir::ids::BufferIx;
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

/// Word `i` of the copy after the first `k` records: the new one if one of them sent it, else the
/// old one, if the device held it.
// verus-lint: allow(no-new-open-spec): a choice between two words
pub open spec fn copied_word_below(u: TableUpdate, k: int, i: int) -> Option<int> {
    if in_runs(u.sent, u.width, k, i) {
        Some(u.after[i] as int)
    } else if u.held {
        Some(u.before[i] as int)
    } else {
        None
    }
}

/// **What buffer `b` holds after the first `k` records of an update.**
#[verifier::opaque]
pub open spec fn copied_words_below(
    m: Mem,
    args: Args,
    b: BufferIx,
    u: TableUpdate,
    k: int,
) -> bool {
    forall|i: int|
        0 <= i < u.after.len() && copied_word_below(u, k, i) is Some ==> #[trigger] buffer_word(
            m,
            args,
            b,
            WordKindData::I32,
            i,
        ) == copied_word_below(u, k, i)
}

/// Before the first record, the device holds the old words, or nothing is known of what it holds.
pub proof fn lemma_update_begins(m: Mem, args: Args, b: BufferIx, u: TableUpdate)
    requires
        update_of(u),
        u.held ==> buffer_holds_words(m, args, b, u.before),
    ensures
        copied_words_below(m, args, b, u, 0),
{
    reveal(copied_words_below);
    reveal(in_runs);
    reveal(update_of);
    reveal(buffer_holds_words);
}

/// **After the last record the device holds the new words.**
pub proof fn lemma_update_done(m: Mem, args: Args, b: BufferIx, u: TableUpdate)
    requires
        update_of(u),
        copied_words_below(m, args, b, u, u.sent.len() as int),
    ensures
        buffer_holds_words(m, args, b, u.after),
{
    reveal(update_of);
    reveal(copied_words_below);
    reveal(buffer_holds_words);
    assert forall|i: int| 0 <= i < u.after.len() implies #[trigger] buffer_word(
        m,
        args,
        b,
        WordKindData::I32,
        i,
    ) == Some(u.after[i] as int) by {
        assert(copied_word_below(u, u.sent.len() as int, i) == Some(u.after[i] as int));
    }
}

// ---------------------------------------------------------------- The copies on the GPUs
/// Where one GPU has its copy, in the memory of one moment.
pub ghost struct GpuTable {
    /// The GPU's memory.
    pub mem: Mem,
    /// The arguments of a record that names the table.
    pub args: Args,
    /// The table's buffer there.
    pub buf: BufferIx,
}

/// The first `n` words of the table read the same at `x` and at `y`.
#[verifier::opaque]
pub open spec fn table_words_unchanged(x: GpuTable, y: GpuTable, n: int) -> bool {
    forall|i: int|
        0 <= i < n ==> #[trigger] buffer_word(y.mem, y.args, y.buf, WordKindData::I32, i)
            == buffer_word(x.mem, x.args, x.buf, WordKindData::I32, i)
}

/// A table that reads the same keeps what it held of an update.
pub proof fn lemma_copied_words_unchanged(x: GpuTable, y: GpuTable, u: TableUpdate, k: int)
    requires
        table_words_unchanged(x, y, u.after.len() as int),
        copied_words_below(x.mem, x.args, x.buf, u, k),
    ensures
        copied_words_below(y.mem, y.args, y.buf, u, k),
{
    reveal(table_words_unchanged);
    reveal(copied_words_below);
}

/// **A table that reads the same keeps the words that it holds.**
pub proof fn lemma_table_rests(x: GpuTable, y: GpuTable, words: Seq<u32>)
    requires
        table_words_unchanged(x, y, words.len() as int),
        buffer_holds_words(x.mem, x.args, x.buf, words),
    ensures
        buffer_holds_words(y.mem, y.args, y.buf, words),
{
    reveal(table_words_unchanged);
    reveal(buffer_holds_words);
}

} // verus!
