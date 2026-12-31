//! **The lists of blocks in a record's inbox block**, for the kernels that take each run of batch
//! tokens in blocks of a fixed size: how a plan cuts its runs ([`RunList`]), and where the words of
//! each table lie ([`RunTable`]). The sizes and the places are the plan's own, read off its facts
//! at verified startup (`record_reads::find_runs`), so this file names no kernel.
//! `kept_block::lists` writes the words, and `written::list_laws` shows that the plan's facts
//! follow from them.
//!
//! A run is the batch tokens of one batched request, by the counts that the starts are written
//! from. A request number after the live ones has no block, and neither has a run without a batch
//! token: the next run's blocks then begin where its own would.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// One way in which a plan cuts its runs into blocks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RunList {
    /// The number of runs in the class.
    pub runs: u32,
    /// The most batch tokens in a block.
    pub block: u64,
    /// The most blocks that its tables have a place for.
    pub places: u32,
}

/// What the words of one table say.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ListWord {
    /// Where each run's blocks begin in the list and, after the last run, how many blocks there
    /// are.
    Begins,
    /// The run of each block.
    Run,
    /// The number of each block within its run.
    Block,
}

/// One table: word `k` of `n` lies at byte `at + k * step` of the block.
#[derive(Clone, Copy)]
pub struct RunTable {
    /// Its list, by position.
    pub list: usize,
    /// What it holds.
    pub word: ListWord,
    /// Its first byte in the block.
    pub at: usize,
    /// The bytes from a word to the next, no fewer than a word has.
    pub step: usize,
    /// The kind of its words.
    pub kind: WordKindData,
    /// How many words it has.
    pub n: u32,
    /// What a place after the last block holds.
    pub past: i64,
    /// If set, the place where the blocks of this run begin is added to `past`.
    pub plus: Option<u32>,
}

/// **The lists of blocks that a plan's kernels read**, and where their tables lie.
pub struct RunsWritePlan {
    /// The lists.
    pub lists: Vec<RunList>,
    /// Their tables. No two share a byte.
    pub tables: Vec<RunTable>,
}

/// Byte `b` of the block is one of table `t`'s words.
// verus-lint: allow(no-new-open-spec): verified startup counts these bytes as filled, by the same rule
pub(super) open spec fn table_word(t: RunTable, b: int) -> bool {
    t.step > 0 && t.at <= b && (b - t.at) / (t.step as int) < t.n && (b - t.at) % (t.step as int)
        < word_width(t.kind.den())
}

/// One of the first `n` tables has byte `b`.
// verus-lint: allow(no-new-open-spec): verified startup counts these bytes as filled, by the same rule
#[verifier::opaque]
pub(super) open spec fn tables_have(ts: Seq<RunTable>, n: int, b: int) -> bool {
    exists|j: int| 0 <= j < n && table_word(#[trigger] ts[j], b)
}

} // verus!
