//! **A plugin's own table in a step's block** ([`BlockTable`]): columns with one word for each
//! batch token. The plugin says what one word is, and the engine writes it. The plugin never sees
//! the block.
//!
//! **A word hangs on its own request alone.** A word of a batch token is a function of the steps of
//! that token's request ([`OwnSteps`]) and of the token's place among those that its request runs
//! now. It is not told the row, how many others run, or a sum over them. Where no token runs, the
//! word is the same at every step. So a table says nothing of another request, and nothing of an
//! older step (`table_written`, `lemma_word_hangs_on_its_own_request`).
//!
//! The plugin declares no meaning that the engine must believe. What its words mean to its kernel
//! is in that kernel's contract, as facts about the words. The engine judges each such fact on the
//! finished block before it goes out, and refuses a step where one does not hold.
//!
//! **No place may be found by such a word.** A fact can say "this word is at most 64". It cannot
//! say "this word is a page of request r", since who owns a page is not in the words. So verified
//! startup refuses a plan in which a contract finds a place by a word of a plugin's table, or by
//! anything that a launch made which reads the table (`plugin_words`).
pub use coral_plan_input_tables::column::Column;
#[cfg(verus_keep_ghost)]
pub use coral_plan_input_tables::word::fits;
pub use crate::table_writer::CopiedPart;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::word_of;
use coral_plan_ir::data::EventData;
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;

verus! {

/// **What a word may hang on**, beside the token's place: the steps of the one request that the
/// token belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OwnSteps {
    /// The request's steps before this record.
    pub before: usize,
    /// The steps of it that this record runs. How many that are can hang on how much fits beside
    /// others, as the length of every request in a step does.
    pub count: usize,
}

/// **What verified startup hands a plugin's table of a plan.** No request exists yet.
#[derive(Clone, Copy)]
pub struct TablePlan<'a> {
    /// The bytes of the block.
    pub len: usize,
    /// Each part of the block, in order: its buffer, its first byte and the byte after its last.
    pub parts: &'a [(BufferIx, usize, usize)],
    /// Where the uploads leave the parts, for the kernels.
    pub copies: &'a [CopiedPart],
    /// The plan's events with launches.
    pub events: &'a [&'a EventData],
}

/// **A plugin's table of a plan.** Verified startup finds it for the plan ([`BlockTable::find`])
/// and keeps it. At each step the engine asks it for each word and writes them all.
///
/// Word `t` of a column belongs to batch token `t` of the record: first the tokens of the first
/// batched request, then those of the next. A kernel whose items are requests reads the word of the
/// request's first token.
pub trait BlockTable: Sized {
    /// Its columns.
    spec fn columns(&self) -> Seq<Column>;

    /// The word of column `k` for token `j` of those that a request with the steps `own` runs now.
    spec fn token_word(&self, k: int, own: OwnSteps, j: int) -> int;

    /// The word of column `k` where no token runs.
    spec fn empty_word(&self, k: int) -> int;

    /// **Finds its table**, once, at verified startup. `Ok(None)`: the plan has none of its
    /// kernels. `Err`: it has, and something does not fit, in words.
    fn find(p: &TablePlan<'_>) -> (r: Result<Option<Self>, &'static str>)
        ensures
            r matches Ok(Some(t)) ==> forall|k: int|
                0 <= k < t.columns().len() ==> (#[trigger] t.columns()[k]).wf(p.len as int),
    ;

    /// The columns, for the engine.
    fn list_columns(&self) -> (cs: Vec<Column>)
        ensures
            cs@ == self.columns(),
    ;

    /// `token_word`, worked out.
    fn give_token_word(&self, k: usize, own: OwnSteps, j: usize) -> (v: i64)
        requires
            k < self.columns().len() && j < own.count,
        ensures
            v == self.token_word(k as int, own, j as int) && fits(
                self.columns()[k as int].kind,
                v as int,
            ),
    ;

    /// `empty_word`, worked out.
    fn give_empty_word(&self, k: usize) -> (v: i64)
        requires
            k < self.columns().len(),
        ensures
            v == self.empty_word(k as int) && fits(self.columns()[k as int].kind, v as int),
    ;
}

/// A batch token: the steps of its request, and its place among those that the request runs now.
pub ghost struct OwnToken {
    /// Its request's steps.
    pub own: OwnSteps,
    /// Its place.
    pub place: int,
}

/// **Block `b` holds the words of `t` for the batch tokens `ts`**: every word of every column.
// verus-lint: allow(bytes): the block's bytes, which the engine fills
#[verifier::opaque]
pub open spec fn table_written<T: BlockTable>(t: T, b: Seq<u8>, ts: Seq<OwnToken>) -> bool {
    forall|k: int, x: int|
        0 <= k < t.columns().len() && 0 <= x < t.columns()[k].n ==> #[trigger] word_of(
            b,
            t.columns()[k],
            x,
        ) == if x < ts.len() {
            t.token_word(k, ts[x].own, ts[x].place)
        } else {
            t.empty_word(k)
        }
}

/// **A word hangs on its own request alone.** Of two blocks that go out, for any two batches: a
/// token with the same place of a request with the same steps has the same words. Nothing is asked
/// of the other requests, of the token's row, or of what either block held before.
// verus-lint: allow(bytes): the block's bytes, which the engine fills
pub proof fn lemma_word_hangs_on_its_own_request<T: BlockTable>(
    t: T,
    (a, xs): (Seq<u8>, Seq<OwnToken>),
    (b, ys): (Seq<u8>, Seq<OwnToken>),
    k: int,
    x: int,
    y: int,
)
    requires
        table_written(t, a, xs) && table_written(t, b, ys),
        0 <= k < t.columns().len() && 0 <= x < t.columns()[k].n && 0 <= y < t.columns()[k].n,
        x < xs.len() && y < ys.len() && xs[x] == ys[y],
    ensures
        word_of(a, t.columns()[k], x) == word_of(b, t.columns()[k], y),
{
    reveal(table_written);
}

/// **The table of a library whose kernels have none of their own**: it finds none in any plan.
pub struct NoTable;

impl BlockTable for NoTable {
    open spec fn columns(&self) -> Seq<Column> {
        Seq::empty()
    }

    open spec fn token_word(&self, k: int, own: OwnSteps, j: int) -> int {
        0
    }

    open spec fn empty_word(&self, k: int) -> int {
        0
    }

    fn find(p: &TablePlan<'_>) -> (r: Result<Option<Self>, &'static str>) {
        Ok(None)
    }

    fn list_columns(&self) -> (cs: Vec<Column>) {
        Vec::new()
    }

    fn give_token_word(&self, k: usize, own: OwnSteps, j: usize) -> (v: i64) {
        0
    }

    fn give_empty_word(&self, k: usize) -> (v: i64) {
        0
    }
}

} // verus!
