//! **The cached positions of a pass that keeps its own keys and values, checked as a batch**
//! (`check_passes`). A pass is one run of the network that proposes tokens, in a record of a plan
//! that only proposes (`record_check/plain.rs`). Where its kernels have a cache, the plan's copies
//! state facts that the page table on the GPU decides (`FactFrom::Table`): no new position takes
//! the cell of an older one, and each slot is the cell of its token's position in the request's
//! pages.
//!
//! **The caller gives two numbers for each batched request** ([`PassPositions`]): how many cached
//! positions are there, and how many are new. It names no page: the pages are read off the engine's
//! own copy of the block table. One record may hold several passes, one after the other on the GPU,
//! each with its own tables and so its own positions. For each pass the check makes a batch from
//! the numbers and the pages, and asks two things:
//!
//! - The starts, the lengths and the slots in the block are those of this batch (`check_cells`).
//!   For a serving record this follows from how they are written.
//! - No new position lies where an older one of the batch does (`new_steps_apart_from_older`). This
//!   is checked by two numbers for each batched request: how many pages it had in the last step,
//!   and from which one on they are its own alone. The pages' owner proves the second when it lends
//!   the lists (`BatchPages::lone`), and the block table keeps it. So the pages are not compared
//!   one by one, however long a text is. Two batched requests that share pages may only read them.
//!
//! With these the facts follow in every memory whose table has the words that the pages were read
//! off (`tables_hold`), by the lemmas that a serving record uses.
//!
//! **The positions are counted from the first page that the table lists for a request.** Old pages
//! may have left it, and the kernels of a pass know nothing of them: they find a page by its place
//! in the list. A step's plan has one more word for each batched request, its first page. No plan
//! that proposes has that word, and verified startup refuses one by name. The session takes the
//! pages that had left off each number before it gets here (`ExecutionState::held_place`).
//!
//! **The position from which the kernels read** is one more number for each batched request, and it
//! is the session's own ([`PassInputs::first`]). `plain_pages/first_rows.rs` checks the block's
//! tables of these numbers against it.
//!
//! **What is not said.**
//!
//! - *What the numbers in the cache are.* This check asks only that the counts of a batched request
//!   stay within the pages that it had in the last step. That they stay within the pages that the
//!   request has is asked by the session, which refuses a position past them before the pass gets
//!   here (`ExecutionState::propose`). Counts that are too large let no kernel read a position that
//!   no pass wrote for this request: the reads begin at the session's first position, which is the
//!   end of what was there if nothing before it counts (`first_rows.rs`). In the passes after the
//!   first the counts are the caller's, and the session also has to refuse a later pass that begins
//!   after a gap.
//! - *Anything about a request that is not in this batch.* A request that the caller leaves out may
//!   share a page with one that writes there. At worst this too gives a bad proposed token. A pass
//!   may also write where another pass of the record did, as the pass for the second proposed token
//!   does over a position that the model refused. The later one runs after it, as the plan's own
//!   order says.
//! - *That the cache belongs to no serving plan.* `verify_plan` says it: a plan that only proposes
//!   writes into no allocation that an entry fact of any plan names (`proposals::keeps_apart`).
#[cfg(verus_keep_ghost)]
use super::super::apart_kv::{
    cells_apart::{lemma_kv_fact_cells, new_steps_apart_from_older, old_cell},
    kv_fact,
    slot_fact::{lemma_slot_fact_in, slot_fact, slot_given},
};
use super::super::apart_kv::KvIds;
use super::super::block_table::BlockTable;
#[cfg(verus_keep_ghost)]
use super::super::block_table::{entry_of, page_at, pages_lone, pages_there, pages_in_table_below};
#[cfg(verus_keep_ghost)]
use super::super::cell_facts::no_new_step;
#[cfg(verus_keep_ghost)]
use super::super::device_table::buffer_holds_words;
#[cfg(verus_keep_ghost)]
use super::super::fact_in;
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{cached_position_of_step, cells_at};
use super::super::record_cells::check_cells;
use super::super::StagedTable;
use super::super::record_open::kind_eq;
use super::super::record_uploads::{BlockUpload, BlockUploads, FactFrom};
#[cfg(verus_keep_ghost)]
use super::super::record_uploads::{
    of_table, stated, upload_ends, upload_known, upload_opened, uploads_opened,
};
#[cfg(verus_keep_ghost)]
use super::super::record_writer::plain::{facts_placed, ids_on, plain_plan};
use super::super::record_writer::plain::ProposingPlan;
use super::*;
use coral_plan_dataflow::first_positions::FirstTable;
use first_rows::{check_ends, check_first};
#[cfg(verus_keep_ghost)]
use first_rows::{ends_hold, first_counts, first_hold, pass_ends, upload_ends_hold};
use crate::batch::{BatchEntry, OutputSteps};
use coral_plan_ir::data::AssertData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::ContractData;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ParamId;
use vstd::slice::slice_subrange;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_is_ordered, lemma_div_pos_is_pos, lemma_fundamental_div_mod,
        lemma_fundamental_div_mod_converse, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add,
    },
};

pub mod first_rows;
mod rows_example;

pub use fault::PassFault;

/// Why the positions of a pass are refused, in a module of its own: Verus generates accessors for
/// its data variants, which carry no documentation.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::super::super::record_cells::CellCause;
    use vstd::prelude::*;

    verus! {

/// Why the positions of a pass do not fit its block or the block table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PassFault {
    /// The plan's copies state facts of the page table for this pass, and the caller gave no
    /// positions for it.
    None,
    /// The record's parameters do not count the batched requests, or there are more of them
    /// than the block table has rows.
    Count,
    /// This batched request needs more pages than it had in the last step, or than a row of the
    /// block table has.
    Pages { batch_index: usize },
    /// This batched request adds positions before the pages that are its own alone, where an
    /// older position of another may lie.
    Older { batch_index: usize },
    /// The copy takes no part of the block.
    Part { unit: usize },
    /// The words of the starts, the lengths or the slots are not those of the pass: what is
    /// wrong, and where.
    Cells(CellCause, u32),
    /// This table of the plan's first positions, by its place in the list that verified startup
    /// found, has another number for this batched request than the session.
    First { table: usize, batch_index: usize },
    /// The lengths that end the reads which go by this table are wrong for this batched
    /// request: another number than its positions after the pass, or not 0 after the last
    /// batched request. For a pass that keeps nothing: past the last position that the pass in
    /// front of it found or made.
    End { table: usize, batch_index: usize },
}

} // verus!
}

verus! {

/// What a pass does for one batched request, which has the row of the same number in the block
/// table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PassPositions {
    /// How many cached positions are there before the pass.
    pub old: u32,
    /// How many positions the pass adds after them; 0 for a request that is not in the pass.
    pub count: u32,
}

/// The positions of the passes of a record, and the engine's copy of the table by which their
/// kernels find their pages.
#[derive(Clone, Copy)]
pub struct PassInputs<'a> {
    /// For each pass its batched requests, in the order of the block table. The passes stand in the
    /// order in which a copy of the plan states the facts of their cache writes.
    pub passes: &'a [&'a [PassPositions]],
    /// The block table, as the engine keeps it.
    pub table: &'a BlockTable,
    /// For each batched request the first position of the plan's own cache that the passes may
    /// read, the same for all passes. These are the session's numbers, never those of the caller of
    /// the pass.
    pub first: &'a [u32],
}

// ---------------------------------------------------------------- What it concludes
/// `f` holds of every memory that has the block's bytes where the copy `u` leaves them and `words`
/// in the table that `ids` names.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn table_fact_holds(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    u: BlockUpload,
    ids: KvIds,
    f: AssertData,
) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        block_in(m, args, upload_ends(u), bytes) && params_are(params, args) && buffer_holds_words(
            m,
            args,
            ids.block,
            words,
        ) ==> fact_in(m, args, f)
}

/// Each of the cache write's facts over `ids` holds, as `table_fact_holds` says it.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
spec fn ids_hold(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    u: BlockUpload,
    ids: KvIds,
) -> bool {
    forall|f: AssertData|
        of_table(f.den(), ids) ==> #[trigger] table_fact_holds(bytes, params, words, u, ids, f)
}

/// The first `n` facts of `u` that are left to the page table hold.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
spec fn facts_hold(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    facts: Seq<AssertData>,
    u: BlockUpload,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < n ==> (#[trigger] u.from@[i] matches FactFrom::Table(ids) ==> table_fact_holds(
            bytes,
            params,
            words,
            u,
            ids,
            facts[i],
        ))
}

/// **Every fact that the plan's copies leave to the page table holds** in each memory that has the
/// block's bytes where the copies leave them, and `words` in the table that the fact reads.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn tables_hold(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    ks: Seq<ContractData>,
    us: Seq<BlockUpload>,
) -> bool {
    forall|x: int, i: int|
        0 <= x < us.len() && 0 <= i < us[x].from@.len() ==> (
        #[trigger] us[x].from@[i] matches FactFrom::Table(ids) ==> table_fact_holds(
            bytes,
            params,
            words,
            us[x],
            ids,
            stated(ks, us[x].contract as int)[i],
        ))
}

/// One fact that is left to the page table, at one memory.
// verus-lint: allow(bytes): the block's bytes, which the check judges
pub(super) proof fn lemma_table_fact(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    of: (Seq<ContractData>, Seq<BlockUpload>),
    at: (int, int),
    m: Mem,
    args: Args,
)
    requires
        tables_hold(bytes, params, words, of.0, of.1),
        0 <= at.0 < of.1.len() && 0 <= at.1 < of.1[at.0].from@.len(),
        block_in(m, args, upload_ends(of.1[at.0]), bytes) && params_are(params, args),
        of.1[at.0].from@[at.1] matches FactFrom::Table(ids) && buffer_holds_words(
            m,
            args,
            ids.block,
            words,
        ),
    ensures
        fact_in(m, args, stated(of.0, of.1[at.0].contract as int)[at.1]),
{
    reveal(tables_hold);
    reveal(table_fact_holds);
}

// ---------------------------------------------------------------- Whose rows the block has
/// `b` has the batched requests `rows`: how many positions of each are there, and how many are new.
#[verifier::opaque]
pub open spec fn batch_is(b: Batch, requests: Seq<PassPositions>) -> bool {
    b.requests@.len() == requests.len() && forall|s: int|
        0 <= s < requests.len() ==> (#[trigger] b.requests@[s]).old == requests[s].old
            && b.requests@[s].count == requests[s].count
}

/// The three tables of the cache write `ids` that the copy `u` leaves have the starts, the lengths
/// and the slots of the batch `of.1`, whose batched requests are `rows`, on the pages `of.0`, which
/// are those that `words` has for them.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn tables_of_pass(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    u: BlockUpload,
    ids: KvIds,
    requests: Seq<PassPositions>,
    of: (BatchPages, Batch, CellTables),
) -> bool {
    &&& batch_is(of.1, requests) && pages_there(words, ids.width as int, of.0.units) && forall|
        s: int,
    | #[trigger]
        of.0.first_of(s) == 0
    &&& of.2 == (CellTables {
        starts: ids.starts,
        lens: ids.lens,
        slots: ids.slots,
        kind: ids.kind,
        slot_kind: ids.slot_kind,
        window: None,
        ..of.2
    })
    &&& of.2.cells == ids.cells && of.2.requests == requests.len() && ids.token_count_param.0
        < params.len() && params[ids.token_count_param.0 as int] == of.2.tokens
    &&& forall|m: Mem, args: Args| #[trigger]
        block_in(m, args, upload_ends(u), bytes) ==> cells_say(
            cells_at(m, args, of.2),
            of.0,
            of.1,
            of.2,
        )
}

/// **The block says of the cache write `ids` what `rows` say**: in every memory that has its bytes
/// where the copy `u` leaves them, the starts, the lengths and the slots are those of exactly these
/// batched requests, on the pages that `words` has for them.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn ids_of_pass(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    u: BlockUpload,
    ids: KvIds,
    requests: Seq<PassPositions>,
) -> bool {
    exists|of: (BatchPages, Batch, CellTables)| #[trigger]
        tables_of_pass(bytes, params, words, u, ids, requests, of)
}

/// The list `had`, followed by the cache write of the fact `f` if `f` is left to the page table and
/// `had` does not contain its write yet.
// verus-lint: allow(no-new-open-spec): one step of `writes_of`, which the loop over the facts unfolds with it
pub open spec fn and_write(had: Seq<KvIds>, f: FactFrom) -> Seq<KvIds> {
    match f {
        FactFrom::Table(ids) if !had.contains(ids) => had.push(ids),
        _ => had,
    }
}

/// The cache writes among the first `n` facts that a copy leaves to the page table, each once, in
/// the order in which the copy states them.
// verus-lint: allow(no-new-open-spec): the list by its own recursion, which the loop over the facts unfolds once a step
pub open spec fn writes_of(from: Seq<FactFrom>, n: int) -> Seq<KvIds>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        and_write(writes_of(from, n - 1), from[n - 1])
    }
}

/// The `n`-th cache write of the copy `u` has the positions of the `n`-th pass.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn write_of_pass(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    passes: Seq<RequestsOfPass>,
    u: BlockUpload,
    n: int,
) -> bool {
    n < passes.len() && ids_of_pass(
        bytes,
        params,
        words,
        u,
        writes_of(u.from@, u.from@.len() as int)[n],
        passes[n].requests,
    )
}

/// Every cache write of the copy `u` has the positions of its pass (`write_of_pass`).
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn upload_of_pass(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    passes: Seq<RequestsOfPass>,
    u: BlockUpload,
) -> bool {
    forall|n: int|
        0 <= n < writes_of(u.from@, u.from@.len() as int).len() ==> #[trigger] write_of_pass(
            bytes,
            params,
            words,
            passes,
            u,
            n,
        )
}

/// **The block was made with these positions**: the `n`-th cache write that a copy states has the
/// positions of the `n`-th pass, for every copy of the plan. It says nothing of a pass for which no
/// copy states a cache write.
///
/// **What it does not fix**: that `old` counts positions which some pass wrote, or that they belong
/// to the same request. The numbers in the block are the caller's, and what the caller counted is
/// not known here (see the head of this file).
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn passes_hold(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    passes: Seq<RequestsOfPass>,
    us: Seq<BlockUpload>,
) -> bool {
    forall|x: int|
        0 <= x < us.len() ==> upload_of_pass(bytes, params, words, passes, #[trigger] us[x])
}

// ---------------------------------------------------------------- Where the older rows are
/// **New positions that begin where the pages are the request's own take the place of no older
/// one**, whoever chose them and however many there are: the older positions of the others lie on
/// other pages, and its own lie before the new ones.
proof fn lemma_apart(
    words: Seq<u32>,
    width: int,
    on: (Seq<usize>, Seq<usize>),
    u: BatchPages,
    batch: Batch,
    cells: int,
)
    requires
        0 < cells && batch.requests@.len() <= u.units@.len(),
        forall|s: int| #[trigger] u.first_of(s) == 0,
        pages_there(words, width, u.units) && pages_lone(words, width, on.0, on.1),
        forall|s: int|
            0 <= s < batch.requests@.len() ==> #[trigger] pass_asked(on, u, batch, cells, s),
    ensures
        new_steps_apart_from_older(u, batch, cells),
{
    reveal(new_steps_apart_from_older);
    reveal(no_new_step);
    let (used, own) = on;
    assert forall|r: int, y: int|
        0 <= r < batch.requests@.len() && cells * u.first_of(r) <= y
            < batch.requests@[r].old implies no_new_step(
        u,
        batch,
        cells,
        #[trigger] old_cell(u, cells, r, y),
    ) by {
        assert forall|s: int, i: int|
            0 <= s < batch.requests@.len() && 0 <= i
                < batch.requests@[s].count implies #[trigger] cached_position_of_step(
            u,
            s,
            batch.requests@[s],
            cells,
            i,
        ) != old_cell(u, cells, r, y) by {
            let x = batch.requests@[s].old + i;
            assert(pass_asked(on, u, batch, cells, r) && pass_asked(on, u, batch, cells, s));
            assert(u.first_of(r) == 0 && u.first_of(s) == 0);
            let (j, k) = (x / cells, y / cells);
            lemma_div_is_ordered(batch.requests@[s].old as int, x, cells);
            lemma_mul_is_commutative(u.units@[s].len() as int, cells);
            lemma_mul_is_commutative(u.units@[r].len() as int, cells);
            lemma_multiply_divide_lt(x, cells, u.units@[s].len() as int);
            lemma_multiply_divide_lt(y, cells, u.units@[r].len() as int);
            lemma_div_pos_is_pos(y, cells);
            let (p, q) = (u.units@[s][j] as int, u.units@[r][k] as int);
            assert(p == entry_of(words, width, s, j) && q == entry_of(words, width, r, k)) by {
                reveal(pages_in_table_below);
                assert(page_at(words, width, u.units, s, j) && page_at(
                    words,
                    width,
                    u.units,
                    r,
                    k,
                ));
            }
            lemma_mod_bound(x, cells);
            lemma_mod_bound(y, cells);
            if p * cells + x % cells == q * cells + y % cells {
                lemma_fundamental_div_mod_converse(p * cells + x % cells, cells, p, x % cells);
                lemma_fundamental_div_mod_converse(q * cells + y % cells, cells, q, y % cells);
                assert(s == r && j == k) by {
                    reveal(pages_lone);
                }
                // The same page of the same request, and the same place in it: but a new position
                // comes after each older one.
                lemma_fundamental_div_mod(x, cells);
                lemma_fundamental_div_mod(y, cells);
                assert(false);
            }
        }
    }
}

/// What is asked of batched request `s`. `on.0` says how many pages each had in the last step, and
/// `on.1` from which one on they are its own alone. The positions, old and new, lie in its pages of
/// that step, since the table's row may still list pages of older steps after them. New positions
/// begin where the pages are its own.
spec fn pass_asked(
    on: (Seq<usize>, Seq<usize>),
    u: BatchPages,
    batch: Batch,
    cells: int,
    s: int,
) -> bool {
    let (r, n) = (batch.requests@[s], u.units@[s].len());
    &&& r.old + r.count <= n * cells
    &&& n > 0 ==> s < on.0.len() && n <= on.0[s]
    &&& r.count > 0 ==> s < on.1.len() && on.1[s] <= r.old as int / cells
}

/// **No new position of the batch lies where an older one does** (`new_steps_apart_from_older`), or
/// the first batched request for which one may. Two numbers of each are compared, and no page is
/// looked at: the owner of the last step's pages said from which one on they are a request's own.
fn check_apart(pages: &BatchPages<'_>, batch: &Batch, cells: u32, table: &BlockTable) -> (r: Result<
    (),
    PassFault,
>)
    requires
        0 < cells && batch.requests@.len() == pages.units@.len() && table.stands(),
        pages_there(table.words(), table.width(), pages.units),
        forall|s: int| #[trigger] pages.first_of(s) == 0,
        forall|s: int|
            0 <= s < batch.requests@.len() ==> (#[trigger] batch.requests@[s]).old
                + batch.requests@[s].count <= pages.units@[s].len() * cells,
    ensures
        r is Ok ==> new_steps_apart_from_older(*pages, *batch, cells as int),
{
    if !table.is_sent() {
        return Err(PassFault::Count);
    }
    proof {
        table.lemma_lone();
        assert(table.own().len() == table.used().len()) by {
            reveal(pages_lone);
        }
    }
    let ghost on = (table.used(), table.own());
    let mut s: usize = 0;
    while s < batch.requests.len()
        invariant
            0 < cells && s <= batch.requests@.len() == pages.units@.len() && on == (
                table.used(),
                table.own(),
            ) && on.1.len() == on.0.len(),
            forall|x: int|
                0 <= x < batch.requests@.len() ==> (#[trigger] batch.requests@[x]).old
                    + batch.requests@[x].count <= pages.units@[x].len() * cells,
            forall|x: int|
                0 <= x < s ==> #[trigger] pass_asked(on, *pages, *batch, cells as int, x),
        decreases batch.requests@.len() - s,
    {
        let (r, n) = (&batch.requests[s], pages.units.list(s).len());
        if n > table.used_of(s) {
            return Err(PassFault::Pages { batch_index: s });
        }
        if r.count > 0 {
            proof {
                assert(n > 0) by {
                    if n == 0 {
                        lemma_mul_basics(cells as int);
                    }
                }
            }
            if r.old / (cells as usize) < table.exclusive_from_at(s) {
                return Err(PassFault::Older { batch_index: s });
            }
        }
        assert(batch.requests@[s as int].old + batch.requests@[s as int].count
            <= pages.units@[s as int].len() * cells);
        s += 1;
    }
    proof {
        lemma_apart(table.words(), table.width(), on, *pages, *batch, cells as int);
    }
    Ok(())
}

// ---------------------------------------------------------------- The batch, and its pages from
// the table
/// The batched requests of a pass as a batch that gives no output. A pass is no step, so the
/// entries name none.
fn batch_of(requests: &[PassPositions]) -> (b: Batch)
    ensures
        b.requests@.len() == requests@.len(),
        forall|s: int|
            0 <= s < requests@.len() ==> (#[trigger] b.requests@[s]).old == requests@[s].old
                && b.requests@[s].count == requests@[s].count,
{
    let mut out: Vec<BatchEntry> = Vec::with_capacity(requests.len());
    let mut s: usize = 0;
    while s < requests.len()
        invariant
            s <= requests@.len() && out@.len() == s,
            forall|k: int|
                0 <= k < s ==> (#[trigger] out@[k]).old == requests@[k].old && out@[k].count
                    == requests@[k].count,
        decreases requests@.len() - s,
    {
        let r = requests[s];
        out.push(
            BatchEntry {
                first: 0,
                count: r.count as usize,
                old: r.old as usize,
                gives: OutputSteps::none(),
                way: None,
                chain: Ghost(Seq::empty()),
            },
        );
        s += 1;
    }
    Batch { requests: out, load: Ghost(StepId(0)), held: Ghost(Map::empty()) }
}

/// The pages that the batched requests need, read off the block table: page `j` of batched request
/// `s` is entry `j` of the table's row `s`. `Err`: the batched request that needs more pages than a
/// row of the table has.
#[allow(clippy::manual_div_ceil, reason = "Verus has no specification for div_ceil")]
fn pages_of<'t>(requests: &[PassPositions], table: &'t BlockTable, cells: u32) -> (r: Result<
    BatchPages<'t>,
    usize,
>)
    requires
        table.wf() && 0 < cells && requests@.len() <= table.rows(),
    ensures
        r matches Ok(p) ==> p.units@.len() == requests@.len() && pages_there(
            table.words(),
            table.width(),
            p.units,
        ),
        r matches Ok(p) ==> forall|s: int| #[trigger] p.first_of(s) == 0,
        r matches Ok(p) ==> forall|s: int|
            0 <= s < requests@.len() ==> (#[trigger] requests@[s]).old + requests@[s].count
                <= p.units@[s].len() * cells,
{
    let words = table.entries();
    let len = words.len();
    let (_, width) = table.size();
    let mut out: LentLists<'_, u32> = LentLists::with_capacity(requests.len());
    let mut s: usize = 0;
    // The first word of row `s`.
    let mut at: usize = 0;
    proof {
        reveal(pages_in_table_below);
        lemma_mul_is_commutative(width as int, 0);
    }
    while s < requests.len()
        invariant
            table.wf() && 0 < cells && s <= requests@.len() <= table.rows(),
            words@ == table.words() && words@.len() == table.width() * table.rows() && width
                == table.width() && 0 < width,
            words@.len() == len && at == width * s && at <= len,
            out@.len() == s && pages_in_table_below(words@, width as int, out, s as int),
            forall|k: int|
                0 <= k < s ==> (#[trigger] requests@[k]).old + requests@[k].count <= out@[k].len()
                    * cells,
        decreases requests@.len() - s,
    {
        let need = requests[s].old as u64 + requests[s].count as u64;
        let n = (need + (cells as u64 - 1)) / cells as u64;
        if n > width as u64 {
            return Err(s);
        }
        proof {
            lemma_mul_is_distributive_add(width as int, s as int, 1);
            lemma_mul_inequality(s + 1, table.rows(), width as int);
            lemma_mul_is_commutative(width as int, s + 1);
            lemma_mul_is_commutative(width as int, table.rows());
        }
        let ghost had = out;
        out.push_list(slice_subrange(words, at, at + n as usize));
        assert(need <= n * cells) by {
            lemma_fundamental_div_mod(need + cells - 1, cells as int);
            lemma_mod_bound(need + cells - 1, cells as int);
            lemma_mul_is_commutative(n as int, cells as int);
        }
        proof {
            reveal(pages_in_table_below);
            assert forall|k: int, j: int|
                0 <= k < s + 1 && 0 <= j < out@[k].len() implies #[trigger] page_at(
                words@,
                width as int,
                out,
                k,
                j,
            ) by {
                if k < s {
                    assert(out@[k] == had@[k]);
                    assert(page_at(words@, width as int, had, k, j));
                }
            }
        }
        at += width;
        s += 1;
    }
    Ok(BatchPages::whole(out))
}

// ---------------------------------------------------------------- One cache write
/// The cache write's three tables where the copy leaves them on the GPU, for `rows` batched
/// requests and `tokens` batch tokens, as the record's parameters count them.
fn tables_at_ids(ids: &KvIds, requests: u32, tokens: u32, cells: u32) -> (t: CellTables)
    ensures
        t == (CellTables {
            starts: ids.starts,
            lens: ids.lens,
            slots: ids.slots,
            kind: ids.kind,
            slot_kind: ids.slot_kind,
            requests,
            tokens,
            cells,
            window: None,
        }),
{
    CellTables {
        starts: ids.starts,
        lens: ids.lens,
        slots: ids.slots,
        kind: ids.kind,
        slot_kind: ids.slot_kind,
        requests,
        tokens,
        cells,
        window: None,
    }
}

/// The two numbers by which the record's parameters count the batch: its batched requests and its
/// batch tokens.
fn counts_of(params: &[i64], ids: &KvIds) -> (r: Option<(u32, u32)>)
    ensures
        r matches Some((n, k)) ==> {
            &&& ids.reqs.0 < params@.len() && params@[ids.reqs.0 as int] == n
            &&& ids.token_count_param.0 < params@.len() && params@[ids.token_count_param.0 as int]
                == k
        },
{
    let (a, b) = (ids.reqs.0, ids.token_count_param.0);
    if a >= params.len() as u64 || b >= params.len() as u64 {
        return None;
    }
    let (n, k) = (params[a as usize], params[b as usize]);
    if 0 <= n && n <= u32::MAX as i64 && 0 <= k && k <= u32::MAX as i64 {
        Some((n as u32, k as u32))
    } else {
        None
    }
}

/// **The cache write's facts from what was checked**, at the GPU's own copy of the tables.
// verus-lint: allow(bytes): the block's bytes, which the check judges
proof fn lemma_ids_hold(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    u: BlockUpload,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    ts: Seq<StagedTable>,
)
    requires
        ids.kind is I32 && of.2.cells == ids.cells && ids.first is None && of.2.window is None,
        of.2 == (CellTables {
            starts: ids.starts,
            lens: ids.lens,
            slots: ids.slots,
            kind: ids.kind,
            slot_kind: ids.slot_kind,
            ..of.2
        }),
        ids.reqs.0 < params.len() && params[ids.reqs.0 as int] == of.1.requests@.len(),
        ids.token_count_param.0 < params.len() && params[ids.token_count_param.0 as int]
            == of.2.tokens,
        u.part.start <= u.part.end <= bytes.len(),
        tables_are(ts, seq![InboxPart { buffer: u.dev, ..u.part }], bytes),
        forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, ts) ==> cells_say(cells_at(m, args, of.2), of.0, of.1, of.2),
        pages_there(words, ids.width as int, of.0.units) && ids.width * of.1.requests@.len()
            <= words.len(),
        new_steps_apart_from_older(of.0, of.1, ids.cells as int),
    ensures
        ids_hold(bytes, params, words, u, ids),
{
    reveal(ids_hold);
    assert forall|f: AssertData| of_table(f.den(), ids) implies #[trigger] table_fact_holds(
        bytes,
        params,
        words,
        u,
        ids,
        f,
    ) by {
        reveal(table_fact_holds);
        assert forall|m: Mem, args: Args| #[trigger]
            block_in(m, args, upload_ends(u), bytes) && params_are(params, args)
                && buffer_holds_words(m, args, ids.block, words) implies fact_in(m, args, f) by {
            let there = seq![InboxPart { buffer: u.dev, ..u.part }];
            assert(block_in(m, args, there, bytes)) by {
                reveal(block_in);
                assert(part_in_memory(m, args, upload_ends(u)[0], bytes));
            }
            assert(parts_inside(there, bytes.len() as int)) by {
                reveal(parts_inside);
            }
            lemma_block_staged(m, args, there, bytes, ts);
            assert(slot_given(m, args, ids, of, words)) by {
                reveal(slot_given);
                reveal(params_are);
                assert(args.ints.contains_key(ParamId(ids.token_count_param.0 as nat))
                    && args.ints.contains_key(ParamId(ids.reqs.0 as nat)));
            }
            assert(args.ints[ParamId(ids.token_count_param.0 as nat)] <= of.2.tokens) by {
                reveal(params_are);
            }
            if f.den() == kv_fact(ids) {
                lemma_kv_fact_cells(m, args, ids, of, words, f);
            } else if f.den() == slot_fact(ids, false) {
                lemma_slot_fact_in(m, args, (ids, false), of, words, f);
            } else {
                lemma_slot_fact_in(m, args, (ids, true), of, words, f);
            }
        }
    }
}

/// **Which positions the tables have**, from the same check: the cache write `at.0` has the batched
/// requests `at.1`.
// verus-lint: allow(bytes): the block's bytes, which the check judges
proof fn lemma_ids_of_pass(
    bytes: Seq<u8>,
    params: Seq<i64>,
    words: Seq<u32>,
    u: BlockUpload,
    at: (KvIds, Seq<PassPositions>),
    of: (BatchPages, Batch, CellTables),
    ts: Seq<StagedTable>,
)
    requires
        batch_is(of.1, at.1) && pages_there(words, at.0.width as int, of.0.units),
        forall|s: int| #[trigger] of.0.first_of(s) == 0,
        of.2 == (CellTables {
            starts: at.0.starts,
            lens: at.0.lens,
            slots: at.0.slots,
            kind: at.0.kind,
            slot_kind: at.0.slot_kind,
            window: None,
            ..of.2
        }),
        of.2.cells == at.0.cells && of.2.requests == at.1.len(),
        at.0.token_count_param.0 < params.len() && params[at.0.token_count_param.0 as int]
            == of.2.tokens,
        u.part.start <= u.part.end <= bytes.len(),
        tables_are(ts, seq![InboxPart { buffer: u.dev, ..u.part }], bytes),
        forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, ts) ==> cells_say(cells_at(m, args, of.2), of.0, of.1, of.2),
    ensures
        ids_of_pass(bytes, params, words, u, at.0, at.1),
{
    assert forall|m: Mem, args: Args| #[trigger]
        block_in(m, args, upload_ends(u), bytes) implies cells_say(
        cells_at(m, args, of.2),
        of.0,
        of.1,
        of.2,
    ) by {
        let there = seq![InboxPart { buffer: u.dev, ..u.part }];
        assert(block_in(m, args, there, bytes)) by {
            reveal(block_in);
            assert(part_in_memory(m, args, upload_ends(u)[0], bytes));
        }
        assert(parts_inside(there, bytes.len() as int)) by {
            reveal(parts_inside);
        }
        lemma_block_staged(m, args, there, bytes, ts);
    }
    reveal(ids_of_pass);
    assert(tables_of_pass(bytes, params, words, u, at.0, at.1, of)) by {
        reveal(tables_of_pass);
    }
}

/// Checks the batched requests `rows` against the tables of the cache write `ids` in the block that
/// the copy `u` takes.
fn check_ids(
    block: &[u8],
    params: &[i64],
    requests: &[PassPositions],
    table: &BlockTable,
    u: &BlockUpload,
    ids: &KvIds,
) -> (r: Result<(), PassFault>)
    requires
        table.wf() && table.stands(),
        ids.kind is I32 && 0 < ids.cells <= u32::MAX && ids.width == table.width()
            && ids.first is None,
    ensures
        r is Ok ==> ids_hold(block@, params@, table.words(), *u, *ids) && ids_of_pass(
            block@,
            params@,
            table.words(),
            *u,
            *ids,
            requests@,
        ),
{
    let Some((n, tokens)) = counts_of(params, ids) else {
        return Err(PassFault::Count);
    };
    if n as usize != requests.len() || requests.len() > table.size().0 {
        return Err(PassFault::Count);
    }
    if u.part.start > u.part.end || u.part.end > block.len() {
        return Err(PassFault::Part { unit: u.unit });
    }
    let cells = ids.cells as u32;
    let batch = batch_of(requests);
    let pages = match pages_of(requests, table, cells) {
        Ok(p) => p,
        Err(batch_index) => return Err(PassFault::Pages { batch_index }),
    };
    check_apart(&pages, &batch, cells, table)?;
    let t = tables_at_ids(ids, n, tokens, cells);
    let ts = [
        StagedTable {
            buffer: u.dev,
            offset: 0,
            bytes: slice_subrange(block, u.part.start, u.part.end),
        },
    ];
    if let Err((cause, at)) = check_cells(&batch, &pages, &t, ts.as_slice()) {
        return Err(PassFault::Cells(cause, at));
    }
    proof {
        let there = seq![InboxPart { buffer: u.dev, ..u.part }];
        assert(tables_are(ts@, there, block@)) by {
            reveal(tables_are);
        }
        let words = table.words();
        assert(ids.width * batch.requests@.len() <= words.len()) by {
            table.lemma_words();
            lemma_mul_inequality(batch.requests@.len() as int, table.rows(), table.width());
            lemma_mul_is_commutative(table.width(), batch.requests@.len() as int);
            lemma_mul_is_commutative(table.width(), table.rows());
        }
        lemma_ids_hold(block@, params@, words, *u, *ids, (pages, batch, t), ts@);
        assert(batch_is(batch, requests@)) by {
            reveal(batch_is);
        }
        lemma_ids_of_pass(block@, params@, words, *u, (*ids, requests@), (pages, batch, t), ts@);
    }
    Ok(())
}

/// Whether two cache writes are the same, for stores that keep all their pages.
fn same_ids(a: &KvIds, b: &KvIds) -> (r: bool)
    requires
        a.first is None && b.first is None,
    ensures
        r == (*a == *b),
{
    a.slots.buf == b.slots.buf && a.slots.at == b.slots.at && kind_eq(a.slot_kind, b.slot_kind)
        && a.token_count_param.0 == b.token_count_param.0 && a.reqs.0 == b.reqs.0 && a.lens.buf
        == b.lens.buf && a.lens.at == b.lens.at && a.starts.buf == b.starts.buf && a.starts.at
        == b.starts.at && a.block.0 == b.block.0 && kind_eq(a.kind, b.kind) && a.width == b.width
        && a.cells == b.cells && a.first.is_none() && b.first.is_none()
}

/// The place of `ids` on the list `seen`, or the list's length.
fn place_of(seen: &[KvIds], ids: &KvIds) -> (n: usize)
    requires
        ids.first is None && forall|k: int|
            0 <= k < seen@.len() ==> (#[trigger] seen@[k]).first is None,
    ensures
        n <= seen@.len(),
        n < seen@.len() ==> seen@[n as int] == *ids,
        n == seen@.len() ==> !seen@.contains(*ids),
{
    let mut n: usize = 0;
    while n < seen.len()
        invariant
            n <= seen@.len(),
            ids.first is None && forall|k: int|
                0 <= k < seen@.len() ==> (#[trigger] seen@[k]).first is None,
            forall|k: int| 0 <= k < n ==> #[trigger] seen@[k] != *ids,
        decreases seen@.len() - n,
    {
        if same_ids(&seen[n], ids) {
            return n;
        }
        n += 1;
    }
    n
}

/// Checks the facts of `u` that are left to the page table. A cache write states three over one
/// list of ids. The ids are checked once, with the positions of their pass: the `n`-th cache write
/// belongs to the `n`-th pass. That the caller gave the passes in this order is not taken for
/// granted, since the words of the block must be those of the pass.
fn check_upload_passes(
    block: &[u8],
    params: &[i64],
    pass: &Option<PassInputs<'_>>,
    u: &BlockUpload,
    fs: &[FirstTable],
    facts: Ghost<Seq<AssertData>>,
) -> (r: Result<(), (usize, PassFault)>)
    requires
        pass matches Some(p) ==> p.table.wf() && p.table.stands(),
        forall|i: int|
            0 <= i < u.from@.len() ==> (#[trigger] u.from@[i] matches FactFrom::Table(ids)
                ==> of_table(facts@[i].den(), ids) && ids.kind is I32 && 0 < ids.cells <= u32::MAX
                && ids.first is None && (pass matches Some(p) ==> ids.width == p.table.width())),
    ensures
        r is Ok ==> facts_hold(
            block@,
            params@,
            pass_table_words(*pass),
            facts@,
            *u,
            u.from@.len() as int,
        ),
        r is Ok ==> upload_of_pass(
            block@,
            params@,
            pass_table_words(*pass),
            passes_judged(*pass),
            *u,
        ),
        r is Ok ==> upload_ends_hold(block@, passes_judged(*pass), fs@, *u),
{
    let mut seen: Vec<KvIds> = Vec::new();
    let mut i: usize = 0;
    proof {
        reveal(facts_hold);
    }
    while i < u.from.len()
        invariant
            i <= u.from@.len(),
            pass matches Some(p) ==> p.table.wf() && p.table.stands(),
            forall|i: int|
                0 <= i < u.from@.len() ==> (#[trigger] u.from@[i] matches FactFrom::Table(ids)
                    ==> of_table(facts@[i].den(), ids) && ids.kind is I32 && 0 < ids.cells
                    <= u32::MAX && ids.first is None && (pass matches Some(p) ==> ids.width
                    == p.table.width())),
            forall|n: int|
                0 <= n < seen@.len() ==> ids_hold(
                    block@,
                    params@,
                    pass_table_words(*pass),
                    *u,
                    #[trigger] seen@[n],
                ),
            facts_hold(block@, params@, pass_table_words(*pass), facts@, *u, i as int),
            seen@ == writes_of(u.from@, i as int) && forall|n: int|
                0 <= n < seen@.len() ==> (#[trigger] seen@[n]).first is None,
            seen@.len() <= passes_judged(*pass).len(),
            forall|n: int|
                0 <= n < seen@.len() ==> ids_of_pass(
                    block@,
                    params@,
                    pass_table_words(*pass),
                    *u,
                    #[trigger] seen@[n],
                    passes_judged(*pass)[n].requests,
                ),
            forall|n: int|
                0 <= n < seen@.len() ==> pass_ends(
                    block@,
                    passes_judged(*pass)[n].requests,
                    #[trigger] seen@[n],
                    fs@,
                    *u,
                ),
        decreases u.from@.len() - i,
    {
        if let FactFrom::Table(ids) = u.from[i] {
            let n = place_of(seen.as_slice(), &ids);
            if n == seen.len() {
                let Some(p) = pass else {
                    return Err((n, PassFault::None));
                };
                if n >= p.passes.len() {
                    return Err((n, PassFault::None));
                }
                if let Err(e) = check_ids(block, params, p.passes[n], p.table, u, &ids) {
                    return Err((n, e));
                }
                if let Err(e) = check_ends(block, p.passes[n], &ids, fs, u) {
                    return Err((n, e));
                }
                seen.push(ids);
            }
            proof {
                reveal(ids_hold);
                assert(table_fact_holds(
                    block@,
                    params@,
                    pass_table_words(*pass),
                    *u,
                    ids,
                    facts@[i as int],
                ));
            }
        }
        proof {
            reveal(facts_hold);
        }
        i += 1;
    }
    proof {
        reveal(upload_of_pass);
        assert forall|n: int|
            0 <= n < writes_of(
                u.from@,
                u.from@.len() as int,
            ).len() implies #[trigger] write_of_pass(
            block@,
            params@,
            pass_table_words(*pass),
            passes_judged(*pass),
            *u,
            n,
        ) by {
            assert(ids_of_pass(
                block@,
                params@,
                pass_table_words(*pass),
                *u,
                seen@[n],
                passes_judged(*pass)[n].requests,
            ));
            reveal(write_of_pass);
        }
        assert(upload_ends_hold(block@, passes_judged(*pass), fs@, *u)) by {
            reveal(upload_ends_hold);
            assert forall|n: int|
                0 <= n < writes_of(u.from@, u.from@.len() as int).len() implies pass_ends(
                block@,
                #[trigger] passes_judged(*pass)[n].requests,
                writes_of(u.from@, u.from@.len() as int)[n],
                fs@,
                *u,
            ) by {
                assert(pass_ends(block@, passes_judged(*pass)[n].requests, seen@[n], fs@, *u));
            }
        }
    }
    Ok(())
}

/// The words of the block table that the pages were read off; none without a pass.
// verus-lint: allow(no-new-open-spec): one field, or nothing
pub open spec fn pass_table_words(pass: Option<PassInputs<'_>>) -> Seq<u32> {
    match pass {
        Some(p) => p.table.words(),
        None => Seq::empty(),
    }
}

/// The batched requests of one pass, a pair of numbers for each.
pub ghost struct RequestsOfPass {
    /// The pairs, in the order of the batch.
    pub requests: Seq<PassPositions>,
}

/// The batched requests of each pass, as a list.
// verus-lint: allow(no-new-open-spec): the views of a list of lists
pub open spec fn passes_given(passes: Seq<&[PassPositions]>) -> Seq<RequestsOfPass> {
    Seq::new(passes.len(), |x: int| RequestsOfPass { requests: passes[x]@ })
}

/// The batched requests that the block is judged with; none without a pass.
// verus-lint: allow(no-new-open-spec): one field, or nothing
pub open spec fn passes_judged(pass: Option<PassInputs<'_>>) -> Seq<RequestsOfPass> {
    match pass {
        Some(p) => passes_given(p.passes@),
        None => Seq::empty(),
    }
}

/// The first positions that the block is judged with; none without a pass.
// verus-lint: allow(no-new-open-spec): one field, or nothing
pub open spec fn first_positions_given(pass: Option<PassInputs<'_>>) -> Seq<u32> {
    match pass {
        Some(p) => p.first@,
        None => Seq::empty(),
    }
}

/// Checks the first positions of a pass in the plan's tables `fs`. A plan that has such a table is
/// refused without a pass.
fn check_first_positions(
    block: &[u8],
    pass: &Option<PassInputs<'_>>,
    fs: &[FirstTable],
    us: &[BlockUpload],
) -> (r: Result<(), (usize, PassFault)>)
    ensures
        r is Ok ==> first_hold(block@, first_positions_given(*pass), fs@, us@) && first_counts(
            first_positions_given(*pass),
            fs@,
            passes_judged(*pass),
        ),
{
    match pass {
        Some(p) => check_first(block, p.first, fs, us, p.passes),
        None => {
            let (none, no): ([u32; 0], [&[PassPositions]; 0]) = ([], []);
            proof {
                assert(none@ =~= Seq::empty());
                assert(passes_given(no@) =~= Seq::empty());
            }
            check_first(block, none.as_slice(), fs, us, no.as_slice())
        },
    }
}

/// **Checks the positions of the passes against their block and the engine's block table**.
/// Afterwards every fact that the plan's copies leave to the page table holds (`tables_hold`), the
/// block has the positions of these passes (`passes_hold`), the plan's tables of first positions,
/// `fs`, have the session's numbers (`first_hold`), and the reads end where a pass does
/// (`ends_hold`). A plan that leaves no fact to the page table needs no positions for it.
pub(super) fn check_passes(
    block: &[u8],
    params: &[i64],
    pass: &Option<PassInputs<'_>>,
    uploads: &BlockUploads<'_>,
    fs: &[FirstTable],
    of: Ghost<ProposingPlan>,
) -> (r: Result<(), (usize, PassFault)>)
    requires
        plain_plan(of@) && uploads.contracts@ == of@.d.contracts@ && uploads.list@ == of@.uploads,
        pass matches Some(p) ==> p.table.wf() && p.table.stands() && p.table.width()
            == of@.table.width,
    ensures
        r is Ok ==> tables_hold(
            block@,
            params@,
            pass_table_words(*pass),
            uploads.contracts@,
            uploads.list@,
        ),
        r is Ok ==> passes_hold(
            block@,
            params@,
            pass_table_words(*pass),
            passes_judged(*pass),
            uploads.list@,
        ),
        r is Ok ==> first_hold(block@, first_positions_given(*pass), fs@, uploads.list@)
            && first_counts(first_positions_given(*pass), fs@, passes_judged(*pass)),
        r is Ok ==> ends_hold(block@, passes_judged(*pass), fs@, uploads.list@),
{
    let us = uploads.list;
    check_first_positions(block, pass, fs, us)?;
    let mut x: usize = 0;
    while x < us.len()
        invariant
            x <= us@.len(),
            plain_plan(of@) && uploads.contracts@ == of@.d.contracts@ && us@ == of@.uploads,
            pass matches Some(p) ==> p.table.wf() && p.table.stands() && p.table.width()
                == of@.table.width,
            forall|y: int|
                0 <= y < x ==> facts_hold(
                    block@,
                    params@,
                    pass_table_words(*pass),
                    stated(uploads.contracts@, us@[y].contract as int),
                    #[trigger] us@[y],
                    us@[y].from@.len() as int,
                ),
            forall|y: int|
                0 <= y < x ==> upload_of_pass(
                    block@,
                    params@,
                    pass_table_words(*pass),
                    passes_judged(*pass),
                    #[trigger] us@[y],
                ),
            forall|y: int|
                0 <= y < x ==> upload_ends_hold(
                    block@,
                    passes_judged(*pass),
                    fs@,
                    #[trigger] us@[y],
                ),
        decreases us@.len() - x,
    {
        let facts = Ghost(stated(uploads.contracts@, us@[x as int].contract as int));
        proof {
            lemma_facts_from_table(of@, x as int);
        }
        check_upload_passes(block, params, pass, &us[x], fs, facts)?;
        x += 1;
    }
    proof {
        reveal(passes_hold);
        reveal(ends_hold);
        reveal(tables_hold);
        assert forall|y: int, i: int| 0 <= y < us@.len() && 0 <= i < us@[y].from@.len() implies (
        #[trigger] us@[y].from@[i] matches FactFrom::Table(ids) ==> table_fact_holds(
            block@,
            params@,
            pass_table_words(*pass),
            us@[y],
            ids,
            stated(uploads.contracts@, us@[y].contract as int)[i],
        )) by {
            assert(facts_hold(
                block@,
                params@,
                pass_table_words(*pass),
                stated(uploads.contracts@, us@[y].contract as int),
                us@[y],
                us@[y].from@.len() as int,
            ));
            reveal(facts_hold);
        }
    }
    Ok(())
}

/// What verified startup says of the facts that upload `x` leaves to the page table.
proof fn lemma_facts_from_table(p: ProposingPlan, x: int)
    requires
        plain_plan(p) && 0 <= x < p.uploads.len(),
    ensures
        forall|i: int|
            0 <= i < p.uploads[x].from@.len() ==> (
            #[trigger] p.uploads[x].from@[i] matches FactFrom::Table(ids) ==> of_table(
                stated(p.d.contracts@, p.uploads[x].contract as int)[i].den(),
                ids,
            ) && ids_on(ids, p.table)),
{
    let u = p.uploads[x];
    reveal(plain_plan);
    reveal(uploads_opened);
    assert(upload_known(p.d, p.q, p.places, p.uploads[x]));
    reveal(upload_known);
    reveal(upload_opened);
    reveal(facts_placed);
}

} // verus!
#[cfg(test)]
#[path = "plain_pages_tests.rs"]
mod tests;
