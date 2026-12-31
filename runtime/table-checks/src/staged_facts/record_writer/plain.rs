//! **How the inbox block of a plan that only proposes is written** ([`open_plain_writer`],
//! [`write_plain`]). No fact of such a plan says what a word means: no table of it is a batch's
//! cells, a pick table or a leaf, so the writer of a serving plan's block refuses it
//! (`WriterFault::Unwritten`). Here the caller gives every word of the block as a number, in the
//! block's order, and leaves none out.
//!
//! **No memory safety rests on the caller's words being right, or on this writer.** `build_plain`
//! (`record_check/plain.rs`) judges the finished block: its length by the plan's parts, and its
//! words by the facts that the plan states of them. What is proved of the writer is that the block
//! holds the caller's words, each in its place (`words_placed`), in the parts of the buffers that
//! the caller names (`runs_inside`). So a caller that knows what a word means knows it of the
//! block.
//!
//! Where the plan's kernels have a cache, the page table on the GPU decides some of these facts.
//! Verified startup accepts them if they are over the engine's own block table (`facts_placed`),
//! and then the block is judged together with the batched requests of the pass
//! (`record_check/plain_pages.rs`).
//!
//! This writer is for plans that propose and for no others: opening it asks `proposes_x`, and
//! refuses a serving plan by name. A serving plan's writer is `open_block_writer`, which refuses a
//! table that it does not know.
use super::super::record_check::{InboxPart, InvocationPlaces};
use super::super::apart_kv::KvIds;
#[cfg(verus_keep_ghost)]
use super::super::record_open::part_of;
use super::super::record_open::check_is_part;
use super::super::record_uploads::{BlockUpload, FactFrom};
#[cfg(verus_keep_ghost)]
use super::super::record_uploads::uploads_opened;
use super::super::record_write_leaves::write_word;
#[cfg(verus_keep_ghost)]
use super::super::record_write_leaves::{in_word_kind, lemma_word_reads, word_put};
#[cfg(verus_keep_ghost)]
use super::super::table_words::is_table;
use super::super::table_words::{check_is_table, SpecTableShape, TableShape};
use super::{WriteFault, WriterFault};
use coral_plan_ir::data::{kind_width, DeploymentData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::proposes;
use coral_plan_dataflow::proposals::proposes_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::first_positions::names_first_position;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::first_positions::host_reads;
use coral_plan_dataflow::first_positions::{first_positions_of, host_reads_of, FirstTable};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::first_fills::first_pass_fills;
use coral_plan_dataflow::first_fills::first_pass_fills_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::token_tables::{
    first_lookup, first_pass_held, kept_before_tokens, token_tables,
};
use coral_plan_dataflow::token_tables::{first_pass_held_x, kept_before_tokens_x, token_tables_of};
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::memory::{decode_word, word_width},
    vstd::arithmetic::mul::{
        lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};

verus! {

/// Words of one kind that follow one another in the block, in the part that goes to `buffer`.
#[derive(Clone, Copy)]
pub struct PlainRun<'a> {
    /// The inbox that they go to.
    pub buffer: BufferIx,
    /// Their kind.
    pub kind: WordKindData,
    /// The numbers.
    pub words: &'a [i64],
}

/// How many bytes the words of the first `k` runs take.
// verus-lint: allow(no-new-open-spec): one sum over the runs, by which a caller finds its word
pub open spec fn runs_bytes(runs: Seq<PlainRun>, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        runs_bytes(runs, k - 1) + runs[k - 1].words@.len() * word_width(runs[k - 1].kind.den())
    }
}

/// The first byte of word `i` of run `k` in the block: after all the words before it.
// verus-lint: allow(no-new-open-spec): one sum, by which a caller finds its word
pub open spec fn word_place(runs: Seq<PlainRun>, k: int, i: int) -> int {
    runs_bytes(runs, k) + i * word_width(runs[k].kind.den())
}

/// The word of kind `kind` at byte `at` of `bytes` is `v`, as the core reads a word.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, and one word of them read
pub open spec fn word_is(bytes: Seq<u8>, at: int, kind: WordKindData, v: int) -> bool {
    &&& 0 <= at && at + word_width(kind.den()) <= bytes.len()
    &&& decode_word(kind.den(), bytes.subrange(at, at + word_width(kind.den()))) == v
}

/// The words before word `i` of run `k` are in their places.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
spec fn words_written_below(bytes: Seq<u8>, runs: Seq<PlainRun>, k: int, i: int) -> bool {
    forall|x: int, y: int|
        0 <= x < runs.len() && 0 <= y < runs[x].words@.len() && (x < k || (x == k && y < i))
            ==> #[trigger] word_is(
            bytes,
            word_place(runs, x, y),
            runs[x].kind,
            runs[x].words@[y] as int,
        )
}

/// **The block holds the caller's words**: each word of each run, after all the words before it,
/// and no other byte.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn words_placed(bytes: Seq<u8>, runs: Seq<PlainRun>) -> bool {
    &&& bytes.len() == runs_bytes(runs, runs.len() as int)
    &&& forall|k: int, i: int|
        0 <= k < runs.len() && 0 <= i < runs[k].words@.len() ==> #[trigger] word_is(
            bytes,
            word_place(runs, k, i),
            runs[k].kind,
            runs[k].words@[i] as int,
        )
}

/// Run `k` lies in a part of the block that goes to its buffer.
// verus-lint: allow(no-new-open-spec): two bounds
pub open spec fn run_in(p: InboxPart, runs: Seq<PlainRun>, k: int) -> bool {
    p.buffer == runs[k].buffer && p.start <= runs_bytes(runs, k) && runs_bytes(runs, k + 1) <= p.end
}

/// **Each run that has a word lies in the part of the buffer that it names.**
#[verifier::opaque]
pub open spec fn runs_inside(parts: Seq<InboxPart>, runs: Seq<PlainRun>) -> bool {
    forall|k: int|
        0 <= k < runs.len() && (#[trigger] runs[k]).words@.len() > 0 ==> exists|j: int|
            0 <= j < parts.len() && #[trigger] run_in(parts[j], runs, k)
}

/// More runs take more bytes.
proof fn lemma_runs_grow(runs: Seq<PlainRun>, x: int, k: int)
    requires
        x <= k,
    ensures
        runs_bytes(runs, x) <= runs_bytes(runs, k) && 0 <= runs_bytes(runs, x),
    decreases
            (if k > 0 {
                k
            } else {
                0
            }) + (if x > 0 {
                x
            } else {
                0
            }),
{
    if x > 0 {
        lemma_mul_nonnegative(
            runs[x - 1].words@.len() as int,
            word_width(runs[x - 1].kind.den()) as int,
        );
        lemma_runs_grow(runs, x - 1, x - 1);
    }
    if x < k && k > 0 {
        lemma_mul_nonnegative(
            runs[k - 1].words@.len() as int,
            word_width(runs[k - 1].kind.den()) as int,
        );
        lemma_runs_grow(runs, x, k - 1);
    }
}

/// Word `y` of run `x`, which comes before word `i` of run `k`, ends at or before that word's first
/// byte.
proof fn lemma_places_apart(runs: Seq<PlainRun>, x: int, y: int, k: int, i: int)
    requires
        0 <= x < runs.len() && 0 <= y < runs[x].words@.len() && (x < k || (x == k && y < i)),
        0 <= i,
    ensures
        0 <= word_place(runs, x, y) && word_place(runs, x, y) + word_width(runs[x].kind.den())
            <= word_place(runs, k, i),
{
    let w = word_width(runs[x].kind.den()) as int;
    lemma_mul_nonnegative(y, w);
    lemma_mul_is_distributive_add_other_way(w, y, 1);
    lemma_runs_grow(runs, x, x);
    if x < k {
        lemma_mul_inequality(y + 1, runs[x].words@.len() as int, w);
        lemma_runs_grow(runs, x + 1, k);
        lemma_mul_nonnegative(i, word_width(runs[k].kind.den()) as int);
    } else {
        lemma_mul_inequality(y + 1, i, w);
    }
}

/// A word that ends before the place of the word written stays as it is.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_word_stays(
    before: Seq<u8>,
    after: Seq<u8>,
    runs: Seq<PlainRun>,
    was: (int, int),
    put: (int, int),
)
    requires
        0 <= put.0 < runs.len() && 0 <= put.1 && 0 <= was.0 < runs.len() && 0 <= was.1
            < runs[was.0].words@.len(),
        was.0 < put.0 || (was.0 == put.0 && was.1 < put.1),
        word_put(
            before,
            after,
            word_place(runs, put.0, put.1),
            runs[put.0].kind,
            runs[put.0].words@[put.1] as int,
        ),
        word_is(
            before,
            word_place(runs, was.0, was.1),
            runs[was.0].kind,
            runs[was.0].words@[was.1] as int,
        ),
    ensures
        word_is(
            after,
            word_place(runs, was.0, was.1),
            runs[was.0].kind,
            runs[was.0].words@[was.1] as int,
        ),
{
    let ((x, y), (k, i)) = (was, put);
    lemma_places_apart(runs, x, y, k, i);
    let (at, w) = (word_place(runs, x, y), word_width(runs[x].kind.den()) as int);
    assert(after.len() == before.len() && after.subrange(at, at + w) =~= before.subrange(
        at,
        at + w,
    )) by {
        reveal(word_put);
    }
}

/// The word written is in its place.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_word_there(before: Seq<u8>, after: Seq<u8>, runs: Seq<PlainRun>, k: int, i: int)
    requires
        word_put(before, after, word_place(runs, k, i), runs[k].kind, runs[k].words@[i] as int),
        in_word_kind(runs[k].kind, runs[k].words@[i] as int),
    ensures
        word_is(after, word_place(runs, k, i), runs[k].kind, runs[k].words@[i] as int),
{
    lemma_word_reads(before, after, word_place(runs, k, i), runs[k].kind, runs[k].words@[i] as int);
    reveal(word_put);
}

/// One more word is in its place, and the words before it stay.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_word_next(before: Seq<u8>, after: Seq<u8>, runs: Seq<PlainRun>, k: int, i: int)
    requires
        0 <= k < runs.len() && 0 <= i < runs[k].words@.len(),
        words_written_below(before, runs, k, i),
        word_put(before, after, word_place(runs, k, i), runs[k].kind, runs[k].words@[i] as int),
        in_word_kind(runs[k].kind, runs[k].words@[i] as int),
    ensures
        words_written_below(after, runs, k, i + 1),
{
    lemma_word_there(before, after, runs, k, i);
    reveal(words_written_below);
    assert forall|x: int, y: int|
        0 <= x < runs.len() && 0 <= y < runs[x].words@.len() && (x < k || (x == k && y < i
            + 1)) implies #[trigger] word_is(
        after,
        word_place(runs, x, y),
        runs[x].kind,
        runs[x].words@[y] as int,
    ) by {
        if x < k || y < i {
            assert(word_is(before, word_place(runs, x, y), runs[x].kind, runs[x].words@[y] as int));
            lemma_word_stays(before, after, runs, (x, y), (k, i));
        }
    }
}

/// When all words of a run are in their places, the next run can begin.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
proof fn lemma_run_next(bytes: Seq<u8>, runs: Seq<PlainRun>, k: int)
    requires
        0 <= k < runs.len() && words_written_below(bytes, runs, k, runs[k].words@.len() as int),
    ensures
        words_written_below(bytes, runs, k + 1, 0),
{
    reveal(words_written_below);
}

/// A plan that only proposes, as it was opened.
pub ghost struct ProposingPlan {
    /// The deployment.
    pub d: DeploymentData,
    /// The plan's number.
    pub q: int,
    /// Where the parts of its block go (`open_places`).
    pub places: InvocationPlaces,
    /// Its uploads (`open_uploads`).
    pub uploads: Seq<BlockUpload>,
    /// The engine's block table, by which its kernels find their pages; without a buffer, where the
    /// engine has none.
    pub table: SpecTableShape,
    /// The tables of first positions from which its kernels read what earlier records left
    /// (`first_positions_of`).
    pub first: Seq<FirstTable>,
    /// How many pages at the front of its own cache's buffer its kernels load by a place that no
    /// word says.
    pub aside: u32,
}

/// Each table of first positions lies in a buffer that a copy of the list fills, so the check of a
/// block sees its words. The lengths of the pass that stored for the same reads are those of a
/// cache write that this list has, in the buffer that its copy fills, and the lengths by which the
/// reads end lie in that buffer too.
#[verifier::opaque]
pub open spec fn first_uploaded(us: Seq<BlockUpload>, fs: Seq<FirstTable>) -> bool {
    forall|n: int| 0 <= n < fs.len() ==> table_uploaded(us, #[trigger] fs[n])
}

/// The same for one table.
#[verifier::opaque]
pub open spec fn table_uploaded(us: Seq<BlockUpload>, f: FirstTable) -> bool {
    &&& exists|x: int| 0 <= x < us.len() && (#[trigger] us[x]).dev.0 == f.at.buf
    &&& exists|x: int, i: int| #[trigger] states_lengths(us, x, i, f.stored)
    &&& f.ends.buf == f.stored.buf
}

/// Fact `i` of copy `x` belongs to a cache write whose lengths are the table `t`, in the buffer
/// that this copy fills.
// verus-lint: allow(no-new-open-spec): three comparisons
pub open spec fn states_lengths(us: Seq<BlockUpload>, x: int, i: int, t: TableAt) -> bool {
    0 <= x < us.len() && us[x].dev.0 == t.buf && 0 <= i < us[x].from@.len() && (
    us[x].from@[i] matches FactFrom::Table(ids) && ids.lens == t)
}

/// Each read that goes by such a table finds its pages in the block table `t`, by its buffer on one
/// of the GPUs and by its width.
#[verifier::opaque]
pub open spec fn first_tables_use_table(fs: Seq<FirstTable>, t: SpecTableShape) -> bool {
    forall|n: int|
        0 <= n < fs.len() ==> is_table(t, (#[trigger] fs[n]).pages) && fs[n].width == t.width
}

/// The cache write `ids` finds its pages in the block table `t`: by its buffer on one of the GPUs
/// and by its width, as `i32` words, and its store keeps all pages.
// verus-lint: allow(no-new-open-spec): six comparisons of the fact's numbers with the table's, a part of the opaque `facts_placed`
pub open spec fn ids_on(ids: KvIds, t: SpecTableShape) -> bool {
    is_table(t, ids.block) && ids.width == t.width && ids.kind is I32 && 0 < ids.cells <= u32::MAX
        && ids.first is None
}

/// Each fact of the uploads is given by the block's bytes or by the copy itself, or it belongs to a
/// cache write that finds its pages in the block table `t`.
#[verifier::opaque]
pub open spec fn facts_placed(us: Seq<BlockUpload>, t: SpecTableShape) -> bool {
    forall|x: int, i: int|
        0 <= x < us.len() && 0 <= i < us[x].from@.len() ==> (
        #[trigger] us[x].from@[i] matches FactFrom::Table(ids) ==> ids_on(ids, t))
}

/// **The plan only proposes, the uploads are all of its copies from the host that state a fact, and
/// each of these facts that the block does not decide belongs to a cache write over the engine's
/// block table.** Its kernels read what earlier records left only from the first position that a
/// table of the block gives, on the pages that the same block table lists.
#[verifier::opaque]
pub open spec fn plain_plan(p: ProposingPlan) -> bool {
    &&& 0 <= p.q < p.d.plans@.len() && proposes(p.d, p.q)
    &&& uploads_opened(p.d, p.q, p.places, p.uploads)
    &&& facts_placed(p.uploads, p.table)
    &&& names_first_position(p.d, p.q, p.first, p.aside as int) && first_uploaded(
        p.uploads,
        p.first,
    ) && first_tables_use_table(p.first, p.table)
}

/// A table in which the plan looks up its tokens, and where it lies in the block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TokenPlace {
    /// The table, in the GPU's copy.
    pub table: TableAt,
    /// The first byte of its word 0 in the block.
    pub byte: usize,
}

/// The tables alone.
// verus-lint: allow(no-new-open-spec): one field of each entry
pub open spec fn tables_only(ts: Seq<TokenPlace>) -> Seq<TableAt> {
    ts.map_values(|t: TokenPlace| t.table)
}

/// A copy of the list `us` takes the block's bytes to the buffer of the table `t`, and word 0 of
/// the table begins at byte `t.byte` of the block.
#[verifier::opaque]
pub open spec fn token_placed(us: Seq<BlockUpload>, t: TokenPlace) -> bool {
    exists|x: int|
        0 <= x < us.len() && (#[trigger] us[x]).dev.0 == t.table.buf && t.byte == us[x].part.start
            + 4 * t.table.at && t.byte < us[x].part.end
}

/// **The plan looks its tokens up in these tables of the block and in no other**, or on the GPU:
/// `token_tables`, with the place of each in the block.
#[verifier::opaque]
pub open spec fn tokens_placed(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    us: Seq<BlockUpload>,
    ts: Seq<TokenPlace>,
) -> bool {
    token_tables(d, q, input, tables_only(ts)) && first_lookup(d, q, input, tables_only(ts))
        && forall|n: int| 0 <= n < ts.len() ==> token_placed(us, #[trigger] ts[n])
}

/// `t` is what a copy of the list makes, on its GPU, of the same words of the block from which copy
/// `x0` makes the table `t0`: a copy of the same part, and the same place in it.
#[verifier::opaque]
pub open spec fn is_copy_of_table(us: Seq<BlockUpload>, x0: int, t0: TableAt, t: TableAt) -> bool {
    t.at == t0.at && exists|x: int|
        0 <= x < us.len() && (#[trigger] us[x]).part == us[x0].part && us[x].dev.0 == t.buf
}

/// Fact `at.1` of copy `at.0` is the first one on the list that belongs to a cache write, and `ts`
/// are that write's lengths, those of the first pass: the table that the fact names, in the buffer
/// that this copy fills, and the same words of the block on every other GPU that they are copied
/// to.
#[verifier::opaque]
pub open spec fn first_pass_lengths(
    us: Seq<BlockUpload>,
    at: (int, int),
    ts: Seq<TableAt>,
) -> bool {
    &&& 0 <= at.0 < us.len() && 0 <= at.1 < us[at.0].from@.len() && (
    us[at.0].from@[at.1] matches FactFrom::Table(ids) && us[at.0].dev.0 == ids.lens.buf && forall|
        t: TableAt,
    | #[trigger]
        ts.contains(t) <==> t == ids.lens || is_copy_of_table(us, at.0, ids.lens, t))
    &&& forall|x: int, i: int|
        0 <= x < us.len() && 0 <= i < us[x].from@.len() && (x < at.0 || (x == at.0 && i < at.1))
            ==> !(#[trigger] us[x].from@[i] is Table)
}

/// **The cached positions of the first pass count for every buffer in which proposing plans keep
/// some, and it stores into each** (`first_pass_fills`). This is asked wherever the session lets a
/// pass have batched requests: where the plan's places have the tables of some cache write
/// (`ExecutionState::page_size`), or its copies state a fact of one. For any other plan a pass with
/// a batched request is refused, so nothing of it counts.
#[verifier::opaque]
pub open spec fn first_pass_whole(
    d: DeploymentData,
    q: int,
    places: InvocationPlaces,
    us: Seq<BlockUpload>,
) -> bool {
    (places.cells@.len() > 0 || exists|x: int, i: int|
        0 <= x < us.len() && 0 <= i < us[x].from@.len() && #[trigger] us[x].from@[i] is Table)
        ==> exists|at: (int, int), ts: Seq<TableAt>| #[trigger]
        first_pass_lengths(us, at, ts) && first_pass_fills(d, q, ts)
}

/// `ts` are the lengths of the first pass that the copies state, on each GPU.
#[verifier::opaque]
spec fn first_found(us: Seq<BlockUpload>, ts: Seq<TableAt>) -> bool {
    exists|at: (int, int)| #[trigger] first_pass_lengths(us, at, ts)
}

/// `hs` are the table `t0` and the same words of the block on every GPU that they are copied to;
/// `x0` is a copy that fills the buffer of `t0`.
#[verifier::opaque]
pub open spec fn held_tables(us: Seq<BlockUpload>, x0: int, t0: TableAt, hs: Seq<TableAt>) -> bool {
    0 <= x0 < us.len() && us[x0].dev.0 == t0.buf && forall|t: TableAt| #[trigger]
        hs.contains(t) <==> t == t0 || is_copy_of_table(us, x0, t0, t)
}

/// **The table `t0` is all that has to be compared with the text**: up to the last cached position
/// that the first pass keeps, every token that the plan looks up comes from it, or from the same
/// words of the block on another GPU. `tokens_exceed_16_bits`: the model has a token whose number
/// needs more than 16 bits, so the 16-bit numbers that the plan reads beside this table are not
/// tokens.
#[verifier::opaque]
pub open spec fn one_table_decides_text(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    us: Seq<BlockUpload>,
    t0: TableAt,
    wide: bool,
) -> bool {
    exists|at: (int, int), ts: Seq<TableAt>, x0: int, hs: Seq<TableAt>| #[trigger]
        first_pass_lengths(us, at, ts) && #[trigger] held_tables(us, x0, t0, hs) && first_pass_held(
            d,
            q,
            input,
            ts,
            hs,
            wide,
        )
}

/// **No token of the block has to be compared with the text**: what the first pass keeps is written
/// before the plan looks any token up. This is enough only together with `first_pass_whole`, which
/// is asked of the same plan. A GPU whose first pass goes by lengths that are not on the list is
/// asked nothing here; `first_pass_whole` refuses it, since no write of the list stores its cached
/// positions.
#[verifier::opaque]
pub open spec fn keeps_no_token(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    us: Seq<BlockUpload>,
) -> bool {
    exists|at: (int, int), ts: Seq<TableAt>| #[trigger]
        first_pass_lengths(us, at, ts) && kept_before_tokens(d, q, input, ts)
}

/// **Whatever the plan reads from host memory and has not written itself came with this record**:
/// it is in a buffer that the block fills, and in no other memory of the host.
#[verifier::opaque]
pub open spec fn host_words_arrive(d: DeploymentData, q: int, parts: Seq<InboxPart>) -> bool {
    exists|hs: Seq<u64>| #[trigger]
        host_reads(d, q, hs) && forall|i: int|
            0 <= i < hs.len() ==> part_of(parts, #[trigger] hs[i])
}

/// The writer of the blocks of a plan that only proposes.
pub struct ProposingPlanWriter {
    /// The parts of the block, in order.
    pub parts: Vec<InboxPart>,
    /// The tables of first positions from which the plan's kernels read what earlier records left;
    /// none, for a plan that keeps nothing.
    pub first: Vec<FirstTable>,
    /// The pages at the front of its own cache's buffer that its kernels load by a place that no
    /// word says: 0 or 1. The path's startup asks that the store sets as many aside.
    pub aside: u32,
    /// The leaf by which the decode rule gives a step its token.
    pub input: NodeIx,
    /// The tables in which the plan looks up its tokens, that of its first pass first.
    pub tokens: Vec<TokenPlace>,
    /// The table of the tokens from which the first pass makes the cached positions that it keeps.
    /// A caller that names tokens is checked against it, one word for each batch token of that
    /// pass. `None`: they are written before any token is looked up, or the plan keeps none.
    pub first_pass_tokens: Option<TokenPlace>,
    /// The model has a token whose number needs more than 16 bits, as the decode rule told the
    /// caller that opened the writer.
    pub tokens_exceed_16_bits: bool,
}

impl ProposingPlanWriter {
    /// The writer belongs to plan `q`, which only proposes: what is known of it before the block
    /// tables are.
    #[verifier::opaque]
    pub open spec fn writes_for(
        &self,
        d: DeploymentData,
        q: int,
        places: InvocationPlaces,
        uploads: Seq<BlockUpload>,
    ) -> bool {
        &&& self.parts@ == places.parts@ && 0 <= q < d.plans@.len() && proposes(d, q)
        &&& uploads_opened(d, q, places, uploads)
        &&& names_first_position(d, q, self.first@, self.aside as int) && first_uploaded(
            uploads,
            self.first@,
        )
        &&& tokens_placed(d, q, self.input, uploads, self.tokens@) && (self.first@.len() > 0
            || places.cells@.len() > 0 ==> match self.first_pass_tokens {
            Some(t) => self.tokens@.len() > 0 && t == self.tokens@[0] && one_table_decides_text(
                d,
                q,
                self.input,
                uploads,
                t.table,
                self.tokens_exceed_16_bits,
            ),
            None => keeps_no_token(d, q, self.input, uploads),
        }) && first_pass_whole(d, q, places, uploads)
        &&& host_words_arrive(d, q, places.parts@)
    }

    /// The writer belongs to this plan, and it may write for the plan.
    // verus-lint: allow(no-new-open-spec): the writer's parts and the plan's kind, which the check asks
    pub open spec fn for_plan(&self, p: ProposingPlan) -> bool {
        self.parts@ == p.places.parts@ && self.first@ == p.first && self.aside == p.aside
            && plain_plan(p)
    }
}

/// `ids_on`, decided.
fn check_ids_on(ids: &KvIds, t: &TableShape) -> (r: bool)
    ensures
        r ==> ids_on(*ids, t.den()),
{
    check_is_table(t, ids.block) && 0 <= ids.width && ids.width as u64 == t.width as u64
        && matches!(ids.kind, WordKindData::I32) && 0 < ids.cells && ids.cells <= u32::MAX as i64
        && ids.first.is_none()
}

/// `facts_placed`, decided: the plan is refused at the first fact that another page table decides.
/// The path's startup calls it, since it knows the tables.
pub fn check_facts_placed(us: &[BlockUpload], t: &TableShape) -> (r: Result<(), WriterFault>)
    ensures
        r is Ok ==> facts_placed(us@, t.den()),
{
    let mut x: usize = 0;
    while x < us.len()
        invariant
            x <= us@.len(),
            forall|y: int, i: int|
                0 <= y < x && 0 <= i < us@[y].from@.len() ==> (
                #[trigger] us@[y].from@[i] matches FactFrom::Table(ids) ==> ids_on(ids, t.den())),
        decreases us@.len() - x,
    {
        let from = us[x].from.as_slice();
        let mut i: usize = 0;
        while i < from.len()
            invariant
                x < us@.len() && i <= from@.len() && from@ == us@[x as int].from@,
                forall|k: int|
                    0 <= k < i ==> (#[trigger] from@[k] matches FactFrom::Table(ids) ==> ids_on(
                        ids,
                        t.den(),
                    )),
            decreases from@.len() - i,
        {
            if let FactFrom::Table(ids) = &from[i] {
                if !check_ids_on(ids, t) {
                    return Err(WriterFault::PageTable { unit: us[x].unit, fact: i });
                }
            }
            i += 1;
        }
        x += 1;
    }
    proof {
        reveal(facts_placed);
    }
    Ok(())
}

/// `first_tables_use_table`, decided: the first table whose reads go by another page table.
pub fn check_first_on(fs: &[FirstTable], t: &TableShape) -> (r: Result<(), WriterFault>)
    ensures
        r is Ok ==> first_tables_use_table(fs@, t.den()),
{
    let mut n: usize = 0;
    while n < fs.len()
        invariant
            n <= fs@.len() && forall|i: int|
                0 <= i < n ==> is_table(t.den(), (#[trigger] fs@[i]).pages) && fs@[i].width
                    == t.den().width,
        decreases fs@.len() - n,
    {
        if !check_is_table(t, fs[n].pages) || fs[n].width < 0 || fs[n].width as u64
            != t.width as u64 {
            return Err(WriterFault::FirstPositionsTable { table: n });
        }
        n += 1;
    }
    proof {
        reveal(first_tables_use_table);
    }
    Ok(())
}

/// Whether a copy of the list states a cache write's facts by the lengths `t`.
fn lengths_stated(us: &[BlockUpload], t: &TableAt) -> (r: bool)
    ensures
        r ==> exists|x: int, i: int| #[trigger] states_lengths(us@, x, i, *t),
{
    let mut x: usize = 0;
    while x < us.len()
        decreases us@.len() - x,
    {
        let from = us[x].from.as_slice();
        let mut i: usize = 0;
        while us[x].dev.0 == t.buf && i < from.len()
            invariant
                x < us@.len() && from@ == us@[x as int].from@,
            decreases from@.len() - i,
        {
            if let FactFrom::Table(ids) = &from[i] {
                if ids.lens.buf == t.buf && ids.lens.at == t.at {
                    assert(states_lengths(us@, x as int, i as int, *t));
                    return true;
                }
            }
            i += 1;
        }
        x += 1;
    }
    false
}

/// `first_uploaded`, decided. Refused: the first table that no copy fills, or whose reads end by
/// lengths of no pass.
fn check_first_uploaded(us: &[BlockUpload], fs: &[FirstTable]) -> (r: Result<(), usize>)
    ensures
        r is Ok ==> first_uploaded(us@, fs@),
{
    let mut n: usize = 0;
    while n < fs.len()
        invariant
            n <= fs@.len() && forall|i: int| 0 <= i < n ==> table_uploaded(us@, #[trigger] fs@[i]),
        decreases fs@.len() - n,
    {
        let mut x: usize = 0;
        while x < us.len() && us[x].dev.0 != fs[n].at.buf
            invariant
                n < fs@.len() && x <= us@.len(),
            decreases us@.len() - x,
        {
            x += 1;
        }
        if x == us.len() {
            return Err(n);
        }
        assert(us@[x as int].dev.0 == fs@[n as int].at.buf);
        if fs[n].ends.buf != fs[n].stored.buf || !lengths_stated(us, &fs[n].stored) {
            return Err(n);
        }
        assert(table_uploaded(us@, fs@[n as int])) by {
            reveal(table_uploaded);
        }
        n += 1;
    }
    proof {
        reveal(first_uploaded);
    }
    Ok(())
}

/// The copy that makes the table from the same words.
proof fn lemma_same_part(us: Seq<BlockUpload>, x0: int, t0: TableAt, t: TableAt) -> (y: int)
    requires
        is_copy_of_table(us, x0, t0, t),
    ensures
        0 <= y < us.len() && us[y].part == us[x0].part && us[y].dev.0 == t.buf && t.at == t0.at,
{
    reveal(is_copy_of_table);
    choose|y: int|
        0 <= y < us.len() && (#[trigger] us[y]).part == us[x0].part && us[y].dev.0 == t.buf
}

/// What `one_table_decides_text` asks, from the lengths `of.0` and the tables `of.2` that were
/// found, those of copy `of.1`.
proof fn lemma_first_from(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    us: Seq<BlockUpload>,
    t0: TableAt,
    wide: bool,
    of: (Seq<TableAt>, int, Seq<TableAt>),
)
    requires
        first_found(us, of.0) && held_tables(us, of.1, t0, of.2) && first_pass_held(
            d,
            q,
            input,
            of.0,
            of.2,
            wide,
        ),
    ensures
        one_table_decides_text(d, q, input, us, t0, wide),
{
    let (ts, x0, hs) = of;
    reveal(first_found);
    let at = choose|at: (int, int)| #[trigger] first_pass_lengths(us, at, ts);
    reveal(one_table_decides_text);
    assert(first_pass_lengths(us, at, ts) && held_tables(us, x0, t0, hs));
}

/// The table `t0` of copy `x0`, and the same words of the block on every GPU.
fn on_each_gpu(us: &[BlockUpload], x0: usize, t0: TableAt) -> (ts: Vec<TableAt>)
    requires
        x0 < us@.len(),
    ensures
        forall|t: TableAt| #[trigger]
            ts@.contains(t) <==> t == t0 || is_copy_of_table(us@, x0 as int, t0, t),
{
    let p = us[x0].part;
    let mut ts: Vec<TableAt> = Vec::new();
    ts.push(t0);
    let mut x: usize = 0;
    assert(ts@[0] == t0);
    while x < us.len()
        invariant
            x0 < us@.len() && p == us@[x0 as int].part && x <= us@.len() && ts@.contains(t0),
            forall|i: int|
                0 <= i < ts@.len() ==> (#[trigger] ts@[i]) == t0 || is_copy_of_table(
                    us@,
                    x0 as int,
                    t0,
                    ts@[i],
                ),
            forall|y: int|
                0 <= y < x && (#[trigger] us@[y]).part == p ==> ts@.contains(
                    TableAt { buf: us@[y].dev.0, at: t0.at },
                ),
        decreases us@.len() - x,
    {
        let u = &us[x];
        if u.part.buffer.0 == p.buffer.0 && u.part.start == p.start && u.part.end == p.end {
            let new = TableAt { buf: u.dev.0, at: t0.at };
            let ghost had = ts@;
            ts.push(new);
            proof {
                assert(us@[x as int].part == p);
                assert(is_copy_of_table(us@, x0 as int, t0, new)) by {
                    reveal(is_copy_of_table);
                    assert(us@[x as int].part == us@[x0 as int].part);
                }
                assert(ts@[had.len() as int] == new);
                assert forall|t: TableAt| #[trigger] had.contains(t) implies ts@.contains(t) by {
                    let i = had.index_of(t);
                    assert(ts@[i] == t);
                }
            }
        }
        x += 1;
    }
    proof {
        assert forall|t: TableAt|
            t == t0 || is_copy_of_table(us@, x0 as int, t0, t) implies #[trigger] ts@.contains(
            t,
        ) by {
            if t != t0 {
                let y = lemma_same_part(us@, x0 as int, t0, t);
                assert(t == TableAt { buf: us@[y].dev.0, at: t0.at });
            }
        }
    }
    ts
}

/// The lengths of the first pass, on each GPU; `None` where no copy states a fact of a cache write.
/// `Err`: the first such fact names lengths in a buffer that its copy does not fill.
fn first_lengths(us: &[BlockUpload]) -> (r: Result<Option<Vec<TableAt>>, ()>)
    ensures
        r matches Ok(Some(ts)) ==> first_found(us@, ts@),
        r matches Ok(None) ==> forall|x: int, i: int|
            0 <= x < us@.len() && 0 <= i < us@[x].from@.len() ==> !(
            #[trigger] us@[x].from@[i] is Table),
{
    let mut x: usize = 0;
    while x < us.len()
        invariant
            x <= us@.len() && forall|y: int, i: int|
                0 <= y < x && 0 <= i < us@[y].from@.len() ==> !(
                #[trigger] us@[y].from@[i] is Table),
        decreases us@.len() - x,
    {
        let from = us[x].from.as_slice();
        let mut i: usize = 0;
        while i < from.len()
            invariant
                x < us@.len() && from@ == us@[x as int].from@ && i <= from@.len() && forall|
                    y: int,
                    k: int,
                |
                    0 <= y < x && 0 <= k < us@[y].from@.len() ==> !(
                    #[trigger] us@[y].from@[k] is Table),
                forall|k: int| 0 <= k < i ==> !(#[trigger] from@[k] is Table),
            decreases from@.len() - i,
        {
            if let FactFrom::Table(ids) = &from[i] {
                if us[x].dev.0 != ids.lens.buf {
                    return Err(());
                }
                let ts = on_each_gpu(us, x, ids.lens);
                proof {
                    let at = (x as int, i as int);
                    assert(us@[at.0].from@[at.1] == from@[i as int]);
                    assert(first_pass_lengths(us@, at, ts@)) by {
                        reveal(first_pass_lengths);
                    }
                    reveal(first_found);
                }
                return Ok(Some(ts));
            }
            i += 1;
        }
        x += 1;
    }
    Ok(None)
}

/// `keeps_no_token`, decided.
fn check_keeps_no_token(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    us: &[BlockUpload],
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && proposes(*d, q as int),
    ensures
        r ==> keeps_no_token(*d, q as int, input, us@),
{
    match first_lengths(us) {
        Ok(Some(ts)) => {
            let ok = kept_before_tokens_x(d, q, input, ts.as_slice(), steps);
            proof {
                reveal(first_found);
                reveal(keeps_no_token);
            }
            ok
        },
        _ => false,
    }
}

/// `one_table_decides_text`, decided.
fn check_first_from(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    us: &[BlockUpload],
    t0: TableAt,
    wide: bool,
    steps: &mut u64,
) -> (r: Result<(), WriterFault>)
    requires
        q < d.plans@.len() && proposes(*d, q as int),
    ensures
        r is Ok ==> one_table_decides_text(*d, q as int, input, us@, t0, wide),
{
    let Ok(Some(ts)) = first_lengths(us) else {
        return Err(WriterFault::FirstPassLacks { unstored: None })
    };
    let mut x: usize = 0;
    while x < us.len() && us[x].dev.0 != t0.buf
        invariant
            x <= us@.len(),
        decreases us@.len() - x,
    {
        x += 1;
    }
    if x == us.len() {
        return Err(WriterFault::TokenTable { table: 0 });
    }
    let hs = on_each_gpu(us, x, t0);
    if let Err(at) = first_pass_held_x(d, q, input, ts.as_slice(), hs.as_slice(), wide, steps) {
        if !wide && first_pass_held_x(
            d,
            q,
            input,
            ts.as_slice(),
            hs.as_slice(),
            true,
            steps,
        ).is_ok() {
            return Err(WriterFault::NarrowTokens { unit: at.unit, event: at.event });
        }
        return Err(WriterFault::FirstTokens { unit: at.unit, event: at.event });
    }
    proof {
        assert(held_tables(us@, x as int, t0, hs@)) by {
            reveal(held_tables);
        }
        lemma_first_from(*d, q as int, input, us@, t0, wide, (ts@, x as int, hs@));
    }
    Ok(())
}

/// `host_words_arrive`, decided.
fn check_host_words(d: &DeploymentData, q: usize, places: &InvocationPlaces, steps: &mut u64) -> (r:
    Result<(), WriterFault>)
    requires
        q < d.plans@.len() && proposes(*d, q as int),
    ensures
        r is Ok ==> host_words_arrive(*d, q as int, places.parts@),
{
    let Some(hs) = host_reads_of(d, q, steps) else {
        return Err(WriterFault::HostWords { buffer: None })
    };
    let mut i: usize = 0;
    while i < hs.len()
        invariant
            i <= hs@.len() && host_reads(*d, q as int, hs@) && forall|k: int|
                0 <= k < i ==> part_of(places.parts@, #[trigger] hs@[k]),
        decreases hs@.len() - i,
    {
        if !check_is_part(places.parts.as_slice(), hs[i]) {
            return Err(WriterFault::HostWords { buffer: Some(BufferIx(hs[i])) });
        }
        i += 1;
    }
    proof {
        reveal(host_words_arrive);
        assert(host_reads(*d, q as int, hs@));
    }
    Ok(())
}

/// Where the table's word 0 lies in the block. `None`: no copy fills the table's buffer from there.
fn token_place(us: &[BlockUpload], t: TableAt) -> (r: Option<TokenPlace>)
    ensures
        r matches Some(p) ==> p.table == t && token_placed(us@, p),
{
    let mut x: usize = 0;
    while x < us.len()
        decreases us@.len() - x,
    {
        let u = &us[x];
        if u.dev.0 == t.buf && t.at >= 0 && t.at <= (usize::MAX / 8) as i64 {
            let byte = u.part.start.checked_add(t.at as usize * 4)?;
            if byte < u.part.end {
                let p = TokenPlace { table: t, byte };
                assert(token_placed(us@, p)) by {
                    reveal(token_placed);
                    assert(us@[x as int].dev.0 == p.table.buf);
                }
                return Some(p);
            }
        }
        x += 1;
    }
    None
}

/// `tokens_placed`, decided.
fn open_tokens(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    us: &[BlockUpload],
    steps: &mut u64,
) -> (r: Result<Vec<TokenPlace>, WriterFault>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(ts) ==> tokens_placed(*d, q as int, input, us@, ts@),
{
    let ts = match token_tables_of(d, q, input, steps) {
        Ok(ts) => ts,
        Err(at) => return Err(WriterFault::Tokens { unit: at.unit, event: at.event }),
    };
    let mut out: Vec<TokenPlace> = Vec::with_capacity(ts.len());
    let mut n: usize = 0;
    while n < ts.len()
        invariant
            n <= ts@.len() && out@.len() == n && forall|i: int|
                0 <= i < n ==> (#[trigger] out@[i]).table == ts@[i] && token_placed(us@, out@[i]),
        decreases ts@.len() - n,
    {
        match token_place(us, ts[n]) {
            Some(p) => out.push(p),
            None => return Err(WriterFault::TokenTable { table: n }),
        }
        n += 1;
    }
    proof {
        assert(tables_only(out@) =~= ts@);
        reveal(tokens_placed);
    }
    Ok(out)
}

/// **The writer of plan `q`'s blocks, made once when the session opens**, after its places
/// (`open_places`) and its uploads (`open_uploads`). `input` is the leaf by which the decode rule
/// gives a step its token; the plan's own tables of tokens are found by it (`token_tables`).
/// `tokens_exceed_16_bits`: the model has a token whose number needs more than 16 bits. Refused is
/// a plan
///
/// - that does not only propose;
/// - that reads what an earlier record left without a table that gives the first position to read
///   (`first_positions_of`), or whose table no copy fills;
/// - that reads host memory which neither it nor the block has written (`host_words_arrive`);
/// - that could take its tokens from two tables;
/// - that keeps cached positions and looks no token up in its block, unless those of its first pass
///   are written before it looks any up;
/// - that, before a cached position that its first pass keeps is written, looks a token up
///   elsewhere than in its first table. If `tokens_exceed_16_bits` is false and only 16-bit numbers
///   beside that table are at fault, the refusal has a name of its own;
/// - whose first pass leaves out a buffer in which some proposing plan keeps cached positions, or
///   does not store there all that such a plan's write does (`first_pass_fills`).
///
/// Whether its copies state a fact that the engine's block table does not decide is asked where the
/// tables are known (`check_facts_placed`).
pub fn open_plain_writer(
    d: &DeploymentData,
    q: usize,
    places: &InvocationPlaces,
    us: &[BlockUpload],
    input: NodeIx,
    wide: bool,
    steps: &mut u64,
) -> (r: Result<ProposingPlanWriter, WriterFault>)
    requires
        q < d.plans@.len(),
        uploads_opened(*d, q as int, *places, us@),
    ensures
        r matches Ok(w) ==> w.writes_for(*d, q as int, *places, us@) && w.input == input
            && w.tokens_exceed_16_bits == wide,
{
    if !proposes_x(d, q, steps) {
        return Err(WriterFault::Serves);
    }
    let (first, aside) = match first_positions_of(d, q, steps) {
        Ok(k) => (k.first, k.aside),
        Err(at) => return Err(
            WriterFault::NoFirstPosition { unit: at.unit, event: at.event, read: at.read },
        ),
    };
    if let Err(table) = check_first_uploaded(us, first.as_slice()) {
        return Err(WriterFault::FirstPositionsTable { table });
    }
    check_host_words(d, q, places, steps)?;
    let tokens = open_tokens(d, q, input, us, steps)?;
    // What stays of a pass is made of its tokens, so the session has to be able to compare them
    // with the text; or it is made before any token is looked up. The second is asked first: a plan
    // of that kind may still have a table of tokens, that of a later pass. A plan can keep cached
    // positions and read none, so both are asked for: the tables it reads by and those it writes
    // by.
    let mut kept_from: Option<TokenPlace> = None;
    if (!first.is_empty() || !places.cells.is_empty()) && !check_keeps_no_token(
        d,
        q,
        input,
        us,
        steps,
    ) {
        if tokens.is_empty() {
            return Err(WriterFault::NoTokens);
        }
        check_first_from(d, q, input, us, tokens[0].table, wide, steps)?;
        kept_from = Some(tokens[0]);
    }
    match first_lengths(us) {
        Ok(Some(ts)) => if let Err(unstored) = first_pass_fills_x(d, q, ts.as_slice(), steps) {
            return Err(WriterFault::FirstPassLacks { unstored: Some(unstored) });
        },
        // The session would accept batched requests for its passes, and nothing would say what the
        // first one stores.
        Err(()) => return Err(WriterFault::FirstPassLacks { unstored: None }),
        Ok(None) => if !places.cells.is_empty() {
            return Err(WriterFault::FirstPassLacks { unstored: None });
        },
    }
    proof {
        reveal(first_found);
        reveal(first_pass_whole);
    }
    let mut parts: Vec<InboxPart> = Vec::new();
    let mut i: usize = 0;
    while i < places.parts.len()
        invariant
            i <= places.parts@.len() && parts@ == places.parts@.take(i as int),
        decreases places.parts@.len() - i,
    {
        parts.push(places.parts[i]);
        proof {
            assert(parts@ =~= places.parts@.take(i + 1));
        }
        i += 1;
    }
    proof {
        assert(places.parts@.take(places.parts@.len() as int) =~= places.parts@);
        reveal(ProposingPlanWriter::writes_for);
    }
    Ok(
        ProposingPlanWriter {
            parts,
            first,
            aside,
            input,
            tokens,
            first_pass_tokens: kept_from,
            tokens_exceed_16_bits: wide,
        },
    )
}

/// The part that holds byte `at` of the block, if it goes to `b`: its place in the list and the
/// byte after its last.
fn part_with(parts: &[InboxPart], b: BufferIx, at: usize) -> (r: Option<(usize, usize)>)
    ensures
        r matches Some((j, end)) ==> j < parts@.len() && parts@[j as int].buffer == b
            && parts@[j as int].start <= at < end && end == parts@[j as int].end,
{
    let mut i: usize = 0;
    while i < parts.len()
        decreases parts@.len() - i,
    {
        let p = &parts[i];
        if p.buffer.0 == b.0 && p.start <= at && at < p.end {
            return Some((i, p.end));
        }
        i += 1;
    }
    None
}

/// Fills `block`, whatever it held, with the words of `runs`, each run where the one before it
/// ended. A refusal gives the block back; its contents are then not to be used. Refused: a run that
/// leaves the part of its buffer, a number that does not fit its word, and runs that end before the
/// block does. So no byte goes out that the caller did not give.
pub fn write_plain(w: &ProposingPlanWriter, runs: &[PlainRun<'_>], block: Vec<u8>) -> (r: Result<
    Vec<u8>,
    (WriteFault, Vec<u8>),
>)
    ensures
        r matches Ok(b) ==> words_placed(b@, runs@) && runs_inside(w.parts@, runs@),
{
    let mut block = block;
    let len = if w.parts.is_empty() {
        0
    } else {
        w.parts[w.parts.len() - 1].end
    };
    block.clear();
    block.resize(len, 0);
    let mut at: usize = 0;
    let mut k: usize = 0;
    proof {
        reveal(words_written_below);
        reveal(runs_inside);
    }
    while k < runs.len()
        invariant
            k <= runs@.len() && at <= block@.len() && block@.len() == len,
            at == runs_bytes(runs@, k as int),
            words_written_below(block@, runs@, k as int, 0),
            forall|x: int|
                0 <= x < k && (#[trigger] runs@[x]).words@.len() > 0 ==> exists|j: int|
                    0 <= j < w.parts@.len() && #[trigger] run_in(w.parts@[j], runs@, x),
        decreases runs@.len() - k,
    {
        let run = &runs[k];
        let width = kind_width(&run.kind) as usize;
        if !run.words.is_empty() {
            let (part, end) = match part_with(w.parts.as_slice(), run.buffer, at) {
                Some((part, end)) if end <= len && run.words.len() <= (end - at) / width => (
                    part,
                    end,
                ),
                _ => return Err((WriteFault::Run { run: k, at }, block)),
            };
            let mut i: usize = 0;
            while i < run.words.len()
                invariant
                    k < runs@.len() && *run == runs@[k as int] && i <= run.words@.len(),
                    at <= end <= len && block@.len() == len,
                    0 < width && width == word_width(run.kind.den()),
                    at == word_place(runs@, k as int, i as int),
                    part < w.parts@.len() && w.parts@[part as int].buffer == run.buffer
                        && w.parts@[part as int].end == end,
                    w.parts@[part as int].start <= runs_bytes(runs@, k as int),
                    words_written_below(block@, runs@, k as int, i as int),
                decreases run.words@.len() - i,
            {
                if end - at < width {
                    return Err((WriteFault::Run { run: k, at }, block));
                }
                let ghost before = block@;
                if let Err(e) = write_word(block.as_mut_slice(), at, run.kind, run.words[i]) {
                    return Err((e, block));
                }
                proof {
                    lemma_word_next(before, block@, runs@, k as int, i as int);
                    lemma_mul_is_distributive_add_other_way(width as int, i as int, 1);
                }
                at += width;
                i += 1;
            }
            assert(run_in(w.parts@[part as int], runs@, k as int));
        }
        proof {
            lemma_run_next(block@, runs@, k as int);
        }
        k += 1;
    }
    if at < len {
        return Err((WriteFault::Missing { at }, block));
    }
    proof {
        reveal(words_written_below);
        reveal(words_placed);
        reveal(runs_inside);
    }
    Ok(block)
}

} // verus!
#[cfg(test)]
#[path = "plain_tests.rs"]
mod tests;
