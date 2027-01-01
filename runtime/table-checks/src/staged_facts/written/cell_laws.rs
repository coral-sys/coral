//! **The laws of a store's starts, lengths and cells** ([`cell_laws`], [`cell_once`]): what the
//! facts of every plan ask of these three tables, each proved for whatever a record writes into
//! them (`cells_known`).
//!
//! With `S` the starts, `L` the lengths and `C` the cells: the starts are a table of starts
//! (`start_laws`, read through `cell_starts`), and the tables have room for all the record's
//! steps. The length of a batched request is at least its number of steps. A step's cell lies in
//! the pool, no two steps have the same one, and a batch token after the last step has none.
use super::super::record_params::ParamNames;
use super::super::record_writer::CellsWritePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{
    BatchPages, cached_position_of_step, lemma_next_tokens, lemma_steps_inside, slots_say,
    tokens_before, lens_say, slot_words_say, words_say,
};
#[cfg(verus_keep_ghost)]
use super::super::{
    cell_facts::lemma_request_of_token, owned_rows::ways_whole, record_picks::output_count_before,
};
#[cfg(verus_keep_ghost)]
use super::cells::{cells_of, lemma_starts_rise, write_room};
#[cfg(verus_keep_ghost)]
use super::laws::{
    counts, names_param_of, law_holds, line_fits, line_true, line_value, once_holds, place_fits,
    place_word, sum_value, words_value,
};
use super::laws::{IndexedLaw, IndexedWordSum, DistinctLaw, WordPlace, IndexSum};
use super::list_laws::StartsAt;
use super::start_laws::{start_law, StartLaw, StartsPlan};
#[cfg(verus_keep_ghost)]
use super::start_laws::{
    lemma_request_adds, lemma_start_at, requests_short, start_law_of, start_place, starts_known,
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of, word_of};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::per_gpu_counts_hold;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_cell_in_rows, lemma_neg_terms};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::lemma_mod_bound, mul::lemma_mul_basics};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative};
use vstd::prelude::*;

verus! {

/// What verified startup knows of a plan's store of pages, and what it asks of those who make the
/// batch.
#[derive(Clone, Copy)]
pub struct CellPlan {
    /// Where the tables go.
    pub w: CellsWritePlan,
    /// Which parameter is which count.
    pub names: ParamNames,
    /// How many parameters the plan has.
    pub params: usize,
    /// The parameter that counts the pool's pages.
    pub pool: u64,
    /// The most steps that a batched request runs.
    pub most_steps: u32,
    /// The longest text that a request may have.
    pub most_len: u32,
    /// Each batched request of the plan runs exactly one step, so its start is its own batch index.
    pub one_step: bool,
}

/// The parameters count the batch: its steps, its batched requests, its outputs, and each GPU's own
/// batch tokens.
#[verifier::opaque]
pub open spec fn counted(params: Seq<i64>, names: ParamNames, batch: Batch) -> bool {
    let n = batch.requests@.len() as int;
    &&& names.steps < params.len() ==> params[names.steps as int] == tokens_before(batch, n)
    &&& names.batched_requests < params.len() ==> params[names.batched_requests as int] == n
    &&& names.picks < params.len() ==> params[names.picks as int] == output_count_before(batch, n)
    &&& per_gpu_counts_hold(
        names.per_gpu_counts,
        names.each as int,
        ints_den(params),
        tokens_before(batch, n),
    )
}

/// The page that step `i` of batched request `s` lies in, by its number in the request.
// verus-lint: allow(no-new-open-spec): one division
pub open spec fn page_of(batch: Batch, cells: int, s: int, i: int) -> int {
    (batch.requests@[s].old + i) / cells
}

/// Batched request `s` runs step `i`.
// verus-lint: allow(no-new-open-spec): two ranges
pub open spec fn runs(batch: Batch, s: int, i: int) -> bool {
    0 <= s < batch.requests@.len() && 0 <= i < batch.requests@[s].count
}

/// **Each step writes a cell of a page of the pool, and no two steps write the same one.** The
/// owner of the pages gives it.
#[verifier::opaque]
pub open spec fn cells_own(u: BatchPages, batch: Batch, cells: int, pool: int) -> bool {
    &&& forall|s: int, i: int| #[trigger]
        runs(batch, s, i) ==> 0 <= u.page_at(s, page_of(batch, cells, s, i)) < pool
    &&& forall|s: int, i: int, x: int, j: int| #[trigger]
        runs(batch, s, i) && #[trigger] runs(batch, x, j) && (s != x || i != j)
            ==> cached_position_of_step(u, s, batch.requests@[s], cells, i)
            != cached_position_of_step(u, x, batch.requests@[x], cells, j)
}

/// **What those who make the batch give for a store's laws**: the batch fits the tables and is
/// within what the plan's facts allow, the plan's parameters count it, and each step has a cell of
/// its own.
#[verifier::opaque]
pub open spec fn cells_given(k: CellPlan, params: Seq<i64>, u: BatchPages, batch: Batch) -> bool {
    let n = batch.requests@.len() as int;
    &&& counted(params, k.names, batch) && params.len() == k.params
    &&& n <= k.w.requests && tokens_before(batch, n) <= k.w.tokens && k.w.cells > 0
    &&& forall|s: int|
        0 <= s < n ==> (#[trigger] batch.requests@[s]).count <= k.most_steps
            && batch.requests@[s].old + batch.requests@[s].count <= k.most_len
    &&& k.one_step ==> forall|s: int| 0 <= s < n ==> (#[trigger] batch.requests@[s]).count == 1
    &&& k.pool < params.len() ==> cells_own(
        u,
        batch,
        k.w.cells as int,
        params[k.pool as int] as int,
    )
    &&& ways_whole(batch, k.w.cells as int)
}

/// **What a record wrote into the three tables, and what its owners gave.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn cells_known(
    k: CellPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    u: BatchPages,
    batch: Batch,
) -> bool {
    words_say(cells_of(b, k.w), u, batch, write_room(k.w)) && cells_given(k, params, u, batch)
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn cell_law(k: CellPlan, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
        cells_known(k, b, params, u, batch) ==> law_holds(b, params, l)
}

/// `o` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn cell_once_law(k: CellPlan, o: DistinctLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
        cells_known(k, b, params, u, batch) ==> once_holds(b, params, o)
}

// ---------------------------------------------------------------- The three tables' words
/// The sum that is the number `c`.
pub(super) fn just(c: i64) -> (s: IndexSum)
    ensures
        s == (IndexSum { c, d: 0, by: None }),
{
    IndexSum { c, d: 0, by: None }
}

/// The sum of the row's number and `c`.
pub(super) fn request_and(c: i64) -> (s: IndexSum)
    ensures
        s == (IndexSum { c, d: 1, by: None }),
{
    IndexSum { c, d: 1, by: None }
}

/// The sum of `k` times parameter `p` and `c`.
pub(super) fn times(c: i64, k: i64, p: u64) -> (s: IndexSum)
    ensures
        s == (IndexSum { c, d: 0, by: Some((k, p)) }),
{
    IndexSum { c, d: 0, by: Some((k, p)) }
}

/// The length with index `at`.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn len_at(k: CellPlan, at: IndexSum) -> WordPlace {
    WordPlace { from: k.w.lens_at, kind: k.w.kind, room: k.w.requests, at }
}

/// The cell with index `at`.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn cell_at(k: CellPlan, at: IndexSum) -> WordPlace {
    WordPlace { from: k.w.slots_at, kind: k.w.slot_kind, room: k.w.tokens, at }
}

/// The value of a sum at row `d`, where the row counts once or not at all. The value of the
/// parameter's part is also given for the factors 1 and -1.
pub(super) proof fn lemma_sum(s: IndexSum, params: Seq<i64>, d: int)
    ensures
        s.d == 1 ==> sum_value(s, params, d) == s.c + d + super::laws::by_value(params, s.by),
        s.d == 0 ==> sum_value(s, params, d) == s.c + super::laws::by_value(params, s.by),
        s.by is Some && s.by->Some_0.0 == 1 ==> super::laws::by_value(params, s.by)
            == params[s.by->Some_0.1 as int],
        s.by is Some && s.by->Some_0.0 == -1 ==> super::laws::by_value(params, s.by)
            == -params[s.by->Some_0.1 as int],
{
    lemma_mul_basics(d);
    if let Some(k) = s.by {
        let x = params[k.1 as int] as int;
        lemma_mul_basics(x);
        lemma_neg_terms(0, 0, 0, x);
    }
}

/// The value of a line of one, two or three words, each with the factor 1 or -1.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_line(b: Seq<u8>, params: Seq<i64>, l: IndexedWordSum, d: int)
    requires
        1 <= l.words@.len() <= 3,
        names_param_of(params, l.sum.by),
        forall|i: int|
            0 <= i < l.words@.len() ==> place_fits(params, (#[trigger] l.words@[i]).1, d) && (
            l.words@[i].0 == 1 || l.words@[i].0 == -1),
    ensures
        line_fits(params, l, d),
        ({
            let w = |i: int|
                if i >= l.words@.len() {
                    0
                } else if l.words@[i].0 == 1 {
                    place_word(b, params, l.words@[i].1, d)
                } else {
                    -place_word(b, params, l.words@[i].1, d)
                };
            line_value(b, params, l, d) == sum_value(l.sum, params, d) + w(0) + w(1) + w(2)
        }),
{
    reveal(line_fits);
    reveal_with_fuel(words_value, 4);
    let ws = l.words@;
    let (x, y, z) = (
        place_word(b, params, ws[0].1, d),
        place_word(b, params, ws[1].1, d),
        place_word(b, params, ws[2].1, d),
    );
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_mul_basics(z);
    lemma_neg_terms(0, 0, 0, x);
    lemma_neg_terms(0, 0, 0, y);
    lemma_neg_terms(0, 0, 0, z);
}

/// The store's starts, as a table of starts: no batched request runs more than `most_steps` steps.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn cell_starts(k: CellPlan) -> StartsPlan {
    let at = StartsAt { at: k.w.starts_at, kind: k.w.kind, requests: k.w.requests };
    StartsPlan { at, names: k.names, params: k.params, all_run: false, short: Some(k.most_steps) }
}

/// What a record wrote into the store's starts is what it wrote into a table of starts.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_cell_starts(k: CellPlan, b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch)
    requires
        cells_known(k, b, params, u, batch),
    ensures
        starts_known(cell_starts(k), b, params, batch),
{
    reveal(cells_known);
    reveal(cells_given);
    reveal(words_say);
    reveal(requests_short);
    reveal(starts_known);
}

/// A law of the store's starts as a table of starts is a law of the store.
proof fn lemma_cell_law(k: CellPlan, l: IndexedLaw)
    requires
        start_law_of(cell_starts(k), l),
    ensures
        cell_law(k, l),
{
    reveal(start_law_of);
    reveal(cell_law);
    assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
        cells_known(k, b, params, u, batch) implies law_holds(b, params, l) by {
        lemma_cell_starts(k, b, params, u, batch);
        assert(starts_known(cell_starts(k), b, params, batch));
    }
}

/// The law `x` of the store's starts.
pub(super) fn starts_law(k: &CellPlan, x: StartLaw, live: bool) -> (l: IndexedLaw)
    requires
        k.w.requests < u32::MAX,
        live ==> k.names.batched_requests < k.params,
        (x is Below || x is Last || x is LastMost) ==> k.names.steps < k.params,
        !(x is Runs),
    ensures
        cell_law(*k, l),
{
    let at = StartsAt { at: k.w.starts_at, kind: k.w.kind, requests: k.w.requests };
    let s = StartsPlan {
        at,
        names: k.names,
        params: k.params,
        all_run: false,
        short: Some(k.most_steps),
    };
    let l = start_law(&s, x, live);
    proof {
        lemma_cell_law(*k, l);
    }
    l
}

/// The length of batched request `d`, or 0 after the last one.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_len(k: CellPlan, b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch, d: int)
    requires
        cells_known(k, b, params, u, batch),
        0 <= d < k.w.requests,
    ensures
        ({
            let at = IndexSum { c: 0, d: 1, by: None };
            &&& place_fits(params, len_at(k, at), d)
            &&& place_word(b, params, len_at(k, at), d) == if d < batch.requests@.len() {
                batch.requests@[d].old + batch.requests@[d].count
            } else {
                0
            }
        }),
{
    reveal(cells_known);
    reveal(cells_given);
    lemma_words_of(b, column_at(k.w.lens_at, k.w.kind, k.w.requests as int));
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    lemma_sum(IndexSum { c: 0, d: 1, by: None }, params, d);
    assert(cells_of(b, k.w).lens[d] == word_of(
        b,
        column_at(k.w.lens_at, k.w.kind, k.w.requests as int),
        d,
    ));
    assert(word_of(b, column_at(k.w.lens_at, k.w.kind, k.w.requests as int), d) == if d
        < batch.requests@.len() {
        batch.requests@[d].old + batch.requests@[d].count
    } else {
        0
    });
}

// ---------------------------------------------------------------- The laws of the rows
/// Which law of one batched request it is. `d` is its batch index.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RequestLaw {
    /// `L[d] >= 0`.
    Length,
    /// `most_len - L[d] >= 0`.
    Longest,
    /// `L[d] - S[d + 1] + S[d] >= 0`: the steps of a batched request are the last ones of its text.
    Holds,
}

/// `l` is the line of the law `x`.
#[verifier::opaque]
pub open spec fn request_line(k: CellPlan, x: RequestLaw, l: IndexedWordSum) -> bool {
    let (zero, here, next) = (
        IndexSum { c: 0, d: 0, by: None },
        IndexSum { c: 0, d: 1, by: None },
        IndexSum { c: 1, d: 1, by: None },
    );
    let start = |at: IndexSum| start_place(cell_starts(k), at);
    match x {
        RequestLaw::Length => l.sum == zero && l.words@ =~= seq![(1i64, len_at(k, here))],
        RequestLaw::Longest => l.sum == (IndexSum { c: k.most_len as i64, ..zero }) && l.words@
            =~= seq![(-1i64, len_at(k, here))],
        RequestLaw::Holds => l.sum == zero && l.words@ =~= seq![
            (1i64, len_at(k, here)),
            (-1i64, start(next)),
            (1i64, start(here)),
        ],
    }
}

/// The law is true for every batched request that the plan has room for, live or not.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_request_law(
    k: CellPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    u: BatchPages,
    batch: Batch,
    x: (RequestLaw, IndexedWordSum, int),
)
    requires
        cells_known(k, b, params, u, batch) && request_line(k, x.0, x.1),
        0 <= x.2 < k.w.requests < u32::MAX,
    ensures
        line_true(b, params, x.1, x.2),
{
    reveal(request_line);
    let (l, d) = (x.1, x.2);
    let (here, next) = (IndexSum { c: 0, d: 1, by: None }, IndexSum { c: 1, d: 1, by: None });
    lemma_sum(here, params, d);
    lemma_sum(next, params, d);
    lemma_sum(l.sum, params, d);
    lemma_cell_starts(k, b, params, u, batch);
    lemma_start_at(cell_starts(k), b, params, batch, (here, d));
    lemma_start_at(cell_starts(k), b, params, batch, (next, d));
    lemma_len(k, b, params, u, batch, d);
    lemma_request_adds(batch, d);
    assert(d < batch.requests@.len() ==> batch.requests@[d].old + batch.requests@[d].count
        <= k.most_len) by {
        reveal(cells_known);
        reveal(cells_given);
    }
    lemma_line(b, params, l, d);
}

/// The law `x` for every batched request that the plan has room for, or for the live ones (`live`).
pub fn request_law(k: &CellPlan, x: RequestLaw, live: bool) -> (l: IndexedLaw)
    requires
        k.w.requests < u32::MAX,
        live ==> k.names.batched_requests < k.params,
    ensures
        cell_law(*k, l),
{
    let start = |at: IndexSum| -> (p: WordPlace)
        ensures
            p == start_place(cell_starts(*k), at),
        { WordPlace { from: k.w.starts_at, kind: k.w.kind, room: k.w.requests + 1, at } };
    let len = WordPlace {
        from: k.w.lens_at,
        kind: k.w.kind,
        room: k.w.requests,
        at: request_and(0),
    };
    let line = match x {
        RequestLaw::Length => IndexedWordSum { sum: just(0), words: vec![(1, len)] },
        RequestLaw::Longest => IndexedWordSum {
            sum: just(k.most_len as i64),
            words: vec![(-1, len)],
        },
        RequestLaw::Holds => IndexedWordSum {
            sum: just(0),
            words: vec![(1, len), (-1, start(request_and(1))), (1, start(request_and(0)))],
        },
    };
    let bound = if live {
        times(0, 1, k.names.batched_requests)
    } else {
        just(k.w.requests as i64)
    };
    let l = IndexedLaw { count: bound, line };
    proof {
        assert(request_line(*k, x, l.line)) by {
            reveal(request_line);
        }
        reveal(cell_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            cells_known(*k, b, params, u, batch) implies law_holds(b, params, l) by {
            assert(params.len() == k.params && sum_value(l.count, params, 0) <= k.w.requests) by {
                reveal(cells_known);
                reveal(cells_given);
                reveal(counted);
                lemma_sum(l.count, params, 0);
            }
            reveal(law_holds);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
                b,
                params,
                l.line,
                d,
            ) by {
                lemma_request_law(*k, b, params, u, batch, (x, l.line, d));
            }
        }
    }
    l
}

/// Every start of the table lies between 0 and the number of rows that the store's table has room
/// for.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_any_start(
    k: CellPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    u: BatchPages,
    batch: Batch,
    d: int,
)
    requires
        cells_known(k, b, params, u, batch) && 0 <= d <= k.w.requests && 0 < k.w.requests
            < u32::MAX,
    ensures
        0 <= tokens_before(batch, d) <= k.w.tokens,
{
    assert(tokens_before(batch, batch.requests@.len() as int) <= k.w.tokens) by {
        reveal(cells_known);
        reveal(cells_given);
    }
    let at = if d > 0 {
        d - 1
    } else {
        0
    };
    lemma_request_adds(batch, at);
}

/// The law of every start of the table, live or not and the one after the last too: it is not below
/// 0, or (`most`) not above the number of rows that the store's table has room for.
pub fn any_start_law(k: &CellPlan, most: bool) -> (l: IndexedLaw)
    requires
        0 < k.w.requests < u32::MAX,
    ensures
        cell_law(*k, l),
{
    let (sum, s) = if most {
        (just(k.w.tokens as i64), -1i64)
    } else {
        (just(0), 1i64)
    };
    let l = IndexedLaw {
        count: just(k.w.requests as i64 + 1),
        line: IndexedWordSum {
            sum,
            words:
                vec![(s, WordPlace { from: k.w.starts_at, kind: k.w.kind, room: k.w.requests + 1, at: request_and(0) })],
        },
    };
    proof {
        reveal(cell_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            cells_known(*k, b, params, u, batch) implies law_holds(b, params, l) by {
            reveal(law_holds);
            lemma_sum(l.count, params, 0);
            lemma_cell_starts(*k, b, params, u, batch);
            let here = IndexSum { c: 0, d: 1, by: None };
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
                b,
                params,
                l.line,
                d,
            ) by {
                lemma_sum(here, params, d);
                lemma_sum(l.line.sum, params, d);
                lemma_start_at(cell_starts(*k), b, params, batch, (here, d));
                lemma_any_start(*k, b, params, u, batch, d);
                lemma_line(b, params, l.line, d);
            }
        }
    }
    l
}

/// Where each batched request runs one step, batched request `d` starts at step `d`.
proof fn lemma_one_each(batch: Batch, d: int)
    requires
        0 <= d <= batch.requests@.len(),
        forall|s: int|
            0 <= s < batch.requests@.len() ==> (#[trigger] batch.requests@[s]).count == 1,
    ensures
        tokens_before(batch, d) == d,
    decreases d,
{
    lemma_starts_rise(batch, 0, d);
    if d > 0 {
        lemma_one_each(batch, d - 1);
        lemma_next_tokens(batch, d - 1);
    }
}

/// The start of batched request `d` is not below `d` (`up`), or not above it, for the live ones and
/// the one after them.
pub fn one_law(k: &CellPlan, up: bool) -> (l: IndexedLaw)
    requires
        k.one_step && k.names.steps < k.params && k.w.requests < u32::MAX,
    ensures
        cell_law(*k, l),
{
    let (d, s) = if up {
        (-1i64, 1i64)
    } else {
        (1, -1)
    };
    let here = request_and(0);
    let l = IndexedLaw {
        count: IndexSum { c: 1, d: 0, by: Some((1, k.names.steps)) },
        line: IndexedWordSum {
            sum: IndexSum { c: 0, d, by: None },
            words:
                vec![(s, WordPlace { from: k.w.starts_at, kind: k.w.kind, room: k.w.requests + 1, at: here })],
        },
    };
    proof {
        reveal(cell_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            cells_known(*k, b, params, u, batch) implies law_holds(b, params, l) by {
            let n = batch.requests@.len() as int;
            assert(params.len() == k.params && n <= k.w.requests && params[k.names.steps as int]
                == tokens_before(batch, n) && forall|s: int|
                0 <= s < n ==> (#[trigger] batch.requests@[s]).count == 1) by {
                reveal(cells_known);
                reveal(cells_given);
                reveal(counted);
            }
            lemma_one_each(batch, n);
            lemma_cell_starts(*k, b, params, u, batch);
            reveal(law_holds);
            lemma_sum(l.count, params, 0);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
                b,
                params,
                l.line,
                d,
            ) by {
                lemma_sum(here, params, d);
                lemma_start_at(cell_starts(*k), b, params, batch, (here, d));
                lemma_one_each(batch, d);
                lemma_mul_basics(d);
                lemma_neg_terms(0, 0, 0, d);
                lemma_line(b, params, l.line, d);
            }
        }
    }
    l
}

// ---------------------------------------------------------------- The laws of the cells
/// Batch token `d` is step `at.1` of batched request `at.0`, and has that step's cell.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_cell(
    k: CellPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    u: BatchPages,
    batch: Batch,
    d: int,
) -> (at: (int, int))
    requires
        cells_known(k, b, params, u, batch),
        0 <= d < tokens_before(batch, batch.requests@.len() as int),
    ensures
        runs(batch, at.0, at.1) && d == tokens_before(batch, at.0) + at.1,
        ({
            let here = IndexSum { c: 0, d: 1, by: None };
            &&& place_fits(params, cell_at(k, here), d)
            &&& place_word(b, params, cell_at(k, here), d) == u.page_at(
                at.0,
                page_of(batch, k.w.cells as int, at.0, at.1),
            ) * k.w.cells + (batch.requests@[at.0].old + at.1) % (k.w.cells as int)
        }),
{
    let s = lemma_request_of_token(batch, batch.requests@.len() as int, d);
    let i = d - tokens_before(batch, s);
    reveal(cells_known);
    reveal(cells_given);
    lemma_words_of(b, column_at(k.w.slots_at, k.w.slot_kind, k.w.tokens as int));
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    lemma_sum(IndexSum { c: 0, d: 1, by: None }, params, d);
    assert(slots_say(
        cells_of(b, k.w).slots,
        u,
        batch,
        k.w.cells as int,
        s,
        batch.requests@[s].count as int,
    ));
    reveal(slots_say);
    lemma_steps_inside(batch, s, i);
    let c = cached_position_of_step(u, s, batch.requests@[s], k.w.cells as int, i);
    assert(word_of(
        b,
        column_at(k.w.slots_at, k.w.slot_kind, k.w.tokens as int),
        tokens_before(batch, s) + i,
    ) == c);
    (s, i)
}

/// The cells of the record's steps lie in the pool: `cells x pool - 1 - C[d] >= 0` at each of them,
/// and `C[d] >= 0`.
pub fn cell_most_law(k: &CellPlan, low: bool) -> (l: IndexedLaw)
    requires
        k.names.steps < k.params && k.pool < k.params,
    ensures
        cell_law(*k, l),
{
    let cell = WordPlace {
        from: k.w.slots_at,
        kind: k.w.slot_kind,
        room: k.w.tokens,
        at: request_and(0),
    };
    let (sum, s) = if low {
        (just(0), 1i64)
    } else {
        (times(-1, k.w.cells as i64, k.pool), -1i64)
    };
    let l = IndexedLaw {
        count: times(0, 1, k.names.steps),
        line: IndexedWordSum { sum, words: vec![(s, cell)] },
    };
    proof {
        reveal(cell_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            cells_known(*k, b, params, u, batch) implies law_holds(b, params, l) by {
            let n = batch.requests@.len() as int;
            assert(params.len() == k.params && params[k.names.steps as int] == tokens_before(
                batch,
                n,
            ) && k.w.cells > 0) by {
                reveal(cells_known);
                reveal(cells_given);
                reveal(counted);
            }
            reveal(law_holds);
            lemma_sum(l.count, params, 0);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
                b,
                params,
                l.line,
                d,
            ) by {
                let at = lemma_cell(*k, b, params, u, batch, d);
                let (cells, pool) = (k.w.cells as int, params[k.pool as int] as int);
                let page = u.page_at(at.0, page_of(batch, cells, at.0, at.1));
                assert(0 <= page < pool) by {
                    reveal(cells_known);
                    reveal(cells_given);
                    reveal(cells_own);
                }
                lemma_cell_in_rows(cells, pool, pool * cells, 1, page, 0);
                lemma_mod_bound(batch.requests@[at.0].old + at.1, cells);
                lemma_mul_is_commutative(cells, page);
                lemma_mul_is_commutative(pool, cells);
                lemma_sum(l.line.sum, params, d);
                lemma_line(b, params, l.line, d);
            }
        }
    }
    l
}

/// After the last step no batch token has a cell: `-1 - C[d + steps] >= 0` for each of the
/// remaining batch tokens that the plan has room for.
fn cell_none_law(k: &CellPlan) -> (l: IndexedLaw)
    requires
        k.names.steps < k.params,
    ensures
        cell_law(*k, l),
{
    let p = k.names.steps;
    let at = IndexSum { c: 0, d: 1, by: Some((1, p)) };
    let l = IndexedLaw {
        count: times(k.w.tokens as i64, -1, p),
        line: IndexedWordSum {
            sum: just(-1),
            words:
                vec![(-1, WordPlace { from: k.w.slots_at, kind: k.w.slot_kind, room: k.w.tokens, at })],
        },
    };
    proof {
        reveal(cell_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            cells_known(*k, b, params, u, batch) implies law_holds(b, params, l) by {
            let n = batch.requests@.len() as int;
            reveal(cells_known);
            reveal(cells_given);
            reveal(counted);
            reveal(law_holds);
            lemma_starts_rise(batch, 0, n);
            lemma_sum(l.count, params, 0);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
                b,
                params,
                l.line,
                d,
            ) by {
                lemma_sum(at, params, d);
                lemma_sum(l.line.sum, params, d);
                let x = tokens_before(batch, n) + d;
                assert(word_of(b, column_at(k.w.slots_at, k.w.slot_kind, k.w.tokens as int), x)
                    == -1) by {
                    lemma_words_of(b, column_at(k.w.slots_at, k.w.slot_kind, k.w.tokens as int));
                    reveal(words_say);
                    reveal(lens_say);
                    reveal(slot_words_say);
                    assert(cells_of(b, k.w).slots[x] == -1);
                }
                lemma_line(b, params, l.line, d);
            }
        }
    }
    l
}

/// Two different steps of a record have different cells.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_cells_differ(
    k: CellPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    u: BatchPages,
    batch: Batch,
    x: (int, int),
)
    requires
        cells_known(k, b, params, u, batch) && k.pool < params.len(),
        0 <= x.0 < tokens_before(batch, batch.requests@.len() as int) && 0 <= x.1 < tokens_before(
            batch,
            batch.requests@.len() as int,
        ) && x.0 != x.1,
    ensures
        place_word(b, params, cell_at(k, IndexSum { c: 0, d: 1, by: None }), x.0) != place_word(
            b,
            params,
            cell_at(k, IndexSum { c: 0, d: 1, by: None }),
            x.1,
        ),
{
    let (at, to) = (
        lemma_cell(k, b, params, u, batch, x.0),
        lemma_cell(k, b, params, u, batch, x.1),
    );
    reveal(cells_known);
    reveal(cells_given);
    reveal(cells_own);
    assert(runs(batch, at.0, at.1) && runs(batch, to.0, to.1) && (at.0 != to.0 || at.1 != to.1));
}

/// **No two steps of a record have the same cell**: the fact counts the cells that are not below 0.
pub fn cell_once(k: &CellPlan) -> (o: DistinctLaw)
    requires
        k.names.steps < k.params && k.pool < k.params,
    ensures
        cell_once_law(*k, o),
{
    let cell = WordPlace {
        from: k.w.slots_at,
        kind: k.w.slot_kind,
        room: k.w.tokens,
        at: request_and(0),
    };
    let o = DistinctLaw {
        count: times(0, 1, k.names.steps),
        line: IndexedWordSum { sum: just(0), words: vec![(1, cell)] },
        live: true,
    };
    proof {
        reveal(cell_once_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            cells_known(*k, b, params, u, batch) implies once_holds(b, params, o) by {
            let n = batch.requests@.len() as int;
            assert(params.len() == k.params && params[k.names.steps as int] == tokens_before(
                batch,
                n,
            )) by {
                reveal(cells_known);
                reveal(cells_given);
                reveal(counted);
            }
            reveal(once_holds);
            lemma_sum(o.count, params, 0);
            assert forall|d: int|
                0 <= d < sum_value(o.count, params, 0) implies #[trigger] line_fits(
                params,
                o.line,
                d,
            ) && line_value(b, params, o.line, d) == place_word(
                b,
                params,
                cell_at(*k, IndexSum { c: 0, d: 1, by: None }),
                d,
            ) by {
                let at = lemma_cell(*k, b, params, u, batch, d);
                lemma_sum(o.line.sum, params, d);
                lemma_line(b, params, o.line, d);
            }
            assert forall|d: int, x: int| #[trigger]
                counts(b, params, o, d) && #[trigger] counts(b, params, o, x) && d
                    != x implies line_value(b, params, o.line, d) != line_value(
                b,
                params,
                o.line,
                x,
            ) by {
                assert(line_fits(params, o.line, d) && line_fits(params, o.line, x));
                lemma_cells_differ(*k, b, params, u, batch, (d, x));
            }
        }
    }
    o
}

/// The laws that need the number of the record's steps: those of the first start and the last, of
/// batched requests that run one step, and of the cells.
fn step_laws(k: &CellPlan) -> (r: Vec<IndexedLaw>)
    requires
        k.w.requests < u32::MAX,
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] cell_law(*k, r@[i]),
{
    let mut laws: Vec<IndexedLaw> = Vec::new();
    let (steps, requests) = (
        k.names.steps < k.params as u64,
        k.names.batched_requests < k.params as u64,
    );
    if steps && requests {
        laws.push(starts_law(k, StartLaw::First, true));
        laws.push(starts_law(k, StartLaw::FirstNotPositive, true));
        laws.push(starts_law(k, StartLaw::Last, true));
        laws.push(starts_law(k, StartLaw::LastMost, true));
        laws.push(starts_law(k, StartLaw::Last, false));
        laws.push(starts_law(k, StartLaw::LastMost, false));
        laws.push(starts_law(k, StartLaw::Below, true));
    }
    if steps && k.one_step {
        laws.push(one_law(k, true));
        laws.push(one_law(k, false));
    }
    if steps {
        laws.push(cell_none_law(k));
        if k.pool < k.params as u64 {
            laws.push(cell_most_law(k, true));
            laws.push(cell_most_law(k, false));
        }
    }
    laws
}

/// **Every law of the three tables except `cell_once`**, among which verified startup looks for a
/// fact. A plan without a parameter for its steps, its batched requests or its pool has none of the
/// laws that need it.
pub fn cell_laws(k: &CellPlan) -> (r: Vec<IndexedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] cell_law(*k, r@[i]),
{
    let mut laws: Vec<IndexedLaw> = Vec::new();
    if k.w.requests == u32::MAX {
        return laws;
    }
    laws.push(starts_law(k, StartLaw::Each, false));
    laws.push(starts_law(k, StartLaw::Rises, false));
    laws.push(starts_law(k, StartLaw::Short, false));
    laws.push(request_law(k, RequestLaw::Length, false));
    laws.push(request_law(k, RequestLaw::Longest, false));
    if k.w.requests > 0 {
        laws.push(any_start_law(k, false));
        laws.push(any_start_law(k, true));
    }
    if k.names.batched_requests < k.params as u64 {
        laws.push(starts_law(k, StartLaw::Short, true));
        laws.push(request_law(k, RequestLaw::Holds, true));
    }
    let mut more = step_laws(k);
    let ghost (was, added) = (laws@, more@);
    laws.append(&mut more);
    assert forall|i: int| 0 <= i < laws@.len() implies #[trigger] cell_law(*k, laws@[i]) by {
        if i < was.len() {
            assert(laws@[i] == was[i] && cell_law(*k, was[i]));
        } else {
            assert(laws@[i] == added[i - was.len()] && cell_law(*k, added[i - was.len()]));
        }
    }
    laws
}

} // verus!
