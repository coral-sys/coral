//! **The laws of a store that is read through a window** ([`window_laws`]): what a plan's facts ask
//! of the two extra tables of such a store, and of the first page that each batched request lists.
//!
//! With `S` the starts, `L` the lengths and `F` the first pages: `listed[s]` is how many positions
//! the listed pages of batched request `s` hold up to its length, and `low[t]` is the first
//! position that batch token `t` reads. Token `t` of batched request `s` stands at position `t -
//! S[s + 1] + L[s]`. It reads a fixed number of positions up to and including its own, or all of
//! them from 0 on if there are fewer. `low` is never before the first page that the batched request
//! lists: no page that a token reads was released, as the request slots promise (`window_given`).
//!
//! Every fact is a guarded law, also one of a single coordinate. The coordinates are the batched
//! requests, all places of the class, the batch tokens, or a batch token and the batched request
//! that it belongs to.
use super::super::record_window::WindowWritePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_writer::CellsWritePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{lemma_next_tokens, tokens_before, lens_say, words_say};
#[cfg(verus_keep_ghost)]
use super::super::record_states::starts_say;
use super::super::record_cells::BatchPages;
use super::cell_laws::CellPlan;
#[cfg(verus_keep_ghost)]
use super::cell_laws::{cells_given, cells_known, counted, runs};
#[cfg(verus_keep_ghost)]
use super::cells::{cells_of, lemma_starts_rise};
use super::guarded::{Flat, GuardedLaw, Spot, WordSum};
#[cfg(verus_keep_ghost)]
use super::guarded::{
    flat_value, guarded_holds, guards_true, in_law, reach_fits, reach_value, spot_fits, spot_word,
    spots_value,
};
use super::list_laws::{flat, four, one, three, two};
#[cfg(verus_keep_ghost)]
use super::list_laws::{lemma_points, place_point};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of, word_of};
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_signed;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_unary_negation;
use vstd::prelude::*;

verus! {

/// What verified startup knows of such a store, and what its plan asks of those who make the batch.
#[derive(Clone, Copy)]
pub struct WindowPlan {
    /// The store's other tables.
    pub k: CellPlan,
    /// The first byte of the table of first pages, which has one word for each batched request.
    pub first: usize,
    /// Where the two extra tables go, and how many positions a token reads.
    pub w: WindowWritePlan,
    /// The highest first page that a batched request may list.
    pub most_first: u32,
    /// The most positions that the listed pages of a batched request may hold.
    pub most_listed: u32,
    /// The highest first position that a token may read from.
    pub most_low: u32,
}

/// The first position that the token at position `x` reads.
// verus-lint: allow(no-new-open-spec): one difference, not below 0
pub open spec fn lowest(x: int, back: int) -> int {
    if x + 1 <= back {
        0
    } else {
        x + 1 - back
    }
}

/// How many positions the listed pages of batched request `s` hold up to its length.
// verus-lint: allow(no-new-open-spec): one difference
pub open spec fn listed_of(batch: Batch, u: BatchPages, cells: int, s: int) -> int {
    batch.requests@[s].old + batch.requests@[s].count - cells * u.first_of(s)
}

/// **The two extra tables `w` are written**, for the store whose other tables `c` describes: they
/// have the words of the batch's batched requests and tokens, and 0 after them.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn window_written(
    b: Seq<u8>,
    w: WindowWritePlan,
    c: CellsWritePlan,
    u: BatchPages,
    batch: Batch,
) -> bool {
    let n = batch.requests@.len() as int;
    &&& forall|s: int|
        0 <= s < n ==> #[trigger] word_of(
            b,
            column_at(w.listed.0, w.listed.1, c.requests as int),
            s,
        ) == listed_of(batch, u, c.cells as int, s)
    &&& forall|s: int, i: int| #[trigger]
        runs(batch, s, i) ==> word_of(
            b,
            column_at(w.low.0, w.low.1, c.tokens as int),
            tokens_before(batch, s) + i,
        ) == lowest(batch.requests@[s].old + i, w.back as int)
    &&& forall|s: int|
        n <= s < c.requests ==> #[trigger] word_of(
            b,
            column_at(w.listed.0, w.listed.1, c.requests as int),
            s,
        ) == 0
    &&& forall|t: int|
        tokens_before(batch, n) <= t < c.tokens ==> #[trigger] word_of(
            b,
            column_at(w.low.0, w.low.1, c.tokens as int),
            t,
        ) == 0
}

/// Verified startup found the store's table of first pages, and the parameters that count the
/// record's steps and batched requests.
// verus-lint: allow(no-new-open-spec): three comparisons of the plan's numbers
pub open spec fn plan_ok(p: WindowPlan) -> bool {
    p.k.w.first_at == Some(p.first) && p.k.w.requests < u32::MAX && p.k.names.steps < p.k.params
        && p.k.names.batched_requests < p.k.params
}

/// **What the owners of the pages promise**: no page that a step of the record reads was released,
/// and the numbers of each batched request are within what the plan's facts allow.
#[verifier::opaque]
pub open spec fn window_given(p: WindowPlan, u: BatchPages, batch: Batch) -> bool {
    p.w.back > 0 && forall|s: int|
        0 <= s < batch.requests@.len() ==> #[trigger] request_window_given(p, u, batch, s)
}

/// The same for batched request `s` alone.
// verus-lint: allow(no-new-open-spec): the term that `window_given` is matched on
pub open spec fn request_window_given(p: WindowPlan, u: BatchPages, batch: Batch, s: int) -> bool {
    let (r, cells) = (batch.requests@[s], p.k.w.cells as int);
    &&& cells * u.first_of(s) <= lowest(r.old as int, p.w.back as int)
    &&& u.first_of(s) <= p.most_first && listed_of(batch, u, cells, s) <= p.most_listed && lowest(
        r.old + r.count - 1,
        p.w.back as int,
    ) <= p.most_low
}

/// **What a record wrote for the store, and what its owners gave.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn window_known(
    p: WindowPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    u: BatchPages,
    batch: Batch,
) -> bool {
    cells_known(p.k, b, params, u, batch) && plan_ok(p) && window_written(b, p.w, p.k.w, u, batch)
        && window_given(p, u, batch)
}

/// The law `g` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn window_law(p: WindowPlan, g: GuardedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
        window_known(p, b, params, u, batch) ==> guarded_holds(b, params, g)
}

// ---------------------------------------------------------------- The words
/// A block with what is known of it.
pub ghost struct WindowLeft {
    /// Its bytes.
    pub b: Seq<u8>,
    /// The record's parameters.
    pub params: Seq<i64>,
    /// The pages of the batched requests.
    pub u: BatchPages<'static>,
    /// The batch.
    pub batch: Batch,
}

/// `l` is a block that a record may leave.
// verus-lint: allow(no-new-open-spec): `window_known`, by one name
pub open spec fn known_left(p: WindowPlan, l: WindowLeft) -> bool {
    window_known(p, l.b, l.params, l.u, l.batch)
}

/// The words of batched request `s`.
proof fn lemma_request_words(p: WindowPlan, l: WindowLeft, s: int)
    requires
        known_left(p, l) && 0 <= s < l.batch.requests@.len(),
    ensures
        s < p.k.w.requests < u32::MAX,
        word_of(l.b, column_at(p.k.w.starts_at, p.k.w.kind, p.k.w.requests + 1), s)
            == tokens_before(l.batch, s),
        word_of(l.b, column_at(p.k.w.starts_at, p.k.w.kind, p.k.w.requests + 1), s + 1)
            == tokens_before(l.batch, s) + l.batch.requests@[s].count,
        word_of(l.b, column_at(p.k.w.lens_at, p.k.w.kind, p.k.w.requests as int), s)
            == l.batch.requests@[s].old + l.batch.requests@[s].count,
        word_of(l.b, column_at(p.first, p.k.w.kind, p.k.w.requests as int), s) == l.u.first_of(s)
            && 0 <= l.u.first_of(s),
        word_of(l.b, column_at(p.w.listed.0, p.w.listed.1, p.k.w.requests as int), s) == listed_of(
            l.batch,
            l.u,
            p.k.w.cells as int,
            s,
        ),
        request_window_given(p, l.u, l.batch, s) && 0 < p.w.back,
{
    reveal(window_known);
    reveal(cells_known);
    reveal(cells_given);
    lemma_words_of(l.b, column_at(p.k.w.starts_at, p.k.w.kind, p.k.w.requests + 1));
    lemma_words_of(l.b, column_at(p.k.w.lens_at, p.k.w.kind, p.k.w.requests as int));
    lemma_words_of(l.b, column_at(p.first, p.k.w.kind, p.k.w.requests as int));
    reveal(words_say);
    reveal(lens_say);
    reveal(starts_say);
    l.batch.lemma_batch();
    reveal(window_written);
    reveal(window_given);
    lemma_next_tokens(l.batch, s);
    let x = cells_of(l.b, p.k.w);
    assert(x.starts[s] == tokens_before(l.batch, s));
    assert(x.lens[s] == word_of(
        l.b,
        column_at(p.k.w.lens_at, p.k.w.kind, p.k.w.requests as int),
        s,
    ));
    assert(x.starts[s + 1] == tokens_before(l.batch, s + 1));
    assert(word_of(l.b, column_at(p.k.w.starts_at, p.k.w.kind, p.k.w.requests + 1), s + 1)
        == tokens_before(l.batch, s + 1));
    assert(p.k.w.first_at == Some(p.first) && s < p.k.w.requests);
    if let Some(at) = p.k.w.first_at {
        assert(at == p.first);
        assert((x.first->0)[s] == l.u.first_of(s));
        assert(word_of(l.b, column_at(p.first, p.k.w.kind, p.k.w.requests as int), s)
            == l.u.first_of(s));
    }
}

/// The word of step `i` of batched request `s`, and the token index at which it stands.
proof fn lemma_step_word(p: WindowPlan, l: WindowLeft, s: int, i: int)
    requires
        known_left(p, l) && runs(l.batch, s, i),
    ensures
        0 <= tokens_before(l.batch, s) + i < p.k.w.tokens,
        word_of(
            l.b,
            column_at(p.w.low.0, p.w.low.1, p.k.w.tokens as int),
            tokens_before(l.batch, s) + i,
        ) == lowest(l.batch.requests@[s].old + i, p.w.back as int),
{
    reveal(window_known);
    reveal(cells_known);
    reveal(cells_given);
    reveal(window_written);
    lemma_next_tokens(l.batch, s);
    lemma_starts_rise(l.batch, 0, s);
    lemma_starts_rise(l.batch, s + 1, l.batch.requests@.len() as int);
}

/// The two counts: the record's steps, and its batched requests.
proof fn lemma_counts(p: WindowPlan, l: WindowLeft)
    requires
        known_left(p, l),
    ensures
        p.k.names.steps < l.params.len() && flat_value(counted_by(p.k.names.steps), l.params, 0, 0)
            == tokens_before(l.batch, l.batch.requests@.len() as int),
        p.k.names.batched_requests < l.params.len() && flat_value(
            counted_by(p.k.names.batched_requests),
            l.params,
            0,
            0,
        ) == l.batch.requests@.len(),
{
    reveal(window_known);
    reveal(cells_known);
    reveal(cells_given);
    reveal(counted);
    lemma_signed(0);
    lemma_signed(l.params[p.k.names.steps as int] as int);
    lemma_signed(l.params[p.k.names.batched_requests as int] as int);
}

/// The bound that parameter `q` gives.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn counted_by(q: u64) -> Flat {
    Flat { c: 0, x: 0, y: 0, by: Some((1, q)) }
}

/// Batch token `t` of a record as a step: its batched request, and its number there.
pub(super) proof fn lemma_step_of(batch: Batch, n: int, t: int) -> (w: (int, int))
    requires
        0 <= n <= batch.requests@.len() && 0 <= t < tokens_before(batch, n),
    ensures
        0 <= w.0 < n && runs(batch, w.0, w.1) && t == tokens_before(batch, w.0) + w.1,
    decreases n,
{
    if n > 0 {
        lemma_next_tokens(batch, n - 1);
        if t < tokens_before(batch, n - 1) {
            lemma_step_of(batch, n - 1, t)
        } else {
            (n - 1, t - tokens_before(batch, n - 1))
        }
    } else {
        lemma_starts_rise(batch, 0, 0);
        (0, 0)
    }
}

/// Term `i` of a sum: the word times its factor.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills
pub open spec fn term(b: Seq<u8>, params: Seq<i64>, l: WordSum, i: int, x: int, y: int) -> int {
    l.words@[i].0 * spot_word(b, params, l.words@[i].1, x, y)
}

/// The value of a sum of one word.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_sum_1(b: Seq<u8>, params: Seq<i64>, l: WordSum, x: int, y: int)
    requires
        l.words@.len() == 1 && l.sum.by is None,
        spot_fits(params, l.words@[0].1, x, y),
    ensures
        reach_fits(params, l, x, y),
        reach_value(b, params, l, x, y) == l.sum.c + l.sum.x * x + l.sum.y * y + term(
            b,
            params,
            l,
            0,
            x,
            y,
        ),
{
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 2);
}

/// The value of a sum of two words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_sum_2(b: Seq<u8>, params: Seq<i64>, l: WordSum, x: int, y: int)
    requires
        l.words@.len() == 2 && l.sum.by is None,
        spot_fits(params, l.words@[0].1, x, y) && spot_fits(params, l.words@[1].1, x, y),
    ensures
        reach_fits(params, l, x, y),
        reach_value(b, params, l, x, y) == l.sum.c + l.sum.x * x + l.sum.y * y + term(
            b,
            params,
            l,
            0,
            x,
            y,
        ) + term(b, params, l, 1, x, y),
{
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 3);
}

/// The value of a sum of three words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_sum_3(b: Seq<u8>, params: Seq<i64>, l: WordSum, x: int, y: int)
    requires
        l.words@.len() == 3 && l.sum.by is None,
        spot_fits(params, l.words@[0].1, x, y) && spot_fits(params, l.words@[1].1, x, y)
            && spot_fits(params, l.words@[2].1, x, y),
    ensures
        reach_fits(params, l, x, y),
        reach_value(b, params, l, x, y) == l.sum.c + l.sum.x * x + l.sum.y * y + term(
            b,
            params,
            l,
            0,
            x,
            y,
        ) + term(b, params, l, 1, x, y) + term(b, params, l, 2, x, y),
{
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 4);
}

/// The value of a sum of four words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_sum_4(b: Seq<u8>, params: Seq<i64>, l: WordSum, x: int, y: int)
    requires
        l.words@.len() == 4 && l.sum.by is None,
        spot_fits(params, l.words@[0].1, x, y) && spot_fits(params, l.words@[1].1, x, y)
            && spot_fits(params, l.words@[2].1, x, y) && spot_fits(params, l.words@[3].1, x, y),
    ensures
        reach_fits(params, l, x, y),
        reach_value(b, params, l, x, y) == l.sum.c + l.sum.x * x + l.sum.y * y + term(
            b,
            params,
            l,
            0,
            x,
            y,
        ) + term(b, params, l, 1, x, y) + term(b, params, l, 2, x, y) + term(b, params, l, 3, x, y),
{
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 5);
}

// ---------------------------------------------------------------- The tables, at a row
/// Where the words of one batched request stand, table by table.
pub struct WindowTables {
    /// A length.
    pub len: Spot,
    /// A first page.
    pub first: Spot,
    /// A start.
    pub start: Spot,
    /// The start of the next batched request.
    pub end: Spot,
    /// The positions of the listed pages.
    pub listed: Spot,
}

/// Where the words stand of the batched request that is coordinate 0, or coordinate 1 (`second`).
fn tables(p: &WindowPlan, second: bool) -> (t: WindowTables)
    requires
        p.k.w.requests < u32::MAX,
    ensures
        t == tables_at(*p, second),
{
    proof {
        reveal(tables_at);
    }
    let (kind, requests) = (p.k.w.kind, p.k.w.requests);
    let (here, next) = if second {
        (flat(0, 0, 1), flat(1, 0, 1))
    } else {
        (flat(0, 1, 0), flat(1, 1, 0))
    };
    WindowTables {
        len: Spot { from: p.k.w.lens_at, kind, room: requests, at: here },
        first: Spot { from: p.first, kind, room: requests, at: here },
        start: Spot { from: p.k.w.starts_at, kind, room: requests + 1, at: here },
        end: Spot { from: p.k.w.starts_at, kind, room: requests + 1, at: next },
        listed: Spot { from: p.w.listed.0, kind: p.w.listed.1, room: requests, at: here },
    }
}

/// `tables`, as the proof reads it.
#[verifier::opaque]
pub open spec fn tables_at(p: WindowPlan, second: bool) -> WindowTables {
    let (kind, requests) = (p.k.w.kind, p.k.w.requests);
    let at = |c: i64|
        if second {
            Flat { c, x: 0, y: 1, by: None }
        } else {
            Flat { c, x: 1, y: 0, by: None }
        };
    WindowTables {
        len: Spot { from: p.k.w.lens_at, kind, room: requests, at: at(0) },
        first: Spot { from: p.first, kind, room: requests, at: at(0) },
        start: Spot { from: p.k.w.starts_at, kind, room: (requests + 1) as u32, at: at(0) },
        end: Spot { from: p.k.w.starts_at, kind, room: (requests + 1) as u32, at: at(1) },
        listed: Spot { from: p.w.listed.0, kind: p.w.listed.1, room: requests, at: at(0) },
    }
}

/// The word `w` at `(x, y)` lies in its table and is `v`. So is each multiple that the laws use.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills
pub open spec fn spot_has_value(l: WindowLeft, w: Spot, x: int, y: int, v: int) -> bool {
    &&& spot_fits(l.params, w, x, y) && spot_word(l.b, l.params, w, x, y) == v
    &&& 1 * v == v && (-1) * v == -v
}

/// **The words of batched request `s`**, which is the point's coordinate 0 or 1.
proof fn lemma_tables(p: WindowPlan, l: WindowLeft, second: bool, x: int, y: int)
    requires
        known_left(p, l) && 0 <= (if second {
            y
        } else {
            x
        }) < l.batch.requests@.len(),
    ensures
        ({
            let (t, s) = (
                tables_at(p, second),
                if second {
                    y
                } else {
                    x
                },
            );
            let (r, before, c) = (
                l.batch.requests@[s],
                tokens_before(l.batch, s),
                p.k.w.cells as int,
            );
            &&& spot_has_value(l, t.len, x, y, r.old + r.count) && spot_has_value(
                l,
                t.first,
                x,
                y,
                l.u.first_of(s),
            ) && 0 <= l.u.first_of(s)
            &&& spot_has_value(l, t.start, x, y, before) && spot_has_value(
                l,
                t.end,
                x,
                y,
                before + r.count,
            )
            &&& spot_has_value(l, t.listed, x, y, listed_of(l.batch, l.u, c, s))
            &&& (-c) * l.u.first_of(s) == -(c * l.u.first_of(s))
            &&& request_window_given(p, l.u, l.batch, s) && 0 < p.w.back
        }),
{
    reveal(tables_at);
    let s = if second {
        y
    } else {
        x
    };
    let r = l.batch.requests@[s];
    lemma_request_words(p, l, s);
    lemma_signed(x);
    lemma_signed(y);
    lemma_signed(r.old + r.count);
    lemma_signed(l.u.first_of(s));
    lemma_signed(tokens_before(l.batch, s));
    lemma_signed(tokens_before(l.batch, s) + r.count);
    lemma_signed(listed_of(l.batch, l.u, p.k.w.cells as int, s));
    lemma_mul_unary_negation(p.k.w.cells as int, l.u.first_of(s));
}

/// The word `low` of the batch token that is coordinate 0.
fn low_of(p: &WindowPlan) -> (w: Spot)
    ensures
        w == low_at(*p),
{
    Spot { from: p.w.low.0, kind: p.w.low.1, room: p.k.w.tokens, at: flat(0, 1, 0) }
}

/// `low_of`, as the proof reads it.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn low_at(p: WindowPlan) -> Spot {
    Spot {
        from: p.w.low.0,
        kind: p.w.low.1,
        room: p.k.w.tokens,
        at: Flat { c: 0, x: 1, y: 0, by: None },
    }
}

/// **The word of batch token `t`**, the point's coordinate 0: it is the first position that this
/// step of some batched request reads.
proof fn lemma_low(p: WindowPlan, l: WindowLeft, t: int, y: int) -> (w: (int, int))
    requires
        known_left(p, l) && 0 <= t < tokens_before(l.batch, l.batch.requests@.len() as int),
    ensures
        runs(l.batch, w.0, w.1) && t == tokens_before(l.batch, w.0) + w.1,
        spot_has_value(
            l,
            low_at(p),
            t,
            y,
            lowest(l.batch.requests@[w.0].old + w.1, p.w.back as int),
        ),
        lowest(l.batch.requests@[w.0].old + w.1, p.w.back as int) <= p.most_low,
{
    let w = lemma_step_of(l.batch, l.batch.requests@.len() as int, t);
    lemma_step_word(p, l, w.0, w.1);
    lemma_request_words(p, l, w.0);
    lemma_signed(t);
    lemma_signed(y);
    lemma_signed(lowest(l.batch.requests@[w.0].old + w.1, p.w.back as int));
    w
}

// ---------------------------------------------------------------- Over the batched requests
/// The laws of one batched request.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WindowRequestLaw {
    /// `L - cells F - listed >= 0`.
    ListedMost,
    /// `listed - L + cells F >= 0`.
    ListedLeast,
    /// `L[s] - S[s + 1] + S[s] - cells F[s] >= 0`: the first listed page does not start after the
    /// batched request's older steps.
    OlderReachFirst,
    /// `F >= 0`.
    First,
    /// `most_first - F >= 0`.
    FirstMost,
    /// `most_listed - L + cells F >= 0`.
    Room,
}

/// The line of law `x`, by the batched request that is coordinate 0.
fn window_line(p: &WindowPlan, x: WindowRequestLaw) -> (l: WordSum)
    requires
        p.k.w.requests < u32::MAX,
    ensures
        window_line_is(*p, x, l),
{
    proof {
        reveal(window_line_is);
    }
    let (t, c) = (tables(p, false), p.k.w.cells as i64);
    match x {
        WindowRequestLaw::ListedMost => WordSum {
            sum: flat(0, 0, 0),
            words: three((-1, t.listed), (1, t.len), (-c, t.first)),
        },
        WindowRequestLaw::ListedLeast => WordSum {
            sum: flat(0, 0, 0),
            words: three((1, t.listed), (-1, t.len), (c, t.first)),
        },
        WindowRequestLaw::OlderReachFirst => WordSum {
            sum: flat(0, 0, 0),
            words: four((1, t.len), (-1, t.end), (1, t.start), (-c, t.first)),
        },
        WindowRequestLaw::First => WordSum { sum: flat(0, 0, 0), words: one((1, t.first)) },
        WindowRequestLaw::FirstMost => WordSum {
            sum: flat(p.most_first as i64, 0, 0),
            words: one((-1, t.first)),
        },
        WindowRequestLaw::Room => WordSum {
            sum: flat(p.most_listed as i64, 0, 0),
            words: two((-1, t.len), (c, t.first)),
        },
    }
}

/// `window_line`, as the proof reads it.
#[verifier::opaque]
pub open spec fn window_line_is(p: WindowPlan, x: WindowRequestLaw, l: WordSum) -> bool {
    let (t, c, less) = (tables_at(p, false), p.k.w.cells as i64, (-(p.k.w.cells as int)) as i64);
    &&& l.sum == (Flat { c: l.sum.c, x: 0, y: 0, by: None })
    &&& match x {
        WindowRequestLaw::ListedMost => l.sum.c == 0 && l.words@ == seq![
            (-1i64, t.listed),
            (1i64, t.len),
            (less, t.first),
        ],
        WindowRequestLaw::ListedLeast => l.sum.c == 0 && l.words@ == seq![
            (1i64, t.listed),
            (-1i64, t.len),
            (c, t.first),
        ],
        WindowRequestLaw::OlderReachFirst => l.sum.c == 0 && l.words@ == seq![
            (1i64, t.len),
            (-1i64, t.end),
            (1i64, t.start),
            (less, t.first),
        ],
        WindowRequestLaw::First => l.sum.c == 0 && l.words@ == seq![(1i64, t.first)],
        WindowRequestLaw::FirstMost => l.sum.c == p.most_first && l.words@ == seq![
            (-1i64, t.first),
        ],
        WindowRequestLaw::Room => l.sum.c == p.most_listed && l.words@ == seq![
            (-1i64, t.len),
            (c, t.first),
        ],
    }
}

/// Law `x` is true at batched request `s`.
proof fn lemma_window_point(
    p: WindowPlan,
    l: WindowLeft,
    line: WordSum,
    x: WindowRequestLaw,
    s: int,
    y: int,
)
    requires
        known_left(p, l) && 0 <= s < l.batch.requests@.len() && window_line_is(p, x, line),
    ensures
        reach_fits(l.params, line, s, y) && reach_value(l.b, l.params, line, s, y) >= 0,
{
    match x {
        WindowRequestLaw::First | WindowRequestLaw::FirstMost => lemma_first_point(
            p,
            l,
            line,
            x,
            s,
            y,
        ),
        WindowRequestLaw::Room | WindowRequestLaw::OlderReachFirst => lemma_length_point(
            p,
            l,
            line,
            x,
            s,
            y,
        ),
        _ => lemma_listed_point(p, l, line, x, s, y),
    }
}

/// The two laws of the first page alone.
proof fn lemma_first_point(
    p: WindowPlan,
    l: WindowLeft,
    line: WordSum,
    x: WindowRequestLaw,
    s: int,
    y: int,
)
    requires
        known_left(p, l) && 0 <= s < l.batch.requests@.len() && window_line_is(p, x, line),
        x is First || x is FirstMost,
    ensures
        reach_fits(l.params, line, s, y) && reach_value(l.b, l.params, line, s, y) >= 0,
{
    reveal(window_line_is);
    lemma_tables(p, l, false, s, y);
    lemma_signed(s);
    lemma_signed(y);
    lemma_sum_1(l.b, l.params, line, s, y);
}

/// The two laws of the length and the first page.
proof fn lemma_length_point(
    p: WindowPlan,
    l: WindowLeft,
    line: WordSum,
    x: WindowRequestLaw,
    s: int,
    y: int,
)
    requires
        known_left(p, l) && 0 <= s < l.batch.requests@.len() && window_line_is(p, x, line),
        x is Room || x is OlderReachFirst,
    ensures
        reach_fits(l.params, line, s, y) && reach_value(l.b, l.params, line, s, y) >= 0,
{
    reveal(window_line_is);
    lemma_tables(p, l, false, s, y);
    lemma_signed(s);
    lemma_signed(y);
    if x is Room {
        lemma_sum_2(l.b, l.params, line, s, y);
    } else {
        lemma_sum_4(l.b, l.params, line, s, y);
    }
}

/// The two laws that say what `listed` is.
proof fn lemma_listed_point(
    p: WindowPlan,
    l: WindowLeft,
    line: WordSum,
    x: WindowRequestLaw,
    s: int,
    y: int,
)
    requires
        known_left(p, l) && 0 <= s < l.batch.requests@.len() && window_line_is(p, x, line),
        x is ListedMost || x is ListedLeast,
    ensures
        reach_fits(l.params, line, s, y) && reach_value(l.b, l.params, line, s, y) >= 0,
{
    reveal(window_line_is);
    lemma_tables(p, l, false, s, y);
    lemma_signed(s);
    lemma_signed(y);
    lemma_sum_3(l.b, l.params, line, s, y);
}

/// Law `x`, for each live batched request.
pub(super) fn request_window_law(p: &WindowPlan, x: WindowRequestLaw) -> (g: GuardedLaw)
    requires
        p.k.w.requests < u32::MAX,
    ensures
        window_law(*p, g),
{
    let g = GuardedLaw {
        n: Flat { c: 0, x: 0, y: 0, by: Some((1, p.k.names.batched_requests)) },
        m: None,
        guards: Vec::new(),
        line: window_line(p, x),
    };
    proof {
        reveal(window_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            window_known(*p, b, params, u, batch) implies guarded_holds(b, params, g) by {
            let l = WindowLeft { b, params, u, batch };
            lemma_counts(*p, l);
            assert forall|s: int, y: int| #[trigger] in_law(params, g, s, y) implies place_point(
                b,
                params,
                g,
                s,
                y,
            ) by {
                reveal(place_point);
                lemma_window_point(*p, l, g.line, x, s, y);
            }
            lemma_points(b, params, g);
        }
    }
    g
}

// ---------------------------------------------------------------- Over all rows of the class
/// The word `listed` at place `s` of the class: 0 after the live batched requests.
proof fn lemma_listed(p: WindowPlan, l: WindowLeft, s: int, y: int)
    requires
        known_left(p, l) && 0 <= s < p.k.w.requests,
    ensures
        ({
            let v = if s < l.batch.requests@.len() {
                listed_of(l.batch, l.u, p.k.w.cells as int, s)
            } else {
                0
            };
            spot_has_value(l, tables_at(p, false).listed, s, y, v) && 0 <= v <= p.most_listed
        }),
{
    reveal(tables_at);
    if s < l.batch.requests@.len() {
        lemma_tables(p, l, false, s, y);
        assert(request_window_given(p, l.u, l.batch, s));
    } else {
        reveal(window_known);
        reveal(window_written);
        lemma_signed(s);
        lemma_signed(y);
        lemma_signed(0);
        assert(word_of(l.b, column_at(p.w.listed.0, p.w.listed.1, p.k.w.requests as int), s) == 0);
    }
}

/// `listed >= 0`, or `most_listed - listed >= 0` (`most`), at every place of the class, live or
/// not.
pub(super) fn listed_law(p: &WindowPlan, most: bool) -> (g: GuardedLaw)
    requires
        p.k.w.requests < u32::MAX,
    ensures
        window_law(*p, g),
{
    let listed = tables(p, false).listed;
    let line = if most {
        WordSum { sum: flat(p.most_listed as i64, 0, 0), words: one((-1, listed)) }
    } else {
        WordSum { sum: flat(0, 0, 0), words: one((1, listed)) }
    };
    let g = GuardedLaw { n: flat(p.k.w.requests as i64, 0, 0), m: None, guards: Vec::new(), line };
    proof {
        reveal(window_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            window_known(*p, b, params, u, batch) implies guarded_holds(b, params, g) by {
            let l = WindowLeft { b, params, u, batch };
            assert forall|s: int, y: int| #[trigger] in_law(params, g, s, y) implies place_point(
                b,
                params,
                g,
                s,
                y,
            ) by {
                reveal(place_point);
                lemma_signed(0);
                lemma_listed(*p, l, s, y);
                lemma_signed(s);
                lemma_signed(y);
                lemma_sum_1(b, params, g.line, s, y);
            }
            lemma_points(b, params, g);
        }
    }
    g
}

// ---------------------------------------------------------------- Over the token rows
/// `low >= 0`, or `most_low - low >= 0` (`most`).
pub(super) fn low_law(p: &WindowPlan, most: bool) -> (g: GuardedLaw)
    ensures
        window_law(*p, g),
{
    let low = low_of(p);
    let line = if most {
        WordSum { sum: flat(p.most_low as i64, 0, 0), words: one((-1, low)) }
    } else {
        WordSum { sum: flat(0, 0, 0), words: one((1, low)) }
    };
    let g = GuardedLaw {
        n: Flat { c: 0, x: 0, y: 0, by: Some((1, p.k.names.steps)) },
        m: None,
        guards: Vec::new(),
        line,
    };
    proof {
        reveal(window_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            window_known(*p, b, params, u, batch) implies guarded_holds(b, params, g) by {
            let l = WindowLeft { b, params, u, batch };
            lemma_counts(*p, l);
            assert forall|t: int, y: int| #[trigger] in_law(params, g, t, y) implies place_point(
                b,
                params,
                g,
                t,
                y,
            ) by {
                reveal(place_point);
                let w = lemma_low(*p, l, t, y);
                lemma_signed(t);
                lemma_signed(y);
                lemma_sum_1(b, params, g.line, t, y);
            }
            lemma_points(b, params, g);
        }
    }
    g
}

// ---------------------------------------------------------------- Over a step and its row
/// The laws of a batch token in its batched request. The token's position is `t - S[s + 1] + L[s]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WindowStepLaw {
    /// Where `low` is not 0, it is at most the token's own position less `back - 1`.
    LowMost,
    /// `low` is at least the token's own position less `back - 1`.
    LowLeast,
    /// `low` is not before the first page that the batched request lists.
    Listed,
}

/// The guards say that batch token `t`, coordinate 0, belongs to batched request `s`, coordinate 1.
/// For `LowMost` they also say that `low` is not 0.
fn step_guards(p: &WindowPlan, x: WindowStepLaw) -> (g: Vec<WordSum>)
    requires
        p.k.w.requests < u32::MAX,
    ensures
        step_guards_are(*p, x, g@),
{
    proof {
        reveal(step_guards_are);
    }
    let (t, low) = (tables(p, true), low_of(p));
    let (from, to) = (
        WordSum { sum: flat(0, 1, 0), words: one((-1, t.start)) },
        WordSum { sum: flat(-1, -1, 0), words: one((1, t.end)) },
    );
    match x {
        WindowStepLaw::LowMost => three(
            from,
            to,
            WordSum { sum: flat(-1, 0, 0), words: one((1, low)) },
        ),
        _ => two(from, to),
    }
}

/// `step_guards`, as the proof reads it.
#[verifier::opaque]
pub open spec fn step_guards_are(p: WindowPlan, x: WindowStepLaw, g: Seq<WordSum>) -> bool {
    let (t, low) = (tables_at(p, true), low_at(p));
    &&& g.len() == if x is LowMost {
        3int
    } else {
        2
    }
    &&& g[0].sum == (Flat { c: 0, x: 1, y: 0, by: None }) && g[0].words@ == seq![(-1i64, t.start)]
    &&& g[1].sum == (Flat { c: -1i64, x: -1i64, y: 0, by: None }) && g[1].words@ == seq![
        (1i64, t.end),
    ]
    &&& x is LowMost ==> g[2].sum == (Flat { c: -1i64, x: 0, y: 0, by: None }) && g[2].words@
        == seq![(1i64, low)]
}

/// What law `x` says where its guards hold.
fn step_line(p: &WindowPlan, x: WindowStepLaw) -> (l: WordSum)
    requires
        p.k.w.requests < u32::MAX,
    ensures
        step_line_is(*p, x, l),
{
    let (t, low, c, more) = (tables(p, true), low_of(p), p.k.w.cells as i64, p.w.back as i64 - 1);
    match x {
        WindowStepLaw::LowMost => WordSum {
            sum: flat(-more, 1, 0),
            words: three((1, t.len), (-1, t.end), (-1, low)),
        },
        WindowStepLaw::LowLeast => WordSum {
            sum: flat(more, -1, 0),
            words: three((-1, t.len), (1, t.end), (1, low)),
        },
        WindowStepLaw::Listed => WordSum {
            sum: flat(0, 0, 0),
            words: two((1, low), (-c, t.first)),
        },
    }
}

/// `step_line`, as the proof reads it.
// verus-lint: allow(no-new-open-spec): a table of three lines
pub open spec fn step_line_is(p: WindowPlan, x: WindowStepLaw, l: WordSum) -> bool {
    let (t, low, less) = (tables_at(p, true), low_at(p), (-(p.k.w.cells as int)) as i64);
    &&& l.sum.y == 0 && l.sum.by is None
    &&& match x {
        WindowStepLaw::LowMost => l.sum.c == 1 - p.w.back && l.sum.x == 1 && l.words@ == seq![
            (1i64, t.len),
            (-1i64, t.end),
            (-1i64, low),
        ],
        WindowStepLaw::LowLeast => l.sum.c == p.w.back - 1 && l.sum.x == -1 && l.words@ == seq![
            (-1i64, t.len),
            (1i64, t.end),
            (1i64, low),
        ],
        WindowStepLaw::Listed => l.sum.c == 0 && l.sum.x == 0 && l.words@ == seq![
            (1i64, low),
            (less, t.first),
        ],
    }
}

/// The guards can be read. Where they hold, batch token `t` belongs to batched request `s`, and for
/// `LowMost` it does not read from position 0 on.
proof fn lemma_step_guards(
    p: WindowPlan,
    l: WindowLeft,
    g: GuardedLaw,
    x: WindowStepLaw,
    t: int,
    s: int,
)
    requires
        known_left(p, l) && 0 <= t < tokens_before(l.batch, l.batch.requests@.len() as int) && 0
            <= s < l.batch.requests@.len(),
        step_guards_are(p, x, g.guards@),
    ensures
        forall|i: int|
            0 <= i < g.guards@.len() ==> reach_fits(l.params, #[trigger] g.guards@[i], t, s),
        guards_true(l.b, l.params, g, t, s) ==> runs(l.batch, s, t - tokens_before(l.batch, s)) && (
        x is LowMost ==> spot_word(l.b, l.params, low_at(p), t, s) >= 1),
{
    reveal(step_guards_are);
    lemma_tables(p, l, true, t, s);
    let w = lemma_low(p, l, t, s);
    lemma_signed(t);
    lemma_signed(s);
    lemma_sum_1(l.b, l.params, g.guards@[0], t, s);
    lemma_sum_1(l.b, l.params, g.guards@[1], t, s);
    if x is LowMost {
        lemma_sum_1(l.b, l.params, g.guards@[2], t, s);
    }
    if guards_true(l.b, l.params, g, t, s) {
        reveal(guards_true);
        assert(reach_value(l.b, l.params, g.guards@[0], t, s) >= 0 && reach_value(
            l.b,
            l.params,
            g.guards@[1],
            t,
            s,
        ) >= 0);
        if x is LowMost {
            assert(reach_value(l.b, l.params, g.guards@[2], t, s) >= 0);
        }
    }
}

/// Where batch token `t` is step `i` of batched request `s`, its word is the first position that
/// this step reads.
proof fn lemma_low_of_token(p: WindowPlan, l: WindowLeft, t: int, s: int)
    requires
        known_left(p, l) && 0 <= t < tokens_before(l.batch, l.batch.requests@.len() as int) && 0
            <= s < l.batch.requests@.len(),
    ensures
        ({
            let (v, i) = (spot_word(l.b, l.params, low_at(p), t, s), t - tokens_before(l.batch, s));
            &&& spot_has_value(l, low_at(p), t, s, v)
            &&& runs(l.batch, s, i) ==> v == lowest(l.batch.requests@[s].old + i, p.w.back as int)
        }),
{
    let w = lemma_low(p, l, t, s);
    let i = t - tokens_before(l.batch, s);
    lemma_step_word(p, l, w.0, w.1);
    if runs(l.batch, s, i) {
        lemma_step_word(p, l, s, i);
    }
}

/// The two laws that say what `low` is.
proof fn lemma_low_point(
    p: WindowPlan,
    l: WindowLeft,
    line: WordSum,
    x: WindowStepLaw,
    t: int,
    s: int,
)
    requires
        known_left(p, l) && 0 <= t < tokens_before(l.batch, l.batch.requests@.len() as int) && 0
            <= s < l.batch.requests@.len(),
        step_line_is(p, x, line) && !(x is Listed),
    ensures
        reach_fits(l.params, line, t, s),
        runs(l.batch, s, t - tokens_before(l.batch, s)) && (x is LowMost ==> spot_word(
            l.b,
            l.params,
            low_at(p),
            t,
            s,
        ) >= 1) ==> reach_value(l.b, l.params, line, t, s) >= 0,
{
    lemma_tables(p, l, true, t, s);
    lemma_low_of_token(p, l, t, s);
    lemma_signed(t);
    lemma_signed(s);
    lemma_sum_3(l.b, l.params, line, t, s);
}

/// The law that says that the first position a token reads is on a listed page.
proof fn lemma_there_point(p: WindowPlan, l: WindowLeft, line: WordSum, t: int, s: int)
    requires
        known_left(p, l) && 0 <= t < tokens_before(l.batch, l.batch.requests@.len() as int) && 0
            <= s < l.batch.requests@.len(),
        step_line_is(p, WindowStepLaw::Listed, line),
    ensures
        reach_fits(l.params, line, t, s),
        runs(l.batch, s, t - tokens_before(l.batch, s)) ==> reach_value(l.b, l.params, line, t, s)
            >= 0,
{
    lemma_tables(p, l, true, t, s);
    lemma_low_of_token(p, l, t, s);
    lemma_signed(t);
    lemma_signed(s);
    lemma_sum_2(l.b, l.params, line, t, s);
}

/// Law `x` is true of batch token `t` and batched request `s` where its guards hold.
proof fn lemma_step_point(
    p: WindowPlan,
    l: WindowLeft,
    g: GuardedLaw,
    x: WindowStepLaw,
    t: int,
    s: int,
)
    requires
        known_left(p, l) && 0 <= t < tokens_before(l.batch, l.batch.requests@.len() as int) && 0
            <= s < l.batch.requests@.len(),
        step_guards_are(p, x, g.guards@) && step_line_is(p, x, g.line),
    ensures
        place_point(l.b, l.params, g, t, s),
{
    reveal(place_point);
    lemma_step_guards(p, l, g, x, t, s);
    if x is Listed {
        lemma_there_point(p, l, g.line, t, s);
    } else {
        lemma_low_point(p, l, g.line, x, t, s);
    }
}

/// Law `x`, for each batch token and each live batched request.
fn step_law(p: &WindowPlan, x: WindowStepLaw) -> (g: GuardedLaw)
    requires
        p.k.w.requests < u32::MAX,
    ensures
        window_law(*p, g),
{
    let (steps, requests) = (
        Flat { c: 0, x: 0, y: 0, by: Some((1, p.k.names.steps)) },
        Flat { c: 0, x: 0, y: 0, by: Some((1, p.k.names.batched_requests)) },
    );
    let g = GuardedLaw {
        n: steps,
        m: Some(requests),
        guards: step_guards(p, x),
        line: step_line(p, x),
    };
    proof {
        reveal(window_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, u: BatchPages, batch: Batch| #[trigger]
            window_known(*p, b, params, u, batch) implies guarded_holds(b, params, g) by {
            let l = WindowLeft { b, params, u, batch };
            lemma_counts(*p, l);
            assert forall|t: int, s: int| #[trigger] in_law(params, g, t, s) implies place_point(
                b,
                params,
                g,
                t,
                s,
            ) by {
                lemma_step_point(*p, l, g, x, t, s);
            }
            lemma_points(b, params, g);
        }
    }
    g
}

// ---------------------------------------------------------------- All of them
/// **The laws of a store that is read through a window**, made once for each plan. The laws of the
/// store's starts, lengths and cells are separate.
pub fn window_laws(p: &WindowPlan) -> (r: Vec<GuardedLaw>)
    requires
        p.k.w.requests < u32::MAX,
    ensures
        forall|i: int| 0 <= i < r@.len() ==> window_law(*p, #[trigger] r@[i]),
{
    let mut r: Vec<GuardedLaw> = Vec::new();
    request_laws(&mut r, p);
    r.push(listed_law(p, false));
    r.push(listed_law(p, true));
    r.push(low_law(p, false));
    r.push(low_law(p, true));
    r.push(step_law(p, WindowStepLaw::LowMost));
    r.push(step_law(p, WindowStepLaw::LowLeast));
    r.push(step_law(p, WindowStepLaw::Listed));
    r
}

/// Adds the laws of one batched request to `r`.
fn request_laws(r: &mut Vec<GuardedLaw>, p: &WindowPlan)
    requires
        p.k.w.requests < u32::MAX,
        forall|i: int| 0 <= i < old(r)@.len() ==> window_law(*p, #[trigger] old(r)@[i]),
    ensures
        forall|i: int| 0 <= i < final(r)@.len() ==> window_law(*p, #[trigger] final(r)@[i]),
{
    r.push(request_window_law(p, WindowRequestLaw::ListedMost));
    r.push(request_window_law(p, WindowRequestLaw::ListedLeast));
    r.push(request_window_law(p, WindowRequestLaw::OlderReachFirst));
    r.push(request_window_law(p, WindowRequestLaw::First));
    r.push(request_window_law(p, WindowRequestLaw::FirstMost));
    r.push(request_window_law(p, WindowRequestLaw::Room));
}

/// Whether batched request `s` meets what the store asks: no page that its first step reads was
/// released, and its numbers are within those of the plan.
fn request_meets(p: &WindowPlan, u: &BatchPages<'_>, batch: &Batch, s: usize) -> (r: bool)
    requires
        s < batch.requests@.len() && s <= u32::MAX,
    ensures
        r ==> request_window_given(*p, *u, *batch, s as int) && 0 < p.w.back,
{
    let (r, first, back) = (&batch.requests[s], u.first_listed_page(s as u32), p.w.back as u64);
    let old = r.old as u64;
    let Some(len) = old.checked_add(r.count as u64) else { return false };
    let Some(gone) = (p.k.w.cells as u64).checked_mul(first as u64) else { return false };
    if back == 0 || gone > old.saturating_sub(back - 1) || gone > len {
        return false;
    }
    first <= p.most_first && len - gone <= p.most_listed as u64 && len.saturating_sub(back)
        <= p.most_low as u64
}

/// **Whether the batched requests of a step meet what the store asks** (`window_given`), by their
/// own numbers. `Err`: the batched request that does not, or `None` if the batch as a whole does
/// not.
pub(super) fn window_gives(p: &WindowPlan, u: &BatchPages<'_>, batch: &Batch) -> (r: Result<
    (),
    Option<usize>,
>)
    ensures
        r is Ok ==> window_given(*p, *u, *batch),
{
    let n = batch.requests.len();
    if p.w.back == 0 || n > p.k.w.requests as usize {
        return Err(None);
    }
    let mut s: usize = 0;
    while s < n
        invariant
            n == batch.requests@.len() && n <= p.k.w.requests && s <= n,
            forall|x: int| 0 <= x < s ==> #[trigger] request_window_given(*p, *u, *batch, x),
        decreases n - s,
    {
        if !request_meets(p, u, batch, s) {
            return Err(Some(s));
        }
        s += 1;
    }
    proof {
        reveal(window_given);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests;
