//! **What a law of a block's words says**: numbers and words of the block's tables, which a step
//! has written, of which a sum is not below 0. It names no memory, no upload and no fact of a plan.
//! The engine matches the facts that a plan's contracts state with such laws, and has the way from
//! the block into the GPU's memory once for all of them (coral-runtime-table-checks,
//! `written::guarded`).
//!
//! So whoever writes a table says what it wrote in these words alone: the engine for its own
//! tables, and a plugin for the tables of its kernel (`table_writer`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, word_width};
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// Word `i` of the words of kind `kind` that begin at byte `from` of block `b`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn word_at(b: Seq<u8>, from: int, kind: WordKindData, i: int) -> int {
    let w = word_width(kind.den()) as int;
    decode_word(kind.den(), b.subrange(from + i * w, from + i * w + w))
}

/// The parameter that a term reads is one of `params`.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn names_param_of(params: Seq<i64>, by: Option<(i64, u64)>) -> bool {
    by matches Some(k) ==> k.1 < params.len()
}

/// What the parameter adds.
// verus-lint: allow(no-new-open-spec): one product
pub open spec fn by_value(params: Seq<i64>, by: Option<(i64, u64)>) -> int {
    match by {
        Some(k) => k.0 * params[k.1 as int],
        None => 0,
    }
}

// ---------------------------------------------------------------- The numbers of a term
/// `c + x * (the first coordinate) + y * (the second) + k * (parameter p)`, where `by` is `(k, p)`.
#[derive(Clone, Copy)]
pub struct Flat {
    /// The number.
    pub c: i64,
    /// How often the first coordinate counts.
    pub x: i64,
    /// How often the second does.
    pub y: i64,
    /// A parameter, and how often it counts.
    pub by: Option<(i64, u64)>,
}

/// Its value at `(x, y)`.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn flat_value(s: Flat, params: Seq<i64>, x: int, y: int) -> int {
    s.c + s.x * x + s.y * y + by_value(params, s.by)
}

// ---------------------------------------------------------------- Laws
/// A word that goes with a point: word `at` of the `room` words of kind `kind` that begin at byte
/// `from` of the block.
#[derive(Clone, Copy)]
pub struct Spot {
    /// The table's first byte in the block.
    pub from: usize,
    /// The kind of its words.
    pub kind: WordKindData,
    /// How many words it has.
    pub room: u32,
    /// Which word, at a point.
    pub at: Flat,
}

/// The word at `(x, y)`.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills
pub open spec fn spot_word(b: Seq<u8>, params: Seq<i64>, p: Spot, x: int, y: int) -> int {
    word_at(b, p.from as int, p.kind, flat_value(p.at, params, x, y))
}

/// The word at `(x, y)` is one of the table's, and the parameter that its place reads is there.
// verus-lint: allow(no-new-open-spec): a range
pub open spec fn spot_fits(params: Seq<i64>, p: Spot, x: int, y: int) -> bool {
    names_param_of(params, p.at.by) && 0 <= flat_value(p.at, params, x, y) < p.room
}

/// A sum of words, each some times, over a number, the two coordinates and a parameter.
pub struct WordSum {
    /// The part without words.
    pub sum: Flat,
    /// The words, and how often each counts.
    pub words: Vec<(i64, Spot)>,
}

/// The first `n` words at `(x, y)`.
// verus-lint: allow(bytes, no-new-open-spec): a sum over a list, unfolded a word at a time
pub open spec fn spots_value(
    b: Seq<u8>,
    params: Seq<i64>,
    ws: Seq<(i64, Spot)>,
    x: int,
    y: int,
    n: nat,
) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        spots_value(b, params, ws, x, y, (n - 1) as nat) + ws[n - 1].0 * spot_word(
            b,
            params,
            ws[n - 1].1,
            x,
            y,
        )
    }
}

/// The sum at `(x, y)`.
// verus-lint: allow(bytes, no-new-open-spec): one sum over the block's words
pub open spec fn reach_value(b: Seq<u8>, params: Seq<i64>, l: WordSum, x: int, y: int) -> int {
    flat_value(l.sum, params, x, y) + spots_value(b, params, l.words@, x, y, l.words@.len())
}

/// The sum's parameter is there, and each word that it reads at `(x, y)` is one of its table's
/// (`spot_fits`).
#[verifier::opaque]
pub open spec fn reach_fits(params: Seq<i64>, l: WordSum, x: int, y: int) -> bool {
    &&& names_param_of(params, l.sum.by)
    &&& forall|i: int|
        0 <= i < l.words@.len() ==> spot_fits(params, (#[trigger] l.words@[i]).1, x, y)
}

/// **A guarded law:** at each `x` in `0 .. n` and `y` in `0 .. m` where no guard is below 0, `line`
/// is not below 0. Without `m` the law has one coordinate, and `y` is 0.
pub struct GuardedLaw {
    /// How many values the first coordinate has: a number and a parameter, for its value is taken
    /// at `(0, 0)`.
    pub n: Flat,
    /// How many the second has, `None` for a law of one coordinate.
    pub m: Option<Flat>,
    /// Where it holds.
    pub guards: Vec<WordSum>,
    /// What is not below 0 there.
    pub line: WordSum,
}

/// `(x, y)` is a point of the law.
// verus-lint: allow(no-new-open-spec): two ranges
pub open spec fn in_law(params: Seq<i64>, l: GuardedLaw, x: int, y: int) -> bool {
    &&& 0 <= x < flat_value(l.n, params, 0, 0)
    &&& 0 <= y < match l.m {
        Some(m) => flat_value(m, params, 0, 0),
        None => 1,
    }
}

/// No guard is below 0 there.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn guards_true(b: Seq<u8>, params: Seq<i64>, l: GuardedLaw, x: int, y: int) -> bool {
    forall|i: int|
        0 <= i < l.guards@.len() ==> reach_value(b, params, #[trigger] l.guards@[i], x, y) >= 0
}

/// The parameters of its bounds are there, and every word that it reads is one of its table's.
#[verifier::opaque]
pub open spec fn law_reads(params: Seq<i64>, l: GuardedLaw) -> bool {
    &&& names_param_of(params, l.n.by) && (l.m matches Some(m) ==> names_param_of(params, m.by))
    &&& forall|x: int, y: int| #[trigger]
        in_law(params, l, x, y) ==> reach_fits(params, l.line, x, y) && forall|i: int|
            0 <= i < l.guards@.len() ==> reach_fits(params, #[trigger] l.guards@[i], x, y)
}

/// **The law is true of block `b`** under `params`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn guarded_holds(b: Seq<u8>, params: Seq<i64>, l: GuardedLaw) -> bool {
    &&& law_reads(params, l)
    &&& forall|x: int, y: int| #[trigger]
        in_law(params, l, x, y) && guards_true(b, params, l, x, y) ==> reach_value(
            b,
            params,
            l.line,
            x,
            y,
        ) >= 0
}

// ---------------------------------------------------------------- One point at a time
/// What a law has to say at one point.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn place_point(b: Seq<u8>, params: Seq<i64>, l: GuardedLaw, x: int, y: int) -> bool {
    &&& reach_fits(params, l.line, x, y) && forall|i: int|
        0 <= i < l.guards@.len() ==> reach_fits(params, #[trigger] l.guards@[i], x, y)
    &&& guards_true(b, params, l, x, y) ==> reach_value(b, params, l.line, x, y) >= 0
}

/// A law that says it at each of its points holds.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_points(b: Seq<u8>, params: Seq<i64>, l: GuardedLaw)
    requires
        names_param_of(params, l.n.by) && (l.m matches Some(m) ==> names_param_of(params, m.by)),
        forall|x: int, y: int| #[trigger]
            in_law(params, l, x, y) ==> place_point(b, params, l, x, y),
    ensures
        guarded_holds(b, params, l),
{
    reveal(guarded_holds);
    reveal(law_reads);
    reveal(place_point);
}

} // verus!
