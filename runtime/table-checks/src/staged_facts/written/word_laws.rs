//! **Laws of one word for each batched request**: the word is at least a number, or at most a
//! number or a count. Such a law holds for each batched request, or for each one where another word
//! says so. All laws of the pick table, the feed table and the client leaves have this form.
use super::guarded::{Flat, GuardedLaw, WordSum, Spot};
#[cfg(verus_keep_ghost)]
use super::guarded::{
    guarded_holds, guards_true, in_law, law_reads, reach_fits, reach_value, spots_value,
};
#[cfg(verus_keep_ghost)]
use super::laws::IndexedLaw;
use super::laws::{IndexedWordSum, WordPlace, IndexSum};
#[cfg(verus_keep_ghost)]
use super::laws::{
    names_param_of, law_holds, line_fits, line_true, line_value, place_fits, place_word, sum_value,
    words_value,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_unary_negation};
use vstd::prelude::*;

verus! {

/// A bound of a word `x`: `sum + x >= 0` (`up`), or `sum - x >= 0`.
#[derive(Clone, Copy)]
pub struct WordBound {
    /// The word is added to the sum (`true`) or subtracted from it.
    pub up: bool,
    /// The number, and the parameter if there is one.
    pub sum: IndexSum,
}

/// The bound does not depend on the batched request, and the plan has its parameter.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn side_fits(params: Seq<i64>, s: WordBound) -> bool {
    s.sum.d == 0 && names_param_of(params, s.sum.by)
}

/// `x` keeps the bound.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn keeps(params: Seq<i64>, s: WordBound, x: int) -> bool {
    sum_value(s.sum, params, 0) + (if s.up {
        x
    } else {
        -x
    }) >= 0
}

/// At least `lo`. `None` for the least `i64`, whose negative does not fit an `i64`.
pub fn least(lo: i64) -> (r: Option<WordBound>)
    ensures
        r matches Some(s) ==> s.sum.d == 0 && s.sum.by is None && forall|params: Seq<i64>, x: int|
         #[trigger]
            keeps(params, s, x) <==> x >= lo,
{
    if lo == i64::MIN {
        return None;
    }
    Some(WordBound { up: true, sum: IndexSum { c: -lo, d: 0, by: None } })
}

/// At most `hi`.
pub fn most(hi: i64) -> (s: WordBound)
    ensures
        s.sum.d == 0 && s.sum.by is None && forall|params: Seq<i64>, x: int| #[trigger]
            keeps(params, s, x) <==> x <= hi,
{
    WordBound { up: false, sum: IndexSum { c: hi, d: 0, by: None } }
}

/// Below parameter `p`.
pub fn below(p: u64) -> (s: WordBound)
    ensures
        s.sum.d == 0 && s.sum.by == Some((1i64, p)) && forall|params: Seq<i64>, x: int| #[trigger]
            keeps(params, s, x) <==> x < params[p as int],
{
    let s = WordBound { up: false, sum: IndexSum { c: -1, d: 0, by: Some((1, p)) } };
    proof {
        assert forall|params: Seq<i64>, x: int| #[trigger]
            keeps(params, s, x) <==> x < params[p as int] by {
            lemma_mul_basics(params[p as int] as int);
        }
    }
    s
}

/// `l` is the line of bound `s` of the word at `p`.
#[verifier::opaque]
pub open spec fn line_is(l: IndexedWordSum, p: WordPlace, s: WordBound) -> bool {
    l.sum == s.sum && l.words@ =~= seq![
        (
            if s.up {
                1i64
            } else {
                -1i64
            },
            p,
        ),
    ]
}

/// The line of bound `s` of the word at `p`.
pub fn line_of(p: WordPlace, s: WordBound) -> (l: IndexedWordSum)
    ensures
        line_is(l, p, s),
{
    proof {
        reveal(line_is);
    }
    IndexedWordSum { sum: s.sum, words: vec![(if s.up { 1 } else { -1 }, p)] }
}

/// The line has a value if the word lies in its table. The value is not below 0 exactly if the word
/// keeps the bound.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_line_is(
    b: Seq<u8>,
    params: Seq<i64>,
    l: IndexedWordSum,
    ps: (WordPlace, WordBound),
    d: int,
)
    requires
        line_is(l, ps.0, ps.1) && side_fits(params, ps.1) && place_fits(params, ps.0, d),
    ensures
        line_fits(params, l, d),
        line_value(b, params, l, d) >= 0 <==> keeps(params, ps.1, place_word(b, params, ps.0, d)),
{
    reveal(line_is);
    reveal(line_fits);
    reveal_with_fuel(words_value, 2);
    let x = place_word(b, params, ps.0, d);
    lemma_mul_basics(x);
    lemma_mul_basics(d);
    lemma_mul_unary_negation(1, x);
}

/// A line with no number and no parameter has the value of its word.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_plain_line(b: Seq<u8>, params: Seq<i64>, l: IndexedWordSum, p: WordPlace, d: int)
    requires
        line_is(l, p, WordBound { up: true, sum: IndexSum { c: 0, d: 0, by: None } }),
    ensures
        line_value(b, params, l, d) == place_word(b, params, p, d),
{
    reveal(line_is);
    reveal_with_fuel(words_value, 2);
    lemma_mul_basics(place_word(b, params, p, d));
    lemma_mul_basics(d);
}

/// The word at `p` lies in its table at `d` and keeps the bound there.
// verus-lint: allow(bytes, no-new-open-spec): the term that `lemma_word_law` is matched on
pub open spec fn word_keeps(
    b: Seq<u8>,
    params: Seq<i64>,
    ps: (WordPlace, WordBound),
    d: int,
) -> bool {
    place_fits(params, ps.0, d) && keeps(params, ps.1, place_word(b, params, ps.0, d))
}

/// **If a word keeps its bound at each place, that is a law.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_word_law(b: Seq<u8>, params: Seq<i64>, l: IndexedLaw, ps: (WordPlace, WordBound))
    requires
        line_is(l.line, ps.0, ps.1) && side_fits(params, ps.1) && names_param_of(
            params,
            l.count.by,
        ),
        forall|d: int|
            0 <= d < sum_value(l.count, params, 0) ==> #[trigger] word_keeps(b, params, ps, d),
    ensures
        law_holds(b, params, l),
{
    reveal(law_holds);
    assert forall|d: int| 0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
        b,
        params,
        l.line,
        d,
    ) by {
        assert(word_keeps(b, params, ps, d));
        lemma_line_is(b, params, l.line, ps, d);
    }
}

/// `s` over two coordinates. The second one does not count.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn flat(s: IndexSum) -> Flat {
    Flat { c: s.c, x: s.d, y: 0, by: s.by }
}

/// `l` is the line of bound `s` of the word at `p`, in the form of a guarded law.
#[verifier::opaque]
pub open spec fn reach_line(l: WordSum, p: WordPlace, s: WordBound) -> bool {
    l.sum == flat(s.sum) && l.words@ =~= seq![
        (
            if s.up {
                1i64
            } else {
                -1i64
            },
            Spot { from: p.from, kind: p.kind, room: p.room, at: flat(p.at) },
        ),
    ]
}

/// `flat`, computed.
fn flat_of(s: IndexSum) -> (r: Flat)
    ensures
        r == flat(s),
{
    Flat { c: s.c, x: s.d, y: 0, by: s.by }
}

/// The line of bound `s` of the word at `p`, in the form of a guarded law.
fn reach_of(p: WordPlace, s: WordBound) -> (l: WordSum)
    ensures
        reach_line(l, p, s),
{
    proof {
        reveal(reach_line);
    }
    let spot = Spot { from: p.from, kind: p.kind, room: p.room, at: flat_of(p.at) };
    WordSum { sum: flat_of(s.sum), words: vec![(if s.up { 1 } else { -1 }, spot)] }
}

/// The value of that line, as `lemma_line_is` has it of a plain line.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_reach_line(
    b: Seq<u8>,
    params: Seq<i64>,
    l: WordSum,
    ps: (WordPlace, WordBound),
    d: int,
)
    requires
        reach_line(l, ps.0, ps.1) && side_fits(params, ps.1) && place_fits(params, ps.0, d),
    ensures
        reach_fits(params, l, d, 0),
        reach_value(b, params, l, d, 0) >= 0 <==> keeps(
            params,
            ps.1,
            place_word(b, params, ps.0, d),
        ),
{
    reveal(reach_line);
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 2);
    let x = place_word(b, params, ps.0, d);
    lemma_mul_basics(x);
    lemma_mul_basics(d);
    lemma_mul_unary_negation(1, x);
}

/// `l` says of each of `rows` places: if the word at `qt.0` keeps the bound `qt.1`, the word at
/// `ps.0` keeps `ps.1`.
#[verifier::opaque]
pub open spec fn under_is(
    l: GuardedLaw,
    counts: IndexSum,
    qt: (WordPlace, WordBound),
    ps: (WordPlace, WordBound),
) -> bool {
    l.n == flat(counts) && l.m is None && l.guards@.len() == 1 && reach_line(
        l.guards@[0],
        qt.0,
        qt.1,
    ) && reach_line(l.line, ps.0, ps.1)
}

/// The law that `under_is` describes.
pub fn guarded_word_law(
    counts: IndexSum,
    qt: (WordPlace, WordBound),
    ps: (WordPlace, WordBound),
) -> (l: GuardedLaw)
    ensures
        under_is(l, counts, qt, ps),
{
    proof {
        reveal(under_is);
    }
    GuardedLaw {
        n: flat_of(counts),
        m: None,
        guards: vec![reach_of(qt.0, qt.1)],
        line: reach_of(ps.0, ps.1),
    }
}

/// Both words lie in their tables at `d`, and if the first one keeps its bound, so does the second.
// verus-lint: allow(bytes, no-new-open-spec): the term that `lemma_under` is matched on
pub open spec fn word_keeps_if(
    b: Seq<u8>,
    params: Seq<i64>,
    qt: (WordPlace, WordBound),
    ps: (WordPlace, WordBound),
    d: int,
) -> bool {
    place_fits(params, qt.0, d) && place_fits(params, ps.0, d) && (keeps(
        params,
        qt.1,
        place_word(b, params, qt.0, d),
    ) ==> keeps(params, ps.1, place_word(b, params, ps.0, d)))
}

/// **If a word keeps its bound wherever another word keeps its own, that is a law.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_under(
    b: Seq<u8>,
    params: Seq<i64>,
    l: GuardedLaw,
    counts: IndexSum,
    qt: (WordPlace, WordBound),
    ps: (WordPlace, WordBound),
)
    requires
        under_is(l, counts, qt, ps) && side_fits(params, qt.1) && side_fits(params, ps.1)
            && names_param_of(params, counts.by) && counts.d == 0,
        forall|d: int|
            0 <= d < sum_value(counts, params, 0) ==> #[trigger] word_keeps_if(
                b,
                params,
                qt,
                ps,
                d,
            ),
    ensures
        guarded_holds(b, params, l),
{
    reveal(under_is);
    assert forall|x: int, y: int| #[trigger] in_law(params, l, x, y) implies reach_fits(
        params,
        l.line,
        x,
        y,
    ) && reach_fits(params, l.guards@[0], x, y) && (guards_true(b, params, l, x, y) ==> reach_value(
        b,
        params,
        l.line,
        x,
        y,
    ) >= 0) by {
        assert(y == 0 && 0 <= x < sum_value(counts, params, 0));
        assert(word_keeps_if(b, params, qt, ps, x));
        lemma_reach_line(b, params, l.guards@[0], qt, x);
        lemma_reach_line(b, params, l.line, ps, x);
        if guards_true(b, params, l, x, y) {
            reveal(guards_true);
            assert(reach_value(b, params, l.guards@[0], x, y) >= 0);
        }
    }
    reveal(guarded_holds);
    reveal(law_reads);
}

/// The number of places that the class has.
pub fn all_of_class(n: u32) -> (s: IndexSum)
    ensures
        s == (IndexSum { c: n as i64, d: 0, by: None }) && forall|params: Seq<i64>| #[trigger]
            sum_value(s, params, 0) == n,
{
    IndexSum { c: n as i64, d: 0, by: None }
}

/// The number that parameter `p` has.
pub fn live_of_class(p: u64) -> (s: IndexSum)
    ensures
        s == (IndexSum { c: 0, d: 0, by: Some((1i64, p)) }) && forall|params: Seq<i64>| #[trigger]
            sum_value(s, params, 0) == params[p as int],
{
    let s = IndexSum { c: 0, d: 0, by: Some((1, p)) };
    proof {
        assert forall|params: Seq<i64>| #[trigger] sum_value(s, params, 0) == params[p as int] by {
            lemma_mul_basics(params[p as int] as int);
        }
    }
    s
}

/// The table that starts at `from` and has one word for each place `d`.
pub fn each(from: usize, kind: coral_spec::model::value::WordKindData, room: u32) -> (p: WordPlace)
    ensures
        p == spec_word_per_index(from, kind, room),
{
    WordPlace { from, kind, room, at: IndexSum { c: 0, d: 1, by: None } }
}

/// `each`, as the proof reads it.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn spec_word_per_index(
    from: usize,
    kind: coral_spec::model::value::WordKindData,
    room: u32,
) -> WordPlace {
    WordPlace { from, kind, room, at: IndexSum { c: 0, d: 1, by: None } }
}

/// The word of such a table at `d`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_each(b: Seq<u8>, params: Seq<i64>, p: WordPlace, d: int)
    requires
        p == spec_word_per_index(p.from, p.kind, p.room),
    ensures
        place_fits(params, p, d) <==> 0 <= d < p.room,
        place_word(b, params, p, d) == coral_plan_input_tables::column::word_of(
            b,
            coral_plan_input_tables::column::column_at(p.from, p.kind, p.room as int),
            d,
        ),
{
    lemma_mul_basics(d);
}

} // verus!
