//! **The laws of a store whose requests write several units a step**, such as a state behind each
//! proposed token ([`many_guarded`], [`many_pairs`], [`many_aparts`]).
//!
//! Row `r` has `keeps` words of the table of written units. Word `j` of them names a unit exactly
//! where the row runs a step `j`, by the table of starts; no two words name one unit; and no word
//! names a unit that a row reads, its own or another's. A word that is 0 names none.
use super::apart_laws::ApartLaw;
use super::guarded::{Flat, GuardedLaw, Spot, WordSum};
use super::laws::{IndexedWordSum, IndexSum, WordPlace};
use super::list_laws::{flat, one, two};
use super::many::ManyPlan;
use super::pairs_laws::GuardedDistinctLaw;
use super::word_laws::live_of_class;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before},
    record_states::{unit_at, state_read_at, SpecUnitWords},
};
#[cfg(verus_keep_ghost)]
use super::{
    apart_laws::apart_holds,
    guarded::*,
    laws::*,
    list_laws::{lemma_points, lemma_starts_word, place_point},
    many::{is_short, many_given, many_known, request_asked, short_first, word_kept, word_named},
    pairs_laws::{pairs_hold, point_counts},
    states::{lemma_reads_at, lemma_writes_at},
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, word_of};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative, lemma_mul_unary_negation,
};
use vstd::prelude::*;

verus! {

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn many_law_if(k: ManyPlan, l: GuardedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        many_known(k, b, params, said, batch) ==> guarded_holds(b, params, l)
}

/// So is `l`.
#[verifier::opaque]
pub open spec fn many_pair(k: ManyPlan, l: GuardedDistinctLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        many_known(k, b, params, said, batch) ==> pairs_hold(b, params, l)
}

/// So is `a`.
#[verifier::opaque]
pub open spec fn many_apart(k: ManyPlan, a: ApartLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        many_known(k, b, params, said, batch) ==> apart_holds(b, params, a)
}

/// The words of the table of written units, where they are few enough to be counted.
// verus-lint: allow(no-new-open-spec): one product
pub open spec fn room_is(k: ManyPlan, room: u32) -> bool {
    room == k.of.w.requests * k.of.w.keeps
}

/// The table's words.
fn room_of(k: &ManyPlan) -> (r: Option<u32>)
    ensures
        r matches Some(n) ==> room_is(*k, n),
{
    k.of.w.requests.checked_mul(k.of.w.keeps)
}

/// **What the tables say of row `r` and of its word `j`**: the unit that the word names, the one
/// that the row reads, and where its steps start and end.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_words_of_request(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    r: int,
    j: int,
)
    requires
        many_known(k, b, params, said, batch) && 0 <= r < batch.requests@.len() && 0 <= j
            < k.of.w.keeps,
    ensures
        ({
            let (w, i) = (k.of.w, r * k.of.w.keeps + j);
            &&& k.of.live < params.len() && params[k.of.live as int] == batch.requests@.len()
                <= w.requests == k.starts.requests
            &&& 0 <= i < batch.requests@.len() * w.keeps <= w.requests * w.keeps && i == w.keeps * r
                + j && said.writes.len() == batch.requests@.len() * w.keeps && said.reads.len()
                == batch.requests@.len()
            &&& word_of(b, column_at(w.to_at, w.kind, w.requests * w.keeps), i) == said.writes[i]
                && word_of(b, column_at(w.from_at, w.kind, w.requests as int), r)
                == said.reads[r].from
            &&& word_of(b, column_at(k.starts.at, k.starts.kind, k.starts.requests + 1), r + 1)
                - word_of(b, column_at(k.starts.at, k.starts.kind, k.starts.requests + 1), r)
                == batch.requests@[r].count
            &&& (1 <= said.writes[i]) == word_named(k, said, batch, r, j) && 1
                <= batch.requests@[r].count
            &&& word_of(b, column_at(w.has_at, w.has_kind, w.requests as int), r)
                == if said.reads[r].has {
                1int
            } else {
                0int
            }
        }),
{
    reveal(many_known);
    reveal(many_given);
    let (w, n, i) = (k.of.w, batch.requests@.len() as int, r * k.of.w.keeps + j);
    let m = w.keeps as int;
    lemma_mul_is_commutative(r, m);
    lemma_mul_nonnegative(r, m);
    lemma_mul_is_distributive_add_other_way(m, r, 1);
    lemma_mul_basics(m);
    lemma_mul_inequality(r + 1, n, m);
    lemma_mul_inequality(n, w.requests as int, m);
    lemma_writes_at(b, w, said, i);
    lemma_reads_at(b, w, said, r);
    lemma_starts_word(b, k.starts, batch);
    lemma_next_tokens(batch, r);
    assert(word_of(b, column_at(k.starts.at, k.starts.kind, k.starts.requests + 1), r)
        == tokens_before(batch, r) && word_of(
        b,
        column_at(k.starts.at, k.starts.kind, k.starts.requests + 1),
        r + 1,
    ) == tokens_before(batch, r + 1));
    assert(word_kept(k, said, batch, r, j));
    assert(request_asked(k, said, batch, r));
}

/// The parameter of the rows that run is there.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_many_live(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
)
    requires
        many_known(k, b, params, said, batch),
    ensures
        k.of.live < params.len() && params[k.of.live as int] == batch.requests@.len()
            && k.of.w.keeps >= 1,
{
    reveal(many_known);
    reveal(many_given);
}

// ---------------------------------------------------------------- A word names a unit exactly
// where the row has the step
/// The points of a law over the words: the rows that run, and the `keeps` words of each.
// verus-lint: allow(no-new-open-spec): two bounds
pub open spec fn over_words(k: ManyPlan, l: GuardedLaw) -> bool {
    l.n == (Flat { c: 0, x: 0, y: 0, by: Some((1i64, k.of.live)) }) && l.m == Some(
        Flat { c: k.of.w.keeps as i64, x: 0, y: 0, by: None },
    )
}

/// Word `y` of row `x`.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn unit_spot(k: ManyPlan, room: u32) -> Spot {
    Spot {
        from: k.of.w.to_at,
        kind: k.of.w.kind,
        room,
        at: Flat { c: 0, x: k.of.w.keeps as i64, y: 1, by: None },
    }
}

/// The start of row `x`, or of the one after it.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn start_spot(k: ManyPlan, next: i64) -> Spot {
    Spot {
        from: k.starts.at,
        kind: k.starts.kind,
        room: (k.starts.requests + 1) as u32,
        at: Flat { c: next, x: 1, y: 0, by: None },
    }
}

/// `unit_spot`, as data.
pub(super) fn unit_word(k: &ManyPlan, room: u32) -> (r: Spot)
    ensures
        r == unit_spot(*k, room),
{
    Spot { from: k.of.w.to_at, kind: k.of.w.kind, room, at: flat(0, k.of.w.keeps as i64, 1) }
}

/// `start_spot`, as data.
pub(super) fn start_word(k: &ManyPlan, next: i64) -> (r: Spot)
    requires
        k.starts.requests < u32::MAX,
    ensures
        r == start_spot(*k, next),
{
    Spot {
        from: k.starts.at,
        kind: k.starts.kind,
        room: k.starts.requests + 1,
        at: flat(next, 1, 0),
    }
}

/// "The word names a unit": it, less 1.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn names_unit(k: ManyPlan, room: u32, s: WordSum) -> bool {
    s.sum == (Flat { c: -1i64, x: 0, y: 0, by: None }) && s.words@ =~= seq![
        (1i64, unit_spot(k, room)),
    ]
}

/// "The row has step `y`": where it ends, less where it starts, less `y` and 1.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn has_step(k: ManyPlan, s: WordSum) -> bool {
    s.sum == (Flat { c: -1i64, x: 0, y: -1i64, by: None }) && s.words@ =~= seq![
        (1i64, start_spot(k, 1)),
        (-1i64, start_spot(k, 0)),
    ]
}

/// A point of such a law is a row and one of its words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_word_point(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: GuardedLaw,
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && over_words(k, l),
    ensures
        names_param_of(params, l.n.by) && (l.m matches Some(m) ==> names_param_of(params, m.by)),
        in_law(params, l, p.0, p.1) ==> 0 <= p.0 < batch.requests@.len() && 0 <= p.1 < k.of.w.keeps,
{
    lemma_many_live(k, b, params, said, batch);
    lemma_mul_basics(0);
    lemma_mul_basics(params[k.of.live as int] as int);
}

/// `names_unit` is not below 0 exactly where the word names one, and is the word less 1.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_names_unit(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    s: (WordSum, u32),
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && names_unit(k, s.1, s.0) && room_is(k, s.1),
        0 <= p.0 < batch.requests@.len() && 0 <= p.1 < k.of.w.keeps,
    ensures
        reach_fits(params, s.0, p.0, p.1) && reach_value(b, params, s.0, p.0, p.1)
            == said.writes[p.0 * k.of.w.keeps + p.1] - 1,
{
    let (x, y) = p;
    lemma_words_of_request(k, b, params, said, batch, x, y);
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 2);
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_mul_basics(said.writes[x * k.of.w.keeps + y] as int);
}

/// `has_step` is not below 0 exactly where the row has the step.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_has_step(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    s: WordSum,
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && has_step(k, s) && k.starts.requests < u32::MAX,
        0 <= p.0 < batch.requests@.len() && 0 <= p.1 < k.of.w.keeps,
    ensures
        reach_fits(params, s, p.0, p.1) && reach_value(b, params, s, p.0, p.1)
            == batch.requests@[p.0].count - 1 - p.1,
{
    let (x, y) = p;
    lemma_words_of_request(k, b, params, said, batch, x, y);
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 3);
    let (first, end) = (
        word_of(b, column_at(k.starts.at, k.starts.kind, k.starts.requests + 1), x),
        word_of(b, column_at(k.starts.at, k.starts.kind, k.starts.requests + 1), x + 1),
    );
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_mul_basics(first);
    lemma_mul_basics(end);
    lemma_mul_unary_negation(1, y);
    lemma_mul_unary_negation(1, first);
}

/// The word of the table, as a term.
fn unit_term(k: &ManyPlan, room: u32, less: i64) -> (s: WordSum)
    ensures
        s.sum == (Flat { c: less, x: 0, y: 0, by: None }) && s.words@ =~= seq![
            (1i64, unit_spot(*k, room)),
        ],
{
    WordSum { sum: flat(less, 0, 0), words: one((1, unit_word(k, room))) }
}

/// Whether the row has the step, as a term.
fn step_term(k: &ManyPlan) -> (s: WordSum)
    requires
        k.starts.requests < u32::MAX,
    ensures
        has_step(*k, s),
{
    WordSum { sum: flat(-1, 0, -1), words: two((1, start_word(k, 1)), (-1, start_word(k, 0))) }
}

/// One of the two laws: a step has its unit (`units`), or a unit its step.
fn step_law(k: &ManyPlan, room: u32, units: bool) -> (l: GuardedLaw)
    requires
        room_is(*k, room) && k.starts.requests < u32::MAX && !k.pieces,
    ensures
        many_law_if(*k, l),
{
    let (word, step) = (unit_term(k, room, -1), step_term(k));
    let (guard, line) = if units {
        (step, word)
    } else {
        (word, step)
    };
    let n = Flat { c: 0, x: 0, y: 0, by: Some((1, k.of.live)) };
    let l = GuardedLaw { n, m: Some(flat(k.of.w.keeps as i64, 0, 0)), guards: one(guard), line };
    proof {
        reveal(many_law_if);
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
            many_known(*k, b, params, said, batch) implies guarded_holds(b, params, l) by {
            lemma_word_point(*k, b, params, said, batch, l, (0, 0));
            assert forall|x: int, y: int| #[trigger] in_law(params, l, x, y) implies place_point(
                b,
                params,
                l,
                x,
                y,
            ) by {
                lemma_word_point(*k, b, params, said, batch, l, (x, y));
                lemma_words_of_request(*k, b, params, said, batch, x, y);
                let (word, step) = if units {
                    (l.line, l.guards@[0])
                } else {
                    (l.guards@[0], l.line)
                };
                lemma_names_unit(*k, b, params, said, batch, (word, room), (x, y));
                lemma_has_step(*k, b, params, said, batch, step, (x, y));
                reveal(place_point);
                if guards_true(b, params, l, x, y) {
                    reveal(guards_true);
                    assert(reach_value(b, params, l.guards@[0], x, y) >= 0);
                }
            }
            lemma_points(b, params, l);
        }
    }
    l
}

// ---------------------------------------------------------------- A plan that takes pieces beside
// rows with proposed tokens
/// The words of a comparison of row `x + next`'s steps with `times` places, where it has a state
/// before it: `less` more than the steps are over them, or they over the steps (`short`).
// verus-lint: allow(no-new-open-spec): three words
pub open spec fn counts(
    k: ManyPlan,
    s: WordSum,
    next: i64,
    short: bool,
    times: int,
    less: i64,
) -> bool {
    let has = Spot {
        from: k.of.w.has_at,
        kind: k.of.w.has_kind,
        room: k.of.w.requests,
        at: Flat { c: next, x: 1, y: 0, by: None },
    };
    let (here, end) = (start_spot(k, next), start_spot(k, (next + 1) as i64));
    &&& s.sum == (Flat { c: -less as i64, x: 0, y: 0, by: None })
    &&& s.words@ =~= if short {
        seq![(1i64, here), (times as i64, has), (-1i64, end)]
    } else {
        seq![(1i64, end), (-1i64, here), (-times as i64, has)]
    }
}

/// The words of row `r` that a count reads: where its steps start and end, and whether it has a
/// state before them. Only these, so that `lemma_counts` carries no other fact of the row.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_count_words(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    r: int,
)
    requires
        many_known(k, b, params, said, batch) && 0 <= r < batch.requests@.len(),
        k.starts.requests < u32::MAX,
    ensures
        k.of.live < params.len() && params[k.of.live as int] == batch.requests@.len()
            <= k.of.w.requests == k.starts.requests && said.reads.len() == batch.requests@.len(),
        word_of(b, column_at(k.starts.at, k.starts.kind, start_spot(k, 0).room as int), r + 1)
            - word_of(b, column_at(k.starts.at, k.starts.kind, start_spot(k, 0).room as int), r)
            == batch.requests@[r].count,
        word_of(b, column_at(k.of.w.has_at, k.of.w.has_kind, k.of.w.requests as int), r)
            == if said.reads[r].has {
            1int
        } else {
            0int
        },
{
    lemma_many_live(k, b, params, said, batch);
    lemma_words_of_request(k, b, params, said, batch, r, 0);
    assert(start_spot(k, 0).room == k.starts.requests + 1);
}

/// What it says of the row.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_counts(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    s: (WordSum, (i64, bool, int, i64)),
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && counts(k, s.0, s.1.0, s.1.1, s.1.2, s.1.3)
            && k.starts.requests < u32::MAX,
        0 <= s.1.0 <= 1 && 0 <= s.1.2 <= u32::MAX && 0 <= s.1.3 <= 1,
        0 <= p.0 && p.0 + s.1.0 < batch.requests@.len(),
    ensures
        reach_fits(params, s.0, p.0, p.1),
        ({
            let r = p.0 + s.1.0;
            let places = if said.reads[r].has {
                s.1.2
            } else {
                0
            };
            let n = batch.requests@[r].count;
            reach_value(b, params, s.0, p.0, p.1) == (if s.1.1 {
                places - n
            } else {
                n - places
            }) - s.1.3
        }),
{
    let ((s, (next, short, times, less)), (x, y)) = (s, p);
    let r = x + next;
    lemma_count_words(k, b, params, said, batch, r);
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 4);
    let (first, end) = (
        spot_word(b, params, start_spot(k, next), x, y),
        spot_word(b, params, start_spot(k, (next + 1) as i64), x, y),
    );
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_mul_basics(first);
    lemma_mul_basics(end);
    lemma_mul_unary_negation(1, first);
    lemma_mul_unary_negation(1, end);
    lemma_mul_basics(times);
    lemma_mul_basics(-times);
    assert(s.words@.len() == 3);
}

/// `counts`, as a term.
pub(super) fn count_term(k: &ManyPlan, next: i64, short: bool, times: i64, less: i64) -> (s:
    WordSum)
    requires
        k.starts.requests < u32::MAX && 0 <= next <= 1 && 0 <= times <= u32::MAX && 0 <= less <= 1,
    ensures
        counts(*k, s, next, short, times as int, less),
{
    let (here, end) = (start_word(k, next), start_word(k, next + 1));
    let has = Spot {
        from: k.of.w.has_at,
        kind: k.of.w.has_kind,
        room: k.of.w.requests,
        at: flat(next, 1, 0),
    };
    let mut words: Vec<(i64, Spot)> = Vec::with_capacity(3);
    if short {
        words.push((1, here));
        words.push((times, has));
        words.push((-1, end));
    } else {
        words.push((1, end));
        words.push((-1, here));
        words.push((-times, has));
    }
    WordSum { sum: flat(-less, 0, 0), words }
}

/// The last word of row `x`, less 1.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn names_last(k: ManyPlan, room: u32, s: WordSum) -> bool {
    &&& s.sum == (Flat { c: -1i64, x: 0, y: 0, by: None })
    &&& s.words@ =~= seq![
        (
            1i64,
            Spot {
                from: k.of.w.to_at,
                kind: k.of.w.kind,
                room,
                at: Flat { c: (k.of.w.keeps - 1) as i64, x: k.of.w.keeps as i64, y: 0, by: None },
            },
        ),
    ]
}

/// It is not below 0 exactly where the word names a unit.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_names_last(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    s: (WordSum, u32),
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && names_last(k, s.1, s.0) && room_is(k, s.1),
        0 <= p.0 < batch.requests@.len(),
    ensures
        reach_fits(params, s.0, p.0, p.1) && (reach_value(b, params, s.0, p.0, p.1) >= 0
            <==> word_named(k, said, batch, p.0, k.of.w.keeps - 1)),
{
    let (x, j) = (p.0, k.of.w.keeps - 1);
    lemma_many_live(k, b, params, said, batch);
    lemma_words_of_request(k, b, params, said, batch, x, j);
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 2);
    lemma_mul_basics(p.1);
    lemma_mul_basics(said.writes[x * k.of.w.keeps + j] as int);
}

/// `names_last`, as a term.
fn last_term(k: &ManyPlan, room: u32) -> (s: WordSum)
    requires
        k.of.w.keeps > 0,
    ensures
        names_last(*k, room, s),
{
    let keeps = k.of.w.keeps as i64;
    let spot = Spot { from: k.of.w.to_at, kind: k.of.w.kind, room, at: flat(keeps - 1, keeps, 0) };
    WordSum { sum: flat(-1, 0, 0), words: one((1, spot)) }
}

/// What a plan that takes pieces asks of its rows' words, each a law.
#[derive(Clone, Copy)]
pub enum PieceLaw {
    /// A word before the last names a unit where a short row has the step.
    Unit,
    /// Where it names one the row has the step.
    Step,
    /// And is short.
    Short,
    /// The last word names a unit where a row with a state before it has as many steps as places,
    /// and in every other row.
    Last,
    /// And in no row else.
    Ends,
    /// The short rows stand before the pieces.
    First,
}

/// Law `x` in its terms.
pub closed spec fn piece_law_is(k: ManyPlan, room: u32, x: PieceLaw, l: GuardedLaw) -> bool {
    let (keeps, gs) = (k.of.w.keeps as int, l.guards@);
    let live = |less: i64| Flat { c: -less as i64, x: 0, y: 0, by: Some((1i64, k.of.live)) };
    let before = Some(Flat { c: (keeps - 1) as i64, x: 0, y: 0, by: None });
    &&& l.n == live(
        if x is First {
            1i64
        } else {
            0i64
        },
    ) && l.m == if x is Unit || x is Step || x is Short {
        before
    } else {
        None
    }
    &&& match x {
        PieceLaw::Unit => gs.len() == 2 && has_step(k, gs[0]) && counts(k, gs[1], 0, true, keeps, 0)
            && names_unit(k, room, l.line),
        PieceLaw::Step => gs.len() == 1 && names_unit(k, room, gs[0]) && has_step(k, l.line),
        PieceLaw::Short => gs.len() == 1 && names_unit(k, room, gs[0]) && counts(
            k,
            l.line,
            0,
            true,
            keeps,
            0,
        ),
        PieceLaw::Last => gs.len() == 1 && counts(k, gs[0], 0, false, keeps - 1, 1) && names_last(
            k,
            room,
            l.line,
        ),
        PieceLaw::Ends => gs.len() == 1 && names_last(k, room, gs[0]) && counts(
            k,
            l.line,
            0,
            false,
            keeps - 1,
            1,
        ),
        PieceLaw::First => gs.len() == 1 && counts(k, gs[0], 0, false, keeps, 1) && counts(
            k,
            l.line,
            1,
            false,
            keeps,
            1,
        ),
    }
}

/// Where a point of a law lies among the batched requests and their words, and what its guards say
/// there.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_piece_range(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: (GuardedLaw, PieceLaw, u32),
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && piece_law_is(k, l.2, l.1, l.0) && room_is(k, l.2),
        k.pieces && k.of.w.keeps > 1 && k.starts.requests < u32::MAX && in_law(
            params,
            l.0,
            p.0,
            p.1,
        ),
    ensures
        0 <= p.0 < batch.requests@.len() && (l.1 is First ==> p.0 + 1 < batch.requests@.len()),
        l.1 is Unit || l.1 is Step || l.1 is Short ==> 0 <= p.1 < k.of.w.keeps - 1,
        guards_true(b, params, l.0, p.0, p.1) ==> forall|i: int|
            0 <= i < l.0.guards@.len() ==> reach_value(
                b,
                params,
                #[trigger] l.0.guards@[i],
                p.0,
                p.1,
            ) >= 0,
{
    lemma_many_live(k, b, params, said, batch);
    lemma_mul_basics(params[k.of.live as int] as int);
    lemma_mul_basics(0);
    reveal(guards_true);
}

/// The laws of the words before the last of a short batched request hold at each of their points.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_short_request_point(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: (GuardedLaw, PieceLaw, u32),
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && piece_law_is(k, l.2, l.1, l.0) && room_is(k, l.2),
        k.pieces && k.of.w.keeps > 1 && k.starts.requests < u32::MAX && in_law(
            params,
            l.0,
            p.0,
            p.1,
        ),
        l.1 is Unit || l.1 is Step || l.1 is Short,
    ensures
        place_point(b, params, l.0, p.0, p.1),
{
    let ((l, which, room), (x, y), keeps) = (l, p, k.of.w.keeps as int);
    let gs = l.guards@;
    lemma_piece_range(k, b, params, said, batch, (l, which, room), p);
    lemma_words_of_request(k, b, params, said, batch, x, y);
    lemma_words_of_request(k, b, params, said, batch, x, 0);
    match which {
        PieceLaw::Unit => {
            lemma_has_step(k, b, params, said, batch, gs[0], (x, y));
            lemma_counts(k, b, params, said, batch, (gs[1], (0, true, keeps, 0)), (x, y));
            lemma_names_unit(k, b, params, said, batch, (l.line, room), (x, y));
        },
        PieceLaw::Step => {
            lemma_names_unit(k, b, params, said, batch, (gs[0], room), (x, y));
            lemma_has_step(k, b, params, said, batch, l.line, (x, y));
        },
        PieceLaw::Short => {
            lemma_names_unit(k, b, params, said, batch, (gs[0], room), (x, y));
            lemma_counts(k, b, params, said, batch, (l.line, (0, true, keeps, 0)), (x, y));
        },
        _ => {},
    }
    reveal(place_point);
}

/// The laws of a batched request's last word hold at each of their points.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_last_word_point(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: (GuardedLaw, PieceLaw, u32),
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && piece_law_is(k, l.2, l.1, l.0) && room_is(k, l.2),
        k.pieces && k.of.w.keeps > 1 && k.starts.requests < u32::MAX && in_law(
            params,
            l.0,
            p.0,
            p.1,
        ),
        l.1 is Last || l.1 is Ends,
    ensures
        place_point(b, params, l.0, p.0, p.1),
{
    let ((l, which, room), (x, y), keeps) = (l, p, k.of.w.keeps as int);
    let gs = l.guards@;
    lemma_piece_range(k, b, params, said, batch, (l, which, room), p);
    lemma_words_of_request(k, b, params, said, batch, x, 0);
    match which {
        PieceLaw::Last => {
            lemma_counts(k, b, params, said, batch, (gs[0], (0, false, keeps - 1, 1)), (x, y));
            lemma_names_last(k, b, params, said, batch, (l.line, room), (x, y));
        },
        PieceLaw::Ends => {
            lemma_names_last(k, b, params, said, batch, (gs[0], room), (x, y));
            lemma_counts(k, b, params, said, batch, (l.line, (0, false, keeps - 1, 1)), (x, y));
        },
        _ => {},
    }
    reveal(place_point);
}

/// The law that the short batched requests stand first holds at each of its points.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_short_first_point(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: (GuardedLaw, PieceLaw, u32),
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && piece_law_is(k, l.2, l.1, l.0) && room_is(k, l.2),
        k.pieces && k.of.w.keeps > 1 && k.starts.requests < u32::MAX && in_law(
            params,
            l.0,
            p.0,
            p.1,
        ),
        l.1 is First,
    ensures
        place_point(b, params, l.0, p.0, p.1),
{
    let ((l, which, room), (x, y), keeps) = (l, p, k.of.w.keeps as int);
    let gs = l.guards@;
    lemma_piece_range(k, b, params, said, batch, (l, which, room), p);
    lemma_words_of_request(k, b, params, said, batch, x, 0);
    lemma_counts(k, b, params, said, batch, (gs[0], (0, false, keeps, 1)), (x, y));
    lemma_counts(k, b, params, said, batch, (l.line, (1, false, keeps, 1)), (x, y));
    lemma_words_of_request(k, b, params, said, batch, x + 1, 0);
    assert(short_first(k, said, batch, x + 1)) by {
        reveal(many_known);
        reveal(many_given);
    }
    reveal(place_point);
}

/// It holds at each of its points.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_piece_point(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: (GuardedLaw, PieceLaw, u32),
    p: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && piece_law_is(k, l.2, l.1, l.0) && room_is(k, l.2),
        k.pieces && k.of.w.keeps > 1 && k.starts.requests < u32::MAX && in_law(
            params,
            l.0,
            p.0,
            p.1,
        ),
    ensures
        place_point(b, params, l.0, p.0, p.1),
{
    match l.1 {
        PieceLaw::Unit | PieceLaw::Step | PieceLaw::Short => lemma_short_request_point(
            k,
            b,
            params,
            said,
            batch,
            l,
            p,
        ),
        PieceLaw::Last | PieceLaw::Ends => lemma_last_word_point(k, b, params, said, batch, l, p),
        PieceLaw::First => lemma_short_first_point(k, b, params, said, batch, l, p),
    }
}

/// The law `x`.
fn piece_law(k: &ManyPlan, room: u32, x: PieceLaw) -> (l: GuardedLaw)
    requires
        room_is(*k, room) && k.starts.requests < u32::MAX && k.of.w.keeps > 1,
    ensures
        k.pieces ==> many_law_if(*k, l),
{
    let keeps = k.of.w.keeps as i64;
    let live = Flat {
        c: if matches!(x, PieceLaw::First) {
            -1
        } else {
            0
        },
        x: 0,
        y: 0,
        by: Some((1, k.of.live)),
    };
    let before = Some(flat(keeps - 1, 0, 0));
    let l = match x {
        PieceLaw::Unit => GuardedLaw {
            n: live,
            m: before,
            guards: two(step_term(k), count_term(k, 0, true, keeps, 0)),
            line: unit_term(k, room, -1),
        },
        PieceLaw::Step => GuardedLaw {
            n: live,
            m: before,
            guards: one(unit_term(k, room, -1)),
            line: step_term(k),
        },
        PieceLaw::Short => GuardedLaw {
            n: live,
            m: before,
            guards: one(unit_term(k, room, -1)),
            line: count_term(k, 0, true, keeps, 0),
        },
        PieceLaw::Last => GuardedLaw {
            n: live,
            m: None,
            guards: one(count_term(k, 0, false, keeps - 1, 1)),
            line: last_term(k, room),
        },
        PieceLaw::Ends => GuardedLaw {
            n: live,
            m: None,
            guards: one(last_term(k, room)),
            line: count_term(k, 0, false, keeps - 1, 1),
        },
        PieceLaw::First => GuardedLaw {
            n: live,
            m: None,
            guards: one(count_term(k, 0, false, keeps, 1)),
            line: count_term(k, 1, false, keeps, 1),
        },
    };
    proof {
        assert(piece_law_is(*k, room, x, l));
        if k.pieces {
            reveal(many_law_if);
            assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch|
             #[trigger]
                many_known(*k, b, params, said, batch) implies guarded_holds(b, params, l) by {
                lemma_many_live(*k, b, params, said, batch);
                assert forall|x0: int, y: int| #[trigger]
                    in_law(params, l, x0, y) implies place_point(b, params, l, x0, y) by {
                    lemma_piece_point(*k, b, params, said, batch, (l, x, room), (x0, y));
                }
                lemma_points(b, params, l);
            }
        }
    }
    l
}

/// **The laws of a store whose plan takes pieces beside rows with proposed tokens**, one a variant
/// of [`PieceLaw`].
fn piece_laws(k: &ManyPlan, room: u32) -> (r: Vec<GuardedLaw>)
    requires
        room_is(*k, room) && k.starts.requests < u32::MAX && k.of.w.keeps > 1 && k.pieces,
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] many_law_if(*k, r@[i]),
{
    let mut r = two(piece_law(k, room, PieceLaw::Unit), piece_law(k, room, PieceLaw::Step));
    r.push(piece_law(k, room, PieceLaw::Short));
    r.push(piece_law(k, room, PieceLaw::Last));
    r.push(piece_law(k, room, PieceLaw::Ends));
    r.push(piece_law(k, room, PieceLaw::First));
    r
}

/// The law by which a plan is known to take pieces ([`PieceLaw::Last`]). Nothing is claimed: who
/// asks looks for a fact that is it. `None`: the numbers do not fit.
pub fn law_of_pieces(k: &ManyPlan) -> (r: Option<GuardedLaw>) {
    match room_of(k) {
        Some(room) if k.starts.requests < u32::MAX && k.of.w.keeps > 1 => Some(
            piece_law(k, room, PieceLaw::Last),
        ),
        _ => None,
    }
}

/// **Word `j` of a row names a unit exactly where the row has step `j`**, each way a law.
pub fn many_guarded(k: &ManyPlan) -> (r: Vec<GuardedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] many_law_if(*k, r@[i]),
{
    if k.pieces {
        return match room_of(k) {
            Some(room) if k.starts.requests < u32::MAX && k.of.w.keeps > 1 => piece_laws(k, room),
            _ => Vec::new(),
        };
    }
    match room_of(k) {
        Some(room) if k.starts.requests < u32::MAX => two(
            step_law(k, room, true),
            step_law(k, room, false),
        ),
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------- No unit twice
/// Two words that both name a unit name two.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_two_words(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    p: (int, int),
    q: (int, int),
)
    requires
        many_known(k, b, params, said, batch) && p != q,
        0 <= p.0 < batch.requests@.len() && 0 <= p.1 < k.of.w.keeps && 0 <= q.0
            < batch.requests@.len() && 0 <= q.1 < k.of.w.keeps,
        said.writes[p.0 * k.of.w.keeps + p.1] >= 1,
    ensures
        said.writes[p.0 * k.of.w.keeps + p.1] != said.writes[q.0 * k.of.w.keeps + q.1],
{
    let m = k.of.w.keeps as int;
    lemma_words_of_request(k, b, params, said, batch, p.0, p.1);
    lemma_words_of_request(k, b, params, said, batch, q.0, q.1);
    lemma_mul_basics(m);
    if p.0 < q.0 {
        lemma_mul_inequality(p.0 + 1, q.0, m);
        lemma_mul_is_distributive_add_other_way(m, p.0, 1);
    } else if q.0 < p.0 {
        lemma_mul_inequality(q.0 + 1, p.0, m);
        lemma_mul_is_distributive_add_other_way(m, q.0, 1);
    }
    assert(p.0 * m + p.1 != q.0 * m + q.1);
    reveal(many_known);
    reveal(many_given);
}

/// **No two words name one unit.**
pub fn many_pairs(k: &ManyPlan) -> (r: Vec<GuardedDistinctLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] many_pair(*k, r@[i]),
{
    let Some(room) = room_of(k) else { return Vec::new() };
    let n = Flat { c: 0, x: 0, y: 0, by: Some((1, k.of.live)) };
    let of = GuardedLaw {
        n,
        m: Some(flat(k.of.w.keeps as i64, 0, 0)),
        guards: one(unit_term(k, room, -1)),
        line: unit_term(k, room, 0),
    };
    let l = GuardedDistinctLaw { of };
    proof {
        reveal(many_pair);
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
            many_known(*k, b, params, said, batch) implies pairs_hold(b, params, l) by {
            let m = k.of.w.keeps as int;
            lemma_word_point(*k, b, params, said, batch, of, (0, 0));
            assert forall|x: int, y: int| #[trigger] in_law(params, of, x, y) implies 0 <= x
                < batch.requests@.len() && 0 <= y < m && reach_fits(params, of.line, x, y)
                && reach_fits(params, of.guards@[0], x, y) && reach_value(b, params, of.line, x, y)
                == said.writes[x * m + y] && (guards_true(b, params, of, x, y) ==> said.writes[x * m
                + y] >= 1) by {
                lemma_word_point(*k, b, params, said, batch, of, (x, y));
                lemma_names_unit(*k, b, params, said, batch, (of.guards@[0], room), (x, y));
                lemma_line_word(b, params, of.guards@[0], of.line, x, y);
                if guards_true(b, params, of, x, y) {
                    reveal(guards_true);
                    assert(reach_value(b, params, of.guards@[0], x, y) >= 0);
                }
            }
            assert(law_reads(params, of)) by {
                reveal(law_reads);
            }
            assert forall|x: int, y: int, v: int, w: int| #[trigger]
                point_counts(b, params, of, x, y) && #[trigger] point_counts(b, params, of, v, w)
                    && (x != v || y != w) implies reach_value(b, params, of.line, x, y)
                != reach_value(b, params, of.line, v, w) by {
                assert(in_law(params, of, x, y) && in_law(params, of, v, w));
                lemma_two_words(*k, b, params, said, batch, (x, y), (v, w));
            }
            reveal(pairs_hold);
        }
    }
    one(l)
}

/// Two terms of the same words differ by their numbers.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_line_word(
    b: Seq<u8>,
    params: Seq<i64>,
    less: WordSum,
    whole: WordSum,
    x: int,
    y: int,
)
    requires
        less.words@ == whole.words@ && less.sum == (Flat { c: -1i64, x: 0, y: 0, by: None })
            && whole.sum == (Flat { c: 0i64, x: 0, y: 0, by: None }) && reach_fits(
            params,
            less,
            x,
            y,
        ),
    ensures
        reach_fits(params, whole, x, y) && reach_value(b, params, whole, x, y) == reach_value(
            b,
            params,
            less,
            x,
            y,
        ) + 1,
{
    reveal(reach_fits);
}

// ---------------------------------------------------------------- Nobody writes what a row reads
/// Word `j` of the row, or the unit that it reads.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn unit_line(p: WordPlace, less: i64, l: IndexedWordSum) -> bool {
    l.sum == (IndexSum { c: less, d: 0, by: None }) && l.words@ =~= seq![(1i64, p)]
}

/// The word at `p`, `less` more.
fn line_at(p: WordPlace, less: i64) -> (l: IndexedWordSum)
    ensures
        unit_line(p, less, l),
{
    IndexedWordSum { sum: IndexSum { c: less, d: 0, by: None }, words: one((1, p)) }
}

/// Its value.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_line_at(
    b: Seq<u8>,
    params: Seq<i64>,
    l: IndexedWordSum,
    p: WordPlace,
    less: i64,
    d: int,
)
    requires
        unit_line(p, less, l) && place_fits(params, p, d),
    ensures
        line_fits(params, l, d) && line_value(b, params, l, d) == less + place_word(
            b,
            params,
            p,
            d,
        ),
{
    reveal(line_fits);
    reveal_with_fuel(words_value, 2);
    lemma_mul_basics(d);
    lemma_mul_basics(place_word(b, params, p, d));
}

/// A word that names a unit is none that a row reads: one instance of what the owner gave.
proof fn lemma_written_not_read(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    id: (int, int),
)
    requires
        many_known(k, b, params, said, batch),
        0 <= id.0 < batch.requests@.len() * k.of.w.keeps && 0 <= id.1 < batch.requests@.len(),
        said.writes[id.0] >= 1,
    ensures
        said.writes[id.0] != said.reads[id.1].from,
{
    reveal(many_known);
    reveal(many_given);
}

/// The law of word `j`.
fn apart_at(k: &ManyPlan, room: u32, j: u32) -> (a: ApartLaw)
    requires
        room_is(*k, room) && j < k.of.w.keeps && k.of.live < k.of.params,
    ensures
        many_apart(*k, a),
{
    let w = &k.of.w;
    let from = WordPlace {
        from: w.from_at,
        kind: w.kind,
        room: w.requests,
        at: IndexSum { c: 0, d: 1, by: None },
    };
    let to = WordPlace {
        from: w.to_at,
        kind: w.kind,
        room,
        at: IndexSum { c: j as i64, d: w.keeps as i64, by: None },
    };
    let counts = live_of_class(k.of.live);
    let a = ApartLaw {
        left_count: counts,
        left: line_at(from, 0),
        right_count: counts,
        guard: line_at(to, -1),
        right: line_at(to, 0),
    };
    proof {
        reveal(many_apart);
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
            many_known(*k, b, params, said, batch) implies apart_holds(b, params, a) by {
            let (n, m) = (batch.requests@.len() as int, k.of.w.keeps as int);
            lemma_many_live(*k, b, params, said, batch);
            assert(sum_value(counts, params, 0) == n);
            assert forall|d: int| 0 <= d < n implies #[trigger] line_fits(params, a.left, d)
                && line_value(b, params, a.left, d) == said.reads[d].from by {
                lemma_words_of_request(*k, b, params, said, batch, d, j as int);
                lemma_mul_basics(d);
                lemma_line_at(b, params, a.left, from, 0, d);
            }
            assert forall|x: int| 0 <= x < n implies #[trigger] line_fits(params, a.right, x)
                && line_fits(params, a.guard, x) && line_value(b, params, a.right, x)
                == said.writes[x * m + j] && line_value(b, params, a.guard, x) == said.writes[x * m
                + j] - 1 && 0 <= x * m + j < n * m by {
                lemma_words_of_request(*k, b, params, said, batch, x, j as int);
                lemma_line_at(b, params, a.right, to, 0, x);
                lemma_line_at(b, params, a.guard, to, -1i64, x);
            }
            assert forall|d: int, x: int|
                0 <= d < n && 0 <= x < n && line_value(b, params, a.guard, x)
                    >= 0 implies #[trigger] line_value(b, params, a.left, d)
                != #[trigger] line_value(b, params, a.right, x) by {
                assert(line_fits(params, a.left, d) && line_fits(params, a.right, x));
                lemma_written_not_read(*k, b, params, said, batch, (x * m + j, d));
            }
            reveal(apart_holds);
        }
    }
    a
}

/// **No row writes a unit that a row reads**, its own or another's: a law for each of a row's
/// words.
pub fn many_aparts(k: &ManyPlan) -> (r: Vec<ApartLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] many_apart(*k, r@[i]),
{
    let mut r: Vec<ApartLaw> = Vec::new();
    let Some(room) = room_of(k) else { return r };
    if k.of.live >= k.of.params as u64 {
        return r;
    }
    let mut j: u32 = 0;
    while j < k.of.w.keeps
        invariant
            j <= k.of.w.keeps && room_is(*k, room) && k.of.live < k.of.params,
            forall|i: int| 0 <= i < r@.len() ==> #[trigger] many_apart(*k, r@[i]),
        decreases k.of.w.keeps - j,
    {
        r.push(apart_at(k, room, j));
        j += 1;
    }
    r
}

} // verus!
