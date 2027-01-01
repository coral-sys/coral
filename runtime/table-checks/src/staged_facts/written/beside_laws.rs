//! **The laws of the lists that split a step's requests between two kernels** ([`beside_laws`]).
//! All have one form, with the list as its parameter.
//!
//! What a list says of a request depends on its side: a short one has a state before it and a place
//! for each of its steps, any other is a piece. For the requests of one side a list repeats a word
//! of the step's own tables, or its own next word, or holds 0 ([`Tells`]). After the live requests
//! it holds 0, or the last start. Every word of it also lies between two numbers ([`WordBound`]).
//!
//! Each of these is a guarded law in two halves: the list's word less the other word, and the other
//! word less the list's. Two single words have laws of their own ([`Alone`]). That the list has
//! these words is the writer's theorem (`beside_written`).
use super::super::record_write_beside::{SplitListTable, SplitListRole};
use super::guarded::{Flat, GuardedLaw, Spot, WordSum};
use super::laws::{IndexedWordSum, IndexedLaw, IndexSum, WordPlace};
use super::list_laws::{flat, one, two};
use super::many::ManyPlan;
use super::many_laws::{count_term, start_word, unit_word};
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_no_more_tokens, tokens_before},
    record_states::{starts_say, unit_at, state_read_at, SpecUnitWords},
};
#[cfg(verus_keep_ghost)]
use super::{
    beside::{beside_word, beside_written, front, lemma_front, short_request},
    guarded::*,
    laws::{names_param_of, law_holds, line_fits, line_true, sum_value, words_value},
    list_laws::{lemma_points, lemma_starts_word, place_point, starts_words},
    many::{many_given, many_known, request_asked},
    many_laws::{
        counts, lemma_count_words, lemma_counts, lemma_many_live, lemma_words_of_request,
        start_spot, unit_spot,
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, word_of};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    mul::{
        lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative, lemma_mul_unary_negation,
    },
};
use vstd::prelude::*;

mod same;
#[cfg(verus_keep_ghost)]
use same::{lemma_index_value, lemma_own_word, lemma_rise, lemma_same, point_of, same_there};

/// What the lists say, in a module of its own: Verus generates undocumented accessors for variants
/// that carry data.
mod told {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// What the list says of the requests of one side.
#[derive(Clone, Copy)]
pub enum Tells {
    /// The units that a short request writes.
    Units,
    /// The unit of a short request's last step, by how many steps it has.
    Step,
    /// The unit in the request's last place.
    Last,
    /// The unit that a short request reads, which stands after those that it writes.
    Old,
    /// Where the request's steps start, or where the next one's do (`true`).
    Start(bool),
    /// The next word of the list: the request has no step in this kernel.
    Level,
    /// 0.
    Nothing,
    /// 0, after the requests that run.
    Tail,
    /// The next word of the list, after the requests that run.
    TailLevel,
}

/// What is said of one word of the list.
#[derive(Clone, Copy)]
pub enum Alone {
    /// The first start of the short requests is 0: not below it (`true`), or not above it.
    First(bool),
    /// The last start of the pieces is not below the steps.
    End,
}

} // verus!
}
pub use told::{Alone, Tells};

verus! {

// ---------------------------------------------------------------- What a list says
/// What verified startup knows of one list.
#[derive(Clone, Copy)]
pub struct BesidePlan {
    /// The store whose requests the list splits.
    pub k: ManyPlan,
    /// The list.
    pub t: SplitListTable,
    /// The parameter that counts the step's batch tokens.
    pub steps: u64,
}

/// What a record wrote of the store and of the list, and what the store's owner gave.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn beside_known(
    p: BesidePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
) -> bool {
    &&& many_known(p.k, b, params, said, batch) && beside_written(b, p.t, said, batch)
    &&& p.steps < params.len() ==> params[p.steps as int] == tokens_before(
        batch,
        batch.requests@.len() as int,
    )
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn beside_law(p: BesidePlan, l: GuardedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        beside_known(p, b, params, said, batch) ==> guarded_holds(b, params, l)
}

/// The law `l`, which has no guard, is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn beside_line(p: BesidePlan, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        beside_known(p, b, params, said, batch) ==> law_holds(b, params, l)
}

/// The list is one of starts.
// verus-lint: allow(no-new-open-spec): two of six cases
pub open spec fn of_starts(w: SplitListRole) -> bool {
    w is RunStarts || w is WordStarts
}

/// How many words the list has for each request.
// verus-lint: allow(no-new-open-spec): one number a case
pub open spec fn list_words_per_request(w: SplitListRole, keeps: int) -> int {
    match w {
        SplitListRole::WordTo => keeps,
        SplitListRole::WordPlaces => keeps + 1,
        _ => 1,
    }
}

/// The list is for as many requests as the store's tables, it has all its words, and 32 bits hold
/// their number.
// verus-lint: allow(no-new-open-spec): comparisons of a plan's numbers
pub open spec fn list_fits(p: BesidePlan) -> bool {
    let (requests, keeps) = (p.k.of.w.requests as int, p.k.of.w.keeps as int);
    &&& p.k.pieces && p.t.keeps == keeps && 1 < keeps && p.k.starts.requests == requests && requests
        < u32::MAX && requests * (keeps + 1) <= u32::MAX
    &&& p.t.n == list_words_per_request(p.t.word, keeps) * requests + if of_starts(p.t.word) {
        1int
    } else {
        0
    }
}

/// Which requests a law of the list speaks of.
pub enum BesideLawScope {
    /// The short ones.
    Short,
    /// The pieces.
    Piece,
    /// Those that write a unit into the last of their places.
    Last,
    /// Those with a state before them whose number of steps is the second coordinate plus 1.
    Rows,
    /// The places after the requests that run.
    Behind,
}

/// The list `w` has a law of the form `s`.
pub closed spec fn says(w: SplitListRole, s: Tells) -> bool {
    match s {
        Tells::Units => w is WordTo || w is WordPlaces,
        Tells::Step => w is LastUnits,
        Tells::Last => w is LastUnits || w is RunUnits,
        Tells::Old => w is WordPlaces,
        Tells::Start(_) | Tells::Level | Tells::TailLevel => of_starts(w),
        Tells::Nothing => w is WordTo || w is RunUnits || w is WordPlaces,
        Tells::Tail => !of_starts(w),
    }
}

/// `says`, decided.
fn check_list_has_meaning(w: SplitListRole, s: Tells) -> (r: bool)
    ensures
        r == says(w, s),
{
    let starts = matches!(w, SplitListRole::RunStarts | SplitListRole::WordStarts);
    match s {
        Tells::Units => matches!(w, SplitListRole::WordTo | SplitListRole::WordPlaces),
        Tells::Step => matches!(w, SplitListRole::LastUnits),
        Tells::Last => matches!(w, SplitListRole::LastUnits | SplitListRole::RunUnits),
        Tells::Old => matches!(w, SplitListRole::WordPlaces),
        Tells::Start(_) | Tells::Level | Tells::TailLevel => starts,
        Tells::Nothing => matches!(w, SplitListRole::WordTo | SplitListRole::RunUnits | SplitListRole::WordPlaces),
        Tells::Tail => !starts,
    }
}

/// The requests that the list `w` says `s` of.
pub closed spec fn side_of(w: SplitListRole, s: Tells) -> BesideLawScope {
    match s {
        Tells::Units | Tells::Old => BesideLawScope::Short,
        Tells::Step => BesideLawScope::Rows,
        Tells::Last => if w is LastUnits {
            BesideLawScope::Last
        } else {
            BesideLawScope::Piece
        },
        Tells::Start(_) => if w is RunStarts {
            BesideLawScope::Piece
        } else {
            BesideLawScope::Short
        },
        Tells::Level => if w is RunStarts {
            BesideLawScope::Short
        } else {
            BesideLawScope::Piece
        },
        Tells::Nothing => if w is RunUnits {
            BesideLawScope::Short
        } else {
            BesideLawScope::Piece
        },
        Tells::Tail | Tells::TailLevel => BesideLawScope::Behind,
    }
}

/// Request `x` is one of those in `d`. `y`: the second coordinate.
// verus-lint: allow(no-new-open-spec): one comparison a side
pub open spec fn on_side(
    p: BesidePlan,
    d: BesideLawScope,
    said: SpecUnitWords,
    batch: Batch,
    x: int,
    y: int,
) -> bool {
    let (keeps, n) = (p.k.of.w.keeps as int, batch.requests@[x].count as int);
    match d {
        BesideLawScope::Short => short_request(said, batch, keeps, x),
        BesideLawScope::Piece => !short_request(said, batch, keeps, x),
        BesideLawScope::Last => (if said.reads[x].has {
            keeps
        } else {
            1
        }) <= n,
        BesideLawScope::Rows => said.reads[x].has && n == y + 1,
        BesideLawScope::Behind => true,
    }
}

// ---------------------------------------------------------------- The words of a law
/// The index `c + x * (the request) + y * (its word) + times * (how many requests run)`.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn split_word_index(p: BesidePlan, c: int, x: int, y: int, times: int) -> Flat {
    Flat {
        c: c as i64,
        x: x as i64,
        y: y as i64,
        by: if times == 0 {
            None
        } else {
            Some((times as i64, p.k.of.live))
        },
    }
}

/// `split_word_index`, as data.
fn build_split_word_index(p: &BesidePlan, c: i64, x: i64, y: i64, times: i64) -> (r: Flat)
    ensures
        r == split_word_index(*p, c as int, x as int, y as int, times as int),
{
    let by = if times == 0 {
        None
    } else {
        Some((times, p.k.of.live))
    };
    Flat { c, x, y, by }
}

/// The index of the list's word of which `s` says something.
pub closed spec fn own_at(p: BesidePlan, s: Tells) -> Flat {
    let (keeps, per) = (
        p.k.of.w.keeps as int,
        list_words_per_request(p.t.word, p.k.of.w.keeps as int),
    );
    match s {
        Tells::Units => split_word_index(p, 0, per, 1, 0),
        Tells::Old => split_word_index(p, keeps, per, 0, 0),
        Tells::Start(next) => split_word_index(
            p,
            if next {
                1
            } else {
                0
            },
            1,
            0,
            0,
        ),
        Tells::Nothing => if per > 1 {
            split_word_index(p, 0, per, 1, 0)
        } else {
            split_word_index(p, 0, 1, 0, 0)
        },
        Tells::Tail => split_word_index(p, 0, 1, 0, per),
        Tells::TailLevel => split_word_index(p, 0, 1, 0, 1),
        Tells::Step | Tells::Last | Tells::Level => split_word_index(p, 0, 1, 0, 0),
    }
}

/// The word of the list with index `at`.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn own_spot(p: BesidePlan, at: Flat) -> Spot {
    Spot { from: p.t.at, kind: p.t.kind, room: p.t.n, at }
}

/// How many words the table of written units has.
// verus-lint: allow(no-new-open-spec): one product
pub open spec fn units_room(p: BesidePlan) -> u32 {
    (p.k.of.w.requests * p.k.of.w.keeps) as u32
}

/// The word that the list's word equals by `s`; `None`: it is 0.
pub closed spec fn other_spot(p: BesidePlan, s: Tells) -> Option<Spot> {
    let (w, keeps) = (p.k.of.w, p.k.of.w.keeps as int);
    match s {
        Tells::Units | Tells::Step => Some(unit_spot(p.k, units_room(p))),
        Tells::Last => Some(
            Spot {
                from: w.to_at,
                kind: w.kind,
                room: units_room(p),
                at: split_word_index(p, keeps - 1, keeps, 0, 0),
            },
        ),
        Tells::Old => Some(
            Spot {
                from: w.from_at,
                kind: w.kind,
                room: w.requests,
                at: split_word_index(p, 0, 1, 0, 0),
            },
        ),
        Tells::Start(next) => Some(
            start_spot(
                p.k,
                if next {
                    1i64
                } else {
                    0i64
                },
            ),
        ),
        Tells::Level => Some(own_spot(p, split_word_index(p, 1, 1, 0, 0))),
        Tells::TailLevel => Some(own_spot(p, split_word_index(p, 1, 1, 0, 1))),
        Tells::Nothing | Tells::Tail => None,
    }
}

/// How many values each of the two coordinates of the law takes.
pub closed spec fn points_of(p: BesidePlan, s: Tells) -> (Flat, Option<Flat>) {
    let (requests, keeps, per) = (
        p.k.of.w.requests as int,
        p.k.of.w.keeps as int,
        list_words_per_request(p.t.word, p.k.of.w.keeps as int),
    );
    let live = split_word_index(p, 0, 0, 0, 1);
    match s {
        Tells::Units => (live, Some(split_word_index(p, keeps, 0, 0, 0))),
        Tells::Step => (live, Some(split_word_index(p, keeps - 1, 0, 0, 0))),
        Tells::Nothing => (
            live,
            if per > 1 {
                Some(split_word_index(p, per, 0, 0, 0))
            } else {
                None
            },
        ),
        Tells::Tail => (split_word_index(p, per * requests, 0, 0, -per), None),
        Tells::TailLevel => (split_word_index(p, requests, 0, 0, -1), None),
        Tells::Last | Tells::Old | Tells::Start(_) | Tells::Level => (live, None),
    }
}

// ---------------------------------------------------------------- The laws of what it says
/// The guard "the request's number of steps is the second coordinate plus 1", one half: at least
/// that many (`up`), or at most.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn steps_are(p: BesidePlan, up: bool, s: WordSum) -> bool {
    let (here, end) = (start_spot(p.k, 0), start_spot(p.k, 1));
    let side = if up {
        1i64
    } else {
        -1i64
    };
    let less = if up {
        -1i64
    } else {
        1i64
    };
    s.sum == (Flat { c: less, x: 0, y: less, by: None }) && s.words@ =~= seq![
        (side, end),
        (less, here),
    ]
}

/// The guard "the request has a state before it": the word that says so, less 1.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn is_has_word_less_one(p: BesidePlan, s: WordSum) -> bool {
    let has = Spot {
        from: p.k.of.w.has_at,
        kind: p.k.of.w.has_kind,
        room: p.k.of.w.requests,
        at: Flat { c: 0, x: 1, y: 0, by: None },
    };
    s.sum == (Flat { c: -1i64, x: 0, y: 0, by: None }) && s.words@ =~= seq![(1i64, has)]
}

/// The guards `gs` say that the request is one of those in `d`.
// verus-lint: allow(no-new-open-spec): one list a side
pub open spec fn guards_say(p: BesidePlan, d: BesideLawScope, gs: Seq<WordSum>) -> bool {
    let keeps = p.k.of.w.keeps as int;
    match d {
        BesideLawScope::Short => gs.len() == 1 && counts(p.k, gs[0], 0, true, keeps, 0),
        BesideLawScope::Piece => gs.len() == 1 && counts(p.k, gs[0], 0, false, keeps, 1),
        BesideLawScope::Last => gs.len() == 1 && counts(p.k, gs[0], 0, false, keeps - 1, 1),
        BesideLawScope::Rows => gs.len() == 3 && steps_are(p, true, gs[0]) && steps_are(
            p,
            false,
            gs[1],
        ) && is_has_word_less_one(p, gs[2]),
        BesideLawScope::Behind => gs.len() == 0,
    }
}

/// `l` is one half of the law that the list says `s`: the list's word less the other (`up`), or the
/// other less the list's.
// verus-lint: allow(no-new-open-spec): the fields of one law
pub open spec fn tells_law_is(p: BesidePlan, s: Tells, up: bool, l: GuardedLaw) -> bool {
    let own = own_spot(p, own_at(p, s));
    &&& (l.n, l.m) == points_of(p, s) && guards_say(p, side_of(p.t.word, s), l.guards@)
    &&& l.line.sum == (Flat { c: 0, x: 0, y: 0, by: None })
    &&& l.line.words@ =~= match other_spot(p, s) {
        Some(o) => if up {
            seq![(1i64, own), (-1i64, o)]
        } else {
            seq![(-1i64, own), (1i64, o)]
        },
        None => seq![
            (
                if up {
                    1i64
                } else {
                    -1i64
                },
                own,
            ),
        ],
    }
}

/// The guards of a law can be read at each of its points, and where they hold the request is one
/// that the list says `s` of.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_guards_say(
    p: BesidePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: (GuardedLaw, BesideLawScope),
    q: (int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && guards_say(p, l.1, l.0.guards@)
            && 0 <= q.1,
        l.1 is Behind || 0 <= q.0 < batch.requests@.len(),
    ensures
        forall|i: int|
            0 <= i < l.0.guards@.len() ==> reach_fits(params, #[trigger] l.0.guards@[i], q.0, q.1),
        guards_true(b, params, l.0, q.0, q.1) ==> on_side(p, l.1, said, batch, q.0, q.1),
{
    let ((l, d), (x, y), keeps) = (l, q, p.k.of.w.keeps as int);
    let gs = l.guards@;
    if !(d is Behind) {
        assert(many_known(p.k, b, params, said, batch)) by {
            reveal(beside_known);
        }
        if d is Rows {
            lemma_rows_guards(p, b, params, said, batch, gs, q);
        } else {
            lemma_words_of_request(p.k, b, params, said, batch, x, 0);
            let (short, times, less) = match d {
                BesideLawScope::Short => (true, keeps, 0i64),
                BesideLawScope::Piece => (false, keeps, 1i64),
                _ => (false, keeps - 1, 1i64),
            };
            lemma_counts(p.k, b, params, said, batch, (gs[0], (0, short, times, less)), q);
        }
        if guards_true(b, params, l, x, y) {
            reveal(guards_true);
            assert(reach_value(b, params, gs[0], x, y) >= 0);
            if d is Rows {
                assert(reach_value(b, params, gs[1], x, y) >= 0 && reach_value(
                    b,
                    params,
                    gs[2],
                    x,
                    y,
                ) >= 0);
            }
        }
    }
}

/// The three guards of the rows at `(x, y)`: the request's steps less 1 less `y`, the other way
/// round, and the word that says it has a state before it, less 1.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_rows_guards(
    p: BesidePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    gs: Seq<WordSum>,
    q: (int, int),
)
    requires
        many_known(p.k, b, params, said, batch) && p.k.starts.requests < u32::MAX,
        gs.len() == 3 && steps_are(p, true, gs[0]) && steps_are(p, false, gs[1])
            && is_has_word_less_one(p, gs[2]),
        0 <= q.0 < batch.requests@.len(),
    ensures
        forall|i: int| 0 <= i < 3 ==> reach_fits(params, #[trigger] gs[i], q.0, q.1),
        said.reads.len() == batch.requests@.len(),
        reach_value(b, params, gs[0], q.0, q.1) == batch.requests@[q.0].count - 1 - q.1,
        reach_value(b, params, gs[1], q.0, q.1) == q.1 + 1 - batch.requests@[q.0].count,
        reach_value(b, params, gs[2], q.0, q.1) == (if said.reads[q.0].has {
            1int
        } else {
            0int
        }) - 1,
{
    let (x, y) = q;
    lemma_count_words(p.k, b, params, said, batch, x);
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 3);
    let (here, end) = (
        spot_word(b, params, start_spot(p.k, 0), x, y),
        spot_word(b, params, start_spot(p.k, 1), x, y),
    );
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_mul_unary_negation(1, y);
    lemma_mul_basics(here);
    lemma_mul_basics(end);
    lemma_mul_unary_negation(1, here);
    lemma_mul_unary_negation(1, end);
    lemma_mul_basics(
        word_of(b, column_at(p.k.of.w.has_at, p.k.of.w.has_kind, p.k.of.w.requests as int), x),
    );
    assert(gs[0].words@.len() == 2 && gs[1].words@.len() == 2 && gs[2].words@.len() == 1);
}

/// The points of such a law are the points at which the list says `s`.
proof fn lemma_points_of(
    p: BesidePlan,
    s: Tells,
    params: Seq<i64>,
    n: int,
    l: GuardedLaw,
    q: (int, int),
)
    requires
        list_fits(p) && says(p.t.word, s) && (l.n, l.m) == points_of(p, s) && p.k.of.live
            < params.len() && params[p.k.of.live as int] == n && 0 <= n <= p.k.of.w.requests,
    ensures
        names_param_of(params, l.n.by) && (l.m matches Some(m) ==> names_param_of(params, m.by)),
        in_law(params, l, q.0, q.1) ==> point_of(p, s, n, q),
{
    let (requests, keeps) = (p.k.of.w.requests as int, p.k.of.w.keeps as int);
    let per = list_words_per_request(p.t.word, keeps);
    lemma_mul_basics(n);
    lemma_mul_basics(0);
    lemma_mul_basics(requests);
    lemma_mul_is_commutative(requests, keeps);
    lemma_mul_is_distributive_add_other_way(requests, keeps, 1);
    lemma_mul_is_commutative(requests, keeps + 1);
    lemma_mul_nonnegative(per, requests);
    lemma_mul_unary_negation(per, n);
    lemma_index_value(p, params, (0, 0, 0, 1), (0, 0));
    lemma_index_value(p, params, (keeps, 0, 0, 0), (0, 0));
    lemma_index_value(p, params, (keeps - 1, 0, 0, 0), (0, 0));
    lemma_index_value(p, params, (per, 0, 0, 0), (0, 0));
    lemma_index_value(p, params, (per * requests, 0, 0, -per), (0, 0));
    lemma_index_value(p, params, (requests, 0, 0, -1), (0, 0));
}

/// Each half of the law that the list says `s` is true.
proof fn lemma_tells_law(p: BesidePlan, s: Tells, up: bool, l: GuardedLaw)
    requires
        list_fits(p) && says(p.t.word, s) && tells_law_is(p, s, up, l),
    ensures
        beside_law(p, l),
{
    reveal(beside_law);
    assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        beside_known(p, b, params, said, batch) implies guarded_holds(b, params, l) by {
        let n = batch.requests@.len() as int;
        assert(many_known(p.k, b, params, said, batch)) by {
            reveal(beside_known);
        }
        lemma_many_live(p.k, b, params, said, batch);
        assert(n <= p.k.of.w.requests) by {
            reveal(many_known);
            reveal(many_given);
        }
        lemma_points_of(p, s, params, n, l, (0, 0));
        assert forall|x: int, y: int| #[trigger] in_law(params, l, x, y) implies place_point(
            b,
            params,
            l,
            x,
            y,
        ) by {
            lemma_points_of(p, s, params, n, l, (x, y));
            lemma_guards_say(p, b, params, said, batch, (l, side_of(p.t.word, s)), (x, y));
            lemma_same(p, s, b, params, said, batch, (x, y));
            lemma_line_same(p, (l, s, up), b, params, said, batch, (x, y));
            reveal(place_point);
        }
        lemma_points(b, params, l);
    }
}

/// The law's line is not below 0 at a point where the two words are equal.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_line_same(
    p: BesidePlan,
    l: (GuardedLaw, Tells, bool),
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
)
    requires
        tells_law_is(p, l.1, l.2, l.0) && same_there(p, l.1, b, params, said, batch, q),
    ensures
        reach_fits(params, l.0.line, q.0, q.1),
        on_side(p, side_of(p.t.word, l.1), said, batch, q.0, q.1) ==> reach_value(
            b,
            params,
            l.0.line,
            q.0,
            q.1,
        ) >= 0,
{
    let (l, s, up) = l;
    reveal(same_there);
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 3);
    let own = own_spot(p, own_at(p, s));
    lemma_mul_basics(q.0);
    lemma_mul_basics(q.1);
    lemma_mul_basics(spot_word(b, params, own, q.0, q.1));
    if let Some(o) = other_spot(p, s) {
        lemma_mul_basics(spot_word(b, params, o, q.0, q.1));
        assert(l.line.words@.len() == 2);
    } else {
        assert(l.line.words@.len() == 1);
    }
}

// ---------------------------------------------------------------- Between which numbers its words
// lie
/// A bound that every word of a list keeps.
#[derive(Clone, Copy)]
pub enum WordBound {
    /// No word is below 0.
    Low,
    /// No unit is above the store's last.
    Most,
    /// No start of the pieces is above the steps.
    Steps,
    /// No start of the short requests is above the start in the step's own table.
    Under,
}

/// The list has the bound `x`.
// verus-lint: allow(no-new-open-spec): one choice a case
pub open spec fn bounded(p: BesidePlan, x: WordBound) -> bool {
    match x {
        WordBound::Low => true,
        WordBound::Most => !of_starts(p.t.word),
        WordBound::Steps => p.t.word is RunStarts && p.steps < p.k.of.params,
        WordBound::Under => p.t.word is WordStarts,
    }
}

/// `l` is the law of the bound `x`.
pub closed spec fn within_law_is(p: BesidePlan, x: WordBound, l: GuardedLaw) -> bool {
    let own = own_spot(p, split_word_index(p, 0, 1, 0, 0));
    let zero = Flat { c: 0i64, x: 0, y: 0, by: None };
    &&& l.n == split_word_index(p, p.t.n as int, 0, 0, 0) && l.m is None && l.guards@.len() == 0
    &&& l.line.sum == match x {
        WordBound::Low | WordBound::Under => zero,
        WordBound::Most => Flat { c: p.k.of.most as i64, ..zero },
        WordBound::Steps => Flat { by: Some((1i64, p.steps)), ..zero },
    }
    &&& l.line.words@ =~= match x {
        WordBound::Low => seq![(1i64, own)],
        WordBound::Under => seq![(1i64, start_spot(p.k, 0)), (-1i64, own)],
        WordBound::Most | WordBound::Steps => seq![(-1i64, own)],
    }
}

/// Word `i` of the list lies between the numbers that the bounds name.
proof fn lemma_word_within(
    p: BesidePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    i: int,
)
    requires
        many_given(p.k, params, said, batch) && list_fits(p) && 0 <= i,
    ensures
        ({
            let (n, x) = (
                batch.requests@.len() as int,
                beside_word(p.t.word, p.k.of.w.keeps as int, said, batch, i),
            );
            &&& 0 <= x
            &&& !of_starts(p.t.word) ==> x <= p.k.of.most
            &&& p.t.word is RunStarts ==> x <= tokens_before(batch, n)
            &&& p.t.word is WordStarts ==> x <= tokens_before(batch, i)
        }),
{
    let (n, keeps) = (batch.requests@.len() as int, p.k.of.w.keeps as int);
    if of_starts(p.t.word) {
        lemma_front(said, batch, keeps, 0);
        lemma_rise(batch, front(said, batch, keeps, 0), n);
        lemma_rise(batch, i, i);
    } else {
        reveal(many_given);
        assert forall|j: int| 0 <= #[trigger] unit_at(said.writes, j) <= p.k.of.most by {
            if 0 <= j < said.writes.len() {
                assert(said.writes[j] <= p.k.of.most);
            }
        }
        assert forall|r: int| 0 <= (#[trigger] state_read_at(said.reads, r)).0 <= p.k.of.most by {
            if 0 <= r < n {
                assert(request_asked(p.k, said, batch, r));
            }
        }
    }
}

/// The parts of `beside_known`, one by one.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_beside_parts(
    p: BesidePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
)
    requires
        beside_known(p, b, params, said, batch),
    ensures
        many_known(p.k, b, params, said, batch) && many_given(p.k, params, said, batch)
            && starts_say(starts_words(b, p.k.starts), batch.den(), p.k.starts.requests as int)
            && params.len() == p.k.of.params,
        p.steps < params.len() ==> params[p.steps as int] == tokens_before(
            batch,
            batch.requests@.len() as int,
        ),
{
    reveal(beside_known);
    reveal(many_known);
    reveal(many_given);
}

/// A point of the law is a word of the list.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_within_list(
    p: BesidePlan,
    law: (WordBound, GuardedLaw),
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    at: (int, int),
)
    requires
        list_fits(p) && bounded(p, law.0) && within_law_is(p, law.0, law.1) && beside_known(
            p,
            b,
            params,
            said,
            batch,
        ) && in_law(params, law.1, at.0, at.1),
    ensures
        0 <= at.0 < p.t.n && at.1 == 0,
{
    lemma_beside_parts(p, b, params, said, batch);
    lemma_many_live(p.k, b, params, said, batch);
    lemma_mul_basics(params[p.k.of.live as int] as int);
    lemma_mul_basics(0);
    lemma_index_value(p, params, (p.t.n as int, 0, 0, 0), (0, 0));
}

/// The law at one point, where the bound is another word: the start of the same request in the
/// step's own table.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_within_under(
    p: BesidePlan,
    law: (WordBound, GuardedLaw),
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    at: (int, int),
)
    requires
        list_fits(p) && bounded(p, law.0) && within_law_is(p, law.0, law.1) && beside_known(
            p,
            b,
            params,
            said,
            batch,
        ) && in_law(params, law.1, at.0, at.1),
        law.0 is Under,
    ensures
        place_point(b, params, law.1, at.0, at.1),
{
    let ((x, l), (i, y)) = (law, at);
    lemma_beside_parts(p, b, params, said, batch);
    lemma_within_list(p, law, b, params, said, batch, at);
    lemma_many_live(p.k, b, params, said, batch);
    lemma_mul_basics(i);
    lemma_mul_basics(params[p.k.of.live as int] as int);
    lemma_index_value(p, params, (0, 1, 0, 0), (i, y));
    lemma_own_word(p, b, params, said, batch, split_word_index(p, 0, 1, 0, 0), (i, y, i));
    lemma_word_within(p, params, said, batch, i);
    reveal(place_point);
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 3);
    lemma_mul_basics(spot_word(b, params, own_spot(p, split_word_index(p, 0, 1, 0, 0)), i, y));
    lemma_mul_basics(p.k.of.w.requests as int);
    assert(word_of(b, column_at(p.k.starts.at, p.k.starts.kind, p.k.starts.requests + 1), i)
        == tokens_before(batch, i)) by {
        lemma_starts_word(b, p.k.starts, batch);
    }
    lemma_mul_basics(tokens_before(batch, i));
    assert(l.line.words@.len() == 2);
}

/// The law at one point, where the bound is a number.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_within_number(
    p: BesidePlan,
    law: (WordBound, GuardedLaw),
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    at: (int, int),
)
    requires
        list_fits(p) && bounded(p, law.0) && within_law_is(p, law.0, law.1) && beside_known(
            p,
            b,
            params,
            said,
            batch,
        ) && in_law(params, law.1, at.0, at.1),
        !(law.0 is Under),
    ensures
        place_point(b, params, law.1, at.0, at.1),
{
    let ((x, l), (i, y)) = (law, at);
    lemma_beside_parts(p, b, params, said, batch);
    lemma_within_list(p, law, b, params, said, batch, at);
    lemma_many_live(p.k, b, params, said, batch);
    lemma_mul_basics(i);
    lemma_mul_basics(params[p.k.of.live as int] as int);
    lemma_index_value(p, params, (0, 1, 0, 0), (i, y));
    lemma_own_word(p, b, params, said, batch, split_word_index(p, 0, 1, 0, 0), (i, y, i));
    lemma_word_within(p, params, said, batch, i);
    reveal(place_point);
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 3);
    lemma_mul_basics(spot_word(b, params, own_spot(p, split_word_index(p, 0, 1, 0, 0)), i, y));
    assert(l.line.words@.len() == 1);
    if x is Steps {
        lemma_mul_basics(params[p.steps as int] as int);
    }
}

/// The law of a bound is true.
proof fn lemma_within_law(p: BesidePlan, x: WordBound, l: GuardedLaw)
    requires
        list_fits(p) && bounded(p, x) && within_law_is(p, x, l),
    ensures
        beside_law(p, l),
{
    reveal(beside_law);
    assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        beside_known(p, b, params, said, batch) implies guarded_holds(b, params, l) by {
        assert forall|i: int, y: int| #[trigger] in_law(params, l, i, y) implies place_point(
            b,
            params,
            l,
            i,
            y,
        ) by {
            if x is Under {
                lemma_within_under(p, (x, l), b, params, said, batch, (i, y));
            } else {
                lemma_within_number(p, (x, l), b, params, said, batch, (i, y));
            }
        }
        lemma_points(b, params, l);
    }
}

// ---------------------------------------------------------------- Two words by themselves
/// The list has the law of the single word `x`.
// verus-lint: allow(no-new-open-spec): one choice a case
pub open spec fn alone(p: BesidePlan, x: Alone) -> bool {
    match x {
        Alone::First(_) => p.t.word is WordStarts,
        Alone::End => p.t.word is RunStarts && p.steps < p.k.of.params,
    }
}

/// Word `c` of the list, whatever the row of the law is.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn alone_place(p: BesidePlan, c: int) -> WordPlace {
    WordPlace {
        from: p.t.at,
        kind: p.t.kind,
        room: p.t.n,
        at: IndexSum { c: c as i64, d: 0, by: None },
    }
}

/// `l` is the law of the single word `x`: it has one row, and compares the word with 0 or with the
/// number of steps.
// verus-lint: allow(no-new-open-spec): the fields of one law
pub open spec fn alone_law_is(p: BesidePlan, x: Alone, l: IndexedLaw) -> bool {
    let zero = IndexSum { c: 0i64, d: 0, by: None };
    &&& l.count == (IndexSum { c: 1i64, ..zero })
    &&& match x {
        Alone::First(up) => l.line.sum == zero && l.line.words@ =~= seq![
            (
                if up {
                    1i64
                } else {
                    -1i64
                },
                alone_place(p, 0),
            ),
        ],
        Alone::End => l.line.sum == (IndexSum { by: Some((-1i64, p.steps)), ..zero })
            && l.line.words@ =~= seq![(1i64, alone_place(p, p.k.of.w.requests as int))],
    }
}

/// The law of a single word is true.
proof fn lemma_alone_law(p: BesidePlan, x: Alone, l: IndexedLaw)
    requires
        list_fits(p) && alone(p, x) && alone_law_is(p, x, l),
    ensures
        beside_line(p, l),
{
    reveal(beside_line);
    assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        beside_known(p, b, params, said, batch) implies law_holds(b, params, l) by {
        let (n, requests, keeps) = (
            batch.requests@.len() as int,
            p.k.of.w.requests as int,
            p.k.of.w.keeps as int,
        );
        assert(many_known(p.k, b, params, said, batch) && (p.steps < params.len()
            ==> params[p.steps as int] == tokens_before(batch, n))) by {
            reveal(beside_known);
        }
        assert(params.len() == p.k.of.params && n <= requests) by {
            reveal(many_known);
            reveal(many_given);
        }
        lemma_front(said, batch, keeps, 0);
        lemma_rise(batch, front(said, batch, keeps, 0), n);
        lemma_no_more_tokens(batch, n);
        lemma_no_more_tokens(batch, requests);
        let i = if x is End {
            requests
        } else {
            0
        };
        assert(word_of(b, column_at(p.t.at, p.t.kind, p.t.n as int), i) == beside_word(
            p.t.word,
            keeps,
            said,
            batch,
            i,
        )) by {
            reveal(beside_known);
            reveal(beside_written);
        }
        let word = word_of(b, column_at(p.t.at, p.t.kind, p.t.n as int), i);
        assert(if x is End {
            word >= tokens_before(batch, n)
        } else {
            word == 0
        });
        assert forall|d: int| 0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
            b,
            params,
            l.line,
            d,
        ) by {
            let (times, place) = l.line.words@[0];
            assert(l.line.words@.len() == 1 && place == alone_place(p, i));
            lemma_mul_basics(d);
            assert(sum_value(place.at, params, d) == i && i < p.t.n);
            if x is End {
                assert(times == 1 && names_param_of(params, l.line.sum.by));
                lemma_mul_unary_negation(1, params[p.steps as int] as int);
                lemma_mul_basics(params[p.steps as int] as int);
                assert(sum_value(l.line.sum, params, d) == -tokens_before(batch, n));
            } else {
                assert(sum_value(l.line.sum, params, d) == 0);
            }
            lemma_mul_basics(word);
            lemma_mul_unary_negation(1, word);
            assert(words_value(b, params, l.line.words@, d, 1) == times * word) by {
                reveal_with_fuel(words_value, 2);
            }
            reveal(line_fits);
        }
        lemma_mul_basics(0);
        reveal(law_holds);
    }
}

/// The law of the single word `x`.
fn alone_law(p: &BesidePlan, x: Alone) -> (l: IndexedLaw)
    requires
        list_fits(*p) && alone(*p, x),
    ensures
        beside_line(*p, l),
{
    let (c, times, by) = match x {
        Alone::First(up) => (
            0,
            if up {
                1
            } else {
                -1
            },
            None,
        ),
        Alone::End => (p.k.of.w.requests as i64, 1, Some((-1, p.steps))),
    };
    let word = WordPlace {
        from: p.t.at,
        kind: p.t.kind,
        room: p.t.n,
        at: IndexSum { c, d: 0, by: None },
    };
    let l = IndexedLaw {
        count: IndexSum { c: 1, d: 0, by: None },
        line: IndexedWordSum { sum: IndexSum { c: 0, d: 0, by }, words: one((times, word)) },
    };
    proof {
        assert(alone_law_is(*p, x, l));
        lemma_alone_law(*p, x, l);
    }
    l
}

/// **The laws of single words of one list.**
pub fn alone_laws(p: &BesidePlan) -> (r: Vec<IndexedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] beside_line(*p, r@[i]),
{
    if checked_words_per_request(p).is_none() {
        return Vec::new();
    }
    match p.t.word {
        SplitListRole::WordStarts => two(
            alone_law(p, Alone::First(true)),
            alone_law(p, Alone::First(false)),
        ),
        SplitListRole::RunStarts if p.steps < p.k.of.params as u64 => one(alone_law(p, Alone::End)),
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------- Executable
/// `list_fits`, decided; it gives the words that the list has for a request.
fn checked_words_per_request(p: &BesidePlan) -> (r: Option<u32>)
    ensures
        r matches Some(per) ==> list_fits(*p) && per == list_words_per_request(
            p.t.word,
            p.k.of.w.keeps as int,
        ),
{
    let (requests, keeps) = (p.k.of.w.requests, p.k.of.w.keeps);
    if !p.k.pieces || p.t.keeps != keeps || keeps <= 1 || p.k.starts.requests != requests
        || requests == u32::MAX {
        return None;
    }
    let more = keeps.checked_add(1)?;
    requests.checked_mul(more)?;
    let per = match p.t.word {
        SplitListRole::WordTo => keeps,
        SplitListRole::WordPlaces => more,
        _ => 1,
    };
    let end = if matches!(p.t.word, SplitListRole::RunStarts | SplitListRole::WordStarts) {
        1
    } else {
        0
    };
    if per.checked_mul(requests)?.checked_add(end)? != p.t.n {
        return None;
    }
    Some(per)
}

/// The guards of `d`, as `guards_say` has them.
fn build_side_guards(p: &BesidePlan, d: BesideLawScope) -> (r: Vec<WordSum>)
    requires
        list_fits(*p),
    ensures
        guards_say(*p, d, r@),
{
    let (k, keeps) = (&p.k, p.k.of.w.keeps as i64);
    match d {
        BesideLawScope::Short => one(count_term(k, 0, true, keeps, 0)),
        BesideLawScope::Piece => one(count_term(k, 0, false, keeps, 1)),
        BesideLawScope::Last => one(count_term(k, 0, false, keeps - 1, 1)),
        BesideLawScope::Rows => {
            let no_fewer = WordSum {
                sum: flat(-1, 0, -1),
                words: two((1, start_word(k, 1)), (-1, start_word(k, 0))),
            };
            let no_more = WordSum {
                sum: flat(1, 0, 1),
                words: two((-1, start_word(k, 1)), (1, start_word(k, 0))),
            };
            let has = Spot {
                from: k.of.w.has_at,
                kind: k.of.w.has_kind,
                room: k.of.w.requests,
                at: flat(0, 1, 0),
            };
            let mut r = two(no_fewer, no_more);
            r.push(WordSum { sum: flat(-1, 0, 0), words: one((1, has)) });
            r
        },
        BesideLawScope::Behind => Vec::new(),
    }
}

/// `side_of`, as data.
fn compute_law_side(w: SplitListRole, s: Tells) -> (r: BesideLawScope)
    ensures
        r == side_of(w, s),
{
    match s {
        Tells::Units | Tells::Old => BesideLawScope::Short,
        Tells::Step => BesideLawScope::Rows,
        Tells::Last => if matches!(w, SplitListRole::LastUnits) {
            BesideLawScope::Last
        } else {
            BesideLawScope::Piece
        },
        Tells::Start(_) => if matches!(w, SplitListRole::RunStarts) {
            BesideLawScope::Piece
        } else {
            BesideLawScope::Short
        },
        Tells::Level => if matches!(w, SplitListRole::RunStarts) {
            BesideLawScope::Short
        } else {
            BesideLawScope::Piece
        },
        Tells::Nothing => if matches!(w, SplitListRole::RunUnits) {
            BesideLawScope::Short
        } else {
            BesideLawScope::Piece
        },
        Tells::Tail | Tells::TailLevel => BesideLawScope::Behind,
    }
}

/// One half of the law that the list says `s`. `per`: how many words the list has for each request.
fn tells_law(p: &BesidePlan, per: u32, s: Tells, up: bool) -> (l: GuardedLaw)
    requires
        list_fits(*p) && per == list_words_per_request(p.t.word, p.k.of.w.keeps as int) && says(
            p.t.word,
            s,
        ),
    ensures
        beside_law(*p, l),
{
    let (w, requests, keeps, per) = (
        &p.k.of.w,
        p.k.of.w.requests as i64,
        p.k.of.w.keeps as i64,
        per as i64,
    );
    proof {
        lemma_mul_is_commutative(requests as int, keeps as int);
        lemma_mul_is_distributive_add_other_way(requests as int, keeps as int, 1);
        lemma_mul_is_commutative(requests as int, keeps + 1);
        lemma_mul_is_commutative(requests as int, per as int);
        lemma_mul_basics(requests as int);
        lemma_mul_nonnegative(keeps as int, requests as int);
        lemma_mul_nonnegative(per as int, requests as int);
    }
    let room = w.requests * w.keeps;
    let own = |at: Flat| -> (r: Spot)
        ensures
            r == own_spot(*p, at),
        { Spot { from: p.t.at, kind: p.t.kind, room: p.t.n, at } };
    let live = build_split_word_index(p, 0, 0, 0, 1);
    let first = build_split_word_index(p, 0, 1, 0, 0);
    let (n, m, at, other) = match s {
        Tells::Units => (
            live,
            Some(build_split_word_index(p, keeps, 0, 0, 0)),
            build_split_word_index(p, 0, per, 1, 0),
            Some(unit_word(&p.k, room)),
        ),
        Tells::Step => (
            live,
            Some(build_split_word_index(p, keeps - 1, 0, 0, 0)),
            first,
            Some(unit_word(&p.k, room)),
        ),
        Tells::Last => (
            live,
            None,
            first,
            Some(
                Spot {
                    from: w.to_at,
                    kind: w.kind,
                    room,
                    at: build_split_word_index(p, keeps - 1, keeps, 0, 0),
                },
            ),
        ),
        Tells::Old => (
            live,
            None,
            build_split_word_index(p, keeps, per, 0, 0),
            Some(Spot { from: w.from_at, kind: w.kind, room: w.requests, at: first }),
        ),
        Tells::Start(next) => {
            let next = if next {
                1
            } else {
                0
            };
            (live, None, build_split_word_index(p, next, 1, 0, 0), Some(start_word(&p.k, next)))
        },
        Tells::Level => (live, None, first, Some(own(build_split_word_index(p, 1, 1, 0, 0)))),
        Tells::Nothing => if per > 1 {
            (
                live,
                Some(build_split_word_index(p, per, 0, 0, 0)),
                build_split_word_index(p, 0, per, 1, 0),
                None,
            )
        } else {
            (live, None, first, None)
        },
        Tells::Tail => (
            build_split_word_index(p, per * requests, 0, 0, -per),
            None,
            build_split_word_index(p, 0, 1, 0, per),
            None,
        ),
        Tells::TailLevel => (
            build_split_word_index(p, requests, 0, 0, -1),
            None,
            build_split_word_index(p, 0, 1, 0, 1),
            Some(own(build_split_word_index(p, 1, 1, 0, 1))),
        ),
    };
    let own = own(at);
    let words = match (other, up) {
        (Some(o), true) => two((1, own), (-1, o)),
        (Some(o), false) => two((-1, own), (1, o)),
        (None, true) => one((1, own)),
        (None, false) => one((-1, own)),
    };
    let l = GuardedLaw {
        n,
        m,
        guards: build_side_guards(p, compute_law_side(p.t.word, s)),
        line: WordSum { sum: flat(0, 0, 0), words },
    };
    proof {
        assert(tells_law_is(*p, s, up, l));
        lemma_tells_law(*p, s, up, l);
    }
    l
}

/// The law of the bound `x`.
fn within_law(p: &BesidePlan, x: WordBound) -> (l: GuardedLaw)
    requires
        list_fits(*p) && bounded(*p, x),
    ensures
        beside_law(*p, l),
{
    let own = Spot {
        from: p.t.at,
        kind: p.t.kind,
        room: p.t.n,
        at: build_split_word_index(p, 0, 1, 0, 0),
    };
    let line = match x {
        WordBound::Low => WordSum { sum: flat(0, 0, 0), words: one((1, own)) },
        WordBound::Most => WordSum { sum: flat(p.k.of.most as i64, 0, 0), words: one((-1, own)) },
        WordBound::Steps => WordSum {
            sum: Flat { c: 0, x: 0, y: 0, by: Some((1, p.steps)) },
            words: one((-1, own)),
        },
        WordBound::Under => WordSum {
            sum: flat(0, 0, 0),
            words: two((1, start_word(&p.k, 0)), (-1, own)),
        },
    };
    let l = GuardedLaw {
        n: build_split_word_index(p, p.t.n as i64, 0, 0, 0),
        m: None,
        guards: Vec::new(),
        line,
    };
    proof {
        assert(within_law_is(*p, x, l));
        lemma_within_law(*p, x, l);
    }
    l
}

/// **All laws of one list**, or none if the list does not fit the store (`list_fits`).
pub fn beside_laws(p: &BesidePlan) -> (r: Vec<GuardedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] beside_law(*p, r@[i]),
{
    let mut r: Vec<GuardedLaw> = Vec::new();
    let Some(per) = checked_words_per_request(p) else { return r };
    let all = [
        Tells::Units,
        Tells::Step,
        Tells::Last,
        Tells::Old,
        Tells::Start(false),
        Tells::Start(true),
        Tells::Level,
        Tells::Nothing,
        Tells::Tail,
        Tells::TailLevel,
    ];
    let mut i: usize = 0;
    while i < all.len()
        invariant
            list_fits(*p) && per == list_words_per_request(p.t.word, p.k.of.w.keeps as int),
            forall|i: int| 0 <= i < r@.len() ==> #[trigger] beside_law(*p, r@[i]),
        decreases all@.len() - i,
    {
        if check_list_has_meaning(p.t.word, all[i]) {
            r.push(tells_law(p, per, all[i], true));
            r.push(tells_law(p, per, all[i], false));
        }
        i += 1;
    }
    r.push(within_law(p, WordBound::Low));
    match p.t.word {
        SplitListRole::RunStarts => if p.steps < p.k.of.params as u64 {
            r.push(within_law(p, WordBound::Steps));
        },
        SplitListRole::WordStarts => r.push(within_law(p, WordBound::Under)),
        _ => r.push(within_law(p, WordBound::Most)),
    }
    r
}

} // verus!
