//! **The laws of a store whose batched requests leave a state in the middle of their steps**
//! ([`way_lines`], [`way_guarded`], [`way_pairs`], [`way_aparts`]): what the facts of its plan
//! require of the units and of the table of cuts. A cut is the place among a row's steps where such
//! a state is left. The list by which some kernels find a unit has no law here.
//!
//! Most of them have one form: at each row some words, each times a factor, plus a number, are at
//! least 0. [`StoreLaw`] names them, `way_form` gives each one's terms, and one lemma shows that
//! all are true of what the owner of the units gives (`lemma_way_true`). The words are in the order
//! of the contracts' text.
use super::apart_laws::ApartLaw;
use super::guarded::{Flat, GuardedLaw, Spot, WordSum};
#[cfg(verus_keep_ghost)]
use super::laws::IndexSum;
use super::laws::{IndexedWordSum, IndexedLaw, WordPlace};
use super::cell_laws::{just, request_and};
use super::list_laws::{flat, one, three, two};
use super::pairs_laws::GuardedDistinctLaw;
use super::ways::IntermediateStatePlan;
use super::word_laws::live_of_class;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, lemma_no_more_tokens, tokens_before},
    record_states::{state_read_at, SpecUnitWords},
};
#[cfg(verus_keep_ghost)]
use super::{
    apart_laws::apart_holds,
    cell_laws::{lemma_line, lemma_sum},
    cells::lemma_starts_rise,
    guarded::{
        flat_value, guarded_holds, guards_true, in_law, law_reads, reach_fits, reach_value,
        spot_fits, spot_word, spots_value,
    },
    laws::{
        names_param_of, law_holds, line_fits, line_true, line_value, place_fits, place_word,
        sum_value,
    },
    list_laws::{lemma_points, lemma_starts_word, place_point},
    pairs_laws::{pairs_hold, point_counts},
    states::{lemma_cut_at, lemma_part_at, lemma_reads_at, rows_said},
    ways::{
        kept_of, last_state_unit, steps_before_intermediate_state, way_cut, way_given, way_known,
        way_ok, way_request,
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, word_of};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_unary_negation};
use vstd::prelude::*;

/// Which law it is, in a module of its own.
mod named {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Which law. The flag says which half of an equality it is, by the sign of the first word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StoreLaw {
    /// A written unit is at least 0.
    UnitLeast,
    /// A written unit is not past the store's last one.
    UnitMost,
    /// The word "there is a state" is at least 0.
    HasLeast,
    /// The word "there is a state" is at most 1.
    HasMost,
    /// The unit that a row starts from is at least 0.
    FromLeast,
    /// The unit that a row starts from is not past the store's last one.
    FromMost,
    /// A row that runs starts from a unit that is not the empty one.
    FromLive,
    /// A row that runs leaves its last state in a unit that is not the empty one.
    LastLive,
    /// A row after those that run starts from the empty unit.
    FromIdle(bool),
    /// A row after those that run names the empty unit for its state in the middle.
    KeptIdle(bool),
    /// A row after those that run names the empty unit for its last state.
    LastIdle(bool),
    /// A cut is at least 0.
    CutLeast,
    /// A cut is not past the record's steps.
    CutMost,
    /// A cut is not before its row's first step.
    CutStart,
    /// Every word of the table of cuts is at least 0.
    BoundLeast,
    /// No word of the table of cuts is past the record's steps.
    BoundMost,
    /// The cut of a row that runs has a step of the row after it.
    Inside,
    /// If a row's cut is not its first step, the row has a unit for that state.
    KeptWhere,
    /// A row has such a unit only if its cut is not its first step.
    WhereKept,
}

} // verus!
}
pub use named::StoreLaw;

verus! {

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn way_line(k: IntermediateStatePlan, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        way_known(k, b, params, said, batch) ==> law_holds(b, params, l)
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn way_law_if(k: IntermediateStatePlan, l: GuardedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        way_known(k, b, params, said, batch) ==> guarded_holds(b, params, l)
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn way_pair(k: IntermediateStatePlan, l: GuardedDistinctLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        way_known(k, b, params, said, batch) ==> pairs_hold(b, params, l)
}

/// `a` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn way_apart(k: IntermediateStatePlan, a: ApartLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        way_known(k, b, params, said, batch) ==> apart_holds(b, params, a)
}

/// `way_ok`, decided.
pub fn way_fits(k: &IntermediateStatePlan) -> (r: bool)
    ensures
        r ==> way_ok(*k),
{
    let w = &k.of.w;
    let cut = match &w.cut_at {
        Some(c) => c.0 == k.cut.0 && super::super::record_open::kind_eq(c.1, k.cut.1),
        None => false,
    };
    if !cut || w.keeps != 2 || k.of.still || k.of.live >= k.of.params as u64 || k.steps
        >= k.of.params as u64 || k.starts.requests != w.requests || w.requests > i32::MAX as u32
        || k.of.most == u32::MAX {
        return false;
    }
    true
}

// ---------------------------------------------------------------- One word
/// A word that a law speaks of, at row `r` of the class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StoreWord {
    /// The unit that the row starts from.
    From,
    /// Whether that unit has a state.
    Has,
    /// Word `r` of the whole table of written units: first those for the states in the middle, then
    /// those for the last states.
    Unit,
    /// The unit for the row's state in the middle of its steps.
    Kept,
    /// The unit for the row's last state.
    Last,
    /// Where the row's steps start.
    Start,
    /// Where the row's steps end.
    Next,
    /// The place among its steps where its state in the middle is left.
    Cut,
    /// Word `r` of the whole table of cuts, the first one included.
    Bound,
}

/// `x` times the row, and `c` more; `idle`: of the rows after those that run.
spec fn request_place(k: IntermediateStatePlan, c: int, x: int, idle: bool) -> Flat {
    Flat {
        c: c as i64,
        x: x as i64,
        y: 0,
        by: if idle {
            Some((1i64, k.of.live))
        } else {
            None
        },
    }
}

/// Where the word lies.
spec fn way_spot(k: IntermediateStatePlan, w: StoreWord, idle: bool) -> Spot {
    let (s, requests) = (k.of.w, k.of.w.requests as int);
    match w {
        StoreWord::From => Spot {
            from: s.from_at,
            kind: s.kind,
            room: s.requests,
            at: request_place(k, 0, 1, idle),
        },
        StoreWord::Has => Spot {
            from: s.has_at,
            kind: s.has_kind,
            room: s.requests,
            at: request_place(k, 0, 1, idle),
        },
        StoreWord::Unit | StoreWord::Kept => Spot {
            from: s.to_at,
            kind: s.kind,
            room: (requests * 2) as u32,
            at: request_place(k, 0, 1, idle),
        },
        StoreWord::Last => Spot {
            from: s.to_at,
            kind: s.kind,
            room: (requests * 2) as u32,
            at: request_place(k, requests, 1, idle),
        },
        StoreWord::Start => Spot {
            from: k.starts.at,
            kind: k.starts.kind,
            room: (requests + 1) as u32,
            at: request_place(k, 0, 1, idle),
        },
        StoreWord::Next => Spot {
            from: k.starts.at,
            kind: k.starts.kind,
            room: (requests + 1) as u32,
            at: request_place(k, 1, 1, idle),
        },
        StoreWord::Cut => Spot {
            from: k.cut.0,
            kind: k.cut.1,
            room: (requests + 1) as u32,
            at: request_place(k, 1, 1, idle),
        },
        StoreWord::Bound => Spot {
            from: k.cut.0,
            kind: k.cut.1,
            room: (requests + 1) as u32,
            at: request_place(k, 0, 1, idle),
        },
    }
}

/// For how many rows the word is given.
spec fn way_places(k: IntermediateStatePlan, w: StoreWord) -> int {
    match w {
        StoreWord::Unit => k.of.w.requests * 2,
        StoreWord::Bound => k.of.w.requests + 1,
        _ => k.of.w.requests as int,
    }
}

/// What the word is.
spec fn way_word(
    k: IntermediateStatePlan,
    said: SpecUnitWords,
    batch: Batch,
    w: StoreWord,
    r: int,
) -> int {
    match w {
        StoreWord::From => state_read_at(said.reads, r).0,
        StoreWord::Has => state_read_at(said.reads, r).2,
        StoreWord::Unit => if r < k.of.w.requests {
            kept_of(said, r)
        } else {
            last_state_unit(said, r - k.of.w.requests)
        },
        StoreWord::Kept => kept_of(said, r),
        StoreWord::Last => last_state_unit(said, r),
        StoreWord::Start => tokens_before(batch, r),
        StoreWord::Next => tokens_before(batch, r + 1),
        StoreWord::Cut => tokens_before(batch, r) + steps_before_intermediate_state(batch, r),
        StoreWord::Bound => if r == 0 {
            0
        } else {
            tokens_before(batch, r - 1) + steps_before_intermediate_state(batch, r - 1)
        },
    }
}

/// Word `r` of the table of cuts is the store's.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_cut_there(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    r: int,
)
    requires
        way_known(k, b, params, said, batch) && 0 <= r <= k.of.w.requests,
    ensures
        word_of(b, column_at(k.cut.0, k.cut.1, k.of.w.requests + 1), r) == said.cuts[r],
        said.cuts.len() == k.of.w.requests + 1,
{
    assert(way_ok(k) && rows_said(b, k.of.w, said)) by {
        reveal(way_known);
        reveal(way_given);
    }
    let s = k.of.w.cut_at->0;
    assert(k.of.w.cut_at == Some(s) && s == k.cut);
    lemma_cut_at(b, k.of.w, said, r);
}

/// The unit in part `j` of the table of written units.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_part_word(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    r: int,
    j: int,
)
    requires
        way_known(k, b, params, said, batch) && 0 <= r < k.of.w.requests && (j == 0 || j == 1),
    ensures
        word_of(
            b,
            column_at(k.of.w.to_at, k.of.w.kind, k.of.w.requests * k.of.w.keeps),
            r + if j == 0 {
                0
            } else {
                k.of.w.requests as int
            },
        ) == if j == 0 {
            kept_of(said, r)
        } else {
            last_state_unit(said, r)
        },
{
    reveal(way_known);
    reveal(way_given);
    lemma_mul_basics(k.of.w.requests as int);
    lemma_part_at(b, k.of.w, said, r, j);
}

/// **The word stands in the block**: at row `r` its own, inside its table.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_table_word(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    w: StoreWord,
    r: int,
)
    requires
        way_known(k, b, params, said, batch) && 0 <= r < way_places(k, w),
    ensures
        ({
            let p = way_spot(k, w, false);
            0 <= p.at.c + p.at.x * r < p.room && word_of(
                b,
                column_at(p.from, p.kind, p.room as int),
                p.at.c + p.at.x * r,
            ) == way_word(k, said, batch, w, r)
        }),
{
    let (s, requests) = (k.of.w, k.of.w.requests as int);
    assert(way_ok(k)) by {
        reveal(way_known);
        reveal(way_given);
    }
    lemma_mul_basics(r);
    match w {
        StoreWord::From | StoreWord::Has => {
            reveal(way_known);
            lemma_reads_at(b, s, said, r);
        },
        StoreWord::Unit => {
            if r < requests {
                lemma_part_word(k, b, params, said, batch, r, 0);
            } else {
                lemma_part_word(k, b, params, said, batch, r - requests, 1);
            }
        },
        StoreWord::Kept => lemma_part_word(k, b, params, said, batch, r, 0),
        StoreWord::Last => lemma_part_word(k, b, params, said, batch, r, 1),
        StoreWord::Start | StoreWord::Next => {
            reveal(way_known);
            lemma_starts_word(b, k.starts, batch);
        },
        StoreWord::Cut => {
            reveal(way_known);
            assert(way_cut(said, batch, r)) by {
                reveal(way_given);
            }
            lemma_cut_there(k, b, params, said, batch, r + 1);
        },
        StoreWord::Bound => {
            lemma_cut_there(k, b, params, said, batch, r);
            reveal(way_known);
            reveal(way_given);
            if r > 0 {
                assert(way_cut(said, batch, r - 1));
            }
        },
    }
}

/// So a law reads it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_spot(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    w: (StoreWord, bool),
    x: int,
)
    requires
        way_known(k, b, params, said, batch) && 0 <= x,
        x + (if w.1 {
            batch.requests@.len() as int
        } else {
            0
        }) < way_places(k, w.0),
    ensures
        spot_fits(params, way_spot(k, w.0, w.1), x, 0),
        spot_word(b, params, way_spot(k, w.0, w.1), x, 0) == way_word(
            k,
            said,
            batch,
            w.0,
            x + if w.1 {
                batch.requests@.len() as int
            } else {
                0
            },
        ),
{
    let n = batch.requests@.len() as int;
    let r = x + if w.1 {
        n
    } else {
        0
    };
    let p = way_spot(k, w.0, w.1);
    lemma_table_word(k, b, params, said, batch, w.0, r);
    assert(params.len() == k.of.params && k.of.live < k.of.params && params[k.of.live as int] == n)
        by {
        reveal(way_known);
        reveal(way_given);
    }
    lemma_mul_basics(0);
    lemma_mul_basics(n);
    lemma_mul_basics(x);
    lemma_mul_basics(r);
    assert(flat_value(p.at, params, x, 0) == p.at.c + p.at.x * r);
}

// ---------------------------------------------------------------- A sum of words
/// `c`, the record's steps if `steps`, and one word or two, each so many times.
#[derive(Clone, Copy)]
pub struct LawTerm {
    /// The number.
    pub c: i64,
    /// Whether the record's steps are added.
    pub steps: bool,
    /// The first word.
    pub a: (i64, StoreWord),
    /// The second.
    pub b: Option<(i64, StoreWord)>,
}

/// `m` times `v`.
spec fn times_of(m: i64, v: int) -> int {
    if m == 1 {
        v
    } else if m == -1 {
        -v
    } else {
        m * v
    }
}

/// What a word adds, if it is there.
spec fn part_of(
    k: IntermediateStatePlan,
    said: SpecUnitWords,
    batch: Batch,
    o: Option<(i64, StoreWord)>,
    r: int,
) -> int {
    match o {
        Some(p) => times_of(p.0, way_word(k, said, batch, p.1, r)),
        None => 0,
    }
}

/// The sum's value at row `r`.
spec fn term_value(
    k: IntermediateStatePlan,
    said: SpecUnitWords,
    batch: Batch,
    t: LawTerm,
    r: int,
) -> int {
    t.c + (if t.steps {
        tokens_before(batch, batch.requests@.len() as int)
    } else {
        0
    }) + part_of(k, said, batch, Some(t.a), r) + part_of(k, said, batch, t.b, r)
}

/// Each of the words is told of row `r`.
spec fn term_fits(k: IntermediateStatePlan, t: LawTerm, r: int) -> bool {
    &&& r < way_places(k, t.a.1)
    &&& t.b matches Some(p) ==> r < way_places(k, p.1)
}

/// Its words, as a law has them.
spec fn term_spots(k: IntermediateStatePlan, t: LawTerm, idle: bool) -> Seq<(i64, Spot)> {
    let a = (t.a.0, way_spot(k, t.a.1, idle));
    match t.b {
        Some(b) => seq![a, (b.0, way_spot(k, b.1, idle))],
        None => seq![a],
    }
}

/// `s` is the sum.
#[verifier::opaque]
spec fn term_is(k: IntermediateStatePlan, t: LawTerm, idle: bool, s: WordSum) -> bool {
    &&& s.sum == (Flat {
        c: t.c,
        x: 0,
        y: 0,
        by: if t.steps {
            Some((1i64, k.steps))
        } else {
            None
        },
    })
    &&& s.words@ =~= term_spots(k, t, idle)
}

/// **The sum's value in the block.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_term(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    t: (LawTerm, bool, WordSum),
    x: int,
)
    requires
        way_known(k, b, params, said, batch) && term_is(k, t.0, t.1, t.2) && 0 <= x,
        term_fits(
            k,
            t.0,
            x + if t.1 {
                batch.requests@.len() as int
            } else {
                0
            },
        ) && (t.1 ==> t.0.b is None),
    ensures
        reach_fits(params, t.2, x, 0) && reach_value(b, params, t.2, x, 0) == term_value(
            k,
            said,
            batch,
            t.0,
            x + if t.1 {
                batch.requests@.len() as int
            } else {
                0
            },
        ),
{
    let (t, idle, s) = t;
    let n = batch.requests@.len() as int;
    let r = x + if idle {
        n
    } else {
        0
    };
    reveal(term_is);
    assert(params.len() == k.of.params && k.steps < k.of.params && params[k.steps as int]
        == tokens_before(batch, n)) by {
        reveal(way_known);
        reveal(way_given);
    }
    lemma_spot(k, b, params, said, batch, (t.a.1, idle), x);
    lemma_mul_basics(way_word(k, said, batch, t.a.1, r));
    lemma_mul_unary_negation(1, way_word(k, said, batch, t.a.1, r));
    if let Some(p) = t.b {
        lemma_spot(k, b, params, said, batch, (p.1, idle), x);
        lemma_mul_basics(way_word(k, said, batch, p.1, r));
        lemma_mul_unary_negation(1, way_word(k, said, batch, p.1, r));
    }
    lemma_mul_basics(0);
    lemma_mul_basics(x);
    lemma_mul_basics(tokens_before(batch, n));
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 3);
}

/// `way_spot`.
fn spot_of(k: &IntermediateStatePlan, w: StoreWord, idle: bool) -> (r: Spot)
    requires
        way_ok(*k),
    ensures
        r == way_spot(*k, w, idle),
{
    let (s, requests) = (&k.of.w, k.of.w.requests);
    let by = if idle {
        Some((1i64, k.of.live))
    } else {
        None
    };
    let at = |c: i64, x: i64| -> (f: Flat)
        ensures
            f == (Flat { c, x, y: 0, by }),
        { Flat { c, x, y: 0, by } };
    let one = at(0, 1);
    match w {
        StoreWord::From => Spot { from: s.from_at, kind: s.kind, room: requests, at: one },
        StoreWord::Has => Spot { from: s.has_at, kind: s.has_kind, room: requests, at: one },
        StoreWord::Unit | StoreWord::Kept => Spot {
            from: s.to_at,
            kind: s.kind,
            room: requests * 2,
            at: one,
        },
        StoreWord::Last => Spot {
            from: s.to_at,
            kind: s.kind,
            room: requests * 2,
            at: at(requests as i64, 1),
        },
        StoreWord::Start => Spot {
            from: k.starts.at,
            kind: k.starts.kind,
            room: requests + 1,
            at: one,
        },
        StoreWord::Next => Spot {
            from: k.starts.at,
            kind: k.starts.kind,
            room: requests + 1,
            at: at(1, 1),
        },
        StoreWord::Cut => Spot { from: k.cut.0, kind: k.cut.1, room: requests + 1, at: at(1, 1) },
        StoreWord::Bound => Spot { from: k.cut.0, kind: k.cut.1, room: requests + 1, at: one },
    }
}

/// The sum, as a law has it.
fn sum_of(k: &IntermediateStatePlan, t: &LawTerm, idle: bool) -> (r: WordSum)
    requires
        way_ok(*k),
    ensures
        term_is(*k, *t, idle, r),
{
    let sum = Flat {
        c: t.c,
        x: 0,
        y: 0,
        by: if t.steps {
            Some((1, k.steps))
        } else {
            None
        },
    };
    let a = (t.a.0, spot_of(k, t.a.1, idle));
    let words = match &t.b {
        Some(b) => two(a, (b.0, spot_of(k, b.1, idle))),
        None => one(a),
    };
    proof {
        reveal(term_is);
    }
    WordSum { sum, words }
}

// ---------------------------------------------------------------- The laws of one coordinate
/// Which rows a law speaks of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LawScope {
    /// Every word of the table of written units.
    Units,
    /// Every word of the table of cuts.
    Cuts,
    /// Every row of the class.
    All,
    /// The rows that run.
    Live,
    /// The rows after those that run.
    Idle,
}

/// `c` and `m` times a word.
spec fn one_term(c: int, m: i64, w: StoreWord) -> LawTerm {
    LawTerm { c: c as i64, steps: false, a: (m, w), b: None }
}

/// `c`, a word, and less another one.
spec fn less_term(c: int, a: StoreWord, b: StoreWord) -> LawTerm {
    LawTerm { c: c as i64, steps: false, a: (1i64, a), b: Some((-1i64, b)) }
}

/// 1 or -1.
spec fn sign_of(up: bool) -> i64 {
    if up {
        1i64
    } else {
        -1i64
    }
}

/// **What the law says**: over which rows, under which condition (a sum that is at least 0), which
/// sum is at least 0.
spec fn way_form(k: IntermediateStatePlan, l: StoreLaw) -> (LawScope, Option<LawTerm>, LawTerm) {
    let most = k.of.most as int;
    match l {
        StoreLaw::UnitLeast => (LawScope::Units, None, one_term(0, 1i64, StoreWord::Unit)),
        StoreLaw::UnitMost => (LawScope::Units, None, one_term(most, -1i64, StoreWord::Unit)),
        StoreLaw::HasLeast => (LawScope::All, None, one_term(0, 1i64, StoreWord::Has)),
        StoreLaw::HasMost => (LawScope::All, None, one_term(1, -1i64, StoreWord::Has)),
        StoreLaw::FromLeast => (LawScope::All, None, one_term(0, 1i64, StoreWord::From)),
        StoreLaw::FromMost => (LawScope::All, None, one_term(most, -1i64, StoreWord::From)),
        StoreLaw::FromLive => (LawScope::Live, None, one_term(-1, 1i64, StoreWord::From)),
        StoreLaw::LastLive => (LawScope::Live, None, one_term(-1, 1i64, StoreWord::Last)),
        StoreLaw::FromIdle(up) => (LawScope::Idle, None, one_term(0, sign_of(up), StoreWord::From)),
        StoreLaw::KeptIdle(up) => (LawScope::Idle, None, one_term(0, sign_of(up), StoreWord::Kept)),
        StoreLaw::LastIdle(up) => (LawScope::Idle, None, one_term(0, sign_of(up), StoreWord::Last)),
        StoreLaw::CutLeast => (LawScope::All, None, one_term(0, 1i64, StoreWord::Cut)),
        StoreLaw::CutMost => (
            LawScope::All,
            None,
            LawTerm { steps: true, ..one_term(0, -1i64, StoreWord::Cut) },
        ),
        StoreLaw::CutStart => (LawScope::All, None, less_term(0, StoreWord::Cut, StoreWord::Start)),
        StoreLaw::BoundLeast => (LawScope::Cuts, None, one_term(0, 1i64, StoreWord::Bound)),
        StoreLaw::BoundMost => (
            LawScope::Cuts,
            None,
            LawTerm { steps: true, ..one_term(0, -1i64, StoreWord::Bound) },
        ),
        StoreLaw::Inside => (LawScope::Live, None, less_term(-1, StoreWord::Next, StoreWord::Cut)),
        StoreLaw::KeptWhere => (
            LawScope::Live,
            Some(less_term(-1, StoreWord::Cut, StoreWord::Start)),
            one_term(-1, 1i64, StoreWord::Kept),
        ),
        StoreLaw::WhereKept => (
            LawScope::Live,
            Some(one_term(-1, 1i64, StoreWord::Kept)),
            less_term(-1, StoreWord::Cut, StoreWord::Start),
        ),
    }
}

/// How many rows these are, where `n` run.
spec fn scope_count(k: IntermediateStatePlan, w: LawScope, n: int) -> int {
    match w {
        LawScope::Units => k.of.w.requests * 2,
        LawScope::Cuts => k.of.w.requests + 1,
        LawScope::All => k.of.w.requests as int,
        LawScope::Live => n,
        LawScope::Idle => k.of.w.requests - n,
    }
}

/// The same, as a law has it.
spec fn scope_flat(k: IntermediateStatePlan, w: LawScope) -> Flat {
    let number = |c: int| Flat { c: c as i64, x: 0, y: 0, by: None };
    match w {
        LawScope::Units => number(k.of.w.requests * 2),
        LawScope::Cuts => number(k.of.w.requests + 1),
        LawScope::All => number(k.of.w.requests as int),
        LawScope::Live => Flat { by: Some((1i64, k.of.live)), ..number(0) },
        LawScope::Idle => Flat { by: Some((-1i64, k.of.live)), ..number(k.of.w.requests as int) },
    }
}

/// `scope_flat`.
fn compute_scope_flat(k: &IntermediateStatePlan, w: LawScope) -> (r: Flat)
    requires
        way_ok(*k),
    ensures
        r == scope_flat(*k, w),
{
    let requests = k.of.w.requests as i64;
    match w {
        LawScope::Units => flat(requests * 2, 0, 0),
        LawScope::Cuts => flat(requests + 1, 0, 0),
        LawScope::All => flat(requests, 0, 0),
        LawScope::Live => Flat { c: 0, x: 0, y: 0, by: Some((1, k.of.live)) },
        LawScope::Idle => Flat { c: requests, x: 0, y: 0, by: Some((-1, k.of.live)) },
    }
}

/// `one_term`.
fn one_term_x(c: i64, m: i64, w: StoreWord) -> (t: LawTerm)
    ensures
        t == one_term(c as int, m, w),
{
    LawTerm { c, steps: false, a: (m, w), b: None }
}

/// `less_term`.
fn less_term_x(c: i64, a: StoreWord, b: StoreWord) -> (t: LawTerm)
    ensures
        t == less_term(c as int, a, b),
{
    LawTerm { c, steps: false, a: (1, a), b: Some((-1, b)) }
}

/// `way_form`.
fn form_of(k: &IntermediateStatePlan, l: StoreLaw) -> (r: (LawScope, Option<LawTerm>, LawTerm))
    requires
        way_ok(*k),
    ensures
        r == way_form(*k, l),
{
    let most = k.of.most as i64;
    let sign = |up: bool| -> (s: i64)
        ensures
            s == sign_of(up),
        {
            if up {
                1
            } else {
                -1
            }
        };
    match l {
        StoreLaw::UnitLeast => (LawScope::Units, None, one_term_x(0, 1, StoreWord::Unit)),
        StoreLaw::UnitMost => (LawScope::Units, None, one_term_x(most, -1, StoreWord::Unit)),
        StoreLaw::HasLeast => (LawScope::All, None, one_term_x(0, 1, StoreWord::Has)),
        StoreLaw::HasMost => (LawScope::All, None, one_term_x(1, -1, StoreWord::Has)),
        StoreLaw::FromLeast => (LawScope::All, None, one_term_x(0, 1, StoreWord::From)),
        StoreLaw::FromMost => (LawScope::All, None, one_term_x(most, -1, StoreWord::From)),
        StoreLaw::FromLive => (LawScope::Live, None, one_term_x(-1, 1, StoreWord::From)),
        StoreLaw::LastLive => (LawScope::Live, None, one_term_x(-1, 1, StoreWord::Last)),
        StoreLaw::FromIdle(up) => (LawScope::Idle, None, one_term_x(0, sign(up), StoreWord::From)),
        StoreLaw::KeptIdle(up) => (LawScope::Idle, None, one_term_x(0, sign(up), StoreWord::Kept)),
        StoreLaw::LastIdle(up) => (LawScope::Idle, None, one_term_x(0, sign(up), StoreWord::Last)),
        StoreLaw::CutLeast => (LawScope::All, None, one_term_x(0, 1, StoreWord::Cut)),
        StoreLaw::CutMost => (
            LawScope::All,
            None,
            LawTerm { c: 0, steps: true, a: (-1, StoreWord::Cut), b: None },
        ),
        StoreLaw::CutStart => (
            LawScope::All,
            None,
            less_term_x(0, StoreWord::Cut, StoreWord::Start),
        ),
        StoreLaw::BoundLeast => (LawScope::Cuts, None, one_term_x(0, 1, StoreWord::Bound)),
        StoreLaw::BoundMost => (
            LawScope::Cuts,
            None,
            LawTerm { c: 0, steps: true, a: (-1, StoreWord::Bound), b: None },
        ),
        StoreLaw::Inside => (
            LawScope::Live,
            None,
            less_term_x(-1, StoreWord::Next, StoreWord::Cut),
        ),
        StoreLaw::KeptWhere => (
            LawScope::Live,
            Some(less_term_x(-1, StoreWord::Cut, StoreWord::Start)),
            one_term_x(-1, 1, StoreWord::Kept),
        ),
        StoreLaw::WhereKept => (
            LawScope::Live,
            Some(one_term_x(-1, 1, StoreWord::Kept)),
            less_term_x(-1, StoreWord::Cut, StoreWord::Start),
        ),
    }
}

/// What the owner's word says of row `r` of the class, of its cut and of its units.
proof fn lemma_request_facts(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    r: int,
)
    requires
        way_given(k, params, said, batch) && 0 <= r < k.of.w.requests,
    ensures
        batch.requests@.len() <= k.of.w.requests && way_ok(k),
        0 <= tokens_before(batch, r) <= tokens_before(batch, r) + steps_before_intermediate_state(
            batch,
            r,
        ) <= tokens_before(batch, r + 1) <= tokens_before(batch, batch.requests@.len() as int),
        r < batch.requests@.len() ==> 1 <= state_read_at(said.reads, r).0,
        r < batch.requests@.len() ==> way_request(k, said, batch, r) && tokens_before(batch, r)
            + steps_before_intermediate_state(batch, r) < tokens_before(batch, r + 1),
        r >= batch.requests@.len() ==> steps_before_intermediate_state(batch, r) == 0 && kept_of(
            said,
            r,
        ) == 0 && last_state_unit(said, r) == 0 && state_read_at(said.reads, r) == (
            0int,
            0int,
            0int,
        ),
        0 <= kept_of(said, r) <= k.of.most && 0 <= last_state_unit(said, r) <= k.of.most && 0
            <= state_read_at(said.reads, r).0 <= k.of.most && 0 <= state_read_at(said.reads, r).2
            <= 1,
{
    reveal(way_given);
    let n = batch.requests@.len() as int;
    lemma_starts_rise(
        batch,
        0,
        if r < n {
            r
        } else {
            n
        },
    );
    if r < n {
        lemma_next_tokens(batch, r);
        lemma_starts_rise(batch, r + 1, n);
        assert(way_request(k, said, batch, r));
    } else {
        lemma_no_more_tokens(batch, r);
        lemma_no_more_tokens(batch, r + 1);
    }
}

/// Law `l` is true at its coordinate `x`: where its guard is not below 0, its line is not.
spec fn law_says(
    k: IntermediateStatePlan,
    said: SpecUnitWords,
    batch: Batch,
    l: StoreLaw,
    x: int,
) -> bool {
    let ((w, guard, line), n) = (way_form(k, l), batch.requests@.len() as int);
    let r = x + if w is Idle {
        n
    } else {
        0
    };
    (guard matches Some(g) ==> term_value(k, said, batch, g, r) >= 0) ==> term_value(
        k,
        said,
        batch,
        line,
        r,
    ) >= 0
}

/// What the lemmas for each group of laws are given: what the owner says, and one coordinate of the
/// law.
spec fn law_at(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: StoreLaw,
    x: int,
) -> bool {
    way_given(k, params, said, batch) && 0 <= x < scope_count(
        k,
        way_form(k, l).0,
        batch.requests@.len() as int,
    )
}

/// The laws of the units that are written.
proof fn lemma_units_true(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: StoreLaw,
    x: int,
)
    requires
        law_at(k, params, said, batch, l, x) && (l is UnitLeast || l is UnitMost),
    ensures
        law_says(k, said, batch, l, x),
{
    let requests = k.of.w.requests as int;
    lemma_mul_basics(x);
    if x < requests {
        lemma_request_facts(k, params, said, batch, x);
    } else {
        lemma_request_facts(k, params, said, batch, x - requests);
    }
}

/// Those of the table of cuts, its first word with them.
proof fn lemma_cuts_true(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: StoreLaw,
    x: int,
)
    requires
        law_at(k, params, said, batch, l, x) && (l is BoundLeast || l is BoundMost),
    ensures
        law_says(k, said, batch, l, x),
{
    lemma_mul_basics(x);
    if x > 0 {
        lemma_request_facts(k, params, said, batch, x - 1);
    } else {
        lemma_starts_rise(batch, 0, batch.requests@.len() as int);
        batch.lemma_batch();
    }
}

/// Those of the rows that run.
proof fn lemma_live_true(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: StoreLaw,
    x: int,
)
    requires
        law_at(k, params, said, batch, l, x) && way_form(k, l).0 is Live,
    ensures
        law_says(k, said, batch, l, x),
{
    assert(batch.requests@.len() <= k.of.w.requests) by {
        reveal(way_given);
    }
    lemma_mul_basics(x);
    lemma_request_facts(k, params, said, batch, x);
    assert(1 <= way_word(k, said, batch, StoreWord::From, x) && 1 <= way_word(
        k,
        said,
        batch,
        StoreWord::Last,
        x,
    ));
    assert(way_word(k, said, batch, StoreWord::Cut, x) + 1 <= way_word(
        k,
        said,
        batch,
        StoreWord::Next,
        x,
    ));
}

/// Those of the rows after them.
proof fn lemma_idle_true(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: StoreLaw,
    x: int,
)
    requires
        law_at(k, params, said, batch, l, x) && way_form(k, l).0 is Idle,
    ensures
        law_says(k, said, batch, l, x),
{
    assert(batch.requests@.len() <= k.of.w.requests) by {
        reveal(way_given);
    }
    lemma_mul_basics(x);
    lemma_request_facts(k, params, said, batch, x + batch.requests@.len());
}

/// Those of every row of the class.
proof fn lemma_all_true(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: StoreLaw,
    x: int,
)
    requires
        law_at(k, params, said, batch, l, x) && way_form(k, l).0 is All,
    ensures
        law_says(k, said, batch, l, x),
{
    lemma_mul_basics(x);
    lemma_request_facts(k, params, said, batch, x);
}

/// **Every law is true of what the owner of the units gives.**
proof fn lemma_way_true(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    l: StoreLaw,
    x: int,
)
    requires
        law_at(k, params, said, batch, l, x),
    ensures
        law_says(k, said, batch, l, x),
{
    match way_form(k, l).0 {
        LawScope::Units => lemma_units_true(k, params, said, batch, l, x),
        LawScope::Cuts => lemma_cuts_true(k, params, said, batch, l, x),
        LawScope::Live => lemma_live_true(k, params, said, batch, l, x),
        LawScope::Idle => lemma_idle_true(k, params, said, batch, l, x),
        LawScope::All => lemma_all_true(k, params, said, batch, l, x),
    }
}

/// The rows of a law, counted in the block's record.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_scope_there(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    w: LawScope,
)
    requires
        way_known(k, b, params, said, batch),
    ensures
        names_param_of(params, scope_flat(k, w).by) && flat_value(scope_flat(k, w), params, 0, 0)
            == scope_count(k, w, batch.requests@.len() as int),
        batch.requests@.len() <= k.of.w.requests && way_ok(k) && way_given(k, params, said, batch),
{
    reveal(way_known);
    reveal(way_given);
    let n = batch.requests@.len() as int;
    lemma_mul_basics(0);
    lemma_mul_basics(n);
    lemma_mul_unary_negation(1, n);
}

/// Every word of the law is told of each of its rows.
proof fn lemma_form_fits(k: IntermediateStatePlan, l: StoreLaw, n: int, x: int)
    requires
        0 <= n <= k.of.w.requests && 0 <= x < scope_count(k, way_form(k, l).0, n),
    ensures
        ({
            let (w, guard, line) = way_form(k, l);
            let r = x + if w is Idle {
                n
            } else {
                0
            };
            &&& term_fits(k, line, r) && (guard matches Some(g) ==> term_fits(k, g, r))
            &&& w is Idle ==> line.b is None && guard is None
        }),
{
}

/// `law` is what `l` says, by its words and its rows.
spec fn law_is(k: IntermediateStatePlan, l: StoreLaw, law: GuardedLaw) -> bool {
    let (w, guard, line) = way_form(k, l);
    let idle = w is Idle;
    &&& law.n == scope_flat(k, w) && law.m is None && term_is(k, line, idle, law.line)
    &&& match guard {
        Some(g) => law.guards@.len() == 1 && term_is(k, g, idle, law.guards@[0]),
        None => law.guards@.len() == 0,
    }
}

/// It is true at one of its rows.
proof fn lemma_law_point(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    of: (StoreLaw, GuardedLaw),
    x: int,
)
    requires
        way_known(k, b, params, said, batch) && way_given(k, params, said, batch) && law_is(
            k,
            of.0,
            of.1,
        ) && batch.requests@.len() <= k.of.w.requests,
        0 <= x < scope_count(k, way_form(k, of.0).0, batch.requests@.len() as int),
    ensures
        place_point(b, params, of.1, x, 0),
{
    // The terms come from the lemmas' ensures, so the match of the 22 laws stays shut: open, the
    // solver searched it for 0.9M rlimit (0.25M shut).
    hide(way_form);
    let (l, law) = of;
    let (w, guard, line) = way_form(k, l);
    let idle = w is Idle;
    lemma_form_fits(k, l, batch.requests@.len() as int, x);
    lemma_way_true(k, params, said, batch, l, x);
    lemma_term(k, b, params, said, batch, (line, idle, law.line), x);
    if let Some(g) = guard {
        lemma_term(k, b, params, said, batch, (g, idle, law.guards@[0]), x);
    }
    reveal(place_point);
    if guards_true(b, params, law, x, 0) && guard is Some {
        reveal(guards_true);
        assert(reach_value(b, params, law.guards@[0], x, 0) >= 0);
    }
}

/// So it is true of every block that a record may leave.
proof fn lemma_law_true(k: IntermediateStatePlan, l: StoreLaw, law: GuardedLaw)
    requires
        law_is(k, l, law),
    ensures
        way_law_if(k, law),
{
    reveal(way_law_if);
    let w = way_form(k, l).0;
    assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
        way_known(k, b, params, said, batch) implies guarded_holds(b, params, law) by {
        lemma_scope_there(k, b, params, said, batch, w);
        assert forall|x: int, y: int| #[trigger] in_law(params, law, x, y) implies place_point(
            b,
            params,
            law,
            x,
            y,
        ) by {
            lemma_law_point(k, b, params, said, batch, (l, law), x);
        }
        lemma_points(b, params, law);
    }
}

/// **Law `l`.**
fn way_law(k: &IntermediateStatePlan, l: StoreLaw) -> (r: GuardedLaw)
    requires
        way_ok(*k),
    ensures
        way_law_if(*k, r),
{
    let (w, guard, line) = form_of(k, l);
    let idle = matches!(w, LawScope::Idle);
    let n = compute_scope_flat(k, w);
    let sum = sum_of(k, &line, idle);
    let guards = match &guard {
        Some(g) => one(sum_of(k, g, idle)),
        None => Vec::new(),
    };
    let law = GuardedLaw { n, m: None, guards, line: sum };
    proof {
        lemma_law_true(*k, l, law);
    }
    law
}

/// Every law of one or more words that holds at each row, or where another word meets a condition.
pub fn way_guarded(k: &IntermediateStatePlan) -> (r: Vec<GuardedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] way_law_if(*k, r@[i]),
{
    let mut laws: Vec<GuardedLaw> = Vec::new();
    if !way_fits(k) {
        return laws;
    }
    let all = [
        StoreLaw::UnitLeast,
        StoreLaw::UnitMost,
        StoreLaw::HasLeast,
        StoreLaw::HasMost,
        StoreLaw::FromLeast,
        StoreLaw::FromMost,
        StoreLaw::FromLive,
        StoreLaw::LastLive,
        StoreLaw::FromIdle(true),
        StoreLaw::FromIdle(false),
        StoreLaw::KeptIdle(true),
        StoreLaw::KeptIdle(false),
        StoreLaw::LastIdle(true),
        StoreLaw::LastIdle(false),
        StoreLaw::CutLeast,
        StoreLaw::CutMost,
        StoreLaw::CutStart,
        StoreLaw::BoundLeast,
        StoreLaw::BoundMost,
        StoreLaw::Inside,
        StoreLaw::KeptWhere,
        StoreLaw::WhereKept,
    ];
    let mut i: usize = 0;
    while i < 22
        invariant
            i <= 22 && way_ok(*k),
            forall|j: int| 0 <= j < laws@.len() ==> #[trigger] way_law_if(*k, laws@[j]),
        decreases 22 - i,
    {
        laws.push(way_law(k, all[i]));
        i += 1;
    }
    laws
}

// ---------------------------------------------------------------- The first cut
/// The first word of the table of cuts is 0, said twice: not below it (`up`), and not above.
fn first_law(k: &IntermediateStatePlan, up: bool) -> (l: IndexedLaw)
    requires
        way_ok(*k),
    ensures
        way_line(*k, l),
{
    let p = WordPlace { from: k.cut.0, kind: k.cut.1, room: k.of.w.requests + 1, at: just(0) };
    let line = IndexedWordSum {
        sum: just(0),
        words: one(
            (
                if up {
                    1i64
                } else {
                    -1i64
                },
                p,
            ),
        ),
    };
    let l = IndexedLaw { count: just(1), line };
    proof {
        reveal(way_line);
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
            way_known(*k, b, params, said, batch) implies law_holds(b, params, l) by {
            reveal(law_holds);
            assert(word_of(b, column_at(k.cut.0, k.cut.1, k.of.w.requests + 1), 0) == 0) by {
                lemma_cut_there(*k, b, params, said, batch, 0);
                reveal(way_known);
                reveal(way_given);
            }
            lemma_sum(l.count, params, 0);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
                b,
                params,
                l.line,
                d,
            ) by {
                lemma_sum(p.at, params, d);
                lemma_sum(l.line.sum, params, d);
                assert(place_fits(params, p, d) && place_word(b, params, p, d) == 0);
                lemma_line(b, params, l.line, d);
            }
        }
    }
    l
}

/// The laws of the first cut.
pub fn way_lines(k: &IntermediateStatePlan) -> (r: Vec<IndexedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] way_line(*k, r@[i]),
{
    if way_fits(k) {
        two(first_law(k, true), first_law(k, false))
    } else {
        Vec::new()
    }
}

// ---------------------------------------------------------------- No unit twice
/// Word `y` of row `x`: the unit for its state on the way, or for its last one.
spec fn unit_of(said: SpecUnitWords, x: int, y: int) -> int {
    if y == 0 {
        kept_of(said, x)
    } else {
        last_state_unit(said, x)
    }
}

/// The words of a row, `less` more, as a sum over the two coordinates.
fn unit_sum(k: &IntermediateStatePlan, less: i64) -> (s: WordSum)
    requires
        way_ok(*k),
    ensures
        s.sum == (Flat { c: less, x: 0, y: 0, by: None }),
        s.words@ =~= seq![
            (
                1i64,
                Spot {
                    from: k.of.w.to_at,
                    kind: k.of.w.kind,
                    room: (k.of.w.requests * 2) as u32,
                    at: Flat { c: 0, x: 1, y: k.of.w.requests as i64, by: None },
                },
            ),
        ],
{
    let spot = Spot {
        from: k.of.w.to_at,
        kind: k.of.w.kind,
        room: k.of.w.requests * 2,
        at: flat(0, 1, k.of.w.requests as i64),
    };
    WordSum { sum: flat(less, 0, 0), words: one((1, spot)) }
}

/// Their value.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_unit_sum(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    s: WordSum,
    p: (int, int),
)
    requires
        way_known(k, b, params, said, batch) && 0 <= p.0 < k.of.w.requests && (p.1 == 0 || p.1
            == 1),
        s.sum.x == 0 && s.sum.y == 0 && s.sum.by is None,
        s.words@ =~= seq![
            (
                1i64,
                Spot {
                    from: k.of.w.to_at,
                    kind: k.of.w.kind,
                    room: (k.of.w.requests * 2) as u32,
                    at: Flat { c: 0, x: 1, y: k.of.w.requests as i64, by: None },
                },
            ),
        ],
    ensures
        reach_fits(params, s, p.0, p.1) && reach_value(b, params, s, p.0, p.1) == s.sum.c + unit_of(
            said,
            p.0,
            p.1,
        ),
{
    let (x, y) = p;
    assert(way_ok(k)) by {
        reveal(way_known);
        reveal(way_given);
    }
    lemma_part_word(k, b, params, said, batch, x, y);
    lemma_mul_basics(k.of.w.requests as int);
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_mul_basics(unit_of(said, x, y));
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 2);
}

/// Two words that both name a unit name different ones.
proof fn lemma_two_units(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    p: (int, int),
    q: (int, int),
)
    requires
        way_given(k, params, said, batch) && p != q && unit_of(said, p.0, p.1) >= 1 && unit_of(
            said,
            q.0,
            q.1,
        ) >= 1,
        0 <= p.0 < batch.requests@.len() && 0 <= q.0 < batch.requests@.len() && (p.1 == 0 || p.1
            == 1) && (q.1 == 0 || q.1 == 1),
    ensures
        unit_of(said, p.0, p.1) != unit_of(said, q.0, q.1),
{
    reveal(way_given);
    if p.1 == 0 && q.1 == 0 {
        assert(kept_of(said, p.0) != kept_of(said, q.0));
    } else if p.1 == 1 && q.1 == 1 {
        assert(last_state_unit(said, p.0) != last_state_unit(said, q.0));
    } else if p.1 == 0 {
        assert(kept_of(said, p.0) != last_state_unit(said, q.0));
    } else {
        assert(kept_of(said, q.0) != last_state_unit(said, p.0));
    }
}

/// **No two words name one unit.**
pub fn way_pairs(k: &IntermediateStatePlan) -> (r: Vec<GuardedDistinctLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] way_pair(*k, r@[i]),
{
    if !way_fits(k) {
        return Vec::new();
    }
    let n = Flat { c: 0, x: 0, y: 0, by: Some((1, k.of.live)) };
    let of = GuardedLaw {
        n,
        m: Some(flat(2, 0, 0)),
        guards: one(unit_sum(k, -1)),
        line: unit_sum(k, 0),
    };
    let l = GuardedDistinctLaw { of };
    proof {
        reveal(way_pair);
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
            way_known(*k, b, params, said, batch) implies pairs_hold(b, params, l) by {
            lemma_scope_there(*k, b, params, said, batch, LawScope::Live);
            lemma_mul_basics(0);
            assert forall|x: int, y: int| #[trigger] in_law(params, of, x, y) implies 0 <= x
                < batch.requests@.len() && (y == 0 || y == 1) && reach_fits(params, of.line, x, y)
                && reach_fits(params, of.guards@[0], x, y) && reach_value(b, params, of.line, x, y)
                == unit_of(said, x, y) && (guards_true(b, params, of, x, y) ==> unit_of(said, x, y)
                >= 1) by {
                lemma_unit_sum(*k, b, params, said, batch, of.line, (x, y));
                lemma_unit_sum(*k, b, params, said, batch, of.guards@[0], (x, y));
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
                lemma_two_units(*k, params, said, batch, (x, y), (v, w));
            }
            reveal(pairs_hold);
        }
    }
    one(l)
}

// ---------------------------------------------------------------- Nobody writes what another row
// starts from
/// The word of a row that runs, as a law of one coordinate has it.
spec fn place_of(k: IntermediateStatePlan, w: StoreWord) -> WordPlace {
    let p = way_spot(k, w, false);
    WordPlace {
        from: p.from,
        kind: p.kind,
        room: p.room,
        at: IndexSum { c: p.at.c, d: 1, by: None },
    }
}

/// `place_of`, of a unit.
fn unit_place(k: &IntermediateStatePlan, w: StoreWord) -> (p: WordPlace)
    requires
        way_ok(*k) && (w is From || w is Kept || w is Last),
    ensures
        p == place_of(*k, w),
{
    let s = &k.of.w;
    match w {
        StoreWord::From => WordPlace {
            from: s.from_at,
            kind: s.kind,
            room: s.requests,
            at: request_and(0),
        },
        StoreWord::Last => WordPlace {
            from: s.to_at,
            kind: s.kind,
            room: s.requests * 2,
            at: request_and(s.requests as i64),
        },
        _ => WordPlace { from: s.to_at, kind: s.kind, room: s.requests * 2, at: request_and(0) },
    }
}

/// Its value at row `d`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_unit_place(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    w: StoreWord,
    d: int,
)
    requires
        way_known(k, b, params, said, batch) && (w is From || w is Kept || w is Last) && 0 <= d
            < k.of.w.requests,
    ensures
        place_fits(params, place_of(k, w), d) && place_word(b, params, place_of(k, w), d)
            == way_word(k, said, batch, w, d),
{
    lemma_table_word(k, b, params, said, batch, w, d);
    lemma_sum(place_of(k, w).at, params, d);
    lemma_mul_basics(d);
}

/// Which of the three laws. The unit for a state in the middle is not one that a row starts from.
/// The unit for a last state is not one that another row starts from, where that row's own unit has
/// a higher number than the one it starts from, or a lower one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UnitsApart {
    /// The states in the middle.
    Kept,
    /// The last states, against the rows whose unit moves up.
    Up,
    /// Against those whose unit moves down.
    Down,
}

/// The right side of the law and its guard at row `d`: the unit that the right side names, and the
/// two units that the guard compares, less 1.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_apart_right(
    k: IntermediateStatePlan,
    a: ApartLaw,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    at: (UnitsApart, int),
)
    requires
        way_known(k, b, params, said, batch) && 0 <= at.1 < batch.requests@.len(),
        a.right.sum == (IndexSum { c: 0, d: 0, by: None }) && a.guard.sum == (IndexSum {
            c: -1i64,
            d: 0,
            by: None,
        }),
        a.right.words@ == seq![
            (
                1i64,
                place_of(
                    k,
                    if at.0 is Kept {
                        StoreWord::Kept
                    } else {
                        StoreWord::From
                    },
                ),
            ),
        ],
        a.guard.words@ == match at.0 {
            UnitsApart::Kept => seq![(1i64, place_of(k, StoreWord::Kept))],
            UnitsApart::Up => seq![
                (1i64, place_of(k, StoreWord::Last)),
                (-1i64, place_of(k, StoreWord::From)),
            ],
            UnitsApart::Down => seq![
                (1i64, place_of(k, StoreWord::From)),
                (-1i64, place_of(k, StoreWord::Last)),
            ],
        },
    ensures
        line_fits(params, a.right, at.1) && line_fits(params, a.guard, at.1),
        line_value(b, params, a.right, at.1) == way_word(
            k,
            said,
            batch,
            if at.0 is Kept {
                StoreWord::Kept
            } else {
                StoreWord::From
            },
            at.1,
        ),
        line_value(b, params, a.guard, at.1) == (match at.0 {
            UnitsApart::Kept => kept_of(said, at.1) - 1,
            UnitsApart::Up => last_state_unit(said, at.1) - said.reads[at.1].from - 1,
            UnitsApart::Down => said.reads[at.1].from - last_state_unit(said, at.1) - 1,
        }),
{
    let (x, d) = at;
    assert(way_given(k, params, said, batch)) by {
        reveal(way_known);
    }
    reveal(way_given);
    if x is Kept {
        lemma_unit_place(k, b, params, said, batch, StoreWord::Kept, d);
    } else {
        lemma_unit_place(k, b, params, said, batch, StoreWord::From, d);
        lemma_unit_place(k, b, params, said, batch, StoreWord::Last, d);
    }
    lemma_sum(a.right.sum, params, d);
    lemma_sum(a.guard.sum, params, d);
    lemma_line(b, params, a.right, d);
    lemma_line(b, params, a.guard, d);
}

/// The law.
fn apart_of(k: &IntermediateStatePlan, x: UnitsApart) -> (a: ApartLaw)
    requires
        way_ok(*k),
    ensures
        way_apart(*k, a),
{
    let counts = live_of_class(k.of.live);
    let alone = |p: WordPlace| -> (l: IndexedWordSum)
        ensures
            l.sum == (IndexSum { c: 0, d: 0, by: None }) && l.words@ == seq![(1i64, p)],
        { IndexedWordSum { sum: just(0), words: one((1, p)) } };
    let (from, kept, last) = (
        unit_place(k, StoreWord::From),
        unit_place(k, StoreWord::Kept),
        unit_place(k, StoreWord::Last),
    );
    let a = match x {
        UnitsApart::Kept => ApartLaw {
            left_count: counts,
            left: alone(from),
            right_count: counts,
            guard: IndexedWordSum { sum: just(-1), words: one((1, kept)) },
            right: alone(kept),
        },
        UnitsApart::Up => ApartLaw {
            left_count: counts,
            left: alone(last),
            right_count: counts,
            guard: IndexedWordSum { sum: just(-1), words: two((1, last), (-1, from)) },
            right: alone(from),
        },
        UnitsApart::Down => ApartLaw {
            left_count: counts,
            left: alone(last),
            right_count: counts,
            guard: IndexedWordSum { sum: just(-1), words: two((1, from), (-1, last)) },
            right: alone(from),
        },
    };
    proof {
        reveal(way_apart);
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, batch: Batch| #[trigger]
            way_known(*k, b, params, said, batch) implies apart_holds(b, params, a) by {
            let n = batch.requests@.len() as int;
            assert(way_given(*k, params, said, batch)) by {
                reveal(way_known);
            }
            assert(params.len() == k.of.params && params[k.of.live as int] == n <= k.of.w.requests)
                by {
                reveal(way_given);
            }
            assert(sum_value(counts, params, 0) == n);
            let (left, right) = if x is Kept {
                (StoreWord::From, StoreWord::Kept)
            } else {
                (StoreWord::Last, StoreWord::From)
            };
            assert forall|d: int| 0 <= d < n implies #[trigger] line_fits(params, a.left, d)
                && line_value(b, params, a.left, d) == way_word(*k, said, batch, left, d) by {
                lemma_unit_place(*k, b, params, said, batch, left, d);
                lemma_sum(a.left.sum, params, d);
                lemma_line(b, params, a.left, d);
            }
            assert forall|d: int| 0 <= d < n implies #[trigger] line_fits(params, a.right, d)
                && line_fits(params, a.guard, d) && line_value(b, params, a.right, d) == way_word(
                *k,
                said,
                batch,
                right,
                d,
            ) && line_value(b, params, a.guard, d) == (match x {
                UnitsApart::Kept => kept_of(said, d) - 1,
                UnitsApart::Up => last_state_unit(said, d) - said.reads[d].from - 1,
                UnitsApart::Down => said.reads[d].from - last_state_unit(said, d) - 1,
            }) by {
                lemma_apart_right(*k, a, b, params, said, batch, (x, d));
            }
            assert forall|d: int, y: int|
                0 <= d < n && 0 <= y < n && line_value(b, params, a.guard, y)
                    >= 0 implies #[trigger] line_value(b, params, a.left, d)
                != #[trigger] line_value(b, params, a.right, y) by {
                assert(line_fits(params, a.left, d) && line_fits(params, a.right, y));
                reveal(way_given);
                if x is Kept {
                    assert(kept_of(said, y) != said.reads[d].from);
                } else {
                    assert(last_state_unit(said, d) != said.reads[y].from);
                }
            }
            assert(a.left_count == counts && a.right_count == counts && names_param_of(
                params,
                counts.by,
            ));
            reveal(apart_holds);
        }
    }
    a
}

/// **No row writes a unit that a row starts from**, except its own unit for its last state.
pub fn way_aparts(k: &IntermediateStatePlan) -> (r: Vec<ApartLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] way_apart(*k, r@[i]),
{
    if way_fits(k) {
        three(
            apart_of(k, UnitsApart::Kept),
            apart_of(k, UnitsApart::Up),
            apart_of(k, UnitsApart::Down),
        )
    } else {
        Vec::new()
    }
}

} // verus!
