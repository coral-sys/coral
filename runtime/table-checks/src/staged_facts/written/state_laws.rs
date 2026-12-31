//! **The laws of a store's units** ([`state_laws`], [`state_once`], [`state_aparts`]): what the
//! facts of a plan ask of the unit that each batched request reads, of the one that it writes, and
//! of the word that says whether there is anything to read.
//!
//! A live batched request reads and writes units of the store, never the empty one, 0. After the
//! last one every word is 0. No two batched requests write one unit, and none reads a unit that
//! another one writes: the owner of the units gives these two (`units_given`), for a store in which
//! a batched request keeps one unit for each record. A store that keeps a unit after each step has
//! more laws ([`many`](super::many)). The bounds of the words here hold for both
//! (`state_words_known`).
use super::apart_laws::ApartLaw;
use super::laws::{IndexedLaw, IndexedWordSum, DistinctLaw, WordPlace, IndexSum};
use super::super::record_write_states::StateWritePlan;
use super::word_laws::{least, line_of, live_of_class, most, WordBound};
#[cfg(verus_keep_ghost)]
use super::super::record_states::{unit_at, state_read_at, SpecUnitWords};
#[cfg(verus_keep_ghost)]
use super::{
    apart_laws::apart_holds,
    laws::{
        counts, names_param_of, law_holds, line_fits, line_true, line_value, once_holds,
        place_fits, place_word, sum_value, words_value,
    },
    states::{read_written, reads_written, units_written},
    word_at,
    word_laws::{keeps, lemma_plain_line, lemma_word_law, line_is, side_fits, word_keeps},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_nonnegative, lemma_mul_unary_negation,
};
use vstd::prelude::*;

verus! {

/// What verified startup knows of a plan's store of units.
#[derive(Clone, Copy)]
pub struct StatePlan {
    /// Where its words go.
    pub w: StateWritePlan,
    /// How many parameters the plan has.
    pub params: usize,
    /// The parameter that says how many batched requests the kernels run.
    pub live: u64,
    /// The store's last unit.
    pub most: u32,
    /// Each live batched request has something to read.
    pub had: bool,
    /// Each live batched request writes the unit that it reads.
    pub still: bool,
}

/// **What the owner of the units gives for `n` batched requests**: each reads and writes a unit of
/// the store and not the empty one, no two write the same one, and if one writes another unit than
/// it reads, nobody writes the one that it reads.
#[verifier::opaque]
pub open spec fn units_given(k: StatePlan, params: Seq<i64>, said: SpecUnitWords, n: int) -> bool {
    &&& params.len() == k.params && k.live < k.params && params[k.live as int] == n
    &&& said.reads.len() == n <= k.w.requests && said.writes.len() == n && k.w.keeps == 1
        && k.w.cut_at is None
    &&& k.had ==> forall|d: int| 0 <= d < n ==> (#[trigger] said.reads[d]).has
    &&& k.still ==> forall|d: int| 0 <= d < n ==> #[trigger] said.writes[d] == said.reads[d].from
    &&& forall|d: int| 0 <= d < n ==> 1 <= #[trigger] said.writes[d] <= k.most
    &&& forall|d: int| 0 <= d < n ==> 1 <= (#[trigger] said.reads[d]).from <= k.most
    &&& forall|d: int, x: int|
        0 <= d < n && 0 <= x < n && d != x ==> #[trigger] said.writes[d]
            != #[trigger] said.writes[x]
    &&& forall|d: int, x: int|
        0 <= d < n && 0 <= x < n && said.writes[x] != said.reads[x].from
            ==> #[trigger] said.writes[d] != (#[trigger] said.reads[x]).from
}

/// **What a record wrote for the store, and what its owner gave.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn units_known(
    k: StatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    n: int,
) -> bool {
    reads_written(b, k.w, said.reads) && units_written(b, k.w, said.writes) && units_given(
        k,
        params,
        said,
        n,
    )
}

/// Each of the `n` batched requests reads a unit of the store, not the empty one. Each of the
/// `keeps` words for the units that it writes names a unit of the store or the empty one; where
/// `keeps` is 1, not the empty one.
#[verifier::opaque]
pub open spec fn bounds_given(k: StatePlan, params: Seq<i64>, said: SpecUnitWords, n: int) -> bool {
    &&& params.len() == k.params && k.live < k.params && params[k.live as int] == n
    &&& said.reads.len() == n <= k.w.requests && said.writes.len() == n * k.w.keeps
        && k.w.cut_at is None
    &&& forall|i: int|
        0 <= i < said.writes.len() ==> (if k.w.keeps == 1 {
            1int
        } else {
            0
        }) <= #[trigger] said.writes[i] <= k.most
    &&& forall|d: int|
        0 <= d < n ==> 1 <= (#[trigger] said.reads[d]).from <= k.most && (k.had
            ==> said.reads[d].has)
    &&& k.still ==> k.w.keeps == 1 && forall|d: int|
        0 <= d < n ==> #[trigger] said.writes[d] == said.reads[d].from
}

/// What a record wrote for the store, with units in their bounds.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn state_words_known(
    k: StatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    n: int,
) -> bool {
    reads_written(b, k.w, said.reads) && units_written(b, k.w, said.writes) && bounds_given(
        k,
        params,
        said,
        n,
    )
}

/// Where each batched request keeps one unit, what the owner gives puts the units in their bounds.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_units_words(
    k: StatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    n: int,
)
    requires
        units_known(k, b, params, said, n),
    ensures
        state_words_known(k, b, params, said, n),
{
    reveal(units_known);
    reveal(units_given);
    reveal(state_words_known);
    reveal(bounds_given);
    lemma_mul_basics(n);
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn state_law_of(k: StatePlan, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, n: int| #[trigger]
        state_words_known(k, b, params, said, n) ==> law_holds(b, params, l)
}

/// `o` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn state_once_of(k: StatePlan, o: DistinctLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, n: int| #[trigger]
        units_known(k, b, params, said, n) ==> once_holds(b, params, o)
}

/// `a` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn state_apart_of(k: StatePlan, a: ApartLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, n: int| #[trigger]
        units_known(k, b, params, said, n) ==> apart_holds(b, params, a)
}

/// One of the store's tables.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UnitWord {
    /// The unit that a batched request reads.
    From,
    /// The unit that a batched request writes.
    To,
    /// Whether there is anything to read.
    Has,
    /// The cell that it reads in the unit, for a plan whose kernels need it.
    Cell,
}

/// Which batched requests a law speaks of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StateLawScope {
    /// All that the tables have room for.
    All,
    /// The live ones.
    Live,
    /// The places after the live ones.
    Idle,
}

/// How many words of the table each batched request has.
// verus-lint: allow(no-new-open-spec): one of two numbers
pub open spec fn words_per_request(k: StatePlan, t: UnitWord) -> int {
    if t is To {
        k.w.keeps as int
    } else {
        1
    }
}

/// The index of place `d` in the scope `of`, where `n` batched requests are live.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn unit_word_index(
    k: StatePlan,
    t: UnitWord,
    of: StateLawScope,
    n: int,
    d: int,
) -> int {
    d + if of is Idle {
        words_per_request(k, t) * n
    } else {
        0
    }
}

/// 32 bits hold every index into the table of written units, and the parameter for the live batched
/// requests exists.
// verus-lint: allow(no-new-open-spec): one product
pub open spec fn fits_32(k: StatePlan) -> bool {
    k.w.requests * k.w.keeps <= u32::MAX && k.live < k.params
}

/// The word at place `d` in the scope `of`, for each `d`.
// verus-lint: allow(no-new-open-spec): one struct a table
pub open spec fn unit_place(k: StatePlan, t: UnitWord, of: StateLawScope) -> WordPlace {
    let at = IndexSum {
        c: 0,
        d: 1,
        by: if of is Idle {
            Some((words_per_request(k, t) as i64, k.live))
        } else {
            None
        },
    };
    match t {
        UnitWord::From => WordPlace { from: k.w.from_at, kind: k.w.kind, room: k.w.requests, at },
        UnitWord::To => WordPlace {
            from: k.w.to_at,
            kind: k.w.kind,
            room: (k.w.requests * k.w.keeps) as u32,
            at,
        },
        UnitWord::Has => WordPlace { from: k.w.has_at, kind: k.w.has_kind, room: k.w.requests, at },
        UnitWord::Cell => WordPlace { from: cell_from(k), kind: k.w.kind, room: k.w.requests, at },
    }
}

/// The first byte of the table of cells, where there is one.
// verus-lint: allow(no-new-open-spec): a table that a plan may lack
pub open spec fn cell_from(k: StatePlan) -> usize {
    match k.w.cell_at {
        Some(at) => at,
        None => 0,
    }
}

/// Word `r` of the table. In the table of written units this is the `r`-th of all words, of which
/// each batched request has `keeps`. In every other table it is what batched request `r` is told.
// verus-lint: allow(no-new-open-spec): one word a table
pub open spec fn table_word_of_request(t: UnitWord, said: SpecUnitWords, r: int) -> int {
    match t {
        UnitWord::From => state_read_at(said.reads, r).0,
        UnitWord::To => unit_at(said.writes, r),
        UnitWord::Has => state_read_at(said.reads, r).2,
        UnitWord::Cell => state_read_at(said.reads, r).1,
    }
}

/// The word of the table at place `d` in the scope `of`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_unit_word(
    k: StatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    n: int,
    x: (UnitWord, StateLawScope, int),
)
    requires
        state_words_known(k, b, params, said, n) && fits_32(k) && (x.0 is Cell
            ==> k.w.cell_at is Some),
        0 <= x.2 && unit_word_index(k, x.0, x.1, n, x.2) < k.w.requests * words_per_request(k, x.0),
    ensures
        ({
            let p = unit_place(k, x.0, x.1);
            place_fits(params, p, x.2) && place_word(b, params, p, x.2) == table_word_of_request(
                x.0,
                said,
                unit_word_index(k, x.0, x.1, n, x.2),
            )
        }),
{
    reveal(state_words_known);
    reveal(bounds_given);
    let (t, of, d) = x;
    let (p, r) = (unit_place(k, t, of), unit_word_index(k, t, of, n, d));
    lemma_mul_basics(d);
    lemma_mul_basics(n);
    lemma_mul_basics(k.w.requests as int);
    lemma_mul_nonnegative(words_per_request(k, t), n);
    assert(sum_value(p.at, params, d) == r);
    if t is To {
        reveal(units_written);
        assert(word_at(b, k.w.to_at as int, k.w.kind, r) == unit_at(said.writes, r));
    } else {
        reveal(reads_written);
        assert(read_written(b, k.w, state_read_at(said.reads, r), r));
        reveal(read_written);
    }
}

/// What the owner gives makes every word of the table in this scope at least `at` (`up`), or at
/// most `at`.
#[verifier::opaque]
pub open spec fn bound_true(
    k: StatePlan,
    t: UnitWord,
    of: StateLawScope,
    up: bool,
    at: i64,
) -> bool {
    match (of, t) {
        (_, UnitWord::Cell) => up && at <= 0,
        (StateLawScope::Idle, _) => if up {
            at <= 0
        } else {
            at >= 0
        },
        (StateLawScope::Live, UnitWord::From) => if up {
            at <= 1
        } else {
            at >= k.most
        },
        (StateLawScope::Live, UnitWord::To) => k.w.keeps == 1 && if up {
            at <= 1
        } else {
            at >= k.most
        },
        (StateLawScope::Live, UnitWord::Has) => if up {
            at <= (if k.had {
                1int
            } else {
                0
            })
        } else {
            at >= 1
        },
        (_, UnitWord::Has) => if up {
            at <= 0
        } else {
            at >= 1
        },
        _ => if up {
            at <= 0
        } else {
            at >= k.most
        },
    }
}

/// A bound that `bound_true` allows is kept by every word in its scope.
proof fn lemma_bound(
    k: StatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    n: int,
    x: (UnitWord, StateLawScope, bool, i64),
    d: int,
)
    requires
        bounds_given(k, params, said, n) && bound_true(k, x.0, x.1, x.2, x.3),
        0 <= d && (x.1 is Live ==> d < n),
    ensures
        ({
            let w = table_word_of_request(x.0, said, unit_word_index(k, x.0, x.1, n, d));
            if x.2 {
                w >= x.3
            } else {
                w <= x.3
            }
        }),
{
    reveal(bounds_given);
    reveal(bound_true);
    let r = unit_word_index(k, x.0, x.1, n, d);
    lemma_mul_basics(n);
    lemma_mul_is_commutative(k.w.keeps as int, n);
    lemma_mul_nonnegative(words_per_request(k, x.0), n);
    if x.0 is To {
        if r < said.writes.len() {
            assert(said.writes[r] <= k.most);
        }
    } else if r < n {
        assert(1 <= said.reads[r].from <= k.most && (k.had ==> said.reads[r].has));
    }
}

/// How many places the scope has in the table, where `n` batched requests are live.
proof fn lemma_places(
    k: StatePlan,
    params: Seq<i64>,
    n: int,
    x: (UnitWord, StateLawScope),
    counts: IndexSum,
)
    requires
        k.live < k.params && params.len() == k.params && params[k.live as int] == n && 0 <= n
            <= k.w.requests,
        counts == match x.1 {
            StateLawScope::All => IndexSum {
                c: (k.w.requests * words_per_request(k, x.0)) as i64,
                d: 0,
                by: None,
            },
            StateLawScope::Live => IndexSum { c: 0, d: 0, by: Some((1i64, k.live)) },
            StateLawScope::Idle => IndexSum {
                c: (k.w.requests * words_per_request(k, x.0)) as i64,
                d: 0,
                by: Some(((-words_per_request(k, x.0)) as i64, k.live)),
            },
        },
        k.w.requests * words_per_request(k, x.0) <= u32::MAX,
        x.1 is Live ==> words_per_request(k, x.0) == 1,
    ensures
        names_param_of(params, counts.by),
        forall|d: int|
            0 <= d < sum_value(counts, params, 0) ==> #[trigger] unit_word_index(k, x.0, x.1, n, d)
                < k.w.requests * words_per_request(k, x.0) && (x.1 is Live ==> d < n),
{
    let one = words_per_request(k, x.0);
    lemma_mul_basics(n);
    lemma_mul_basics(k.w.requests as int);
    lemma_mul_nonnegative(k.w.requests as int, one);
    lemma_mul_unary_negation(one, n);
}

/// The law that the table's words in the scope `of` are at least `at` (`up`), or at most `at`.
fn unit_law(k: &StatePlan, t: UnitWord, of: StateLawScope, up: bool, at: i64) -> (r: Option<
    IndexedLaw,
>)
    requires
        bound_true(*k, t, of, up, at) && fits_32(*k) && (t is Cell ==> k.w.cell_at is Some),
    ensures
        r matches Some(l) ==> state_law_of(*k, l),
{
    let side = if up {
        least(at)?
    } else {
        most(at)
    };
    proof {
        lemma_mul_nonnegative(k.w.requests as int, k.w.keeps as int);
        lemma_mul_basics(k.w.requests as int);
    }
    let one = if matches!(t, UnitWord::To) {
        k.w.keeps
    } else {
        1
    };
    let size = k.w.requests * one;
    let word = IndexSum {
        c: 0,
        d: 1,
        by: if matches!(of, StateLawScope::Idle) {
            Some((one as i64, k.live))
        } else {
            None
        },
    };
    let p = match t {
        UnitWord::From => WordPlace {
            from: k.w.from_at,
            kind: k.w.kind,
            room: k.w.requests,
            at: word,
        },
        UnitWord::To => WordPlace { from: k.w.to_at, kind: k.w.kind, room: size, at: word },
        UnitWord::Has => WordPlace {
            from: k.w.has_at,
            kind: k.w.has_kind,
            room: k.w.requests,
            at: word,
        },
        UnitWord::Cell => {
            let from = k.w.cell_at?;
            WordPlace { from, kind: k.w.kind, room: k.w.requests, at: word }
        },
    };
    let bound = match of {
        StateLawScope::All => IndexSum { c: size as i64, d: 0, by: None },
        StateLawScope::Live => live_of_class(k.live),
        StateLawScope::Idle => IndexSum { c: size as i64, d: 0, by: Some((-(one as i64), k.live)) },
    };
    let l = IndexedLaw { count: bound, line: line_of(p, side) };
    proof {
        reveal(state_law_of);
        assert(p == unit_place(*k, t, of));
        assert(of is Live ==> words_per_request(*k, t) == 1) by {
            reveal(bound_true);
        }
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, n: int| #[trigger]
            state_words_known(*k, b, params, said, n) implies law_holds(b, params, l) by {
            assert(bounds_given(*k, params, said, n)) by {
                reveal(state_words_known);
            }
            assert(params.len() == k.params && params[k.live as int] == n && 0 <= n <= k.w.requests)
                by {
                reveal(bounds_given);
            }
            lemma_places(*k, params, n, (t, of), l.count);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] word_keeps(
                b,
                params,
                (p, side),
                d,
            ) by {
                assert(unit_word_index(*k, t, of, n, d) < k.w.requests * words_per_request(*k, t));
                lemma_unit_word(*k, b, params, said, n, (t, of, d));
                lemma_bound(*k, params, said, n, (t, of, up, at), d);
            }
            lemma_word_law(b, params, l, (p, side));
        }
    }
    Some(l)
}

/// The law that each live batched request has something to read.
pub fn had_law(k: &StatePlan) -> (r: Option<IndexedLaw>)
    requires
        k.had && fits_32(*k),
    ensures
        r matches Some(l) ==> state_law_of(*k, l),
{
    proof {
        reveal(bound_true);
    }
    unit_law(k, UnitWord::Has, StateLawScope::Live, true, 1)
}

/// **Every law of a single word, and that a unit stays where it was read**, among which verified
/// startup looks for a fact.
pub fn state_laws(k: &StatePlan) -> (r: Vec<IndexedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] state_law_of(*k, r@[i]),
{
    let mut laws: Vec<IndexedLaw> = Vec::new();
    if k.live >= k.params as u64 || k.w.requests.checked_mul(k.w.keeps).is_none() {
        return laws;
    }
    let one = k.w.keeps == 1;
    proof {
        reveal(bound_true);
    }
    let hi = k.most as i64;
    let asked = [
        (UnitWord::From, StateLawScope::All, true, 0i64),
        (UnitWord::From, StateLawScope::All, false, hi),
        (UnitWord::To, StateLawScope::All, true, 0),
        (UnitWord::To, StateLawScope::All, false, hi),
        (UnitWord::Has, StateLawScope::All, true, 0),
        (UnitWord::Has, StateLawScope::All, false, 1),
        (UnitWord::To, StateLawScope::Live, true, 1),
        (UnitWord::From, StateLawScope::Live, true, 1),
        (UnitWord::From, StateLawScope::Idle, true, 0),
        (UnitWord::From, StateLawScope::Idle, false, 0),
        (UnitWord::To, StateLawScope::Idle, true, 0),
        (UnitWord::To, StateLawScope::Idle, false, 0),
    ];
    let mut i: usize = 0;
    while i < 12
        invariant
            i <= 12 && fits_32(*k) && one == (k.w.keeps == 1),
            forall|j: int|
                0 <= j < 12 ==> (bound_true(
                    *k,
                    (#[trigger] asked@[j]).0,
                    asked@[j].1,
                    asked@[j].2,
                    asked@[j].3,
                ) || (!one && asked@[j].0 is To && asked@[j].1 is Live)) && !(asked@[j].0 is Cell),
            forall|j: int| 0 <= j < laws@.len() ==> #[trigger] state_law_of(*k, laws@[j]),
        decreases 12 - i,
    {
        let x = asked[i];
        assert(x == asked@[i as int]);
        // Where a batched request has several units, those after its last step are the empty one,
        // so this bound does not hold.
        if one || !matches!(x, (UnitWord::To, StateLawScope::Live, _, _)) {
            if let Some(l) = unit_law(k, x.0, x.1, x.2, x.3) {
                laws.push(l);
            }
        }
        i += 1;
    }
    // These come after the others, since `unit_ask` finds the bounds above by their place in the
    // list.
    if k.had {
        if let Some(l) = had_law(k) {
            laws.push(l);
        }
    }
    if k.still && one {
        laws.push(still_law(k, true));
        laws.push(still_law(k, false));
    }
    if k.w.cell_at.is_some() {
        proof {
            reveal(bound_true);
        }
        if let Some(l) = unit_law(k, UnitWord::Cell, StateLawScope::All, true, 0) {
            laws.push(l);
        }
    }
    laws
}

/// The line that is just the table's word for a live batched request.
fn alone(k: &StatePlan, t: UnitWord) -> (l: IndexedWordSum)
    requires
        (t is From || t is To) && k.w.keeps == 1,
    ensures
        line_is(
            l,
            unit_place(*k, t, StateLawScope::Live),
            WordBound { up: true, sum: IndexSum { c: 0, d: 0, by: None } },
        ),
{
    let at = IndexSum { c: 0, d: 1, by: None };
    proof {
        lemma_mul_basics(k.w.requests as int);
    }
    let from = match t {
        UnitWord::From => k.w.from_at,
        _ => k.w.to_at,
    };
    line_of(
        WordPlace { from, kind: k.w.kind, room: k.w.requests, at },
        WordBound { up: true, sum: IndexSum { c: 0, d: 0, by: None } },
    )
}

/// The value of that line is what the batched request is told.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_alone(
    k: StatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    n: int,
    x: (UnitWord, IndexedWordSum, int),
)
    requires
        units_known(k, b, params, said, n) && 0 <= x.2 < n && (x.0 is From || x.0 is To),
        line_is(
            x.1,
            unit_place(k, x.0, StateLawScope::Live),
            WordBound { up: true, sum: IndexSum { c: 0, d: 0, by: None } },
        ),
    ensures
        line_fits(params, x.1, x.2) && line_value(b, params, x.1, x.2) == table_word_of_request(
            x.0,
            said,
            x.2,
        ),
{
    assert(n <= k.w.requests && k.w.keeps == 1 && k.live < k.params) by {
        reveal(units_known);
        reveal(units_given);
    }
    lemma_units_words(k, b, params, said, n);
    lemma_mul_basics(k.w.requests as int);
    let (p, side) = (
        unit_place(k, x.0, StateLawScope::Live),
        WordBound { up: true, sum: IndexSum { c: 0, d: 0, by: None } },
    );
    lemma_unit_word(k, b, params, said, n, (x.0, StateLawScope::Live, x.2));
    lemma_plain_line(b, params, x.1, p, x.2);
    super::word_laws::lemma_line_is(b, params, x.1, (p, side), x.2);
}

/// **No two live batched requests write one unit.**
pub fn state_once(k: &StatePlan) -> (o: DistinctLaw)
    requires
        k.live < k.params && k.w.keeps == 1,
    ensures
        state_once_of(*k, o),
{
    let o = DistinctLaw { count: live_of_class(k.live), line: alone(k, UnitWord::To), live: false };
    proof {
        reveal(state_once_of);
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, n: int| #[trigger]
            units_known(*k, b, params, said, n) implies once_holds(b, params, o) by {
            reveal(once_holds);
            assert(units_given(*k, params, said, n)) by {
                reveal(units_known);
            }
            reveal(units_given);
            assert forall|d: int|
                0 <= d < sum_value(o.count, params, 0) implies #[trigger] line_fits(
                params,
                o.line,
                d,
            ) && line_value(b, params, o.line, d) == said.writes[d] by {
                lemma_alone(*k, b, params, said, n, (UnitWord::To, o.line, d));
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
                assert(said.writes[d] != said.writes[x]);
            }
        }
    }
    o
}

/// The unit that a batched request writes less the one that it reads (`over`), or the other way
/// round. The word with factor 1 comes first.
// verus-lint: allow(no-new-open-spec): one list of two words
pub open spec fn moved_words(k: StatePlan, over: bool) -> Seq<(i64, WordPlace)> {
    let (to, from) = (
        unit_place(k, UnitWord::To, StateLawScope::Live),
        unit_place(k, UnitWord::From, StateLawScope::Live),
    );
    if over {
        seq![(1i64, to), (-1i64, from)]
    } else {
        seq![(1i64, from), (-1i64, to)]
    }
}

/// The line of `moved_words`, less 1.
fn unit_difference(k: &StatePlan, over: bool) -> (l: IndexedWordSum)
    requires
        k.w.keeps == 1,
    ensures
        l.sum == (IndexSum { c: -1i64, d: 0, by: None }) && l.words@ =~= moved_words(*k, over),
{
    let at = IndexSum { c: 0, d: 1, by: None };
    proof {
        lemma_mul_basics(k.w.requests as int);
    }
    let (to, from) = (
        WordPlace { from: k.w.to_at, kind: k.w.kind, room: k.w.requests, at },
        WordPlace { from: k.w.from_at, kind: k.w.kind, room: k.w.requests, at },
    );
    let words = if over {
        vec![(1, to), (-1, from)]
    } else {
        vec![(1, from), (-1, to)]
    };
    IndexedWordSum { sum: IndexSum { c: -1, d: 0, by: None }, words }
}

/// The value of a line with the words `moved_words`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_moved_value(
    k: StatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    n: int,
    x: (bool, IndexedWordSum, int),
)
    requires
        state_words_known(k, b, params, said, n) && k.w.keeps == 1 && k.live < k.params && 0 <= x.2
            < n,
        x.1.sum.d == 0 && x.1.sum.by is None && x.1.words@ =~= moved_words(k, x.0),
    ensures
        n <= k.w.requests && said.writes.len() == n && said.reads.len() == n,
        line_fits(params, x.1, x.2),
        line_value(b, params, x.1, x.2) == x.1.sum.c + if x.0 {
            said.writes[x.2] - said.reads[x.2].from
        } else {
            said.reads[x.2].from - said.writes[x.2]
        },
{
    lemma_mul_basics(k.w.requests as int);
    lemma_mul_basics(n);
    assert(n <= k.w.requests && said.writes.len() == n && said.reads.len() == n) by {
        reveal(state_words_known);
        reveal(bounds_given);
    }
    let (over, l, d) = x;
    lemma_unit_word(k, b, params, said, n, (UnitWord::To, StateLawScope::Live, d));
    lemma_unit_word(k, b, params, said, n, (UnitWord::From, StateLawScope::Live, d));
    reveal(line_fits);
    reveal_with_fuel(words_value, 3);
    let (to, from) = (
        table_word_of_request(UnitWord::To, said, d),
        table_word_of_request(UnitWord::From, said, d),
    );
    lemma_mul_basics(d);
    lemma_mul_basics(to);
    lemma_mul_basics(from);
    coral_math::index::lemma_neg_terms(0, 0, 0, to);
    coral_math::index::lemma_neg_terms(0, 0, 0, from);
}

/// The value of `unit_difference` is not below 0 only if the two units are different.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_moved(
    k: StatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    n: int,
    x: (bool, IndexedWordSum, int),
)
    requires
        units_known(k, b, params, said, n) && 0 <= x.2 < n && x.1.sum == (IndexSum {
            c: -1i64,
            d: 0,
            by: None,
        }) && x.1.words@ =~= moved_words(k, x.0),
    ensures
        line_fits(params, x.1, x.2),
        line_value(b, params, x.1, x.2) >= 0 ==> said.writes[x.2] != said.reads[x.2].from,
{
    assert(k.w.keeps == 1 && k.live < k.params) by {
        reveal(units_known);
        reveal(units_given);
    }
    lemma_units_words(k, b, params, said, n);
    lemma_moved_value(k, b, params, said, n, x);
}

/// **Each live batched request writes the unit that it reads**, in two halves as the plans state
/// it: the written one is not below the read one (`over`), and not above it.
pub fn still_law(k: &StatePlan, over: bool) -> (l: IndexedLaw)
    requires
        k.still && k.w.keeps == 1 && k.live < k.params,
    ensures
        state_law_of(*k, l),
{
    let line = unit_difference(k, over);
    let l = IndexedLaw {
        count: live_of_class(k.live),
        line: IndexedWordSum { sum: IndexSum { c: 0, d: 0, by: None }, words: line.words },
    };
    proof {
        reveal(state_law_of);
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, n: int| #[trigger]
            state_words_known(*k, b, params, said, n) implies law_holds(b, params, l) by {
            assert(bounds_given(*k, params, said, n)) by {
                reveal(state_words_known);
            }
            reveal(bounds_given);
            reveal(law_holds);
            assert(sum_value(l.count, params, 0) == n);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
                b,
                params,
                l.line,
                d,
            ) by {
                lemma_moved_value(*k, b, params, said, n, (over, l.line, d));
                assert(said.writes[d] == said.reads[d].from);
            }
        }
    }
    l
}

/// **No batched request writes a unit that another one reads and does not write itself**, in two
/// halves as the plans state it: for those that write a higher unit than they read, and for those
/// that write a lower one.
pub fn state_aparts(k: &StatePlan) -> (r: Vec<ApartLaw>)
    requires
        k.live < k.params && k.w.keeps == 1,
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] state_apart_of(*k, r@[i]),
{
    let mut laws: Vec<ApartLaw> = Vec::new();
    let (up, down) = (apart_law(k, true), apart_law(k, false));
    laws.push(up);
    laws.push(down);
    laws
}

/// One of the two halves of `state_aparts`.
fn apart_law(k: &StatePlan, over: bool) -> (a: ApartLaw)
    requires
        k.live < k.params && k.w.keeps == 1,
    ensures
        state_apart_of(*k, a),
{
    let counts = live_of_class(k.live);
    let a = ApartLaw {
        left_count: counts,
        left: alone(k, UnitWord::To),
        right_count: counts,
        guard: unit_difference(k, over),
        right: alone(k, UnitWord::From),
    };
    proof {
        reveal(state_apart_of);
        assert forall|b: Seq<u8>, params: Seq<i64>, said: SpecUnitWords, n: int| #[trigger]
            units_known(*k, b, params, said, n) implies apart_holds(b, params, a) by {
            reveal(apart_holds);
            assert(units_given(*k, params, said, n)) by {
                reveal(units_known);
            }
            reveal(units_given);
            assert forall|d: int| 0 <= d < n implies #[trigger] line_fits(params, a.left, d)
                && line_value(b, params, a.left, d) == said.writes[d] by {
                lemma_alone(*k, b, params, said, n, (UnitWord::To, a.left, d));
            }
            assert forall|x: int| 0 <= x < n implies #[trigger] line_fits(params, a.right, x)
                && line_fits(params, a.guard, x) && line_value(b, params, a.right, x)
                == said.reads[x].from && (line_value(b, params, a.guard, x) >= 0 ==> said.writes[x]
                != said.reads[x].from) by {
                lemma_alone(*k, b, params, said, n, (UnitWord::From, a.right, x));
                lemma_moved(*k, b, params, said, n, (over, a.guard, x));
            }
            assert forall|d: int, x: int|
                0 <= d < n && 0 <= x < n && line_value(b, params, a.guard, x)
                    >= 0 implies #[trigger] line_value(b, params, a.left, d)
                != #[trigger] line_value(b, params, a.right, x) by {
                assert(line_fits(params, a.left, d) && line_fits(params, a.right, x));
                assert(said.writes[d] != said.reads[x].from);
            }
        }
    }
    a
}

} // verus!
