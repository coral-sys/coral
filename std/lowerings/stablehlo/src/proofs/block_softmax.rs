//! **A softmax over many places, made piece after piece** (`emit/blocks.rs`): the arithmetic of it,
//! for one head of one row and one number of its result, over the real numbers. Nothing here knows
//! of a program, or of where a place stands.
//!
//! Behind some pieces stand three numbers ([`SoftmaxTally`]): `top`, and with the places read so
//! far
//! - `whole = exp(sink - top) + the sum of exp(score - top)`;
//! - `out = the sum of exp(score - top) times the place's number`.
//!
//! One more piece keeps that for any new `top` (`lemma_one_more`); the quotient of the two is the
//! operator's, whatever `top` is (`lemma_end`). So it is not asked that `top` is the largest score.
//!
//! What was read is told as a sum over places, for any function of a kept row (`over_all`). That
//! this is the operator's own sum is the readers' to show. The operator sums over all entries, each
//! with a truth that says whether it is taken; a text may gather those that are taken into fewer
//! places. The two sums are the same if the places have each taken entry, once
//! (`lemma_gathered`).
#[cfg(verus_keep_ghost)]
use coral_math::{index::*, sum::*, vector::*};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::*;
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is read
/// The places that a row is shown at once.
pub ghost struct ShownPlaces {
    /// How many.
    pub many: int,
    /// Whether the row reads the place.
    pub sees: spec_fn(int) -> bool,
    /// The kept row that stands there.
    pub key: spec_fn(int) -> Tensor,
}

impl ShownPlaces {
    /// The sum of `f` over those that the row reads.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn over(self, f: spec_fn(Tensor) -> real) -> real {
        sum_range(
            |k: int|
                if (self.sees)(k) {
                    f((self.key)(k))
                } else {
                    0real
                },
            0,
            self.many,
        )
    }
}

/// The same over all pieces.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn over_all(ps: Seq<ShownPlaces>, f: spec_fn(Tensor) -> real) -> real
    decreases ps.len(),
{
    if ps.len() == 0 {
        0real
    } else {
        over_all(ps.drop_last(), f) + ps.last().over(f)
    }
}

/// A sum of multiples is the multiple of the sum.
proof fn lemma_over_scale(
    p: ShownPlaces,
    f: spec_fn(Tensor) -> real,
    g: spec_fn(Tensor) -> real,
    c: real,
)
    requires
        forall|x: Tensor| #[trigger] g(x) == c * f(x),
    ensures
        p.over(g) == c * p.over(f),
{
    let term = |h: spec_fn(Tensor) -> real|
        |k: int|
            if (p.sees)(k) {
                h((p.key)(k))
            } else {
                0real
            };
    assert forall|k: int| 0 <= k < p.many implies #[trigger] term(g)(k) == c * term(f)(k) by {
        assert(c * 0real == 0real);
    }
    lemma_sum_range_scale(term(f), term(g), c, 0, p.many);
}

/// And over all pieces.
proof fn lemma_all_scale(
    ps: Seq<ShownPlaces>,
    f: spec_fn(Tensor) -> real,
    g: spec_fn(Tensor) -> real,
    c: real,
)
    requires
        forall|x: Tensor| #[trigger] g(x) == c * f(x),
    ensures
        over_all(ps, g) == c * over_all(ps, f),
    decreases ps.len(),
{
    if ps.len() == 0 {
        assert(c * 0real == 0real);
    } else {
        lemma_all_scale(ps.drop_last(), f, g, c);
        lemma_over_scale(ps.last(), f, g, c);
        lemma_real_distrib(c, over_all(ps.drop_last(), f), ps.last().over(f));
    }
}

/// A sum of what is nowhere below 0 is not below 0.
proof fn lemma_all_nonneg(ps: Seq<ShownPlaces>, f: spec_fn(Tensor) -> real)
    requires
        forall|x: Tensor| 0real <= #[trigger] f(x),
    ensures
        0real <= over_all(ps, f),
    decreases ps.len(),
{
    if ps.len() > 0 {
        let p = ps.last();
        lemma_all_nonneg(ps.drop_last(), f);
        lemma_sum_range_nonneg(
            |k: int|
                if (p.sees)(k) {
                    f((p.key)(k))
                } else {
                    0real
                },
            0,
            p.many,
        );
    }
}

/// One piece more is one sum more.
proof fn lemma_over_push(ps: Seq<ShownPlaces>, p: ShownPlaces, f: spec_fn(Tensor) -> real)
    ensures
        over_all(ps.push(p), f) == over_all(ps, f) + p.over(f),
{
    assert(ps.push(p).drop_last() =~= ps);
}

// ---------------------------------------------------------------- The three numbers
/// What stands behind some pieces.
pub ghost struct SoftmaxTally {
    /// What every score is taken less of.
    pub top: real,
    /// The sum of the exponentials, the sink's among them.
    pub whole: real,
    /// The same, times each place's number.
    pub out: real,
}

/// The exponential of a kept row's score, less `top`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn pulls(score: spec_fn(Tensor) -> real, top: real) -> spec_fn(Tensor) -> real {
    |x: Tensor| exp(score(x) - top)
}

/// The same times the row's number.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn pulled(
    score: spec_fn(Tensor) -> real,
    value: spec_fn(Tensor) -> real,
    top: real,
) -> spec_fn(Tensor) -> real {
    |x: Tensor| exp(score(x) - top) * value(x)
}

/// **The three numbers are those of the places `ps`.**
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn tallied(
    ps: Seq<ShownPlaces>,
    (score, value): (spec_fn(Tensor) -> real, spec_fn(Tensor) -> real),
    sink: real,
    y: SoftmaxTally,
) -> bool {
    &&& y.whole == exp(sink - y.top) + over_all(ps, pulls(score, y.top))
    &&& y.out == over_all(ps, pulled(score, value, y.top))
}

/// The three numbers behind one piece more, by a new `now`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn one_more(
    y: SoftmaxTally,
    p: ShownPlaces,
    (score, value): (spec_fn(Tensor) -> real, spec_fn(Tensor) -> real),
    now: real,
) -> SoftmaxTally {
    let less = exp(y.top - now);
    SoftmaxTally {
        top: now,
        whole: y.whole * less + p.over(pulls(score, now)),
        out: y.out * less + p.over(pulled(score, value, now)),
    }
}

/// The exponential of 0 is 1.
pub proof fn lemma_exp_zero()
    ensures
        exp(0real) == 1real,
{
    let one = exp(0real);
    axiom_exp_pos(0real);
    axiom_exp_adds(0real, 0real);
    // Over itself it is itself, and 1.
    lemma_quotient_multiple(one, one);
    lemma_quotient_multiple(1real, one);
    assert(1real * one == one);
}

/// Before anything is read: the sink alone.
pub proof fn lemma_begin(
    (score, value): (spec_fn(Tensor) -> real, spec_fn(Tensor) -> real),
    sink: real,
)
    ensures
        tallied(
            Seq::empty(),
            (score, value),
            sink,
            SoftmaxTally { top: sink, whole: 1real, out: 0real },
        ),
{
    lemma_exp_zero();
}

/// **One piece more keeps the three numbers**, whatever the new `now` is.
pub proof fn lemma_one_more(
    ps: Seq<ShownPlaces>,
    p: ShownPlaces,
    (score, value): (spec_fn(Tensor) -> real, spec_fn(Tensor) -> real),
    sink: real,
    y: SoftmaxTally,
    now: real,
)
    requires
        tallied(ps, (score, value), sink, y),
    ensures
        tallied(ps.push(p), (score, value), sink, one_more(y, p, (score, value), now)),
{
    let (top, less) = (y.top, exp(y.top - now));
    let (was, is) = (pulls(score, top), pulls(score, now));
    let (had, has) = (pulled(score, value, top), pulled(score, value, now));
    assert forall|x: Tensor| #[trigger] is(x) == less * was(x) by {
        lemma_moved(score(x), top, now);
    }
    assert forall|x: Tensor| #[trigger] has(x) == less * had(x) by {
        lemma_moved(score(x), top, now);
        let (a, v) = (was(x), value(x));
        lemma_real_mul_assoc(less, a, v);
    }
    lemma_all_scale(ps, was, is, less);
    lemma_all_scale(ps, had, has, less);
    lemma_moved(sink, top, now);
    lemma_real_distrib(less, exp(sink - top), over_all(ps, was));
    lemma_real_mul_comm(y.whole, less);
    lemma_real_mul_comm(y.out, less);
    lemma_over_push(ps, p, is);
    lemma_over_push(ps, p, has);
}

/// An exponential less `now` is the one less `top`, times one factor for all.
proof fn lemma_moved(s: real, top: real, now: real)
    ensures
        exp(s - now) == exp(top - now) * exp(s - top),
{
    axiom_exp_adds(top - now, s - top);
    assert((top - now) + (s - top) == s - now);
}

/// **The quotient is the operator's**: the sums without `top`, and the sink in the lower one, which
/// is above 0.
pub proof fn lemma_end(
    ps: Seq<ShownPlaces>,
    (score, value): (spec_fn(Tensor) -> real, spec_fn(Tensor) -> real),
    sink: real,
    y: SoftmaxTally,
)
    requires
        tallied(ps, (score, value), sink, y),
    ensures
        y.whole > 0real,
        over_all(ps, |x: Tensor| exp(score(x))) + exp(sink) > 0real,
        y.out / y.whole == over_all(ps, |x: Tensor| exp(score(x)) * value(x)) / (over_all(
            ps,
            |x: Tensor| exp(score(x)),
        ) + exp(sink)),
{
    let (pull, taken) = (|x: Tensor| exp(score(x)), |x: Tensor| exp(score(x)) * value(x));
    // The factor that both have too much.
    let c = exp(0real - y.top);
    axiom_exp_pos(0real - y.top);
    axiom_exp_pos(sink);
    assert forall|x: Tensor| #[trigger] pulls(score, y.top)(x) == c * pull(x) by {
        lemma_moved(score(x), 0real, y.top);
        assert(score(x) - 0real == score(x));
    }
    assert forall|x: Tensor| #[trigger] pulled(score, value, y.top)(x) == c * taken(x) by {
        lemma_moved(score(x), 0real, y.top);
        assert(score(x) - 0real == score(x));
        let (a, v) = (pull(x), value(x));
        lemma_real_mul_assoc(c, a, v);
    }
    lemma_moved(sink, 0real, y.top);
    assert(sink - 0real == sink);
    lemma_all_scale(ps, pull, pulls(score, y.top), c);
    lemma_all_scale(ps, taken, pulled(score, value, y.top), c);
    assert forall|x: Tensor| 0real <= #[trigger] pull(x) by {
        axiom_exp_pos(score(x));
    }
    lemma_all_nonneg(ps, pull);
    let (over, under) = (over_all(ps, taken), over_all(ps, pull) + exp(sink));
    lemma_real_distrib(c, over_all(ps, pull), exp(sink));
    assert(y.whole == c * under && y.out == c * over);
    lemma_quotient(c, over, under);
}

/// A factor above 0 falls out of a quotient.
proof fn lemma_quotient(c: real, over: real, under: real)
    requires
        c > 0real && under > 0real,
    ensures
        c * under > 0real,
        (c * over) / (c * under) == over / under,
{
    lemma_real_mul_pos(c, under);
    let q = over / under;
    lemma_quotient_times(over, under);
    lemma_real_mul_left_comm(q, c, under);
    assert(q * (c * under) == c * over);
    lemma_quotient_multiple(q, c * under);
}

// ---------------------------------------------------------------- Entries that a choice names
/// One of the first `many` numbers of the choice is `j`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn names(choice: spec_fn(int) -> int, many: int, j: int) -> bool {
    exists|c: int| 0 <= c < many && #[trigger] choice(c) == j
}

/// **All entries looked at, and those summed that the choice names, is the sum over the choice's
/// own numbers**, if it names no entry twice. A number that is none of an entry, as -1, counts
/// nothing on either side, and may stand there more than once.
pub proof fn lemma_named_once(
    choice: spec_fn(int) -> int,
    many: int,
    f: spec_fn(int) -> real,
    entries: int,
)
    requires
        0 <= many,
        forall|c: int, d: int|
            0 <= c < d < many && 0 <= choice(c) < entries ==> #[trigger] choice(c)
                != #[trigger] choice(d),
    ensures
        sum_range(
            |j: int|
                if names(choice, many, j) {
                    f(j)
                } else {
                    0real
                },
            0,
            entries,
        ) == sum_range(
            |c: int|
                if 0 <= choice(c) < entries {
                    f(choice(c))
                } else {
                    0real
                },
            0,
            many,
        ),
    decreases many,
{
    let of = |n: int|
        |j: int|
            if names(choice, n, j) {
                f(j)
            } else {
                0real
            };
    let by = |c: int|
        if 0 <= choice(c) < entries {
            f(choice(c))
        } else {
            0real
        };
    if many == 0 {
        lemma_sum_range_empty(by, 0, 0);
        assert forall|j: int| 0 <= j < entries implies #[trigger] of(0)(j) == 0real by {}
        lemma_sum_range_zero(of(0), 0, entries);
    } else {
        let (n, new) = (many - 1, choice(many - 1));
        lemma_named_once(choice, n, f, entries);
        lemma_sum_range_last(by, 0, many);
        let last = |j: int|
            if j == new {
                f(j)
            } else {
                0real
            };
        assert forall|j: int| 0 <= j < entries implies #[trigger] of(many)(j) == of(n)(j) + last(
            j,
        ) by {
            assert(choice(n) == new);
            if names(choice, many, j) && j != new {
                let c = choose|c: int| 0 <= c < many && #[trigger] choice(c) == j;
                assert(c < n);
            }
            if j == new && names(choice, n, j) {
                let c = choose|c: int| 0 <= c < n && #[trigger] choice(c) == j;
                assert(choice(c) != choice(n));
            }
            if names(choice, n, j) {
                let c = choose|c: int| 0 <= c < n && #[trigger] choice(c) == j;
                assert(0 <= c < many && choice(c) == j);
            }
        }
        lemma_sum_range_add(of(n), last, of(many), 0, entries);
        if 0 <= new < entries {
            lemma_sum_range_one(last, 0, entries, new);
        } else {
            lemma_sum_range_zero(last, 0, entries);
        }
    }
}

/// **The taken entries, gathered into `many` places, sum up to what all entries do by their
/// truths**: place `c` has entry `at(c)`, or no entry where that is below 0; the numbers rise as
/// far as there are any, and each taken entry has a place. That there are places enough is a part
/// of this, and not to be seen from the text.
pub proof fn lemma_gathered(
    at: spec_fn(int) -> int,
    many: int,
    taken: spec_fn(int) -> bool,
    f: spec_fn(int) -> real,
    entries: int,
)
    requires
        0 <= many,
        forall|c: int, d: int|
            0 <= c < d < many && 0 <= at(c) && 0 <= at(d) ==> #[trigger] at(c) < #[trigger] at(d),
        forall|c: int| 0 <= c < many && 0 <= #[trigger] at(c) ==> at(c) < entries && taken(at(c)),
        forall|j: int| 0 <= j < entries && #[trigger] taken(j) ==> names(at, many, j),
    ensures
        sum_range(
            |j: int|
                if taken(j) {
                    f(j)
                } else {
                    0real
                },
            0,
            entries,
        ) == sum_range(
            |c: int|
                if 0 <= at(c) {
                    f(at(c))
                } else {
                    0real
                },
            0,
            many,
        ),
{
    let (all, named) = (
        |j: int|
            if taken(j) {
                f(j)
            } else {
                0real
            },
        |j: int|
            if names(at, many, j) {
                f(j)
            } else {
                0real
            },
    );
    assert forall|j: int| 0 <= j < entries implies #[trigger] all(j) == named(j) by {
        if names(at, many, j) {
            let c = choose|c: int| 0 <= c < many && #[trigger] at(c) == j;
            assert(taken(at(c)));
        }
    }
    lemma_sum_range_ext(all, named, 0, entries);
    lemma_named_once(at, many, f, entries);
    let (placed, own) = (
        |c: int|
            if 0 <= at(c) < entries {
                f(at(c))
            } else {
                0real
            },
        |c: int|
            if 0 <= at(c) {
                f(at(c))
            } else {
                0real
            },
    );
    assert forall|c: int| 0 <= c < many implies #[trigger] placed(c) == own(c) by {}
    lemma_sum_range_ext(placed, own, 0, many);
}

} // verus!
