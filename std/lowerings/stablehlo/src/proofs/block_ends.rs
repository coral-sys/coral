//! **Where the softmax over blocks begins and where it ends** (`begin` and `end` in
//! `emit/blocks.rs`), at one row, one head and one number: before anything is read a head's row has
//! its sink alone (`lemma_begins`), and what comes out at the end is the quotient of the two sums,
//! which is the operator's (`lemma_ends`). What is kept between the pieces is
//! [`super::block_rounds`]'s, and the arithmetic [`super::block_softmax`]'s.
//!
//! The end tells the rows that read a marked place apart: they get no number. A row of which
//! something is said has read none, so for it the choice is the sums as they are.
//!
//! At the end the groups' rows are laid one behind the other, and the heads of a row too: number
//! `e` of head `h` of row `b` of group `m` is number `h x width + e` of row `m x rows + b`.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::lemma_place_of, block_rounds::*, block_softmax::*, indices::lemma_two,
    rows::real_of, store::lemma_flat_four,
};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The begin
/// **What `begin` gives**: the sinks, `[heads]`, for each row, a sum of 1 and a row of 0.
pub(crate) open spec fn begun(w: RunStart, z: RoundSizes, sink: HloValue) -> SoFarAt {
    SoFarAt {
        top: broadcast(w, seq![2usize], sink, z.each()),
        whole: constant(w, Number::Int(1), z.each()),
        out: constant(w, Number::Int(0), z.wide()),
        sick: None,
    }
}

/// **Before anything is read a head's row has its sink alone.**
pub(crate) proof fn lemma_begins(
    w: RunStart,
    (z, sinks): (RoundSizes, HloValue),
    (at, e): (HeadAt, int),
    (score, sink): (spec_fn(Tensor) -> real, real),
)
    requires
        w.exact && (sinks.at)(at.c, seq![at.h]) == HloNum::Real(sink),
    ensures
        so_far_is(begun(w, z, sinks), at, e, Seq::empty(), (score, sink)),
{
    let i = seq![at.m, at.b, at.h];
    assert(Seq::new(1, |d: int| i[seq![2usize][d] as int]) =~= seq![at.h]);
    lemma_begin((score, number_of(e)), sink);
    reveal(number);
    reveal(so_far_is);
}

// ---------------------------------------------------------------- The end
/// The two values that are divided: the sums, and 0 in both for a row that read a marked place.
pub(crate) open spec fn halves_of(w: RunStart, z: RoundSizes, s: SoFarAt) -> (HloValue, HloValue) {
    let to = z.wide();
    let whole = broadcast(w, seq![0usize, 1, 2], s.whole, to);
    match s.sick {
        None => (s.out, whole),
        Some(sick) => {
            let sick = broadcast(
                w,
                seq![0usize, 1],
                sick,
                Ty { element: Element::Bool, shape: to.shape },
            );
            let zero = constant(w, Number::Int(0), to);
            (select(w, sick, zero, s.out, to), select(w, sick, zero, whole, to))
        },
    }
}

/// The type of the result: a row for each row of each group, its heads one behind the other.
pub(crate) open spec fn laid_flat(z: RoundSizes) -> Ty {
    Ty { element: z.element, shape: seq![(z.groups * z.rows) as u64, (z.heads * z.width) as u64] }
}

/// **What `end` gives.**
pub(crate) open spec fn ended(w: RunStart, z: RoundSizes, s: SoFarAt) -> HloValue {
    let (over, under) = halves_of(w, z, s);
    let made = binary(w, BinaryOperation::Divide, over, under, z.wide());
    let made = if z.element == Element::F32 {
        made
    } else {
        convert(w, made, Ty { element: z.element, shape: z.wide().shape })
    };
    reshape(w, made, laid_flat(z))
}

/// The exponential of a kept row's score.
pub(crate) open spec fn exponentials(score: spec_fn(Tensor) -> real) -> spec_fn(Tensor) -> real {
    |x: Tensor| exp(score(x))
}

/// The same times number `e` of the row.
pub(crate) open spec fn weighed(score: spec_fn(Tensor) -> real, e: int) -> spec_fn(Tensor) -> real {
    |x: Tensor| exp(score(x)) * number_of(e)(x)
}

/// **Number `e` of what a head's row gets that has read the places `ps`**: the mean of the kept
/// rows by the exponentials of their scores, the sink's one among those that it is a mean over.
pub(crate) open spec fn answer(
    ps: Seq<ShownPlaces>,
    (score, sink): (spec_fn(Tensor) -> real, real),
    e: int,
) -> real {
    over_all(ps, weighed(score, e)) / (over_all(ps, exponentials(score)) + exp(sink))
}

/// Where a number of a head lies when rows and heads are laid one behind the other.
proof fn lemma_laid_flat(z: RoundSizes, at: HeadAt, e: int)
    requires
        0 <= at.m < z.groups && 0 <= at.b < z.rows && 0 <= at.h < z.heads && 0 <= e < z.width,
        z.groups * z.rows <= u64::MAX && z.heads * z.width <= u64::MAX,
    ensures
        ({
            let (row, number) = (at.m * z.rows + at.b, at.h * z.width + e);
            &&& 0 <= row < z.groups * z.rows && 0 <= number < z.heads * z.width
            &&& unflat(z.wide().shape, flat(laid_flat(z).shape, seq![row, number])) == seq![
                at.m,
                at.b,
                at.h,
                e,
            ]
        }),
{
    let (m, b, h) = (at.m, at.b, at.h);
    let (rows, heads, width) = (z.rows as int, z.heads as int, z.width as int);
    let (row, number, i) = (m * rows + b, h * width + e, seq![m, b, h, e]);
    lemma_two(z.groups, z.rows, m, b);
    lemma_two(z.heads, z.width, h, e);
    lemma_two((z.groups * z.rows) as u64, (z.heads * z.width) as u64, row, number);
    lemma_flat_four(z.wide().shape, i);
    // ((row x heads) + h) x width + e, the one way and the other.
    lemma_mul_is_distributive_add_other_way(width, row * heads, h);
    lemma_mul_is_associative(row, heads, width);
    assert(inside(z.wide().shape, i)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < 4 implies 0 <= #[trigger] i[d] < z.wide().shape[d] by {
            assert(d == 0 || d == 1 || d == 2 || d == 3);
        }
    }
    lemma_place_of(z.wide().shape, i);
}

/// What is divided for a head's row that has read no marked place: its two sums.
proof fn lemma_halves(
    w: RunStart,
    (z, s): (RoundSizes, SoFarAt),
    (at, e): (HeadAt, int),
    ps: Seq<ShownPlaces>,
    by: (spec_fn(Tensor) -> real, real),
)
    requires
        w.exact && so_far_is(s, at, e, ps, by),
    ensures
        ({
            let i = seq![at.m, at.b, at.h, e];
            let (over, under) = halves_of(w, z, s);
            &&& (over.at)(at.c, i) == (s.out.at)(at.c, seq![at.m, at.b, at.h].push(e))
            &&& (under.at)(at.c, i) == (s.whole.at)(at.c, seq![at.m, at.b, at.h])
        }),
{
    let i = seq![at.m, at.b, at.h, e];
    let (three, two) = (seq![0usize, 1, 2], seq![0usize, 1]);
    assert(seq![at.m, at.b, at.h].push(e) =~= i);
    assert(Seq::new(three.len(), |d: int| i[three[d] as int]) =~= seq![at.m, at.b, at.h]);
    assert(Seq::new(two.len(), |d: int| i[two[d] as int]) =~= seq![at.m, at.b]);
    reveal(so_far_is);
    reveal(select);
}

/// **What comes out is the operator's quotient**, over the places that the row has read.
pub(crate) proof fn lemma_ends(
    w: RunStart,
    (z, s): (RoundSizes, SoFarAt),
    (at, e): (HeadAt, int),
    ps: Seq<ShownPlaces>,
    (score, sink): (spec_fn(Tensor) -> real, real),
)
    requires
        w.exact && float_format(z.element) && so_far_is(s, at, e, ps, (score, sink)),
        s.out.ty == z.wide(),
        0 <= at.m < z.groups && 0 <= at.b < z.rows && 0 <= at.h < z.heads && 0 <= e < z.width,
        z.groups * z.rows <= u64::MAX && z.heads * z.width <= u64::MAX,
    ensures
        (ended(w, z, s).at)(at.c, seq![at.m * z.rows + at.b, at.h * z.width + e]) == HloNum::Real(
            answer(ps, (score, sink), e),
        ),
{
    let i = seq![at.m, at.b, at.h, e];
    let (over, under) = halves_of(w, z, s);
    let value = number_of(e);
    lemma_laid_flat(z, at, e);
    lemma_halves(w, (z, s), (at, e), ps, (score, sink));
    let y = SoftmaxTally {
        top: real_of((s.top.at)(at.c, seq![at.m, at.b, at.h])),
        whole: real_of((s.whole.at)(at.c, seq![at.m, at.b, at.h])),
        out: real_of((s.out.at)(at.c, seq![at.m, at.b, at.h].push(e))),
    };
    assert(tallied(ps, (score, value), sink, y) && (over.at)(at.c, i) == HloNum::Real(y.out) && (
    under.at)(at.c, i) == HloNum::Real(y.whole)) by {
        reveal(so_far_is);
    }
    lemma_end(ps, (score, value), sink, y);
    assert(exponentials(score) =~= (|x: Tensor| exp(score(x))));
    assert(weighed(score, e) =~= (|x: Tensor| exp(score(x)) * value(x)));
    let made = binary(w, BinaryOperation::Divide, over, under, z.wide());
    assert((made.at)(at.c, i) == HloNum::Real(y.out / y.whole)) by {
        reveal(two);
        reveal(two_reals);
    }
    reveal(converted);
}

} // verus!
