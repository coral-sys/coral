//! **The score of one entry for one row** (`lemma_scored_at`): what the text of
//! [`crate::emit::search`] makes of a row's queries, its heads' weights and the entries that lie
//! beside it is the operator's `worth`: over the heads, the sum of the product of query and entry,
//! or 0 where that is negative, times the head's weight.
//!
//! It is of numbers that stand where they stand. Which entry of a text lies at a place, and who may
//! read it, is not said here.
#[cfg(verus_keep_ghost)]
use super::{block_places::*, indices::lemma_folded_sum, last_rows::*, rows::real_of};
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_row, row},
    linalg::xdot,
    sum::{lemma_sum_range_ext, sum_range},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    choice::entry_row,
    choice_by_scores::{head_worth, worth},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The values on the way
/// The sizes of one piece of rows.
pub ghost struct ScoreSizes {
    /// Rows.
    pub rows: u64,
    /// Heads.
    pub heads: u64,
    /// Numbers of a head's query, and of an entry.
    pub width: u64,
    /// Entries beside each row.
    pub places: u64,
}

impl ScoreSizes {
    /// `[rows, heads, places]`.
    pub(crate) open spec fn by_head(self) -> Ty {
        Ty { element: Element::F32, shape: seq![self.rows, self.heads, self.places] }
    }

    /// `[rows, places]`.
    // verus-lint: allow(no-new-open-spec): the type of the scores, which a public promise names
    pub open(crate) spec fn all(self) -> Ty {
        Ty { element: Element::F32, shape: seq![self.rows, self.places] }
    }
}

/// Each head's product with each entry, `[rows, heads, places]`.
pub(crate) open spec fn found_by_heads(
    z: ScoreSizes,
    (query, own): (HloMeaning, HloMeaning),
) -> HloMeaning {
    means::dot((seq![0usize], seq![0usize]), (seq![2usize], seq![2usize]), query, own, z.by_head())
}

/// The same, not below 0, times the head's weight.
pub(crate) open spec fn weighed_by_heads(
    z: ScoreSizes,
    (query, weights, own): (HloMeaning, HloMeaning, HloMeaning),
) -> HloMeaning {
    let t = z.by_head();
    means::binary(
        BinaryOperation::Multiply,
        means::binary(
            BinaryOperation::Maximum,
            found_by_heads(z, (query, own)),
            means::constant(Number::Int(0), t),
            t,
        ),
        means::broadcast(seq![0usize, 1usize], weights, t),
        t,
    )
}

/// The scores, `[rows, places]`.
pub(crate) open spec fn rows_scored(
    z: ScoreSizes,
    given: (HloMeaning, HloMeaning, HloMeaning),
) -> HloMeaning {
    means::reduce(Fold::Add, seq![1usize], weighed_by_heads(z, given), z.all())
}

// ---------------------------------------------------------------- One place
/// The numbers along the last of three dimensions.
pub(crate) open spec fn line_at(
    x: HloMeaning,
    w: RunStart,
    c: int,
    (t, j): (int, int),
    n: u64,
) -> Tensor {
    Seq::new(n as nat, |e: int| real_of(number_at(x(w), c, (t, j), e)))
}

/// They are numbers.
pub(crate) open spec fn line_known(
    x: HloMeaning,
    w: RunStart,
    c: int,
    (t, j): (int, int),
    n: u64,
) -> bool {
    forall|e: int| 0 <= e < n ==> (#[trigger] number_at(x(w), c, (t, j), e)) is Real
}

/// What one head adds.
pub(crate) open spec fn head_adds(q: Tensor, entry: Tensor, weight: real) -> real {
    let found = xdot(q, entry);
    (if found >= 0real {
        found
    } else {
        0real
    }) * weight
}

/// The product of a head's query with the entry at place `j`.
proof fn lemma_found_at(
    z: ScoreSizes,
    (query, own): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (t, h, j): (int, int, int),
)
    requires
        w.exact && query(w).ty.shape == seq![z.rows, z.heads, z.width],
        own(w).ty.shape == seq![z.rows, z.places, z.width],
        line_known(query, w, c, (t, h), z.width) && line_known(own, w, c, (t, j), z.width),
    ensures
        (found_by_heads(z, (query, own))(w).at)(c, seq![t, h, j]) == HloNum::Real(
            xdot(line_at(query, w, c, (t, h), z.width), line_at(own, w, c, (t, j), z.width)),
        ),
{
    let (x, y, to, i) = (query(w), own(w), z.by_head(), seq![t, h, j]);
    let (d, n) = (seq![0usize] + seq![2usize], z.width);
    let sizes = lengths(x.ty.shape, seq![2usize]);
    assert(d =~= seq![0usize, 2] && sizes =~= seq![n]);
    lemma_of_the_keys(t, h, 0);
    assert(left_of(3, d) == seq![1int]) by {
        reveal_with_fuel(left_of, 4);
        assert(d[0] == 0usize && d[1] == 2usize);
        assert(d.contains(0usize) && d.contains(2usize) && !d.contains(1usize));
        assert(left_of(3, d) =~= seq![1int]);
    }
    lemma_volume_of_one(n);
    assert(i.take(1) =~= seq![t] && i.subrange(1, 2) =~= seq![h] && i.skip(2) =~= seq![j]);
    let (q, e) = (line_at(query, w, c, (t, h), n), line_at(own, w, c, (t, j), n));
    let g = |k: int|
        two(
            BinaryOperation::Multiply,
            to.element,
            (x.at)(c, woven(3, d, i.take(1) + unflat(sizes, k), i.subrange(1, 2))),
            (y.at)(c, woven(3, d, i.take(1) + unflat(sizes, k), i.skip(2))),
        );
    let f = |k: int| q[k] * e[k];
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Real(f(k)) by {
        lemma_one_length(n, k);
        assert(seq![t] + seq![k] =~= seq![t, k]);
        lemma_of_the_keys(t, h, k);
        lemma_of_the_keys(t, j, k);
        assert(number_at(x, c, (t, h), k) is Real && number_at(y, c, (t, j), k) is Real);
        reveal(two);
        reveal(two_reals);
    }
    lemma_folded_sum(to.element, g, f, n as int);
    assert(xdot(q, e) == sum_range(f, 0, n as int)) by {
        reveal(xdot);
    }
    reveal(dot);
}

/// **The score at a place** is the sum of what the heads add.
pub(crate) proof fn lemma_scored_at(
    z: ScoreSizes,
    (query, weights, own): (HloMeaning, HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (t, j): (int, int),
)
    requires
        w.exact && query(w).ty.shape == seq![z.rows, z.heads, z.width],
        own(w).ty.shape == seq![z.rows, z.places, z.width],
        forall|h: int| 0 <= h < z.heads ==> #[trigger] line_known(query, w, c, (t, h), z.width),
        forall|h: int| 0 <= h < z.heads ==> (#[trigger] told_at(weights(w), c, (t, h))) is Real,
        line_known(own, w, c, (t, j), z.width),
    ensures
        (rows_scored(z, (query, weights, own))(w).at)(c, seq![t, j]) == HloNum::Real(
            sum_range(
                |h: int|
                    head_adds(
                        line_at(query, w, c, (t, h), z.width),
                        line_at(own, w, c, (t, j), z.width),
                        real_of(told_at(weights(w), c, (t, h))),
                    ),
                0,
                z.heads as int,
            ),
        ),
{
    let (given, b) = ((query, weights, own), z.by_head());
    let v = weighed_by_heads(z, given)(w);
    let f = |h: int|
        head_adds(
            line_at(query, w, c, (t, h), z.width),
            line_at(own, w, c, (t, j), z.width),
            real_of(told_at(weights(w), c, (t, h))),
        );
    let g = |h: int| (v.at)(c, seq![t, h, j]);
    assert forall|h: int| 0 <= h < z.heads implies #[trigger] g(h) == HloNum::Real(f(h)) by {
        let i = seq![t, h, j];
        assert(line_known(query, w, c, (t, h), z.width));
        lemma_found_at(z, (query, own), (w, c), (t, h, j));
        assert((means::constant(Number::Int(0), b)(w).at)(c, i) == HloNum::Real(0real)) by {
            reveal(number);
        }
        let wide = means::broadcast(seq![0usize, 1usize], weights, b);
        assert((wide(w).at)(c, i) == told_at(weights(w), c, (t, h))) by {
            assert(Seq::new(2, |d: int| i[seq![0usize, 1usize][d] as int]) =~= seq![t, h]);
        }
        reveal(two);
        reveal(two_reals);
    }
    lemma_fold_middle(Fold::Add, (w, c), v, z.all(), (t, j));
    lemma_folded_sum(Element::F32, g, f, z.heads as int);
}

/// **That sum is the operator's `worth`**, where the row's queries, weights and the entry are the
/// operator's inputs: the queries one head behind the other, the entry as code times scale.
pub(crate) proof fn lemma_is_worth(
    words: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    e: int,
    (queries, entry): (spec_fn(int) -> Tensor, Tensor),
)
    requires
        words.len() == 8 && ins.len() == 4 && ins[0].len() == 1 && ins[1].len() == 1,
        ins[0][0].len() == words[0] * words[1] && entry == entry_row(
            ins[2][e],
            ins[3][e],
            words[3],
        ),
        forall|h: int, x: int|
            0 <= h < words[0] && 0 <= x < words[1] ==> #[trigger] queries(h)[x] == ins[0][0][h
                * words[1] + x],
        forall|h: int| 0 <= h < words[0] ==> (#[trigger] queries(h)).len() == words[1],
    ensures
        sum_range(|h: int| head_adds(queries(h), entry, ins[1][0][h]), 0, words[0] as int) == worth(
            words,
            ins,
            e,
        ),
{
    let f = |h: int| head_adds(queries(h), entry, ins[1][0][h]);
    let g = |h: int| head_worth(words[1], ins, entry_row(ins[2][e], ins[3][e], words[3]), h);
    assert forall|h: int| 0 <= h < words[0] implies #[trigger] f(h) == g(h) by {
        lemma_row(ins[0][0], words[0], words[1], h as nat);
        assert(queries(h) =~= row(ins[0][0], words[1], h as nat));
    }
    lemma_sum_range_ext(f, g, 0, words[0] as int);
}

} // verus!
