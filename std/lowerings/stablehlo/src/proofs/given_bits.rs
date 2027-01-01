//! **A number that the first chip gives to all** (`emit::bits_of_the_first_chip`): it goes over the
//! chips as its bits, in a sum with the others' zeros, and is read as the number again. So on every
//! chip it is the first one's to the bit, and no chip's own rounding is in it.
//!
//! Which bits a computed number has is not known (`HloNum::Held`). That they are the bits of this
//! number is, and a sum with zeros leaves that as it is.
//!
//! **The integer is as wide as the format whose bits it has**: a bf16's stand in 16 bits alone,
//! never in the lower half of 32. The sum does not ask it (`meaning::num::two`); it is asked where
//! such bits are made: by a cast between types of one size (the builder's `bits_as` refuses
//! another), and by the statements of the pinned kernels that store. An integer taken to another
//! type is not known any more (`converted`).
#[cfg(verus_keep_ghost)]
use crate::builder::{part_of, sliced_from};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Fold, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    feed::{given_to_all, lemma_only_of_the_first, of_first_chip, only_of_the_first},
    rows::typed_as,
    shared_rows::lemma_holds_own,
};
use vstd::prelude::*;

verus! {

/// **`y` has on each of `chips` chips the bits that the first has in `x`**, wherever these are
/// known to be a number's.
#[verifier::opaque]
pub open spec fn bits_given(y: HloMeaning, x: HloMeaning, chips: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips && (x(w).at)(0, i) is Held ==> (#[trigger] (y(w).at)(
            c,
            i,
        )) == (x(w).at)(0, i)
}

/// **`y` has on each of `chips` chips the number that the first has in `x`**, over the exact reals,
/// at each of its indices, wherever that is known.
#[verifier::opaque]
pub open spec fn numbers_given(y: HloMeaning, x: HloMeaning, chips: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && w.chips == chips && 0 <= c < chips && inside(x(w).ty.shape, i) && (x(w).at)(
            0,
            i,
        ) is Real ==> (#[trigger] (y(w).at)(c, i)) == (x(w).at)(0, i)
}

/// **`y` has on each of `chips` chips the numbers of experts that the first has in `x`**: integers
/// from 0 on, in both readings.
#[verifier::opaque]
pub open spec fn counts_given(y: HloMeaning, x: HloMeaning, chips: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips && inside(x(w).ty.shape, i) && ((x(w).at)(
            0,
            i,
        ) matches HloNum::Int(n) && 0 <= n <= i32::MAX) ==> (#[trigger] (y(w).at)(c, i)) == (x(
            w,
        ).at)(0, i)
}

/// **`y` has on each of `chips` chips what the first has in `x`**, an array of integers of type
/// `of`: each integer, and each number's bits.
#[verifier::opaque]
pub open spec fn all_given(y: HloMeaning, x: HloMeaning, of: Ty, chips: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        #![trigger (y(w).at)(c, i)]
        w.chips == chips && 0 <= c < chips && inside(of.shape, i) ==> match (x(w).at)(0, i) {
            HloNum::Int(n) => whole(of.element, n) == HloNum::Int(n) ==> (y(w).at)(c, i)
                == HloNum::Int(n),
            HloNum::Held(..) => (y(w).at)(c, i) == (x(w).at)(0, i),
            _ => true,
        }
}

/// A number's bits and zeros added up are those bits.
proof fn lemma_bits_alone(e: Element, g: spec_fn(int) -> HloNum, k: int)
    requires
        k >= 1 && !float_format(e),
        g(0) is Held,
        forall|p: int| 0 < p < k ==> #[trigger] g(p) == HloNum::Int(0),
    ensures
        folded(Fold::Add, e, g, k) == g(0),
    decreases k,
{
    if k > 1 {
        lemma_bits_alone(e, g, k - 1);
        reveal(two);
        assert(g(k - 1) == HloNum::Int(0));
    }
}

/// **The sum over the chips gives the first one's bits to all.**
pub(crate) proof fn lemma_bits_given(x: HloMeaning, to: Ty, chips: int)
    requires
        1 < chips <= i32::MAX,
        !float_format(to.element),
    ensures
        bits_given(means::all_reduce(chips, only_of_the_first(x, to, part_of(1)), to), x, chips),
{
    let given = only_of_the_first(x, to, part_of(1));
    let y = means::all_reduce(chips, given, to);
    reveal(bits_given);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips && (x(w).at)(0, i) is Held implies (#[trigger] (y(w).at)(
        c,
        i,
    )) == (x(w).at)(0, i) by {
        let g = |p: int| (given(w).at)(holder(w.chips as int, chips, c, p), i);
        assert forall|p: int| 0 <= p < chips implies #[trigger] g(p) == if p == 0 {
            (x(w).at)(0, i)
        } else {
            HloNum::Int(0)
        } by {
            lemma_holds_own(chips, c, p);
            lemma_only_of_the_first(x, to, w, p, i);
        }
        assert(g(0) == (x(w).at)(0, i));
        lemma_bits_alone(to.element, g, chips);
        reveal(all_reduce);
    }
}

/// On one chip the bits are its own.
pub(crate) proof fn lemma_one_chip_has_its_bits(x: HloMeaning)
    ensures
        bits_given(x, x, 1),
{
    reveal(bits_given);
}

/// The first chip's integers and bits, given to all, are such an array.
pub(crate) proof fn lemma_all_given(y: HloMeaning, x: HloMeaning, of: Ty, chips: int)
    requires
        typed_as(x, of),
        given_to_all(y, x, chips) && bits_given(y, x, chips),
    ensures
        all_given(y, x, of, chips),
{
    reveal(of_first_chip);
    reveal(all_given);
    reveal(bits_given);
    reveal(given_to_all);
    reveal(typed_as);
    assert forall|w: RunStart, c: int, i: HloIndex|
        #![trigger (y(w).at)(c, i)]
        w.chips == chips && 0 <= c < chips && inside(of.shape, i) implies match (x(w).at)(0, i) {
        HloNum::Int(n) => whole(of.element, n) == HloNum::Int(n) ==> (y(w).at)(c, i) == HloNum::Int(
            n,
        ),
        HloNum::Held(..) => (y(w).at)(c, i) == (x(w).at)(0, i),
        _ => true,
    } by {
        assert(x(w).ty == of);
        if let HloNum::Int(n) = (x(w).at)(0, i) {
            assert((of_first_chip(chips, x)(w).at)(c, i) == whole(of.element, n));
        }
    }
}

/// **Taken for their bits, given to all and read again, they are the first chip's numbers.**
pub(crate) proof fn lemma_numbers_given(x: HloMeaning, first: HloMeaning, of: (Ty, Ty), chips: int)
    requires
        typed_as(x, of.0) && typed_as(first, of.1) && of.0.shape == of.1.shape,
        float_format(of.0.element) && !float_format(of.1.element),
        all_given(first, means::bits_as(x, of.1), of.1, chips),
    ensures
        numbers_given(means::bits_as(first, of.0), x, chips),
{
    let own = means::bits_as(x, of.1);
    reveal(numbers_given);
    reveal(typed_as);
    reveal(rebitten);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.exact && w.chips == chips && 0 <= c < chips && inside(x(w).ty.shape, i) && (x(w).at)(
            0,
            i,
        ) is Real implies (#[trigger] (means::bits_as(first, of.0)(w).at)(c, i)) == (x(w).at)(
        0,
        i,
    ) by {
        assert(x(w).ty == of.0 && first(w).ty == of.1);
        assert((own(w).at)(0, i) == HloNum::Held(of.0.element, (x(w).at)(0, i)->Real_0));
        assert((first(w).at)(c, i) == (own(w).at)(0, i)) by {
            reveal(all_given);
        }
    }
}

/// So are the numbers of experts, i32 there and u32 on the way.
pub(crate) proof fn lemma_counts_given(x: HloMeaning, first: HloMeaning, of: (Ty, Ty), chips: int)
    requires
        typed_as(x, of.0) && typed_as(first, of.1) && of.0.shape == of.1.shape,
        of.0.element is I32 && of.1.element is U32,
        all_given(first, means::bits_as(x, of.1), of.1, chips),
    ensures
        counts_given(means::bits_as(first, of.0), x, chips),
{
    let own = means::bits_as(x, of.1);
    reveal(counts_given);
    reveal(typed_as);
    reveal(rebitten);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips && inside(x(w).ty.shape, i) && ((x(w).at)(
            0,
            i,
        ) matches HloNum::Int(n) && 0 <= n <= i32::MAX) implies (#[trigger] (means::bits_as(
        first,
        of.0,
    )(w).at)(c, i)) == (x(w).at)(0, i) by {
        let n = (x(w).at)(0, i)->Int_0;
        assert(x(w).ty == of.0 && first(w).ty == of.1);
        vstd::arithmetic::div_mod::lemma_small_mod(n as nat, 0x1_0000_0000);
        assert((own(w).at)(0, i) == HloNum::Int(n));
        assert((first(w).at)(c, i) == HloNum::Int(n)) by {
            reveal(all_given);
            assert(whole(Element::U32, n) == HloNum::Int(n));
        }
    }
}

/// Integers given to all as they are, without another form on the way.
pub(crate) proof fn lemma_integers_given(y: HloMeaning, x: HloMeaning, of: Ty, chips: int)
    requires
        typed_as(x, of) && of.element is I32,
        given_to_all(y, x, chips),
    ensures
        counts_given(y, x, chips),
{
    reveal(of_first_chip);
    reveal(counts_given);
    reveal(given_to_all);
    reveal(typed_as);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.chips == chips && 0 <= c < chips && inside(x(w).ty.shape, i) && ((x(w).at)(
            0,
            i,
        ) matches HloNum::Int(n) && 0 <= n <= i32::MAX) implies (#[trigger] (y(w).at)(c, i)) == (x(
        w,
    ).at)(0, i) by {
        assert(x(w).ty == of);
        assert((of_first_chip(chips, x)(w).at)(c, i) == (x(w).at)(0, i));
    }
}

// ---------------------------------------------------------------- Several in one sum
/// How many numbers stand before part `j` of parts of these lengths.
pub(crate) open spec fn ahead_of(lens: Seq<int>, j: int) -> int
    decreases j,
{
    if j <= 0 {
        0
    } else {
        ahead_of(lens, j - 1) + lens[j - 1]
    }
}

/// The lengths of the parts of a concatenation.
pub(crate) open spec fn lens_of(tys: Seq<Ty>, dim: int) -> Seq<int> {
    Seq::new(tys.len(), |k: int| tys[k].shape[dim] as int)
}

/// Counted without the first part.
proof fn lemma_ahead_first(lens: Seq<int>, j: int)
    requires
        1 <= j <= lens.len(),
    ensures
        ahead_of(lens, j) == lens[0] + ahead_of(lens.drop_first(), j - 1),
    decreases j,
{
    reveal_with_fuel(ahead_of, 2);
    if j > 1 {
        lemma_ahead_first(lens, j - 1);
        assert(lens.drop_first()[j - 2] == lens[j - 1]);
    }
}

/// It is not below 0.
proof fn lemma_ahead_counts(lens: Seq<int>, j: int)
    requires
        0 <= j <= lens.len(),
        forall|k: int| 0 <= k < lens.len() ==> 0 <= #[trigger] lens[k],
    ensures
        0 <= ahead_of(lens, j),
    decreases j,
{
    if j > 0 {
        lemma_ahead_counts(lens, j - 1);
    }
}

/// **Behind the parts before it part `j` stands as it is.**
proof fn lemma_piece(parts: Seq<HloValue>, tys: Seq<Ty>, dim: int, c: int, i: HloIndex, j: int)
    requires
        0 <= j < parts.len() && parts.len() == tys.len() && 0 <= dim < i.len(),
        forall|k: int| 0 <= k < parts.len() ==> (#[trigger] parts[k]).ty == tys[k],
        0 <= i[dim] < tys[j].shape[dim],
    ensures
        behind(parts, dim, c, i.update(dim, ahead_of(lens_of(tys, dim), j) + i[dim])) == (
        parts[j].at)(c, i),
    decreases parts.len(),
{
    let lens = lens_of(tys, dim);
    let at = i.update(dim, ahead_of(lens, j) + i[dim]);
    assert(parts[0].ty == tys[0]);
    if j == 0 {
        assert(at =~= i);
    } else {
        let (rest, others) = (parts.drop_first(), tys.drop_first());
        lemma_ahead_first(lens, j);
        assert(lens_of(others, dim) =~= lens.drop_first());
        lemma_ahead_counts(lens.drop_first(), j - 1);
        assert forall|k: int| 0 <= k < rest.len() implies (#[trigger] rest[k]).ty == others[k] by {
            assert(parts[k + 1].ty == tys[k + 1]);
        }
        lemma_piece(rest, others, dim, c, i, j - 1);
        assert(at.update(dim, at[dim] - lens[0]) =~= i.update(
            dim,
            ahead_of(lens.drop_first(), j - 1) + i[dim],
        ));
        assert(rest[j - 1] == parts[j]);
    }
}

/// **Cut out again, a part is the first chip's own part**, on every chip. `x` is the parts of a row
/// one behind the other, `y` that given to all, and `v` the piece of it where part `j` stands.
pub(crate) proof fn lemma_cut_given(
    xs: Seq<HloMeaning>,
    tys: Seq<Ty>,
    j: int,
    (x, y, v): (HloMeaning, HloMeaning, HloMeaning),
    to: Ty,
    from: u64,
    chips: int,
)
    requires
        0 <= j < xs.len() && xs.len() == tys.len(),
        forall|k: int| 0 <= k < xs.len() ==> typed_as(#[trigger] xs[k], tys[k]),
        to.shape.len() == tys[j].shape.len() && 2 <= to.shape.len(),
        tys[j].element == to.element && !float_format(to.element),
        x == means::concatenate(1, xs, to) && all_given(y, x, to, chips),
        from == ahead_of(lens_of(tys, 1), j),
        from + tys[j].shape[1] <= to.shape[1],
        forall|d: int|
            0 <= d < to.shape.len() && d != 1 ==> #[trigger] to.shape[d] == tys[j].shape[d],
        v == means::slice(sliced_from(to.shape.len(), 1, from), y, tys[j]),
    ensures
        all_given(v, xs[j], tys[j], chips),
{
    let own = tys[j];
    reveal(all_given);
    assert forall|w: RunStart, c: int, i: HloIndex|
        #![trigger (v(w).at)(c, i)]
        w.chips == chips && 0 <= c < chips && inside(own.shape, i) implies match (xs[j](w).at)(
        0,
        i,
    ) {
        HloNum::Int(n) => whole(own.element, n) == HloNum::Int(n) ==> (v(w).at)(c, i)
            == HloNum::Int(n),
        HloNum::Held(..) => (v(w).at)(c, i) == (xs[j](w).at)(0, i),
        _ => true,
    } by {
        let parts = means::all_in(xs, w);
        let at = i.update(1, from + i[1]);
        let zeros = sliced_from(to.shape.len(), 1, from);
        assert forall|k: int| 0 <= k < parts.len() implies (#[trigger] parts[k]).ty == tys[k] by {
            reveal(typed_as);
            assert(typed_as(xs[k], tys[k]));
        }
        assert(0 <= i[1] < own.shape[1] && i.len() == own.shape.len()) by {
            reveal(inside);
        }
        lemma_piece(parts, tys, 1, 0, i, j);
        assert((x(w).at)(0, at) == (xs[j](w).at)(0, i));
        assert(Seq::new(i.len(), |d: int| i[d] + zeros[d]) =~= at);
        assert(inside(to.shape, at)) by {
            reveal(inside);
            assert forall|d: int| 0 <= d < at.len() implies 0 <= #[trigger] at[d] < to.shape[d] by {
                assert(0 <= i[d] < own.shape[d]);
            }
        }
        assert((v(w).at)(c, i) == (y(w).at)(c, at));
    }
}

} // verus!
