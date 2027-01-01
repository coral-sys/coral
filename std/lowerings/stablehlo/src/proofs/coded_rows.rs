//! **The bytes of a row that is kept in codes stand for its numbers** (`crate::emit::coded_rows`):
//! the byte of a code has the bits of that code's number, and the byte of a scale names its power
//! of two. It is said of a row whose numbers are all known reals. Of any other row nothing is said:
//! whoever reads such a row goes by the byte that lies there, as the contract does.
//!
//! **A code's byte is known by its number, not as an integer** (`HloNum::Held`): the text makes it
//! by a conversion to an 8-bit float and a cast of its bits. A scale's byte is counted, so it is an
//! integer: how often the scale can be halved down to `2^-126`, and one more. No bits of a float
//! are read for it, so it is right however a run reads them.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    greedy::lemma_row_folded,
    rounding::{
        parts::{lemma_twos, lemma_twos_grow},
        text::{is_all, is_moved, moved_number},
    },
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::field::pow2_real;
#[cfg(verus_keep_ghost)]
use coral_op_quant::scale::lemma_pow2_real_next;
use crate::meaning::HloMeaning;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the bytes say
/// The values of a packing, each with one line for each of the step's rows.
pub ghost struct PackedRows {
    /// The rounded numbers.
    pub codes: HloMeaning,
    /// The groups' scales.
    pub scales: HloMeaning,
    /// All numbers that a row was made of, before they are turned or rounded.
    pub row: HloMeaning,
    /// A byte a code.
    pub code_bytes: HloMeaning,
    /// A byte a scale.
    pub scale_bytes: HloMeaning,
}

/// The byte has the bits of this number in the 8-bit format.
pub(crate) open spec fn is_code_of(byte: HloNum, x: HloNum) -> bool {
    x matches HloNum::Real(r) ==> byte == HloNum::Held(Element::F8E4M3Fn, r)
}

/// The byte names this power of two, if it is one that a byte of 1 to 254 names.
pub(crate) open spec fn names_scale(byte: HloNum, x: HloNum) -> bool {
    forall|n: int|
        1 <= n <= 254 && x == HloNum::Real(#[trigger] pow2_real(n - 127)) ==> byte == HloNum::Int(n)
}

/// All numbers that row `i` is made of are known. Nothing is asked of its codes and its scales, of
/// which each byte speaks alone, nor of the numbers that the position turns.
pub(crate) open spec fn row_known(v: PackedRows, w: RunStart, c: int, i: int) -> bool {
    is_row((v.row)(w), c, i)
}

/// The bytes of row `i`.
pub(crate) open spec fn packed_at(v: PackedRows, w: RunStart, c: int, i: int) -> bool {
    &&& forall|e: int|
        0 <= e < (v.codes)(w).ty.shape[1] ==> is_code_of(
            #[trigger] cell((v.code_bytes)(w), c, i, e),
            cell((v.codes)(w), c, i, e),
        )
    &&& forall|g: int|
        0 <= g < (v.scales)(w).ty.shape[1] ==> names_scale(
            #[trigger] cell((v.scale_bytes)(w), c, i, g),
            cell((v.scales)(w), c, i, g),
        )
}

/// **What the packing says of its bytes**, for `rows` rows: in every run over the exact reals the
/// bytes of a row whose numbers are all known stand for its codes and its scales.
#[verifier::opaque]
pub(crate) open spec fn packs(v: PackedRows, rows: int) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= i < rows && row_known(v, w, c, i) ==> #[trigger] packed_at(v, w, c, i)
}

// ---------------------------------------------------------------- No row is taken for sick
/// Where all numbers of a row of `x` are known, `v` has 0 for it.
#[verifier::opaque]
pub(crate) open spec fn finds_none(v: HloMeaning, x: HloMeaning, rows: u64) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= i < rows && is_row(x(w), c, i) ==> #[trigger] (v(w).at)(c, seq![i])
            == HloNum::Int(0)
}

/// The largest of some zeros is 0.
proof fn lemma_largest_of_zeros(g: spec_fn(int) -> HloNum, n: int)
    requires
        1 <= n,
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == HloNum::Int(0),
    ensures
        folded(Fold::Maximum, Element::I32, g, n) == HloNum::Int(0),
    decreases n,
{
    assert(g(n - 1) == HloNum::Int(0));
    if n > 1 {
        lemma_largest_of_zeros(g, n - 1);
        reveal(two);
        reveal(two_integers);
    }
}

/// The bits of a known number are of no number that is none.
pub(crate) proof fn lemma_finds_none(
    x: HloMeaning,
    (own, none, ints): (HloMeaning, HloMeaning, HloMeaning),
    (from, bits): (Element, Element),
    (rows, n): (u64, u64),
)
    requires
        1 <= n && (from is Bf16 && bits is U16 || from is F32 && bits is U32),
        typed_as(x, Ty { element: from, shape: seq![rows, n] }),
        own == means::bits_as(x, Ty { element: bits, shape: seq![rows, n] }),
        none == means::is_none(own, Ty { element: Element::Bool, shape: seq![rows, n] }),
        ints == means::convert(none, Ty { element: Element::I32, shape: seq![rows, n] }),
    ensures
        finds_none(
            means::reduce(
                Fold::Maximum,
                seq![1usize],
                ints,
                Ty { element: Element::I32, shape: seq![rows] },
            ),
            x,
            rows,
        ),
{
    let to = Ty { element: Element::I32, shape: seq![rows] };
    reveal(finds_none);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= i < rows && is_row(x(w), c, i) implies #[trigger] (means::reduce(
        Fold::Maximum,
        seq![1usize],
        ints,
        to,
    )(w).at)(c, seq![i]) == HloNum::Int(0) by {
        reveal(typed_as);
        assert(x(w).ty == (Ty { element: from, shape: seq![rows, n] }));
        let g = |k: int| cell(ints(w), c, i, k);
        assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Int(0) by {
            reveal(is_row);
            assert(is_known(x(w).ty.element, cell(x(w), c, i, k)));
            reveal(rebitten);
            reveal(none_in);
            reveal(converted);
            assert(cell(own(w), c, i, k) == HloNum::Held(from, cell(x(w), c, i, k)->Real_0));
            assert(cell(none(w), c, i, k) == HloNum::Int(0));
        }
        lemma_row_folded(Fold::Maximum, ints, to, (rows, n), w, (c, i));
        lemma_largest_of_zeros(g, n as int);
    }
}

/// Where a row is found to be none nowhere, it is not sick.
#[verifier::opaque]
pub(crate) open spec fn is_well(sick: HloMeaning, v: PackedRows, rows: u64) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= i < rows && row_known(v, w, c, i) ==> #[trigger] (sick(w).at)(c, seq![i])
            == HloNum::Int(0)
}

/// It is found in the row that the bytes are made of.
pub(crate) proof fn lemma_is_well(any: HloMeaning, v: PackedRows, rows: u64)
    requires
        finds_none(any, v.row, rows),
    ensures
        is_well(
            means::compare(
                Order::Gt,
                any,
                means::constant(Number::Int(0), Ty { element: Element::I32, shape: seq![rows] }),
                Ty { element: Element::Bool, shape: seq![rows] },
            ),
            v,
            rows,
        ),
{
    reveal(is_well);
    reveal(finds_none);
    reveal(number);
    reveal(compared);
}

/// `out` has what `x` has wherever the row is not sick.
#[verifier::opaque]
pub(crate) open spec fn keeps_the_well(out: HloMeaning, x: HloMeaning, sick: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: int, e: int|
        w.exact && (sick(w).at)(c, seq![i]) == HloNum::Int(0) ==> #[trigger] cell(out(w), c, i, e)
            == cell(x(w), c, i, e)
}

/// The choice between a row and zeros, by one word a row.
pub(crate) proof fn lemma_keeps_the_well(
    x: HloMeaning,
    sick: HloMeaning,
    zeros: HloMeaning,
    (to, of): (Ty, Ty),
)
    requires
        of.element is Bool,
    ensures
        keeps_the_well(
            means::select(means::broadcast(seq![0usize], sick, of), zeros, x, to),
            x,
            sick,
        ),
{
    reveal(keeps_the_well);
    reveal(select);
    let on = means::broadcast(seq![0usize], sick, of);
    assert forall|w: RunStart, c: int, i: int, e: int|
        w.exact && (sick(w).at)(c, seq![i]) == HloNum::Int(0) implies #[trigger] cell(
        means::select(on, zeros, x, to)(w),
        c,
        i,
        e,
    ) == cell(x(w), c, i, e) by {
        let at = seq![i, e];
        assert(Seq::new(1, |d: int| at[seq![0usize][d] as int]) =~= seq![i]);
        assert((on(w).at)(c, at) == HloNum::Int(0));
    }
}

// ---------------------------------------------------------------- The codes
/// Each byte has the bits of its number.
#[verifier::opaque]
pub(crate) open spec fn are_codes_of(bytes: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: int, e: int|
        w.exact ==> is_code_of(#[trigger] cell(bytes(w), c, i, e), cell(x(w), c, i, e))
}

/// The conversion, and the cast of its bits.
pub(crate) proof fn lemma_codes(x: HloMeaning, shape: Seq<u64>)
    ensures
        are_codes_of(
            means::bits_as(
                means::convert(x, Ty { element: Element::F8E4M3Fn, shape }),
                Ty { element: Element::U8, shape },
            ),
            x,
        ),
{
    reveal(are_codes_of);
    reveal(converted);
    reveal(rebitten);
}

// ---------------------------------------------------------------- The scales
/// Each byte names its power of two.
#[verifier::opaque]
pub(crate) open spec fn are_names_of(bytes: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: int, g: int|
        w.exact ==> names_scale(#[trigger] cell(bytes(w), c, i, g), cell(x(w), c, i, g))
}

/// Of a scale `2^(n - 127)` so many halvings are counted as `count` says; `now` is what is left, a
/// power of two that can be halved `rest` times more at most before it is `2^-126`.
pub(crate) open spec fn is_halved(x: HloNum, (now, count): (HloNum, HloNum), rest: nat) -> bool {
    forall|n: int|
        1 <= n <= 254 && x == HloNum::Real(#[trigger] pow2_real(n - 127)) ==> {
            &&& count is Int && 0 <= n - 1 - count->Int_0 <= rest
            &&& now == HloNum::Real(pow2_real(n - 1 - count->Int_0 - 126))
        }
}

/// The same of each scale.
#[verifier::opaque]
pub(crate) open spec fn are_halved(
    x: HloMeaning,
    (now, count): (HloMeaning, HloMeaning),
    rest: nat,
) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact ==> is_halved(
            (x(w).at)(c, i),
            (#[trigger] (now(w).at)(c, i), (count(w).at)(c, i)),
            rest,
        )
}

/// Before the first halving.
pub(crate) proof fn lemma_halvings_begin(x: HloMeaning, now: HloMeaning, to: Ty)
    requires
        now == x || now == means::convert(x, Ty { element: Element::F32, shape: to.shape }),
        to.element is I32,
    ensures
        are_halved(x, (now, means::constant(Number::Int(0), to)), 253),
{
    reveal(are_halved);
    reveal(converted);
    reveal(number);
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact implies is_halved(
        (x(w).at)(c, i),
        (#[trigger] (now(w).at)(c, i), (means::constant(Number::Int(0), to)(w).at)(c, i)),
        253,
    ) by {
        assert((means::constant(Number::Int(0), to)(w).at)(c, i) == HloNum::Int(0));
        assert forall|n: int|
            1 <= n <= 254 && (x(w).at)(c, i) == HloNum::Real(
                #[trigger] pow2_real(n - 127),
            ) implies (now(w).at)(c, i) == HloNum::Real(pow2_real(n - 1 - 0 - 126)) by {
            assert(n - 1 - 0 - 126 == n - 127);
        }
    }
}

/// `2^a` is more than `2^b` just where `a` is more than `b`.
proof fn lemma_powers_in_order(a: int, b: int)
    ensures
        pow2_real(a) > pow2_real(b) <==> a > b,
{
    if a <= b {
        lemma_twos_grow(a, b);
    } else {
        lemma_twos_grow(b + 1, a);
        lemma_twos_grow(b, b);
        lemma_pow2_real_next(b);
        assert(pow2_real(b + 1) > pow2_real(b));
    }
}

/// One scale: halved `by` times at once where it can be halved more than `rest` times.
proof fn lemma_halved_once(
    x: HloNum,
    (now, count): (HloNum, HloNum),
    (next, sum): (HloNum, HloNum),
    (far, more): (HloNum, HloNum),
    (by, rest): (nat, nat),
)
    requires
        is_halved(x, (now, count), rest + by) && by <= rest + 1 && by <= 60 && rest <= 253,
        far == compared(Order::Gt, now, HloNum::Real(1real * pow2_real(rest - 126))),
        now is Real && far is Int ==> next == moved_number(now, far, -by),
        far matches HloNum::Int(f) ==> more == HloNum::Int(
            if f == 0 {
                0
            } else {
                by as int
            },
        ),
        sum == two(BinaryOperation::Add, Element::I32, count, more),
    ensures
        is_halved(x, (next, sum), rest),
{
    assert forall|n: int|
        1 <= n <= 254 && x == HloNum::Real(#[trigger] pow2_real(n - 127)) implies sum is Int && 0
        <= n - 1 - sum->Int_0 <= rest && next == HloNum::Real(
        pow2_real(n - 1 - sum->Int_0 - 126),
    ) by {
        let left = n - 1 - count->Int_0;
        lemma_powers_in_order(left - 126, rest - 126);
        assert(1real * pow2_real(rest - 126) == pow2_real(rest - 126));
        reveal(compared);
        reveal(two);
        reveal(two_integers);
        if left > rest {
            lemma_twos(left - 126, -by);
            assert(left - 126 + (-by) == n - 1 - (count->Int_0 + by) - 126);
        }
    }
}

/// The same of each scale, as the text has it.
pub(crate) proof fn lemma_halvings_step(
    x: HloMeaning,
    was: (HloMeaning, HloMeaning),
    next: HloMeaning,
    (bound, far): (HloMeaning, HloMeaning),
    to: Ty,
    (by, rest): (nat, nat),
)
    requires
        are_halved(x, was, rest + by) && by <= rest + 1 && by <= 60 && rest <= 253,
        is_all(bound, 1real * pow2_real(rest - 126)) && to.element is I32,
        far == means::compare(
            Order::Gt,
            was.0,
            bound,
            Ty { element: Element::Bool, shape: to.shape },
        ),
        is_moved(next, was.0, far, -by),
    ensures
        ({
            let more = means::select(
                far,
                means::constant(Number::Int(by as i64), to),
                means::constant(Number::Int(0), to),
                to,
            );
            are_halved(x, (next, means::binary(BinaryOperation::Add, was.1, more, to)), rest)
        }),
{
    let (some, none) = (
        means::constant(Number::Int(by as i64), to),
        means::constant(Number::Int(0), to),
    );
    let more = means::select(far, some, none, to);
    let sum = means::binary(BinaryOperation::Add, was.1, more, to);
    reveal(are_halved);
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact implies is_halved(
        (x(w).at)(c, i),
        (#[trigger] (next(w).at)(c, i), (sum(w).at)(c, i)),
        rest,
    ) by {
        let (now, count) = (((was.0)(w).at)(c, i), ((was.1)(w).at)(c, i));
        let (f, m) = ((far(w).at)(c, i), (more(w).at)(c, i));
        assert((bound(w).at)(c, i) == HloNum::Real(1real * pow2_real(rest - 126))) by {
            reveal(is_all);
        }
        assert(now is Real && f is Int ==> (next(w).at)(c, i) == moved_number(now, f, -by)) by {
            reveal(is_moved);
        }
        assert(f matches HloNum::Int(k) ==> m == HloNum::Int(
            if k == 0 {
                0
            } else {
                by as int
            },
        )) by {
            reveal(select);
            reveal(number);
        }
        lemma_halved_once(
            (x(w).at)(c, i),
            (now, count),
            ((next(w).at)(c, i), (sum(w).at)(c, i)),
            (f, m),
            (by, rest),
        );
    }
}

/// So one more than the count names the scale.
pub(crate) proof fn lemma_scales_named(x: HloMeaning, was: (HloMeaning, HloMeaning), to: Ty)
    requires
        are_halved(x, was, 0) && to.element is I32,
    ensures
        are_names_of(
            means::convert(
                means::binary(BinaryOperation::Add, was.1, means::constant(Number::Int(1), to), to),
                Ty { element: Element::U8, shape: to.shape },
            ),
            x,
        ),
{
    let one = means::constant(Number::Int(1), to);
    let sum = means::binary(BinaryOperation::Add, was.1, one, to);
    let out = means::convert(sum, Ty { element: Element::U8, shape: to.shape });
    reveal(are_names_of);
    assert forall|w: RunStart, c: int, i: int, g: int| w.exact implies names_scale(
        #[trigger] cell(out(w), c, i, g),
        cell(x(w), c, i, g),
    ) by {
        let at = seq![i, g];
        assert(is_halved((x(w).at)(c, at), (((was.0)(w).at)(c, at), ((was.1)(w).at)(c, at)), 0))
            by {
            reveal(are_halved);
        }
        assert forall|n: int|
            1 <= n <= 254 && cell(x(w), c, i, g) == HloNum::Real(
                #[trigger] pow2_real(n - 127),
            ) implies cell(out(w), c, i, g) == HloNum::Int(n) by {
            assert(((was.1)(w).at)(c, at) == HloNum::Int(n - 1));
            reveal(number);
            reveal(two);
            reveal(two_integers);
            reveal(converted);
            assert((sum(w).at)(c, at) == HloNum::Int(n));
        }
    }
}

// ---------------------------------------------------------------- Together
/// **The packing says that**, from what its parts say.
pub(crate) proof fn lemma_packs(
    v: PackedRows,
    (sick, codes, names): (HloMeaning, HloMeaning, HloMeaning),
    (rows, n, groups): (u64, u64, u64),
)
    requires
        is_well(sick, v, rows),
        keeps_the_well(codes, v.codes, sick) && are_codes_of(v.code_bytes, codes),
        keeps_the_well(v.scale_bytes, names, sick) && are_names_of(names, v.scales),
        forall|w: RunStart| (#[trigger] (v.scales)(w)).ty.shape == seq![rows, groups],
    ensures
        packs(v, rows as int),
{
    reveal(packs);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= i < rows && row_known(v, w, c, i) implies #[trigger] packed_at(
        v,
        w,
        c,
        i,
    ) by {
        assert((sick(w).at)(c, seq![i]) == HloNum::Int(0)) by {
            reveal(is_well);
        }
        reveal(keeps_the_well);
        assert forall|e: int| 0 <= e < (v.codes)(w).ty.shape[1] implies is_code_of(
            #[trigger] cell((v.code_bytes)(w), c, i, e),
            cell((v.codes)(w), c, i, e),
        ) by {
            reveal(are_codes_of);
            assert(cell(codes(w), c, i, e) == cell((v.codes)(w), c, i, e));
        }
        assert forall|g: int| 0 <= g < (v.scales)(w).ty.shape[1] implies names_scale(
            #[trigger] cell((v.scale_bytes)(w), c, i, g),
            cell((v.scales)(w), c, i, g),
        ) by {
            reveal(are_names_of);
            assert(cell((v.scale_bytes)(w), c, i, g) == cell(names(w), c, i, g));
            assert(names_scale(cell(names(w), c, i, g), cell((v.scales)(w), c, i, g)));
        }
    }
}

} // verus!
