//! **The three operations by which a token is drawn**: a random number at each token (`luck`), an
//! integer that stands in the order of a logit (`rank_key`), and the front of a ranking (`front`).
//! In the text each is many lines, which `builder::luck`, `builder::rank` and `builder::front`
//! write. Over the exact reals those lines alone say nothing: a random word is a product that runs
//! over its type, and a key is made of the bits of a number.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::num::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::RunStart;
use vstd::prelude::*;

verus! {

/// **A real number at each token, the run's own**, for the draw that is number `at`. Nothing else
/// is said of it: not that it is random, nor that two draws from one stream are alike.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn luck(w: RunStart, at: int, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| HloNum::Real((w.own.numbers)(at, c, i)))
}

/// What stands in the order of `x`, of format `from`, when it is made of the f32 bits of the same
/// number. Of anything else nothing is said, also where the bits are another number's.
#[verifier::opaque]
pub open spec fn ranked_by_bits(x: HloNum, from: Element, bits: HloNum) -> HloNum {
    match (x, bits) {
        (HloNum::Real(a), HloNum::Held(f, r)) => if f is F32 && a == r {
            HloNum::Ranked(from, a)
        } else {
            HloNum::Unknown
        },
        _ => HloNum::Unknown,
    }
}

/// An integer each that stands in the order of the numbers of `x`, made of `bits`, their bits in
/// f32. **No line of the text names `x`**: its type says how many of the bits the key is made of,
/// and its numbers that no others are lost. With 16 bits 1 and 1 + 2^-20 have one key; of these two
/// a bf16 has only the first.
///
/// The text loses nothing by it. Two modules with one text can differ in what is known, never in a
/// known value.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn rank_key(w: RunStart, x: HloValue, bits: HloValue, to: Ty) -> HloValue {
    made(w, to, |c: int, i: HloIndex| ranked_by_bits((x.at)(c, i), x.ty.element, (bits.at)(c, i)))
}

/// The key is an integer of `bits` bits, or stands in the order of numbers that have so many.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn is_key(bits: int, k: HloNum) -> bool {
    match k {
        HloNum::Int(n) => 0 <= n && ((bits == 16 && n < 0x1_0000) || (bits == 32 && n
            < 0x1_0000_0000)),
        HloNum::Ranked(f, _) => (f is Bf16 && bits == 16) || (f is F32 && bits == 32),
        _ => false,
    }
}

/// The sum of the measures of those of the first `n` places that are among them and come before
/// place `k` in the order of a sort by the keys.
#[verifier::opaque]
pub open spec fn sum_ahead(
    keys: Seq<HloNum>,
    among: Seq<HloNum>,
    measure: Seq<HloNum>,
    k: int,
    n: int,
) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        sum_ahead(keys, among, measure, k, n - 1) + if among[n - 1] == HloNum::Int(1) && ahead(
            keys,
            n - 1,
            k,
        ) {
            measure[n - 1]->Int_0
        } else {
            0
        }
    }
}

/// Two places that are among them and have one key have one measure. **Else the lines do not say
/// what `front` does**: keys 7 and 7, measures 1 and 5, a limit of 3. One stands before the second
/// place, and the lines count that place's own measure for it, 5.
#[verifier::opaque]
pub open spec fn one_measure_a_key(
    keys: Seq<HloNum>,
    among: Seq<HloNum>,
    measure: Seq<HloNum>,
) -> bool {
    forall|j: int, k: int|
        0 <= j < keys.len() && 0 <= k < keys.len() && among[j] == HloNum::Int(1) && among[k]
            == HloNum::Int(1) && #[trigger] compared_keys(Order::Eq, keys[j], keys[k])
            == HloNum::Int(1) ==> measure[j] == measure[k]
}

/// What a row has to be for a front of it to be known: at most 2^20 places; each key known, and any
/// two of them comparable; known of each whether it is among them, and then its measure too, which
/// is not below 0; one measure a key; and the measure of each that is among them, times the length
/// of the row, is a number of their type `e`. So all of them together are one too, and so is each
/// product that the lines make of a measure and a count, also where they do not use it. Of a place
/// that is not among them nothing is asked of the measure: the lines put 0 for it first.
#[verifier::opaque]
pub open spec fn has_front(
    bits: int,
    e: Element,
    keys: Seq<HloNum>,
    among: Seq<HloNum>,
    measure: Seq<HloNum>,
) -> bool {
    &&& keys.len() <= 0x10_0000 && comparable(keys) && one_measure_a_key(keys, among, measure)
    &&& forall|k: int| 0 <= k < keys.len() ==> is_key(bits, #[trigger] keys[k])
    &&& forall|k: int|
        0 <= k < keys.len() ==> match #[trigger] among[k] {
            HloNum::Int(b) => b == 0 || b == 1 && measure[k] is Int && measure[k]->Int_0 >= 0,
            _ => false,
        }
    &&& forall|k: int|
        0 <= k < keys.len() && among[k] == HloNum::Int(1) ==> (#[trigger] measure[k])->Int_0
            * keys.len() <= range(e).1
}

/// **Whether place `k` is among them and the measures before it come to less than `limit`.**
#[verifier::opaque]
pub open spec fn in_front_at(
    bits: int,
    e: Element,
    row: (Seq<HloNum>, Seq<HloNum>, Seq<HloNum>),
    limit: HloNum,
    k: int,
) -> HloNum {
    let (keys, among, measure) = row;
    match limit {
        HloNum::Int(most) => if has_front(bits, e, keys, among, measure) {
            truth(
                among[k] == HloNum::Int(1) && sum_ahead(keys, among, measure, k, keys.len() as int)
                    < most,
            )
        } else {
            HloNum::Unknown
        },
        _ => HloNum::Unknown,
    }
}

/// Element `i` of a front on chip `c`: its place in its row. **Where nothing is said of floats
/// nothing is said of a front**, not even of integer keys: its lines count with numbers in f32.
#[verifier::opaque]
pub open spec fn front_of(
    w: RunStart,
    bits: int,
    of: (HloValue, HloValue, HloValue, HloValue),
    (c, i): (int, HloIndex),
) -> HloNum {
    let (key, among, measure, limit) = of;
    if w.exact {
        in_front_at(
            bits,
            measure.ty.element,
            (line(key, c, i), line(among, c, i), line(measure, c, i)),
            (limit.at)(c, i.drop_last()),
            i.last(),
        )
    } else {
        HloNum::Unknown
    }
}

/// The places of each row that are `among` and before which `measure` comes to less than the row's
/// `limit`; `of` are the key, these three, in this order. The row is ranked by the key, of `bits`
/// bits, the largest first, and of equal ones the first.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn front(
    w: RunStart,
    bits: int,
    of: (HloValue, HloValue, HloValue, HloValue),
    to: Ty,
) -> HloValue {
    made(w, to, |c: int, i: HloIndex| front_of(w, bits, of, (c, i)))
}

} // verus!
