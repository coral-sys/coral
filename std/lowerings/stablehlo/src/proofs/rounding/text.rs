//! **What the steps of the text make of a number**, over the exact reals: a constant that is a
//! power of two, a number that is moved by one where a comparison says so, the two loops that go
//! down by the fixed powers, and the nearest half.
//!
//! Everything here is said place by place, so of values of any shape.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::rounding::{parts::*, quarters::*, reals::*, scales::*};
#[cfg(verus_keep_ghost)]
use coral_math::{field::pow2_real, vector::lemma_quotient_multiple};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The fixed powers
/// Power `k` of the eight: how many doublings it is.
pub(crate) open spec fn doubled_by(k: int) -> int {
    if k <= 1 {
        60
    } else if k == 2 {
        32
    } else if k == 3 {
        16
    } else if k == 4 {
        8
    } else if k == 5 {
        4
    } else if k == 6 {
        2
    } else {
        1
    }
}

/// How many doublings the powers from `k` on have together. From the fifth on they are the 15 of
/// a number over its group's scale.
pub(crate) open spec fn behind(k: int) -> nat {
    if k <= 0 {
        183
    } else if k == 1 {
        123
    } else if k == 2 {
        63
    } else if k == 3 {
        31
    } else if k == 4 {
        15
    } else if k == 5 {
        7
    } else if k == 6 {
        3
    } else if k == 7 {
        1
    } else {
        0
    }
}

// ---------------------------------------------------------------- One number everywhere
/// The number that a constant of a float type is.
pub(crate) open spec fn told(n: Number) -> Option<real> {
    match n {
        Number::Int(k) => Some(k as real),
        Number::Ratio(over, under) => if under != 0 {
            Some(over as real / under as real)
        } else {
            None
        },
        _ => None,
    }
}

/// The value is `r` everywhere.
#[verifier::opaque]
pub(crate) open spec fn is_all(m: HloMeaning, r: real) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact ==> #[trigger] (m(w).at)(c, i) == HloNum::Real(r)
}

pub(crate) proof fn lemma_told(n: Number, to: Ty, r: real)
    requires
        float_format(to.element) && told(n) == Some(r),
    ensures
        is_all(means::constant(n, to), r),
{
    reveal(is_all);
    reveal(number);
}

/// So many quarters.
pub(crate) proof fn lemma_quarters_told(k: i64, to: Ty)
    requires
        float_format(to.element) && 0 <= k <= 4,
    ensures
        is_all(means::constant(Number::Ratio(k, 4), to), k as real * 0.25real),
{
    let r = k as real * 0.25real;
    lemma_quotient_multiple(r, 4real);
    assert(r * 4real == k as real);
    assert(4u64 as real == 4real);
    lemma_told(Number::Ratio(k, 4), to, r);
}

/// Two numbers multiplied.
pub(crate) proof fn lemma_all_times(x: HloMeaning, y: HloMeaning, to: Ty, a: real, b: real)
    requires
        is_all(x, a) && is_all(y, b),
    ensures
        is_all(means::binary(BinaryOperation::Multiply, x, y, to), a * b),
{
    reveal(is_all);
    reveal(two);
    reveal(two_reals);
    let out = means::binary(BinaryOperation::Multiply, x, y, to);
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact implies #[trigger] (out(w).at)(c, i)
        == HloNum::Real(a * b) by {
        assert((x(w).at)(c, i) == HloNum::Real(a) && (y(w).at)(c, i) == HloNum::Real(b));
    }
}

// ---------------------------------------------------------------- Moved where it is said
/// `x` times `2^e` where `on` is true, else `x`.
pub(crate) open spec fn moved_number(x: HloNum, on: HloNum, e: int) -> HloNum {
    match (x, on) {
        (HloNum::Real(a), HloNum::Int(b)) => HloNum::Real(
            if b == 0 {
                a
            } else {
                a * pow2_real(e)
            },
        ),
        _ => HloNum::Unknown,
    }
}

/// `out` is `x`, moved by `2^e` where `on` is true.
#[verifier::opaque]
pub(crate) open spec fn is_moved(out: HloMeaning, x: HloMeaning, on: HloMeaning, e: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && (x(w).at)(c, i) is Real && (on(w).at)(c, i) is Int ==> #[trigger] (out(w).at)(
            c,
            i,
        ) == moved_number((x(w).at)(c, i), (on(w).at)(c, i), e)
}

/// The two steps that move it.
pub(crate) proof fn lemma_moved(
    x: HloMeaning,
    on: HloMeaning,
    (there, one): (HloMeaning, HloMeaning),
    to: Ty,
    e: int,
)
    requires
        is_all(there, 1real * pow2_real(e)) && is_all(one, 1real * pow2_real(0)),
    ensures
        is_moved(
            means::binary(BinaryOperation::Multiply, x, means::select(on, there, one, to), to),
            x,
            on,
            e,
        ),
{
    let by = means::select(on, there, one, to);
    let out = means::binary(BinaryOperation::Multiply, x, by, to);
    reveal(is_moved);
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(0) == 1real);
    assert(1real * pow2_real(e) == pow2_real(e));
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.exact && (x(w).at)(c, i) is Real && (on(w).at)(c, i) is Int implies #[trigger] (out(
        w,
    ).at)(c, i) == moved_number((x(w).at)(c, i), (on(w).at)(c, i), e) by {
        reveal(is_all);
        reveal(select);
        reveal(two);
        reveal(two_reals);
        assert((there(w).at)(c, i) == HloNum::Real(1real * pow2_real(e)));
        assert((one(w).at)(c, i) == HloNum::Real(1real * pow2_real(0)));
        let a = (x(w).at)(c, i)->Real_0;
        assert(a * 1real == a);
        lemma_same_factor(1real * pow2_real(e), pow2_real(e), a);
        lemma_same_factor(1real * pow2_real(0), 1real, a);
    }
}

// ---------------------------------------------------------------- The scales' loop
/// No float has a number of this size.
pub(crate) open spec fn past_floats() -> real {
    340282366920938463463374607431768211456real
}

/// For a group whose largest size is `most`: after `d` doublings what is left of it is `size`, its
/// scale is `2^(d - least)` and one over the scale is `2^(least - d)`.
pub(crate) open spec fn scaled_by(
    most: real,
    (size, scale, under): (HloNum, HloNum, HloNum),
    least: nat,
    rest: nat,
    d: nat,
) -> bool {
    &&& size is Real && on_the_way(most, (least_top(least), false), rest, (size->Real_0, d))
    &&& scale == HloNum::Real(pow2_real(d - least)) && under == HloNum::Real(pow2_real(least - d))
}

/// Some doublings, for every number below `2^128`.
#[verifier::opaque]
pub(crate) open spec fn is_scaled(
    most: HloNum,
    now: (HloNum, HloNum, HloNum),
    least: nat,
    rest: nat,
) -> bool {
    most is Real && 0real <= most->Real_0 < past_floats() ==> exists|d: nat| #[trigger]
        scaled_by(most->Real_0, now, least, rest, d)
}

/// The three values of all groups.
#[verifier::opaque]
pub(crate) open spec fn are_scaled(
    most: HloMeaning,
    (size, scale, under): (HloMeaning, HloMeaning, HloMeaning),
    least: nat,
    rest: nat,
) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact ==> is_scaled(
            #[trigger] (most(w).at)(c, i),
            ((size(w).at)(c, i), (scale(w).at)(c, i), (under(w).at)(c, i)),
            least,
            rest,
        )
}

/// Before the first power.
pub(crate) proof fn lemma_scales_begin(
    most: HloMeaning,
    (scale, under): (HloMeaning, HloMeaning),
    least: nat,
)
    requires
        least <= 57,
        is_all(scale, 1real * pow2_real(-least)) && is_all(under, 1real * pow2_real(least as int)),
    ensures
        are_scaled(most, (most, scale, under), least, behind(0)),
{
    reveal(are_scaled);
    reveal(is_scaled);
    reveal(is_all);
    assert(1real * pow2_real(-least) == pow2_real(-least));
    assert(1real * pow2_real(least as int) == pow2_real(least as int));
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact implies is_scaled(
        #[trigger] (most(w).at)(c, i),
        ((most(w).at)(c, i), (scale(w).at)(c, i), (under(w).at)(c, i)),
        least,
        behind(0),
    ) by {
        if let HloNum::Real(a) = (most(w).at)(c, i) {
            if 0real <= a < past_floats() {
                lemma_doublings_are_enough(a, least);
                let now = ((most(w).at)(c, i), (scale(w).at)(c, i), (under(w).at)(c, i));
                assert(scaled_by(a, now, least, behind(0), 0));
            }
        }
    }
}

/// One power, for one group.
proof fn lemma_one_scale(
    most: HloNum,
    (size, scale, under): (HloNum, HloNum, HloNum),
    least: nat,
    (p, rest): (nat, nat),
)
    requires
        is_scaled(most, (size, scale, under), least, p + rest) && p <= rest + 1,
    ensures
        ({
            let far = compared(Order::Gt, size, HloNum::Real(448real * pow2_real(rest - least)));
            is_scaled(
                most,
                (
                    moved_number(size, far, -p),
                    moved_number(scale, far, p as int),
                    moved_number(under, far, -p),
                ),
                least,
                rest,
            )
        }),
        most is Real && 0real <= most->Real_0 < past_floats() ==> size is Real && scale is Real
            && under is Real,
{
    reveal(is_scaled);
    reveal(compared);
    if let HloNum::Real(a) = most {
        if 0real <= a < past_floats() {
            let now = (size, scale, under);
            let d = choose|d: nat| #[trigger] scaled_by(a, now, least, p + rest, d);
            let y = size->Real_0;
            let (bound, r) = (least_top(least), rest as int);
            lemma_one_part(a, (bound, false), (p, rest), (y, d));
            lemma_twos(-least, r);
            lemma_comes_in_front(
                bound,
                pow2_real(-least),
                448real,
                pow2_real(r),
                pow2_real(r - least),
            );
            lemma_twos(d - least, p as int);
            lemma_twos(least - d, -p);
            let far = compared(Order::Gt, size, HloNum::Real(448real * pow2_real(rest - least)));
            let next = (
                moved_number(size, far, -p),
                moved_number(scale, far, p as int),
                moved_number(under, far, -p),
            );
            if y > bound * pow2_real(r) {
                assert(scaled_by(a, next, least, rest, d + p));
            } else {
                assert(scaled_by(a, next, least, rest, d));
            }
        }
    }
}

/// **One power, for all groups.**
pub(crate) proof fn lemma_scales_step(
    most: HloMeaning,
    was: (HloMeaning, HloMeaning, HloMeaning),
    now: (HloMeaning, HloMeaning, HloMeaning),
    (bound, to): (HloMeaning, Ty),
    least: nat,
    (p, rest): (nat, nat),
)
    requires
        are_scaled(most, was, least, p + rest) && p <= rest + 1,
        is_all(bound, 448real * pow2_real(rest - least)),
        is_moved(now.0, was.0, means::compare(Order::Gt, was.0, bound, to), -p),
        is_moved(now.1, was.1, means::compare(Order::Gt, was.0, bound, to), p as int),
        is_moved(now.2, was.2, means::compare(Order::Gt, was.0, bound, to), -p),
    ensures
        are_scaled(most, now, least, rest),
{
    let far = means::compare(Order::Gt, was.0, bound, to);
    reveal(are_scaled);
    reveal(is_moved);
    reveal(is_all);
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact implies is_scaled(
        #[trigger] (most(w).at)(c, i),
        ((now.0(w).at)(c, i), (now.1(w).at)(c, i), (now.2(w).at)(c, i)),
        least,
        rest,
    ) by {
        let m = (most(w).at)(c, i);
        let old = ((was.0(w).at)(c, i), (was.1(w).at)(c, i), (was.2(w).at)(c, i));
        lemma_one_scale(m, old, least, (p, rest));
        assert((bound(w).at)(c, i) == HloNum::Real(448real * pow2_real(rest - least)));
        if m is Real && 0real <= m->Real_0 < past_floats() {
            assert((far(w).at)(c, i) is Int) by {
                reveal(compared);
            }
            assert((now.0(w).at)(c, i) == moved_number(old.0, (far(w).at)(c, i), -p));
            assert((now.1(w).at)(c, i) == moved_number(old.1, (far(w).at)(c, i), p as int));
            assert((now.2(w).at)(c, i) == moved_number(old.2, (far(w).at)(c, i), -p));
        } else {
            reveal(is_scaled);
        }
    }
}

// ---------------------------------------------------------------- The codes' loop
/// The unit of a number after `d` halvings, with the number's sign.
pub(crate) open spec fn unit_of(below: bool, d: nat) -> real {
    (if below {
        -1real
    } else {
        1real
    }) * pow2_real(d - 8)
}

/// After `d` halvings `r` is left of `first`, and the unit is `unit`.
pub(crate) open spec fn counted_by(
    (first, below): (real, bool),
    (r, unit): (HloNum, HloNum),
    rest: nat,
    d: nat,
) -> bool {
    &&& r is Real && on_the_way(first, (8real, true), rest, (r->Real_0, d))
    &&& unit == HloNum::Real(unit_of(below, d))
}

/// Whether a truth value is true.
pub(crate) open spec fn is_yes(x: HloNum) -> bool {
    x is Int && x->Int_0 != 0
}

/// Some halvings, for every number below `8 x 2^15`.
#[verifier::opaque]
pub(crate) open spec fn is_counted(
    (first, below): (HloNum, HloNum),
    now: (HloNum, HloNum),
    rest: nat,
) -> bool {
    first is Real && 0real <= first->Real_0 < 262144real && below is Int ==> exists|d: nat|
     #[trigger]
        counted_by((first->Real_0, is_yes(below)), now, rest, d)
}

/// Both values at every place.
#[verifier::opaque]
pub(crate) open spec fn are_counted(
    (first, below): (HloMeaning, HloMeaning),
    (r, unit): (HloMeaning, HloMeaning),
    rest: nat,
) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact ==> is_counted(
            (#[trigger] (first(w).at)(c, i), (below(w).at)(c, i)),
            ((r(w).at)(c, i), (unit(w).at)(c, i)),
            rest,
        )
}

/// Before the first power.
pub(crate) proof fn lemma_counts_begin(
    (first, below): (HloMeaning, HloMeaning),
    (minus, plus): (HloMeaning, HloMeaning),
    to: Ty,
)
    requires
        is_all(minus, -1real * pow2_real(-8)) && is_all(plus, 1real * pow2_real(-8)),
    ensures
        are_counted((first, below), (first, means::select(below, minus, plus, to)), behind(4)),
{
    let unit = means::select(below, minus, plus, to);
    reveal(select);
    reveal(are_counted);
    reveal(is_counted);
    reveal(is_all);
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(15) == 32768real);
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact implies is_counted(
        (#[trigger] (first(w).at)(c, i), (below(w).at)(c, i)),
        ((first(w).at)(c, i), (unit(w).at)(c, i)),
        behind(4),
    ) by {
        let (f, b) = ((first(w).at)(c, i), (below(w).at)(c, i));
        assert((minus(w).at)(c, i) == HloNum::Real(-1real * pow2_real(-8)));
        assert((plus(w).at)(c, i) == HloNum::Real(1real * pow2_real(-8)));
        if f is Real && 0real <= f->Real_0 < 262144real && b is Int {
            let a = f->Real_0;
            lemma_begins_down(a, (8real, true), 15);
            assert((unit(w).at)(c, i) == HloNum::Real(unit_of(is_yes(b), 0)));
            assert(counted_by((a, is_yes(b)), (f, (unit(w).at)(c, i)), behind(4), 0));
        }
    }
}

/// One power, at one place.
proof fn lemma_one_count(
    (first, below): (HloNum, HloNum),
    (r, unit): (HloNum, HloNum),
    (p, rest): (nat, nat),
)
    requires
        is_counted((first, below), (r, unit), p + rest) && p <= rest + 1,
    ensures
        ({
            let far = compared(Order::Ge, r, HloNum::Real(8real * pow2_real(rest as int)));
            is_counted(
                (first, below),
                (moved_number(r, far, -p), moved_number(unit, far, p as int)),
                rest,
            )
        }),
        first is Real && 0real <= first->Real_0 < 262144real && below is Int ==> r is Real
            && unit is Real,
{
    reveal(is_counted);
    reveal(compared);
    if first is Real && 0real <= first->Real_0 < 262144real && below is Int {
        let (a, b) = (first->Real_0, is_yes(below));
        let d = choose|d: nat| #[trigger] counted_by((a, b), (r, unit), p + rest, d);
        let y = r->Real_0;
        lemma_one_part(a, (8real, true), (p, rest), (y, d));
        lemma_twos(d - 8, p as int);
        let far = compared(Order::Ge, r, HloNum::Real(8real * pow2_real(rest as int)));
        let next = (moved_number(r, far, -p), moved_number(unit, far, p as int));
        if y >= 8real * pow2_real(rest as int) {
            let sign = if b {
                -1real
            } else {
                1real
            };
            lemma_one_after_another(
                sign * pow2_real(d - 8),
                sign,
                pow2_real(d - 8),
                pow2_real(p as int),
                pow2_real((d + p) - 8),
            );
            assert(counted_by((a, b), next, rest, d + p));
        } else {
            assert(counted_by((a, b), next, rest, d));
        }
    }
}

/// **One power, at every place.**
pub(crate) proof fn lemma_counts_step(
    from: (HloMeaning, HloMeaning),
    was: (HloMeaning, HloMeaning),
    now: (HloMeaning, HloMeaning),
    (bound, to): (HloMeaning, Ty),
    (p, rest): (nat, nat),
)
    requires
        are_counted(from, was, p + rest) && p <= rest + 1,
        is_all(bound, 8real * pow2_real(rest as int)),
        is_moved(now.0, was.0, means::compare(Order::Ge, was.0, bound, to), -p),
        is_moved(now.1, was.1, means::compare(Order::Ge, was.0, bound, to), p as int),
    ensures
        are_counted(from, now, rest),
{
    let far = means::compare(Order::Ge, was.0, bound, to);
    reveal(are_counted);
    reveal(is_moved);
    reveal(is_all);
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact implies is_counted(
        (#[trigger] (from.0(w).at)(c, i), (from.1(w).at)(c, i)),
        ((now.0(w).at)(c, i), (now.1(w).at)(c, i)),
        rest,
    ) by {
        let (f, b) = ((from.0(w).at)(c, i), (from.1(w).at)(c, i));
        let old = ((was.0(w).at)(c, i), (was.1(w).at)(c, i));
        lemma_one_count((f, b), old, (p, rest));
        assert((bound(w).at)(c, i) == HloNum::Real(8real * pow2_real(rest as int)));
        if f is Real && 0real <= f->Real_0 < 262144real && b is Int {
            assert((far(w).at)(c, i) is Int) by {
                reveal(compared);
            }
            assert((now.0(w).at)(c, i) == moved_number(old.0, (far(w).at)(c, i), -p));
            assert((now.1(w).at)(c, i) == moved_number(old.1, (far(w).at)(c, i), p as int));
        } else {
            reveal(is_counted);
        }
    }
}

// ---------------------------------------------------------------- The nearest half
/// The value is the nearest half to `r`, where that is a number from 0 to below 8.
#[verifier::opaque]
pub(crate) open spec fn is_nearest_to(out: HloMeaning, r: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && (r(w).at)(c, i) is Real && 0real <= (r(w).at)(c, i)->Real_0 < 8real
            ==> #[trigger] (out(w).at)(c, i) == HloNum::Real(
            halves((r(w).at)(c, i)->Real_0) as real / 2real,
        )
}

/// The steps that look at what is left over the whole part, of the types that they have.
pub(crate) open spec fn nearest_by(
    r: HloMeaning,
    (none, one, two, three, four): (HloMeaning, HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    to: Ty,
) -> HloMeaning {
    let (whole, truth) = (
        Ty { element: Element::I32, shape: to.shape },
        Ty { element: Element::Bool, shape: to.shape },
    );
    let over = means::binary(
        BinaryOperation::Subtract,
        r,
        means::convert(means::convert(r, whole), to),
        to,
    );
    let odd = means::compare(Order::Gt, over, one, truth);
    let next = means::compare(Order::Ge, over, three, truth);
    let up = means::select(next, four, means::select(odd, two, none, to), to);
    means::binary(
        BinaryOperation::Add,
        r,
        means::binary(BinaryOperation::Subtract, up, over, to),
        to,
    )
}

/// **They give the nearest half.**
pub(crate) proof fn lemma_nearest(
    r: HloMeaning,
    q: (HloMeaning, HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    to: Ty,
)
    requires
        float_format(to.element),
        is_all(q.0, 0real) && is_all(q.1, 0.25real) && is_all(q.2, 0.5real) && is_all(q.3, 0.75real)
            && is_all(q.4, 1real),
    ensures
        is_nearest_to(nearest_by(r, q, to), r),
{
    let out = nearest_by(r, q, to);
    reveal(is_nearest_to);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.exact && (r(w).at)(c, i) is Real && 0real <= (r(w).at)(c, i)->Real_0
            < 8real implies #[trigger] (out(w).at)(c, i) == HloNum::Real(
        halves((r(w).at)(c, i)->Real_0) as real / 2real,
    ) by {
        reveal(is_all);
        reveal(select);
        reveal(converted);
        reveal(compared);
        reveal(two);
        reveal(two_reals);
        let a = (r(w).at)(c, i)->Real_0;
        lemma_halves(a);
        assert((q.0(w).at)(c, i) == HloNum::Real(0real));
        assert((q.1(w).at)(c, i) == HloNum::Real(0.25real));
        assert((q.2(w).at)(c, i) == HloNum::Real(0.5real));
        assert((q.3(w).at)(c, i) == HloNum::Real(0.75real));
        assert((q.4(w).at)(c, i) == HloNum::Real(1real));
        // The steps, one by one.
        let (whole, truth) = (
            Ty { element: Element::I32, shape: to.shape },
            Ty { element: Element::Bool, shape: to.shape },
        );
        let (n, left) = (a.floor(), a - a.floor() as real);
        assert(0 <= n < 8 && 0real <= left < 1real);
        let taken = means::convert(means::convert(r, whole), to);
        assert((means::convert(r, whole)(w).at)(c, i) == HloNum::Int(n));
        assert((taken(w).at)(c, i) == HloNum::Real(n as real));
        let over = means::binary(BinaryOperation::Subtract, r, taken, to);
        assert((over(w).at)(c, i) == HloNum::Real(left));
        let odd = means::compare(Order::Gt, over, q.1, truth);
        let next = means::compare(Order::Ge, over, q.3, truth);
        assert((odd(w).at)(c, i) == HloNum::Int(
            if left > 0.25real {
                1
            } else {
                0
            },
        ));
        assert((next(w).at)(c, i) == HloNum::Int(
            if left >= 0.75real {
                1
            } else {
                0
            },
        ));
        let up = means::select(next, q.4, means::select(odd, q.2, q.0, to), to);
        assert((up(w).at)(c, i) == HloNum::Real(goes_up(left)));
        let by = means::binary(BinaryOperation::Subtract, up, over, to);
        assert((by(w).at)(c, i) == HloNum::Real(goes_up(left) - left));
    }
}

} // verus!
