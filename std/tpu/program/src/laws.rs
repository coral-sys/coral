//! **What follows from the named laws** (`number::RealLaw`), and how a proof gets one of them; and
//! how it shows that a format holds a number just so.
#[cfg(verus_keep_ghost)]
use crate::number::{
    Functions, RealLaw, ElementValue, holds, is_float, is_short, is_short_number, keeps_the_law,
    keeps_the_laws, reach, two_to,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_real_distrib, lemma_real_mul_comm, lemma_real_mul_pos};
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::lemma2_to64;
use vstd::prelude::*;

verus! {

/// A law of the set is kept.
pub proof fn lemma_law(f: Functions, used: Set<RealLaw>, law: RealLaw)
    requires
        keeps_the_laws(f, used) && used.contains(law),
    ensures
        keeps_the_law(f, law),
{
    reveal(keeps_the_laws);
}

/// 0 times a number is 0.
pub proof fn lemma_real_times_0(a: real, b: real)
    requires
        a == 0real,
    ensures
        a * b == 0real && b * a == 0real,
{
    lemma_real_distrib(b, a, a);
    assert(a + a == a);
    lemma_real_mul_comm(a, b);
}

/// `exp 0 = 1`: it is its own square, and not 0.
pub proof fn lemma_exp_of_0(f: Functions)
    requires
        keeps_the_law(f, RealLaw::ExpAbove0) && keeps_the_law(f, RealLaw::ExpOfSum),
    ensures
        (f.exp)(0real) == 1real,
{
    reveal(keeps_the_law);
    let e = (f.exp)(0real);
    assert((f.exp)(0real + 0real) == e * e);
    if e > 1real {
        lemma_real_mul_pos(e, e - 1real);
        lemma_real_distrib(e, 1real, e - 1real);
        assert(1real + (e - 1real) == e);
        assert(e * 1real == e);
    } else if e < 1real {
        lemma_real_mul_pos(e, 1real - e);
        lemma_real_distrib(e, e, 1real - e);
        assert(e + (1real - e) == 1real);
        assert(e * 1real == e);
    }
}

/// A short whole number times a power of two is held just so.
pub proof fn lemma_holds(e: Element, r: real, m: int, k: int)
    requires
        -reach(e).0 <= m <= reach(e).0 && reach(e).1 <= k <= reach(e).2,
        r == m as real * two_to(k),
    ensures
        holds(e, ElementValue::Real(r)),
{
    assert(is_short(e, r, m, k)) by {
        reveal(is_short);
    }
    assert(is_short_number(e, r)) by {
        reveal(is_short_number);
    }
    reveal(holds);
}

/// And so is each whole number up to 2^24 in f32, 2^11 in f16, 2^8 in bf16, 2^4 in the 8-bit
/// format.
pub proof fn lemma_holds_whole(e: Element, m: int)
    requires
        is_float(e) && -reach(e).0 <= m <= reach(e).0,
    ensures
        holds(e, ElementValue::Real(m as real)),
{
    reveal(is_float);
    reveal(reach);
    reveal(two_to);
    lemma2_to64();
    assert(m as real == m as real * 1real);
    lemma_holds(e, m as real, m, 0);
}

} // verus!
