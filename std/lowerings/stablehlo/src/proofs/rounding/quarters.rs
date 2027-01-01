//! **The nearest half, by the whole part and what is left over it**: up to a quarter nothing more,
//! below three quarters a half more, else a whole one. So of two equally near halves it is the one
//! that is a whole number.
#[cfg(verus_keep_ghost)]
use crate::proofs::rounding::is_nearest;
use vstd::prelude::*;

verus! {

/// What stands over the whole part in the end, where `over` is left.
pub(crate) open spec fn goes_up(over: real) -> real {
    if over >= 0.75real {
        1real
    } else if over > 0.25real {
        0.5real
    } else {
        0real
    }
}

/// How many halves the nearest is.
pub(crate) open spec fn halves(r: real) -> nat {
    let whole = r.floor();
    let over = r - whole as real;
    (2 * whole + if over >= 0.75real {
        2int
    } else if over > 0.25real {
        1int
    } else {
        0int
    }) as nat
}

/// **The text's number is the nearest.**
pub(crate) proof fn lemma_halves(r: real)
    requires
        r >= 0real,
    ensures
        is_nearest(r, halves(r)),
        halves(r) as real / 2real == r + (goes_up(r - r.floor() as real) - (r - r.floor() as real)),
{
    let whole = r.floor();
    assert(whole >= 0 && whole as real <= r < whole as real + 1real);
}

} // verus!
