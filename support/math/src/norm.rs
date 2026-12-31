//! **RMS norm**: `rmsnorm(x, w, eps)[i] = x[i] w[i] / r` with `r` the square root of
//! `mean(x^2) + eps` (`real::root(2, ..)`), defined when `x` is not empty, `w` has `x`'s length and
//! that root exists and is positive. Closed: callers use `lemma_rmsnorm`.
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::{real::root, sum::sum};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;

verus! {

/// The mean of the squares of `x`.
pub open spec fn mean_square(x: Tensor) -> real {
    sum(Seq::new(x.len(), |i: int| x[i] * x[i])) / (x.len() as real)
}

/// RMS norm's divisor: the square root of `mean(x^2) + eps`, `None` where it does not exist or is
/// not positive.
pub open spec fn rms_divisor(x: Tensor, eps: real) -> Option<real> {
    match root(2, mean_square(x) + eps) {
        Some(r) => if r > 0real {
            Some(r)
        } else {
            None
        },
        None => None,
    }
}

/// The tests `rmsnorm` makes before it divides.
pub open spec fn rmsnorm_ok(x: Tensor, w: Tensor, eps: real) -> bool {
    &&& x.len() > 0
    &&& w.len() == x.len()
    &&& rms_divisor(x, eps) is Some
}

/// **RMS norm of `x` with weight `w`.**
pub closed spec fn rmsnorm(x: Tensor, w: Tensor, eps: real) -> Option<Tensor> {
    if rmsnorm_ok(x, w, eps) {
        Some(Seq::new(x.len(), |i: int| x[i] * w[i] / rms_divisor(x, eps)->Some_0))
    } else {
        None
    }
}

/// **`rmsnorm` defined and its entries**: defined exactly when `rmsnorm_ok`; then it has `x`'s
/// length and entry `i` is `x[i] w[i] / r` for the divisor `r`.
pub proof fn lemma_rmsnorm(x: Tensor, w: Tensor, eps: real)
    ensures
        rmsnorm(x, w, eps) is Some <==> rmsnorm_ok(x, w, eps),
        rmsnorm(x, w, eps) is Some ==> {
            &&& rmsnorm(x, w, eps)->Some_0.len() == x.len()
            &&& forall|i: int|
                0 <= i < x.len() ==> #[trigger] rmsnorm(x, w, eps)->Some_0[i] == x[i] * w[i]
                    / rms_divisor(x, eps)->Some_0
        },
{
}

} // verus!
