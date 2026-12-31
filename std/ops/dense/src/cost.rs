//! **A check that `coral-math` stays cheap to prove with.** One computation on a row chains the RMS
//! norm, the matrix-vector product and the softmax, and is proved through the lemmas of
//! `coral-math` only. The lemma states each entry of the result, so it needs the norm, the product
//! and the sum. It carries a tight limit of its own, `rlimit(0.01)` (30,000), about twice what it
//! costs: if the bodies of `sum_range`, `xmv`, `xdot` and `row` were revealed to callers, it would
//! exceed the limit and Verus would fail.
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use coral_math::linalg::{lemma_xmv, xmv};
#[cfg(verus_keep_ghost)]
use coral_math::norm::{lemma_rmsnorm, rmsnorm, rmsnorm_ok};
#[cfg(verus_keep_ghost)]
use coral_math::sum::sum_range;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::exp;
#[cfg(verus_keep_ghost)]
use coral_math::vector::{lemma_softmax_den_pos, softmax, softmax_den};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;

verus! {

/// The scores of one row: `x` normalized with weight `w`, multiplied by the matrix `wq` (`rows`
/// rows of `x.len()`), then the softmax.
// verus-lint: allow(no-new-open-spec): the cost check's own subject, read by its lemma only
pub open spec fn scores(x: Tensor, w: Tensor, eps: real, wq: Tensor, rows: nat) -> Option<Tensor> {
    match rmsnorm(x, w, eps) {
        Some(h) => Some(softmax(xmv(wq, rows, x.len(), h))),
        None => None,
    }
}

/// **The scores are defined when the norm is**: they have `rows` entries, and entry `i` is
/// `exp(z[i])` over a positive sum, where `z` is the normalized row times the matrix. It costs
/// 15,654 of its limit of 30,000 (0.01 x 3M); with the bodies of `coral-math` revealed it costs
/// over 40,000, so Verus fails.
#[verifier::rlimit(0.01)]
pub proof fn lemma_scores(x: Tensor, w: Tensor, eps: real, wq: Tensor, rows: nat)
    requires
        rmsnorm_ok(x, w, eps),
        wq.len() == rows * x.len(),
        rows >= 1,
    ensures
        scores(x, w, eps, wq, rows) is Some,
        scores(x, w, eps, wq, rows)->Some_0.len() == rows,
        softmax_den(xmv(wq, rows, x.len(), rmsnorm(x, w, eps)->Some_0)) > 0real,
        forall|i: nat|
            i < rows ==> #[trigger] scores(x, w, eps, wq, rows)->Some_0[i as int] == exp(
                sum_range(
                    |j: int| wq[i * x.len() + j] * rmsnorm(x, w, eps)->Some_0[j],
                    0,
                    x.len() as int,
                ),
            ) / softmax_den(xmv(wq, rows, x.len(), rmsnorm(x, w, eps)->Some_0)),
{
    lemma_rmsnorm(x, w, eps);
    let h = rmsnorm(x, w, eps)->Some_0;
    lemma_xmv(wq, rows, x.len(), h, 0);
    lemma_softmax_den_pos(xmv(wq, rows, x.len(), h));
    assert forall|i: nat| i < rows implies #[trigger] scores(x, w, eps, wq, rows)->Some_0[i as int]
        == exp(sum_range(|j: int| wq[i * x.len() + j] * h[j], 0, x.len() as int)) / softmax_den(
        xmv(wq, rows, x.len(), h),
    ) by {
        lemma_xmv(wq, rows, x.len(), h, i);
    }
}

} // verus!
