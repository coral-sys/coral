//! Inputs of given lengths on which an operator has a value: `out_len` promises that such inputs
//! exist. All elements are the same number: 0, except for `rms-norm` and `rms-norm-plus-one`, which
//! take `rooted`.
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_real_distrib, lemma_real_mul_comm};
#[cfg(verus_keep_ghost)]
use coral_math::norm::{mean_square, rms_divisor};
#[cfg(verus_keep_ghost)]
use coral_math::real::{lemma_root, lemma_square};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_empty, lemma_sum_range_last, sum_range};
#[cfg(verus_keep_ghost)]
use coral_math::vector::lemma_quotient_multiple;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::one_each;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// `n` elements, all `c`.
// verus-lint: allow(no-new-open-spec): a witness input of out_len; the op proofs unfold it
pub open spec fn level(n: nat, c: real) -> Tensor {
    Seq::new(n, |i: int| c)
}

/// One tensor per input, of the lengths `lens`, all elements `c`.
// verus-lint: allow(no-new-open-spec): a witness input of out_len; the op proofs unfold it
pub open spec fn inputs(lens: Seq<u64>, c: real) -> Seq<Seq<Tensor>> {
    Seq::new(lens.len(), |i: int| seq![level(lens[i] as nat, c)])
}

/// `inputs` has the lengths `lens`, one tensor per input.
pub proof fn lemma_inputs(lens: Seq<u64>, c: real)
    ensures
        one_each(inputs(lens, c), lens),
        single(inputs(lens, c), lens.len()),
        forall|i: int|
            0 <= i < lens.len() ==> (#[trigger] inputs(lens, c)[i])[0] == level(lens[i] as nat, c),
{
    reveal(one_each);
    reveal(single);
}

/// The sum of `n` terms that are all `c` is `n` times `c`.
proof fn lemma_sum_level(f: spec_fn(int) -> real, c: real, n: nat)
    requires
        forall|i: int| 0 <= i < n ==> #[trigger] f(i) == c,
    ensures
        sum_range(f, 0, n as int) == c * (n as real),
    decreases n,
{
    if n == 0 {
        lemma_sum_range_empty(f, 0, 0);
    } else {
        lemma_sum_level(f, c, (n - 1) as nat);
        lemma_sum_range_last(f, 0, n as int);
        lemma_real_distrib(c, (n - 1) as real, 1real);
        assert((n - 1) as real + 1real == n as real);
        assert(f(n - 1) == c);
    }
}

/// The element that makes the root in `rms-norm` a known number: if all elements are this one, it
/// is `rooted(eps) + 1`.
// verus-lint: allow(no-new-open-spec): a witness input of out_len; the op proofs unfold it
pub open spec fn rooted(eps: real) -> real {
    (eps - 1real) / 2real
}

/// **The root exists**: with `c = (eps - 1) / 2`, `c c + eps` is the square of `c + 1`.
pub proof fn lemma_rooted(n: nat, eps: real)
    requires
        n >= 1,
        eps >= 0real,
    ensures
        rms_divisor(level(n, rooted(eps)), eps) is Some,
{
    let (c, d, x) = (rooted(eps), rooted(eps) + 1real, level(n, rooted(eps)));
    let squares = Seq::new(x.len(), |i: int| x[i] * x[i]);
    lemma_sum_level(|i: int| squares[i], c * c, n);
    lemma_quotient_multiple(c * c, n as real);
    assert(mean_square(x) == c * c);
    lemma_real_distrib(d, c, 1real);
    lemma_real_distrib(c, c, 1real);
    lemma_real_mul_comm(d, c);
    assert(d * d == c * c + eps);
    lemma_square(d);
    lemma_root(2, c * c + eps, d);
}

} // verus!
