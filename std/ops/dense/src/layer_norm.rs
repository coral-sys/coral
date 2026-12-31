//! Normalization by mean and variance, with a weight and a bias.
use crate::norm::RmsNorm;
use crate::places::{lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use crate::examples::{lemma_one_row, lemma_two_terms};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::norm::{lemma_rmsnorm, mean_square, rms_divisor, rmsnorm};
#[cfg(verus_keep_ghost)]
use coral_math::real::{lemma_root, lemma_root_exists, lemma_square, root};
#[cfg(verus_keep_ghost)]
use coral_math::sum::sum;
#[cfg(verus_keep_ghost)]
use coral_math::vector::{lemma_mean_square_nonneg, lemma_quotient_multiple, lemma_quotient_pos};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/layer-norm`. Words: places, width, epsilon's numerator, epsilon's denominator, format.
/// Inputs: `places` rows of `width`; a weight and a bias of `width`. Element `i` of a result row is
/// `(x[i] - m) * weight[i] / sqrt(v + epsilon) + bias[i]`. Here `m` is the mean of the row and `v`
/// its variance: the mean of the squared distances from `m`, divided by `width`, not by
/// `width - 1`.
pub struct LayerNorm;

/// The row minus its mean.
// verus-lint: allow(no-new-open-spec): the meaning of `layer-norm`
pub open spec fn centred(x: Tensor) -> Tensor {
    Seq::new(x.len(), |i: int| x[i] - sum(x) / x.len() as real)
}

/// The value at place `p`: the RMS norm of the row minus its mean, plus the bias.
// verus-lint: allow(no-new-open-spec): the meaning of `layer-norm` at one place
pub open spec fn layer_normed_at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, p: nat) -> Option<Tensor> {
    match rmsnorm(centred(row(ins[0][0], w[1], p)), ins[1][0], w[2] as real / w[3] as real) {
        Some(y) => Some(Seq::new(w[1], |i: int| y[i] + ins[2][0][i])),
        None => None,
    }
}

/// The value of `layer-norm`.
#[verifier::opaque]
pub open spec fn layer_norm_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (places, width) = (w[0], w[1]);
    if single(ins, 3) && ins[0][0].len() == places * width && ins[1][0].len() == width
        && ins[2][0].len() == width && (forall|p: nat|
        p < places ==> #[trigger] layer_normed_at(w, ins, p) is Some) {
        Some(by_row(places, width, |p: nat| layer_normed_at(w, ins, p)->Some_0))
    } else {
        None
    }
}

/// **A row has a norm whatever its numbers are**: its mean square is not negative and epsilon is
/// positive, so the root exists and is positive.
proof fn lemma_divisor(x: Tensor, eps: real)
    requires
        x.len() >= 1,
        eps > 0real,
    ensures
        rms_divisor(x, eps) is Some,
{
    let q = mean_square(x) + eps;
    lemma_mean_square_nonneg(x);
    lemma_root_exists(q);
    let r = root(2, q)->Some_0;
    lemma_root(2, q, r);
    lemma_square(r);
    if r == 0real {
        assert(r * r == 0real);
    }
}

/// **`layer-norm` has a value on every input of the right lengths.**
pub proof fn lemma_layer_norm_total(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        LayerNorm::wf(w),
        single(ins, 3),
        ins[0][0].len() == w[0] * w[1],
        ins[1][0].len() == w[1],
        ins[2][0].len() == w[1],
    ensures
        layer_norm_exact(w, ins) is Some,
{
    reveal(layer_norm_exact);
    let eps = w[2] as real / w[3] as real;
    lemma_quotient_pos(w[2] as real, w[3] as real);
    assert forall|p: nat| p < w[0] implies #[trigger] layer_normed_at(w, ins, p) is Some by {
        let x = row(ins[0][0], w[1], p);
        lemma_row(ins[0][0], w[0], w[1], p);
        lemma_divisor(centred(x), eps);
        lemma_rmsnorm(centred(x), ins[1][0], eps);
    }
}

impl Named for LayerNorm {
    open spec fn id() -> Seq<char> {
        "coral/layer-norm"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/layer-norm"
    }
}

impl OpSpec for LayerNorm {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(3), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(3), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x21,
            0x4e,
            0xe4,
            0xbd,
            0x5f,
            0xfc,
            0x83,
            0x83,
            0xde,
            0x67,
            0xe0,
            0xd9,
            0x18,
            0xa6,
            0x27,
            0x10,
            0xea,
            0x72,
            0x0a,
            0xa8,
            0xd3,
            0x76,
            0xb1,
            0x78,
            0xf0,
            0x83,
            0x57,
            0x0e,
            0x6c,
            0xb7,
            0x78,
            0xf9,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        RmsNorm::wf(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        layer_norm_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(layer_norm_exact);
            lemma_by_row_lens();
        }
        Self::check(w)?;
        let want = [product(w[0], w[1]), Some(w[1]), Some(w[1])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]) && want@[1] == Some(lens@[1]) && want@[2] == Some(
                    lens@[2],
                ));
                lemma_layer_norm_total(attr_words(w@), inputs(lens@, 0real));
            }
            product(w[0], w[1])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        RmsNorm::check(w)
    }
}

/// A quotient whose value is known.
pub proof fn lemma_quotient_known(a: real, d: real, q: real)
    requires
        d > 0real && a == q * d,
    ensures
        a / d == q,
{
    lemma_quotient_multiple(q, d);
}

/// The sum of two numbers in a row.
proof fn lemma_sum_of_two(t: Tensor)
    requires
        t.len() == 2,
    ensures
        sum(t) == t[0] + t[1],
{
    lemma_two_terms(|j: int| t[j]);
}

/// The example's row minus its mean of 5.
proof fn lemma_example_centred()
    ensures
        centred(seq![2real, 8real]) == seq![-3real, 3real],
{
    let x = seq![2real, 8real];
    let y = centred(x);
    lemma_sum_of_two(x);
    lemma_quotient_known(10real, 2real, 5real);
    assert(x.len() as real == 2real);
    assert(sum(x) / x.len() as real == 5real);
    assert(y[0] == -3real && y[1] == 3real);
    assert(y =~= seq![-3real, 3real]);
}

/// The mean square of what is left is 9.
proof fn lemma_example_spread()
    ensures
        mean_square(seq![-3real, 3real]) == 9real,
{
    let y = seq![-3real, 3real];
    let q = Seq::new(y.len(), |i: int| y[i] * y[i]);
    assert(-3real * -3real == 9real && 3real * 3real == 9real) by (compute);
    assert(q[0] == 9real && q[1] == 9real);
    lemma_sum_of_two(q);
    lemma_quotient_known(18real, 2real, 9real);
    assert(y.len() as real == 2real);
}

/// With epsilon 16 the root is 5, so the weights `[5, 10]` give `[-3, 6]`.
proof fn lemma_example_scaled()
    ensures
        rmsnorm(seq![-3real, 3real], seq![5real, 10real], 16real) == Some(seq![-3real, 6real]),
{
    let (y, g) = (seq![-3real, 3real], seq![5real, 10real]);
    lemma_example_spread();
    lemma_square(5real);
    assert(5real * 5real == 25real) by (compute);
    lemma_root(2, 25real, 5real);
    assert(rms_divisor(y, 16real) == Some(5real));
    lemma_rmsnorm(y, g, 16real);
    let r = rmsnorm(y, g, 16real)->Some_0;
    lemma_quotient_known(-3real * 5real, 5real, -3real);
    lemma_quotient_known(3real * 10real, 5real, 6real);
    assert(r[0] == -3real && r[1] == 6real);
    assert(r =~= seq![-3real, 6real]);
}

/// The one place of the example: the scaled row plus the biases `[1, 2]`.
proof fn lemma_example_place(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w == seq![1nat, 2nat, 16nat, 1nat, 0nat],
        ins == seq![seq![seq![2real, 8real]], seq![seq![5real, 10real]], seq![seq![1real, 2real]]],
    ensures
        layer_normed_at(w, ins, 0) == Some(seq![-2real, 8real]),
{
    let x = seq![2real, 8real];
    crate::examples::lemma_only_row(x, 2);
    assert(row(x, 2, 0) =~= x);
    lemma_example_centred();
    lemma_quotient_known(16real, 1real, 16real);
    assert(w[2] as real / w[3] as real == 16real);
    lemma_example_scaled();
    let z = layer_normed_at(w, ins, 0)->Some_0;
    assert(z[0] == -2real && z[1] == 8real);
    assert(z =~= seq![-2real, 8real]);
}

/// **`[2, 8]` has mean 5 and variance 9**; with epsilon 16 the root is 5, so the weights `[5, 10]`
/// and the biases `[1, 2]` give `[-2, 8]`. If the mean were not subtracted, the mean square would
/// be 34; if the variance divided by `width - 1`, it would be 18.
pub proof fn example_layer_norm()
    ensures
        LayerNorm::exact(
            seq![1, 2, 16, 1, 0],
            seq![seq![seq![2real, 8real]], seq![seq![5real, 10real]], seq![seq![1real, 2real]]],
        ) == Some(seq![-2real, 8real]),
{
    let w = seq![1nat, 2nat, 16nat, 1nat, 0nat];
    let ins = seq![seq![seq![2real, 8real]], seq![seq![5real, 10real]], seq![seq![1real, 2real]]];
    lemma_example_place(w, ins);
    lemma_one_row(2, |p: nat| layer_normed_at(w, ins, p)->Some_0);
    assert(single(ins, 3)) by {
        reveal(single);
    }
    assert(ins[0][0].len() == w[0] * w[1]) by {
        assert(1nat * 2nat == 2nat) by (compute);
    }
    lemma_layer_norm_total(w, ins);
    reveal(layer_norm_exact);
}

} // verus!
