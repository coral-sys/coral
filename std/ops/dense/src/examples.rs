//! Small examples of the operators, worked by hand. Each has a value that a plausible wrong meaning
//! does not give: the planted controls (`PF-coral-op-dense.*` in `config/planted-faults/`) claim
//! what such a meaning would give.
#[cfg(verus_keep_ghost)]
use crate::activation::*;
#[cfg(verus_keep_ghost)]
use crate::angles::*;
#[cfg(verus_keep_ghost)]
use crate::copy::*;
#[cfg(verus_keep_ghost)]
use crate::linear::*;
#[cfg(verus_keep_ghost)]
use crate::norm::*;
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::rotate::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_real_distrib, lemma_real_mul_comm, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::linalg::{lemma_xmv, xmv};
#[cfg(verus_keep_ghost)]
use coral_math::norm::{lemma_rmsnorm, mean_square, rmsnorm};
#[cfg(verus_keep_ghost)]
use coral_math::real::{lemma_root, lemma_square, power};
#[cfg(verus_keep_ghost)]
use coral_math::vector::{frequency, lemma_quotient_zero, silu, turned};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_empty, lemma_sum_range_last, sum_range};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, cos, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A sum of two terms.
pub proof fn lemma_two_terms(f: spec_fn(int) -> real)
    ensures
        sum_range(f, 0, 2) == f(0) + f(1),
        sum_range(f, 0, 1) == f(0),
{
    lemma_sum_range_empty(f, 0, 0);
    lemma_sum_range_last(f, 0, 1);
    lemma_sum_range_last(f, 0, 2);
}

/// The product of two sizes whose values are known.
pub proof fn lemma_known_product(a: nat, b: nat, x: nat, y: nat, product: nat)
    requires
        a == x,
        b == y,
        x * y == product,
    ensures
        a * b == product,
{
}

/// A flat tensor of one row is that row.
pub proof fn lemma_only_row<A>(t: Seq<A>, cols: nat)
    requires
        t.len() == cols,
    ensures
        row(t, cols, 0) == t,
{
    vstd::arithmetic::mul::lemma_mul_basics(cols as int);
    lemma_row(t, 1, cols, 0);
    assert(row(t, cols, 0) =~= t);
}

/// `by_row` with a single row is that row.
pub proof fn lemma_one_row(width: nat, f: spec_fn(nat) -> Tensor)
    requires
        f(0).len() == width,
    ensures
        by_row(1, width, f) == f(0),
{
    let t = by_row(1, width, f);
    lemma_by_row_len(1, width, f);
    lemma_by_row(1, width, f, 0);
    lemma_row(t, 1, width, 0);
    assert(row(t, width, 0) =~= t);
}

/// Row 1 of the table `[[1, 2], [3, 4]]` is `[3, 4]`.
pub proof fn example_lookup()
    ensures
        Lookup::exact(
            seq![1, 2, 2],
            seq![seq![seq![1real]], seq![seq![1real, 2real, 3real, 4real]]],
        ) == Some(seq![3real, 4real]),
{
    reveal(single);
    reveal(lookup_exact);
    let (ids, t) = (seq![1real], seq![1real, 2real, 3real, 4real]);
    let f = |p: nat| table_row(t, 2, 2, ids[p as int]);
    assert(2nat * 2nat == 4) by (compute);
    lemma_row(t, 2, 2, 1);
    assert(1real.floor() == 1);
    assert(row(t, 2, 1) =~= seq![3real, 4real]);
    assert(f(0) == seq![3real, 4real]);
    lemma_one_row(2, f);
}

/// The weight `[[1, 2], [3, 4]]` times `[1, 10]` is `[21, 43]`; its transpose would give
/// `[31, 42]`.
pub proof fn example_matmul()
    ensures
        Matmul::exact(
            seq![1, 2, 2, 0],
            seq![seq![seq![1real, 10real]], seq![seq![1real, 2real, 3real, 4real]]],
        ) == Some(seq![21real, 43real]),
{
    reveal(single);
    let (x, m) = (seq![1real, 10real], seq![1real, 2real, 3real, 4real]);
    let f = |p: nat| xmv(m, 2, 2, row(x, 2, p));
    lemma_only_row(x, 2);
    assert(row(x, 2, 0) =~= x);
    lemma_xmv(m, 2, 2, x, 0);
    lemma_xmv(m, 2, 2, x, 1);
    lemma_two_terms(|j: int| m[0nat * 2nat + j] * x[j]);
    lemma_two_terms(|j: int| m[1nat * 2nat + j] * x[j]);
    assert(f(0) =~= seq![21real, 43real]);
    lemma_one_row(2, f);
}

/// `[7, 1]` has the mean square 25; with epsilon 24 the root is 7, so the weights `[7, 14]` give
/// `[7, 2]`. Without epsilon the root would be 5.
pub proof fn example_rms_norm()
    ensures
        RmsNorm::exact(
            seq![1, 2, 24, 1, 0],
            seq![seq![seq![7real, 1real]], seq![seq![7real, 14real]]],
        ) == Some(seq![7real, 2real]),
{
    let (x, g, w) = (seq![7real, 1real], seq![7real, 14real], seq![1nat, 2nat, 24nat, 1nat, 0nat]);
    let ins = seq![seq![x], seq![g]];
    reveal(single);
    reveal(rms_norm_exact);
    let f = |p: nat| normed_at(w, ins, p)->Some_0;
    lemma_only_row(x, 2);
    assert(row(x, 2, 0) =~= x);
    let (q, eps) = (Seq::new(2, |i: int| x[i] * x[i]), 24nat as real / 1nat as real);
    lemma_two_terms(|j: int| q[j]);
    assert(7real * 7real + 1real * 1real == 50real) by (compute);
    assert(50real / 2real + 24real / 1real == 49real) by (compute);
    assert(mean_square(x) + eps == 49real);
    lemma_square(7real);
    lemma_root(2, 49real, 7real);
    lemma_rmsnorm(x, g, eps);
    assert(normed_at(w, ins, 0) == rmsnorm(x, g, eps));
    assert(f(0) =~= seq![7real, 2real]);
    lemma_one_row(2, f);
    assert forall|p: nat| p < 1 implies #[trigger] normed_at(w, ins, p) is Some by {
        assert(p == 0);
    }
    assert(single(ins, 2) && ins[0][0].len() == w[0] * w[1] && ins[1][0].len() == w[1]);
    assert(forall|p: nat| p < w[0] ==> #[trigger] normed_at(w, ins, p) is Some);
    assert(rms_norm_exact(w, ins) is Some);
    assert(rms_norm_exact(w, ins) == Some(by_row(w[0], w[1], f)));
}

/// `[1, 2] + [10, 20]` is `[11, 22]`.
pub proof fn example_add()
    ensures
        Add::exact(seq![2, 2, 0], seq![seq![seq![1real, 2real]], seq![seq![10real, 20real]]])
            == Some(seq![11real, 22real]),
{
    reveal(single);
    reveal(add_exact);
    let (w, ins) = (
        seq![2nat, 2nat, 0nat],
        seq![seq![seq![1real, 2real]], seq![seq![10real, 20real]]],
    );
    assert forall|i: int| 0 <= i < 2 implies #[trigger] added(ins, 2, i) == ins[0][0][i]
        + ins[1][0][i] by {
        lemma_two_terms(|k: int| ins[k][0][i]);
    }
    assert(single(ins, 2) && ins[0][0].len() == 2 && ins[1][0].len() == 2);
    assert forall|k: int| 0 <= k < w[1] implies (#[trigger] ins[k])[0].len() == w[0] by {
        assert(k == 0 || k == 1);
    }
    assert(add_exact(w, ins) is Some);
    let t = add_exact(w, ins)->Some_0;
    assert(t[0] == added(ins, 2, 0) && t[1] == added(ins, 2, 1));
    assert(t =~= seq![11real, 22real]);
}

/// Column 1 of `[[1, 2]]` is `[2]`.
pub proof fn example_slice()
    ensures
        Slice::exact(seq![1, 2, 1, 1], seq![seq![seq![1real, 2real]]]) == Some(seq![2real]),
{
    reveal(single);
    let x = seq![1real, 2real];
    let (w, ins) = (seq![1nat, 2nat, 1nat, 1nat], seq![seq![x]]);
    let f = |r: nat| columns_of(row(ins[0][0], w[1], r), w[2], w[3]);
    lemma_only_row(x, 2);
    assert(row(x, 2, 0) =~= x);
    assert(f(0) =~= seq![2real]);
    lemma_one_row(1, f);
    assert(single(ins, 1) && ins[0][0].len() == w[0] * w[1]);
    assert(slice_exact(w, ins) == Some(by_row(w[0], w[3], f)));
}

/// The second half of `[1, 2, 3, 4]`, twice, is `[3, 4, 3, 4]`.
pub proof fn example_repeat_slice()
    ensures
        RepeatSlice::exact(seq![4, 2, 2, 2], seq![seq![seq![1real, 2real, 3real, 4real]]]) == Some(
            seq![3real, 4real, 3real, 4real],
        ),
{
    reveal(single);
    let (w, ins) = (seq![4nat, 2nat, 2nat, 2nat], seq![seq![seq![1real, 2real, 3real, 4real]]]);
    assert(repeat_slice_exact(w, ins) is Some);
    assert(0int % 2int == 0 && 1int % 2int == 1 && 2int % 2int == 0 && 3int % 2int == 1);
    lemma_repeat_slice(w, ins, 0);
    lemma_repeat_slice(w, ins, 1);
    lemma_repeat_slice(w, ins, 2);
    lemma_repeat_slice(w, ins, 3);
    assert(repeat_slice_exact(w, ins)->Some_0 =~= seq![3real, 4real, 3real, 4real]);
}

/// `[1]` then `[2, 3]` is `[1, 2, 3]`.
pub proof fn example_concat()
    ensures
        Concat::exact(seq![1, 1, 2], seq![seq![seq![1real]], seq![seq![2real, 3real]]]) == Some(
            seq![1real, 2real, 3real],
        ),
{
    reveal(single);
    reveal(concat_exact);
    let (w, a, b) = (seq![1nat, 1nat, 2nat], seq![1real], seq![2real, 3real]);
    let ins = seq![seq![a], seq![b]];
    let f = |p: nat| pieces_at(w, ins, p).flatten();
    lemma_only_row(a, 1);
    lemma_only_row(b, 2);
    assert(row(a, 1, 0) =~= a && row(b, 2, 0) =~= b);
    assert(pieces_at(w, ins, 0) =~= seq![a, b]);
    reveal_with_fuel(Seq::flatten, 3);
    assert(f(0) =~= seq![1real, 2real, 3real]);
    reveal_with_fuel(width_upto, 3);
    lemma_one_row(3, f);
}

/// `[3, 5]` rotated by a quarter turn (cosine 0, sine 1) is `[-5, 3]`.
pub proof fn example_rotate()
    ensures
        Rotate::exact(
            seq![1, 1, 2, 0],
            seq![seq![seq![3real, 5real]], seq![seq![0real, 0real]], seq![seq![1real, 1real]]],
        ) == Some(seq![-5real, 3real]),
{
    reveal(single);
    let (x, c, s) = (seq![3real, 5real], seq![0real, 0real], seq![1real, 1real]);
    let g = |h: nat| turned(row(x, 2, h), c, s);
    let ins = seq![seq![x], seq![c], seq![s]];
    let at = |k: int, width: nat, p: nat| row(ins[k][0], width, p);
    let f = |p: nat| turned_heads(at(0, 1nat * 2nat, p), at(1, 2, p), at(2, 2, p), 1, 2);
    lemma_only_row(x, 2);
    lemma_only_row(c, 2);
    lemma_only_row(s, 2);
    assert(row(x, 2, 0) =~= x && row(c, 2, 0) =~= c && row(s, 2, 0) =~= s);
    assert(g(0) =~= seq![-5real, 3real]);
    lemma_one_row(2, g);
    assert(f(0) == seq![-5real, 3real]);
    lemma_one_row(2, f);
    let w = seq![1nat, 1nat, 2nat, 0nat];
    assert(1nat * (1nat * 2nat) == 2nat && 1nat * 2nat == 2nat) by (compute);
    assert(crate::rotate::rotate_fits(w, ins));
}

/// A gate of 0 is closed: `silu(0) * 4` is 0. The plain sigmoid of 0 is one half, and would give 2.
pub proof fn example_gated_silu()
    ensures
        GatedSilu::exact(seq![1, 0], seq![seq![seq![0real]], seq![seq![4real]]]) == Some(
            seq![0real],
        ),
{
    reveal(single);
    let ins = seq![seq![seq![0real]], seq![seq![4real]]];
    axiom_exp_pos(-0real);
    let d = 1real + exp(-0real);
    lemma_quotient_zero(0real, d);
    assert(silu(0real) == 0real);
    assert(Seq::new(1, |i: int| gated(ins[0][0][i], ins[1][0][i])) =~= seq![0real]);
}

/// With one frequency, which is 1 whatever theta is, position 3 has the angle 3, and both halves of
/// the row hold its cosine.
pub proof fn example_rope_cos()
    ensures
        RopeCos::exact(seq![1, 2, 1, 0, 0, 0, 0, 0, 0], seq![seq![seq![3real]]]) == Some(
            seq![cos(3real), cos(3real)],
        ),
{
    reveal(single);
    reveal(angles_exact);
    let w = seq![1nat, 2nat, 1nat, 0nat, 0nat, 0nat, 0nat, 0nat, 0nat];
    let ins = seq![seq![seq![3real]]];
    let g = |x: real| cos(x);
    reveal_with_fuel(power, 2);
    lemma_root(1, 1real, 1real);
    assert(frequency(1real, 1, 0) == Some(1real));
    assert(frequency_of(w, 0) == Some(1real));
    let f = |p: nat| Seq::new(w[1], |i: int| g(angle_at(w, ins[0][0][p as int], i)));
    assert(angle_at(w, 3real, 0) == 3real && angle_at(w, 3real, 1) == 3real);
    assert(f(0) =~= seq![cos(3real), cos(3real)]);
    lemma_one_row(2, f);
    assert(angles_exact(w, ins, g) == Some(by_row(1, 2, f)));
}

/// `[3, 5, 7, 11]` with the first pair rotated by a quarter turn (cosine 0, sine 1) and the second
/// left as it is gives `[-5, 3, 7, 11]`. Paired by halves it would give `[-7, 5, 3, 11]`.
pub proof fn example_rotate_pairs()
    ensures
        RotatePairs::exact(
            seq![1, 1, 4, 0],
            seq![
                seq![seq![3real, 5real, 7real, 11real]],
                seq![seq![0real, 1real]],
                seq![seq![1real, 0real]],
            ],
        ) == Some(seq![-5real, 3real, 7real, 11real]),
{
    reveal(single);
    let (x, c, s) = (seq![3real, 5real, 7real, 11real], seq![0real, 1real], seq![1real, 0real]);
    let g = |h: nat| turned_pairs(row(x, 4, h), c, s);
    let ins = seq![seq![x], seq![c], seq![s]];
    let at = |k: int, width: nat, p: nat| row(ins[k][0], width, p);
    let f = |p: nat|
        turned_pair_heads(at(0, 1nat * 4nat, p), at(1, 4nat / 2, p), at(2, 4nat / 2, p), 1, 4);
    lemma_only_row(x, 4);
    lemma_only_row(c, 2);
    lemma_only_row(s, 2);
    assert(row(x, 4, 0) =~= x && row(c, 2, 0) =~= c && row(s, 2, 0) =~= s);
    assert(g(0) =~= seq![-5real, 3real, 7real, 11real]);
    lemma_one_row(4, g);
    assert(f(0) == seq![-5real, 3real, 7real, 11real]);
    lemma_one_row(4, f);
    let w = seq![1nat, 1nat, 4nat, 0nat];
    assert(1nat * (1nat * 4nat) == 4nat && 1nat * (4nat / 2) == 2nat) by (compute);
    assert(crate::rotate::rotate_pairs_fits(w, ins));
}

/// Position 3 at the frequencies 1 and 2 has the angles 3 and 6.
pub proof fn example_turn_cos()
    ensures
        TurnCos::exact(seq![1, 2, 0], seq![seq![seq![3real]], seq![seq![1real, 2real]]]) == Some(
            seq![cos(3real), cos(6real)],
        ),
{
    reveal(single);
    reveal(turn_exact);
    let (w, ins) = (seq![1nat, 2nat, 0nat], seq![seq![seq![3real]], seq![seq![1real, 2real]]]);
    let g = |x: real| cos(x);
    let f = |p: nat| Seq::new(w[1], |i: int| g(ins[0][0][p as int] * ins[1][0][i]));
    assert(f(0) =~= seq![cos(3real), cos(6real)]);
    lemma_one_row(2, f);
    assert(turn_exact(w, ins, g) == Some(by_row(1, 2, f)));
}

/// How many turns the frequencies 1, 1/2, 1/4, .. of `example_yarn_frequency` make over its 64
/// positions: 10.2, 5.1, 2.5, 1.3 and fewer. To prove this one needs bounds on pi, which nothing
/// here has, so the example takes it as a premise.
// verus-lint: allow(no-new-open-spec): the premise of one worked example
pub open spec fn example_turns(w: Seq<nat>) -> bool {
    &&& yarn_turns(w, 0) > 2real && yarn_turns(w, 1) >= 4real && 2real < yarn_turns(w, 2) < 4real
    &&& yarn_turns(w, 3) <= 2real && yarn_turns(w, 4) <= 2real && yarn_turns(w, 5) <= 2real
    &&& yarn_turns(w, 6) <= 2real && yarn_turns(w, 7) <= 2real
}

/// With `fast` 4 and `slow` 2 the range goes from frequency 1 to frequency 3, so with factor 2 the
/// frequencies 1, 1/2, 1/4 and 1/8 become 1, 1/2, 3/16 and 1/16.
pub proof fn example_yarn_frequency()
    requires
        example_turns(seq![8, 16, 2, 4, 2, 64, 1]),
    ensures
        YarnFrequency::exact(seq![8, 16, 2, 4, 2, 64, 1], seq![]) == Some(
            seq![1real, 0.5real, 0.1875real, 0.0625real],
        ),
{
    reveal(single);
    reveal(yarn_exact);
    let w = seq![8nat, 16nat, 2nat, 4nat, 2nat, 64nat, 1nat];
    let ins: Seq<Seq<Tensor>> = seq![];
    lemma_halves(w);
    lemma_range(w);
    assert(yarn_frequency(w, 0) == Some(1real));
    assert(yarn_frequency(w, 1) == Some(0.5real));
    let half_way = yarn_ramp(1, 3, 2);
    assert(half_way == 1real / 2real && yarn_ramp(1, 3, 3) == 1real && w[2] as real == 2real);
    lemma_half(half_way, 0.25real);
    lemma_half(half_way, 0.25real / w[2] as real);
    assert(yarn_frequency(w, 2) == Some(0.1875real));
    assert(yarn_frequency(w, 3) == Some(0.0625real));
    assert(yarn_exact(w, ins)->Some_0 =~= seq![1real, 0.5real, 0.1875real, 0.0625real]);
}

/// With the turns of `example_turns` the range goes from frequency 1 to frequency 3.
proof fn lemma_range(w: Seq<nat>)
    requires
        example_turns(w),
        w.len() == 7 && w[0] == 8 && w[3] == 4 && w[4] == 2,
    ensures
        yarn_low(w, 7) == 1,
        yarn_high(w, 0) == 3,
{
    reveal_with_fuel(yarn_low, 8);
    reveal_with_fuel(yarn_high, 8);
}

/// With `r` one half, `r` and `1 - r` each take half of `x`.
proof fn lemma_half(r: real, x: real)
    requires
        r == 0.5real,
    ensures
        r * x == x / 2real,
        (1real - r) * x == x / 2real,
{
    lemma_real_distrib(x, r, r);
    lemma_real_mul_comm(x, r);
    assert(r + r == 1real && 1real - r == r);
}

/// With theta 16 and heads of 8 every frequency is half the one before.
proof fn lemma_halves(w: Seq<nat>)
    requires
        w.len() == 7,
        w[0] == 8,
        w[1] == 16,
    ensures
        yarn_base(w, 0) == Some(1real),
        yarn_base(w, 1) == Some(0.5real),
        yarn_base(w, 2) == Some(0.25real),
        yarn_base(w, 3) == Some(0.125real),
{
    let two = 2real;
    reveal_with_fuel(power, 2);
    assert(power(two, 0) == 1real);
    assert(power(two, 1) == 2real);
    assert(power(two, 2) == 4real);
    assert(power(two, 3) == 8real);
    assert(power(two, 4) == 16real);
    lemma_root(4, 16real, two);
    assert(w[0] / 2 == 4 && w[1] as real == 16real);
}

} // verus!
