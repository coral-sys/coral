//! The recurrent operators worked by hand. The planted controls claim the results of likely
//! mistakes.
#[cfg(verus_keep_ghost)]
use super::{conv::*, delta::*};
#[cfg(verus_keep_ghost)]
use crate::examples::{lemma_one_row, lemma_two_terms};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_row, row},
    linalg::{lemma_xdot, xdot},
    real::{lemma_root, lemma_square, root},
    sum::lemma_sum_range_last,
    vector::{lemma_quotient_multiple, silu},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Rewrites a product of numbers with their known values, for the solver.
proof fn lemma_product(a: real, b: real, p: real, q: real)
    requires
        a == p && b == q,
    ensures
        a * b == p * q,
{
}

/// Rewrites a product of sizes with their known values, for the solver.
proof fn lemma_count(a: nat, b: nat, p: nat, q: nat)
    requires
        a == p && b == q,
    ensures
        a * b == p * q,
{
}

/// A dot product of two terms whose values are known.
proof fn lemma_dot_two(a: Tensor, b: Tensor, first: real, second: real)
    requires
        a.len() == 2,
        a[0] * b[0] == first,
        a[1] * b[1] == second,
    ensures
        xdot(a, b) == first + second,
{
    lemma_xdot(a, b);
    lemma_two_terms(|j: int| a[j] * b[j]);
}

/// A dot product of four terms, where `b` is 0 in all but the first.
proof fn lemma_dot_first(a: Tensor, b: Tensor)
    requires
        a.len() == 4,
        b[1] == 0real && b[2] == 0real && b[3] == 0real,
    ensures
        xdot(a, b) == a[0] * b[0],
{
    let f = |j: int| a[j] * b[j];
    lemma_xdot(a, b);
    lemma_two_terms(f);
    lemma_sum_range_last(f, 0, 3);
    lemma_sum_range_last(f, 0, 4);
    lemma_product(a[1], b[1], a[1], 0real);
    lemma_product(a[2], b[2], a[2], 0real);
    lemma_product(a[3], b[3], a[3], 0real);
}

/// Rewrites a quotient of numbers with their known values, for the solver.
proof fn lemma_quotient(a: real, b: real, p: real, q: real)
    requires
        a == p && b == q,
    ensures
        a / b == p / q,
{
}

/// The sizes that the words give, with an epsilon of `num`.
proof fn lemma_sizes(w: Seq<nat>, heads: nat, v_heads: nat, key: nat, value: nat, num: nat)
    requires
        w[0] == heads && w[1] == v_heads && w[2] == key && w[3] == value && w[4] == num && w[5]
            == 1,
    ensures
        ({
            let z = delta_heads_of(w);
            &&& z.matrix() == value * key && z.heads * z.key == heads * key && z.v_heads * z.value
                == v_heads * value
            &&& z.v_heads * z.matrix() == v_heads * (value * key)
            &&& z.row_len() == heads * key + heads * key + v_heads * value && z.epsilon
                == num as real
        }),
{
    let n = num as real;
    lemma_quotient_multiple(n, 1real);
    assert(n * 1real == n);
}

/// The key head of value head `h`, computed from the known numbers of heads.
proof fn lemma_key_head(z: DeltaHeads, h: nat, heads: nat, v_heads: nat)
    requires
        z.heads == heads && z.v_heads == v_heads,
    ensures
        z.key_head(h) == (h as int / (v_heads as int / heads as int)) as nat,
{
}

/// A tensor of one row is that row.
proof fn lemma_only_row(t: Tensor)
    ensures
        row(t, t.len(), 0) == t,
{
    lemma_row(t, 1, t.len(), 0);
    assert(row(t, t.len(), 0) =~= t);
}

/// The root of 4 is 2.
proof fn lemma_root_of_four()
    ensures
        root(2, 4real) == Some(2real),
{
    lemma_square(2real);
    lemma_root(2, 4real, 2real);
}

/// **The kept inputs move up a row**: three channels that hold the rows `1, 2, 3` and `4, 5, 6`
/// take in `7, 8, 9`. The numbers of rows and of channels differ, so a state read channel by
/// channel gives something else. The state of a first step is zeros.
pub proof fn example_conv_shift()
    ensures
        ConvShift::exact(
            seq![3, 2],
            seq![
                seq![seq![1real, 2real, 3real, 4real, 5real, 6real]],
                seq![seq![7real, 8real, 9real]],
            ],
        ) == Some(seq![4real, 5real, 6real, 7real, 8real, 9real]),
        ConvShift::exact(seq![1, 2], seq![Seq::empty(), seq![seq![5real]]]) == Some(
            seq![0real, 5real],
        ),
{
    reveal(conv_shift_exact);
    let (old, x) = (seq![1real, 2real, 3real, 4real, 5real, 6real], seq![7real, 8real, 9real]);
    let (w, first): (Seq<nat>, Seq<nat>) = (seq![3, 2], seq![1, 2]);
    lemma_count(w[1], w[0], 2, 3);
    lemma_count(first[1], first[0], 2, 1);
    let (ins, none) = (seq![seq![old], seq![x]], seq![Seq::<Tensor>::empty(), seq![seq![5real]]]);
    assert(ins[0] == seq![old] && ins[1] == seq![x] && none[0] == Seq::<Tensor>::empty() && none[1]
        == seq![seq![5real]]);
    assert(super::holds(ins[0], 6) && super::holds(ins[1], 3) && super::holds(none[1], 1));
    assert(ConvShift::exact(w, ins) == Some(old.skip(3) + x));
    assert(old.skip(3) + x =~= seq![4real, 5real, 6real, 7real, 8real, 9real]);
    let state = first[1] * first[0];
    assert(state == 2 && first[0] == 1 && none[0].len() == 0 && none.len() == 2);
    let zeros = super::state_or_zeros(none[0], state);
    assert(zeros =~= seq![0real, 0real]);
    assert(super::state_fits(none[0], state) && super::holds(none[1], first[0]));
    assert(ConvShift::exact(first, none) is Some);
    assert(ConvShift::exact(first, none)->Some_0 == zeros.skip(first[0] as int) + none[1][0]);
    assert(ConvShift::exact(first, none)->Some_0 =~= seq![0real, 5real]);
}

/// The last inputs of the middle channel, from the state of `example_conv_shift`.
pub proof fn example_last_inputs()
    ensures
        last_inputs(seq![1real, 2real, 3real, 4real, 5real, 6real], seq![7real, 8real, 9real], 2, 1)
            == seq![2real, 5real, 8real],
{
    assert(last_inputs(
        seq![1real, 2real, 3real, 4real, 5real, 6real],
        seq![7real, 8real, 9real],
        2,
        1,
    ) =~= seq![2real, 5real, 8real]);
}

/// **The oldest input has the first weight**: a channel that holds 1 and takes in 10, with weights
/// 2 and 3, gives the activation of `2 + 30`. At a first step it gives the activation of 30.
pub proof fn example_conv_step()
    ensures
        ConvStep::exact(
            seq![1, 1, 0],
            seq![seq![seq![1real]], seq![seq![10real]], seq![seq![2real, 3real]]],
        ) == Some(seq![silu(32real)]),
        ConvStep::exact(
            seq![1, 1, 0],
            seq![Seq::empty(), seq![seq![10real]], seq![seq![2real, 3real]]],
        ) == Some(seq![silu(30real)]),
{
    reveal(conv_step_exact);
    let sizes: Seq<nat> = seq![1, 1, 0];
    let (x, w) = (seq![10real], seq![2real, 3real]);
    assert(1nat * 1nat == 1 && 1nat * (1nat + 1nat) == 2) by (compute);
    lemma_count(sizes[1], sizes[0], 1, 1);
    lemma_count(sizes[0], sizes[1] + 1, 1, 2);
    lemma_only_row(w);
    let zeros = super::state_or_zeros(Seq::empty(), 1);
    assert(zeros.len() == 1 && zeros[0] == 0real);
    assert forall|old: Tensor| old.len() == 1 implies xdot(#[trigger] last_inputs(old, x, 1, 0), w)
        == old[0] * 2real + 30real by {
        let v = last_inputs(old, x, 1, 0);
        lemma_count(0, x.len(), 0, 1);
        assert(v =~= seq![old[0], 10real]);
        lemma_product(v[0], w[0], old[0], 2real);
        lemma_product(v[1], w[1], 10real, 3real);
        lemma_dot_two(v, w, old[0] * 2real, 30real);
    }
    assert(xdot(last_inputs(seq![1real], x, 1, 0), w) == 32real);
    assert(xdot(last_inputs(zeros, x, 1, 0), w) == 30real);
    assert(ConvStep::exact(sizes, seq![seq![seq![1real]], seq![x], seq![w]])->Some_0 =~= seq![
        silu(32real),
    ]);
    assert(ConvStep::exact(sizes, seq![Seq::empty(), seq![x], seq![w]])->Some_0 =~= seq![
        silu(30real),
    ]);
}

/// The key `1, 0` with an epsilon of 3 has length 2, so it is normalized to `1/2, 0`.
proof fn lemma_half_key()
    ensures
        unit_length(seq![1real, 0real], 3real) == seq![1real / 2real, 0real],
{
    reveal(unit_length);
    let k = seq![1real, 0real];
    lemma_product(k[0], k[0], 1real, 1real);
    lemma_product(k[1], k[1], 0real, 0real);
    lemma_dot_two(k, k, 1real, 0real);
    lemma_root_of_four();
    lemma_quotient(k[0], root(2, xdot(k, k) + 3real)->Some_0, 1real, 2real);
    lemma_quotient(k[1], root(2, xdot(k, k) + 3real)->Some_0, 0real, 2real);
    assert(unit_length(k, 3real) =~= seq![1real / 2real, 0real]);
}

/// **One token of the rule**: a matrix of one row, `2, 1`, and a key `1, 0` that is normalized to
/// `1/2, 0`. The row read with the key gives 1, so the decayed row gives `keep` and differs from
/// the value 1 by `1 - keep`.
pub proof fn example_gated_delta(b: real, a: real, a_log: real, bias: real)
    ensures
        ({
            let (keep, beta) = (decay(a, a_log, bias), sigmoid(b));
            GatedDelta::exact(
                seq![1, 1, 2, 1, 3, 1],
                seq![
                    seq![seq![2real, 1real]],
                    seq![seq![1real, 1real, 1real, 0real, 1real]],
                    seq![seq![b]],
                    seq![seq![a]],
                    seq![seq![a_log]],
                    seq![seq![bias]],
                ],
            ) == Some(seq![keep * 2real + beta * (1real - keep) * (1real / 2real), keep])
        }),
{
    reveal(gated_delta_exact);
    reveal(delta_matrix);
    let w: Seq<nat> = seq![1, 1, 2, 1, 3, 1];
    let ins = seq![
        seq![seq![2real, 1real]],
        seq![seq![1real, 1real, 1real, 0real, 1real]],
        seq![seq![b]],
        seq![seq![a]],
        seq![seq![a_log]],
        seq![seq![bias]],
    ];
    let z = delta_heads_of(w);
    let (keep, beta) = (decay(a, a_log, bias), sigmoid(b));
    let (s, x) = (ins[0][0], ins[1][0]);
    lemma_sizes(w, 1, 1, 2, 1, 3);
    lemma_only_row(s);
    let keys = x.subrange(2, 4);
    assert(keys =~= seq![1real, 0real]);
    lemma_only_row(keys);
    lemma_key_head(z, 0, 1, 1);
    lemma_half_key();
    let k = z.key_of(x, 0);
    assert(k == seq![1real / 2real, 0real]);
    let values = x.skip(4);
    assert(values =~= seq![1real]);
    lemma_only_row(values);
    let v = z.value_of(x, 0);
    assert(v == values);
    lemma_product(s[0], k[0], 2real, 1real / 2real);
    lemma_product(s[1], k[1], 1real, 0real);
    lemma_dot_two(s, k, 1real, 0real);
    let read = xdot(s, k);
    assert(read == 1real);
    let one = |e: nat| delta_row(row(s, z.key, e), v[e as int], k, keep, beta);
    let miss = v[0] - keep * read;
    lemma_product(keep, read, keep, 1real);
    lemma_product(beta, miss, beta, 1real - keep);
    lemma_product(beta * miss, k[0], beta * (1real - keep), 1real / 2real);
    lemma_product(beta * miss, k[1], beta * (1real - keep), 0real);
    lemma_product(keep, s[0], keep, 2real);
    lemma_product(keep, s[1], keep, 1real);
    let want = seq![keep * 2real + beta * (1real - keep) * (1real / 2real), keep];
    assert(one(0) =~= want);
    lemma_one_row(2, one);
    let old = super::state_or_zeros(ins[0], z.v_heads * z.matrix());
    assert(row(old, z.matrix(), 0) == s);
    assert(delta_matrix(z, s, v, k, keep, beta) == want);
    let t = GatedDelta::exact(w, ins)->Some_0;
    lemma_by_row_lens();
    assert(t =~= want) by {
        reveal(by_row);
        assert(0int / 2 == 0 && 1int / 2 == 0 && 0int % 2 == 0 && 1int % 2 == 1);
    }
}

/// The query `1, 0, 0, 0` with an epsilon of 3 has length 2, and a row of four read with it gives
/// half the row's first number.
proof fn lemma_half_query(s: Tensor)
    requires
        s.len() == 4,
    ensures
        unit_length(seq![1real, 0real, 0real, 0real], 3real) == seq![
            1real / 2real,
            0real,
            0real,
            0real,
        ],
        xdot(s, seq![1real / 2real, 0real, 0real, 0real]) == s[0] / 2real,
{
    reveal(unit_length);
    let (q, u) = (seq![1real, 0real, 0real, 0real], seq![1real / 2real, 0real, 0real, 0real]);
    lemma_product(q[0], q[0], 1real, 1real);
    lemma_dot_first(q, q);
    lemma_product(s[0], u[0], s[0], 1real / 2real);
    lemma_dot_first(s, u);
    lemma_root_of_four();
    assert(xdot(q, q) == 1real);
    assert forall|j: int| 0 <= j < 4 implies q[j] / root(2, xdot(q, q) + 3real)->Some_0
        == #[trigger] u[j] by {
        lemma_quotient(q[j], root(2, xdot(q, q) + 3real)->Some_0, q[j], 2real);
    }
    assert(unit_length(q, 3real) =~= u);
}

/// **Each row of the matrix gives one entry of the value**: from the two rows `4, 0, 0, 0` and
/// `8, 0, 0, 0` the query `1, 0, 0, 0` reads 1 and 2. It is normalized to `1/2, 0, 0, 0`, and the
/// result is divided by 2, the root of the key's size 4.
pub proof fn example_gated_delta_read()
    ensures
        GatedDeltaRead::exact(
            seq![1, 1, 4, 2, 3, 1, 0],
            seq![
                seq![seq![4real, 0real, 0real, 0real, 8real, 0real, 0real, 0real]],
                seq![seq![1real, 0real, 0real, 0real, 0real, 0real, 0real, 0real, 0real, 0real]],
            ],
        ) == Some(seq![1real, 2real]),
{
    reveal(gated_delta_read_exact);
    reveal(delta_read);
    let w: Seq<nat> = seq![1, 1, 4, 2, 3, 1, 0];
    let z = delta_heads_of(w);
    let s = seq![4real, 0real, 0real, 0real, 8real, 0real, 0real, 0real];
    let x = seq![1real, 0real, 0real, 0real, 0real, 0real, 0real, 0real, 0real, 0real];
    lemma_sizes(w, 1, 1, 4, 2, 3);
    lemma_key_head(z, 0, 1, 1);
    lemma_only_row(s);
    let queries = x.subrange(0, 4);
    assert(queries =~= seq![1real, 0real, 0real, 0real]);
    lemma_only_row(queries);
    lemma_row(s, 2, 4, 0);
    lemma_row(s, 2, 4, 1);
    lemma_half_query(row(s, 4, 0));
    lemma_half_query(row(s, 4, 1));
    lemma_root_of_four();
    let q = z.query(x, 0);
    lemma_quotient(xdot(row(s, 4, 0), q), root(2, 4real)->Some_0, 2real, 2real);
    lemma_quotient(xdot(row(s, 4, 1), q), root(2, 4real)->Some_0, 4real, 2real);
    assert(z.key as real == 4real);
    assert(delta_read(z, s, q) =~= seq![1real, 2real]);
    let ins = seq![seq![s], seq![x]];
    lemma_one_row(2, |h: nat| delta_read(z, row(ins[0][0], z.matrix(), h), z.query(ins[1][0], h)));
}

/// **Neighbouring value heads share a key head**: of four value heads the first two use query and
/// key head 0, the last two head 1.
pub proof fn example_key_heads()
    ensures
        ({
            let z = delta_heads_of(seq![2, 4, 1, 1, 1, 1]);
            z.key_head(0) == 0 && z.key_head(1) == 0 && z.key_head(2) == 1 && z.key_head(3) == 1
        }),
{
    let z = delta_heads_of(seq![2, 4, 1, 1, 1, 1]);
    lemma_key_head(z, 0, 2, 4);
    lemma_key_head(z, 1, 2, 4);
    lemma_key_head(z, 2, 2, 4);
    lemma_key_head(z, 3, 2, 4);
}

} // verus!
