//! Small examples of the operators of a mixture of experts, worked by hand. Each has a value that a
//! plausible wrong meaning does not give: the planted controls (`mut-expert-*` in
//! `config/planted-faults/`) claim what such a meaning would give.
#[cfg(verus_keep_ghost)]
use crate::copy::{is_whole, lemma_whole};
#[cfg(verus_keep_ghost)]
use crate::examples::{lemma_one_row, lemma_two_terms};
#[cfg(verus_keep_ghost)]
use crate::experts::choice::*;
#[cfg(verus_keep_ghost)]
use crate::experts::product::*;
#[cfg(verus_keep_ghost)]
use crate::experts::sum::*;
#[cfg(verus_keep_ghost)]
use crate::experts::weights::*;
#[cfg(verus_keep_ghost)]
use crate::experts::*;
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::linalg::{lemma_xmv, lemma_xwsum, xmv, xwsum};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_last, sum_range};
#[cfg(verus_keep_ghost)]
use coral_math::vector::{lemma_quotient_multiple, softmax, softmax_den};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- expert-choice
/// Three experts of one group, two taken, ranked by the logistic function plus a bias.
pub closed spec fn three() -> Seq<nat> {
    seq![3nat, 2nat, 1nat, 1nat, 1nat]
}

/// Equal logits, so the biases rank alone.
pub closed spec fn biased(bias: Seq<real>) -> Seq<Seq<Tensor>> {
    seq![seq![seq![0real, 0real, 0real]], seq![bias]]
}

/// When the operator accepts the experts `a` and `b` as the two best of three.
proof fn lemma_two_of_three(bias: Seq<real>, a: int, b: int)
    requires
        bias.len() == 3,
    ensures
        acceptable::<ExpertChoice>(three(), biased(bias), held(seq![a, b])) <==> {
            &&& 0 <= a < 3 && 0 <= b < 3 && a != b
            &&& forall|e: int|
                0 <= e < 3 && e != a && e != b ==> bias[a] + 1real / 32768real >= #[trigger] bias[e]
                    && bias[b] + 1real / 32768real >= bias[e]
        },
{
    let (w, ins, ids) = (three(), biased(bias), seq![a, b]);
    reveal(single);
    assert(choice_fits(w, ins)) by {
        reveal(choice_fits);
        assert forall|k: int| 0 <= k < 1 + w[2] implies (#[trigger] ins[k])[0].len() == w[0] by {
            assert(k == 0 || k == 1);
        }
    }
    assert(3int % 1int == 0 && 3int / 1int == 3);
    assert(ExpertChoice::wf(w));
    lemma_one_group_choice_within_slack(w, ins, ids);
    let (s, h) = (ranking(w, ins), 2real * choice_slack());
    assert(h == 1real / 32768real);
    let c = 1real / (1real + exp(-0real));
    assert forall|e: int| 0 <= e < 3 implies #[trigger] s[e] == c + bias[e] by {
        assert(ins[0][0][e] == 0real);
    }
    reveal(within_slack);
    reveal(distinct_below);
    assert(ids[0] == a && ids[1] == b);
    assert forall|e: int| #[trigger] ids.contains(e) <==> e == a || e == b by {
        assert(ids[0] == a && ids[1] == b);
    }
    if within_slack(s, ids, 2) {
        assert forall|e: int| 0 <= e < 3 && e != a && e != b implies bias[a] + h
            >= #[trigger] bias[e] && bias[b] + h >= bias[e] by {
            assert(!ids.contains(e));
            assert(s[ids[0]] + h >= s[e] && s[ids[1]] + h >= s[e]);
        }
    }
}

/// With biases 2, 1 and 0 the experts 0 and 1 are accepted, in either order. Refused are the worst
/// expert in place of the second best, one expert twice, and a number that names no expert.
pub proof fn example_expert_choice()
    ensures
        acceptable::<ExpertChoice>(
            three(),
            biased(seq![2real, 1real, 0real]),
            held(seq![0int, 1int]),
        ),
        acceptable::<ExpertChoice>(
            three(),
            biased(seq![2real, 1real, 0real]),
            held(seq![1int, 0int]),
        ),
        !acceptable::<ExpertChoice>(
            three(),
            biased(seq![2real, 1real, 0real]),
            held(seq![0int, 2int]),
        ),
        !acceptable::<ExpertChoice>(
            three(),
            biased(seq![2real, 1real, 0real]),
            held(seq![0int, 0int]),
        ),
        !acceptable::<ExpertChoice>(
            three(),
            biased(seq![2real, 1real, 0real]),
            held(seq![0int, 3int]),
        ),
{
    let bias = seq![2real, 1real, 0real];
    lemma_two_of_three(bias, 0, 1);
    lemma_two_of_three(bias, 1, 0);
    lemma_two_of_three(bias, 0, 2);
    assert(!(bias[2] + 1real / 32768real >= bias[1]));
    lemma_two_of_three(bias, 0, 0);
    lemma_two_of_three(bias, 0, 3);
}

/// **The edge of the slack**: an expert that scores `2^-15` less than the one it stands in for is
/// accepted, and one that scores `2^-14` less is refused.
pub proof fn example_choice_slack()
    ensures
        acceptable::<ExpertChoice>(
            three(),
            biased(seq![1real, 1real / 32768real, 0real]),
            held(seq![0int, 2int]),
        ),
        !acceptable::<ExpertChoice>(
            three(),
            biased(seq![1real, 2real / 32768real, 0real]),
            held(seq![0int, 2int]),
        ),
{
    let (near, far) = (
        seq![1real, 1real / 32768real, 0real],
        seq![1real, 2real / 32768real, 0real],
    );
    lemma_two_of_three(near, 0, 2);
    lemma_two_of_three(far, 0, 2);
    assert(!(far[2] + 1real / 32768real >= far[1]));
}

/// Four experts in two groups, of which one group stays and one expert is taken.
pub closed spec fn paired() -> Seq<nat> {
    seq![4nat, 1nat, 1nat, 2nat, 1nat]
}

/// Equal logits, so the biases rank alone.
pub closed spec fn biased_pairs(bias: Seq<real>) -> Seq<Seq<Tensor>> {
    seq![seq![seq![0real, 0real, 0real, 0real]], seq![bias]]
}

/// Expert 0 cannot be taken where the sum of the other group's two scores exceeds twice its own by
/// over `2^-14`. By any scores that take expert 0, expert 1 of the same group scores no more than
/// it, whatever the exact score of expert 1 is, so the group's sum is at most twice the score of
/// expert 0.
proof fn lemma_group_left_out(bias: Seq<real>)
    requires
        bias.len() == 4,
        2real * bias[0] + 4real / 65536real < bias[2] + bias[3],
    ensures
        !acceptable::<ExpertChoice>(paired(), biased_pairs(bias), held(seq![0int])),
{
    let (w, ins, out) = (paired(), biased_pairs(bias), held(seq![0int]));
    if acceptable::<ExpertChoice>(w, ins, out) {
        reveal(choice_accepts);
        let s = ranking(w, ins);
        let (t, kept, ids) = choose|t: Tensor, kept: Seq<int>, ids: Seq<int>| #[trigger]
            best_experts(w, t, kept, ids) && close_scores(s, t) && out == held(ids);
        reveal(close_scores);
        reveal(best_experts);
        reveal(distinct_below);
        assert(4int / 2int == 2 && 0int / 2int == 0 && 1int / 2int == 0 && 2int / 2int == 1 && 3int
            / 2int == 1);
        let c = 1real / (1real + exp(-0real));
        assert forall|e: int| 0 <= e < 4 implies #[trigger] s[e] == c + bias[e] by {
            assert(ins[0][0][e] == 0real);
        }
        assert(held(ids).len() == ids.len() && held(ids)[0] == 0real);
        assert(ids[0] == 0);
        assert(kept.contains(ids[0] / 2int));
        assert(kept[0] == 0);
        assert(!kept.contains(1));
        assert(group_leads(t, 2, 0, 1));
        reveal(group_leads);
        let (a, b) = choose|a: int, b: int| #[trigger]
            pair_in(2, 0, a, b) && forall|c: int, d: int| #[trigger]
                pair_in(2, 1, c, d) ==> t[a] + t[b] >= t[c] + t[d];
        assert(pair_in(2, 1, 2, 3));
        assert((a == 0 && b == 1) || (a == 1 && b == 0));
        assert(kept.contains(1int / 2int) && !ids.contains(1));
        assert(t[ids[0]] >= t[1]);
        assert(t[0] <= s[0] + choice_slack() && t[2] >= s[2] - choice_slack() && t[3] >= s[3]
            - choice_slack());
    }
}

/// **The groups are ranked with the bias, and by the same scores as the experts.** The first biases
/// put the other group ahead, which the logits alone would not. With the second biases each margin
/// holds by itself: the groups' sums lie 3.5 slacks apart, where 4 are allowed, and the two experts
/// 1.5, where 2 are. But no single set of scores within the slack does both.
pub proof fn example_group_choice()
    ensures
        !acceptable::<ExpertChoice>(
            paired(),
            biased_pairs(seq![0real, 0real, 1real, 1real]),
            held(seq![0int]),
        ),
        !acceptable::<ExpertChoice>(
            paired(),
            biased_pairs(seq![0real, 3real / 131072real, 5real / 131072real, 5real / 131072real]),
            held(seq![0int]),
        ),
{
    lemma_group_left_out(seq![0real, 0real, 1real, 1real]);
    lemma_group_left_out(seq![0real, 3real / 131072real, 5real / 131072real, 5real / 131072real]);
}

// ---------------------------------------------------------------- expert-weights
/// The softmax of three equal logits is a third for each.
proof fn lemma_thirds(z: Tensor)
    requires
        z == seq![0real, 0real, 0real],
    ensures
        forall|i: int| 0 <= i < 3 ==> #[trigger] softmax(z)[i] == 1real / 3real,
{
    let t = Seq::new(3, |j: int| exp(z[j]));
    let (f, c) = (|j: int| t[j], exp(0real));
    axiom_exp_pos(0real);
    lemma_two_terms(f);
    lemma_sum_range_last(f, 0, 3);
    assert(t =~= Seq::new(z.len(), |j: int| exp(z[j])));
    assert(softmax_den(z) == c + c + c);
    lemma_quotient_multiple(1real / 3real, c + c + c);
    assert((1real / 3real) * (c + c + c) == c);
}

/// Three equal logits, with the experts 2 and 0 taken.
pub closed spec fn level_picks() -> Seq<Seq<Tensor>> {
    seq![seq![seq![0real, 0real, 0real]], seq![seq![2real, 0real]]]
}

/// Two of three equal experts with the factor 5/2: 5/4 each where the weights are normalized, 5/6
/// each where they are not.
pub proof fn example_expert_weights()
    ensures
        ExpertWeights::exact(seq![3, 2, 0, 1, 5, 2, 0], level_picks()) == Some(
            seq![5real / 4real, 5real / 4real],
        ),
        ExpertWeights::exact(seq![3, 2, 0, 0, 5, 2, 0], level_picks()) == Some(
            seq![5real / 6real, 5real / 6real],
        ),
{
    let ins = level_picks();
    let (on, off) = (
        seq![3nat, 2nat, 0nat, 1nat, 5nat, 2nat, 0nat],
        seq![3nat, 2nat, 0nat, 0nat, 5nat, 2nat, 0nat],
    );
    reveal(single);
    reveal(expert_weights_exact);
    lemma_thirds(ins[0][0]);
    lemma_ids(ins[1][0], 2, 0, 3);
    let third = 1real / 3real;
    let v = seq![third, third];
    assert(chosen_scores(on, ins) =~= v);
    assert(chosen_scores(off, ins) =~= v);
    lemma_two_terms(|j: int| v[j]);
    assert(coral_math::sum::sum(v) == third + third);
    assert((5real / 2real) * (1real / 3real) / (1real / 3real + 1real / 3real) == 5real / 4real);
    assert((5real / 2real) * (1real / 3real) / 1real == 5real / 6real);
    assert(expert_weights_exact(on, ins)->Some_0 =~= seq![5real / 4real, 5real / 4real]);
    assert(expert_weights_exact(off, ins)->Some_0 =~= seq![5real / 6real, 5real / 6real]);
}

/// Two whole numbers from 0 up to, but not including, `n` name experts.
proof fn lemma_ids(ids: Tensor, a: int, b: int, n: nat)
    requires
        ids.len() == 2 && ids[0] == a as real && ids[1] == b as real,
        0 <= a < n && 0 <= b < n,
    ensures
        names_experts(ids, n),
        ids[0].floor() == a && ids[1].floor() == b,
{
    lemma_whole(ids[0], a);
    lemma_whole(ids[1], b);
    reveal(names_experts);
}

// ---------------------------------------------------------------- expert-product
/// The matrices of three experts, `[1, 0]`, `[0, 1]` and `[1, 1]`, with one output each.
pub closed spec fn blocks() -> Tensor {
    seq![1real, 0real, 0real, 1real, 1real, 1real]
}

/// The product of a matrix with one row of two elements and a vector of two.
proof fn lemma_one_output(m: Tensor, x: Tensor)
    requires
        m.len() == 2 && x.len() == 2,
    ensures
        xmv(m, 1, 2, x) == seq![m[0] * x[0] + m[1] * x[1]],
{
    lemma_xmv(m, 1, 2, x, 0);
    lemma_two_terms(|j: int| m[0nat * 2nat + j] * x[j]);
    assert(xmv(m, 1, 2, x) =~= seq![m[0] * x[0] + m[1] * x[1]]);
}

/// `by_row` with two rows of one element each.
proof fn lemma_two_rows(f: spec_fn(nat) -> Tensor, a: real, b: real)
    requires
        f(0) == seq![a] && f(1) == seq![b],
    ensures
        by_row(2, 1, f) == seq![a, b],
{
    lemma_by_row_len(2, 1, f);
    lemma_by_row_at(2, 1, f, 0, 0);
    lemma_by_row_at(2, 1, f, 1, 0);
    assert(by_row(2, 1, f) =~= seq![a, b]);
}

/// One row `[1, 2]`, which takes the experts 1 and 2.
pub closed spec fn one_row() -> Seq<Seq<Tensor>> {
    seq![seq![seq![1real, 2real]], seq![seq![1real, 2real]], seq![blocks()]]
}

/// The row `[1, 2]` times the matrices of the experts 1 and 2 is `[2]` and `[3]`. Those of the
/// experts 0 and 1 would give `[1]` and `[2]`.
pub proof fn example_expert_product()
    ensures
        ExpertProduct::exact(seq![3, 2, 2, 1, 0, 0, 3, 1, 0], one_row()) == Some(
            seq![2real, 3real],
        ),
{
    let (w, ins) = (seq![3nat, 2nat, 2nat, 1nat, 0nat, 0nat, 3nat, 1nat, 0nat], one_row());
    let (x, m) = (ins[0][0], blocks());
    reveal(single);
    reveal(expert_product_exact);
    lemma_ids(ins[1][0], 1, 2, 3);
    assert(product_fits(w, ins)) by {
        reveal(product_fits);
        assert(3int / 1int == 3);
    }
    crate::examples::lemma_only_row(x, 2);
    lemma_row(m, 3, 2, 1);
    lemma_row(m, 3, 2, 2);
    assert(3int / 1int == 3 && 1int / 3int == 0 && 1int % 3int == 1 && 2int / 3int == 0 && 2int
        % 3int == 2);
    assert(row(x, 2, 0) =~= x && row(m, 2, 1) =~= seq![0real, 1real] && row(m, 2, 2) =~= seq![
        1real,
        1real,
    ]);
    lemma_one_output(row(m, 2, 1), x);
    lemma_one_output(row(m, 2, 2), x);
    let f = |j: nat| expert_row(w, ins, j);
    assert(f(0) == seq![2real] && f(1) == seq![3real]);
    lemma_two_rows(f, 2real, 3real);
}

/// A row of its own for each of the taken experts 0 and 2, and the matrices of the experts 1 and 2.
pub closed spec fn own_rows() -> Seq<Seq<Tensor>> {
    seq![
        seq![seq![1real, 2real, 3real, 4real]],
        seq![seq![0real, 2real]],
        seq![seq![0real, 1real]],
        seq![seq![1real, 1real]],
    ]
}

/// Each taken expert has a row of its own, `[1, 2]` and `[3, 4]`, on a GPU that holds the experts 1
/// and 2 of three, the matrix of each in an input of its own. Expert 0 is not on this GPU and gives
/// zeros, and expert 2 gives `[7]`.
pub proof fn example_expert_product_own()
    ensures
        ExpertProduct::exact(seq![3, 2, 2, 1, 1, 1, 2, 2, 0], own_rows()) == Some(
            seq![0real, 7real],
        ),
{
    let (w, ins) = (seq![3nat, 2nat, 2nat, 1nat, 1nat, 1nat, 2nat, 2nat, 0nat], own_rows());
    let (x, m) = (ins[0][0], ins[3][0]);
    reveal(single);
    reveal(expert_product_exact);
    lemma_ids(ins[1][0], 0, 2, 3);
    assert(product_fits(w, ins)) by {
        reveal(product_fits);
        assert(2int / 2int == 1);
        assert forall|k: int| 2 <= k < ins.len() implies (#[trigger] ins[k])[0].len() == part_size(
            w,
        ) * (w[3] * w[2]) by {
            assert(k == 2 || k == 3);
        }
    }
    lemma_row(x, 2, 2, 1);
    crate::examples::lemma_only_row(m, 2);
    assert(2int / 2int == 1 && 1int / 1int == 1 && 1int % 1int == 0);
    assert(row(x, 2, 1) =~= seq![3real, 4real] && row(m, 2, 0) =~= m);
    lemma_one_output(m, row(x, 2, 1));
    let f = |j: nat| expert_row(w, ins, j);
    assert(f(0) =~= seq![0real] && f(1) == seq![7real]);
    lemma_two_rows(f, 0real, 7real);
}

// ---------------------------------------------------------------- expert-sum
/// Two weights and two rows.
pub closed spec fn two_results() -> Seq<Seq<Tensor>> {
    seq![seq![seq![2real, 3real]], seq![seq![1real, 10real, 100real, 1000real]]]
}

/// `2 [1, 10] + 3 [100, 1000]` is `[302, 3020]`.
pub proof fn example_expert_sum()
    ensures
        ExpertSum::exact(seq![2, 2, 0], two_results()) == Some(seq![302real, 3020real]),
{
    let ins = two_results();
    let (p, v) = (ins[0][0], ins[1][0]);
    reveal(single);
    reveal(expert_sum_exact);
    lemma_xwsum(p, v, 2, 0);
    lemma_xwsum(p, v, 2, 1);
    lemma_two_terms(|j: int| p[j] * v[j * 2nat + 0nat]);
    lemma_two_terms(|j: int| p[j] * v[j * 2nat + 1nat]);
    assert(xwsum(p, v, 2) =~= seq![302real, 3020real]);
}

} // verus!
