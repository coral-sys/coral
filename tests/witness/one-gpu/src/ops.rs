//! **What the two kernels' ops say of the run's values** (`unit_runs::ops_relate`), at the rows of
//! the deployment: the lookup of token 1 gives `[1, 0]` and of token 0 `[0, 1]`; and the sampler,
//! at settings 0, picks the first largest of them, 0 and 1. One text for the examples whose words
//! are the leaves', over the steps that their `run` names.
#[cfg(verus_keep_ghost)]
use {
    coral_math::index::row,
    coral_op_dense::copy::{lookup_exact, table_row},
    coral_op_dense::places::{by_row, single},
    coral_op_dense::sample::{lemma_sample_greedy, lemma_sample_wf, Sample},
    coral_graph_ir::plugin::op::{acceptable, lemma_exact_acceptable},
    coral_spec::model::eval::Tensor,
    super::run::*,
    super::unit_runs::*,
    super::world::*,
    vstd::arithmetic::div_mod::{lemma_basic_div, lemma_small_mod},
};
use vstd::prelude::*;

verus! {

/// The table's four numbers: word 0's row is `[0, 1]`, word 1's is `[1, 0]`.
pub open spec fn table_is(t: Tensor) -> bool {
    t == seq![0real, 1real, 1real, 0real]
}

/// The row of the table for the word `n`.
pub open spec fn row_of(n: nat) -> Tensor {
    if n == 0 {
        seq![0real, 1real]
    } else {
        seq![1real, 0real]
    }
}

/// **The lookup of word `n` gives its row**, of whichever step the word is.
pub proof fn lemma_row_of(n: nat, x: Tensor, t: Tensor)
    requires
        n < 2 && x == seq![n as real] && table_is(t),
    ensures
        lookup_exact(seq![1nat, 2, 2], seq![seq![x], seq![t]]) == Some(row_of(n)),
{
    let w = seq![1nat, 2, 2];
    let ins = seq![seq![x], seq![t]];
    assert(x[0].floor() == n);
    assert(single(ins, 2)) by {
        reveal(single);
    }
    let (places, rows, width) = (1nat, 2nat, 2nat);
    assert(w[0] == places && w[1] == rows && w[2] == width);
    reveal(by_row);
    reveal(row);
    let f = |p: nat| table_row(t, rows, width, x[p as int]);
    let got = by_row(places, width, f);
    assert forall|i: int| 0 <= i < 2 implies #[trigger] got[i] == row_of(n)[i] by {
        lemma_basic_div(i, width as int);
        lemma_small_mod(i as nat, width);
        assert(got[i] == f((i / width as int) as nat)[i % width as int]);
        assert(got[i] == f(0)[i]);
        assert(f(0) == row(t, width, n));
        assert(f(0)[i] == t[2 * n + i]);
    }
    assert(got =~= row_of(n));
    reveal(lookup_exact);
}

/// **The sampler picks the other token from token `n`'s row**, at temperature 0 (the first
/// setting), whatever the seed, and at any place `p`: the row's first largest number stands there.
pub proof fn lemma_pick_of(n: nat, s: Tensor, p: Tensor)
    requires
        n < 2 && s.len() == 7 && s[0] == 0real && p.len() == 1,
    ensures
        acceptable::<Sample>(
            seq![2nat],
            seq![seq![row_of(n)], seq![s], seq![p]],
            seq![(1 - n) as real],
        ),
{
    let (l, t) = (row_of(n), (1 - n) as nat);
    lemma_sample_greedy(l, s, p, t);
    lemma_sample_wf(seq![2nat]);
    assert(seq![l.len()] =~= seq![2nat]);
    lemma_exact_acceptable::<Sample>(seq![2nat], seq![seq![l], seq![s], seq![p]], seq![t as real]);
}

/// The row of the table for the word of step `s`.
pub proof fn lemma_logits(s: nat)
    requires
        1 <= s < n_steps(),
    ensures
        lookup_exact(
            seq![1nat, 2, 2],
            seq![seq![run_ingress()[value_at(s, 0)]], seq![table_numbers()]],
        ) == Some(logits_of(s)),
{
    let x = run_ingress()[value_at(s, 0)];
    let n = x[0].floor() as nat;
    assert(x =~= seq![n as real]);
    assert(logits_of(s) =~= row_of(n));
    lemma_row_of(n, x, table_numbers());
}

/// The token of step `s` is the first largest of that row.
pub proof fn lemma_token(s: nat)
    requires
        1 <= s < n_steps(),
    ensures
        acceptable::<Sample>(
            seq![2nat],
            seq![
                seq![logits_of(s)],
                seq![run_ingress()[value_at(s, 2)]],
                seq![run_ingress()[value_at(s, 1)]],
            ],
            token_of(s),
        ),
{
    let n = run_ingress()[value_at(s, 0)][0].floor() as nat;
    lemma_pick_of(n, run_ingress()[value_at(s, 2)], run_ingress()[value_at(s, 1)]);
    assert(logits_of(s) =~= row_of(n) && seq![(1 - n) as real] =~= token_of(s));
}

} // verus!
