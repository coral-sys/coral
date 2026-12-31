//! **What the two kernels' ops say of the run's values** (`unit_runs::ops_relate`), at the rows of
//! the deployment: `feed-word` gives the leaf's word 0 in record 1, and in record 2 the output of
//! the step before, 1, whatever the leaf holds; the lookup of token 0 gives `[0, 1]` and of token 1
//! `[1, 0]`; and the sampler, at settings 0, picks the first largest of them, 1 and 0.
#[cfg(verus_keep_ghost)]
use {
    coral_math::index::row,
    coral_op_dense::copy::{lookup_exact, table_row},
    coral_op_dense::feed_token::{legal_word, FeedToken},
    coral_op_dense::places::{by_row, single},
    coral_op_dense::sample::{lemma_sample_greedy, lemma_sample_wf, Sample},
    coral_graph_ir::plugin::op::{acceptable, lemma_exact_acceptable},
    super::unit_runs::*,
    super::world::*,
    vstd::arithmetic::div_mod::{lemma_basic_div, lemma_small_mod},
};
use vstd::prelude::*;

verus! {

/// The token that record `k` computes on: the leaf's where the row takes none on the GPU, else the
/// output of the step before.
pub proof fn lemma_word(k: nat)
    requires
        k == 1 || k == 2,
    ensures
        acceptable::<FeedToken>(
            seq![2nat],
            seq![seq![run_ingress()[value_at(k, 0)]], fed_tokens(k)],
            word_of(k),
        ),
{
    let t = word_of(k);
    assert(0real.floor() == 0 && 1real.floor() == 1);
    assert(legal_word(2, t));
    if k == 1 {
        assert(run_ingress()[value_at(k, 0)] == t);
    } else {
        assert(fed_tokens(k)[0] == t);
    }
}

/// The row of the table for that word.
pub proof fn lemma_logits(k: nat)
    requires
        k == 1 || k == 2,
    ensures
        lookup_exact(seq![1nat, 2, 2], seq![seq![word_of(k)], seq![table_numbers()]]) == Some(
            logits_of(k),
        ),
{
    let (w, x, t) = (seq![1nat, 2, 2], word_of(k), table_numbers());
    let ins = seq![seq![x], seq![t]];
    let n = k - 1;
    assert(x =~= seq![n as real]);
    assert(x[0].floor() == n);
    assert(single(ins, 2)) by {
        reveal(single);
    }
    let (places, rows, width) = (1nat, 2nat, 2nat);
    let r = n as nat;
    assert(w[0] == places && w[1] == rows && w[2] == width);
    reveal(by_row);
    reveal(row);
    let f = |p: nat| table_row(t, rows, width, x[p as int]);
    let got = by_row(places, width, f);
    assert forall|i: int| 0 <= i < 2 implies #[trigger] got[i] == logits_of(k)[i] by {
        lemma_basic_div(i, width as int);
        lemma_small_mod(i as nat, width);
        assert(got[i] == f((i / width as int) as nat)[i % width as int]);
        assert(got[i] == f(0)[i]);
        assert(f(0) == row(t, width, r));
        assert(f(0)[i] == t[2 * r + i]);
    }
    assert(got =~= logits_of(k));
    reveal(lookup_exact);
}

/// The token of record `k` is the first largest of that row.
pub proof fn lemma_token(k: nat)
    requires
        k == 1 || k == 2,
    ensures
        acceptable::<Sample>(
            seq![2nat],
            seq![
                seq![logits_of(k)],
                seq![run_ingress()[value_at(k, 2)]],
                seq![run_ingress()[value_at(k, 1)]],
            ],
            token_of(k),
        ),
{
    let (l, s, p, t) = (
        logits_of(k),
        run_ingress()[value_at(k, 2)],
        run_ingress()[value_at(k, 1)],
        (2 - k) as nat,
    );
    lemma_sample_greedy(l, s, p, t);
    lemma_sample_wf(seq![2nat]);
    assert(seq![t as real] =~= token_of(k));
    assert(seq![l.len()] =~= seq![2nat]);
    lemma_exact_acceptable::<Sample>(seq![2nat], seq![seq![l], seq![s], seq![p]], token_of(k));
}

} // verus!
