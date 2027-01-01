//! **The `FirstLargest` op** (`coral/first-largest`): the first index of the largest of a row of
//! logits. Its one input is the row, of `vocab` values, and its output is one token of the
//! vocabulary.
//!
//! A drafter picks its draft tokens with it. It reads no sampling setting of a request, so it does
//! not replace [`Sample`](crate::sample::Sample): a token rule takes a client's tokens from that
//! operator alone. At temperature 0 the two agree (`lemma_first_largest_is_the_greedy_token`). It
//! leaves no choice open: only its exact value is accepted.
//!
//! The inputs are values, so a logit that is not finite is outside the op. vLLM's kernel for it
//! reads a NaN as minus infinity and still gives a token of the vocabulary, as its contract states.
use crate::sample::MAX_VOCAB;
#[cfg(verus_keep_ghost)]
use crate::sample::{
    first_max, lemma_first_max_is, lemma_first_max_range, lemma_sample_greedy, Sample,
    SETTINGS_WORDS,
};
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/first-largest`. Words: vocab. Input: the logits.
pub struct FirstLargest;

/// The value of `first-largest`: the first index of the largest logit in the one row that the op
/// reads.
pub closed spec fn first_largest_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if w.len() == 1 && 1 <= w[0] <= MAX_VOCAB && ins.len() == 1 && ins[0].len() == 1
        && ins[0][0].len() == w[0] {
        Some(seq![first_max(ins[0][0], w[0]) as real])
    } else {
        None
    }
}

impl Named for FirstLargest {
    closed spec fn id() -> Seq<char> {
        "coral/first-largest"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/first-largest"
    }
}

/// Its name, for a proof elsewhere that tells names apart.
pub proof fn lemma_first_largest_id()
    ensures
        FirstLargest::id() == "coral/first-largest"@,
{
}

impl OpSpec for FirstLargest {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xc0,
            0x04,
            0x20,
            0x74,
            0x09,
            0xe2,
            0x19,
            0x9e,
            0xac,
            0xae,
            0x2b,
            0xce,
            0xb1,
            0xb0,
            0xfa,
            0xe7,
            0x82,
            0xcc,
            0x94,
            0x75,
            0xed,
            0x12,
            0xf2,
            0x37,
            0xc6,
            0x9f,
            0xaa,
            0x3f,
            0x4d,
            0x00,
            0x82,
            0xe7,
        ]
    }

    closed spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 1 && 1 <= w[0] <= MAX_VOCAB
    }

    closed spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Discrete
    }

    closed spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        first_largest_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    /// One token, from a row of `vocab` logits.
    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() == 1 && 1 <= w[0] && w[0] <= MAX_VOCAB && lens.len() == 1 && lens[0] == w[0] {
            proof {
                let ins = seq![seq![zero_tensor(w@[0] as nat)]];
                reveal(one_each);
                assert(one_each(ins, lens@));
                assert(Self::exact(attr_words(w@), ins)->0.len() == 1);
            }
            Some(1)
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 1 && 1 <= w[0] && w[0] <= MAX_VOCAB {
            assert(attr_words(w@)[0] == w@[0] as nat);
            Some(OpKind::Discrete)
        } else {
            None
        }
    }
}

/// **The value is a token of the vocabulary**, for proofs outside this module, where the closed
/// specs cannot be unfolded.
pub proof fn lemma_first_largest_is_a_token_id(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: nat)
    requires
        FirstLargest::exact(w, ins) is Some,
    ensures
        t < w[0],
        FirstLargest::exact(w, ins) == Some(seq![t as real]),
{
    lemma_first_max_range(ins[0][0], w[0]);
    first_max(ins[0][0], w[0])
}

/// **At temperature 0 the request's sampled token is this one**: where the first largest logit is
/// at index `t`, the sampler and this operator both give `t`.
pub proof fn lemma_first_largest_is_the_greedy_token(l: Tensor, s: Tensor, p: Tensor, t: nat)
    requires
        t < l.len() <= MAX_VOCAB,
        s.len() == SETTINGS_WORDS && s[0] == 0real,
        p.len() == 1,
        forall|i: int| 0 <= i < t ==> #[trigger] l[i] < l[t as int],
        forall|i: int| 0 <= i < l.len() ==> #[trigger] l[i] <= l[t as int],
    ensures
        FirstLargest::exact(seq![l.len()], seq![seq![l]]) == Some(seq![t as real]),
        Sample::exact(seq![l.len()], seq![seq![l], seq![s], seq![p]]) == Some(seq![t as real]),
{
    lemma_first_max_is(l, l.len(), t);
    lemma_sample_greedy(l, s, p, t);
}

} // verus!
