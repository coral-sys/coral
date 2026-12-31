//! **The `FeedToken` op** (`coral/feed-word`): the one token that a step takes as input. Its inputs
//! are the token that the host put into the step's input leaf, and the output of the step before if
//! the step reads that on the device: one tensor or none. Its value is that output if there is one,
//! else the leaf's token.
//!
//! The value is always a token of the vocabulary, whatever the inputs hold: token 0 replaces
//! anything that is not a whole number from 0 to `vocab - 1`. A sampler writes a negative number
//! when it made no choice, and only the device has seen that number when the next step starts, so
//! nothing else keeps it from the embedding's table.
//!
//! The op makes no choice: its value is exact, so two GPUs that each compute it from the same
//! inputs have the same token. Its kind is therefore `Continuous`, which a certificate may
//! replicate on other GPUs.
use crate::sample::MAX_VOCAB;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/feed-word`. Words: vocab. Inputs: the leaf's token; no output or one output of the step
/// before.
pub struct FeedToken;

/// The number in the input leaf of a step that takes the output of the step before it: the bytes
/// `ff ff ff 7f`. The op does not read the leaf then. A request's rows are u32 and the leaf's
/// staged words i32, and these bytes are the same number in both, so a session makes such a row
/// like any other; four bytes of ones would be two different numbers. The number is no token: a
/// vocabulary has at most [`MAX_VOCAB`].
pub const FEED_FILLER: u32 = 0x7fff_ffff;

/// `t` is one token of a vocabulary of `vocab`: a whole number from 0 to `vocab - 1`.
// verus-lint: allow(no-new-open-spec): the meaning of `feed-word`; the rules read it as stated
pub open spec fn legal_word(vocab: nat, t: Tensor) -> bool {
    t.len() == 1 && t[0] == t[0].floor() as real && 0 <= t[0].floor() < vocab
}

/// `t` if it is one token of the vocabulary, else token 0.
// verus-lint: allow(no-new-open-spec): the meaning of `feed-word`; the rules read it as stated
pub open spec fn legal_or_zero(vocab: nat, t: Tensor) -> Tensor {
    if legal_word(vocab, t) {
        t
    } else {
        seq![0real]
    }
}

/// The value of `feed-word`: the output of the step before if it is given, else the leaf's token,
/// made legal.
// verus-lint: allow(no-new-open-spec): the meaning of `feed-word`; the rules read it as stated
pub open spec fn feed_word_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if ins.len() == 2 && ins[0].len() == 1 && ins[1].len() <= 1 {
        Some(
            legal_or_zero(
                w[0],
                if ins[1].len() == 1 {
                    ins[1][0]
                } else {
                    ins[0][0]
                },
            ),
        )
    } else {
        None
    }
}

impl Named for FeedToken {
    open spec fn id() -> Seq<char> {
        "coral/feed-word"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/feed-word"
    }
}

impl OpSpec for FeedToken {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x67,
            0x9f,
            0x6d,
            0x54,
            0xad,
            0xf1,
            0x58,
            0xfd,
            0x81,
            0x10,
            0x36,
            0xd4,
            0x67,
            0x62,
            0xdb,
            0xf8,
            0x19,
            0x29,
            0xac,
            0x79,
            0x1a,
            0x9b,
            0x4d,
            0xc4,
            0xa1,
            0x01,
            0xab,
            0x7c,
            0xb3,
            0x86,
            0xfa,
            0xeb,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 1 && 1 <= w[0] <= MAX_VOCAB
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        feed_word_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    /// One token, from one token an input. The output of the step before may be absent: the length
    /// is the same.
    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() == 1 && 1 <= w[0] && w[0] <= MAX_VOCAB && lens.len() == 2 && lens[0] == 1
            && lens[1] == 1 {
            proof {
                let ins = seq![seq![seq![0real]], seq![seq![0real]]];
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
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **The value is a token of the vocabulary, whatever the inputs hold.**
pub proof fn lemma_feed_token_legal(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        FeedToken::wf(w),
        FeedToken::exact(w, ins) is Some,
    ensures
        legal_word(w[0], FeedToken::exact(w, ins)->0),
{
    assert(0real.floor() == 0);
}

/// **When the output of the step before is given, the leaf's token has no effect.**
pub proof fn lemma_leaf_ignored(w: Seq<nat>, a: Seq<Seq<Tensor>>, b: Seq<Seq<Tensor>>)
    requires
        a.len() == 2 && a[0].len() == 1,
        b.len() == 2 && b[0].len() == 1,
        a[1] == b[1] && a[1].len() == 1,
    ensures
        FeedToken::exact(w, a) == FeedToken::exact(w, b),
{
}

/// Over a vocabulary of 10, with -1 in the leaf: the output 7 of the step before gives 7, its
/// output -2 gives token 0, and with no output the leaf's -1 gives token 0. A leaf that holds 4
/// gives 4 when there is no output.
pub proof fn example_feed_token()
    ensures
        FeedToken::exact(seq![10], seq![seq![seq![-1real]], seq![seq![7real]]]) == Some(
            seq![7real],
        ),
        FeedToken::exact(seq![10], seq![seq![seq![-1real]], seq![seq![-2real]]]) == Some(
            seq![0real],
        ),
        FeedToken::exact(seq![10], seq![seq![seq![-1real]], seq![]]) == Some(seq![0real]),
        FeedToken::exact(seq![10], seq![seq![seq![4real]], seq![]]) == Some(seq![4real]),
{
    assert(7real.floor() == 7 && 4real.floor() == 4);
    assert((-1real).floor() == -1 && (-2real).floor() == -2);
}

} // verus!
