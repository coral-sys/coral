//! The ops of the deployment that the block rule does not bring: the prompt's leaf, the weight's
//! leaf, and the toy that makes the logits.
use coral_decode_rules::block::families::{BlockIds, Unmask};
use coral_decode_rules::block::BlockRefine;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, members_have, one_each};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// One op for each value of its one word: 0 the prompt's leaf, 1 the weight's leaf, 2 the logits.
pub struct ToyOp;

/// The logits: every number of the weight plus the first id. So they depend on the prompt.
pub open spec fn toy_logits(ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1 && ins[0][0].len() > 0 {
        Some(Seq::new(ins[1][0].len(), |i: int| ins[1][0][i] + ins[0][0][0]))
    } else {
        None
    }
}

impl Named for ToyOp {
    open spec fn id() -> Seq<char> {
        "coral-witness/toy-op"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral-witness/toy-op"
    }
}

impl OpSpec for ToyOp {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
    }

    /// The logits are computed. A leaf computes nothing, as the served leaves.
    open spec fn class(w: Seq<nat>) -> OpClass {
        if w.len() == 1 && w[0] == 2 {
            OpClass::Rounded
        } else {
            OpClass::Exact
        }
    }

    fn class_exec(w: &[u64]) -> (r: Option<OpClass>) {
        if w.len() == 1 && w[0] == 2 {
            Some(OpClass::Rounded)
        } else {
            Some(OpClass::Exact)
        }
    }

    /// No list names a contract of these ops, so nothing reads it.
    fn meaning_exec() -> [u8; 32] {
        [0;32]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 1 && w[0] < 3
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        if w[0] == 0 {
            OpKind::ClientInput
        } else if w[0] == 1 {
            OpKind::Weight
        } else {
            OpKind::Continuous
        }
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if w == seq![2nat] {
            toy_logits(ins)
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    /// The logits are as many as the weight's numbers. A leaf reads nothing, so it has no rule, as
    /// the served leaves.
    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 1 || w[0] != 2 || lens.len() != 2 || lens[0] == 0 {
            return None;
        }
        proof {
            reveal(members_have);
            reveal(one_each);
            assert(attr_words(w@) =~= seq![2nat]);
            let ins = seq![seq![zero_tensor(lens[0] as nat)], seq![zero_tensor(lens[1] as nat)]];
            assert(one_each(ins, lens@));
            assert(Self::exact(attr_words(w@), ins) is Some);
            assert forall|x: Seq<Seq<Tensor>>|
                members_have(x, lens@) && #[trigger] Self::exact(
                    attr_words(w@),
                    x,
                ) is Some implies Self::exact(attr_words(w@), x)->0.len() == lens[1] by {
                assert(x[1][0].len() == lens@[1] as nat);
            }
        }
        Some(lens[1])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 1 || w[0] >= 3 {
            return None;
        }
        assert(attr_words(w@)[0] == w@[0]);
        if w[0] == 0 {
            Some(OpKind::ClientInput)
        } else if w[0] == 1 {
            Some(OpKind::Weight)
        } else {
            Some(OpKind::Continuous)
        }
    }
}

/// The step rule over the deployment's op families: the served one.
pub type BlockRule = BlockRefine<BlockHeld>;

} // verus!
coral_graph_ir::operators! {
    /// The op families of the deployment.
    pub type BlockOps = [Unmask, BlockIds, ToyOp];
    /// Where the list holds each of them.
    pub struct BlockHeld;
}
