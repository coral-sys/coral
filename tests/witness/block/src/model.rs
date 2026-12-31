//! The model of the deployment: its graph, what its ops and its two number formats mean, and the
//! words of the step rule.
//!
//! | Node | Op | Length | Reads |
//! |---|---|---|---|
//! | 0 | prompt leaf | 1 | |
//! | 1 | `coral/block-ids` | 3 | the whole prompt; the block of the round before |
//! | 2 | weight leaf | 6 | |
//! | 3 | the toy logits | 6 | the ids; the weight |
//! | 4 | `coral/unmask` | 2 | the logits; the ids |
//!
//! Op `i` is the one of node `i`. No rewrite touches the graph. The sizes: one prompt place, a
//! block of two places, the tokens 0 and 1, the mask 2 and the padding 3; a round must leave one
//! place filled, then two.
use crate::toy_op::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::families::{BlockIds, Unmask};
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::graph::*;
#[cfg(verus_keep_ghost)]
use coral_format_tensor::numeric::F32;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// The words of `coral/unmask`: places, block, vocabulary, mask, then the schedule.
pub open spec fn unmask_words() -> Seq<nat> {
    seq![3, 2, 3, 2, 1, 2]
}

/// The words of `coral/block-ids`: context, block, mask, padding.
pub open spec fn ids_attr_words() -> Seq<nat> {
    seq![1, 2, 2, 3]
}

/// The words of the step rule: early, context, padding, block, vocabulary, mask, the three nodes,
/// then the schedule.
pub open spec fn block_words() -> Seq<nat> {
    seq![1, 1, 3, 2, 3, 2, 0, 1, 4, 1, 2]
}

/// Source `n` at this step.
pub open spec fn at_now(n: nat) -> Input {
    Input { source: node(n), window: now() }
}

/// Row `i` of the node table.
pub open spec fn node_at(i: nat) -> GraphNode {
    GraphNode {
        op: OpId(i),
        inputs: if i == 1 {
            seq![
                Input { source: node(0), window: whole_prompt() },
                Input { source: node(4), window: round_before() },
            ]
        } else if i == 3 {
            seq![at_now(1), Input { source: node(2), window: load_step() }]
        } else if i == 4 {
            seq![at_now(3), at_now(1)]
        } else {
            seq![]
        },
    }
}

/// The kind of op `i`.
pub open spec fn kind_at(i: nat) -> OpKind {
    if i == 0 {
        OpKind::ClientInput
    } else if i == 2 {
        OpKind::Weight
    } else if i == 4 {
        OpKind::Discrete
    } else {
        OpKind::Continuous
    }
}

/// The length of node `i`'s value, at every step.
pub open spec fn len_at(i: nat) -> nat {
    if i == 0 {
        1
    } else if i == 1 {
        3
    } else if i == 2 || i == 3 {
        6
    } else if i == 4 {
        2
    } else {
        0
    }
}

/// The stage of node `i`.
pub open spec fn stage_of(i: nat) -> StageId {
    if i == 0 {
        prompt_stage()
    } else if i == 2 {
        load_stage()
    } else {
        round_stage()
    }
}

/// `n` is one of the five nodes.
pub open spec fn is_node(n: GraphNodeId) -> bool {
    n.sub == 0 && n.base < 5
}

/// No law is used, and there is none.
pub open spec fn no_laws() -> LawEnv {
    LawEnv {
        apply: |l: LawId, ns: IMap<GraphNodeId, GraphNode>, n: GraphNodeId| None,
        partition: |op: OpId, a: PartitionAxis, e: nat, ps: Seq<ISet<nat>>| None,
    }
}

/// The reference graph.
pub open spec fn block_reference_graph() -> OperatorGraph {
    OperatorGraph {
        nodes: IMap::new(|n: GraphNodeId| is_node(n), |n: GraphNodeId| node_at(n.base)),
        kinds: IMap::new(|o: OpId| o.0 < 5, |o: OpId| kind_at(o.0)),
        laws: no_laws(),
        stages: IMap::new(
            |s: StageId| s.0 < 3,
            |s: StageId| ISet::new(|n: GraphNodeId| is_node(n) && stage_of(n.base) == s),
        ),
        outputs: IMap::new(|s: StageId| s == round_stage(), |s: StageId| seq![node(4)]),
        lens: |id: ValueId| len_at(id.node.base),
        padding: no_padding(),
    }
}

/// The certificate: every node stays as it is.
pub open spec fn block_cert() -> RewriteCert {
    RewriteCert {
        rewrites: IMap::new(|n: GraphNodeId| is_node(n), |n: GraphNodeId| Rewrite::Identity),
    }
}

// ---------------------------------------------------------------- What the ops and the format mean
/// What results op `op` may give: the served ops at their words, and the toys. The logits are
/// computed, so any result of the right length is accepted, as for a served op that rounds. The
/// others have one result.
pub open spec fn block_rel(op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    if op.0 == 3 {
        block_exact(op, ins) matches Some(t) && out.len() == t.len()
    } else {
        block_exact(op, ins) == Some(out)
    }
}

/// The one result of op `op`, where it has one.
pub open spec fn block_exact(op: OpId, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if op.0 == 4 {
        Unmask::exact(unmask_words(), ins)
    } else if op.0 == 1 {
        BlockIds::exact(ids_attr_words(), ins)
    } else if op.0 == 3 {
        ToyOp::exact(seq![2nat], ins)
    } else {
        None
    }
}

/// The policy: what an op list with these rows gives.
#[verifier::opaque]
pub open spec fn block_policy() -> OperatorSemantics {
    OperatorSemantics {
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor| block_rel(op, ins, out),
        exact: |op: OpId, ins: Seq<Seq<Tensor>>| block_exact(op, ins),
    }
}

/// The format of the ids: whole numbers in four bytes, the least one first.
pub open spec fn word32() -> CodecId {
    CodecId(0)
}

/// The format of the weight: the served `coral/f32`, which a checkpoint's file has.
pub open spec fn real32() -> CodecId {
    CodecId(1)
}

/// What cells of a format mean.
// verus-lint: allow(bytes): repeats the signature of the core's CodecEnv.decode, whose function this is
pub open spec fn block_decode(c: CodecId, lane: int, bs: Seq<Seq<u8>>) -> Scalar {
    if c == word32() && lane == 0 && bs.len() == 1 && bs[0].len() == 4 {
        Scalar::Finite(decode_word(WordKind::U32, bs[0]) as real)
    } else if c == real32() {
        F32::decode(seq![], lane, bs)
    } else {
        Scalar::NonFinite
    }
}

/// The two number formats. The second is a float format.
#[verifier::opaque]
pub open spec fn block_codecs() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, bs: Seq<Seq<u8>>| block_decode(c, lane, bs),
        float: ISet::empty().insert(real32()),
    }
}

/// What the run's ops and formats mean.
pub open spec fn block_semantics() -> Sem {
    Sem { policy: block_policy(), codecs: block_codecs() }
}

/// The environment that the deployment is sealed against.
pub open spec fn block_env() -> SemanticsEnv {
    SemanticsEnv { policy: block_policy(), laws: no_laws(), codecs: block_codecs() }
}

} // verus!
