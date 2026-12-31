//! `model`: the reference graph of the miniature two-GPU server as data, its step graph, the
//! rewrite certificate, the error policy, the codecs, the value lengths and the leaf values (client
//! inputs and pinned weights).
//!
//! The model is one decoder layer at width 2:
//!
//! | base | node | op | inputs |
//! |---|---|---|---|
//! | 0 | `tok` token vector | client input | |
//! | 1, 3, 10, 12 | `w_norm`, `w_attn`, `w_mlp`, `w_head` | weight | |
//! | 2 | `norm` (gain only) | elementwise product | `tok`, `w_norm` (load) |
//! | 4 | `kv` | matvec | `norm`, `w_attn` (load) |
//! | 5 | `table` (rounded) | constant table, no inputs | |
//! | 6 | `q` | elementwise product | `norm`, `table` (load) |
//! | 7 | `attn` | dot-product attention | `q`, `kv` over the causal prefix (edge `kv`) |
//! | 8 | `add` (residual) | add | `tok`, `attn` |
//! | 9 | `act` | relu | `add` |
//! | 11 | `mlp` | matvec | `act`, `w_mlp` (load) |
//! | 13 | `logits` | matvec | `mlp`, `w_head` (load) |
//! | 14 | `next` | argmax (discrete) | `logits` |
//!
//! Steps (Core's load-step convention): step 0 is the load step (stage `load`: the four weights and
//! the startup table, instantiated only there); step 1 is the prefill of the one shared prefix
//! token (stage `prefill`: `tok`, `norm`, `kv`; it emits `kv`, the shared page); steps 2 and 3 are
//! the decode steps of requests 0 and 1 (stage `decode`: every node but the weights and the table;
//! each emits `next`). Every step after 0 is a child of step 0 along edge `load`, and every weight
//! or table read is the load step's value (window `1..2` on `load`). The decode steps are children
//! of step 1 along edge `kv`, so both read the prefix's `kv`.
//!
//! The certificate: `norm` is replicated (2 copies, one per rank: the duplicated norm), and `mlp`
//! is partitioned over its reduction index (2 parts, one per rank, rebuilt by the joint AllReduce).
//! Which units fuse (`add` with `act`: the add is the unstored intermediate) or chain (attention as
//! 2 launches) is the choice of the execution plans (`plans`).
//!
//! The operator meanings are exact real functions. The policy accepts a continuous result of the
//! exact one's length; the discrete argmax only exactly. Request 0's client input is large (2^67,
//! exact in BF16), so its decode overflows inside a kernel (`contracts`, `layout`), while request
//! 1's stays clean.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{lemma_lone_wf, steps_lone};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Ids
/// The number of nodes of the reference graph; node `b` is `GraphNodeId { base: b, sub: 0 }`.
pub open spec fn b1_n_nodes() -> nat {
    15
}

pub open spec fn b1_nid(b: nat) -> GraphNodeId {
    GraphNodeId { base: b, sub: 0 }
}

pub open spec fn b1_n_tok() -> GraphNodeId {
    b1_nid(0)
}

pub open spec fn b1_n_w_norm() -> GraphNodeId {
    b1_nid(1)
}

pub open spec fn b1_n_norm() -> GraphNodeId {
    b1_nid(2)
}

pub open spec fn b1_n_w_attn() -> GraphNodeId {
    b1_nid(3)
}

pub open spec fn b1_n_kv() -> GraphNodeId {
    b1_nid(4)
}

pub open spec fn b1_n_table() -> GraphNodeId {
    b1_nid(5)
}

pub open spec fn b1_n_q() -> GraphNodeId {
    b1_nid(6)
}

pub open spec fn b1_n_attn() -> GraphNodeId {
    b1_nid(7)
}

pub open spec fn b1_n_add() -> GraphNodeId {
    b1_nid(8)
}

pub open spec fn b1_n_act() -> GraphNodeId {
    b1_nid(9)
}

pub open spec fn b1_n_w_mlp() -> GraphNodeId {
    b1_nid(10)
}

pub open spec fn b1_n_mlp() -> GraphNodeId {
    b1_nid(11)
}

pub open spec fn b1_n_w_head() -> GraphNodeId {
    b1_nid(12)
}

pub open spec fn b1_n_logits() -> GraphNodeId {
    b1_nid(13)
}

pub open spec fn b1_n_next() -> GraphNodeId {
    b1_nid(14)
}

/// The optimized graph's node of copy `k` (0 or 1) of the replicated norm, and of rank `k`'s
/// partial sum of `mlp`. The sub numbers are the ones `expand` gives: sub 0 is the node's full
/// value, subs 1 and 2 the copies or parts.
pub open spec fn b1_n2_norm(k: nat) -> GraphNodeId {
    GraphNodeId { base: 2, sub: k + 1 }
}

pub open spec fn b1_n2_mlp(k: nat) -> GraphNodeId {
    GraphNodeId { base: 11, sub: k + 1 }
}

pub open spec fn b1_op_in() -> OpId {
    OpId(0)
}

pub open spec fn b1_op_weight() -> OpId {
    OpId(1)
}

/// Elementwise product of two equal-length vectors (the gain-only norm and the table rotation).
pub open spec fn b1_op_mul() -> OpId {
    OpId(2)
}

pub open spec fn b1_op_matvec() -> OpId {
    OpId(3)
}

pub open spec fn b1_op_table() -> OpId {
    OpId(4)
}

pub open spec fn b1_op_attn() -> OpId {
    OpId(5)
}

/// Elementwise add (the residual; also the rebuild of `mlp`'s partial sums).
pub open spec fn b1_op_add() -> OpId {
    OpId(6)
}

pub open spec fn b1_op_relu() -> OpId {
    OpId(7)
}

pub open spec fn b1_op_argmax() -> OpId {
    OpId(8)
}

/// `mlp`'s part `k` (0 or 1): the matvec over reduction index `k` only (one of the part ops of
/// `b1_part_ops`).
pub open spec fn b1_op_mlp_part(k: nat) -> OpId {
    OpId(9 + k)
}

/// The number of op ids.
pub open spec fn b1_n_ops() -> nat {
    11
}

/// A decode step's prefix step (whose `kv` it reads).
pub open spec fn b1_e_kv() -> EdgeId {
    EdgeId(0)
}

/// Every later step's load step (whose weights and table it reads).
pub open spec fn b1_e_load() -> EdgeId {
    EdgeId(1)
}

pub open spec fn b1_stage_prefill() -> StageId {
    StageId(0)
}

pub open spec fn b1_stage_decode() -> StageId {
    StageId(1)
}

pub open spec fn b1_stage_load() -> StageId {
    StageId(2)
}

/// Width of the hidden vector (also `mlp`'s reduction extent) and of the vocabulary.
pub open spec fn b1_hid() -> nat {
    2
}

pub open spec fn b1_vocab() -> nat {
    2
}

// ---------------------------------------------------------------- The reference graph
/// Input `src` at the current step.
pub open spec fn b1_cur(src: GraphNodeId) -> Input {
    Input {
        source: src,
        window: DepWindow { edge: b1_e_kv(), lo: 0, hi: Some(1), pick: Pick::Each },
    }
}

/// Input `src` at the load step (distance 1 along `load`): a weight or the startup table.
pub open spec fn b1_load(src: GraphNodeId) -> Input {
    Input {
        source: src,
        window: DepWindow { edge: b1_e_load(), lo: 1, hi: Some(2), pick: Pick::Each },
    }
}

/// Input `src` over the causal prefix (every ancestor along `kv`, and the current step).
pub open spec fn b1_prefix(src: GraphNodeId) -> Input {
    Input { source: src, window: DepWindow { edge: b1_e_kv(), lo: 0, hi: None, pick: Pick::Each } }
}

pub open spec fn b1_leaf(op: OpId) -> GraphNode {
    GraphNode { op, inputs: Seq::empty() }
}

pub open spec fn b1_unary_node(op: OpId, a: Input) -> GraphNode {
    GraphNode { op, inputs: seq![a] }
}

pub open spec fn b1_binary_node(op: OpId, a: Input, b: Input) -> GraphNode {
    GraphNode { op, inputs: seq![a, b] }
}

pub open spec fn b1_is_weight(b: nat) -> bool {
    b == 1 || b == 3 || b == 10 || b == 12
}

/// Node `b` of the reference graph (the table in the module doc).
#[verifier::opaque]
pub open spec fn b1_node_of(b: nat) -> GraphNode {
    if b == 0 {
        b1_leaf(b1_op_in())
    } else if b1_is_weight(b) {
        b1_leaf(b1_op_weight())
    } else if b == 2 {
        b1_binary_node(b1_op_mul(), b1_cur(b1_n_tok()), b1_load(b1_n_w_norm()))
    } else if b == 4 {
        b1_binary_node(b1_op_matvec(), b1_cur(b1_n_norm()), b1_load(b1_n_w_attn()))
    } else if b == 5 {
        b1_leaf(b1_op_table())
    } else if b == 6 {
        b1_binary_node(b1_op_mul(), b1_cur(b1_n_norm()), b1_load(b1_n_table()))
    } else if b == 7 {
        b1_binary_node(b1_op_attn(), b1_cur(b1_n_q()), b1_prefix(b1_n_kv()))
    } else if b == 8 {
        b1_binary_node(b1_op_add(), b1_cur(b1_n_tok()), b1_cur(b1_n_attn()))
    } else if b == 9 {
        b1_unary_node(b1_op_relu(), b1_cur(b1_n_add()))
    } else if b == 11 {
        b1_binary_node(b1_op_matvec(), b1_cur(b1_n_act()), b1_load(b1_n_w_mlp()))
    } else if b == 13 {
        b1_binary_node(b1_op_matvec(), b1_cur(b1_n_mlp()), b1_load(b1_n_w_head()))
    } else {
        b1_unary_node(b1_op_argmax(), b1_cur(b1_n_logits()))
    }
}

/// The partition ops of `mlp`'s split: a matvec split over its reduction index into two parts has
/// part `k` = `b1_op_mlp_part(k)` and is rebuilt by `b1_op_add()`; each part reads both inputs
/// whole (no input axis, no slice: the part op picks reduction index `k` itself), and a reduction
/// split slices no output. Any other split has none.
pub open spec fn b1_part_ops() -> PartitionOps {
    PartitionOps {
        parts: seq![b1_op_mlp_part(0), b1_op_mlp_part(1)],
        combine: b1_op_add(),
        in_axes: seq![None::<PartitionAxis>, None::<PartitionAxis>],
        in_slices: seq![None::<Seq<OpId>>, None::<Seq<OpId>>],
        out_slices: None::<Seq<OpId>>,
    }
}

/// The law environment: no law; the one partition (`b1_part_ops`).
pub open spec fn b1_laws() -> LawEnv {
    LawEnv {
        apply: |l: LawId, nodes: IMap<GraphNodeId, GraphNode>, n: GraphNodeId|
            None::<(IMap<GraphNodeId, GraphNode>, IMap<GraphNodeId, LenRule>)>,
        partition: |op: OpId, axis: PartitionAxis, extent: nat, parts: Seq<ISet<nat>>|
            if op == b1_op_matvec() && axis is Reduction && extent == 2 && parts == b1_mlp_parts() {
                Some(b1_part_ops())
            } else {
                None
            },
    }
}

#[verifier::opaque]
pub open spec fn b1_kind_of_op(o: OpId) -> OpKind {
    if o == b1_op_in() {
        OpKind::ClientInput
    } else if o == b1_op_weight() {
        OpKind::Weight
    } else if o == b1_op_argmax() {
        OpKind::Discrete
    } else {
        OpKind::Continuous
    }
}

/// The nodes the load step instantiates: the weights and the startup table.
pub open spec fn b1_in_load(b: nat) -> bool {
    b1_is_weight(b) || b == 5
}

/// The nodes the prefill step instantiates: the prefix token's `kv` and what it needs (weights from
/// the load step).
pub open spec fn b1_in_prefill(b: nat) -> bool {
    b == 0 || b == 2 || b == 4
}

/// The nodes a decode step instantiates: every node but the weights and the table.
pub open spec fn b1_in_decode(b: nat) -> bool {
    b < b1_n_nodes() && !b1_in_load(b)
}

/// Opaque (callers read it through the `lemma_b1_reference_graph_*` field lemmas, so a query never
/// unfolds the whole graph).
#[verifier::opaque]
pub open spec fn b1_reference_graph() -> OperatorGraph {
    OperatorGraph {
        nodes: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < b1_n_nodes(),
            |n: GraphNodeId| b1_node_of(n.base),
        ),
        kinds: IMap::new(|o: OpId| o.0 < b1_n_ops(), |o: OpId| b1_kind_of_op(o)),
        laws: b1_laws(),
        padding: no_padding(),
        stages: IMap::new(
            |s: StageId| s == b1_stage_prefill() || s == b1_stage_decode() || s == b1_stage_load(),
            |s: StageId|
                if s == b1_stage_prefill() {
                    ISet::new(|n: GraphNodeId| n.sub == 0 && b1_in_prefill(n.base))
                } else if s == b1_stage_decode() {
                    ISet::new(|n: GraphNodeId| n.sub == 0 && b1_in_decode(n.base))
                } else {
                    ISet::new(|n: GraphNodeId| n.sub == 0 && b1_in_load(n.base))
                },
        ),
        // The load step puts nothing out, so it has no entry (plan data gives none to such a
        // stage).
        outputs: IMap::new(
            |s: StageId| s == b1_stage_prefill() || s == b1_stage_decode(),
            |s: StageId|
                if s == b1_stage_prefill() {
                    seq![b1_n_kv()]
                } else {
                    seq![b1_n_next()]
                },
        ),
        lens: b1_lens(),
    }
}

// ---------------------------------------------------------------- Step graph
/// A decode step's parents: the prefill step along `kv`, the load step along `load`.
pub open spec fn b1_decode_parents() -> IMap<EdgeId, StepId> {
    IMap::new(
        |e: EdgeId| e == b1_e_kv() || e == b1_e_load(),
        |e: EdgeId|
            if e == b1_e_kv() {
                StepId(1)
            } else {
                StepId(0)
            },
    )
}

/// Step 0: the load step. Step 1: the shared prefix token's prefill (a child of step 0 along
/// `load`). Steps 2 and 3: the decode steps of requests 0 and 1 (children of step 1 along `kv` and
/// of step 0 along `load`).
pub open spec fn b1_step_graph() -> StepGraph {
    StepGraph {
        steps: seq![
            Step {
                stage: b1_stage_load(),
                parents: IMap::new(|e: EdgeId| false, |e: EdgeId| StepId(0)),
                last: StepId(0),
            },
            Step {
                stage: b1_stage_prefill(),
                parents: IMap::new(|e: EdgeId| e == b1_e_load(), |e: EdgeId| StepId(0)),
                last: StepId(1),
            },
            Step { stage: b1_stage_decode(), parents: b1_decode_parents(), last: StepId(2) },
            Step { stage: b1_stage_decode(), parents: b1_decode_parents(), last: StepId(3) },
        ],
        group: b1_e_kv(),
    }
}

// ---------------------------------------------------------------- Rewrite certificate
/// The duplicated norm's consumers, each on its rank's copy: `kv` (rank 0) reads copy 0, `q`
/// (rank 1) copy 1.
pub open spec fn b1_norm_uses() -> IMap<ConsumerUse, nat> {
    IMap::new(
        |u: ConsumerUse|
            u == ConsumerUse { consumer: b1_n_kv(), input: 0 } || u == ConsumerUse {
                consumer: b1_n_q(),
                input: 0,
            },
        |u: ConsumerUse|
            if u.consumer == b1_n_kv() {
                0nat
            } else {
                1nat
            },
    )
}

/// `mlp`'s reduction index split over the two ranks.
pub open spec fn b1_mlp_parts() -> Seq<ISet<nat>> {
    seq![ISet::new(|x: nat| x == 0), ISet::new(|x: nat| x == 1)]
}

/// Every node of the reference graph has an entry (as plan data lists one rewrite per node): the
/// norm replicated, `mlp` partitioned, the rest `Identity`. Opaque; read through
/// `lemma_b1_cert_rewrites`.
#[verifier::opaque]
pub open spec fn b1_cert() -> RewriteCert {
    RewriteCert {
        rewrites: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < b1_n_nodes(),
            |n: GraphNodeId|
                if n == b1_n_norm() {
                    Rewrite::Replicate { copies: 2, uses: b1_norm_uses() }
                } else if n == b1_n_mlp() {
                    Rewrite::Partition {
                        axis: PartitionAxis::Reduction,
                        extent: b1_hid(),
                        parts: b1_mlp_parts(),
                    }
                } else {
                    Rewrite::Identity
                },
        ),
    }
}

// ---------------------------------------------------------------- Operator meanings and the policy
pub open spec fn b1_dot(a: Seq<real>, b: Seq<real>) -> real
    decreases a.len(),
{
    if a.len() == 0 || b.len() == 0 {
        0real
    } else {
        a[0] * b[0] + b1_dot(a.drop_first(), b.drop_first())
    }
}

/// `w` (row-major, `w.len() / x.len()` rows of `x.len()`) times `x`.
pub open spec fn b1_matvec(x: Tensor, w: Tensor) -> Option<Tensor> {
    let k = x.len();
    if k > 0 && w.len() % k == 0 {
        Some(Seq::new(w.len() / k, |o: int| b1_dot(w.subrange(o * k, o * k + k), x)))
    } else {
        None
    }
}

/// `b1_matvec` over reduction index `j` only: row `o` is `w[o * k + j] * x[j]`.
pub open spec fn b1_matvec_part(x: Tensor, w: Tensor, j: nat) -> Option<Tensor> {
    let k = x.len();
    if j < k && w.len() % k == 0 {
        Some(Seq::new(w.len() / k, |o: int| w[o * k + j] * x[j as int]))
    } else {
        None
    }
}

/// Element `i` of dot-product attention: the sum over the window's members `m` of `(q . m) * m[i]`.
pub open spec fn b1_attn_at(q: Tensor, ms: Seq<Tensor>, i: int) -> real
    decreases ms.len(),
{
    if ms.len() == 0 {
        0real
    } else {
        b1_attn_at(q, ms.drop_last(), i) + b1_dot(q, ms.last()) * ms.last()[i]
    }
}

/// The index of the first largest element.
pub open spec fn b1_argmax(l: Seq<real>) -> nat
    decreases l.len(),
{
    if l.len() <= 1 {
        0
    } else {
        let m = b1_argmax(l.drop_last());
        if l.last() > l[m as int] {
            (l.len() - 1) as nat
        } else {
            m
        }
    }
}

/// The startup table's exact value (the run's is rounded).
pub open spec fn b1_table_exact() -> Tensor {
    seq![1real, 1real / 2real]
}

/// One member per input, every member of length `n`.
#[verifier::opaque]
pub open spec fn b1_single_members(ins: Seq<Seq<Tensor>>, n: nat) -> bool {
    forall|i: int| 0 <= i < ins.len() ==> (#[trigger] ins[i]).len() == 1 && ins[i][0].len() == n
}

/// The exact reference function of each op (the reference graph's meaning). `None` outside the op's
/// shape.
#[verifier::opaque]
pub open spec fn b1_exact(op: OpId, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if op == b1_op_mul() || op == b1_op_add() {
        if ins.len() == 2 && ins[0].len() == 1 && b1_single_members(ins, ins[0][0].len()) {
            let (a, b) = (ins[0][0], ins[1][0]);
            Some(
                Seq::new(
                    a.len(),
                    |i: int|
                        if op == b1_op_mul() {
                            a[i] * b[i]
                        } else {
                            a[i] + b[i]
                        },
                ),
            )
        } else {
            None
        }
    } else if op == b1_op_matvec() || op == b1_op_mlp_part(0) || op == b1_op_mlp_part(1) {
        if ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1 && ins[0][0].len() == b1_hid() {
            if op == b1_op_matvec() {
                b1_matvec(ins[0][0], ins[1][0])
            } else {
                b1_matvec_part(ins[0][0], ins[1][0], (op.0 - 9) as nat)
            }
        } else {
            None
        }
    } else if op == b1_op_table() {
        if ins.len() == 0 {
            Some(b1_table_exact())
        } else {
            None
        }
    } else if op == b1_op_attn() {
        if ins.len() == 2 && ins[0].len() == 1 && ins[1].len() >= 1 && forall|j: int|
            0 <= j < ins[1].len() ==> (#[trigger] ins[1][j]).len() == ins[0][0].len() {
            Some(Seq::new(ins[0][0].len(), |i: int| b1_attn_at(ins[0][0], ins[1], i)))
        } else {
            None
        }
    } else if op == b1_op_relu() {
        if ins.len() == 1 && ins[0].len() == 1 {
            Some(
                Seq::new(
                    ins[0][0].len(),
                    |i: int|
                        if ins[0][0][i] > 0real {
                            ins[0][0][i]
                        } else {
                            0real
                        },
                ),
            )
        } else {
            None
        }
    } else if op == b1_op_argmax() {
        if ins.len() == 1 && ins[0].len() == 1 && ins[0][0].len() >= 1 {
            Some(seq![b1_argmax(ins[0][0]) as real])
        } else {
            None
        }
    } else {
        None
    }
}

/// What an op may put out: where the exact result is defined, any tensor of its length, and from
/// the argmax, which chooses, that result alone. `eps` has no effect.
pub open spec fn b1_rel(eps: real, op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor) -> bool {
    match b1_exact(op, ins) {
        Some(e) => if op == b1_op_argmax() {
            t == e
        } else {
            t.len() == e.len()
        },
        None => false,
    }
}

/// The policy. Opaque; read through `lemma_b1_policy_fields`.
#[verifier::opaque]
pub open spec fn b1_policy_eps(eps: real) -> OperatorSemantics {
    OperatorSemantics {
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| b1_rel(eps, op, ins, t),
        exact: |op: OpId, ins: Seq<Seq<Tensor>>| b1_exact(op, ins),
    }
}

// ---------------------------------------------------------------- Codecs
pub open spec fn b1_codec_bf16() -> CodecId {
    CodecId(0)
}

pub open spec fn b1_pow2(n: nat) -> real
    decreases n,
{
    if n == 0 {
        1real
    } else {
        2real * b1_pow2((n - 1) as nat)
    }
}

/// One BF16 value from its two little-endian bytes: sign, 8 exponent bits, 7 mantissa bits;
/// exponent 255 is Inf or NaN.
#[verifier::opaque]
pub open spec fn b1_bf16(lo: u8, hi: u8) -> Scalar {
    let bits = lo as nat + 256 * hi as nat;
    let sign: real = if bits >= 32768 {
        -1real
    } else {
        1real
    };
    let e = (bits / 128) % 256;
    let m = bits % 128;
    if e == 255 {
        Scalar::NonFinite
    } else if e == 0 {
        Scalar::Finite(sign * (m as real / 128real) / b1_pow2(126))
    } else if e >= 127 {
        Scalar::Finite(sign * (1real + m as real / 128real) * b1_pow2((e - 127) as nat))
    } else {
        Scalar::Finite(sign * (1real + m as real / 128real) / b1_pow2((127 - e) as nat))
    }
}

/// The codec environment: BF16 (one cell of two bytes); anything else decodes to non-finite.
/// Opaque; read through `lemma_b1_codecs_decode`.
#[verifier::opaque]
pub open spec fn b1_codecs() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, bs: Seq<Seq<u8>>|
            if c == b1_codec_bf16() && lane == 0 && bs.len() == 1 && bs[0].len() == 2 {
                b1_bf16(bs[0][0], bs[0][1])
            } else {
                Scalar::NonFinite
            },
        float: ISet::new(|c: CodecId| c == b1_codec_bf16()),
    }
}

// ---------------------------------------------------------------- Lengths and leaf values
/// The element count of every value of base `b` of the reference graph (and of every node of the
/// optimized graph that a rewrite derives from it: a norm copy, or one rank's partial sum of `mlp`,
/// has its node's full width).
#[verifier::opaque]
pub open spec fn b1_width_of(b: nat) -> nat {
    if b >= b1_n_nodes() {
        0
    } else if b == 3 || b == 10 || b == 12 {
        4
    } else if b == 14 {
        1
    } else {
        2
    }
}

pub open spec fn b1_lens() -> spec_fn(ValueId) -> nat {
    |id: ValueId| b1_width_of(id.node.base)
}

/// The client token vectors (each exact in BF16): the shared prefix token (step 1), request 0's
/// (step 2, 2^67: large enough that request 0's decode overflows inside a kernel) and request 1's
/// (step 3).
pub open spec fn b1_token_of(s: nat) -> Tensor {
    if s == 1 {
        seq![1real, 1real / 2real]
    } else if s == 2 {
        seq![147573952589676412928real, 1real]
    } else {
        seq![1real / 2real, 1real]
    }
}

pub open spec fn b1_ingress() -> IMap<ValueId, Tensor> {
    IMap::new(
        |id: ValueId| id.node == b1_n_tok() && 1 <= id.step.0 < 4,
        |id: ValueId| b1_token_of(id.step.0),
    )
}

/// The client tokens of the clean run: request 0's token is small, `[1, 1/2]`, so neither
/// request faults; every value of both chains is exact in BF16, and the two requests answer
/// differently (next token 0 for request 0, 1 for request 1).
pub open spec fn b1_token_clean_of(s: nat) -> Tensor {
    if s == 2 {
        seq![1real, 1real / 2real]
    } else {
        b1_token_of(s)
    }
}

pub open spec fn b1_ingress_clean() -> IMap<ValueId, Tensor> {
    IMap::new(
        |id: ValueId| id.node == b1_n_tok() && 1 <= id.step.0 < 4,
        |id: ValueId| b1_token_clean_of(id.step.0),
    )
}

/// The 2x2 identity, row-major.
pub open spec fn b1_eye2() -> Tensor {
    seq![1real, 0real, 0real, 1real]
}

/// The pinned weights: the norm gain is all ones, every matrix the identity.
pub open spec fn b1_weights() -> IMap<GraphNodeId, Tensor> {
    IMap::new(
        |n: GraphNodeId| n.sub == 0 && b1_is_weight(n.base),
        |n: GraphNodeId|
            if n.base == 1 {
                seq![1real, 1real]
            } else {
                b1_eye2()
            },
    )
}

// ---------------------------------------------------------------- Field lemmas (the opaque
// literals' interface)
/// The reference graph's nodes: base `b < b1_n_nodes()` at sub 0, each `b1_node_of(b)`.
pub proof fn lemma_b1_reference_graph_node(n: GraphNodeId)
    ensures
        b1_reference_graph().nodes.contains_key(n) == (n.sub == 0 && n.base < b1_n_nodes()),
        b1_reference_graph().nodes.contains_key(n) ==> b1_reference_graph().nodes[n] == b1_node_of(
            n.base,
        ),
{
    reveal(b1_reference_graph);
}

/// The reference graph's op kinds: op ids below `b1_n_ops()`, each `b1_kind_of_op`.
pub proof fn lemma_b1_reference_graph_kind(o: OpId)
    ensures
        b1_reference_graph().kinds.contains_key(o) == (o.0 < b1_n_ops()),
        b1_reference_graph().kinds.contains_key(o) ==> b1_reference_graph().kinds[o]
            == b1_kind_of_op(o),
{
    reveal(b1_reference_graph);
}

/// The reference graph's stages and what each instantiates and emits.
pub proof fn lemma_b1_reference_graph_stage(s: StageId, n: GraphNodeId)
    ensures
        b1_reference_graph().stages.contains_key(s) == (s == b1_stage_prefill() || s
            == b1_stage_decode() || s == b1_stage_load()),
        b1_reference_graph().outputs.contains_key(s) == (s == b1_stage_prefill() || s
            == b1_stage_decode()),
        s == b1_stage_load() ==> b1_reference_graph().stages[s].contains(n) == (n.sub == 0
            && b1_in_load(n.base)),
        s == b1_stage_prefill() ==> (b1_reference_graph().stages[s].contains(n) == (n.sub == 0
            && b1_in_prefill(n.base)) && b1_reference_graph().outputs[s] == seq![b1_n_kv()]),
        s == b1_stage_decode() ==> (b1_reference_graph().stages[s].contains(n) == (n.sub == 0
            && b1_in_decode(n.base)) && b1_reference_graph().outputs[s] == seq![b1_n_next()]),
{
    reveal(b1_reference_graph);
}

/// The reference graph's value lengths and law environment.
pub proof fn lemma_b1_reference_graph_lens()
    ensures
        b1_reference_graph().lens == b1_lens(),
        b1_reference_graph().laws == b1_laws(),
{
    reveal(b1_reference_graph);
}

/// The reference graph has no laws, and one partition (`mlp`'s).
pub proof fn lemma_b1_reference_graph_laws(
    l: LawId,
    nodes: IMap<GraphNodeId, GraphNode>,
    n: GraphNodeId,
)
    ensures
        (b1_reference_graph().laws.apply)(l, nodes, n) is None,
        (b1_reference_graph().laws.partition)(
            b1_op_matvec(),
            PartitionAxis::Reduction,
            b1_hid(),
            b1_mlp_parts(),
        ) == Some(b1_part_ops()),
{
    reveal(b1_reference_graph);
}

/// The certificate: the norm replicated, `mlp` partitioned, nothing else.
pub proof fn lemma_b1_cert_rewrites(n: GraphNodeId)
    ensures
        b1_cert().rewrites.contains_key(n) == (n.sub == 0 && n.base < b1_n_nodes()),
        n != b1_n_norm() && n != b1_n_mlp() ==> rewrite_of(b1_cert(), n) == Rewrite::Identity,
        rewrite_of(b1_cert(), b1_n_norm()) == (Rewrite::Replicate {
            copies: 2,
            uses: b1_norm_uses(),
        }),
        rewrite_of(b1_cert(), b1_n_mlp()) == (Rewrite::Partition {
            axis: PartitionAxis::Reduction,
            extent: b1_hid(),
            parts: b1_mlp_parts(),
        }),
{
    reveal(b1_cert);
}

/// The policy's fields.
pub proof fn lemma_b1_policy_fields(eps: real)
    ensures
        forall|op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
            (b1_policy_eps(eps).rel)(op, ins, t) == b1_rel(eps, op, ins, t),
        forall|op: OpId, ins: Seq<Seq<Tensor>>| #[trigger]
            (b1_policy_eps(eps).exact)(op, ins) == b1_exact(op, ins),
{
    reveal(b1_policy_eps);
}

/// The codecs' decode.
pub proof fn lemma_b1_codecs_decode(c: CodecId, lane: int, bs: Seq<Seq<u8>>)
    ensures
        (b1_codecs().decode)(c, lane, bs) == (if c == b1_codec_bf16() && lane == 0 && bs.len() == 1
            && bs[0].len() == 2 {
            b1_bf16(bs[0][0], bs[0][1])
        } else {
            Scalar::NonFinite
        }),
{
    reveal(b1_codecs);
}

// ---------------------------------------------------------------- Facts
/// Node `b`'s op has a kind, its inputs name nodes of the reference graph, and a leaf has no
/// inputs.
#[verifier::opaque]
pub open spec fn b1_node_wf(b: nat) -> bool {
    let n = b1_node_of(b);
    &&& n.op.0 < b1_n_ops()
    &&& forall|i: int|
        0 <= i < n.inputs.len() ==> (#[trigger] n.inputs[i]).source.sub == 0
            && n.inputs[i].source.base < b1_n_nodes()
    &&& (b1_kind_of_op(n.op) is ClientInput || b1_kind_of_op(n.op) is Weight) ==> n.inputs.len()
        == 0
}

/// The node bases, one by one (so a proof can split on them).
proof fn lemma_b1_bases(b: nat)
    ensures
        b < b1_n_nodes() ==> (b == 0 || b == 1 || b == 2 || b == 3 || b == 4 || b == 5 || b == 6
            || b == 7 || b == 8 || b == 9 || b == 10 || b == 11 || b == 12 || b == 13 || b == 14),
{
}

proof fn lemma_b1_node_wf(b: nat)
    ensures
        b < b1_n_nodes() ==> b1_node_wf(b),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    reveal(b1_node_wf);
    lemma_b1_bases(b);
}

/// The reference graph's nodes, stages and outputs are well formed (`operator_graph_nodes_ok`).
pub proof fn lemma_b1_operator_graph_nodes_ok()
    ensures
        operator_graph_nodes_ok(b1_reference_graph()),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    reveal(b1_reference_graph);
    let g = b1_reference_graph();
    assert forall|n: GraphNodeId| #[trigger] g.nodes.contains_key(n) implies {
        &&& g.kinds.contains_key(g.nodes[n].op)
        &&& forall|i: int|
            0 <= i < g.nodes[n].inputs.len() ==> g.nodes.contains_key(
                #[trigger] g.nodes[n].inputs[i].source,
            )
        &&& forall|i: int|
            0 <= i < g.nodes[n].inputs.len() ==> window_wf(#[trigger] g.nodes[n].inputs[i].window)
        &&& (g.kinds[g.nodes[n].op] is ClientInput || g.kinds[g.nodes[n].op] is Weight)
            ==> g.nodes[n].inputs.len() == 0
    } by {
        lemma_b1_node_wf(n.base);
    }
    assert forall|s: StageId, n: GraphNodeId|
        g.stages.contains_key(s) && #[trigger] g.stages[s].contains(n) implies g.nodes.contains_key(
        n,
    ) by {
        assert(s == b1_stage_prefill() || s == b1_stage_decode() || s == b1_stage_load());
    }
    assert forall|s: StageId, i: int|
        g.outputs.contains_key(s) && 0 <= i < g.outputs[s].len() implies g.stages.contains_key(s)
        && g.stages[s].contains(#[trigger] g.outputs[s][i]) by {
        assert(s == b1_stage_prefill() || s == b1_stage_decode());
        assert(i == 0);
    }
}

/// Same-step acyclic: every current-step input has a smaller base.
pub proof fn lemma_b1_acyclic()
    ensures
        same_step_acyclic(b1_reference_graph()),
{
    reveal(b1_node_of);
    reveal(b1_reference_graph);
    let g = b1_reference_graph();
    let rank = |n: GraphNodeId| n.base;
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() implies g.nodes[n].inputs[i].window.pick is Each && (
    g.nodes[n].inputs[i].window.lo == 0 ==> rank(g.nodes[n].inputs[i].source) < rank(n)) by {
        lemma_b1_bases(n.base);
    }
    coral_theorems::optimization::eval::lemma_ranked_each(g, rank);
}

/// Stage closed: a current-step input of a node a stage instantiates is instantiated by that stage
/// too.
pub proof fn lemma_b1_stage_closed()
    ensures
        stage_closed(b1_reference_graph()),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    reveal(b1_reference_graph);
    let g = b1_reference_graph();
    assert forall|s: StageId, n: GraphNodeId, i: int|
        #![trigger g.stages[s].contains(n), g.nodes[n].inputs[i]]
        g.stages.contains_key(s) && g.padding.pad != Some(s) && g.stages[s].contains(n)
            && g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
            && g.nodes[n].inputs[i].window.lo == 0 implies g.stages[s].contains(
        g.nodes[n].inputs[i].source,
    ) by {
        lemma_b1_bases(n.base);
        assert(s == b1_stage_prefill() || s == b1_stage_decode() || s == b1_stage_load());
    }
}

/// The reference graph has no history (no padding stage, no padded edge), so every padding clause
/// holds.
pub proof fn lemma_b1_padding_ok()
    ensures
        padding_ok(b1_reference_graph()),
        forall|st: StageId, n: GraphNodeId|
            b1_reference_graph().padding.pad == Some(st)
                && #[trigger] b1_reference_graph().stages[st].contains(n)
                ==> b1_reference_graph().kinds[b1_reference_graph().nodes[n].op] is Continuous,
{
    reveal(b1_reference_graph);
    let g = b1_reference_graph();
    assert(g.padding == no_padding());
    assert forall|e: EdgeId| !#[trigger] g.padding.padded.contains_key(e) by {}
    assert forall|st: StageId| #[trigger] pad_stage_ok(g, st) by {}
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() implies pad_input_ok(
        g,
        g.nodes[n].inputs[i],
    ) by {
        assert(!g.padding.padded.contains_key(g.nodes[n].inputs[i].window.edge));
    }
}

/// The reference graph is well formed.
pub proof fn lemma_b1_operator_graph_wf()
    ensures
        operator_graph_wf(b1_reference_graph()),
{
    lemma_b1_operator_graph_nodes_ok();
    lemma_b1_acyclic();
    lemma_b1_stage_closed();
    lemma_b1_padding_ok();
    assert forall|n: GraphNodeId| #[trigger]
        b1_reference_graph().nodes.contains_key(n) implies n.sub == 0 by {
        lemma_b1_reference_graph_node(n);
    }
}

/// Each step is computed alone.
pub proof fn lemma_b1_lone()
    ensures
        steps_lone(b1_step_graph()),
{
    reveal(steps_lone);
    assert forall|i: int| 0 <= i < b1_step_graph().steps.len() implies (
    #[trigger] b1_step_graph().steps[i]).last == StepId(i as nat) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
}

/// The step graph is well formed: every parent precedes its child.
pub proof fn lemma_b1_step_graph_wf()
    ensures
        step_graph_wf(b1_step_graph()),
{
    let d = b1_step_graph();
    assert forall|i: int, e: EdgeId|
        0 <= i < d.steps.len() && #[trigger] d.steps[i].parents.contains_key(
            e,
        ) implies d.steps[i].parents[e].0 < i by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
    lemma_b1_lone();
    lemma_lone_wf(d);
}

/// The rewrite clause of `admissible_data`: the reference graph uses only sub-0 ids, and the
/// certificate rewrites only nodes of the reference graph, each passing `rewrite_ok`: the norm
/// (continuous) is replicated with every consumer edge wired to a copy; `mlp`'s parts cover its
/// reduction index exactly and the reference graph's kinds list the part ops and the rebuild op.
/// (`operator_graph_wf` is `lemma_b1_operator_graph_wf`; the clauses on the derived graph are in
/// `optimized_graph_seal`.)
pub proof fn lemma_b1_cert_shape()
    ensures
        forall|n: GraphNodeId| #[trigger] b1_reference_graph().nodes.contains_key(n) ==> n.sub == 0,
        forall|n: GraphNodeId| #[trigger]
            b1_cert().rewrites.contains_key(n) ==> b1_reference_graph().nodes.contains_key(n)
                && n.sub == 0 && rewrite_ok(b1_reference_graph(), n, b1_cert().rewrites[n]),
        parts_cover(b1_hid(), b1_mlp_parts()),
{
    reveal(b1_exact);
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    reveal(b1_reference_graph);
    reveal(b1_cert);
    reveal(b1_policy_eps);
    let g = b1_reference_graph();
    assert forall|c: GraphNodeId, i: int|
        #![trigger g.nodes[c].inputs[i]]
        g.nodes.contains_key(c) && 0 <= i < g.nodes[c].inputs.len() && g.nodes[c].inputs[i].source
            == b1_n_norm() implies {
        &&& b1_norm_uses().contains_key(ConsumerUse { consumer: c, input: i as nat })
        &&& b1_norm_uses()[ConsumerUse { consumer: c, input: i as nat }] < 2
    } by {
        lemma_b1_bases(c.base);
        assert(c.base == 4 || c.base == 6);
        assert(i == 0);
    }
    assert(uses_complete(g, b1_n_norm(), 2, b1_norm_uses()));
    let parts = b1_mlp_parts();
    assert forall|x: nat| x < b1_hid() implies #[trigger] in_some_part(parts, x) by {
        if x == 0 {
            assert(parts[0].contains(x));
        } else {
            assert(parts[1].contains(x));
        }
    }
    assert forall|k1: int, k2: int, x: nat|
        0 <= k1 < parts.len() && 0 <= k2 < parts.len() && #[trigger] parts[k1].contains(x)
            && #[trigger] parts[k2].contains(x) implies k1 == k2 by {
        assert(k1 == 0 || k1 == 1);
        assert(k2 == 0 || k2 == 1);
    }
    assert forall|k: int, x: nat| 0 <= k < parts.len() && #[trigger] parts[k].contains(x) implies x
        < b1_hid() by {
        assert(k == 0 || k == 1);
    }
    assert(parts_cover(b1_hid(), parts));
    assert forall|k: int, x: nat, y: nat, z: nat|
        #![trigger parts[k].contains(x), parts[k].contains(z), parts[k].contains(y)]
        0 <= k < parts.len() && parts[k].contains(x) && parts[k].contains(z) && x <= y
            <= z implies parts[k].contains(y) by {
        assert(k == 0 || k == 1);
    }
    assert(parts_contiguous(parts));
    let mm = g.nodes[b1_n_mlp()].op;
    assert(mm == b1_op_matvec());
    let po = b1_part_ops();
    assert((g.laws.partition)(mm, PartitionAxis::Reduction, b1_hid(), parts) == Some(po));
    assert forall|i: int| #![trigger po.in_axes[i]] 0 <= i < 2 implies (po.in_axes[i] is Some
        <==> po.in_slices[i] is Some) && slice_ops_listed(g, po.in_slices[i], parts.len()) by {
        assert(i == 0 || i == 1);
    }
    assert forall|k: int| 0 <= k < parts.len() implies computed_kind(g, #[trigger] po.parts[k]) by {
        assert(k == 0 || k == 1);
    }
    assert(part_ops_listed(
        g,
        mm,
        PartitionAxis::Reduction,
        b1_hid(),
        parts,
        g.nodes[b1_n_mlp()].inputs.len(),
    ));
    assert(rewrite_ok(g, b1_n_mlp(), b1_cert().rewrites[b1_n_mlp()]));
    assert(rewrite_ok(g, b1_n_norm(), b1_cert().rewrites[b1_n_norm()]));
}

/// Every client input and pinned weight has its value's length (`ingress_ok`'s length clause; the
/// optimized graph inherits the reference graph's lengths).
pub proof fn lemma_b1_leaf_lens()
    ensures
        forall|id: ValueId| #[trigger]
            b1_ingress().contains_key(id) ==> b1_ingress()[id].len() == (b1_lens())(id),
        forall|id: ValueId| #[trigger]
            b1_ingress_clean().contains_key(id) ==> b1_ingress_clean()[id].len() == (b1_lens())(id),
        forall|n: GraphNodeId| #[trigger]
            b1_weights().contains_key(n) ==> b1_weights()[n].len() == b1_width_of(n.base),
        forall|id: ValueId| #[trigger] (b1_lens())(id) == b1_width_of(id.node.base),
{
    reveal(b1_width_of);
}

// ---------------------------------------------------------------- The step graph's windows
pub proof fn lemma_b1_depth(s: nat)
    requires
        s < 4,
    ensures
        depth(b1_step_graph(), StepId(s), b1_e_kv()) == (if s >= 2 {
            1nat
        } else {
            0nat
        }),
        depth(b1_step_graph(), StepId(s), b1_e_load()) == (if s >= 1 {
            1nat
        } else {
            0nat
        }),
{
    let d = b1_step_graph();
    assert(parent(d, StepId(0), b1_e_kv()) is None);
    assert(parent(d, StepId(0), b1_e_load()) is None);
    assert(parent(d, StepId(1), b1_e_kv()) is None);
    assert(depth(d, StepId(0), b1_e_kv()) == 0);
    assert(depth(d, StepId(0), b1_e_load()) == 0);
    assert(depth(d, StepId(1), b1_e_kv()) == 0);
    if s >= 1 {
        assert(parent(d, StepId(s), b1_e_load()) == Some(StepId(0)));
    }
    if s >= 2 {
        assert(parent(d, StepId(s), b1_e_kv()) == Some(StepId(1)));
    }
}

/// A current-step input reads step `s` only.
pub proof fn lemma_b1_win_cur(s: nat, src: GraphNodeId)
    requires
        s < 4,
    ensures
        window_steps(b1_step_graph(), StepId(s), b1_cur(src).window).len() == 1,
        window_steps(b1_step_graph(), StepId(s), b1_cur(src).window)[0] == StepId(s),
{
    lemma_b1_depth(s);
    assert(ancestor(b1_step_graph(), StepId(s), b1_e_kv(), 0) == Some(StepId(s)));
}

/// A load input reads the load step (0) only.
pub proof fn lemma_b1_win_load(s: nat, src: GraphNodeId)
    requires
        1 <= s < 4,
    ensures
        window_steps(b1_step_graph(), StepId(s), b1_load(src).window).len() == 1,
        window_steps(b1_step_graph(), StepId(s), b1_load(src).window)[0] == StepId(0),
{
    let d = b1_step_graph();
    lemma_b1_depth(s);
    assert(parent(d, StepId(s), b1_e_load()) == Some(StepId(0)));
    assert(ancestor(d, StepId(s), b1_e_load(), 0) == Some(StepId(s)));
    assert(ancestor(d, StepId(s), b1_e_load(), 1) == Some(StepId(0)));
}

/// A decode step's prefix input reads the prefill step (1), then step `s`.
pub proof fn lemma_b1_win_prefix(s: nat, src: GraphNodeId)
    requires
        2 <= s < 4,
    ensures
        window_steps(b1_step_graph(), StepId(s), b1_prefix(src).window).len() == 2,
        window_steps(b1_step_graph(), StepId(s), b1_prefix(src).window)[0] == StepId(1),
        window_steps(b1_step_graph(), StepId(s), b1_prefix(src).window)[1] == StepId(s),
{
    let d = b1_step_graph();
    lemma_b1_depth(s);
    assert(parent(d, StepId(s), b1_e_kv()) == Some(StepId(1)));
    assert(ancestor(d, StepId(s), b1_e_kv(), 0) == Some(StepId(s)));
    assert(ancestor(d, StepId(s), b1_e_kv(), 1) == Some(StepId(1)));
}

} // verus!
