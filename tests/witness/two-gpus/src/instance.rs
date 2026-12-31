//! The run's reference graph, laws and policy, written out: they meet every premise the other files
//! take as a parameter. `lemma_run_serves` then states the core theorem's conclusion on the run.
//!
//! The laws are the two partitions the certificate uses and nothing else: the sum over the hidden
//! index and the logits over the vocabulary, each cut in two equal halves. Each is proved exact
//! under the run's policy (`policy_ok`).
use crate::deploy::*;
#[cfg(verus_keep_ghost)]
use crate::expansion::{lemma_slice_wanted, lemma_split_expands};
use crate::full::*;
use crate::head_model::*;
use crate::model::*;
use crate::sampler::*;
#[cfg(verus_keep_ghost)]
use crate::seal::lemma_split_seal_data;
#[cfg(verus_keep_ghost)]
use crate::no_fault_run::lemma_witness_serves;
use crate::serve_run::*;
#[cfg(verus_keep_ghost)]
use crate::serve_witness::lemma_witness_reachable;
#[cfg(verus_keep_ghost)]
use crate::startup_shape::lemma_slice_use;
#[cfg(verus_keep_ghost)]
use crate::submissions::lemma_witness_submissions;
use crate::token::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{lemma_sample_wf, Sample};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::lemma_exact_acceptable;
#[cfg(verus_keep_ghost)]
use coral_math::{
    real::{lemma_root, lemma_square},
    vector::lemma_quotient_multiple,
};
#[cfg(verus_keep_ghost)]
use coral_format_tensor::numeric::Bf16;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecSpec;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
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
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The graph
/// Both cuts take one index of two.
pub open spec fn run_split() -> WeightCuts {
    WeightCuts { half: 1, extent: 2, vocab_half: 1, vocab_extent: 2 }
}

/// The two partitions the certificate uses.
pub open spec fn run_partition(
    op: OpId,
    axis: PartitionAxis,
    extent: nat,
    parts: Seq<ISet<nat>>,
) -> Option<PartitionOps> {
    if extent != 2 || parts != cut(1, 2) {
        None
    } else if op == op_sum() && axis is Reduction {
        Some(sum_ops())
    } else if op == op_head() && axis is Output {
        Some(head_ops())
    } else {
        None
    }
}

/// The law library: those two partitions, and no other rewrite.
pub open spec fn run_laws() -> LawEnv {
    LawEnv {
        apply: |l: LawId, ns: IMap<GraphNodeId, GraphNode>, n: GraphNodeId| None,
        partition: |op: OpId, axis: PartitionAxis, extent: nat, parts: Seq<ISet<nat>>|
            run_partition(op, axis, extent, parts),
    }
}

/// The length of a value of the node with base `b`, at every step: the weights and the logits have
/// two elements, the words `words()`, every other node one, and a base that is no node none.
pub open spec fn run_len(b: nat) -> nat {
    if b == n_w().base || b == n_hw().base || b == n_logits().base {
        2
    } else if b == n_words().base {
        words()
    } else if b < 10 {
        1
    } else {
        0
    }
}

/// The reference graph of the run.
pub open spec fn run_reference_graph() -> OperatorGraph {
    OperatorGraph {
        nodes: IMap::new(
            |n: GraphNodeId| is_reference_graph_full(n),
            |n: GraphNodeId| reference_graph_full(n),
        ),
        kinds: full_kinds(),
        laws: run_laws(),
        stages: IMap::new(
            |s: StageId| s == split_stage() || s == load_stage(),
            |s: StageId|
                ISet::new(
                    |n: GraphNodeId|
                        is_reference_graph_full(n) && (is_full_load(n) <==> s == load_stage()),
                ),
        ),
        outputs: IMap::new(|s: StageId| s == split_stage(), |s: StageId| seq![n_token()]),
        lens: |id: ValueId| run_len(id.node.base),
        padding: no_padding(),
    }
}

pub proof fn lemma_run_model()
    ensures
        is_model(run_reference_graph(), run_split()),
        split_ok(run_split()),
        split_source_ok(run_reference_graph(), run_split()),
{
    reveal(is_model);
    let (g, p) = (run_reference_graph(), run_split());
    assert forall|s: StepId| #[trigger]
        (g.lens)(ValueId { step: s, node: n_w() }) % p.extent == 0 by {
        assert((g.lens)(ValueId { step: s, node: n_w() }) == 2);
    }
    assert forall|s: StepId| #[trigger]
        (g.lens)(ValueId { step: s, node: n_hw() }) % p.vocab_extent == 0 by {
        assert((g.lens)(ValueId { step: s, node: n_hw() }) == 2);
    }
    assert((g.laws.partition)(op_sum(), PartitionAxis::Reduction, p.extent, cut(p.half, p.extent))
        == Some(sum_ops()));
    assert((g.laws.partition)(
        op_head(),
        PartitionAxis::Output,
        p.vocab_extent,
        cut(p.vocab_half, p.vocab_extent),
    ) == Some(head_ops()));
    lemma_split_expands(run_reference_graph(), run_split());
}

// ---------------------------------------------------------------- Lengths
/// Each part of the cut has one index.
proof fn lemma_cut_len()
    ensures
        cut(1, 2)[0].len() == 1,
        cut(1, 2)[1].len() == 1,
{
    assert(cut(1, 2)[0] =~= ISet::<nat>::empty().insert(0nat));
    assert(cut(1, 2)[1] =~= ISet::<nat>::empty().insert(1nat));
}

/// A slice of a weight has one element.
proof fn lemma_run_slice_len(s: StepId, w: GraphNodeId, m: GraphNodeId)
    requires
        w == n_w() || w == n_hw(),
        m == n_slice(0) || m == n_slice(1) || m == n_hslice(0) || m == n_hslice(1),
        base_id(m) == w,
    ensures
        (derive(run_reference_graph(), full_cert(run_split())).lens)(ValueId { step: s, node: m })
            == 1,
{
    reveal(expand_len);
    let (g1, p) = (run_reference_graph(), run_split());
    let cert = full_cert(p);
    lemma_run_model();
    lemma_full_cert(p);
    lemma_cut_len();
    let o = slice_op_of(cert, w, m);
    lemma_slice_wanted(g1, p, w, o);
    let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| slice_use(g1, cert, c, i, k, w, o);
    assert(slice_use(g1, cert, c, i, k, w, o));
    lemma_slice_use(g1, p, c, i, k, w, o);
    let id = ValueId { step: s, node: m };
    assert(rewrite_of(cert, c) == cert.rewrites[c]);
    let part = cut(1, 2)[k];
    assert(cert.rewrites[c]->Partition_parts == cut(1, 2) && cert.rewrites[c]->Partition_extent == 2
        && part.len() == 1);
    assert(rewrite_of(cert, w) is Identity && rewrite_sub_count(cert, w) == 0 && m.sub > 0);
    assert((g1.lens)(ValueId { step: s, node: w }) == 2);
    assert(added_len(g1, cert, id) == expand_len(g1, cert, id));
    assert(expand_len(g1, cert, id) == 2 * part.len() / 2);
}

/// A copy of a norm has its base's length.
proof fn lemma_run_copy_len(s: StepId, m: GraphNodeId)
    requires
        m == n_norm(0) || m == n_norm(1) || m == n_fnorm(0) || m == n_fnorm(1),
    ensures
        (derive(run_reference_graph(), full_cert(run_split())).lens)(ValueId { step: s, node: m })
            == 1,
{
    reveal(expand_len);
    let cert = full_cert(run_split());
    lemma_full_cert(run_split());
    let b = base_id(m);
    assert(b == f_norm() || b == g1_final_norm());
    assert(cert.rewrites.contains_key(b) && cert.rewrites[b] is Replicate);
    assert(rewrite_of(cert, b) is Replicate && rewrite_sub_count(cert, b) == 2);
}

/// A part of the sum has its length, and a share of the logits half of theirs: one element each.
proof fn lemma_run_part_len(s: StepId, m: GraphNodeId)
    requires
        m == n_part(0) || m == n_part(1) || m == n_hpart(0) || m == n_hpart(1),
    ensures
        (derive(run_reference_graph(), full_cert(run_split())).lens)(ValueId { step: s, node: m })
            == 1,
{
    reveal(expand_len);
    let cert = full_cert(run_split());
    lemma_full_cert(run_split());
    lemma_cut_len();
    let b = base_id(m);
    assert(b == n_sum() || b == n_logits());
    assert(cert.rewrites.contains_key(b) && cert.rewrites[b] is Partition);
    assert(rewrite_of(cert, b) == cert.rewrites[b] && rewrite_sub_count(cert, b) == 2);
    let id = ValueId { step: s, node: m };
    assert(m.sub == 1 || m.sub == 2);
    assert(cert.rewrites[b]->Partition_parts == cut(1, 2) && cert.rewrites[b]->Partition_extent
        == 2);
    assert(added_len(run_reference_graph(), cert, id) == expand_len(
        run_reference_graph(),
        cert,
        id,
    ));
    if b == n_logits() {
        assert(cut(1, 2)[m.sub - 1].len() == 1);
        assert(expand_len(run_reference_graph(), cert, id) == 2 * cut(1, 2)[m.sub - 1].len() / 2);
    } else {
        assert(expand_len(run_reference_graph(), cert, id) == 1);
    }
}

/// `shape_lens` at one step.
pub open spec fn lens_at(g: OperatorGraph, z: RunShape, s: StepId) -> bool {
    &&& (g.lens)(ValueId { step: s, node: n_x() }) == z.h
    &&& (g.lens)(ValueId { step: s, node: n_norm(0) }) == z.h
    &&& (g.lens)(ValueId { step: s, node: n_norm(1) }) == z.h
    &&& (g.lens)(ValueId { step: s, node: n_part(0) }) == z.n
    &&& (g.lens)(ValueId { step: s, node: n_part(1) }) == z.n
    &&& (g.lens)(ValueId { step: s, node: n_sum() }) == z.n
    &&& (g.lens)(ValueId { step: s, node: n_w() }) == z.w
    &&& (g.lens)(ValueId { step: s, node: n_slice(0) }) == z.s
    &&& (g.lens)(ValueId { step: s, node: n_slice(1) }) == z.s
    &&& (g.lens)(ValueId { step: s, node: n_hw() }) == z.hw
    &&& (g.lens)(ValueId { step: s, node: n_hslice(0) }) == z.hs
    &&& (g.lens)(ValueId { step: s, node: n_hslice(1) }) == z.hs
    &&& (g.lens)(ValueId { step: s, node: n_hpart(0) }) == z.share
    &&& (g.lens)(ValueId { step: s, node: n_fnorm(0) }) == z.n
    &&& (g.lens)(ValueId { step: s, node: n_fnorm(1) }) == z.n
    &&& (g.lens)(ValueId { step: s, node: n_hpart(1) }) == z.share
    &&& (g.lens)(ValueId { step: s, node: n_logits() }) == 2 * z.share
    &&& (g.lens)(ValueId { step: s, node: n_token() }) == 1
    &&& (g.lens)(ValueId { step: s, node: n_words() }) == words()
    &&& (g.lens)(ValueId { step: s, node: n_pos() }) == 1
}

/// Every value's length at step `s`.
proof fn lemma_run_lens_at(g: OperatorGraph, s: StepId)
    requires
        g == derive(run_reference_graph(), full_cert(run_split())),
    ensures
        (g.lens)(ValueId { step: s, node: n_x() }) == 1,
        (g.lens)(ValueId { step: s, node: n_norm(0) }) == 1,
        (g.lens)(ValueId { step: s, node: n_norm(1) }) == 1,
        (g.lens)(ValueId { step: s, node: n_part(0) }) == 1,
        (g.lens)(ValueId { step: s, node: n_part(1) }) == 1,
        (g.lens)(ValueId { step: s, node: n_sum() }) == 1,
        (g.lens)(ValueId { step: s, node: n_w() }) == 2,
        (g.lens)(ValueId { step: s, node: n_slice(0) }) == 1,
        (g.lens)(ValueId { step: s, node: n_slice(1) }) == 1,
        (g.lens)(ValueId { step: s, node: n_hw() }) == 2,
        (g.lens)(ValueId { step: s, node: n_hslice(0) }) == 1,
        (g.lens)(ValueId { step: s, node: n_hslice(1) }) == 1,
        (g.lens)(ValueId { step: s, node: n_hpart(0) }) == 1,
        (g.lens)(ValueId { step: s, node: n_hpart(1) }) == 1,
        (g.lens)(ValueId { step: s, node: n_fnorm(0) }) == 1,
        (g.lens)(ValueId { step: s, node: n_fnorm(1) }) == 1,
        (g.lens)(ValueId { step: s, node: n_logits() }) == 2,
        (g.lens)(ValueId { step: s, node: n_token() }) == 1,
        (g.lens)(ValueId { step: s, node: n_words() }) == words(),
        (g.lens)(ValueId { step: s, node: n_pos() }) == 1,
{
    lemma_run_copy_len(s, n_norm(0));
    lemma_run_copy_len(s, n_norm(1));
    lemma_run_part_len(s, n_part(0));
    lemma_run_part_len(s, n_part(1));
    lemma_run_copy_len(s, n_fnorm(0));
    lemma_run_copy_len(s, n_fnorm(1));
    lemma_run_part_len(s, n_hpart(0));
    lemma_run_part_len(s, n_hpart(1));
    lemma_run_slice_len(s, n_w(), n_slice(0));
    lemma_run_slice_len(s, n_w(), n_slice(1));
    lemma_run_slice_len(s, n_hw(), n_hslice(0));
    lemma_run_slice_len(s, n_hw(), n_hslice(1));
}

pub proof fn lemma_run_lens()
    ensures
        shape_lens(optimized_graph(wit_d(run_reference_graph(), run_split())), run_shape()),
{
    let g = optimized_graph(wit_d(run_reference_graph(), run_split()));
    assert(g == derive(run_reference_graph(), full_cert(run_split())));
    assert forall|s: StepId|
        #![trigger (g.lens)(ValueId { step: s, node: n_x() })]
        true implies lens_at(g, run_shape(), s) by {
        lemma_run_lens_at(g, s);
    }
}

// ---------------------------------------------------------------- The codecs
/// The one float format has a finite and a non-finite reading of two bytes.
proof fn lemma_run_codecs_ok()
    ensures
        codecs_ok(wit_codecs()),
{
    reveal(codecs_ok);
    reveal(float_format);
    reveal(same_shape);
    let (b, a) = Bf16::lemma_float(Seq::empty());
    assert(seq![2nat].len() == 1 && seq![2nat][0] == 2);
    assert(a.len() == 1 && b.len() == 1 && a[0].len() == 2 && b[0].len() == 2);
    lemma_witness_decode(wit_codec(), 0, a);
    lemma_witness_decode(wit_codec(), 0, b);
    assert forall|c: CodecId| #[trigger] wit_codecs().float.contains(c) implies float_format(
        wit_codecs(),
        c,
    ) by {
        reveal(wit_codecs);
        assert(c == wit_codec());
        assert(same_shape(a, b));
        assert((wit_codecs().decode)(c, 0, a) is Finite && (wit_codecs().decode)(
            c,
            0,
            b,
        ) is NonFinite);
    }
}

// ---------------------------------------------------------------- The policy's exact results
/// An operator whose exact result this file computes with: all but the two norms and the sampler,
/// which no law splits.
pub open spec fn linear_op(op: OpId) -> bool {
    ||| op == op_slice(0) || op == op_slice(1) || op == op_hslice(0) || op == op_hslice(1) || op
        == op_vslice(0) || op == op_vslice(1)
    ||| op == op_part(0) || op == op_part(1) || op == op_hpart(0) || op == op_hpart(1)
    ||| op == op_add() || op == op_concat() || op == op_sum() || op == op_head()
}

/// A half, by its length.
proof fn lemma_slice_result(r: nat, ins: Seq<Seq<Tensor>>, a: Tensor)
    requires
        slice_ok(r, ins, a),
    ensures
        a == half_of(ins[0][0], r),
{
    assert(ins[0][0].len() / 2 == a.len());
}

/// A product, by its rows.
proof fn lemma_matvec_result(ins: Seq<Seq<Tensor>>, a: Tensor)
    requires
        matvec_ok(ins, a),
    ensures
        a == product_of(ins[0][0], ins[1][0]),
{
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(a.len() as int, ins[1][0].len() as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(a.len() as int, ins[1][0].len() as int);
    assert(a =~= product_of(ins[0][0], ins[1][0]));
}

proof fn lemma_add_result(ins: Seq<Seq<Tensor>>, a: Tensor)
    requires
        add_ok(ins, a),
    ensures
        a == added(ins[0][0], ins[1][0]),
{
    assert(a =~= added(ins[0][0], ins[1][0]));
}

/// The two whole operators' result, from the products of the weight's halves.
proof fn lemma_whole_result(op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        op == op_sum() || op == op_head(),
        wit_right(op, ins, t),
    ensures
        t == result_of(op, ins),
{
    if op == op_sum() {
        let (a, b) = choose|a: Tensor, b: Tensor| #[trigger]
            half_product(ins, 0, a) && #[trigger] half_product(ins, 1, b) && add_ok(
                seq![seq![a], seq![b]],
                t,
            );
        lemma_matvec_result(seq![seq![half_of(ins[0][0], 0)], ins[1]], a);
        lemma_matvec_result(seq![seq![half_of(ins[0][0], 1)], ins[1]], b);
        lemma_add_result(seq![seq![a], seq![b]], t);
    } else {
        let (a, b) = choose|a: Tensor, b: Tensor| #[trigger]
            half_product(ins, 0, a) && #[trigger] half_product(ins, 1, b) && concat_ok(
                seq![seq![a], seq![b]],
                t,
            );
        lemma_matvec_result(seq![seq![half_of(ins[0][0], 0)], ins[1]], a);
        lemma_matvec_result(seq![seq![half_of(ins[0][0], 1)], ins[1]], b);
    }
}

/// **A right result is the computed one.**
proof fn lemma_result(op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        linear_op(op),
        wit_right(op, ins, t),
    ensures
        t == result_of(op, ins),
{
    if op == op_add() {
        lemma_add_result(ins, t);
    } else if op == op_concat() {
    } else if op == op_sum() || op == op_head() {
        lemma_whole_result(op, ins, t);
    } else if op == op_part(0) || op == op_part(1) || op == op_hpart(0) || op == op_hpart(1) {
        lemma_matvec_result(ins, t);
    } else if op == op_slice(0) || op == op_hslice(0) || op == op_vslice(0) {
        lemma_slice_result(0, ins, t);
    } else {
        lemma_slice_result(1, ins, t);
    }
}

/// The exact function gives a right result, which the policy accepts.
pub proof fn lemma_exact(op: OpId, ins: Seq<Seq<Tensor>>)
    ensures
        (wit_policy().exact)(op, ins) matches Some(t) ==> wit_right(op, ins, t) && wit_rel(
            op,
            ins,
            t,
        ),
{
    reveal(wit_policy);
    if op == op_sample() && wit_exact(op, ins) is Some {
        lemma_sample_wf(sample_words());
        lemma_exact_acceptable::<Sample>(sample_words(), ins, wit_exact(op, ins)->Some_0);
    }
}

/// The norm, by its scale: there is one root mean square.
proof fn lemma_norm_result(ins: Seq<Seq<Tensor>>, a: Tensor)
    requires
        rms_ok(ins, a),
    ensures
        a == rms_of(ins[0][0]),
{
    let x = ins[0][0];
    let (s, n) = (choose|s: real| #[trigger] scale_ok(x, a, s), x.len() as real);
    lemma_quotient_multiple(s * s, n);
    lemma_square(s);
    lemma_root(2, sum_sq(x) / n, s);
    assert forall|e: int| 0 <= e < a.len() implies a[e] == x[e] / s by {
        lemma_quotient_multiple(a[e], s);
        assert(a[e] * s == x[e]);
    }
    assert(a =~= rms_of(x));
}

/// **A right result is the exact one, and the policy accepts it**, for every op but the sampler.
pub proof fn lemma_right_accepted(op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        op != op_sample(),
        wit_right(op, ins, t),
    ensures
        (wit_policy().exact)(op, ins) == Some(t),
        (wit_policy().rel)(op, ins, t),
{
    reveal(wit_policy);
    if op == op_norm() || op == op_fnorm() {
        lemma_norm_result(ins, t);
    } else {
        lemma_result(op, ins, t);
    }
}

/// A right result is the exact one.
proof fn lemma_exact_is(op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        linear_op(op),
        wit_right(op, ins, t),
    ensures
        (wit_policy().exact)(op, ins) == Some(t),
{
    reveal(wit_policy);
    lemma_result(op, ins, t);
}

// ---------------------------------------------------------------- The two partitions
/// A partition that slices its first input in halves and multiplies each half with the whole second
/// input.
pub open spec fn halves(po: PartitionOps) -> bool {
    &&& po.parts.len() == 2 && po.in_slices.len() == 2 && po.in_slices[1] is None
    &&& po.in_slices[0] is Some && po.in_slices[0]->Some_0.len() == 2
    &&& forall|k: nat| k < 2 ==> half_ops(po, k)
}

/// Part `k` is a matrix product, and its slice op cuts half `k`.
pub open spec fn half_ops(po: PartitionOps, k: nat) -> bool {
    &&& po.parts[k as int] == op_part(k) || po.parts[k as int] == op_hpart(k)
    &&& po.in_slices[0]->Some_0[k as int] == op_slice(k) || po.in_slices[0]->Some_0[k as int]
        == op_hslice(k)
}

proof fn lemma_halves()
    ensures
        halves(sum_ops()),
        halves(head_ops()),
{
}

/// Part `k`'s inputs when the partition's are `cs`.
pub open spec fn half_ins(cs: Seq<Seq<Tensor>>, k: nat) -> Seq<Seq<Tensor>> {
    seq![seq![half_of(cs[0][0], k)], cs[1]]
}

/// The two halves, by their bounds.
proof fn lemma_half_at(w: Tensor)
    ensures
        half_of(w, 0) == w.subrange(0, (w.len() / 2) as int),
        half_of(w, 1) == w.subrange((w.len() / 2) as int, 2 * (w.len() / 2) as int),
{
    vstd::arithmetic::mul::lemma_mul_basics((w.len() / 2) as int);
}

/// Slicing an even weight gives its half.
proof fn lemma_slice_half(op: OpId, w: Tensor, k: nat)
    requires
        k < 2,
        op == op_slice(k) || op == op_hslice(k) || op == op_vslice(k),
        w.len() % 2 == 0,
    ensures
        (wit_policy().exact)(op, seq![seq![w]]) == Some(half_of(w, k)),
{
    assert(k == 0 || k == 1);
    lemma_half_at(w);
    assert(slice_ok(k, seq![seq![w]], half_of(w, k))) by {
        vstd::arithmetic::mul::lemma_mul_basics((w.len() / 2) as int);
    }
    lemma_exact_is(op, seq![seq![w]], half_of(w, k));
}

/// A slice that is defined is of an even weight.
proof fn lemma_slice_even(op: OpId, w: Tensor, k: nat)
    requires
        k < 2,
        op == op_slice(k) || op == op_hslice(k),
        (wit_policy().exact)(op, seq![seq![w]]) is Some,
    ensures
        w.len() % 2 == 0,
{
    lemma_exact(op, seq![seq![w]]);
    assert(k == 0 || k == 1);
}

/// Part `k`'s inputs are the half and the whole vector.
proof fn lemma_part_ins(po: PartitionOps, cs: Seq<Seq<Tensor>>, k: nat)
    requires
        k < 2,
        halves(po),
        are_whole_inputs(cs),
    ensures
        slices_defined(wit_policy(), po, cs, k as int),
        part_inputs(wit_policy(), po, cs, k as int) == half_ins(cs, k),
{
    assert(half_ops(po, k));
    lemma_slice_half(po.in_slices[0]->Some_0[k as int], cs[0][0], k);
    assert(cs[0] =~= seq![cs[0][0]]);
    let ins = part_inputs(wit_policy(), po, cs, k as int);
    assert(ins[0] =~= seq![half_of(cs[0][0], k)]);
    assert(ins =~= half_ins(cs, k));
}

/// Part `k`'s exact result is the product of its half.
proof fn lemma_part_is(po: PartitionOps, ins: Seq<Seq<Tensor>>, k: nat, a: Tensor)
    requires
        k < 2,
        halves(po),
        matvec_ok(ins, a),
    ensures
        (wit_policy().exact)(po.parts[k as int], ins) == Some(a),
{
    assert(half_ops(po, k));
    assert(k == 0 || k == 1);
    lemma_exact_is(po.parts[k as int], ins, a);
}

/// Where both parts are defined, the inputs are whole ones, and each part's result is a product.
proof fn lemma_parts_defined(po: PartitionOps, cs: Seq<Seq<Tensor>>) -> (r: (Tensor, Tensor))
    requires
        halves(po),
        forall|k: int|
            0 <= k < 2 ==> slices_defined(wit_policy(), po, cs, k) && (#[trigger] (
            wit_policy().exact)(po.parts[k], part_inputs(wit_policy(), po, cs, k))) is Some,
    ensures
        are_whole_inputs(cs),
        matvec_ok(half_ins(cs, 0), r.0),
        matvec_ok(half_ins(cs, 1), r.1),
{
    let p = wit_policy();
    assert(half_ops(po, 0) && half_ops(po, 1));
    let (i0, i1) = (part_inputs(p, po, cs, 0), part_inputs(p, po, cs, 1));
    lemma_exact(po.parts[0], i0);
    lemma_exact(po.parts[1], i1);
    let r = ((p.exact)(po.parts[0], i0)->Some_0, (p.exact)(po.parts[1], i1)->Some_0);
    assert(matvec_ok(i0, r.0) && matvec_ok(i1, r.1));
    assert(i0.len() == cs.len() && i0[0].len() == cs[0].len() && i0[1] == cs[1]);
    assert(cs[0] =~= seq![cs[0][0]]);
    assert(slices_defined(p, po, cs, 0));
    assert(po.in_slices[0] is Some && 0 <= 0 < cs[0].len());
    lemma_slice_even(po.in_slices[0]->Some_0[0], cs[0][0], 0);
    lemma_part_ins(po, cs, 0);
    lemma_part_ins(po, cs, 1);
    r
}

/// The products of the two halves have one length.
proof fn lemma_half_lens(cs: Seq<Seq<Tensor>>, a: Tensor, b: Tensor)
    requires
        are_whole_inputs(cs),
        matvec_ok(half_ins(cs, 0), a),
        matvec_ok(half_ins(cs, 1), b),
    ensures
        a.len() == b.len(),
{
    let n = cs[1][0].len() as int;
    let w = cs[0][0];
    lemma_half_at(w);
    assert(half_of(w, 0).len() == w.len() / 2 && half_of(w, 1).len() == w.len() / 2);
    assert(half_ins(cs, 0)[0][0].len() == a.len() * n && half_ins(cs, 1)[0][0].len() == b.len()
        * n);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, a.len() as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, b.len() as int);
    vstd::arithmetic::mul::lemma_mul_equality_converse(n, a.len() as int, b.len() as int);
}

/// The parts' results, as the combine's inputs.
proof fn lemma_centers(po: PartitionOps, cs: Seq<Seq<Tensor>>, a: Tensor, b: Tensor)
    requires
        halves(po),
        are_whole_inputs(cs),
        matvec_ok(half_ins(cs, 0), a),
        matvec_ok(half_ins(cs, 1), b),
    ensures
        forall|k: int|
            0 <= k < 2 ==> slices_defined(wit_policy(), po, cs, k) && (#[trigger] (
            wit_policy().exact)(po.parts[k], part_inputs(wit_policy(), po, cs, k))) == Some(
                if k == 0 {
                    a
                } else {
                    b
                },
            ),
        exact_part_results(wit_policy(), po, cs) == seq![seq![a], seq![b]],
{
    lemma_part_ins(po, cs, 0);
    lemma_part_ins(po, cs, 1);
    lemma_part_is(po, half_ins(cs, 0), 0, a);
    lemma_part_is(po, half_ins(cs, 1), 1, b);
    assert(exact_part_results(wit_policy(), po, cs) =~= seq![seq![a], seq![b]]);
}

proof fn lemma_sum_exact()
    ensures
        partition_exact(wit_policy(), op_sum(), sum_ops()),
{
    let (p, po) = (wit_policy(), sum_ops());
    lemma_halves();
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op_sum(), cs)]
        (p.exact)(op_sum(), cs) is Some implies {
        &&& forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) is Some
        &&& (p.exact)(po.combine, exact_part_results(p, po, cs)) == (p.exact)(op_sum(), cs)
    } by {
        lemma_exact(op_sum(), cs);
        let t = (p.exact)(op_sum(), cs)->Some_0;
        assert(sum_ok(cs, t));
        let (a, b) = choose|a: Tensor, b: Tensor| #[trigger]
            half_product(cs, 0, a) && #[trigger] half_product(cs, 1, b) && add_ok(
                seq![seq![a], seq![b]],
                t,
            );
        lemma_centers(po, cs, a, b);
        lemma_exact_is(op_add(), seq![seq![a], seq![b]], t);
    }
}

proof fn lemma_sum_defined()
    ensures
        partition_defined(wit_policy(), op_sum(), sum_ops()),
{
    let (p, po) = (wit_policy(), sum_ops());
    lemma_halves();
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op_sum(), cs)]
        (forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) is Some) implies (p.exact)(op_sum(), cs) is Some by {
        let (a, b) = lemma_parts_defined(po, cs);
        lemma_half_lens(cs, a, b);
        let t = Seq::new(a.len(), |e: int| a[e] + b[e]);
        assert(add_ok(seq![seq![a], seq![b]], t));
        assert(half_product(cs, 0, a) && half_product(cs, 1, b));
        assert(sum_ok(cs, t));
        lemma_exact_is(op_sum(), cs, t);
    }
}

/// The halves of two joined rows of one length are the rows.
proof fn lemma_halves_of_join(a: Tensor, b: Tensor)
    requires
        a.len() == b.len(),
    ensures
        (a + b).len() % 2 == 0,
        half_of(a + b, 0) == a,
        half_of(a + b, 1) == b,
{
    let w = a + b;
    let n = a.len() as int;
    assert(w.len() == 2 * n);
    assert(w.len() / 2 == n);
    lemma_half_at(w);
    assert(half_of(w, 0) == w.subrange(0, n));
    assert(half_of(w, 1) == w.subrange(n, 2 * n));
    assert forall|e: int| 0 <= e < n implies #[trigger] w.subrange(0, n)[e] == a[e] by {
        assert(w[e] == a[e]);
    }
    assert forall|e: int| 0 <= e < n implies #[trigger] w.subrange(n, 2 * n)[e] == b[e] by {
        assert(w[n + e] == b[e]);
    }
    assert(w.subrange(0, n) =~= a);
    assert(w.subrange(n, 2 * n) =~= b);
}

proof fn lemma_head_exact()
    ensures
        partition_exact(wit_policy(), op_head(), head_ops()),
{
    let (p, po) = (wit_policy(), head_ops());
    lemma_halves();
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op_head(), cs)]
        (p.exact)(op_head(), cs) is Some implies {
        &&& forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) is Some
        &&& (p.exact)(po.combine, exact_part_results(p, po, cs)) == (p.exact)(op_head(), cs)
        &&& forall|k: int|
            0 <= k < po.parts.len() ==> (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) == (p.exact)(po.out_slices->Some_0[k], seq![seq![(p.exact)(op_head(), cs)->Some_0]])
    } by {
        lemma_exact(op_head(), cs);
        let t = (p.exact)(op_head(), cs)->Some_0;
        assert(logits_ok(cs, t));
        let (a, b) = choose|a: Tensor, b: Tensor| #[trigger]
            half_product(cs, 0, a) && #[trigger] half_product(cs, 1, b) && concat_ok(
                seq![seq![a], seq![b]],
                t,
            );
        lemma_centers(po, cs, a, b);
        lemma_exact_is(op_concat(), seq![seq![a], seq![b]], t);
        lemma_half_lens(cs, a, b);
        lemma_halves_of_join(a, b);
        lemma_slice_half(op_vslice(0), t, 0);
        lemma_slice_half(op_vslice(1), t, 1);
        assert(po.out_slices->Some_0[0] == op_vslice(0) && po.out_slices->Some_0[1] == op_vslice(
            1,
        ));
    }
}

proof fn lemma_head_defined()
    ensures
        partition_defined(wit_policy(), op_head(), head_ops()),
{
    let (p, po) = (wit_policy(), head_ops());
    lemma_halves();
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op_head(), cs)]
        (forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) is Some) implies (p.exact)(op_head(), cs) is Some by {
        let (a, b) = lemma_parts_defined(po, cs);
        let t = a + b;
        assert(concat_ok(seq![seq![a], seq![b]], t));
        assert(half_product(cs, 0, a) && half_product(cs, 1, b));
        assert(logits_ok(cs, t));
        lemma_exact_is(op_head(), cs, t);
    }
}

/// A half of zeros is zeros, of the length the cut gives.
proof fn lemma_half_zero(op: OpId, k: nat, n: nat)
    requires
        k < 2,
        op == op_slice(k) || op == op_hslice(k) || op == op_vslice(k),
    ensures
        slice_zero(wit_policy(), op, n, slice_len(n, 2, cut(1, 2), k as int)),
{
    lemma_cut_len();
    let ins = seq![seq![zero_tensor(n)]];
    if (wit_policy().exact)(op, ins) is Some {
        lemma_exact(op, ins);
        let t = (wit_policy().exact)(op, ins)->Some_0;
        assert(k == 0 || k == 1);
        assert(slice_ok(k, ins, t));
        assert(cut(1, 2)[k as int].len() == 1);
        assert(n * 1 / 2 == t.len());
        assert(t =~= zero_tensor(t.len()));
    }
}

proof fn lemma_zero(po: PartitionOps, axis: PartitionAxis)
    requires
        (po == sum_ops()) || (po == head_ops() && axis is Output),
    ensures
        partition_zero(wit_policy(), po, axis, 2, cut(1, 2)),
{
    let (p, parts) = (wit_policy(), cut(1, 2));
    lemma_halves();
    assert forall|i: int, k: int, n: nat|
        #![trigger (p.exact)(po.in_slices[i]->Some_0[k], seq![seq![zero_tensor(n)]])]
        0 <= i < po.in_slices.len() && po.in_slices[i] is Some && 0 <= k
            < parts.len() implies slice_zero(
        p,
        po.in_slices[i]->Some_0[k],
        n,
        slice_len(n, 2, parts, k),
    ) by {
        assert(i == 0);
        assert(half_ops(po, k as nat));
        lemma_half_zero(po.in_slices[i]->Some_0[k], k as nat, n);
    }
    assert forall|k: int, n: nat|
        #![trigger (p.exact)(po.out_slices->Some_0[k], seq![seq![zero_tensor(n)]])]
        po.out_slices is Some && 0 <= k < parts.len() implies slice_zero(
        p,
        po.out_slices->Some_0[k],
        n,
        slice_len(n, 2, parts, k),
    ) by {
        assert(k == 0 || k == 1);
        assert(po.out_slices->Some_0[k] == op_vslice(k as nat));
        lemma_half_zero(op_vslice(k as nat), k as nat, n);
    }
}

/// **The law library is exact under the run's policy.**
proof fn lemma_run_policy_ok()
    ensures
        policy_ok(wit_policy(), run_laws()),
{
    let (p, laws) = (wit_policy(), run_laws());
    assert(exact_in_rel(p)) by {
        reveal(exact_in_rel);
        lemma_witness_policy();
        assert forall|op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor|
            #![trigger (p.rel)(op, ins, t)]
            (p.exact)(op, ins) == Some(t) implies (p.rel)(op, ins, t) by {
            lemma_exact(op, ins);
        }
    }
    assert forall|op: OpId, axis: PartitionAxis, extent: nat, parts: Seq<ISet<nat>>|
        #![trigger (laws.partition)(op, axis, extent, parts)]
        (laws.partition)(op, axis, extent, parts) is Some && parts_cover(extent, parts) implies {
        &&& partition_exact(p, op, (laws.partition)(op, axis, extent, parts)->Some_0)
        &&& partition_defined(p, op, (laws.partition)(op, axis, extent, parts)->Some_0)
        &&& partition_zero(
            p,
            (laws.partition)(op, axis, extent, parts)->Some_0,
            axis,
            extent,
            parts,
        )
    } by {
        if op == op_sum() {
            lemma_sum_exact();
            lemma_sum_defined();
            lemma_zero(sum_ops(), axis);
        } else {
            lemma_head_exact();
            lemma_head_defined();
            lemma_zero(head_ops(), axis);
        }
    }
}

// ---------------------------------------------------------------- The run meets the theorem's
// premises
/// The environment the deployment is sealed against.
pub open spec fn run_env() -> SemanticsEnv {
    SemanticsEnv { policy: wit_policy(), laws: run_laws(), codecs: wit_codecs() }
}

/// The deployment passes the core's startup check, against a policy whose laws are exact.
pub(crate) proof fn lemma_run_sealed()
    ensures
        seal_data(wit_d(run_reference_graph(), run_split()), run_env()),
        policy_env_ok(run_env()),
        env_matches(run_env(), wit_sem()),
{
    lemma_run_model();
    lemma_run_lens();
    lemma_run_policy_ok();
    lemma_run_codecs_ok();
    lemma_split_seal_data(run_reference_graph(), run_split(), run_shape(), wit_codec(), run_env());
}

/// The run is one the core admits.
proof fn lemma_run_reachable()
    ensures
        reachable(wit_sem(), wit_d(run_reference_graph(), run_split()), wit_run()),
{
    lemma_run_model();
    lemma_run_lens();
    lemma_witness_submissions(run_reference_graph(), run_split());
    lemma_witness_reachable(run_reference_graph(), run_split());
}

/// **The device row holds of the run** (`device_safe`), its two collectives a record included; and
/// so does every op's entry facts.
pub proof fn lemma_run_device_safe()
    ensures
        device_safe(wit_d(run_reference_graph(), run_split()), wit_run()),
        forall|i: int|
            0 <= i < 64 ==> #[trigger] op_entry_facts_hold(
                wit_d(run_reference_graph(), run_split()),
                wit_run(),
                i,
            ),
{
    lemma_run_model();
    lemma_run_sealed();
    lemma_run_reachable();
    assert(seal_physical(wit_d(run_reference_graph(), run_split())));
    lemma_reachable_int_carry(wit_sem(), wit_d(run_reference_graph(), run_split()), wit_run());
    reveal(reachable);
    let (d, r) = (wit_d(run_reference_graph(), run_split()), wit_run());
    coral_theorems::execution::run::past_run::lemma_finished_run_safe(d, r);
    lemma_physical_safety(d, r);
    lemma_wit_run();
    assert forall|i: int| 0 <= i < 64 implies #[trigger] op_entry_facts_hold(d, r, i) by {
        assert(r.trace.ops[i] == wit_op(i as nat));
    }
}

/// The conclusion of `theorem_serve` for every token of the run: one valuation explains the
/// optimized graph, and each token's value is clean and is what the run emitted.
#[verifier::opaque]
pub open spec fn tokens_explained(g1: OperatorGraph, p: WeightCuts) -> bool {
    let (d, r, sem) = (wit_d(g1, p), wit_run(), wit_sem());
    exists|env: Env| #[trigger]
        explains(evaluation_context_of(sem, d, r), run_taint(sem, d, r), env) && forall|k: int|
            #![trigger r.emitted[k]]
            0 <= k < r.emitted.len() ==> {
                &&& clean(
                    evaluation_context_of(sem, d, r),
                    run_taint(sem, d, r),
                    r.emitted[k].value,
                )
                &&& env.contains_key(r.emitted[k].value)
                &&& env[r.emitted[k].value] == Outcome::Ok(r.emitted[k].out)
            }
}

proof fn lemma_tokens_explained(pe: SemanticsEnv, g1: OperatorGraph, p: WeightCuts)
    requires
        seal_data(wit_d(g1, p), pe),
        policy_env_ok(pe),
        env_matches(pe, wit_sem()),
        reachable(wit_sem(), wit_d(g1, p), wit_run()),
    ensures
        tokens_explained(g1, p),
{
    reveal(tokens_explained);
    lemma_witness_serves(pe, g1, p);
}

/// **The premises of `theorem_serve` hold of the run**, and so does the conclusion: one
/// valuation explains the optimized graph, and every token the run emits is clean and is that
/// valuation's value.
pub proof fn lemma_run_serves()
    ensures
        ({
            let (d, r, sem) = (wit_d(run_reference_graph(), run_split()), wit_run(), wit_sem());
            &&& seal_data(d, run_env()) && policy_env_ok(run_env()) && env_matches(run_env(), sem)
            &&& reachable(sem, d, r)
            &&& r.emitted.len() == 2
            &&& tokens_explained(run_reference_graph(), run_split())
        }),
{
    lemma_run_sealed();
    lemma_run_reachable();
    lemma_tokens_explained(run_env(), run_reference_graph(), run_split());
    lemma_wit_run();
    assert(wit_run().emitted.len() == 2);
}

} // verus!
