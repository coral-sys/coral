//! The deployment's startup check (`seal_data`): the data check of the model graph and the
//! certificate (`admissible_data`), and the checks of the two plans.
use crate::copy::*;
use crate::full::*;
use crate::head_model::*;
use crate::head_units::*;
use crate::ingress_copy::*;
use crate::joint::*;
use crate::local::*;
use crate::model::*;
use crate::ranks::*;
use crate::token::*;
use crate::sampler::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use crate::uploads::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{operand_within, operands_within, plan_runs, run_can_call};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use crate::deploy::*;
#[cfg(verus_keep_ghost)]
use crate::expansion::lemma_split_expands;
#[cfg(verus_keep_ghost)]
use crate::plain::takes_no_other_item;
#[cfg(verus_keep_ghost)]
use crate::launches::{lemma_split_comms, lemma_split_joints, lemma_split_launches};
#[cfg(verus_keep_ghost)]
use crate::startup_bind::lemma_split_bindings_static;
#[cfg(verus_keep_ghost)]
use crate::startup_conflicts::lemma_split_conflicts_ok;
#[cfg(verus_keep_ghost)]
use crate::startup_reach::{lemma_split_closed, lemma_split_reaching};
#[cfg(verus_keep_ghost)]
use crate::startup_shape::{lemma_full_slice_lens_agree, lemma_split_bodies};

verus! {

// ---------------------------------------------------------------- The certificate's data check
/// `l * c` divides by `e` when `l` does.
proof fn lemma_mod_mul(l: int, c: int, e: int)
    requires
        e > 0,
        l % e == 0,
    ensures
        (l * c) % e == 0,
{
    let q = l / e;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(l, e);
    assert(l * c == (q * c) * e) by {
        vstd::arithmetic::mul::lemma_mul_is_commutative(e, q);
        vstd::arithmetic::mul::lemma_mul_is_associative(q, e, c);
        vstd::arithmetic::mul::lemma_mul_is_commutative(e, c);
        vstd::arithmetic::mul::lemma_mul_is_associative(q, c, e);
    }
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(q * c, e);
}

/// The reference graph's rewritten nodes and the norm's one consumer edge.
proof fn lemma_model_nodes(g1: OperatorGraph, p: WeightCuts)
    requires
        is_model(g1, p),
    ensures
        g1.nodes.contains_key(f_norm()) && g1.nodes[f_norm()] == node(op_norm(), seq![cur(n_x())]),
        g1.nodes.contains_key(n_sum()) && g1.nodes[n_sum()] == node(
            op_sum(),
            seq![loaded(n_w()), cur(f_norm())],
        ),
        g1.nodes.contains_key(n_logits()) && g1.nodes[n_logits()] == node(
            op_head(),
            seq![loaded(n_hw()), cur(g1_final_norm())],
        ),
        forall|c: GraphNodeId| #[trigger] g1.nodes.contains_key(c) <==> is_reference_graph_full(c),
        forall|c: GraphNodeId|
            is_reference_graph_full(c) ==> #[trigger] g1.nodes[c] == reference_graph_full(c),
        g1.kinds == full_kinds(),
{
    lemma_model_fields(g1, p);
    assert(is_reference_graph_full(f_norm()) && is_reference_graph_full(n_sum())
        && is_reference_graph_full(n_logits()));
}

/// The norm's copy: continuous, and its one consumer edge in the reference graph (the sum's) reads
/// copy 0.
proof fn lemma_norm_rewrite_ok(g1: OperatorGraph, p: WeightCuts)
    requires
        is_model(g1, p),
    ensures
        rewrite_ok(g1, f_norm(), full_cert(p).rewrites[f_norm()]),
{
    lemma_model_nodes(g1, p);
    lemma_full_cert(p);
    assert(g1.kinds[op_norm()] is Continuous);
    let uses = norm_uses();
    assert forall|c: GraphNodeId, i: int|
        g1.nodes.contains_key(c) && 0 <= i < g1.nodes[c].inputs.len()
            && #[trigger] g1.nodes[c].inputs[i].source == f_norm() implies {
        &&& uses.contains_key(ConsumerUse { consumer: c, input: i as nat })
        &&& uses[ConsumerUse { consumer: c, input: i as nat }] < 2
    } by {
        assert(c == n_sum() && i == 1);
        assert(ConsumerUse { consumer: c, input: i as nat } == f_edge(n_sum()));
    }
}

/// The law environment lists the sum's split ops, and the reference graph's kinds list them as
/// continuous.
proof fn lemma_sum_ops_listed(g1: OperatorGraph, p: WeightCuts)
    requires
        g1.kinds == full_kinds(),
        (g1.laws.partition)(op_sum(), PartitionAxis::Reduction, p.extent, cut(p.half, p.extent))
            == Some(sum_ops()),
    ensures
        part_ops_listed(g1, op_sum(), PartitionAxis::Reduction, p.extent, cut(p.half, p.extent), 2),
{
    let po = sum_ops();
    assert forall|i: int| #![trigger po.in_axes[i]] 0 <= i < 2 implies (po.in_axes[i] is Some
        <==> po.in_slices[i] is Some) && slice_ops_listed(g1, po.in_slices[i], 2) by {
        if i == 0 {
            let ops = seq![op_slice(0), op_slice(1)];
            assert(po.in_slices[0] == Some(ops));
            assert forall|k: int| 0 <= k < 2 implies g1.kinds.contains_key(#[trigger] ops[k])
                && g1.kinds[ops[k]] is Continuous by {}
        }
    }
    assert forall|k: int| 0 <= k < 2 implies computed_kind(g1, #[trigger] po.parts[k]) by {}
}

/// The sum's split over the hidden index: the cut covers it, is contiguous, and the law environment
/// lists its ops.
proof fn lemma_sum_rewrite_ok(g1: OperatorGraph, p: WeightCuts)
    requires
        is_model(g1, p),
        split_ok(p),
    ensures
        rewrite_ok(g1, n_sum(), full_cert(p).rewrites[n_sum()]),
{
    lemma_model_nodes(g1, p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    lemma_cut_cover(p.half, p.extent);
    lemma_sum_ops_listed(g1, p);
}

/// The law environment lists the logits' split ops (with the output's slices), and the reference
/// graph's kinds list them as continuous.
proof fn lemma_head_ops_listed(g1: OperatorGraph, p: WeightCuts)
    requires
        g1.kinds == full_kinds(),
        (g1.laws.partition)(
            op_head(),
            PartitionAxis::Output,
            p.vocab_extent,
            cut(p.vocab_half, p.vocab_extent),
        ) == Some(head_ops()),
    ensures
        part_ops_listed(
            g1,
            op_head(),
            PartitionAxis::Output,
            p.vocab_extent,
            cut(p.vocab_half, p.vocab_extent),
            2,
        ),
{
    let po = head_ops();
    assert forall|i: int| #![trigger po.in_axes[i]] 0 <= i < 2 implies (po.in_axes[i] is Some
        <==> po.in_slices[i] is Some) && slice_ops_listed(g1, po.in_slices[i], 2) by {
        if i == 0 {
            let ops = seq![op_hslice(0), op_hslice(1)];
            assert(po.in_slices[0] == Some(ops));
            assert forall|k: int| 0 <= k < 2 implies g1.kinds.contains_key(#[trigger] ops[k])
                && g1.kinds[ops[k]] is Continuous by {}
        }
    }
    let outs = seq![op_vslice(0), op_vslice(1)];
    assert(po.out_slices == Some(outs));
    assert forall|k: int| 0 <= k < 2 implies g1.kinds.contains_key(#[trigger] outs[k])
        && g1.kinds[outs[k]] is Continuous by {}
    assert forall|k: int| 0 <= k < 2 implies computed_kind(g1, #[trigger] po.parts[k]) by {}
}

/// The logits' split over the vocabulary: the cut covers it, is contiguous, and the law environment
/// lists its ops.
proof fn lemma_logits_rewrite_ok(g1: OperatorGraph, p: WeightCuts)
    requires
        is_model(g1, p),
        split_ok(p),
    ensures
        rewrite_ok(g1, n_logits(), full_cert(p).rewrites[n_logits()]),
{
    lemma_model_nodes(g1, p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    lemma_cut_cover(p.vocab_half, p.vocab_extent);
    lemma_head_ops_listed(g1, p);
}

/// No slice is rounded: the two sliced inputs are the weights, whose lengths divide by their cut's
/// extent (`is_model`).
proof fn lemma_full_slice_lens(g1: OperatorGraph, p: WeightCuts)
    requires
        is_model(g1, p),
        split_ok(p),
    ensures
        slice_lens_exact(g1, full_cert(p)),
{
    lemma_model_nodes(g1, p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    let cert = full_cert(p);
    assert forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) implies match cert.rewrites[n] {
        Rewrite::Partition { axis, extent, parts } => extent > 0 && match (g1.laws.partition)(
            g1.nodes[n].op,
            axis,
            extent,
            parts,
        ) {
            Some(po) => forall|s: StepId, i: int, k: int|
                #![trigger po.in_axes[i], parts[k], src_len(g1, n, s, i)]
                0 <= i < po.in_axes.len() && po.in_axes[i] is Some && 0 <= k < parts.len() && i
                    < g1.nodes[n].inputs.len() ==> ((src_len(g1, n, s, i) * parts[k].len()) as int)
                    % (extent as int) == 0,
            None => false,
        },
        _ => true,
    } by {
        if n == n_sum() {
            let parts = cut(p.half, p.extent);
            let po = sum_ops();
            assert forall|s: StepId, i: int, k: int|
                #![trigger po.in_axes[i], parts[k], src_len(g1, n, s, i)]
                0 <= i < po.in_axes.len() && po.in_axes[i] is Some && 0 <= k < parts.len() && i
                    < g1.nodes[n].inputs.len() implies ((src_len(g1, n, s, i)
                * parts[k].len()) as int) % (p.extent as int) == 0 by {
                assert(i == 0);
                assert(src_len(g1, n, s, i) == (g1.lens)(ValueId { step: s, node: n_w() }));
                lemma_mod_mul(src_len(g1, n, s, i) as int, parts[k].len() as int, p.extent as int);
            }
        } else if n == n_logits() {
            let parts = cut(p.vocab_half, p.vocab_extent);
            let po = head_ops();
            assert forall|s: StepId, i: int, k: int|
                #![trigger po.in_axes[i], parts[k], src_len(g1, n, s, i)]
                0 <= i < po.in_axes.len() && po.in_axes[i] is Some && 0 <= k < parts.len() && i
                    < g1.nodes[n].inputs.len() implies ((src_len(g1, n, s, i)
                * parts[k].len()) as int) % (p.vocab_extent as int) == 0 by {
                assert(i == 0);
                assert(src_len(g1, n, s, i) == (g1.lens)(ValueId { step: s, node: n_hw() }));
                lemma_mod_mul(
                    src_len(g1, n, s, i) as int,
                    parts[k].len() as int,
                    p.vocab_extent as int,
                );
            }
        }
    }
}

/// **The certificate's data check holds for the whole model**: the reference graph (`is_model`) and
/// the certificate that copies the norms, splits the sum over the hidden index and the logits over
/// the vocabulary. Premise: both cuts are proper.
pub proof fn lemma_split_admissible_data(g1: OperatorGraph, p: WeightCuts)
    requires
        is_model(g1, p),
        split_ok(p),
    ensures
        admissible_data(g1, full_cert(p)),
{
    let cert = full_cert(p);
    lemma_split_expands(g1, p);
    lemma_model_wf(g1, p);
    lemma_model_nodes(g1, p);
    lemma_full_cert(p);
    lemma_norm_rewrite_ok(g1, p);
    lemma_sum_rewrite_ok(g1, p);
    lemma_logits_rewrite_ok(g1, p);
    lemma_fnorm_rewrite_ok(g1, p);
    lemma_full_slice_lens(g1, p);
    lemma_full_slice_lens_agree(g1, p);
    lemma_full_derived(g1, cert, p);
    lemma_full_wf(derive(g1, cert));
    assert forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) implies g1.nodes.contains_key(n) && n.sub == 0 && rewrite_ok(
        g1,
        n,
        cert.rewrites[n],
    ) by {
        assert(is_reference_graph_full(n));
    }
}

// ---------------------------------------------------------------- The startup check
/// The deployment's own premises: the source premises on the reference graph and the cuts, a proper
/// shape, and the optimized graph's value lengths being that shape (the frames pin them).
pub open spec fn split_premises(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
) -> bool {
    &&& split_source_ok(g1, p)
    &&& shape_ok(z)
    &&& shape_lens(optimized_graph(d_split(g1, p, z, codec)), z)
}

/// The plans' checks of the startup check: the clauses of `seal` that read the plans.
#[verifier::opaque]
pub open spec fn plans_sealed(d: Deployment) -> bool {
    &&& plans_have_contracts(d)
    &&& plans_forward(d)
    &&& plans_closed(d)
    &&& bindings_static_ok(d)
    &&& reaching_defs_ok(d)
    &&& devices_ok(d)
    &&& events_touch_own_devices(d)
    &&& plan_accesses_safe(d)
    &&& joints_plain(d)
    &&& collectives_call_every_device(d)
}

/// Each of the plans' checks holds: units and contracts, forward order and closure (startup_reach),
/// the bindings (startup_bind), reaching definitions (startup_reach), the device table (deploy),
/// launches on their devices (launches) and what the collectives state (launches), and conflicts
/// (startup_conflicts).
proof fn lemma_split_plans_sealed(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        split_premises(g1, p, z, codec),
    ensures
        plans_sealed(d_split(g1, p, z, codec)),
        units_wf(d_split(g1, p, z, codec)),
        bodies_not_leaves(d_split(g1, p, z, codec)),
{
    reveal(plans_sealed);
    lemma_split_have_contracts(g1, p, z, codec);
    lemma_split_forward(g1, p, z, codec);
    lemma_split_closed(g1, p, z, codec);
    lemma_split_bindings_static(g1, p, z, codec);
    lemma_split_reaching(g1, p, z, codec);
    lemma_split_devices_ok(g1, p, z, codec);
    lemma_split_launches(g1, p, z, codec);
    lemma_split_joints(g1, p, z, codec);
    lemma_split_comms(g1, p, z, codec);
    lemma_split_conflicts_ok(g1, p, z, codec);
    lemma_split_units_wf(g1, p, z, codec);
    lemma_split_bodies(g1, p, z, codec);
}

/// A contract of one body value whose operands are its first ports, two or three.
proof fn lemma_ports_alone(k: KernelContract)
    requires
        k.body.len() == 1,
        k.body[0].args == seq![Operand::Input(0), Operand::Input(1)] || k.body[0].args == seq![
            Operand::Input(0),
            Operand::Input(1),
            Operand::Input(2),
        ],
    ensures
        takes_no_other_item(k),
{
    assert forall|b: int, a: int|
        #![trigger k.body[b].args[a]]
        0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() implies !(k.body[b].args[a] is Carry)
        && !(k.body[b].args[a] is Extended) by {
        assert(b == 0 && (a == 0 || a == 1 || a == 2));
        assert(k.body[0].args[a] == Operand::Input(a as nat));
    }
}

/// None of the thirty-five contracts has an operand that takes a value of another item.
proof fn lemma_contract_takes_no_other_item(k: nat, codec: CodecId)
    requires
        k < 35,
    ensures
        takes_no_other_item(split_contract(k, codec)),
{
    if k < 2 {
        lemma_local_contract(shard_local(w_shard(k), codec));
    } else if k < 4 {
        lemma_local_contract(norm_local((k - 2) as nat, codec));
    } else if k < 6 {
        lemma_local_contract(part_local((k - 4) as nat, codec));
    } else if k == 6 {
        reveal(reduce_contract);
        lemma_joint_contract(reduce_joint(codec));
    } else if k < 9 {
        lemma_local_contract(shard_local(hw_shard((k - 7) as nat), codec));
    } else if k < 11 {
        lemma_local_contract(share_local((k - 9) as nat, codec));
    } else if k == 11 {
        reveal(gather_contract);
        lemma_ports_alone(gather_contract(codec));
    } else if k < 14 {
        lemma_permute_contract((k - 12) as nat, codec);
    } else if k == 14 {
        reveal(sampler_contract);
        lemma_ports_alone(sampler_contract(sample_codecs(codec)));
    } else if k < 17 {
        lemma_local_contract(fnorm_local((k - 15) as nat, codec));
    } else if k < 19 {
        lemma_copy_contract(shard_copy(w_shard((k - 17) as nat), codec));
    } else if k < 21 {
        lemma_copy_contract(shard_copy(hw_shard((k - 19) as nat), codec));
    } else if k < 34 {
        reveal(copy_contract);
        reveal(fact_copy);
    }
}

/// The contract that a plan runs is one that the deployment has.
proof fn lemma_runs_one_of_its_contracts(d: Deployment, q: nat, c: ContractId)
    requires
        plans_have_contracts(d) && q < d.plans.len() && plan_runs(d, (q, c)),
    ensures
        d.contracts.contains_key(c),
{
    reveal(plan_runs);
    let u = choose|u: int|
        0 <= u < d.plans[q as int].units.len() && (#[trigger] plan_unit(d, q, u)).contract == c;
    assert(0 <= u < d.plans[q as int].units.len() && d.plans[q as int].units[u].contract == c);
}

/// An operand that is a port or a body value of the item itself names no other item.
proof fn lemma_plain_within(k: KernelContract, args: Args, m: Mem, i: int, (b, a): (int, int))
    requires
        takes_no_other_item(k) && 0 <= b < k.body.len() && 0 <= a < k.body[b].args.len(),
    ensures
        operand_within(k, args, m, k.body[b].args[a], i),
{
    reveal(operand_within);
    assert(!(k.body[b].args[a] is Carry) && !(k.body[b].args[a] is Extended));
}

/// **No operand of the two plans takes a value of an item that the core's words do not name**
/// (`seal`'s `operands_within`): each is a port or a value of its own item.
proof fn lemma_split_operands_within(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        plans_have_contracts(d_split(g1, p, z, codec)),
    ensures
        operands_within(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    reveal(operands_within);
    assert forall|at: (nat, ContractId), args: Args, m: Mem, i: int, b: int, a: int|
        #![trigger run_can_call(d, at, args, m, i), d.contracts[at.1].body[b].args[a]]
        at.0 < d.plans.len() && run_can_call(d, at, args, m, i) && 0 <= b
            < d.contracts[at.1].body.len() && 0 <= a
            < d.contracts[at.1].body[b].args.len() implies operand_within(
        d.contracts[at.1],
        args,
        m,
        d.contracts[at.1].body[b].args[a],
        i,
    ) by {
        reveal(run_can_call);
        let (q, c) = at;
        assert(plan_runs(d, (q, c)));
        lemma_runs_one_of_its_contracts(d, q, c);
        lemma_split_has(codec);
        lemma_split_contract_at(codec, at.1);
        lemma_contract_takes_no_other_item(at.1.0, codec);
        lemma_plain_within(d.contracts[at.1], args, m, i, (b, a));
    }
}

/// **The startup data check**: the certificate's data, the law environment, the streams and every
/// plan check.
pub proof fn lemma_split_seal_data(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    pe: SemanticsEnv,
)
    requires
        split_premises(g1, p, z, codec),
        pe.laws == g1.laws,
    ensures
        seal_data(d_split(g1, p, z, codec), pe),
{
    lemma_split_admissible_data(g1, p);
    lemma_split_plans_sealed(g1, p, z, codec);
    reveal(plans_sealed);
    lemma_split_operands_within(g1, p, z, codec);
}

} // verus!
