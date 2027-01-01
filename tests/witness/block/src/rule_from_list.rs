//! The policy and the step rule as rows of plan data give them, read over the op families of the
//! deployment. So the checks that the plan verifier makes of a step rule can be asked of this
//! deployment: **the step rule was checked against it** (`lemma_rule_checked`), for every plan data
//! that denotes the deployment and has these rows (`says_block`).
//!
//! **What is not shown**: that some plan data says all this. It holds vectors, which no proof can
//! build, so it is a parameter here.
use crate::model::*;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::startup_graph::*;
use crate::toy_op::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::deploy::{rule_fits_deployment, op_is, params_of};
use coral_decode_rules::block::families::{BlockIds, Unmask};
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::graph::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::ops::{unmask_attrs, unmask_wf};
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::rule::*;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{cert_den, GraphData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::{links_at_bases, output_kept, words_kept};
use coral_plan_ir::plugin::decode::DecodeSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::{ids_distinct, IdList};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_checked;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;
// The `@` of a string and a slice: vstd's View trait, which the core's `View` type hides in the
// globs above.
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{
    LeafDependence, LinksV, no_lookback_reads, closed_over_request_local, reads_parent,
    output_computed, input_token_look_back_confined,
};

verus! {

// ---------------------------------------------------------------- The rows
/// The family and the words of op row `i`.
pub open spec fn row_is(spec: RegisteredSpec, i: nat) -> bool {
    if i == 1 {
        spec.id@ == BlockIds::id() && attr_words(spec.attributes@) == ids_attr_words()
    } else if i == 4 {
        spec.id@ == Unmask::id() && attr_words(spec.attributes@) == unmask_words()
    } else {
        spec.id@ == ToyOp::id() && attr_words(spec.attributes@) == seq![
            if i == 0 {
                0nat
            } else if i == 2 {
                1nat
            } else {
                2nat
            },
        ]
    }
}

/// The op rows of the deployment: one a node.
pub open spec fn op_specs(ops: Seq<RegisteredSpec>) -> bool {
    ops.len() == 5 && forall|i: int| 0 <= i < 5 ==> row_is(#[trigger] ops[i], i as nat)
}

/// **`dd` is plan data of the deployment, with these rows.**
pub open spec fn says_block(dd: DeploymentData) -> bool {
    dd.den() == block_d() && op_specs(dd.policy.ops@)
}

// ---------------------------------------------------------------- The policy
/// The three families have different ids.
proof fn lemma_ids()
    ensures
        ids_distinct::<BlockOps>(),
        BlockOps::index_of(Unmask::id()) == 0,
        BlockOps::index_of(BlockIds::id()) == 1,
        BlockOps::index_of(ToyOp::id()) == 2,
{
    reveal(ids_distinct);
    reveal_strlit("coral-witness/toy-op");
    reveal_strlit("coral/unmask");
    reveal_strlit("coral/block-ids");
    assert("coral-witness/toy-op"@.len() == 20 && "coral/unmask"@.len() == 12
        && "coral/block-ids"@.len() == 15);
}

/// **The deployment's policy is the one that the op rows give.**
pub proof fn lemma_policy(ops: Seq<RegisteredSpec>)
    requires
        op_specs(ops),
    ensures
        operator_semantics_of::<BlockOps>(ops) == block_policy(),
{
    reveal(operator_semantics_of);
    reveal(block_policy);
    lemma_ids();
    let (a, b) = (operator_semantics_of::<BlockOps>(ops), block_policy());
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>| #[trigger]
        (a.exact)(op, ins) == (b.exact)(op, ins) by {
        assert(op == OpId(op.0));
        if op.0 < 5 {
            assert(row_is(ops[op.0 as int], op.0));
            assert(seq![0nat][0] == 0 && seq![1nat][0] == 1 && seq![2nat][0] == 2);
        }
    }
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor| #[trigger]
        (a.rel)(op, ins, out) == (b.rel)(op, ins, out) by {
        assert(op == OpId(op.0));
        if op.0 < 5 {
            assert(row_is(ops[op.0 as int], op.0));
            assert(seq![0nat][0] == 0 && seq![1nat][0] == 1 && seq![2nat][0] == 2);
        }
    }
    assert(a.rel =~= b.rel);
    assert(a.exact =~= b.exact);
}

// ---------------------------------------------------------------- The rule's place in the graph
/// The links that the rule's words name.
pub open spec fn rule_links() -> LinksV {
    round_links(node(0), node(4))
}

/// `g` has the reference graph's tables.
pub open spec fn same_tables(g: OperatorGraph) -> bool {
    g.nodes == block_reference_graph().nodes && g.kinds == block_reference_graph().kinds && g.stages
        == block_reference_graph().stages && g.outputs == block_reference_graph().outputs
}

/// The links' fields.
pub proof fn lemma_links_are()
    ensures
        ({
            let l = rule_links();
            &&& l.across == EdgeId(0) && l.within == EdgeId(0) && l.input_edge == EdgeId(2)
                && l.load_edge == EdgeId(1)
            &&& l.kept == seq![EdgeId(2)] && l.leaves == Seq::<
                (GraphNodeId, LeafDependence),
            >::empty()
            &&& l.input_node == node(0) && l.output == node(4) && !l.input_first && !l.fed
                && l.feed is None && l.aux_input_kinds.len() == 0
            &&& l.input_stage == prompt_stage() && l.first_stage == round_stage() && l.stage
                == round_stage() && l.load_stage == load_stage()
        }),
        prompt_stage() != round_stage() && prompt_stage() != load_stage() && round_stage()
            != load_stage(),
{
    reveal(round_links);
}

/// A prompt token reads nothing; a round reads the block of the round before.
proof fn lemma_stages(g: OperatorGraph)
    requires
        same_tables(g),
    ensures
        stages_ok(g, rule_links()),
        windows_ok(g, rule_links()),
        device_feed_ok(g, rule_links()),
{
    lemma_links_are();
    let l = rule_links();
    assert(!reads_back(g, l, prompt_stage())) by {
        reveal(reads_back);
    }
    assert(reads_back(g, l, round_stage())) by {
        reveal(reads_back);
        assert(is_node(node(1)));
        assert(g.stages[round_stage()].contains(node(1)));
        assert(reads_parent(g.nodes[node(1)].inputs[1], l));
    }
    assert(g.stages[prompt_stage()].contains(node(0)) && !g.stages[round_stage()].contains(
        node(0),
    ));
    reveal(stages_ok);
    reveal(windows_ok);
    reveal(device_feed_ok);
    assert(l.kept[0] == EdgeId(2));
}

/// The prompt is the one client leaf; the weight is read from the load step alone.
proof fn lemma_leaves(g: OperatorGraph)
    requires
        same_tables(g),
    ensures
        leaves_covered(g, rule_links()),
        local_leaves_stay(g, rule_links()),
        weights_loaded(g, rule_links()),
{
    lemma_links_are();
    let l = rule_links();
    assert(leaves_covered(g, l)) by {
        reveal(leaves_covered);
        reveal(LinksV::names);
        assert(is_node(node(0)));
    }
    assert(local_leaves_stay(g, l)) by {
        reveal(local_leaves_stay);
        reveal(closed_over_request_local);
        reveal(no_lookback_reads);
        // The block is read by the round after it, and by no node of its own round.
        let t = ISet::<GraphNodeId>::empty().insert(l.output);
        assert(closed_over_request_local(g, l, t) && no_lookback_reads(g, l, t) && t.contains(
            l.output,
        ));
    }
    reveal(weights_loaded);
    reveal(load_stage_ok);
}

/// **The rule's place fits a graph with these tables.**
pub proof fn lemma_links(g: OperatorGraph)
    requires
        same_tables(g),
    ensures
        links_ok(g, rule_links()),
{
    lemma_links_are();
    lemma_stages(g);
    lemma_leaves(g);
    assert(rule_links().kept[0] == rule_links().input_edge);
    assert(output_computed(g, rule_links())) by {
        assert(is_node(node(4)));
    }
    // A step that takes in a row is a prompt token, which reads nothing.
    assert(input_token_look_back_confined(g, rule_links())) by {
        reveal(input_token_look_back_confined);
    }
    coral_runtime_plugin::plugin::request_map::lemma_no_kind_fits(g, rule_links());
    reveal(links_ok);
}

// ---------------------------------------------------------------- The rule and the plan data
/// What the rule's words spell.
pub proof fn lemma_params()
    ensures
        ({
            let p = params_of(block_words());
            &&& p.context == 1 && p.pad == 3 && p.prompt_node == node(0) && p.ids_node == node(1)
                && p.emit == node(4)
            &&& p.unmask.places == 3 && p.unmask.block == 2 && p.unmask.vocab == 3 && p.unmask.mask
                == 2 && p.unmask.schedule == seq![1nat, 2nat]
        }),
{
    reveal(params_of);
    assert(block_words().len() == 11);
    assert(block_words().subrange(9, 11) =~= seq![1nat, 2nat]);
}

/// **The rule's words fit the deployment.**
proof fn lemma_fits_block(dd: DeploymentData)
    requires
        says_block(dd),
    ensures
        rule_fits_deployment(dd, params_of(block_words())),
{
    lemma_block_deployment();
    lemma_params();
    let (d, p) = (dd.den(), params_of(block_words()));
    reveal(rule_fits_deployment);
    assert(shape_ok(d, p)) by {
        reveal(shape_ok);
        assert(unmask_wf(p.unmask)) by {
            reveal(unmask_wf);
        }
        assert(is_node(node(0)) && is_node(node(1)) && is_node(node(4)));
        assert(emit_shape(d, p)) by {
            reveal(emit_shape);
        }
        assert(ids_shape(d, p)) by {
            reveal(ids_shape);
        }
    }
    reveal(op_is);
    assert(row_is(dd.policy.ops@[1], 1) && row_is(dd.policy.ops@[4], 4));
    assert(seq![3nat, 2nat, 3nat, 2nat] + seq![1nat, 2nat] =~= unmask_words());
}

/// The data's certificate leaves the block's node as it is.
proof fn lemma_kept_output(dd: DeploymentData)
    requires
        says_block(dd),
    ensures
        output_kept(dd, rule_links()),
{
    lemma_block_deployment();
    lemma_links_are();
    reveal(output_kept);
    assert(cert_den(dd.cert@) == dd.den().cert);
}

/// **The step rule was checked against the deployment.**
pub proof fn lemma_rule_checked(dd: DeploymentData, rule: BlockRule)
    requires
        says_block(dd),
        <BlockRule as DecodeSpec<BlockOps>>::words(&rule) == block_words(),
    ensures
        rule_checked::<BlockOps, BlockRule>(block_d(), block_env(), rule),
{
    lemma_block_deployment();
    lemma_ids();
    lemma_policy(dd.policy.ops@);
    lemma_optimized_graph_same();
    lemma_links(block_reference_graph());
    lemma_links(block_optimized_graph());
    lemma_links_are();
    lemma_fits_block(dd);
    lemma_kept_output(dd);
    let w = block_words();
    assert(<BlockRule as DecodeSpec<BlockOps>>::links(w) == rule_links());
    assert(<BlockRule as DecodeSpec<BlockOps>>::matches_deployment(w, dd));
    reveal(rule_checked);
    // The rule has no feed edge, and its links name nodes of the reference graph.
    reveal(words_kept);
    reveal(links_at_bases);
    assert(dd.den() == block_d());
}

} // verus!
