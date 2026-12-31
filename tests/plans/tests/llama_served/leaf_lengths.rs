//! Every client leaf of the real plans is as long as the values a session gives it
//! (`check_leaf_lengths`): the input leaf takes one row, and each other leaf the step rule's own
//! value. Over the tiny paged plans, Llama 3.1 8B on one MI210 and on two, and the block diffusion
//! plans. A leaf one element longer or shorter is refused by its node.
use crate::plans;
use coral_decode_rules::block::families::{BlockIds, Unmask};
use coral_decode_rules::block::BlockRefine;
use coral_runtime_execution::session::opened::{check_leaf_lengths, OpenFault};
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_test_plans::libraries::LmRule;
use coral_graph_ir::operators;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::StepRule;
use coral_test_plans::tiny::paged::{build_paged, Operators};

operators! {
    /// The block rule's two ops: its words and its links are the same over a longer list.
    type BlockOps = [Unmask, BlockIds];
    struct BlockHeld;
}

/// Every client leaf of `d` fits what rule `R` gives it, and no leaf does once it is an element
/// longer or shorter. The client leaves, the input leaf first.
fn leaves<O: OpList, R: StepRule<O>>(d: &DeploymentData) -> Result<Vec<NodeIx>, String> {
    let words = &d.policy.decode.first().ok_or("no decode rule")?.attributes;
    let rule = R::of_words(words).ok_or("the rule refuses its words")?;
    let links = R::links_exec(words);
    let check = |d: &DeploymentData| check_leaf_lengths::<O, R>(d, &rule, &links, &[]);
    check(d).map_err(|e| format!("refused: {e:?}"))?;
    let named: Vec<NodeIx> = core::iter::once(links.input_node)
        .chain(links.leaves.iter().map(|x| x.node))
        .collect();
    let mut other = d.clone();
    for &n in &named {
        let len = d.reference_graph.lens[n.0 as usize];
        for wrong in [len + 1, len - 1] {
            other.reference_graph.lens[n.0 as usize] = wrong;
            assert_eq!(
                check(&other),
                Err(OpenFault::LeafLength(n)),
                "a leaf of {wrong} elements, not {len}"
            );
        }
        other.reference_graph.lens[n.0 as usize] = len;
    }
    Ok(named)
}

/// The lengths of the leaves `named`.
fn lengths(d: &DeploymentData, named: &[NodeIx]) -> Vec<u64> {
    named
        .iter()
        .map(|n| d.reference_graph.lens[n.0 as usize])
        .collect()
}

#[test]
fn the_token_plans_leaves_fit() -> Result<(), String> {
    let tiny = build_paged()?;
    for d in [
        &tiny.deployment,
        &plans(1)?.deployment,
        &plans(2)?.deployment,
    ] {
        let named = leaves::<Operators, LmRule>(d)?;
        // A row, the leaf by place and the leaf by request.
        assert_eq!(lengths(d, &named), [1, 1, 7]);
    }
    Ok(())
}

#[test]
fn the_block_plans_leaves_fit() -> Result<(), String> {
    let b = coral_test_plans::block::plans(coral_test_plans::block::config(6))
        .map_err(|e| format!("{e:?}"))?;
    // The rule names no leaf beside the input leaf.
    let named = leaves::<BlockOps, BlockRefine<BlockHeld>>(&b.data)?;
    assert_eq!(lengths(&b.data, &named), [1]);
    Ok(())
}
