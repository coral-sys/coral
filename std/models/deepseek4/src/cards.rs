//! How several GPUs share the model's work, for a plan builder. The split is that of vLLM.
//!
//! Each GPU has its own share of the attention heads, of the groups by which attention's result is
//! projected, of the numbers inside the shared expert, of the rows of the output matrix, and of the
//! routed experts. A routed expert is never divided, and its weights are in the form that the GPU's
//! kernel reads. Each GPU also has its columns of the shared expert's last matrix, so one sum over
//! the GPUs adds the routed experts and the shared one.
//!
//! The first GPU alone makes a choice and computes what only a choice needs. There are two
//! exceptions: each part of a sequence's entries is searched by one GPU, and where the target's
//! list has a kernel for it, each GPU chooses the experts itself and the lists are compared.
//!
//! **Each GPU computes everything else whole and keeps every row and entry that later tokens
//! read**, since all heads read the same ones.
use crate::graph::own::{self, EXPERTS_AND_PRODUCT};
use coral_plan_schema::halves::{
    AddedProduct, ExpertWords, ExpertWeightLayout, ExpertMatrixLayout, LaidOperator, DeviceOpSplit,
};
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::ops;

/// The law of every other split (`coral-rewrite-deepseek4`).
const BY_ROWS: &str = "coral/partition-deepseek4";

/// The law of the experts' split (`coral-rewrite-quant`).
const BY_EXPERTS: &str = "coral/partition-experts-and-product";
/// The number that is subtracted from the scales on a GPU. It belongs to the checkpoint: the least
/// scale of its experts is the byte 118.
const SHIFT: u64 = 117;

/// **The experts**, on a single GPU too: the words and the inputs of [`EXPERTS_AND_PRODUCT`] by
/// their positions. The gate and up matrices of an expert are one matrix, the up below the gate.
/// `codes_by` and `scales_by` lay their codes and scales out as the GPU's kernel reads them.
pub const fn routed(codes_by: LaidOperator, scales_by: LaidOperator) -> DeviceOpSplit {
    DeviceOpSplit::experts(
        EXPERTS_AND_PRODUCT,
        &[3, 4, 5, 6],
        ExpertWords {
            first_expert_word: 9,
            count_word: 10,
            format_word: 11,
            weight_layout: Some(ExpertWeightLayout {
                form_word: 12,
                shift_word: 13,
                scale_shift: SHIFT,
                block_word: 8,
                codes_by,
                scales_by,
                matrices: &[
                    ExpertMatrixLayout {
                        codes_input: 3,
                        scales_input: 4,
                        stacked_matrices: 2,
                        rows_word: 3,
                        columns_word: 2,
                    },
                    ExpertMatrixLayout {
                        codes_input: 5,
                        scales_input: 6,
                        stacked_matrices: 1,
                        rows_word: 2,
                        columns_word: 3,
                    },
                ],
            }),
            added_product: Some(AddedProduct {
                row_input: 7,
                weight_input: 8,
                rows_word: 2,
                columns_word: 14,
            }),
        },
        BY_EXPERTS,
    )
}

/// An operator that each GPU always computes whole.
const fn whole(op: &'static str) -> DeviceOpSplit {
    DeviceOpSplit::unsplit(op).by(BY_ROWS)
}

/// An operator of which each GPU computes its share of the rows if the inputs `cut` arrive split.
/// The words at `counted` count the rows.
const fn rows(op: &'static str, cut: &'static [usize], counted: &'static [usize]) -> DeviceOpSplit {
    DeviceOpSplit::dense(op, cut, counted).by(BY_ROWS)
}

/// **How several GPUs compute the model**: a line for each operator of its graph, except the
/// choices that the first GPU makes. On a single GPU only [`routed`] has an effect, whose
/// form `codes_by` and `scales_by` are.
pub const fn lines(codes_by: LaidOperator, scales_by: LaidOperator) -> [DeviceOpSplit; 28] {
    [
        routed(codes_by, scales_by),
        // Kept: the products that give the raw rows of which entries are made.
        whole(ops::MATMUL).replicating_state(),
        whole(ops::LOOKUP),
        whole(ops::REPEAT_SLICE),
        whole(ops::RMS_NORM),
        // Kept: the raw gates, which are such a sum.
        whole(ops::ADD).replicating_state(),
        whole(own::HYPER_WEIGHTS),
        whole(own::HYPER_LAST),
        whole(own::HYPER_IN),
        whole(own::HYPER_OUT),
        whole(own::LOOKUP_IN_BLOCK),
        whole(own::LOOKUP_BACK),
        whole(own::BLOCK_ENTRY),
        whole(own::ROUTED_WEIGHTS),
        // The search among the entries, a part of them on each GPU.
        DeviceOpSplit::on_card(own::BLOCK_CHOICE_PART, own::PART_WORD),
        // What the drafter starts from.
        whole(own::MEAN_ROWS),
        // The row and the entry that all heads read: FP8 codes, their scales, and the rotated
        // numbers ([`own::ROTATE_PAIRS`]).
        whole(own::MX_CODES).replicating_state(),
        whole(own::MX_SCALES).replicating_state(),
        // The queries of the heads, and what attention gives for them.
        rows(own::SLICE, &[0], &[0]),
        rows(own::CONCAT, &[0, 1], &[0]),
        rows(own::ROTATE_PAIRS, &[0], &[1]).replicating_state(),
        rows(own::UNROTATE_PAIRS, &[0], &[0]),
        rows(own::RMS_SCALE, &[0], &[0]),
        rows(own::ATTEND_BLOCKS, &[0, 1], &[0]),
        // Only the drafter has this operator.
        rows(own::ATTEND_BLOCK, &[0, 1], &[0]),
        // The grouped projection and the shared expert. A row is rounded in groups of numbers that
        // share a scale, and no GPU's part ends inside such a group.
        rows(own::QUANT_MX, &[0], &[0]),
        rows(own::GROUPED_MATMUL, &[0, 1], &[0]),
        rows(own::CUT_GATED_SILU, &[0, 1], &[0]),
    ]
}

/// **The nodes that are one value on every card**, and not a copy with a name of its own on each,
/// both lists in the graph's order.
pub struct OneValue {
    /// The embedded token and its first copies, in a step of any size.
    pub alike: Vec<NodeIxWire>,
    /// Those of every mixing, which cards can share by rows: such a node computes a row from that
    /// row alone. Other nodes read of a mixing the normed row, of the last one the row before its
    /// norm, and the copies that the drafter starts from.
    pub mixing: Vec<NodeIxWire>,
}

/// The nodes of the model's graph `g` that are one value on every card.
#[must_use]
pub fn one_value(g: &ModelGraph) -> OneValue {
    let id = |n: NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id.as_str();
    let first = |n: NodeIxWire| g.nodes[n.0 as usize].inputs.first().map(|(x, _)| *x);
    let reads = |n: NodeIxWire, ops: &[&str]| first(n).is_some_and(|x| ops.contains(&id(x)));
    let all = || (0..g.nodes.len() as u64).map(NodeIxWire);
    let mixes = |n: &NodeIxWire| match id(*n) {
        own::HYPER_WEIGHTS | own::HYPER_LAST | own::HYPER_IN | own::HYPER_OUT => true,
        own::SLICE => reads(*n, &[own::HYPER_WEIGHTS]),
        // The norm of the last row is a kernel of its own, and each card has it for itself.
        ops::RMS_NORM => first(*n).is_some_and(|row| {
            id(row) == own::HYPER_IN
                && g.nodes[row.0 as usize]
                    .inputs
                    .get(1)
                    .is_some_and(|(x, _)| id(*x) == own::SLICE)
        }),
        _ => false,
    };
    let copies = all().find(|n| id(*n) == own::HYPER_WEIGHTS).and_then(first);
    OneValue {
        alike: copies.and_then(first).into_iter().chain(copies).collect(),
        mixing: all().filter(mixes).collect(),
    }
}

/// **What the drafter starts from**: the means of three mixings' copies, and each node that is made
/// of them and of weights alone, up to the row that its first pass reads, the last. Each is a row
/// computed from that row alone, so cards that share the mixing's rows share these too. Empty
/// without a drafter.
#[must_use]
pub fn drafters_start(g: &ModelGraph) -> Vec<NodeIxWire> {
    let mut start: Vec<NodeIxWire> = vec![];
    for (n, node) in (0..).map(NodeIxWire).zip(&g.nodes) {
        let made = |x: &NodeIxWire| start.contains(x);
        let goes_on = node.inputs.iter().any(|(x, _)| made(x))
            && node.inputs.iter().all(|(x, _)| made(x) || g.lasts(*x));
        if g.ops[node.op].id == own::MEAN_ROWS || goes_on {
            start.push(n);
        }
    }
    start
}
