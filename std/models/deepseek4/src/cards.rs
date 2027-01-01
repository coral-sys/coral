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
    RowSections,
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
    experts(Some(ExpertWeightLayout {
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
    }))
}

/// The experts whose weights are laid out by `weight_layout`; `None`: they stay the bytes of the
/// file.
const fn experts(weight_layout: Option<ExpertWeightLayout>) -> DeviceOpSplit {
    DeviceOpSplit::experts(
        EXPERTS_AND_PRODUCT,
        &[3, 4, 5, 6],
        ExpertWords {
            first_expert_word: 9,
            count_word: 10,
            format_word: 11,
            weight_layout,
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
    lines_with(
        routed(codes_by, scales_by),
        DeviceOpSplit::on_card(own::BLOCK_CHOICE_PART, own::PART_WORD),
        // Only the drafter has this operator.
        rows(own::ATTEND_BLOCK, &[0, 1], &[0]),
        EntryMakers::Whole,
    )
}

/// **The same lines for chips that share one program**, whose kernel reads the experts' weights as
/// the bytes of the file. Each chip gives the scores of its part of the entries, and the attention
/// over chosen entries reads the choice as truths. Each keeps its share of the raw rows and makes
/// its share of an entry of them, and every chip has the whole entry (`EntryMakers::InShares`).
pub const fn lines_of_chips() -> [DeviceOpSplit; 29] {
    let same = lines_with(
        experts(None),
        DeviceOpSplit::on_card(own::BLOCK_SCORES, own::SCORES_PART_WORD),
        rows(own::ATTEND_TAKEN_BLOCKS, &[0, 1], &[0]),
        EntryMakers::InShares,
    );
    // The chip that gives the scores of a part also says how many entries the part has.
    let count = DeviceOpSplit::on_card(own::ENTRIES_OF_PART, own::ENTRIES_PART_WORD);
    let (mut all, mut i) = ([count; 29], 0);
    while i < same.len() {
        all[i] = same[i];
        i += 1;
    }
    all
}

/// Who keeps the raw rows of which entries are made, and makes the entries.
#[derive(Clone, Copy)]
enum EntryMakers {
    /// Each card keeps all of them and makes each entry whole.
    Whole,
    /// Each card has its share of them. A number of an entry is made of the numbers at its own
    /// place in each half of the raw rows, one half for the entry's own block and one for each
    /// block before it. So a card has the same run of every half, and its run of the entry.
    InShares,
}

impl EntryMakers {
    /// The lines of the product that makes raw rows, of the sum that makes the raw gates, of the
    /// look-up of a place in its block, and of the entry. A product that nothing reads in shares is
    /// computed whole by each card by either line.
    const fn lines(self) -> [DeviceOpSplit; 4] {
        match self {
            EntryMakers::Whole => [
                whole(ops::MATMUL).replicating_state(),
                whole(ops::ADD).replicating_state(),
                whole(own::LOOKUP_IN_BLOCK),
                whole(own::BLOCK_ENTRY),
            ],
            EntryMakers::InShares => [
                whole(ops::MATMUL),
                rows(ops::ADD, &[0, 1], &[0]),
                DeviceOpSplit {
                    table_rows_word: Some(0),
                    ..rows(own::LOOKUP_IN_BLOCK, &[1], &[1])
                },
                DeviceOpSplit {
                    row: Some(RowSections {
                        inputs: &[0, 1],
                        width_words: &[&[2]],
                        more_word: Some(1),
                    }),
                    ..rows(own::BLOCK_ENTRY, &[0, 1], &[2])
                },
            ],
        }
    }
}

/// The lines, with `routed` for the experts, `search` for a part of the search among the entries,
/// `second` for the attention that a graph has beside [`own::ATTEND_BLOCKS`], and `raw` for the raw
/// rows of the entries.
const fn lines_with(
    routed: DeviceOpSplit,
    search: DeviceOpSplit,
    second: DeviceOpSplit,
    raw: EntryMakers,
) -> [DeviceOpSplit; 28] {
    let [product, sum, place, entry] = raw.lines();
    [
        routed,
        // Kept: the products that give the raw rows of which entries are made.
        product,
        whole(ops::LOOKUP),
        whole(ops::REPEAT_SLICE),
        whole(ops::RMS_NORM),
        // Kept: the raw gates, which are such a sum.
        sum,
        whole(own::HYPER_WEIGHTS),
        whole(own::HYPER_LAST),
        whole(own::HYPER_IN),
        whole(own::HYPER_OUT),
        place,
        whole(own::LOOKUP_BACK),
        entry,
        whole(own::ROUTED_WEIGHTS),
        // A part of the entries on each GPU.
        search,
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
        second,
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
