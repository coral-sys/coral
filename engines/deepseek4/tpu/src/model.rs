//! **How eight chips read DeepSeek-V4 and share it.**
use crate::fed::FedDeepSeek4;
use coral_model_deepseek4::cards::lines_of_chips;
use coral_model_deepseek4::config::WindowReads;
use coral_model_deepseek4::graph::{own, DeepSeek4};
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::ops;
use std::collections::BTreeSet;

/// The ranks of the plan: the chips of the mesh.
pub const PARTS: usize = 8;

/// **The model as the target reads it**, on chips that share one program: each scores its part of
/// an index and one choice is made of all scores, and each matrix of the checkpoint is a weight of
/// its own. A step takes its token from the step before on the chips.
pub const MODEL: FedDeepSeek4 = FedDeepSeek4(DeepSeek4 {
    longest: Some(crate::MAX_REQUEST_TOKENS),
    max_request_tokens: Some(crate::MAX_REQUEST_TOKENS),
    reads: WindowReads::LastSteps,
    chips: Some(PARTS),
    floats: false,
});

/// How the chips share the model: its own lines, with the experts' weights as the bytes of the file
/// and the scores of an index cut by its entries.
pub const LINES: &[DeviceOpSplit] = &lines_of_chips();

/// **The nodes that a line of the model would cut, though a choice is made of them**: the router's
/// scores, the index's query, its weights and its entries, with all that a step computes for them.
/// Each chip computes them whole, for itself, so no chip has to be given another's part. They are
/// copies of one value and their last digits may differ: the experts are chosen by chip 0 of its
/// own scores, and of the index each chip searches its part of a text by what it has itself.
pub fn whole_for_a_choice(g: &ModelGraph) -> Vec<NodeIxWire> {
    let id = |n: NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id.as_str();
    let cut = [
        ops::MATMUL,
        own::SLICE,
        own::ROTATE_PAIRS,
        own::CONCAT,
        own::QUANT_MX,
    ];
    let chooses = |n: &NodeIxWire| [own::ROUTED_CHOICE, own::BLOCK_SCORES].contains(&id(*n));
    let all = (0..g.nodes.len() as u64).map(NodeIxWire);
    let mut values: Vec<_> = all.filter(chooses).collect();
    let (computed, mut made) = (g.computed(), BTreeSet::new());
    while let Some(n) = values.pop() {
        let of = g.nodes[n.0 as usize].inputs.iter().map(|(s, _)| *s);
        // The row that a mixing gives is whole on each chip, whatever was cut before it.
        let joined = |s: &NodeIxWire| [own::HYPER_IN, own::BLOCK_ENTRY].contains(&id(*s));
        let of = of.filter(|s| computed.contains(s) && !joined(s));
        values.extend(of.filter(|s| made.insert(*s)));
    }
    made.into_iter().filter(|n| cut.contains(&id(*n))).collect()
}
