//! DeepSeek-V2-Lite on several ranks, as data for the plan builder: how each of its operators is
//! cut ([`LINES`]), and what each rank computes and keeps whole ([`whole_latents`]).
//!
//! The attention is cut by heads: a rank has its heads' queries and its rows of the weight that
//! makes keys and values. **That each rank keeps every latent and every turned key is this plan's
//! choice**: all heads read the same ones, so a rank has a copy of them. The dense block and the
//! shared experts are cut by their inner width, and so is every routed expert. A rank scores its
//! share of the experts, and one choice is made for all.
use crate::graph::own;
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::ops;
use std::collections::BTreeSet;

/// The operators beside the products, the choice of experts and the sampler. For a plan that names
/// [`whole_latents`]: those of its nodes that a line would cut stay whole.
pub const LINES: [DeviceOpSplit; 13] = [
    DeviceOpSplit::unsplit(ops::LOOKUP),
    DeviceOpSplit::unsplit(ops::ADD),
    DeviceOpSplit::unsplit(ops::RMS_NORM),
    // The cosines and the sines out of the table.
    DeviceOpSplit::unsplit(ops::REPEAT_SLICE),
    DeviceOpSplit::unsplit(own::TURN_COS),
    DeviceOpSplit::unsplit(own::TURN_SIN),
    DeviceOpSplit::unsplit(own::EXPERT_SUM),
    DeviceOpSplit::first(own::EXPERT_WEIGHTS),
    DeviceOpSplit::dense(own::GATED_SILU, &[0, 1], &[0]),
    // The queries, a head after another.
    DeviceOpSplit::dense(own::SLICE, &[0], &[0]),
    DeviceOpSplit::dense(own::CONCAT, &[0, 1], &[0]),
    DeviceOpSplit::dense(own::ROTATE_PAIRS, &[0], &[1]),
    // The two parts of the queries and the weight; the latents and the turned keys are read whole.
    DeviceOpSplit::dense(own::ATTEND_LATENT, &[0, 1, 2], &[1]),
];

/// **The nodes from which the latents and the turned keys of `g` are made**, both among them: the
/// product that gives a layer's latent with its key, the two parts cut out of it, the norm and the
/// turn. Each rank computes them whole and keeps its own copy. The cosines and sines are no part of
/// them, since no line cuts those.
#[must_use]
pub fn whole_latents(g: &ModelGraph) -> Vec<NodeIxWire> {
    let id = |n: NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id.as_str();
    let mut found: BTreeSet<NodeIxWire> = g.nodes_read_over_steps().into_iter().collect();
    // An input stands before what reads it.
    for n in g.computed().into_iter().rev() {
        if !found.contains(&n) || id(n) == ops::MATMUL {
            continue;
        }
        let cut_free =
            |s: NodeIxWire| matches!(id(s), own::TURN_COS | own::TURN_SIN | ops::REPEAT_SLICE);
        let made = g.nodes[n.0 as usize].inputs.iter().map(|(s, _)| *s);
        found.extend(made.filter(|s| g.kind(*s) == Kind::Continuous && !cut_free(*s)));
    }
    found.into_iter().collect()
}

/// **The nodes of `g` that no rank has a part of, where the pages of latents are dealt to the
/// ranks**: the attention over latents and all that it is made of, from the products of the queries
/// and of the latents on.
#[must_use]
pub fn whole_attention(g: &ModelGraph) -> Vec<NodeIxWire> {
    let id = |n: NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id.as_str();
    let mut found: BTreeSet<NodeIxWire> = BTreeSet::new();
    // An input stands before what reads it.
    for n in g.computed().into_iter().rev() {
        if id(n) == own::ATTEND_LATENT {
            found.insert(n);
        }
        if found.contains(&n) && id(n) != ops::MATMUL {
            let made = g.nodes[n.0 as usize].inputs.iter().map(|(s, _)| *s);
            found.extend(made.filter(|s| g.kind(*s) == Kind::Continuous));
        }
    }
    found.into_iter().collect()
}

/// **The products that read an attention of `g`**, beside [`whole_attention`] for a plan whose
/// chips each have all of their weights. A plan that does not name them cuts them by their outputs,
/// and the parts are joined.
#[must_use]
pub fn output_products(g: &ModelGraph) -> Vec<NodeIxWire> {
    let id = |n: &NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id.as_str();
    let mut found = g.computed();
    found.retain(|n| {
        let mut read = g.nodes[n.0 as usize].inputs.iter().map(|(s, _)| *s);
        id(n) == ops::MATMUL && read.any(|s| id(&s) == own::ATTEND_LATENT)
    });
    found
}
