//! **What linking reads of the sealed graph** ([`StepSchema`]): its parent edges, the windows that
//! look back over them, the decode rule's stages, and the kinds of auxiliary input of requests.
use super::*;
use std::sync::Arc;

verus! {

/// One parent edge of the graph.
pub struct StepEdge {
    /// The edge's id in the graph.
    pub id: u64,
    /// The steps of one link follow each other along this edge. Otherwise each of them has the
    /// link's own parent on it.
    pub chains: bool,
    /// A new step keeps, on this edge, the parent its predecessor on the chain edge has there: an
    /// edge on which every later step keeps to the same early step. With `chains` only if the chain
    /// edge does not chain: then no step inside a link has a predecessor there, and each step after
    /// the input is a link of its own.
    pub kept: bool,
}

/// A cross-step input of the graph: a step reads `store` of the steps `lo..hi` before it on one
/// edge.
pub struct StepWindow {
    /// The store it reads.
    pub store: StoreId,
    /// The edge, as an index into `StepSchema::edges`.
    pub edge: usize,
    /// The nearest step read (0 is the reading step itself).
    pub lo: u32,
    /// One past the farthest; `None`: back to the first step.
    pub hi: Option<u32>,
}

/// The decode rule's place in the graph, as linking reads it: which stage a new step is at, and the
/// edges between and inside records.
pub struct RuleStages {
    /// The stage of a step that goes on from an output (a link that takes in nothing, or fed rows).
    pub stage: u64,
    /// The stage of an input step that is not its request's first output step.
    pub input_stage: u64,
    /// The stage of a request's first output step.
    pub first_stage: u64,
    /// A request's first output step takes in the last row of its input itself; otherwise it is the
    /// step that goes on from the step that does.
    pub input_first: bool,
    /// A step that goes on from an output takes that output in as a fed row (`LinkInputs::Fed`).
    pub fed: bool,
    /// The edge between records, as an index into `edges`.
    pub across: usize,
    /// The edge inside a record, as an index into `edges`.
    pub within: usize,
    /// How a step takes an output in that only the GPU has. `None`: the host feeds every step.
    pub feed: Option<DeviceFeed>,
}

/// What linking reads of the sealed graph.
pub struct StepSchema {
    /// The decode rule's stages and record edges.
    pub rule: RuleStages,
    /// The parent edges.
    pub edges: Vec<StepEdge>,
    /// The edge a request's input chains on, as an index into `edges`: a step's chain is read along
    /// it.
    pub input: usize,
    /// The edge on which a new step follows its predecessor, as an index into `edges`: kept edges
    /// are judged from the predecessor there.
    pub chain: usize,
    /// The cross-step inputs.
    pub windows: Vec<StepWindow>,
    /// The edge on which every step a link adds has the load step as parent. The load step is step
    /// 0 of the step graph: the session makes it when it opens, no request owns it, and it holds
    /// what every step reads (the weights). It is not one of `edges`, so a link names no parent on
    /// it.
    pub load_edge: u64,
    /// The load step's stage.
    pub load_stage: u64,
    /// The form of one input token of a request: that of the graph's input node.
    pub input_form: StepInputForm,
    /// The kinds of auxiliary input whose tokens stand in the prompts, each with an edge of its
    /// own. Such an edge is none of `edges`, just as the load edge is none, so a link names no
    /// parent on it: the key of the input token says which value it reads (`keys`).
    pub values: Vec<AuxValueKind>,
    /// The ledger that gives the numbers of the values. Whoever takes requests in shares it.
    pub numbers: Arc<ValueNumbers>,
}

} // verus!
