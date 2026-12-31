//! Where a decode rule meets the graph: the edges its steps follow one another on, the node its
//! outputs are read from, and the leaves its steps take in. A rule says it as data ([`Links`]), and
//! one check, the same for every rule, ties it to the graph (`links_ok`): a rule that names a wrong
//! node or forgets a leaf is refused by name.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{
    DeviceFeedLink, no_lookback_reads, closed_over_request_local, reads_feed, reads_parent,
    input_token_edge, output_computed, input_token_look_back_confined,
};
use coral_spec::serving::links::{LeafDependence, LinksV};
use coral_spec::serving::aux_inputs::{GhostAuxiliaryInputKind, PlaceholderTokens};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, aux_input_edge, aux_input_node};
use coral_spec::model::value::TensorCodec;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::is_cur;

mod aux_inputs;
mod feed;
mod input_tokens;

verus! {

/// A leaf the rule gives a value, and what the value depends on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LinkedLeaf {
    /// The leaf.
    pub node: NodeIx,
    /// What its value depends on.
    pub mark: LeafDependence,
}

/// A decode rule's place in the graph.
pub struct Links {
    /// The edge from a record's step to the step it goes on from.
    pub across: u64,
    /// The edge from a step to the step of the same record that it follows. A graph may use one
    /// edge for both.
    pub within: u64,
    /// Edges on which a step has the same parent as the step it follows, so that both read the same
    /// steps there: the request's input, when it is not on the chain itself. Empty when it is.
    pub kept: Vec<u64>,
    /// The edge on which an input step follows the one before it.
    pub input_edge: u64,
    /// The leaf at which a step takes in a row of the request's input.
    pub input_node: NodeIx,
    /// The request's first output step takes in the last row itself; otherwise it follows the step
    /// that does.
    pub input_first: bool,
    /// The stage of an input step before the request's first output step. Nothing it emits is
    /// delivered; it may emit nothing.
    pub input_stage: u64,
    /// The stage of the request's first output step.
    pub first_stage: u64,
    /// The stage of a step that goes on from an output.
    pub stage: u64,
    /// Such a step takes that output in at `input_node`; otherwise it reads it from the step
    /// before, through a window.
    pub fed: bool,
    /// The edge over which a step may read that output on the device, in place of the value the
    /// host put at `input_node`. It does so exactly when it has a parent on this edge, so each step
    /// says for itself where its word came from. `None`: the host feeds every step.
    pub feed: Option<FeedLink>,
    /// The node whose value is the output.
    pub output: NodeIx,
    /// Every other leaf that is not a weight. The rule gives its value from the request and the
    /// step's place alone.
    pub leaves: Vec<LinkedLeaf>,
    /// The edge on which every step follows the load step, the one step that holds the weights. No
    /// other field names it.
    pub load_edge: u64,
    /// The stage of the load step.
    pub load_stage: u64,
    /// The kinds of auxiliary input that a request may have. None for a model that takes in words
    /// alone.
    pub aux_input_kinds: Vec<AuxInputKindData>,
}

/// The words that stand for the rows of a value: word `first + k` is row `k`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaceholderTokensData {
    /// The word of row 0.
    pub first: u64,
    /// How many rows a value has.
    pub rows: u64,
    /// The rows of one value are computed together, so each reads those after it too.
    pub together: bool,
}

impl View for PlaceholderTokensData {
    type V = PlaceholderTokens;

    open spec fn view(&self) -> PlaceholderTokens {
        PlaceholderTokens {
            first: self.first as nat,
            tokens: self.rows as nat,
            together: self.together,
        }
    }
}

/// A kind of auxiliary input that a request may have. A step of its own holds such a value
/// (`stage`, `leaf`), and a row reads that step over `edge`.
pub struct AuxInputKindData {
    /// The name of its tensors in the request.
    pub name: String,
    /// Their number format.
    pub codec: TensorCodec,
    /// Their dimensions.
    pub shape: Vec<u64>,
    /// The edge over which a row reads the step that holds its value. A step that goes on keeps it
    /// (`Links::kept`).
    pub edge: u64,
    /// The stage of that step.
    pub stage: u64,
    /// The leaf at which that step takes the value in.
    pub leaf: NodeIx,
    /// The words that stand for its rows. `None`: it is for the whole request.
    pub places: Option<PlaceholderTokensData>,
}

impl View for AuxInputKindData {
    type V = GhostAuxiliaryInputKind;

    open spec fn view(&self) -> GhostAuxiliaryInputKind {
        GhostAuxiliaryInputKind {
            name: self.name@,
            codec: self.codec,
            shape: self.shape@.map_values(|n: u64| n as nat),
            edge: EdgeId(self.edge as nat),
            stage: StageId(self.stage as nat),
            leaf: reference_node_id(self.leaf.0),
            places: match self.places {
                Some(p) => Some(p@),
                None => None,
            },
        }
    }
}

/// How a step takes the output before it in on the device: the edge it is read over, and the one
/// node that reads it. That node also reads the input leaf, and gives on one of the two words: the
/// output when the step has a parent on `edge`, else the leaf's. That its op does so is the op's
/// meaning, and nothing here checks it: a rule with a feed edge checks that op in
/// `matches_deployment`, as it checks its output's op.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FeedLink {
    /// The edge.
    pub edge: u64,
    /// The node that joins the two words. Its inputs are the leaf and then the output over `edge`,
    /// and nothing else.
    pub join: NodeIx,
    /// The node whose value at the step before is read over `edge`. For a rule of one output a step
    /// it is that output (`device_feed_ok`).
    pub from: NodeIx,
}

impl View for Links {
    type V = LinksV;

    open spec fn view(&self) -> LinksV {
        LinksV {
            across: EdgeId(self.across as nat),
            within: EdgeId(self.within as nat),
            kept: self.kept@.map_values(|e: u64| EdgeId(e as nat)),
            input_edge: EdgeId(self.input_edge as nat),
            input_node: reference_node_id(self.input_node.0),
            input_first: self.input_first,
            input_stage: StageId(self.input_stage as nat),
            first_stage: StageId(self.first_stage as nat),
            stage: StageId(self.stage as nat),
            fed: self.fed,
            feed: match self.feed {
                Some(f) => Some(
                    DeviceFeedLink {
                        edge: EdgeId(f.edge as nat),
                        join: reference_node_id(f.join.0),
                        from: reference_node_id(f.from.0),
                    },
                ),
                None => None,
            },
            output: reference_node_id(self.output.0),
            leaves: self.leaves@.map_values(|x: LinkedLeaf| (reference_node_id(x.node.0), x.mark)),
            load_edge: EdgeId(self.load_edge as nat),
            load_stage: StageId(self.load_stage as nat),
            aux_input_kinds: self.aux_input_kinds@.map_values(|b: AuxInputKindData| b@),
        }
    }
}

/// Edge `e` is the rule's feed edge.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn on_feed(l: LinksV, e: EdgeId) -> bool {
    l.feed matches Some(f) && f.edge == e
}

/// Some node of stage `st` reads the output of the step before, on an edge other than the feed
/// edge.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn reads_back(g: OperatorGraph, l: LinksV, st: StageId) -> bool {
    exists|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.stages[st].contains(n) && g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
            && reads_parent(g.nodes[n].inputs[i], l)
}

/// The rule names edge `e`.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn names_edge(l: LinksV, e: EdgeId) -> bool {
    e == l.across || e == l.within || e == l.input_edge || e == l.load_edge || l.kept.contains(e)
        || on_feed(l, e)
}

/// An input that looks back at earlier steps does it over an edge the rule names, so that the
/// engine's record of whose steps they are covers them; it reads the output only of the step
/// before; and nothing but that is on the feed edge.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn window_ok(i: Input, l: LinksV) -> bool {
    looks_back(i) ==> {
        &&& names_edge(l, i.window.edge)
        &&& i.source == l.output || on_feed(l, i.window.edge) ==> reads_parent(i, l) || reads_feed(
            i,
            l,
        )
    }
}

/// Every input of a step of the rule is so.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn windows_ok(g: OperatorGraph, l: LinksV) -> bool {
    forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        in_rule_stage(g, l, n) && g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
            ==> window_ok(g.nodes[n].inputs[i], l)
}

/// When the first output step takes in no row, its parent on the input edge is an input step. That
/// edge is then none of those on which a step reads an output, so no output is read from an input
/// step.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn input_edge_apart(l: LinksV) -> bool {
    !l.input_first ==> l.across != l.input_edge && l.within != l.input_edge
}

/// When the host feeds each step the output before it (`fed`), the edge between records, the edge
/// inside a record and the input edge are one edge. The step a fed word comes from (the step
/// before, on `across` or `within`) is then the fed step's parent on the input edge, where the
/// request map looks for it (`fed_from_emitted`).
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn fed_one_edge(l: LinksV) -> bool {
    l.fed ==> l.across == l.within && l.within == l.input_edge
}

/// **A rule's steps go on over edges that its history follows**: one edge between records and
/// inside a record, and the input edge is that edge or one on which a step keeps the parent of the
/// step it follows. So the history knows every parent that a step reads over, and no word is
/// computed from a step that the rule refused. A rule that is fed has it (`fed_one_edge`), and the
/// block rule, which reads the step before through a window, has it too.
// verus-lint: allow(no-new-open-spec): two equations over a rule's links, read as stated by every rule
pub open spec fn steps_follow_links(l: LinksV) -> bool {
    l.across == l.within && (l.input_edge == l.across || l.kept.contains(l.input_edge))
}

/// The input reads the input leaf at its own step.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn reads_leaf(i: Input, l: LinksV) -> bool {
    i.source == l.input_node && is_cur(i.window)
}

/// Some input of `ins` reads the output over the feed edge.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn feeds(ins: Seq<Input>, l: LinksV) -> bool {
    exists|i: int| 0 <= i < ins.len() && reads_feed(#[trigger] ins[i], l)
}

/// A node with inputs `ins` reads the input leaf and the output over the feed edge both, or
/// neither, and reads the leaf at its own step only. At a step fed on the device the leaf holds no
/// word, so a node that read it alone would compute from the wrong one.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn joins_words(ins: Seq<Input>, l: LinksV) -> bool {
    &&& forall|i: int|
        0 <= i < ins.len() && (#[trigger] ins[i]).source == l.input_node ==> reads_leaf(ins[i], l)
            && feeds(ins, l)
    &&& feeds(ins, l) ==> exists|i: int| 0 <= i < ins.len() && reads_leaf(#[trigger] ins[i], l)
}

/// Over the feed edge the inputs `ins` read the output of the step before (`reads_feed`), and
/// nothing else.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn feed_alone(ins: Seq<Input>, l: LinksV) -> bool {
    l.feed matches Some(f) ==> forall|i: int|
        0 <= i < ins.len() && looks_back(#[trigger] ins[i]) && ins[i].window.edge == f.edge
            ==> reads_feed(ins[i], l)
}

/// The feed edge is none of the rule's other edges.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn feed_edge_apart(l: LinksV, e: EdgeId) -> bool {
    e != l.across && e != l.within && e != l.input_edge && e != l.load_edge && !l.kept.contains(e)
}

/// The inputs `ins` of the joining node: the input leaf, then the output over the feed edge.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn joins_in_order(ins: Seq<Input>, l: LinksV) -> bool {
    ins.len() == 2 && reads_leaf(ins[0], l) && reads_feed(ins[1], l)
}

/// `n` is the joining node, or a copy of it that another rank runs.
// verus-lint: allow(no-new-open-spec): one comparison of ids
pub open spec fn join_copy(n: GraphNodeId, join: GraphNodeId) -> bool {
    let same = base_id(n) == join;
    same
}

/// Node `n` takes in a step's word from the leaf and over the feed edge both, or from neither, and
/// if it does it is the joining node or its copy. A node that reads the output over another edge,
/// at the same step or over the history, is not asked about: it reads the same value whether the
/// word is taken from the edge or from the leaf (`lemma_binding_seen` in `read_back`).
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn word_node_ok(g: OperatorGraph, l: LinksV, n: GraphNodeId) -> bool {
    let ins = g.nodes[n].inputs;
    &&& joins_words(ins, l) && feed_alone(ins, l)
    &&& l.feed matches Some(f) ==> feeds(ins, l) ==> join_copy(n, f.join) && joins_in_order(ins, l)
}

/// The input leaf can hold the output in its place: the two are of one length, and no stage emits
/// the leaf.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn leaf_takes_output(g: OperatorGraph, l: LinksV) -> bool {
    &&& forall|s: StepId, p: StepId| #[trigger]
        (g.lens)(ValueId { step: s, node: l.input_node }) == #[trigger] (g.lens)(
            ValueId { step: p, node: l.output },
        )
    &&& forall|st: StageId, i: int|
        g.outputs.contains_key(st) && 0 <= i < g.outputs[st].len() ==> #[trigger] g.outputs[st][i]
            != l.input_node
}

/// A rule with a feed edge has the input leaf in each of its stages. One node of the graph, `join`,
/// takes the words in: it reads exactly the leaf and then the output over the feed edge
/// (`joins_in_order`), and a step that goes on has it. Every other node of the graph, of whatever
/// stage, reads neither, if it is no copy of `join` on another rank (`word_node_ok`). And the leaf
/// can hold the output in its place (`leaf_takes_output`), which is how a run is read once the word
/// is known. A step that the host feeds has no parent over the edge. The graph does not pad the
/// edge, so such a step reads nothing there.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn device_feed_ok(g: OperatorGraph, l: LinksV) -> bool {
    l.feed matches Some(f) ==> {
        &&& l.fed && l.input_first && feed_edge_apart(l, f.edge) && f.from == l.output
        &&& f.from != l.input_node && f.from != f.join && f.join != l.input_node
            && !g.padding.padded.contains_key(f.edge)
        &&& forall|n: GraphNodeId| #[trigger] g.nodes.contains_key(n) ==> word_node_ok(g, l, n)
        &&& g.nodes.contains_key(f.join) && joins_in_order(g.nodes[f.join].inputs, l)
            && g.stages[l.stage].contains(f.join)
        &&& leaf_takes_output(g, l)
    }
}

/// A leaf that is not a weight.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn is_client_leaf(g: OperatorGraph, n: GraphNodeId) -> bool {
    g.nodes.contains_key(n) && kind_of(g, g.nodes[n].op) == Some(OpKind::ClientInput)
}

/// Stage `st` emits the output node and nothing else.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn emits_output(g: OperatorGraph, l: LinksV, st: StageId) -> bool {
    g.outputs.contains_key(st) && g.outputs[st] == seq![l.output]
}

/// Each kind of step has a stage of the graph, and one source for the word it stands for:
/// - an input step takes its row in at the input leaf and reads no output;
/// - the first output step emits the output; it takes the last row in the same way, or takes none;
/// - a step that goes on emits the output and has exactly one source for the output before it: the
///   input leaf, or a window on the step before. With neither the output would be lost, and with
///   both the rule could not say which one the step used. A feed edge (`device_feed_ok`) says it
///   step by step.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn stages_ok(g: OperatorGraph, l: LinksV) -> bool {
    &&& g.stages.contains_key(l.input_stage) && g.stages.contains_key(l.first_stage)
        && g.stages.contains_key(l.stage)
    &&& g.stages[l.input_stage].contains(l.input_node) && !reads_back(g, l, l.input_stage)
    &&& emits_output(g, l, l.first_stage) && g.stages[l.first_stage].contains(l.input_node)
        == l.input_first
    &&& l.input_first ==> !reads_back(g, l, l.first_stage)
    &&& emits_output(g, l, l.stage) && g.stages[l.stage].contains(l.input_node) == l.fed
    &&& reads_back(g, l, l.stage) == !l.fed
}

/// Every leaf that is not a weight is the input leaf, which the request's rows fill, or one the
/// rule gives a value, never both, or the leaf of an auxiliary input of a request.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn leaves_covered(g: OperatorGraph, l: LinksV) -> bool {
    &&& is_client_leaf(g, l.input_node) && !l.names(l.input_node)
    &&& forall|n: GraphNodeId| #[trigger]
        is_client_leaf(g, n) ==> n == l.input_node || l.names(n) || aux_input_node(l, n)
}

/// What the leaves marked `ByRequestLocal` reach stays in their own step, apart from the output. So
/// two requests that share a step may differ in them, and nothing a request computes depends on the
/// settings of another. The output is with them, and so what a step computes from its own output
/// stays in the step too: a later step computes on the word that it takes in, and on nothing else
/// that came of an output.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn local_leaves_stay(g: OperatorGraph, l: LinksV) -> bool {
    exists|t: ISet<GraphNodeId>| #[trigger]
        closed_over_request_local(g, l, t) && no_lookback_reads(g, l, t) && t.contains(l.output)
}

/// The input reads the load step, and only that.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn reads_load(i: Input, l: LinksV) -> bool {
    i.window == (DepWindow { edge: l.load_edge, lo: 1, hi: Some(2nat), pick: Pick::Each })
}

/// An input of a node that is `inside` the load stage or not, whose source is (`held`) or is not: a
/// node of the stage reads the stage at its own step; any other node reads it over the load edge;
/// and nothing else is on that edge.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn load_input_ok(i: Input, l: LinksV, inside: bool, held: bool) -> bool {
    &&& inside ==> held && is_cur(i.window)
    &&& !inside && held ==> reads_load(i, l)
    &&& !inside && !held ==> i.window.edge != l.load_edge || !looks_back(i)
}

/// Every weight is a node of the load stage, which takes in no leaf of a request and emits nothing,
/// and which no other step of the rule instantiates. A weight read at a step's own time would have
/// a new name at every step, so no fact about its bytes could be carried from one record to the
/// next.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn load_stage_ok(g: OperatorGraph, l: LinksV) -> bool {
    &&& g.stages.contains_key(l.load_stage) && !g.outputs.contains_key(l.load_stage)
    &&& forall|n: GraphNodeId| #[trigger]
        g.nodes.contains_key(n) && kind_of(g, g.nodes[n].op) == Some(OpKind::Weight)
            ==> g.stages[l.load_stage].contains(n)
    &&& forall|n: GraphNodeId| #[trigger]
        g.stages[l.load_stage].contains(n) ==> !is_client_leaf(g, n) && !in_rule_stage(g, l, n)
}

/// A stage of the rule's own steps instantiates `n`.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn in_rule_stage(g: OperatorGraph, l: LinksV, n: GraphNodeId) -> bool {
    g.stages[l.input_stage].contains(n) || g.stages[l.first_stage].contains(n)
        || g.stages[l.stage].contains(n)
}

/// The load edge is no edge of a chain, so depths on the chains do not see the load step.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn load_edge_apart(l: LinksV) -> bool {
    &&& l.load_edge != l.across && l.load_edge != l.within && l.load_edge != l.input_edge
    &&& !l.kept.contains(l.load_edge)
}

/// Weights are read from the load step alone.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn weights_loaded(g: OperatorGraph, l: LinksV) -> bool {
    &&& load_edge_apart(l)
    &&& load_stage_ok(g, l)
    &&& forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() ==> load_input_ok(
            g.nodes[n].inputs[i],
            l,
            g.stages[l.load_stage].contains(n),
            g.stages[l.load_stage].contains(g.nodes[n].inputs[i].source),
        )
}

/// Every edge that the rule keeps is that of a kind of value. A step has the parent there of the
/// step it goes on from: so what a chain of steps reads over a kept edge is what the request
/// brought.
// verus-lint: allow(no-new-open-spec): one sentence of a rule's links, which the check of a fed rule and each token rule show
#[verifier::opaque]
pub open spec fn keeps_values(l: LinksV) -> bool {
    forall|k: int| 0 <= k < l.kept.len() ==> aux_input_edge(l, #[trigger] l.kept[k])
}

/// The rule's place fits the graph.
///
/// **Why every rule follows one edge (`steps_follow_links`), and not a fed one alone.** The release
/// claim says that what a client was given was computed from its own chain of committed steps and
/// its input (`output_chain_reads_own_only`). A rule shows that by its history: each kept step goes
/// on from a kept one (`StepRule::lemma_committed_fed`). The history follows one edge. A rule with
/// a second one has steps whose parent there nobody knows: it may be a rejected proposed token.
/// Whoever needs such a rule proves for that edge too that its parents are kept, and only then asks
/// less here.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn links_ok(g: OperatorGraph, l: LinksV) -> bool {
    &&& stages_ok(g, l) && windows_ok(g, l) && input_edge_apart(l) && device_feed_ok(g, l)
    &&& leaves_covered(g, l)
    &&& local_leaves_stay(g, l) && weights_loaded(g, l)
    &&& fed_one_edge(l) && steps_follow_links(l) && (l.fed ==> keeps_values(l))
    &&& input_token_look_back_confined(g, l) && output_computed(g, l) && aux_input_kinds_ok(g, l)
}

/// A checked rule follows one edge, a fed one along its input too, for a reader of the opaque
/// `links_ok`.
pub proof fn lemma_fed_one_edge(g: OperatorGraph, l: LinksV)
    requires
        links_ok(g, l),
    ensures
        fed_one_edge(l) && steps_follow_links(l),
{
    reveal(links_ok);
}

/// The graph's stages and nodes are the data's.
proof fn lemma_stage(g: GraphData, st: StageId, n: GraphNodeId)
    requires
        st.0 < g.stages@.len(),
    ensures
        g.den().stages.contains_key(st),
        g.den().stages[st].contains(n) <==> exists|i: int|
            0 <= i < g.stages@[st.0 as int].nodes@.len() && n == reference_node_id(
                #[trigger] g.stages@[st.0 as int].nodes@[i],
            ),
{
    reveal(GraphData::den);
}

/// See `lemma_stage`.
proof fn lemma_node(g: GraphData, n: GraphNodeId)
    ensures
        g.den().nodes.contains_key(n) <==> n.sub == 0 && n.base < g.nodes@.len(),
        g.den().nodes.contains_key(n) ==> {
            &&& g.den().nodes[n].op == OpId(g.nodes@[n.base as int].op as nat)
            &&& g.den().nodes[n].inputs.len() == g.nodes@[n.base as int].inputs@.len()
            &&& forall|i: int|
                0 <= i < g.nodes@[n.base as int].inputs@.len()
                    ==> #[trigger] g.den().nodes[n].inputs[i]
                    == g.nodes@[n.base as int].inputs@[i].den()
        },
{
    reveal(GraphData::den);
}

/// The nodes stage `st` lists.
spec fn listed(g: GraphData, st: StageId) -> Seq<u64> {
    g.stages@[st.0 as int].nodes@
}

/// The `k`-th node of stage `st` reads the output of the step before.
spec fn listed_reads_back(g: GraphData, l: LinksV, st: StageId, k: int) -> bool {
    let n = listed(g, st)[k];
    n < g.nodes@.len() && exists|j: int|
        0 <= j < g.nodes@[n as int].inputs@.len() && reads_parent(
            (#[trigger] g.nodes@[n as int].inputs@[j]).den(),
            l,
        )
}

/// Some listed node of the stage reads the output of the step before exactly when a node of the
/// graph's stage does.
proof fn lemma_reads_back(g: GraphData, l: LinksV, st: StageId)
    requires
        st.0 < g.stages@.len(),
    ensures
        reads_back(g.den(), l, st) <==> exists|k: int|
            0 <= k < listed(g, st).len() && #[trigger] listed_reads_back(g, l, st, k),
{
    reveal(reads_back);
    if exists|k: int| 0 <= k < listed(g, st).len() && #[trigger] listed_reads_back(g, l, st, k) {
        let k = choose|k: int|
            0 <= k < listed(g, st).len() && #[trigger] listed_reads_back(g, l, st, k);
        let b = listed(g, st)[k];
        let j = choose|j: int|
            0 <= j < g.nodes@[b as int].inputs@.len() && reads_parent(
                (#[trigger] g.nodes@[b as int].inputs@[j]).den(),
                l,
            );
        lemma_stage(g, st, reference_node_id(b));
        lemma_node(g, reference_node_id(b));
        assert(reads_parent(g.den().nodes[reference_node_id(b)].inputs[j], l));
    }
    if reads_back(g.den(), l, st) {
        let (n, j) = choose|n: GraphNodeId, j: int|
            #![trigger g.den().nodes[n].inputs[j]]
            g.den().stages[st].contains(n) && g.den().nodes.contains_key(n) && 0 <= j
                < g.den().nodes[n].inputs.len() && reads_parent(g.den().nodes[n].inputs[j], l);
        lemma_stage(g, st, n);
        lemma_node(g, n);
        let k = choose|k: int|
            0 <= k < g.stages@[st.0 as int].nodes@.len() && n == reference_node_id(
                #[trigger] g.stages@[st.0 as int].nodes@[k],
            );
        assert(reads_parent(g.nodes@[n.base as int].inputs@[j].den(), l));
        assert(listed_reads_back(g, l, st, k));
    }
}

/// Stage `st` instantiates node `n`.
pub fn in_stage(g: &GraphData, st: usize, n: NodeIx) -> (r: bool)
    requires
        st < g.stages@.len(),
    ensures
        r == g.den().stages[StageId(st as nat)].contains(reference_node_id(n.0)),
{
    let v = &g.stages[st].nodes;
    proof {
        lemma_stage(*g, StageId(st as nat), reference_node_id(n.0));
        assert(v@ == g.stages@[StageId(st as nat).0 as int].nodes@);
    }
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            v@ == g.stages@[st as int].nodes@,
            g.den().stages[StageId(st as nat)].contains(reference_node_id(n.0)) <==> exists|k: int|
                0 <= k < v@.len() && reference_node_id(n.0) == reference_node_id(#[trigger] v@[k]),
            forall|k: int| 0 <= k < i ==> #[trigger] v@[k] != n.0,
        decreases v.len() - i,
    {
        if v[i] == n.0 {
            assert(reference_node_id(n.0) == reference_node_id(v@[i as int]));
            return true;
        }
        i += 1;
    }
    false
}

/// `looks_back` of an input as plan data.
fn input_looks_back(i: &InputData) -> (r: bool)
    ensures
        r == looks_back(i.den()),
{
    let one = match i.hi {
        Some(h) => h == 1,
        None => false,
    };
    !one || !i.pick.is_each()
}

/// `reads_parent` of an input as plan data.
fn input_reads_parent(i: &InputData, l: &Links) -> (r: bool)
    ensures
        r == reads_parent(i.den(), l@),
{
    let two = match i.hi {
        Some(h) => h == 2,
        None => false,
    };
    i.source.base.0 == l.output.0 && i.source.sub == 0 && (i.edge == l.across || i.edge == l.within)
        && i.lo == 1 && two && i.pick.is_each()
}

/// `reads_feed` of an input as plan data.
fn input_reads_feed(i: &InputData, l: &Links) -> (r: bool)
    ensures
        r == reads_feed(i.den(), l@),
{
    let two = match i.hi {
        Some(h) => h == 2,
        None => false,
    };
    let on = match l.feed {
        Some(f) => i.edge == f.edge && i.source.base.0 == f.from.0,
        None => false,
    };
    on && i.source.sub == 0 && i.lo == 1 && two && i.pick.is_each()
}

/// Node `n` reads the output of the step before.
fn node_reads_back(g: &GraphData, n: usize, l: &Links) -> (r: bool)
    requires
        n < g.nodes@.len(),
    ensures
        r == exists|i: int|
            0 <= i < g.nodes@[n as int].inputs@.len() && reads_parent(
                (#[trigger] g.nodes@[n as int].inputs@[i]).den(),
                l@,
            ),
{
    let v = &g.nodes[n].inputs;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            v@ == g.nodes@[n as int].inputs@,
            forall|k: int| 0 <= k < i ==> !reads_parent((#[trigger] v@[k]).den(), l@),
        decreases v.len() - i,
    {
        if input_reads_parent(&v[i], l) {
            assert(reads_parent(g.nodes@[n as int].inputs@[i as int].den(), l@));
            return true;
        }
        i += 1;
    }
    false
}

/// `reads_back`, decided.
fn reads_back_exec(g: &GraphData, l: &Links, st: usize) -> (r: bool)
    requires
        st < g.stages@.len(),
    ensures
        r == reads_back(g.den(), l@, StageId(st as nat)),
{
    let ghost sid = StageId(st as nat);
    proof {
        lemma_reads_back(*g, l@, sid);
    }
    let v = &g.stages[st].nodes;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            sid == StageId(st as nat),
            v@ == listed(*g, sid),
            forall|k: int| 0 <= k < i ==> !#[trigger] listed_reads_back(*g, l@, sid, k),
            reads_back(g.den(), l@, sid) <==> exists|k: int|
                0 <= k < v@.len() && #[trigger] listed_reads_back(*g, l@, sid, k),
        decreases v.len() - i,
    {
        let n = v[i];
        if n < g.nodes.len() as u64 && node_reads_back(g, n as usize, l) {
            assert(listed_reads_back(*g, l@, sid, i as int));
            return true;
        }
        i += 1;
    }
    false
}

/// `n` is one of the rule's leaves.
fn names_leaf(l: &Links, n: u64) -> (r: bool)
    ensures
        r == l@.names(reference_node_id(n)),
{
    proof {
        reveal(LinksV::names);
    }
    let mut i: usize = 0;
    while i < l.leaves.len()
        invariant
            i <= l.leaves@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] l.leaves@[k]).node.0 != n,
        decreases l.leaves.len() - i,
    {
        if l.leaves[i].node.0 == n {
            proof {
                reveal(LinksV::names);
                assert(l@.leaves[i as int].0 == reference_node_id(n));
            }
            return true;
        }
        i += 1;
    }
    assert forall|k: int| 0 <= k < l@.leaves.len() implies (#[trigger] l@.leaves[k]).0
        != reference_node_id(n) by {
        assert(l.leaves@[k].node.0 != n);
    }
    false
}

/// Node `n` is a leaf that is not a weight.
pub fn is_client_leaf_exec(g: &GraphData, n: u64) -> (r: bool)
    ensures
        r == is_client_leaf(g.den(), reference_node_id(n)),
{
    proof {
        reveal(GraphData::den);
    }
    if n >= g.nodes.len() as u64 {
        return false;
    }
    let op = g.nodes[n as usize].op;
    op < g.kinds.len() as u64 && matches!(g.kinds[op as usize], OpKindData::ClientInput)
}

/// `n` is the leaf of an auxiliary input that a request may have.
fn is_value_leaf(l: &Links, n: u64) -> (r: bool)
    ensures
        r == aux_input_node(l@, reference_node_id(n)),
{
    let mut i: usize = 0;
    while i < l.aux_input_kinds.len()
        invariant
            i <= l.aux_input_kinds@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] l.aux_input_kinds@[k]).leaf.0 != n,
        decreases l.aux_input_kinds.len() - i,
    {
        if l.aux_input_kinds[i].leaf.0 == n {
            assert(l@.aux_input_kinds[i as int].leaf == reference_node_id(n));
            return true;
        }
        i += 1;
    }
    assert forall|k: int| 0 <= k < l@.aux_input_kinds.len() implies (
    #[trigger] l@.aux_input_kinds[k]).leaf != reference_node_id(n) by {
        assert(l.aux_input_kinds@[k].leaf.0 != n);
    }
    false
}

/// Every leaf that is not a weight is the input leaf, one of the rule's leaves or that of an
/// auxiliary input of a request.
fn leaves_named(g: &GraphData, l: &Links) -> (r: bool)
    ensures
        r ==> forall|n: GraphNodeId| #[trigger]
            is_client_leaf(g.den(), n) ==> n == l@.input_node || l@.names(n) || aux_input_node(
                l@,
                n,
            ),
{
    let mut n: usize = 0;
    while n < g.nodes.len()
        invariant
            n <= g.nodes@.len(),
            forall|k: u64|
                k < n ==> (#[trigger] is_client_leaf(g.den(), reference_node_id(k))
                    ==> reference_node_id(k) == l@.input_node || l@.names(reference_node_id(k))
                    || aux_input_node(l@, reference_node_id(k))),
        decreases g.nodes.len() - n,
    {
        if is_client_leaf_exec(g, n as u64) && l.input_node.0 != n as u64 && !names_leaf(
            l,
            n as u64,
        ) && !is_value_leaf(l, n as u64) {
            return false;
        }
        n += 1;
    }
    assert forall|m: GraphNodeId| #[trigger] is_client_leaf(g.den(), m) implies m == l@.input_node
        || l@.names(m) || aux_input_node(l@, m) by {
        lemma_node(*g, m);
        assert(m == reference_node_id(m.base as u64));
        assert(is_client_leaf(g.den(), reference_node_id(m.base as u64)));
    }
    true
}

// ---------------------------------------------------------------- What the local leaves reach
/// The nodes of the data with their flag set.
spec fn flagged(f: Seq<bool>) -> ISet<GraphNodeId> {
    ISet::new(|n: GraphNodeId| n.sub == 0 && n.base < f.len() && f[n.base as int])
}

/// Node `n` has its flag set.
fn is_flagged(f: &[bool], n: &NodeIdData) -> (r: bool)
    ensures
        r == flagged(f@).contains(n.den()),
{
    n.sub == 0 && n.base.0 < f.len() as u64 && f[n.base.0 as usize]
}

/// The leaves marked `ByRequestLocal`, flagged. `None`: one is not a node of the graph.
fn flag_local(g: &GraphData, l: &Links) -> (r: Option<Vec<bool>>)
    ensures
        r matches Some(f) ==> f@.len() == g.nodes@.len() && forall|k: int|
            0 <= k < l@.leaves.len() && (#[trigger] l@.leaves[k]).1 is ByRequestLocal ==> flagged(
                f@,
            ).contains(l@.leaves[k].0),
{
    let mut f: Vec<bool> = Vec::new();
    f.resize(g.nodes.len(), false);
    let mut i: usize = 0;
    while i < l.leaves.len()
        invariant
            i <= l.leaves@.len(),
            f@.len() == g.nodes@.len(),
            forall|k: int|
                0 <= k < i && (#[trigger] l@.leaves[k]).1 is ByRequestLocal ==> flagged(
                    f@,
                ).contains(l@.leaves[k].0),
        decreases l.leaves.len() - i,
    {
        let n = l.leaves[i].node.0;
        assert(l@.leaves[i as int] == (reference_node_id(n), l.leaves@[i as int].mark));
        if matches!(l.leaves[i].mark, LeafDependence::ByRequestLocal) {
            if n >= g.nodes.len() as u64 {
                return None;
            }
            f.set(n as usize, true);
        }
        i += 1;
    }
    Some(f)
}

/// Node `n` computes from a flagged node at the same step.
fn node_reached(g: &GraphData, f: &[bool], n: usize) -> (r: bool)
    requires
        n < g.nodes@.len(),
    ensures
        !r ==> forall|i: int|
            0 <= i < g.nodes@[n as int].inputs@.len() && (
            #[trigger] g.nodes@[n as int].inputs@[i]).lo == 0 ==> !flagged(f@).contains(
                g.nodes@[n as int].inputs@[i].source.den(),
            ),
{
    let v = &g.nodes[n].inputs;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            forall|k: int|
                0 <= k < i && (#[trigger] v@[k]).lo == 0 ==> !flagged(f@).contains(
                    v@[k].source.den(),
                ),
        decreases v.len() - i,
    {
        if v[i].lo == 0 && is_flagged(f, &v[i].source) {
            return true;
        }
        i += 1;
    }
    false
}

/// Every node that computes from a flagged node at the same step is flagged.
spec fn settled(g: GraphData, f: Seq<bool>, upto: int) -> bool {
    forall|n: int, i: int|
        #![trigger g.nodes@[n].inputs@[i]]
        0 <= n < upto && 0 <= i < g.nodes@[n].inputs@.len() && g.nodes@[n].inputs@[i].lo == 0
            && flagged(f).contains(g.nodes@[n].inputs@[i].source.den()) ==> f[n]
}

/// One pass over the nodes. `false`: nothing was left to flag.
fn spread(g: &GraphData, f: &mut Vec<bool>) -> (more: bool)
    requires
        old(f)@.len() == g.nodes@.len(),
    ensures
        final(f)@.len() == g.nodes@.len(),
        forall|n: GraphNodeId| #[trigger]
            flagged(old(f)@).contains(n) ==> flagged(final(f)@).contains(n),
        !more ==> settled(*g, final(f)@, g.nodes@.len() as int),
{
    let mut more = false;
    let mut n: usize = 0;
    while n < g.nodes.len()
        invariant
            n <= g.nodes@.len(),
            f@.len() == g.nodes@.len(),
            forall|m: GraphNodeId| #[trigger]
                flagged(old(f)@).contains(m) ==> flagged(f@).contains(m),
            !more ==> settled(*g, f@, n as int),
        decreases g.nodes.len() - n,
    {
        if !f[n] && node_reached(g, f.as_slice(), n) {
            f.set(n, true);
            more = true;
        }
        n += 1;
    }
    more
}

/// No window on an earlier step reads a flagged node, except those that read the output before.
fn no_window_reads(g: &GraphData, l: &Links, f: &[bool]) -> (r: bool)
    ensures
        r ==> forall|n: int, i: int|
            #![trigger g.nodes@[n].inputs@[i]]
            0 <= n < g.nodes@.len() && 0 <= i < g.nodes@[n].inputs@.len() && looks_back(
                g.nodes@[n].inputs@[i].den(),
            ) && flagged(f@).contains(g.nodes@[n].inputs@[i].source.den()) ==> reads_parent(
                g.nodes@[n].inputs@[i].den(),
                l@,
            ) || reads_feed(g.nodes@[n].inputs@[i].den(), l@),
{
    let mut n: usize = 0;
    while n < g.nodes.len()
        invariant
            n <= g.nodes@.len(),
            forall|m: int, i: int|
                #![trigger g.nodes@[m].inputs@[i]]
                0 <= m < n && 0 <= i < g.nodes@[m].inputs@.len() && looks_back(
                    g.nodes@[m].inputs@[i].den(),
                ) && flagged(f@).contains(g.nodes@[m].inputs@[i].source.den()) ==> reads_parent(
                    g.nodes@[m].inputs@[i].den(),
                    l@,
                ) || reads_feed(g.nodes@[m].inputs@[i].den(), l@),
        decreases g.nodes.len() - n,
    {
        let v = &g.nodes[n].inputs;
        let mut i: usize = 0;
        while i < v.len()
            invariant
                i <= v@.len(),
                forall|k: int|
                    0 <= k < i && looks_back((#[trigger] v@[k]).den()) && flagged(f@).contains(
                        v@[k].source.den(),
                    ) ==> reads_parent(v@[k].den(), l@) || reads_feed(v@[k].den(), l@),
            decreases v.len() - i,
        {
            if input_looks_back(&v[i]) && is_flagged(f, &v[i].source) && !input_reads_parent(
                &v[i],
                l,
            ) && !input_reads_feed(&v[i], l) {
                return false;
            }
            i += 1;
        }
        n += 1;
    }
    true
}

/// The flags show `local_leaves_stay`.
proof fn lemma_local_leaves_stay(g: GraphData, l: LinksV, f: Seq<bool>)
    requires
        f.len() == g.nodes@.len(),
        forall|k: int|
            0 <= k < l.leaves.len() && (#[trigger] l.leaves[k]).1 is ByRequestLocal ==> flagged(
                f,
            ).contains(l.leaves[k].0),
        settled(g, f, g.nodes@.len() as int) && flagged(f).contains(l.output),
        forall|n: int, i: int|
            #![trigger g.nodes@[n].inputs@[i]]
            0 <= n < g.nodes@.len() && 0 <= i < g.nodes@[n].inputs@.len() && looks_back(
                g.nodes@[n].inputs@[i].den(),
            ) && flagged(f).contains(g.nodes@[n].inputs@[i].source.den()) ==> reads_parent(
                g.nodes@[n].inputs@[i].den(),
                l,
            ) || reads_feed(g.nodes@[n].inputs@[i].den(), l),
    ensures
        local_leaves_stay(g.den(), l),
{
    reveal(closed_over_request_local);
    reveal(no_lookback_reads);
    reveal(local_leaves_stay);
    let t = flagged(f);
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.den().nodes[n].inputs[i]]
        g.den().nodes.contains_key(n) && 0 <= i < g.den().nodes[n].inputs.len() implies {
        &&& g.den().nodes[n].inputs[i].window.lo == 0 && t.contains(
            g.den().nodes[n].inputs[i].source,
        ) ==> t.contains(n)
        &&& looks_back(g.den().nodes[n].inputs[i]) && t.contains(g.den().nodes[n].inputs[i].source)
            ==> reads_parent(g.den().nodes[n].inputs[i], l) || reads_feed(
            g.den().nodes[n].inputs[i],
            l,
        )
    } by {
        lemma_node(g, n);
        assert(g.den().nodes[n].inputs[i] == g.nodes@[n.base as int].inputs@[i].den());
    }
    assert(closed_over_request_local(g.den(), l, t));
    assert(no_lookback_reads(g.den(), l, t));
}

/// The flags, spread until nothing is left to flag. Each pass but the last flags a node, so a graph
/// of `n` nodes settles within `n + 1` passes; one whose nodes are listed after what they read
/// settles in two.
fn spread_all(g: &GraphData, f: &mut Vec<bool>) -> (r: Result<(), &'static str>)
    requires
        old(f)@.len() == g.nodes@.len(),
    ensures
        final(f)@.len() == g.nodes@.len(),
        forall|n: GraphNodeId| #[trigger]
            flagged(old(f)@).contains(n) ==> flagged(final(f)@).contains(n),
        r is Ok ==> settled(*g, final(f)@, g.nodes@.len() as int),
{
    let mut left: usize = g.nodes.len();
    while spread(g, f)
        invariant
            f@.len() == g.nodes@.len(),
            forall|n: GraphNodeId| #[trigger]
                flagged(old(f)@).contains(n) ==> flagged(f@).contains(n),
        ensures
            settled(*g, f@, g.nodes@.len() as int),
        decreases left,
    {
        // Never reached, so no test: each pass that goes on flags one more node, and there are
        // `left` of them. The bound ends the loop without a proof of that count.
        if left == 0 {
            // verus-lint: allow(refusal-causes-asserted): never reached, see above
            return Err("what a leaf by request reaches did not settle");
        }
        left -= 1;
    }
    Ok(())
}

/// `local_leaves_stay`, decided by flagging what the leaves reach, and then what the output does.
/// Where the output reads the settings, as every sampler does, the first flags have it.
fn check_local_leaves_stay(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    requires
        output_computed(g.den(), l@),
    ensures
        r is Ok ==> local_leaves_stay(g.den(), l@),
{
    let mut f = match flag_local(g, l) {
        Some(f) => f,
        None => return Err("the rule names a leaf that is not in the graph"),
    };
    spread_all(g, &mut f)?;
    if !no_window_reads(g, l, f.as_slice()) {
        return Err("a later step reads what a leaf by request reaches");
    }
    let (out, all) = (l.output.0 as usize, g.nodes.len());
    proof {
        lemma_node(*g, l@.output);
        assert(l.output.0 < all && out == l.output.0);
    }
    if !f[out] {
        let ghost was = f@;
        f.set(out, true);
        assert forall|n: GraphNodeId| #[trigger] flagged(was).contains(n) implies flagged(
            f@,
        ).contains(n) by {}
        assert(flagged(f@).contains(l@.output));
        spread_all(g, &mut f)?;
        if !no_window_reads(g, l, f.as_slice()) {
            return Err(
                "a later step reads what a step computes from its own output, and not the output alone",
            );
        }
    }
    proof {
        assert(flagged(f@).contains(l@.output));
        lemma_local_leaves_stay(*g, l@, f@);
    }
    Ok(())
}

/// Stage `st` emits the rule's output node and nothing else.
fn emits_output_exec(g: &GraphData, l: &Links, st: usize) -> (r: bool)
    requires
        st < g.stages@.len(),
    ensures
        r ==> emits_output(g.den(), l@, StageId(st as nat)),
{
    let out = &g.stages[st].outputs;
    if out.len() != 1 || out[0] != l.output.0 {
        return false;
    }
    proof {
        reveal(GraphData::den);
        assert(g.den().outputs[StageId(st as nat)] =~= seq![l@.output]);
    }
    true
}

/// `stages_ok`, decided.
fn check_stages(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> l.input_stage < g.stages@.len() && l.first_stage < g.stages@.len() && l.stage
            < g.stages@.len(),
        r is Ok ==> stages_ok(g.den(), l@),
{
    let n = g.stages.len() as u64;
    if l.input_stage >= n || l.first_stage >= n || l.stage >= n {
        return Err("a stage the rule names is not in the graph");
    }
    let (input, first, next) = (l.input_stage as usize, l.first_stage as usize, l.stage as usize);
    proof {
        reveal(stages_ok);
        lemma_stage(*g, l@.input_stage, l@.input_node);
        lemma_stage(*g, l@.first_stage, l@.input_node);
        lemma_stage(*g, l@.stage, l@.input_node);
    }
    if !in_stage(g, input, l.input_node) {
        return Err("an input step does not take its row in");
    }
    if reads_back_exec(g, l, input) {
        return Err("an input step has two sources for its word");
    }
    if !emits_output_exec(g, l, first) || !emits_output_exec(g, l, next) {
        return Err("a step whose output is delivered does not emit the rule's output node alone");
    }
    let row = in_stage(g, first, l.input_node);
    if row != l.input_first {
        return Err("the rule and the graph differ on whether the first output step takes in a row");
    }
    if row && reads_back_exec(g, l, first) {
        return Err("the first output step has two sources for its word");
    }
    let leaf = in_stage(g, next, l.input_node);
    let window = reads_back_exec(g, l, next);
    if !leaf && !window {
        return Err("a step that goes on has no source for the output before it");
    }
    if leaf && window {
        return Err("a step that goes on has two sources for the output before it");
    }
    if leaf != l.fed {
        return Err("the rule and the graph differ on where a step takes the output before it");
    }
    Ok(())
}

// ---------------------------------------------------------------- Windows on earlier steps
/// Edge `e` is one that the rule keeps.
fn keeps(l: &Links, e: u64) -> (r: bool)
    ensures
        r == l@.kept.contains(EdgeId(e as nat)),
{
    let mut i: usize = 0;
    while i < l.kept.len()
        invariant
            i <= l.kept@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] l.kept@[k] != e,
        decreases l.kept.len() - i,
    {
        if l.kept[i] == e {
            assert(l@.kept[i as int] == EdgeId(e as nat));
            return true;
        }
        i += 1;
    }
    assert(forall|k: int|
        0 <= k < l@.kept.len() ==> #[trigger] l@.kept[k] == EdgeId(l.kept@[k] as nat));
    false
}

/// `names_edge`, decided.
fn names_edge_exec(l: &Links, e: u64) -> (r: bool)
    ensures
        r == names_edge(l@, EdgeId(e as nat)),
{
    let on_feed = match l.feed {
        Some(f) => e == f.edge,
        None => false,
    };
    on_feed || e == l.across || e == l.within || e == l.input_edge || e == l.load_edge || keeps(
        l,
        e,
    )
}

/// `window_ok`, decided.
fn check_link_window(i: &InputData, l: &Links) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> window_ok(i.den(), l@),
{
    let back = input_looks_back(i);
    if back && !names_edge_exec(l, i.edge) {
        return Err("a step reads an earlier one over an edge the rule does not name");
    }
    let good = input_reads_parent(i, l) || input_reads_feed(i, l);
    if back && i.source.base.0 == l.output.0 && i.source.sub == 0 && !good {
        return Err("a step reads an output that is not the one of the step before");
    }
    let on_feed = match l.feed {
        Some(f) => i.edge == f.edge,
        None => false,
    };
    if back && on_feed && !good {
        return Err("a step reads something other than the output over the feed edge");
    }
    Ok(())
}

/// Every input of the `k`-th node that stage `st` lists is `window_ok`.
spec fn listed_windows_ok(g: GraphData, l: LinksV, st: StageId, k: int) -> bool {
    let n = listed(g, st)[k];
    n < g.nodes@.len() ==> forall|i: int|
        0 <= i < g.nodes@[n as int].inputs@.len() ==> window_ok(
            (#[trigger] g.nodes@[n as int].inputs@[i]).den(),
            l,
        )
}

/// `window_ok` for every input of every node of stage `st`.
fn check_stage_windows(g: &GraphData, l: &Links, st: usize) -> (r: Result<(), &'static str>)
    requires
        st < g.stages@.len(),
    ensures
        r is Ok ==> forall|k: int|
            0 <= k < listed(*g, StageId(st as nat)).len() ==> #[trigger] listed_windows_ok(
                *g,
                l@,
                StageId(st as nat),
                k,
            ),
{
    let ghost sid = StageId(st as nat);
    let v = &g.stages[st].nodes;
    let mut k: usize = 0;
    while k < v.len()
        invariant
            k <= v@.len(),
            v@ == listed(*g, sid),
            forall|j: int| 0 <= j < k ==> #[trigger] listed_windows_ok(*g, l@, sid, j),
        decreases v.len() - k,
    {
        if v[k] < g.nodes.len() as u64 {
            let ins = &g.nodes[v[k] as usize].inputs;
            let mut i: usize = 0;
            while i < ins.len()
                invariant
                    i <= ins@.len(),
                    forall|j: int| 0 <= j < i ==> window_ok((#[trigger] ins@[j]).den(), l@),
                decreases ins.len() - i,
            {
                check_link_window(&ins[i], l)?;
                i += 1;
            }
        }
        assert(listed_windows_ok(*g, l@, sid, k as int));
        k += 1;
    }
    Ok(())
}

/// A node of a stage whose listed nodes are fine is fine.
proof fn lemma_stage_windows(g: GraphData, l: LinksV, st: StageId, n: GraphNodeId, i: int)
    requires
        st.0 < g.stages@.len(),
        forall|k: int| 0 <= k < listed(g, st).len() ==> #[trigger] listed_windows_ok(g, l, st, k),
        g.den().stages[st].contains(n),
        g.den().nodes.contains_key(n),
        0 <= i < g.den().nodes[n].inputs.len(),
    ensures
        window_ok(g.den().nodes[n].inputs[i], l),
{
    lemma_stage(g, st, n);
    lemma_node(g, n);
    let k = choose|k: int|
        0 <= k < g.stages@[st.0 as int].nodes@.len() && n == reference_node_id(
            #[trigger] g.stages@[st.0 as int].nodes@[k],
        );
    assert(listed(g, st)[k] == g.stages@[st.0 as int].nodes@[k]);
    assert(listed_windows_ok(g, l, st, k));
}

/// `windows_ok` and `input_edge_apart`, decided.
fn check_windows(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    requires
        l.input_stage < g.stages@.len() && l.first_stage < g.stages@.len() && l.stage
            < g.stages@.len(),
    ensures
        r is Ok ==> windows_ok(g.den(), l@) && input_edge_apart(l@),
{
    if !l.input_first && (l.across == l.input_edge || l.within == l.input_edge) {
        return Err(
            "the first output step takes in no row, and the input edge is one on which outputs are read",
        );
    }
    let count = g.stages.len();
    assert(l.input_stage < count && l.first_stage < count && l.stage < count);
    check_stage_windows(g, l, l.input_stage as usize)?;
    check_stage_windows(g, l, l.first_stage as usize)?;
    check_stage_windows(g, l, l.stage as usize)?;
    proof {
        reveal(windows_ok);
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.den().nodes[n].inputs[i]]
            in_rule_stage(g.den(), l@, n) && g.den().nodes.contains_key(n) && 0 <= i
                < g.den().nodes[n].inputs.len() implies window_ok(
            g.den().nodes[n].inputs[i],
            l@,
        ) by {
            let st = if g.den().stages[l@.input_stage].contains(n) {
                l@.input_stage
            } else if g.den().stages[l@.first_stage].contains(n) {
                l@.first_stage
            } else {
                l@.stage
            };
            lemma_stage_windows(*g, l@, st, n, i);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- The load step
/// The nodes stage `st` lists, flagged. `None`: one is not a node of the graph.
fn flag_stage(g: &GraphData, st: usize) -> (r: Option<Vec<bool>>)
    requires
        st < g.stages@.len(),
    ensures
        r matches Some(f) ==> f@.len() == g.nodes@.len() && flagged(f@) =~= g.den().stages[StageId(
            st as nat,
        )],
{
    let ghost sid = StageId(st as nat);
    let v = &g.stages[st].nodes;
    let mut f: Vec<bool> = Vec::new();
    f.resize(g.nodes.len(), false);
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            v@ == listed(*g, sid),
            f@.len() == g.nodes@.len(),
            forall|n: GraphNodeId| #[trigger]
                flagged(f@).contains(n) <==> exists|k: int|
                    0 <= k < i && n == reference_node_id(#[trigger] v@[k]),
        decreases v.len() - i,
    {
        let n = v[i];
        if n >= g.nodes.len() as u64 {
            return None;
        }
        let ghost before = f@;
        f.set(n as usize, true);
        assert forall|m: GraphNodeId| #[trigger]
            flagged(f@).contains(m) <==> exists|k: int|
                0 <= k < i + 1 && m == reference_node_id(#[trigger] v@[k]) by {
            assert(flagged(f@).contains(m) <==> flagged(before).contains(m) || m
                == reference_node_id(v@[i as int]));
        }
        i += 1;
    }
    proof {
        assert forall|n: GraphNodeId| #[trigger]
            flagged(f@).contains(n) <==> g.den().stages[sid].contains(n) by {
            lemma_stage(*g, sid, n);
        }
    }
    Some(f)
}

/// Stage `st` lists no flagged node.
fn stage_apart(g: &GraphData, st: usize, f: &[bool]) -> (r: bool)
    requires
        st < g.stages@.len(),
    ensures
        r ==> forall|n: GraphNodeId| #[trigger]
            flagged(f@).contains(n) ==> !g.den().stages[StageId(st as nat)].contains(n),
{
    let ghost sid = StageId(st as nat);
    let v = &g.stages[st].nodes;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            v@ == listed(*g, sid),
            forall|k: int|
                0 <= k < i ==> !flagged(f@).contains(reference_node_id(#[trigger] v@[k])),
        decreases v.len() - i,
    {
        let n = v[i];
        if n < f.len() as u64 && f[n as usize] {
            return false;
        }
        i += 1;
    }
    proof {
        assert forall|n: GraphNodeId| #[trigger]
            flagged(f@).contains(n) implies !g.den().stages[sid].contains(n) by {
            lemma_stage(*g, sid, n);
        }
    }
    true
}

/// `load_input_ok`, decided.
fn check_load_input(i: &InputData, l: &Links, inside: bool, held: bool) -> (r: bool)
    ensures
        r == load_input_ok(i.den(), l@, inside, held),
{
    let one = !input_looks_back(i);
    let two = match i.hi {
        Some(h) => h == 2,
        None => false,
    };
    if inside {
        held && i.lo == 0 && one
    } else if held {
        i.edge == l.load_edge && i.lo == 1 && two && i.pick.is_each()
    } else {
        i.edge != l.load_edge || one
    }
}

/// Node `n` is fine beside the load stage, whose nodes are flagged: a weight is in it, a leaf of a
/// request is not, and each input is `load_input_ok`.
spec fn load_node_ok(g: GraphData, l: LinksV, f: Seq<bool>, n: int) -> bool {
    let id = GraphNodeId { base: n as nat, sub: 0 };
    &&& kind_of(g.den(), OpId(g.nodes@[n].op as nat)) == Some(OpKind::Weight) ==> flagged(
        f,
    ).contains(id)
    &&& flagged(f).contains(id) ==> !is_client_leaf(g.den(), id)
    &&& forall|i: int|
        0 <= i < g.nodes@[n].inputs@.len() ==> load_input_ok(
            (#[trigger] g.nodes@[n].inputs@[i]).den(),
            l,
            flagged(f).contains(id),
            flagged(f).contains(g.nodes@[n].inputs@[i].source.den()),
        )
}

/// `load_node_ok`, decided.
fn check_load_node(g: &GraphData, l: &Links, f: &[bool], n: usize) -> (r: Result<(), &'static str>)
    requires
        n < g.nodes@.len(),
        f@.len() == g.nodes@.len(),
    ensures
        r is Ok ==> load_node_ok(*g, l@, f@, n as int),
{
    let op = g.nodes[n].op;
    let weight = op < g.kinds.len() as u64 && matches!(g.kinds[op as usize], OpKindData::Weight);
    proof {
        reveal(GraphData::den);
        assert(weight == (kind_of(g.den(), OpId(op as nat)) == Some(OpKind::Weight)));
        assert(flagged(f@).contains(reference_node_id(n as u64)) == f@[n as int]);
    }
    if weight && !f[n] {
        return Err("a weight is not in the load stage");
    }
    if f[n] && is_client_leaf_exec(g, n as u64) {
        return Err("the load stage takes in a leaf of a request");
    }
    let v = &g.nodes[n].inputs;
    let inside = f[n];
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            forall|k: int|
                0 <= k < i ==> load_input_ok(
                    (#[trigger] v@[k]).den(),
                    l@,
                    inside,
                    flagged(f@).contains(v@[k].source.den()),
                ),
        decreases v.len() - i,
    {
        if !check_load_input(&v[i], l, inside, is_flagged(f, &v[i].source)) {
            return Err("a node reads the load step at another place than over the load edge");
        }
        i += 1;
    }
    Ok(())
}

/// The load edge is none of the rule's other edges.
fn check_load_edge(l: &Links) -> (r: bool)
    ensures
        r ==> load_edge_apart(l@),
{
    l.load_edge != l.across && l.load_edge != l.within && l.load_edge != l.input_edge && !keeps(
        l,
        l.load_edge,
    )
}

/// The flags of the load stage show `weights_loaded`.
proof fn lemma_weights_loaded(g: GraphData, l: LinksV, f: Seq<bool>)
    requires
        load_edge_apart(l),
        g.den().stages.contains_key(l.load_stage),
        !g.den().outputs.contains_key(l.load_stage),
        f.len() == g.nodes@.len(),
        flagged(f) == g.den().stages[l.load_stage],
        forall|n: GraphNodeId| #[trigger] flagged(f).contains(n) ==> !in_rule_stage(g.den(), l, n),
        forall|n: int| 0 <= n < g.nodes@.len() ==> #[trigger] load_node_ok(g, l, f, n),
    ensures
        weights_loaded(g.den(), l),
{
    reveal(weights_loaded);
    reveal(load_stage_ok);
    assert forall|n: GraphNodeId| #[trigger] g.den().nodes.contains_key(n) implies load_node_ok(
        g,
        l,
        f,
        n.base as int,
    ) && n.sub == 0 && n.base < g.nodes@.len() by {
        lemma_node(g, n);
    }
    assert forall|n: GraphNodeId| #[trigger]
        g.den().nodes.contains_key(n) && kind_of(g.den(), g.den().nodes[n].op) == Some(
            OpKind::Weight,
        ) implies g.den().stages[l.load_stage].contains(n) by {
        lemma_node(g, n);
        assert(load_node_ok(g, l, f, n.base as int));
    }
    assert forall|n: GraphNodeId| #[trigger]
        g.den().stages[l.load_stage].contains(n) implies !is_client_leaf(g.den(), n)
        && !in_rule_stage(g.den(), l, n) by {
        assert(flagged(f).contains(n));
        assert(load_node_ok(g, l, f, n.base as int));
        assert(n == (GraphNodeId { base: n.base, sub: 0 }));
    }
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.den().nodes[n].inputs[i]]
        g.den().nodes.contains_key(n) && 0 <= i
            < g.den().nodes[n].inputs.len() implies load_input_ok(
        g.den().nodes[n].inputs[i],
        l,
        g.den().stages[l.load_stage].contains(n),
        g.den().stages[l.load_stage].contains(g.den().nodes[n].inputs[i].source),
    ) by {
        lemma_node(g, n);
        assert(load_node_ok(g, l, f, n.base as int));
        assert(g.den().nodes[n].inputs[i] == g.nodes@[n.base as int].inputs@[i].den());
    }
}

/// A stage that lists no output has none.
proof fn lemma_silent_stage_at(g: GraphData, st: StageId)
    requires
        st.0 < g.stages@.len(),
        g.stages@[st.0 as int].outputs@.len() == 0,
    ensures
        !g.den().outputs.contains_key(st),
{
    reveal(GraphData::den);
}

/// `load_node_ok` for every node.
fn check_load_nodes(g: &GraphData, l: &Links, f: &[bool]) -> (r: Result<(), &'static str>)
    requires
        f@.len() == g.nodes@.len(),
    ensures
        r is Ok ==> forall|n: int|
            0 <= n < g.nodes@.len() ==> #[trigger] load_node_ok(*g, l@, f@, n),
{
    let mut n: usize = 0;
    while n < g.nodes.len()
        invariant
            n <= g.nodes@.len(),
            f@.len() == g.nodes@.len(),
            forall|k: int| 0 <= k < n ==> #[trigger] load_node_ok(*g, l@, f@, k),
        decreases g.nodes.len() - n,
    {
        check_load_node(g, l, f, n)?;
        n += 1;
    }
    Ok(())
}

/// `weights_loaded`, decided in one pass over the nodes and the stages.
fn check_weights_loaded(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    requires
        stages_ok(g.den(), l@),
        l.input_stage < g.stages@.len() && l.first_stage < g.stages@.len() && l.stage
            < g.stages@.len(),
    ensures
        r is Ok ==> weights_loaded(g.den(), l@),
{
    if !check_load_edge(l) {
        return Err("the load edge is one of the rule's other edges");
    }
    let count = g.stages.len();
    if l.load_stage >= count as u64 {
        return Err("the load stage is not in the graph");
    }
    let st = l.load_stage as usize;
    if !g.stages[st].outputs.is_empty() {
        return Err("the load stage emits a value");
    }
    proof {
        lemma_silent_stage_at(*g, l@.load_stage);
        lemma_stage(*g, l@.load_stage, l@.input_node);
    }
    let f = match flag_stage(g, st) {
        Some(f) => f,
        None => return Err("the load stage lists a node that is not in the graph"),
    };
    let own = stage_apart(g, l.input_stage as usize, f.as_slice()) && stage_apart(
        g,
        l.first_stage as usize,
        f.as_slice(),
    ) && stage_apart(g, l.stage as usize, f.as_slice());
    if !own {
        return Err("a step of a request instantiates a node of the load stage");
    }
    check_load_nodes(g, l, f.as_slice())?;
    proof {
        lemma_weights_loaded(*g, l@, f@);
    }
    Ok(())
}

/// `links_ok`, decided. A refusal is a fixed phrase that names what does not fit.
pub fn check_links(g: &GraphData, l: &Links) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> links_ok(g.den(), l@),
{
    proof {
        reveal(leaves_covered);
        reveal(links_ok);
    }
    check_stages(g, l)?;
    if !is_client_leaf_exec(g, l.input_node.0) {
        return Err("the rule's input node is not an input leaf of the graph");
    }
    if names_leaf(l, l.input_node.0) {
        return Err("the rule gives the input leaf a value of its own");
    }
    if !leaves_named(g, l) {
        return Err("the graph has an input leaf the rule gives no value");
    }
    check_weights_loaded(g, l)?;
    check_windows(g, l)?;
    feed::check_device_feed(g, l)?;
    input_tokens::check_output(g, l)?;
    check_local_leaves_stay(g, l)?;
    let one = l.across == l.within && l.within == l.input_edge;
    if l.fed && !one {
        return Err(
            "a fed rule needs one edge between records, inside a record and along the input",
        );
    }
    if l.across != l.within {
        return Err(
            "a rule's edge between records (across) is not its edge inside a record (within)",
        );
    }
    if l.input_edge != l.across && !keeps(l, l.input_edge) {
        return Err(
            "the rule's input edge is neither its edge between steps (across) nor one that it keeps (kept)",
        );
    }
    input_tokens::check_input_token_look_back(g, l)?;
    proof {
        reveal(weights_loaded);
        reveal(load_stage_ok);
    }
    aux_inputs::check_aux_input_kinds(g, l)?;
    input_tokens::check_keeps_values(l)
}

} // verus!
#[cfg(test)]
mod tests;
