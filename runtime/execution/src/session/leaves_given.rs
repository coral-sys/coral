//! **Every other leaf of a request's steps holds the rule's value** (`leaves_ok`, the second half
//! of the request map). Such a leaf is a client leaf that is not the input node, for example a
//! position or a sampling setting, and takes in no input token. The step rule gives its value, from
//! the step's place and from what its request asked for.
//!
//! The run takes these values in with the record that runs their steps (`leaves_from`, beside the
//! tokens at the input node). So `run_leaves` holds of the run after every record
//! (`lemma_leaves_added`), also one that is in flight or failed half way, and `leaves_ok` follows
//! for the session's request table (`lemma_leaves_ok`).
//!
//! The same values reach the devices: `push_leaves` makes them with the rule's own functions at
//! each step's depth, as the list with which the record check compares the staged block
//! (`LeafInputs::values`). The list agrees with the run (`values_given`), so the check is about the
//! run's values, and a block that holds another step's position is refused.
//!
//! Nothing here names a rule. A rule whose links name no other leaf gives no value, and its list is
//! empty.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
mod due;
mod run;

#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{ReqLine, LineageLog, line};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::keys::value_links;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::requests::values::held_step_input;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::value_list::steps_rise;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::leaves::{find_value, value_id, value_tensor, values_env};
use coral_runtime_session_tables::lineage::StepInputForm;
use coral_runtime_table_checks::staged_facts::elems::Elems;
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
use coral_graph_ir::data::{GraphData, NodeIdData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::links::{in_stage, is_client_leaf_exec, Links};
use coral_spec::serving::links::LeafDependence;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{is_client_leaf, links_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{rule_place, rule_request};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    ReqId, ReqSpec, Served, steps_before_on_edges, input_value, leaf_value, steps_before,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{plain_place, same_depths};
use coral_runtime_plugin::plugin::step_rule::{Depths, StepRule};
use coral_spec::serving::request::{Depth, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_runtime_plugin::plugin::tensor::TensorRef;
use coral_spec::model::value::TensorDataV;
use coral_runtime_plugin::plugin::Request;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Outcome, Tensor};
use coral_spec::model::eval::{CodecEnv, Env};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, StageId, StepGraph, StepId, ValueId, instantiated, parent};
use coral_spec::model::graph::{OperatorGraph, GraphNodeId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{Run, input_node};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_node;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

#[cfg(verus_keep_ghost)]
pub use run::{
    lemma_asked_first, lemma_due_named, lemma_leaves_fed_apart, lemma_leaves_ok, lemma_no_leaves,
    lemma_no_value_leaf, lemma_reads_links, lemma_values_mean,
};
#[cfg(verus_keep_ghost)]
pub(crate) use run::{
    lemma_before_kept, lemma_due_stage, lemma_from_same, lemma_leaves_added, lemma_leaves_later,
};

#[cfg(verus_keep_ghost)]
pub use due::{lemma_batched_request_due, lemma_chain_before, lemma_due_listed};

verus! {

// ---------------------------------------------------------------- What the run holds
/// How a step rule gives a leaf its value: by the step's place, or by what the step's request asked
/// for. The session keeps these two functions of its rule beside the rule's links, so what it says
/// of its run names no rule.
pub ghost struct LeafValueRules {
    /// For a leaf marked by place.
    pub place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    /// For a leaf marked by request.
    pub request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
}

/// The functions of the rule `rule`.
// verus-lint: allow(no-new-open-spec): the two functions that leaves_ok names
pub open spec fn leaf_value_rules<O: OpList, R: StepRule<O>>(rule: R) -> LeafValueRules {
    LeafValueRules { place: rule_place::<O, R>(rule), request: rule_request::<O, R>(rule) }
}

/// Step `id.step` has the client leaf `id.node`, which is neither the input node nor a leaf that
/// takes in an auxiliary input. So the rule gives its value.
// verus-lint: allow(no-new-open-spec): which leaves a record takes in beside its rows; the session's run is stated with it
pub open spec fn leaf_due(w: Served, l: LinksV, id: ValueId) -> bool {
    id.node != l.input_node && !aux_input_node(l, id.node) && input_node(w.d, id.node)
        && instantiated(optimized_graph(w.d), w.r.step_graph, id)
}

/// Leaf `id` is the one at which its step takes in the auxiliary input that its line says it holds.
// verus-lint: allow(no-new-open-spec): the third case of what a run took in
pub open spec fn value_due(l: LinksV, t: LineageLog, id: ValueId) -> bool {
    id.step.0 < t.steps.len() && (line(t.steps, id.step).value matches Some(v) && v.kind
        < l.aux_input_kinds.len() && l.aux_input_kinds[v.kind as int].leaf == id.node)
}

/// What the request of step `s` asked for, as `leaf_value` reads it: its input and its seed, from
/// the step's line. The other fields are arbitrary.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn asker(t: LineageLog, s: StepId) -> ReqSpec {
    let q = t.reqs[line(t.steps, s).req->0];
    ReqSpec { input: q.input, resolved_seed: q.resolved_seed, ..arbitrary() }
}

/// The rule's value of leaf `id`.
// verus-lint: allow(no-new-open-spec): one name for leaf_value at a step's own request
pub open spec fn due_value(
    w: Served,
    l: LinksV,
    v: LeafValueRules,
    t: LineageLog,
    id: ValueId,
) -> TensorDataV {
    leaf_value(w, l, v.place, v.request, asker(t, id.step), id.step, id.node)
}

/// The run holds the rule's value at leaf `id`.
// verus-lint: allow(no-new-open-spec): the clause of run_leaves
pub open spec fn leaf_held(
    w: Served,
    l: LinksV,
    v: LeafValueRules,
    t: LineageLog,
    id: ValueId,
) -> bool {
    &&& w.r.ingress.contains_key(id)
    &&& due_value(w, l, v, t, id).meaning(w.sem.codecs) == Some(w.r.ingress[id])
}

/// **The run holds the rule's value at every other leaf of its steps.** Apart from these it holds
/// only the input node's values and the auxiliary inputs that its steps hold. `t`: the session's
/// lines for the run's steps.
#[verifier::opaque]
pub open spec fn run_leaves(w: Served, l: LinksV, v: LeafValueRules, t: LineageLog) -> bool {
    &&& forall|id: ValueId| #[trigger] leaf_due(w, l, id) ==> leaf_held(w, l, v, t, id)
    &&& forall|id: ValueId| #[trigger]
        w.r.ingress.contains_key(id) ==> id.node == l.input_node || leaf_due(w, l, id) || value_due(
            l,
            t,
            id,
        )
}

/// **The leaf values that the steps from `n0` on take in** beside their tokens: a record adds
/// exactly these to the run.
#[verifier::opaque]
pub open spec fn leaves_from(
    w: Served,
    l: LinksV,
    v: LeafValueRules,
    t: LineageLog,
    n0: nat,
) -> IMap<ValueId, Tensor> {
    IMap::new(
        |id: ValueId| id.step.0 >= n0 && leaf_due(w, l, id),
        |id: ValueId| due_value(w, l, v, t, id).meaning(w.sem.codecs)->0,
    )
}

/// Two step graphs have the same steps, each of the same stage.
#[verifier::opaque]
pub open spec fn same_stages(d: StepGraph, d2: StepGraph) -> bool {
    d.steps.len() == d2.steps.len() && forall|i: int|
        0 <= i < d.steps.len() ==> (#[trigger] d.steps[i]).stage == d2.steps[i].stage
}

/// Two runs that differ only in what fed their steps: the stages, the parents on the edges that a
/// rule reads, and the value at every leaf but the input node's are the same.
#[verifier::opaque]
pub open spec fn fed_apart(r: Run, r2: Run, l: LinksV) -> bool {
    &&& same_stages(r.step_graph, r2.step_graph)
    &&& forall|s: StepId, e: EdgeId|
        e == l.across || e == l.within || e == l.input_edge ==> #[trigger] parent(
            r.step_graph,
            s,
            e,
        ) == parent(r2.step_graph, s, e)
    &&& forall|id: ValueId|
        id.node != l.input_node ==> #[trigger] r.ingress.contains_key(id)
            == r2.ingress.contains_key(id) && (r.ingress.contains_key(id) ==> r.ingress[id]
            == r2.ingress[id])
}

/// If two places are the same on the links' own edges, the rule gives leaf `n` one value for both.
// verus-lint: allow(no-new-open-spec): a named piece of reads_links, which its quantifier is matched by
pub open spec fn gives_same(
    v: LeafValueRules,
    l: LinksV,
    a: Depth,
    b: Depth,
    q: (ReqInput, u64),
    n: GraphNodeId,
) -> bool {
    same_depths(a, b, l) ==> (v.place)(a, n) == (v.place)(b, n) && (v.request)(q.0, q.1, a, n) == (
    v.request)(q.0, q.1, b, n)
}

/// The rule's values depend only on the depths on the links' own edges
/// (`StepRule::lemma_leaf_by_links`).
#[verifier::opaque]
pub open spec fn reads_links(v: LeafValueRules, l: LinksV) -> bool {
    forall|a: Depth, b: Depth, q: (ReqInput, u64), n: GraphNodeId| #[trigger]
        gives_same(v, l, a, b, q, n)
}

/// Both values that the rule may give leaf `n` for the request `q` at place `at` have a meaning.
// verus-lint: allow(no-new-open-spec): the clause of values_mean
pub open spec fn value_means(
    v: LeafValueRules,
    q: ReqLine,
    at: Depth,
    n: GraphNodeId,
    cx: CodecEnv,
) -> bool {
    (v.place)(at, n).meaning(cx) is Some && (v.request)(q.input, q.resolved_seed, at, n).meaning(
        cx,
    ) is Some
}

/// Every value that the rule may give a leaf for a registered request has a meaning.
#[verifier::opaque]
pub open spec fn values_mean(l: LinksV, v: LeafValueRules, t: LineageLog, cx: CodecEnv) -> bool {
    forall|q: ReqId, at: Depth, n: GraphNodeId|
        t.reqs.contains_key(q) && #[trigger] l.names(n) ==> #[trigger] value_means(
            v,
            t.reqs[q],
            at,
            n,
            cx,
        )
}

/// Every registered request is one the rule admits.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the session gives it from what admission kept
pub open spec fn askers_admitted<O: OpList, R: StepRule<O>>(rule: R, t: LineageLog) -> bool {
    forall|q: ReqId| #[trigger] t.reqs.contains_key(q) ==> rule.admits_ok(t.reqs[q].input)
}

/// At its steps from `n0` on, apart from the input node, the run takes in exactly `more` and the
/// auxiliary inputs that the lines `t` say its steps hold.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): how a record's inputs grow the run's
pub open spec fn leaves_come(
    w2: Served,
    l: LinksV,
    t: LineageLog,
    more: IMap<ValueId, Tensor>,
    n0: nat,
) -> bool {
    forall|id: ValueId|
        #![trigger w2.r.ingress.contains_key(id)]
        #![trigger more.contains_key(id)]
        id.step.0 >= n0 && id.node != l.input_node ==> w2.r.ingress.contains_key(id) == (
        more.contains_key(id) || value_due(l, t, id)) && (more.contains_key(id) ==> w2.r.ingress[id]
            == more[id])
}

/// The rule's links fit the deployment's reference graph, and its certificate passes the data
/// check. The plan verifier checked both once.
#[verifier::opaque]
pub open spec fn leaf_ground(d: Deployment, l: LinksV) -> bool {
    links_ok(d.reference_graph, l) && admissible_data(d.reference_graph, d.cert)
}

// ---------------------------------------------------------------- What verified startup finds
/// The rule's stage that a step belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepStage {
    /// An input step before the first output step.
    Input,
    /// The request's first output step.
    First,
    /// A step that continues from an output.
    Later,
}

impl StepStage {
    /// The stage in the graph.
    // verus-lint: allow(no-new-open-spec): one case a stage
    pub open spec fn of(self, l: LinksV) -> StageId {
        match self {
            StepStage::Input => l.input_stage,
            StepStage::First => l.first_stage,
            StepStage::Later => l.stage,
        }
    }
}

/// A leaf to which the rule gives a value, with the stages whose steps have it.
pub struct RuleLeaf {
    /// The leaf.
    pub node: NodeIx,
    /// Whether its value is by place, and not by request.
    pub by_place: bool,
    /// Whether an input step has it.
    pub input: bool,
    /// Whether a first output step has it.
    pub first: bool,
    /// Whether a later step has it.
    pub later: bool,
}

impl RuleLeaf {
    /// Whether a step of stage `st` has the leaf.
    // verus-lint: allow(no-new-open-spec): one case a stage
    pub open spec fn has(self, st: StepStage) -> bool {
        match st {
            StepStage::Input => self.input,
            StepStage::First => self.first,
            StepStage::Later => self.later,
        }
    }

    /// `has`, computed.
    pub(crate) fn check_given_at_stage(&self, st: StepStage) -> (r: bool)
        ensures
            r == self.has(st),
    {
        match st {
            StepStage::Input => self.input,
            StepStage::First => self.first,
            StepStage::Later => self.later,
        }
    }

    /// The leaf is right for the graph `g` and the links `l`: it is marked as the links mark it,
    /// and it is at the stages of the graph that have it, if it is a client leaf at all.
    #[verifier::opaque]
    pub open spec fn right(self, g: OperatorGraph, l: LinksV) -> bool {
        let n = reference_node_id(self.node.0);
        &&& l.marks(
            n,
            if self.by_place {
                LeafDependence::ByPlace
            } else {
                LeafDependence::ByRequestLocal
            },
        )
        &&& !self.by_place ==> !l.marks(n, LeafDependence::ByPlace)
        &&& forall|st: StepStage| #[trigger]
            self.has(st) == (is_client_leaf(g, n) && g.stages[st.of(l)].contains(n))
    }
}

/// A leaf made from what the links and the graph say of it is right. `at`: which of the rule's
/// stages have the node.
proof fn lemma_leaf_right(x: RuleLeaf, g: OperatorGraph, l: LinksV, i: int, at: (bool, bool, bool))
    requires
        0 <= i < l.leaves.len() && l.leaves[i].0 == reference_node_id(x.node.0),
        x.by_place == l.marks(reference_node_id(x.node.0), LeafDependence::ByPlace),
        !x.by_place ==> l.leaves[i].1 is ByRequestLocal,
        at.0 == g.stages[l.input_stage].contains(reference_node_id(x.node.0)),
        at.1 == g.stages[l.first_stage].contains(reference_node_id(x.node.0)),
        at.2 == g.stages[l.stage].contains(reference_node_id(x.node.0)),
        x.input == (is_client_leaf(g, reference_node_id(x.node.0)) && at.0),
        x.first == (is_client_leaf(g, reference_node_id(x.node.0)) && at.1),
        x.later == (is_client_leaf(g, reference_node_id(x.node.0)) && at.2),
    ensures
        x.right(g, l),
{
    reveal(RuleLeaf::right);
    assert(l.leaves.contains(l.leaves[i]));
    assert(x.has(StepStage::Input) == x.input && x.has(StepStage::First) == x.first && x.has(
        StepStage::Later,
    ) == x.later);
}

/// **The rule's leaves, as verified startup found them** in the deployment's graph.
pub struct RuleLeaves {
    input: NodeIx,
    list: Vec<RuleLeaf>,
    #[allow(dead_code, reason = "read by the closed spec `graph`, which plain builds erase")]
    operator_graph: Ghost<OperatorGraph>,
}

impl RuleLeaves {
    /// The leaves.
    pub closed spec fn all(self) -> Seq<RuleLeaf> {
        self.list@
    }

    /// The node at which a step takes in a token.
    pub closed spec fn input(self) -> NodeIx {
        self.input
    }

    /// `input`, computed.
    pub fn input_node(&self) -> (n: NodeIx)
        ensures
            n == self.input(),
    {
        self.input
    }

    /// The leaf at node `n`, with its index in the list.
    pub(crate) fn find(&self, n: NodeIx) -> (r: Option<(Ghost<int>, &RuleLeaf)>)
        ensures
            r matches Some((j, x)) ==> 0 <= j@ < self.all().len() && *x == self.all()[j@]
                && x.node.0 == n.0,
    {
        let mut j: usize = 0;
        while j < self.list.len()
            invariant
                j <= self.list@.len(),
            decreases self.list@.len() - j,
        {
            if self.list[j].node.0 == n.0 {
                return Some((Ghost(j as int), &self.list[j]));
            }
            j += 1;
        }
        None
    }

    /// An upper bound on the values that a step may take in: one for each leaf, and its token.
    pub fn max_values_per_step(&self) -> (n: usize)
        ensures
            n >= self.all().len(),
    {
        self.list.len().saturating_add(1)
    }

    /// The graph in which the leaves were found.
    pub closed spec fn graph(self) -> OperatorGraph {
        self.operator_graph@
    }

    /// Each leaf is right, and every leaf that the links name is there. If there is one, a rule's
    /// step has one place: the edge between records, the edge inside a record and the input edge
    /// are the same.
    #[verifier::opaque]
    pub open spec fn wf(self, l: LinksV) -> bool {
        &&& forall|j: int|
            0 <= j < self.all().len() ==> (#[trigger] self.all()[j]).right(self.graph(), l)
        &&& self.all().len() == l.leaves.len() && reference_node_id(self.input().0) == l.input_node
        &&& forall|j: int|
            0 <= j < self.all().len() ==> reference_node_id((#[trigger] self.all()[j]).node.0)
                == l.leaves[j].0
        &&& self.all().len() > 0 ==> l.across == l.input_edge && l.within == l.input_edge
    }
}

/// Whether the links mark leaf `n` by place.
fn is_by_place(l: &Links, n: NodeIx) -> (r: bool)
    ensures
        r == l@.marks(reference_node_id(n.0), LeafDependence::ByPlace),
{
    let mut i: usize = 0;
    while i < l.leaves.len()
        invariant
            i <= l.leaves@.len(),
            forall|k: int|
                0 <= k < i ==> #[trigger] l@.leaves[k] != (
                    reference_node_id(n.0),
                    LeafDependence::ByPlace,
                ),
        decreases l.leaves@.len() - i,
    {
        if l.leaves[i].node.0 == n.0 && matches!(l.leaves[i].mark, LeafDependence::ByPlace) {
            assert(l@.leaves[i as int] == (reference_node_id(n.0), LeafDependence::ByPlace));
            return true;
        }
        assert(l@.leaves[i as int] == (
            reference_node_id(l.leaves@[i as int].node.0),
            l.leaves@[i as int].mark,
        ));
        i += 1;
    }
    false
}

/// **The leaves whose values, as the rule says, are the steps' places** (`StepRule::is_place`),
/// found once while a session opens. A leaf marked by place of which the rule does not say this is
/// left out, and no plan may state it of that leaf: a rule may give a place any value, and a
/// client's own positions are marked by request.
pub fn plain_places<O: OpList, R: StepRule<O>>(rule: &R, l: &Links) -> (r: Vec<NodeIx>)
    requires
        l@ == R::links(rule.words()),
    ensures
        forall|j: int|
            0 <= j < r@.len() ==> plain_place::<O, R>(
                *rule,
                reference_node_id((#[trigger] r@[j]).0),
            ),
{
    let mut r: Vec<NodeIx> = Vec::new();
    let mut i: usize = 0;
    while i < l.leaves.len()
        invariant
            l@ == R::links(rule.words()),
            forall|j: int|
                0 <= j < r@.len() ==> plain_place::<O, R>(
                    *rule,
                    reference_node_id((#[trigger] r@[j]).0),
                ),
        decreases l.leaves@.len() - i,
    {
        let n = l.leaves[i].node;
        if is_by_place(l, n) && rule.is_place(n) {
            assert(plain_place::<O, R>(*rule, reference_node_id(n.0))) by {
                reveal(plain_place);
            }
            r.push(n);
        }
        i += 1;
    }
    r
}

/// **Finds the rule's leaves in the graph**, once, when a session opens. `None`: the rule gives a
/// leaf a value but its edges are not one edge, so the place of a step is not one number, or a
/// stage or a mark is not one that the plan verifier accepts.
pub fn open_leaves(g: &GraphData, l: &Links) -> (r: Option<RuleLeaves>)
    ensures
        r matches Some(x) ==> x.graph() == g.den() && x.wf(l@),
{
    if !l.leaves.is_empty() && (l.across != l.input_edge || l.within != l.input_edge) {
        return None;
    }
    let n = g.stages.len() as u64;
    if l.input_stage >= n || l.first_stage >= n || l.stage >= n {
        return None;
    }
    let mut list: Vec<RuleLeaf> = Vec::new();
    let mut i: usize = 0;
    while i < l.leaves.len()
        invariant
            i <= l.leaves@.len(),
            list@.len() == i,
            n == g.stages@.len(),
            n <= usize::MAX,
            l.input_stage < n && l.first_stage < n && l.stage < n,
            forall|j: int| 0 <= j < i ==> (#[trigger] list@[j]).right(g.den(), l@),
            forall|j: int|
                0 <= j < i ==> reference_node_id((#[trigger] list@[j]).node.0) == l@.leaves[j].0,
        decreases l.leaves@.len() - i,
    {
        let node = l.leaves[i].node;
        let by_place = is_by_place(l, node);
        if !by_place && !matches!(l.leaves[i].mark, LeafDependence::ByRequestLocal) {
            return None;
        }
        let client = is_client_leaf_exec(g, node.0);
        let input = in_stage(g, l.input_stage as usize, node);
        let first = in_stage(g, l.first_stage as usize, node);
        let later = in_stage(g, l.stage as usize, node);
        let x = RuleLeaf {
            node,
            by_place,
            input: client && input,
            first: client && first,
            later: client && later,
        };
        proof {
            assert(l@.leaves[i as int] == (reference_node_id(node.0), l.leaves@[i as int].mark));
            lemma_leaf_right(x, g.den(), l@, i as int, (input, first, later));
        }
        list.push(x);
        i += 1;
    }
    let r = RuleLeaves { input: l.input_node, list, operator_graph: Ghost(g.den()) };
    proof {
        reveal(RuleLeaves::wf);
    }
    Some(r)
}

// ---------------------------------------------------------------- The list that the record check
// reads
/// Leaf `n` at step `first + k`.
// verus-lint: allow(no-new-open-spec): one value's id
pub open spec fn new_id(first: usize, k: int, n: NodeIx) -> ValueId {
    ValueId { step: StepId((first + k) as nat), node: reference_node_id(n.0) }
}

/// **The input tokens that the steps of one batched request take in**, one for each step, read
/// where they lie: `count` input tokens of `bytes`, each in the form `form`, from input token
/// `from` on. No step makes a tensor of its own.
#[derive(Clone, Copy)]
pub struct StepInputs<'a> {
    /// The form of an input token.
    pub form: &'a StepInputForm,
    /// The input tokens, one after another.
    pub bytes: &'a [u8],
    /// The index of the first one that the steps take in.
    pub from: usize,
    /// How many the steps take in.
    pub count: usize,
}

impl View for StepInputs<'_> {
    type V = Seq<TensorDataV>;

    // verus-lint: allow(no-new-open-spec): a view
    open spec fn view(&self) -> Seq<TensorDataV> {
        Seq::new(
            self.count as nat,
            |j: int|
                TensorDataV {
                    codec: self.form.codec,
                    shape: nats(self.form.shape@),
                    bytes: self.bytes@.subrange(
                        (self.from + j) * self.form.width,
                        (self.from + j) * self.form.width + self.form.width,
                    ),
                },
        )
    }
}

impl<'a> StepInputs<'a> {
    /// All of the input tokens are in `bytes`.
    // verus-lint: allow(no-new-open-spec): a bound on a length
    pub open spec fn tokens_in_bounds(self) -> bool {
        self.count > 0 ==> (self.from + self.count) * self.form.width <= self.bytes@.len()
    }

    /// The `j`-th of the input tokens.
    pub fn at(&self, j: usize) -> (t: TensorRef<'a>)
        requires
            self.tokens_in_bounds() && j < self.count,
        ensures
            t@ == self@[j as int],
    {
        let w = self.form.width;
        let ghost i = self.from + j;
        proof {
            let k = self.from + self.count;
            lemma_mul_inequality(i + 1, k as int, w as int);
            lemma_mul_is_distributive_add_other_way(w as int, i as int, 1);
            assert(vstd::slice::spec_slice_len(self.bytes) == self.bytes@.len());  // A machine word, so the numbers below fit in one too.
            assert(i * w + w <= self.bytes@.len());
            lemma_mul_is_commutative(i as int, w as int);
            if w > 0 {
                lemma_mul_inequality(1, w as int, i as int);
            } else {
                lemma_mul_basics(i as int);
            }
        }
        // If an input token has no bytes, all of them are empty, and any index will do.
        let a = if w == 0 {
            0
        } else {
            (self.from + j) * w
        };
        assert(a == i * w);
        TensorRef {
            codec: self.form.codec,
            shape: self.form.shape.as_slice(),
            bytes: slice_subrange(self.bytes, a, a + w),
        }
    }
}

/// The new steps of one batched request of a record.
pub struct BatchedRequestAddedSteps<'a> {
    /// The number of the first one; the others follow it.
    pub first: usize,
    /// How many there are.
    pub count: usize,
    /// The steps before the first one on the request's chain.
    pub chain_steps_before: u64,
    /// The stage of each but the last.
    pub inner: StepStage,
    /// The stage of the last.
    pub last: StepStage,
    /// The tokens that they take in at the input node, one for each step: tokens of the request's
    /// input, or fed ones. Empty: they take in none.
    pub step_inputs: StepInputs<'a>,
}

impl BatchedRequestAddedSteps<'_> {
    /// The stage of the `k`-th new step.
    // verus-lint: allow(no-new-open-spec): one case for the last step
    pub open spec fn stage(self, k: int) -> StepStage {
        if k + 1 == self.count {
            self.last
        } else {
            self.inner
        }
    }

    /// The `k`-th new step.
    // verus-lint: allow(no-new-open-spec): one step's number
    pub open spec fn step(self, k: int) -> StepId {
        StepId((self.first + k) as nat)
    }

    /// Leaf `n` at the `k`-th new step.
    // verus-lint: allow(no-new-open-spec): one value's id
    pub open spec fn at(self, k: int, n: NodeIx) -> ValueId {
        new_id(self.first, k, n)
    }

    /// The numbers fit, and either each step takes in a token or none does.
    // verus-lint: allow(no-new-open-spec): two sums and a length
    pub open spec fn fits(self) -> bool {
        &&& self.first + self.count <= usize::MAX && self.chain_steps_before + self.count
            <= u64::MAX
        &&& self.step_inputs@.len() == 0 || self.step_inputs@.len() == self.count
        &&& self.step_inputs.tokens_in_bounds()
    }
}

/// What a list is made for: the values of the run that includes the record, as the check reads them
/// (`leaf_env`).
pub ghost struct RunLeafValues {
    /// The codecs.
    pub cx: CodecEnv,
    /// The run's leaf values.
    pub env: Env,
}

/// **Every value of the list is the run's**: `want` has it, as the list says. `want` is `leaf_env`
/// of the run that includes the record.
#[verifier::opaque]
pub open spec fn values_given(vs: Seq<LeafValue>, want: Env) -> bool {
    forall|j: int|
        0 <= j < vs.len() ==> want.contains_key(value_id(#[trigger] vs[j])) && want[value_id(vs[j])]
            == Outcome::Ok(value_tensor(vs[j]))
}

/// The list has a value for `id`.
#[verifier::opaque]
pub open spec fn value_listed(vs: Seq<LeafValue>, id: ValueId) -> bool {
    exists|j: int| 0 <= j < vs.len() && value_id(#[trigger] vs[j]) == id
}

/// The run has the meaning of `t` at `id`.
// verus-lint: allow(no-new-open-spec): what a maker of the list asks of each value it adds
pub open spec fn run_has_value(want: RunLeafValues, id: ValueId, t: TensorDataV) -> bool {
    want.env.contains_key(id) && t.meaning(want.cx) is Some && want.env[id] == Outcome::Ok(
        t.meaning(want.cx)->0,
    )
}

/// **The list, read as the check's environment, agrees with the run**: the values with which the
/// check compares the block are the run's own.
pub proof fn lemma_values_given(vs: Seq<LeafValue>, want: Env)
    requires
        values_given(vs, want),
    ensures
        forall|id: ValueId| #[trigger]
            values_env(vs).contains_key(id) ==> want.contains_key(id) && want[id] == values_env(
                vs,
            )[id],
        forall|id: ValueId| #[trigger] value_listed(vs, id) ==> values_env(vs).contains_key(id),
{
    reveal(values_given);
    reveal(value_listed);
    assert forall|id: ValueId| #[trigger] values_env(vs).contains_key(id) implies want.contains_key(
        id,
    ) && want[id] == values_env(vs)[id] by {
        lemma_found(vs, id, 0);
        let i = find_value(vs, id, 0)->0;
        assert(value_id(vs[i]) == id);
    }
    assert forall|id: ValueId| #[trigger] value_listed(vs, id) implies values_env(vs).contains_key(
        id,
    ) by {
        let j = choose|j: int| 0 <= j < vs.len() && value_id(#[trigger] vs[j]) == id;
        lemma_finds(vs, id, 0, j);
    }
}

/// What a search finds has the id.
proof fn lemma_found(vs: Seq<LeafValue>, id: ValueId, i: int)
    requires
        0 <= i,
    ensures
        find_value(vs, id, i) matches Some(k) ==> 0 <= k < vs.len() && value_id(vs[k]) == id,
    decreases vs.len() - i,
{
    if i < vs.len() && value_id(vs[i]) != id {
        lemma_found(vs, id, i + 1);
    }
}

/// A search finds an id that the list has.
proof fn lemma_finds(vs: Seq<LeafValue>, id: ValueId, i: int, j: int)
    requires
        0 <= i <= j < vs.len(),
        value_id(vs[j]) == id,
    ensures
        find_value(vs, id, i) is Some,
    decreases vs.len() - i,
{
    if value_id(vs[i]) != id {
        lemma_finds(vs, id, i + 1, j);
    }
}

/// A longer list has what the shorter one had.
proof fn lemma_listed_more(a: Seq<LeafValue>, b: Seq<LeafValue>, id: ValueId)
    requires
        a.is_prefix_of(b),
        value_listed(a, id),
    ensures
        value_listed(b, id),
{
    reveal(value_listed);
    let j = choose|j: int| 0 <= j < a.len() && value_id(#[trigger] a[j]) == id;
    assert(b.subrange(0, a.len() as int)[j] == b[j]);
    assert(value_id(b[j]) == id);
}

/// The elements of an integer tensor as the list holds them: a single number in place, any other
/// count as a list. `None`: it is no integer tensor, or a number does not fit `i64`.
fn elements(t: TensorRef<'_>, cx: Ghost<CodecEnv>) -> (r: Option<Elems>)
    ensures
        r matches Some(v) ==> t@.meaning(cx@) == Some(v@.map_values(|x: i64| x as real)),
{
    let x = t;
    let words = x.words()?;
    let n = words.len();
    if n == 1 {
        let w = words.word(0)?;
        if w < i64::MIN as i128 || w > i64::MAX as i128 {
            return None;
        }
        let one = Elems::one(w as i64);
        proof {
            assert(t@.meaning(cx@)->0 =~= one@.map_values(|x: i64| x as real));
        }
        return Some(one);
    }
    let mut out: Vec<i64> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            x@ == t@,
            words@ == x@.words(),
            n == x@.count(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] out@[j] == x@.words()[j],
        decreases n - i,
    {
        let w = words.word(i)?;
        if w < i64::MIN as i128 || w > i64::MAX as i128 {
            return None;
        }
        out.push(w as i64);
        i += 1;
    }
    proof {
        assert(t@.meaning(cx@)->0 =~= out@.map_values(|x: i64| x as real));
    }
    Some(Elems::List(out))
}

/// A list is a prefix of itself.
proof fn lemma_prefix_self(a: Seq<LeafValue>)
    ensures
        a.is_prefix_of(a),
{
    assert(a =~= a.subrange(0, a.len() as int));
}

/// Adding a value that the run has keeps `values_given`.
proof fn lemma_value_pushed(vs: Seq<LeafValue>, v: LeafValue, want: Env)
    requires
        values_given(vs, want),
        want.contains_key(value_id(v)) && want[value_id(v)] == Outcome::Ok(value_tensor(v)),
    ensures
        values_given(vs.push(v), want),
        vs.is_prefix_of(vs.push(v)),
        value_listed(vs.push(v), value_id(v)),
{
    reveal(values_given);
    reveal(value_listed);
    let now = vs.push(v);
    assert(vs =~= now.subrange(0, vs.len() as int));
    assert(value_id(now[vs.len() as int]) == value_id(v));
    assert forall|j: int| 0 <= j < now.len() implies want.contains_key(value_id(#[trigger] now[j]))
        && want[value_id(now[j])] == Outcome::Ok(value_tensor(now[j])) by {
        if j < vs.len() {
            assert(now[j] == vs[j]);
        }
    }
}

/// Adds the value `t` of leaf `node` at step `step`. `false`: one of its numbers does not fit the
/// list, and nothing is added.
fn push_value(
    out: &mut Vec<LeafValue>,
    step: usize,
    node: NodeIx,
    t: TensorRef<'_>,
    want: Ghost<RunLeafValues>,
) -> (ok: bool)
    requires
        rises_to(old(out)@, step + 1),
        values_given(old(out)@, want@.env),
        run_has_value(want@, new_id(step, 0, node), t@),
    ensures
        rises_to(final(out)@, step + 1),
        values_given(final(out)@, want@.env),
        old(out)@.is_prefix_of(final(out)@),
        ok ==> value_listed(final(out)@, new_id(step, 0, node)),
{
    let Some(elems) = elements(t, Ghost(want@.cx)) else {
        proof {
            lemma_prefix_self(out@);
        }
        return false;
    };
    push_elems(out, step, node, elems, want, Ghost(t@));
    true
}

/// Adds the value of leaf `node` at step `step`, whose elements are `elems`. `t`: the tensor that
/// the run has there.
fn push_elems(
    out: &mut Vec<LeafValue>,
    step: usize,
    node: NodeIx,
    elems: Elems,
    want: Ghost<RunLeafValues>,
    t: Ghost<TensorDataV>,
)
    requires
        rises_to(old(out)@, step + 1),
        values_given(old(out)@, want@.env),
        run_has_value(want@, new_id(step, 0, node), t@),
        t@.meaning(want@.cx) == Some(elems@.map_values(|x: i64| x as real)),
    ensures
        rises_to(final(out)@, step + 1),
        values_given(final(out)@, want@.env),
        old(out)@.is_prefix_of(final(out)@),
        value_listed(final(out)@, new_id(step, 0, node)),
{
    let v = LeafValue { step, node: NodeIdData { base: node, sub: 0 }, elems };
    proof {
        lemma_value_pushed(out@, v, want@.env);
        lemma_rises_pushed(out@, v, step as int);
        assert(value_id(v) == new_id(step, 0, node));
    }
    out.push(v);
}

/// The rule's value of leaf `x`, for a request that asked for `asked`, at a step with `at` steps
/// before it.
// verus-lint: allow(no-new-open-spec): one case for each mark, as leaf_value
pub open spec fn rule_value<O: OpList, R: StepRule<O>>(
    rule: R,
    asked: (ReqInput, u64),
    at: Depth,
    x: RuleLeaf,
) -> TensorDataV {
    if x.by_place {
        rule.place_leaf(at, reference_node_id(x.node.0))
    } else {
        rule.request_leaf(asked.0, asked.1, at, reference_node_id(x.node.0))
    }
}

/// **`push_leaves` may give batched request `request` its values**: at each of its steps, `want`
/// holds the input token that the step takes in, if it takes in one, and the rule's value at each
/// other leaf that the step has, for the step's own place `at(k)`. On the input edge that place is
/// the step's number on its chain.
#[verifier::opaque]
pub open spec fn batched_request_due<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    asked: (ReqInput, u64),
    request: BatchedRequestAddedSteps,
    want: RunLeafValues,
    at: spec_fn(int) -> Depth,
) -> bool {
    &&& forall|k: int|
        0 <= k < request.count ==> #[trigger] at(k)(R::links(rule.words()).input_edge)
            == request.chain_steps_before + k
    &&& forall|k: int|
        0 <= k < request.step_inputs@.len() ==> run_has_value(
            want,
            request.at(k, open.input()),
            #[trigger] request.step_inputs@[k],
        )
    &&& forall|k: int, j: int|
        0 <= k < request.count && 0 <= j < open.all().len() && (#[trigger] open.all()[j]).has(
            #[trigger] request.stage(k),
        ) ==> run_has_value(
            want,
            request.at(k, open.all()[j].node),
            rule_value::<O, R>(rule, asked, at(k), open.all()[j]),
        )
}

/// The list has what the `k`-th step of `request` takes in, and each of the first `n` other leaves
/// that the step has.
#[verifier::opaque]
pub open spec fn step_listed(
    vs: Seq<LeafValue>,
    open: RuleLeaves,
    request: BatchedRequestAddedSteps,
    k: int,
    n: int,
) -> bool {
    &&& request.step_inputs@.len() > 0 ==> value_listed(vs, request.at(k, open.input()))
    &&& forall|j: int|
        0 <= j < n && (#[trigger] open.all()[j]).has(request.stage(k)) ==> value_listed(
            vs,
            request.at(k, open.all()[j].node),
        )
}

/// `step_listed` still holds of a longer list.
proof fn lemma_step_listed_more(
    a: Seq<LeafValue>,
    b: Seq<LeafValue>,
    open: RuleLeaves,
    request: BatchedRequestAddedSteps,
    k: int,
    n: int,
)
    requires
        a.is_prefix_of(b),
        step_listed(a, open, request, k, n),
    ensures
        step_listed(b, open, request, k, n),
{
    reveal(step_listed);
    if request.step_inputs@.len() > 0 {
        lemma_listed_more(a, b, request.at(k, open.input()));
    }
    assert forall|j: int|
        0 <= j < n && (#[trigger] open.all()[j]).has(request.stage(k)) implies value_listed(
        b,
        request.at(k, open.all()[j].node),
    ) by {
        lemma_listed_more(a, b, request.at(k, open.all()[j].node));
    }
}

/// Every leaf of the first `n` steps of `request` is in the list.
#[verifier::opaque]
pub open spec fn leaves_listed(
    vs: Seq<LeafValue>,
    open: RuleLeaves,
    request: BatchedRequestAddedSteps,
    n: int,
) -> bool {
    forall|k: int|
        0 <= k < n ==> #[trigger] step_listed(vs, open, request, k, open.all().len() as int)
}

/// One more step's leaves are in the list.
proof fn lemma_row_more(
    a: Seq<LeafValue>,
    b: Seq<LeafValue>,
    open: RuleLeaves,
    request: BatchedRequestAddedSteps,
    n: int,
)
    requires
        a.is_prefix_of(b),
        leaves_listed(a, open, request, n),
        step_listed(b, open, request, n, open.all().len() as int),
    ensures
        leaves_listed(b, open, request, n + 1),
{
    reveal(leaves_listed);
    assert forall|i: int| 0 <= i < n + 1 implies #[trigger] step_listed(
        b,
        open,
        request,
        i,
        open.all().len() as int,
    ) by {
        if i < n {
            lemma_step_listed_more(a, b, open, request, i, open.all().len() as int);
        }
    }
}

/// One more leaf of a step is in the list, or the step does not have it.
proof fn lemma_step_more(
    a: Seq<LeafValue>,
    b: Seq<LeafValue>,
    open: RuleLeaves,
    request: BatchedRequestAddedSteps,
    k: int,
    n: int,
)
    requires
        a.is_prefix_of(b),
        step_listed(a, open, request, k, n),
        0 <= n < open.all().len(),
        open.all()[n].has(request.stage(k)) ==> value_listed(b, request.at(k, open.all()[n].node)),
    ensures
        step_listed(b, open, request, k, n + 1),
{
    lemma_step_listed_more(a, b, open, request, k, n);
    reveal(step_listed);
}

/// The rule may be asked for leaf `j` at the `k`-th step of the batched request, given that `on`
/// steps come before it, and what it gives is what the run has.
proof fn lemma_may_ask<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    asked: (ReqInput, u64),
    request: BatchedRequestAddedSteps,
    w: (RunLeafValues, spec_fn(int) -> Depth),
    on: Depths,
    kj: (int, int),
)
    requires
        open.wf(R::links(rule.words())),
        batched_request_due::<O, R>(rule, open, asked, request, w.0, w.1),
        0 <= kj.0 < request.count && 0 <= kj.1 < open.all().len(),
        open.all()[kj.1].has(request.stage(kj.0)),
        on.across == request.chain_steps_before + kj.0 && on.within == request.chain_steps_before
            + kj.0 && on.input == request.chain_steps_before + kj.0,
    ensures
        on.agree((w.1)(kj.0), R::links(rule.words())),
        R::links(rule.words()).marks(
            reference_node_id(open.all()[kj.1].node.0),
            if open.all()[kj.1].by_place {
                LeafDependence::ByPlace
            } else {
                LeafDependence::ByRequestLocal
            },
        ),
        run_has_value(
            w.0,
            request.at(kj.0, open.all()[kj.1].node),
            rule_value::<O, R>(rule, asked, (w.1)(kj.0), open.all()[kj.1]),
        ),
{
    reveal(RuleLeaves::wf);
    reveal(RuleLeaf::right);
    reveal(batched_request_due);
    assert(open.all()[kj.1].right(open.graph(), R::links(rule.words())));
    assert((w.1)(kj.0)(R::links(rule.words()).input_edge) == request.chain_steps_before + kj.0);
}

/// How many steps come before the `k`-th new step of the batched request, as the rule is told.
fn place_of(request: &BatchedRequestAddedSteps, k: usize) -> (on: Depths)
    requires
        request.fits(),
        k < request.count,
    ensures
        on.across == request.chain_steps_before + k && on.within == request.chain_steps_before + k
            && on.input == request.chain_steps_before + k,
{
    let i = request.chain_steps_before + k as u64;
    Depths { across: i, within: i, input: i }
}

/// **Along the list the step numbers never decrease** (`steps_rise`, on which the lookup of the
/// record check rests), and the list names no step from `n` on. So the values of the next batched
/// request may follow, since its steps are later ones.
#[verifier::opaque]
pub open spec fn rises_to(vs: Seq<LeafValue>, n: int) -> bool {
    let below = forall|i: int| 0 <= i < vs.len() ==> (#[trigger] vs[i]).step < n;
    steps_rise(vs) && below
}

/// `rises_to` holds of an empty list, and a list that rises to `n` rises to any later step.
pub proof fn lemma_rises_more(vs: Seq<LeafValue>, n: int, m: int)
    requires
        rises_to(vs, n) || vs.len() == 0,
        n <= m,
    ensures
        rises_to(vs, m),
        steps_rise(vs),
{
    reveal(rises_to);
    reveal(steps_rise);
}

/// Adding one more value of the last step keeps `rises_to`.
proof fn lemma_rises_pushed(vs: Seq<LeafValue>, v: LeafValue, n: int)
    requires
        rises_to(vs, n + 1),
        v.step == n,
    ensures
        rises_to(vs.push(v), n + 1),
{
    reveal(rises_to);
    reveal(steps_rise);
    let b = vs.push(v);
    assert forall|i: int, j: int| 0 <= i <= j < b.len() implies (#[trigger] b[i]).step <= (
    #[trigger] b[j]).step by {
        if j < vs.len() {
            assert(b[i] == vs[i] && b[j] == vs[j]);
        } else if i < vs.len() {
            assert(b[i] == vs[i]);
        }
    }
}

/// **Adds the values of a batched request**, step by step: the token that the step takes in, then
/// its other leaves, each made by the rule at the step's own place, from what the request asked
/// for. The step numbers never decrease along the list. `false`: a number does not fit the list.
pub fn push_leaves<O: OpList, R: StepRule<O>>(
    out: &mut Vec<LeafValue>,
    rule: &R,
    open: &RuleLeaves,
    asked: (&Request, u64),
    request: &BatchedRequestAddedSteps,
    want: Ghost<RunLeafValues>,
    at: Ghost<spec_fn(int) -> Depth>,
) -> (ok: bool)
    requires
        rises_to(old(out)@, request.first as int),
        values_given(old(out)@, want@.env),
        open.wf(R::links(rule.words())),
        rule.admits_ok(asked.0.den()),
        request.fits(),
        batched_request_due::<O, R>(*rule, *open, (asked.0.den(), asked.1), *request, want@, at@),
    ensures
        rises_to(final(out)@, request.first + request.count),
        values_given(final(out)@, want@.env),
        old(out)@.is_prefix_of(final(out)@),
        ok ==> leaves_listed(final(out)@, *open, *request, request.count as int),
{
    let ghost start = out@;
    let mut k: usize = 0;
    proof {
        lemma_prefix_self(start);
        reveal(leaves_listed);
    }
    while k < request.count
        invariant
            k <= request.count,
            start == old(out)@,
            start.is_prefix_of(out@),
            rises_to(out@, request.first + k),
            values_given(out@, want@.env),
            open.wf(R::links(rule.words())),
            rule.admits_ok(asked.0.den()),
            request.fits(),
            batched_request_due::<O, R>(
                *rule,
                *open,
                (asked.0.den(), asked.1),
                *request,
                want@,
                at@,
            ),
            leaves_listed(out@, *open, *request, k as int),
        decreases request.count - k,
    {
        let ghost before = out@;
        let ok = push_step::<O, R>(out, rule, open, asked, request, k, Ghost((want@, at@)));
        proof {
            lemma_prefix_trans(start, before, out@);
        }
        if !ok {
            proof {
                lemma_rises_more(out@, request.first + k + 1, request.first + request.count);
            }
            return false;
        }
        proof {
            lemma_row_more(before, out@, *open, *request, k as int);
        }
        k += 1;
    }
    true
}

/// Adds the values of the batched request's `k`-th step.
fn push_step<O: OpList, R: StepRule<O>>(
    out: &mut Vec<LeafValue>,
    rule: &R,
    open: &RuleLeaves,
    asked: (&Request, u64),
    request: &BatchedRequestAddedSteps,
    k: usize,
    w: Ghost<(RunLeafValues, spec_fn(int) -> Depth)>,
) -> (ok: bool)
    requires
        rises_to(old(out)@, request.first + k),
        values_given(old(out)@, w@.0.env),
        open.wf(R::links(rule.words())),
        rule.admits_ok(asked.0.den()),
        request.fits(),
        k < request.count,
        batched_request_due::<O, R>(*rule, *open, (asked.0.den(), asked.1), *request, w@.0, w@.1),
    ensures
        rises_to(final(out)@, request.first + k + 1),
        values_given(final(out)@, w@.0.env),
        old(out)@.is_prefix_of(final(out)@),
        ok ==> step_listed(final(out)@, *open, *request, k as int, open.all().len() as int),
{
    let on = place_of(request, k);
    proof {
        lemma_rises_more(out@, request.first + k, request.first + k + 1);
    }
    let st = if k + 1 == request.count {
        request.last
    } else {
        request.inner
    };
    let ghost start = out@;
    proof {
        lemma_prefix_self(start);
    }
    if request.step_inputs.count > 0 {
        proof {
            reveal(batched_request_due);
            assert(new_id((request.first + k) as usize, 0, open.input()) == request.at(
                k as int,
                open.input(),
            ));
        }
        if !push_value(out, request.first + k, open.input, request.step_inputs.at(k), Ghost(w@.0)) {
            return false;
        }
    }
    let mut j: usize = 0;
    proof {
        reveal(step_listed);
    }
    while j < open.list.len()
        invariant
            j <= open.list@.len(),
            open.list@ == open.all(),
            k < request.count,
            st == request.stage(k as int),
            on.across == request.chain_steps_before + k && on.within == request.chain_steps_before
                + k && on.input == request.chain_steps_before + k,
            start == old(out)@,
            start.is_prefix_of(out@),
            rises_to(out@, request.first + k + 1),
            values_given(out@, w@.0.env),
            open.wf(R::links(rule.words())),
            rule.admits_ok(asked.0.den()),
            request.fits(),
            batched_request_due::<O, R>(
                *rule,
                *open,
                (asked.0.den(), asked.1),
                *request,
                w@.0,
                w@.1,
            ),
            step_listed(out@, *open, *request, k as int, j as int),
        decreases open.list@.len() - j,
    {
        let x = &open.list[j];
        let ghost now = out@;
        let ghost at = (w@.1)(k as int);
        let mut ok = true;
        proof {
            lemma_prefix_self(now);
        }
        if x.check_given_at_stage(st) {
            proof {
                lemma_may_ask::<O, R>(
                    *rule,
                    *open,
                    (asked.0.den(), asked.1),
                    *request,
                    w@,
                    on,
                    (k as int, j as int),
                );
                assert(new_id((request.first + k) as usize, 0, x.node) == request.at(
                    k as int,
                    x.node,
                ));
            }
            let t = if x.by_place {
                rule.place_leaf_exec(&on, Ghost(at), x.node)
            } else {
                rule.request_leaf_exec(asked.0, asked.1, &on, Ghost(at), x.node)
            };
            ok = push_value(out, request.first + k, x.node, t.as_ref(), Ghost(w@.0));
        }
        proof {
            lemma_prefix_trans(start, now, out@);
        }
        if !ok {
            return false;
        }
        proof {
            lemma_step_more(now, out@, *open, *request, k as int, j as int);
        }
        j += 1;
    }
    true
}

/// A prefix of a prefix is a prefix.
proof fn lemma_prefix_trans(a: Seq<LeafValue>, b: Seq<LeafValue>, c: Seq<LeafValue>)
    requires
        a.is_prefix_of(b),
        b.is_prefix_of(c),
    ensures
        a.is_prefix_of(c),
{
    assert(a =~= c.subrange(0, a.len() as int)) by {
        assert forall|i: int| 0 <= i < a.len() implies a[i] == c[i] by {
            assert(b.subrange(0, a.len() as int)[i] == b[i]);
            assert(c.subrange(0, b.len() as int)[i] == c[i]);
        }
    }
}

// ---------------------------------------------------------------- The run gives what the makers
// ask
/// The new steps of a batched request are steps of the run `w`, of the stages the batched request
/// says.
#[verifier::opaque]
pub open spec fn batched_request_staged(
    w: Served,
    l: LinksV,
    request: BatchedRequestAddedSteps,
) -> bool {
    forall|k: int|
        0 <= k < request.count ==> {
            let s = #[trigger] request.step(k);
            s.0 < w.r.step_graph.steps.len() && w.r.step_graph.steps[s.0 as int].stage
                == request.stage(k).of(l)
        }
}

/// `batched_request_staged` holds, by the session's tables. The new steps belong to the request
/// that asked for `asked`. On the input edge, `context` steps come before the first one. Each takes
/// in the input token that its line has, if the batched request says that its steps take in any.
#[verifier::opaque]
pub open spec fn batched_request_in_run(
    w: Served,
    l: LinksV,
    t: LineageLog,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
) -> bool {
    &&& batched_request_staged(w, l, request)
    &&& forall|k: int|
        0 <= k < request.count ==> {
            let s = #[trigger] request.step(k);
            &&& asker(t, s).input == asked.0 && asker(t, s).resolved_seed == asked.1
            &&& steps_before(optimized_graph(w.d), w.r.step_graph, s, l.input_edge)
                == request.chain_steps_before + k
            &&& request.step_inputs@.len() > 0 ==> line(t.steps, s).token is Some
                && held_step_input(value_links(l), line(t.steps, s)) == request.step_inputs@[k]
                && instantiated(optimized_graph(w.d), w.r.step_graph, input_value(l, s))
        }
}

/// The place of each new step of `request`.
// verus-lint: allow(no-new-open-spec): the depths push_leaves is told of
pub open spec fn batched_request_places(w: Served, request: BatchedRequestAddedSteps) -> spec_fn(
    int,
) -> Depth {
    |k: int| steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, request.step(k))
}

} // verus!
