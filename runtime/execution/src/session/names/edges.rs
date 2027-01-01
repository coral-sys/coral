//! **An operand that reads an earlier step reads it over the edge that its port's key stands for**
//! (`unit_reads`). A port's key says which earlier steps its members are: the load step, the
//! request's chain, the step before, the input before the record, or the step whose output the
//! batch token reads on the GPU. The graph says it too, by the edge and the window of the input.
//! The plan verifier's `key_forms_ok` ties the two for the edges in `KeyParts`, which it reads from
//! the plans. This file ties those edges to the decode rule's own (`Links`), once when a session
//! opens ([`check_edges`]).
//!
//! The comparison is made at each port with such a key, not on `KeyParts` alone: an edge that no
//! key uses is 0 there, and 0 may be another edge of the rule. The ports of the load plan are not
//! compared. The plan computes only nodes of the load stage (`weights_loaded`), so none of its
//! operands reads an earlier step, and there the item's own step and the load step have the same
//! key.
#[cfg(verus_keep_ghost)]
use super::plan_takes::{items_fit, of_value, plan_takes, ports_fit, unit_takes};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::naming_kind;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    edge, schema_links, keys::value_links, input_edge, lemma_step_graph_links, lemma_input_edge,
    links_of, StepSchema,
};
use coral_plan_ir::data::{AffineData, BindingData, DeploymentData, PlanData, VarData};
use coral_plan_units::key_forms::{check_is_constant, value_kind, check_is_variable, KeyParts};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::value_group;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::lemma_range_count;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{links_ok, load_input_ok, weights_loaded};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::extends;
#[cfg(verus_keep_ghost)]
use coral_plan_units::{
    bind_graph::{body_ok, graph_ok, operand_ok},
    key_forms::{
        is_const, is_var, item_key_ok, port_key_ok, read_with, batch_token_key, starts_from,
        unit_in_stage, unit_keys_ok, names_step_as, Use,
    },
    key_plans::{key_forms_ok, plan_in_stage, plan_keys_ok, KeyForms},
};
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, optimized_graph, plan_unit, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{Binding, KernelContract, Operand};
use coral_spec::model::graph::EdgeId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{looks_back, GraphNode, GraphNodeId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Affine, DimId, Var};
use vstd::prelude::*;

mod value_edge;
#[cfg(verus_keep_ghost)]
use value_edge::lemma_value_group;

verus! {

// ---------------------------------------------------------------- Statements
/// The edges that a port's key can stand for. The names proof takes them from the session's step
/// schema, and verified startup from the rule's links.
pub ghost struct KeyEdges {
    /// To the load step.
    pub load: EdgeId,
    /// From an input step to the one before, and from the step after the input to its last one.
    pub input: EdgeId,
    /// From a step to the one from which it continues: in a record of one step, the step before the
    /// record.
    pub back: EdgeId,
    /// From a step that takes its token on the GPU to the step that gave it as output. `None`: the
    /// rule has no such edge.
    pub feed: Option<EdgeId>,
    /// From a batch token to the step that computed the value which it reads, by kind.
    pub values: Seq<EdgeId>,
}

/// The rule's feed edge, if it has one.
// verus-lint: allow(no-new-open-spec): one field of an option
pub open spec fn rule_feed_edge(l: LinksV) -> Option<EdgeId> {
    match l.feed {
        Some(f) => Some(f.edge),
        None => None,
    }
}

/// The edges of the rule's links.
// verus-lint: allow(no-new-open-spec): four fields, which the names proof compares with the session graph's
pub open spec fn key_edges(l: LinksV) -> KeyEdges {
    KeyEdges {
        load: l.load_edge,
        input: l.input_edge,
        back: l.across,
        feed: rule_feed_edge(l),
        values: Seq::new(l.aux_input_kinds.len(), |k: int| l.aux_input_kinds[k].edge),
    }
}

/// The edges of the session's step schema `g`. The input edge means nothing if `g` has none, which
/// [`lemma_session_edges`] rules out.
// verus-lint: allow(no-new-open-spec): four fields, which the names proof reads lineage's edges with
pub open spec fn session_edges(g: StepSchema) -> KeyEdges {
    KeyEdges {
        load: EdgeId(g.load_edge as nat),
        input: input_edge(g)->Some_0,
        back: edge(g, g.rule.across as int),
        feed: match g.rule.feed {
            Some(f) => Some(edge(g, f.at as int)),
            None => None,
        },
        values: Seq::new(g.values@.len(), |k: int| g.links()[k].edge),
    }
}

/// The kind of value that the group `g` stands for.
// verus-lint: allow(no-new-open-spec): one subtraction, which `value_group` undoes
pub open spec fn kind_in(g: Affine) -> int {
    value_group(0) - g.linear.constant
}

/// The edge on which a port with a key of group `g` reads steps before its item's, in a record of
/// kind `kind`. `None`: such a record has no such port.
#[verifier::opaque]
pub open spec fn earlier_step_edge(e: KeyEdges, kind: InvocationKind, g: Affine) -> Option<EdgeId> {
    match kind {
        InvocationKind::Load
        | InvocationKind::Update
        | InvocationKind::Proposes
        | InvocationKind::Copies => None,
        // It reads the weights, and no other earlier step.
        InvocationKind::TakesValue => if is_const(g, -1) {
            Some(e.load)
        } else {
            None
        },
        _ => if is_const(g, -1) {
            Some(e.load)
        } else if is_const(g, -3) {
            Some(e.back)
        } else if kind is Tokens {
            if is_var(g, Var::Dim(DimId(3))) {
                Some(e.input)
            } else if is_const(g, -4) {
                e.feed
            } else if is_const(g, g.linear.constant) && 0 <= kind_in(g) < e.values.len() {
                Some(e.values[kind_in(g)])
            } else {
                None
            }
        } else if is_const(g, 0) {
            Some(e.input)
        } else {
            None
        },
    }
}

/// **Each operand that the graph reads at earlier steps is read over the edge that its port's key
/// stands for**, in a record of kind `kind`. In a record of tokens, every port with the key of a
/// kept value, whether or not an operand reads it, is of a kind that the rule has. `ns` are the
/// nodes of the optimized graph.
#[verifier::opaque]
pub open spec fn unit_reads(
    ns: IMap<GraphNodeId, GraphNode>,
    e: KeyEdges,
    k: KernelContract,
    b: Binding,
    kind: InvocationKind,
) -> bool {
    &&& kind is Tokens ==> forall|p: int|
        0 <= p < b.inputs.len() && of_value((#[trigger] b.inputs[p]).group) ==> 0 <= kind_in(
            b.inputs[p].group,
        ) < e.values.len()
    &&& forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> match k.body[bi].args[a] {
            Operand::Input(p) => {
                let gi = ns[b.body_nodes[bi]].inputs[a];
                looks_back(gi) ==> earlier_step_edge(e, kind, b.inputs[p as int].group) == Some(
                    gi.window.edge,
                )
            },
            Operand::Body(_) => true,
            // It starts from port `init`. Where it continues from the item before, it still reads
            // the step before.
            Operand::Carry { init, .. } => {
                let gi = ns[b.body_nodes[bi]].inputs[a];
                looks_back(gi) ==> earlier_step_edge(e, kind, b.inputs[init as int].group) == Some(
                    gi.window.edge,
                )
            },
            // It starts from port `init`, and what it takes from the unit's own items after the
            // port's members it reads over the same edge.
            Operand::Extended { init, .. } => {
                let gi = ns[b.body_nodes[bi]].inputs[a];
                looks_back(gi) ==> earlier_step_edge(e, kind, b.inputs[init as int].group) == Some(
                    gi.window.edge,
                )
            },
        }
}

/// If a key of group `g` stands for an edge of `n`, that edge is the rule's.
#[verifier::opaque]
pub open spec fn group_edge_ok(n: KeyParts, l: LinksV, g: Affine) -> bool {
    &&& is_const(g, -1) ==> EdgeId(n.load as nat) == l.load_edge
    &&& is_var(g, Var::Dim(DimId(3))) ==> EdgeId(n.chain as nat) == l.input_edge
    &&& is_const(g, -3) ==> EdgeId(n.back.edge as nat) == l.across
    &&& is_const(g, 0) ==> EdgeId(n.past.edge as nat) == l.input_edge
    &&& is_const(g, -4) ==> feed_edge_ok(n, l)
    &&& is_const(g, g.linear.constant) && kind_in(g) >= 0 ==> kind_in(g) < l.aux_input_kinds.len()
        && EdgeId((n.value + kind_in(g)) as nat) == l.aux_input_kinds[kind_in(g)].edge
}

/// The edge that the ports of kept outputs read over is the rule's feed edge, so the rule has one.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn feed_edge_ok(n: KeyParts, l: LinksV) -> bool {
    l.feed matches Some(f) && EdgeId(n.feed as nat) == f.edge
}

/// `group_edge_ok` for every port of a unit that computes, and for each port with the key of a kept
/// value. Any other port of a unit without a body reads over no edge, since the unit has no
/// operand.
#[verifier::opaque]
pub open spec fn ports_on_edges(n: KeyParts, l: LinksV, k: KernelContract, b: Binding) -> bool {
    forall|p: int|
        0 <= p < b.inputs.len() && (k.body.len() > 0 || of_value(b.inputs[p].group))
            ==> group_edge_ok(n, l, (#[trigger] b.inputs[p]).group)
}

/// `ports_on_edges` for every unit of plan `q`.
#[verifier::opaque]
pub open spec fn plan_on_edges(d: Deployment, n: KeyParts, l: LinksV, q: nat) -> bool {
    forall|u: int|
        0 <= u < d.plans[q as int].units.len() ==> ports_on_edges(
            n,
            l,
            contract_of(d, q, u),
            (#[trigger] plan_unit(d, q, u)).binding,
        )
}

/// **The keys of every plan but the load plan stand for the rule's edges.** `n` is what the keys
/// count with (`key_forms_ok`).
#[verifier::opaque]
pub open spec fn edges_fit(d: Deployment, n: KeyParts, l: LinksV, load: int) -> bool {
    forall|q: nat| q < d.plans.len() && q != load ==> #[trigger] plan_on_edges(d, n, l, q)
}

// ---------------------------------------------------------------- What the check gives
/// For an operand at port `p`, or one that starts from it (`Operand::Carry`, `Operand::Extended`),
/// the edge that the form of the port's key gives. The unit fits a record of kind `kind`, which is
/// not the load plan's.
proof fn lemma_port_reads(
    ns: IMap<GraphNodeId, GraphNode>,
    n: KeyParts,
    l: LinksV,
    u: (KernelContract, Binding),
    kind: InvocationKind,
    at: (int, int, int),
)
    requires
        ({
            let (k, b) = u;
            let (bi, a, p) = at;
            &&& item_key_ok(n, k, b) && port_key_ok(ns, n, k, b, p)
            &&& items_fit_any(n, k, b, kind) && ports_fit(b, kind) && ports_on_edges(n, l, k, b)
            &&& 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() && 0 <= p < b.inputs.len()
            &&& k.body[bi].args[a] == Operand::Input(p as nat) || starts_from(k.body[bi].args[a], p)
                || extends(k.body[bi].args[a], p)
        }),
        !(kind is Load),
        looks_back(ns[u.1.body_nodes[at.0]].inputs[at.1]),
    ensures
        earlier_step_edge(key_edges(l), kind, u.1.inputs[at.2].group) == Some(
            ns[u.1.body_nodes[at.0]].inputs[at.1].window.edge,
        ),
{
    let (k, b) = u;
    let (bi, a, p) = at;
    reveal(item_key_ok);
    reveal(port_key_ok);
    reveal(read_with);
    reveal(ports_fit);
    reveal(ports_on_edges);
    reveal(group_edge_ok);
    reveal(earlier_step_edge);
    let g = b.inputs[p].group;
    assert(group_edge_ok(n, l, g));
    assert(k.body[bi].args[a] == Operand::Input(p as nat) || starts_from(k.body[bi].args[a], p)
        || extends(k.body[bi].args[a], p));
}

/// What `items_fit` says of the item's group, without the plan's frame.
spec fn items_fit_any(n: KeyParts, k: KernelContract, b: Binding, kind: InvocationKind) -> bool {
    match kind {
        InvocationKind::Load => is_const(b.item_group, -1),
        InvocationKind::Update | InvocationKind::Proposes | InvocationKind::Copies => false,
        InvocationKind::Tokens | InvocationKind::TakesValue => is_const(b.item_group, -2)
            || k.body.len() == 0,
        InvocationKind::TakesInput => is_const(b.item_group, 0) || k.body.len() == 0,
        InvocationKind::RunsStep => is_const(b.item_group, 0) || batch_token_key(
            b.item_group,
            b.item_index,
        ) || k.body.len() == 0,
    }
}

/// `unit_reads` of a unit that is not the load plan's.
proof fn lemma_unit_reads_rows(
    d: Deployment,
    n: KeyParts,
    l: LinksV,
    at: (nat, int),
    kind: InvocationKind,
)
    requires
        ({
            let (k, b) = (contract_of(d, at.0, at.1), plan_unit(d, at.0, at.1).binding);
            &&& unit_keys_ok(optimized_graph(d).nodes, n, k, b) && graph_ok(
                optimized_graph(d).nodes,
                optimized_graph(d).kinds,
                k,
                b,
            )
            &&& unit_takes(d.plans[at.0 as int].frame, n, k, b, kind) && ports_on_edges(n, l, k, b)
        }),
        !(kind is Load),
    ensures
        unit_reads(
            optimized_graph(d).nodes,
            key_edges(l),
            contract_of(d, at.0, at.1),
            plan_unit(d, at.0, at.1).binding,
            kind,
        ),
{
    reveal(coral_spec::execution::kernel_contract::operand_follows);
    let (k, b, ns) = (
        contract_of(d, at.0, at.1),
        plan_unit(d, at.0, at.1).binding,
        optimized_graph(d).nodes,
    );
    reveal(unit_reads);
    reveal(unit_keys_ok);
    assert forall|p: int|
        0 <= p < b.inputs.len() && of_value((#[trigger] b.inputs[p]).group) implies 0 <= kind_in(
        b.inputs[p].group,
    ) < key_edges(l).values.len() by {
        reveal(ports_on_edges);
        reveal(group_edge_ok);
        assert(group_edge_ok(n, l, b.inputs[p].group));
    }
    assert forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies match k.body[bi].args[a] {
        Operand::Input(p) => {
            let gi = ns[b.body_nodes[bi]].inputs[a];
            looks_back(gi) ==> earlier_step_edge(key_edges(l), kind, b.inputs[p as int].group)
                == Some(gi.window.edge)
        },
        Operand::Body(_) => true,
        Operand::Carry { init, .. } => {
            let gi = ns[b.body_nodes[bi]].inputs[a];
            looks_back(gi) ==> earlier_step_edge(key_edges(l), kind, b.inputs[init as int].group)
                == Some(gi.window.edge)
        },
        Operand::Extended { init, .. } => {
            let gi = ns[b.body_nodes[bi]].inputs[a];
            looks_back(gi) ==> earlier_step_edge(key_edges(l), kind, b.inputs[init as int].group)
                == Some(gi.window.edge)
        },
    } by {
        let port = match k.body[bi].args[a] {
            Operand::Input(p) => Some(p),
            Operand::Carry { init, .. } => Some(init),
            Operand::Extended { init, .. } => Some(init),
            Operand::Body(_) => None,
        };
        if let Some(p) = port {
            if looks_back(ns[b.body_nodes[bi]].inputs[a]) {
                assert(p < k.inputs.len()) by {
                    reveal(graph_ok);
                    reveal(body_ok);
                    reveal(operand_ok);
                    reveal(coral_spec::execution::kernel_contract::carry_follows);
                    reveal(coral_spec::execution::kernel_contract::extended_follows);
                    assert(body_ok(ns, optimized_graph(d).kinds, k, b, bi));
                    assert(operand_ok(ns, k, b, bi, a));
                }
                assert(items_fit_any(n, k, b, kind) && ports_fit(b, kind)) by {
                    reveal(item_key_ok);
                    reveal(items_fit);
                    lemma_range_count(n, k.items);
                }
                assert(port_key_ok(ns, n, k, b, p as int));
                lemma_port_reads(ns, n, l, (k, b), kind, (bi, a, p as int));
            }
        }
    }
}

/// `unit_reads` of a unit of the load plan: it computes only nodes of the load stage, and these
/// read only their own step.
proof fn lemma_unit_reads_load(d: Deployment, n: KeyParts, l: LinksV, k: KernelContract, b: Binding)
    requires
        graph_ok(optimized_graph(d).nodes, optimized_graph(d).kinds, k, b),
        unit_keys_ok(optimized_graph(d).nodes, n, k, b),
        unit_in_stage(optimized_graph(d).stages[l.load_stage], k, b, Use::Load),
        is_const(b.item_group, -1) || k.body.len() == 0,
        b.body_nodes.len() == k.body.len(),
        links_ok(optimized_graph(d), l),
    ensures
        unit_reads(optimized_graph(d).nodes, key_edges(l), k, b, InvocationKind::Load),
{
    let g = optimized_graph(d);
    reveal(unit_reads);
    assert forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies !looks_back(
        g.nodes[b.body_nodes[bi]].inputs[a],
    ) by {
        let x = b.body_nodes[bi];
        assert(g.nodes.contains_key(x) && a < g.nodes[x].inputs.len()) by {
            reveal(graph_ok);
            reveal(body_ok);
            assert(body_ok(g.nodes, g.kinds, k, b, bi));
        }
        assert(g.stages[l.load_stage].contains(x)) by {
            reveal(unit_in_stage);
            assert(names_step_as(b, b.item_group, b.item_index, Use::Load));
        }
        reveal(links_ok);
        reveal(weights_loaded);
        assert(load_input_ok(
            g.nodes[x].inputs[a],
            l,
            true,
            g.stages[l.load_stage].contains(g.nodes[x].inputs[a].source),
        ));
    }
}

/// **`unit_reads` of unit `u` of plan `q`, in a record of kind `kind`**, from what verified startup
/// checked. `key_forms_ok` comes from the plan verifier, `plan_takes` from `open_kind`, `edges_fit`
/// from [`check_edges`], and `links_ok` from the opened rule. For the load plan, that the load
/// stage serves the load key comes from the check of the plans' stages (`names::served`). The
/// unit's `graph_ok`, and that it has one node for each body op, come from the plan verifier.
pub proof fn lemma_unit_reads(
    d: Deployment,
    f: KeyForms,
    l: LinksV,
    load: int,
    at: (nat, int),
    kind: InvocationKind,
)
    requires
        key_forms_ok(d, f) && links_ok(optimized_graph(d), l),
        plan_takes(d, f.parts, at.0, kind),
        edges_fit(d, f.parts, l, load),
        at.0 < d.plans.len() && 0 <= at.1 < d.plans[at.0 as int].units.len(),
        kind is Load <==> at.0 == load,
        kind is Load ==> l.load_stage.0 < f.plans@[at.0 as int].stages@.len()
            && f.plans@[at.0 as int].stages@[l.load_stage.0 as int].at(Use::Load),
        graph_ok(
            optimized_graph(d).nodes,
            optimized_graph(d).kinds,
            contract_of(d, at.0, at.1),
            plan_unit(d, at.0, at.1).binding,
        ),
        plan_unit(d, at.0, at.1).binding.body_nodes.len() == contract_of(d, at.0, at.1).body.len(),
    ensures
        unit_reads(
            optimized_graph(d).nodes,
            key_edges(l),
            contract_of(d, at.0, at.1),
            plan_unit(d, at.0, at.1).binding,
            naming_kind(kind),
        ),
{
    let (q, u) = at;
    let kind = naming_kind(kind);
    let (k, b) = (contract_of(d, q, u), plan_unit(d, q, u).binding);
    assert(unit_takes(d.plans[q as int].frame, f.parts, k, b, kind)) by {
        reveal(plan_takes);
    }
    reveal(key_forms_ok);
    assert(unit_keys_ok(optimized_graph(d).nodes, f.parts, k, b)) by {
        assert(plan_keys_ok(d, f.parts, q));
        reveal(plan_keys_ok);
    }
    if kind is Load {
        assert(unit_in_stage(optimized_graph(d).stages[l.load_stage], k, b, Use::Load)) by {
            assert(plan_in_stage(d, q, l.load_stage.0, Use::Load));
            reveal(plan_in_stage);
        }
        assert(is_const(b.item_group, -1) || k.body.len() == 0) by {
            reveal(unit_keys_ok);
            reveal(item_key_ok);
            reveal(items_fit);
            lemma_range_count(f.parts, k.items);
        }
        lemma_unit_reads_load(d, f.parts, l, k, b);
    } else {
        assert(ports_on_edges(f.parts, l, k, b)) by {
            reveal(edges_fit);
            assert(plan_on_edges(d, f.parts, l, q));
            reveal(plan_on_edges);
        }
        lemma_unit_reads_rows(d, f.parts, l, at, kind);
    }
}

/// **The session's step schema has an input edge, and its edges are the rule's**, so `unit_reads`
/// over the rule's links is `unit_reads` over the session's step schema. Lineage keeps `schema_ok`
/// of its schema, and the session's startup shows `links_of`.
pub(crate) proof fn lemma_session_edges(g: StepSchema, l: LinksV)
    requires
        coral_runtime_session_tables::lineage::schema_ok(g),
        links_of(g, l),
    ensures
        input_edge(g) is Some,
        session_edges(g) == key_edges(l),
{
    lemma_input_edge(g);
    lemma_step_graph_links(l);
    reveal(schema_links);
    reveal(links_of);
    let (a, b) = (g.links(), value_links(l));
    assert(a == b);
    assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies (#[trigger] a[k]).edge
        == l.aux_input_kinds[k].edge by {
        assert(b[k].edge == l.aux_input_kinds[k].edge);
    }
    assert(session_edges(g).values =~= key_edges(l).values);
}

// ---------------------------------------------------------------- The check
/// Which edge of a plan's keys differs from the rule's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EdgeFault {
    /// The edge to the load step.
    Load,
    /// The edge of a request's whole chain, which is the rule's input edge.
    Chain,
    /// The edge to the step before, which is the rule's edge between records.
    Back,
    /// The edge to the input before the record, which is the rule's input edge.
    Past,
    /// The edge to the step whose output is read on the GPU, which is the rule's feed edge.
    Feed,
    /// The edge to the step whose value a batch token reads, which is the rule's edge for the
    /// value's kind.
    Value,
    /// No edge: the unit names a contract that is not listed.
    Contract,
}

/// The refusal: the plan, its unit, the unit's port, and the edge.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EdgeRefused {
    /// The plan.
    pub plan: usize,
    /// The unit.
    pub unit: usize,
    /// The port.
    pub port: usize,
    /// The edge.
    pub why: EdgeFault,
}

/// `group_edge_ok`, decided.
fn check_group(n: &KeyParts, l: &Links, g: &AffineData) -> (r: Result<(), EdgeFault>)
    ensures
        r is Ok <==> group_edge_ok(*n, l@, g.den()),
{
    proof {
        reveal(group_edge_ok);
    }
    if check_is_constant(g, -1) && n.load != l.load_edge {
        return Err(EdgeFault::Load);
    }
    if check_is_variable(g, &VarData::Dim(3)) && n.chain != l.input_edge {
        return Err(EdgeFault::Chain);
    }
    if check_is_constant(g, -3) && n.back.edge != l.across {
        return Err(EdgeFault::Back);
    }
    if check_is_constant(g, 0) && n.past.edge != l.input_edge {
        return Err(EdgeFault::Past);
    }
    let kind = value_kind(g);
    proof {
        lemma_value_group(*n, l@, *g, kind);
    }
    if let Some(kind) = kind {
        let same = kind < l.aux_input_kinds.len() as u64 && match n.value.checked_add(kind) {
            Some(e) => e == l.aux_input_kinds[kind as usize].edge,
            None => false,
        };
        return if same {
            Ok(())
        } else {
            Err(EdgeFault::Value)
        };
    }
    if check_is_constant(g, -4) {
        let same = match &l.feed {
            Some(f) => n.feed == f.edge,
            None => false,
        };
        if !same {
            return Err(EdgeFault::Feed);
        }
    }
    Ok(())
}

/// Checks the group of every port of `b`, or only of those with the key of a kept value if the unit
/// has no body (`!computes`). `Err`: the first port at fault.
fn check_ports(n: &KeyParts, l: &Links, b: &BindingData, computes: bool) -> (r: Result<
    (),
    (usize, EdgeFault),
>)
    ensures
        r is Ok ==> forall|p: int|
            0 <= p < b.den().inputs.len() && (computes || of_value(b.den().inputs[p].group))
                ==> group_edge_ok(*n, l@, (#[trigger] b.den().inputs[p]).group),
{
    let ghost db = b.den();
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            p <= b.inputs@.len(),
            db == b.den(),
            db.inputs.len() == b.inputs@.len(),
            forall|x: int|
                0 <= x < p && (computes || of_value(db.inputs[x].group)) ==> group_edge_ok(
                    *n,
                    l@,
                    (#[trigger] db.inputs[x]).group,
                ),
        decreases b.inputs@.len() - p,
    {
        assert(db.inputs[p as int] == b.inputs@[p as int].den());
        if computes || value_kind(&b.inputs[p].group).is_some() {
            if let Err(why) = check_group(n, l, &b.inputs[p].group) {
                return Err((p, why));
            }
        }
        p += 1;
    }
    Ok(())
}

/// The unit's contract and binding are the data's.
proof fn lemma_unit(d: DeploymentData, q: int, u: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
    ensures
        contract_of(d.den(), q as nat, u)
            == d.contracts@[d.plans@[q].units@[u].contract.0 as int].den(),
        plan_unit(d.den(), q as nat, u).binding == d.plans@[q].units@[u].binding.den(),
{
    reveal(PlanData::den);
    assert(d.den().plans[q].units[u] == d.plans@[q].units@[u].den());
}

/// `ports_on_edges` of unit `u` of plan `q`, from its data: every port was compared that the unit's
/// body, or the key of a kept value, asks for.
proof fn lemma_unit_on_edges(d: DeploymentData, n: KeyParts, l: LinksV, q: int, u: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
        forall|p: int|
            0 <= p < d.plans@[q].units@[u].binding.den().inputs.len() && (
            d.contracts@[d.plans@[q].units@[u].contract.0 as int].body@.len() > 0 || of_value(
                d.plans@[q].units@[u].binding.den().inputs[p].group,
            )) ==> group_edge_ok(
                n,
                l,
                (#[trigger] d.plans@[q].units@[u].binding.den().inputs[p]).group,
            ),
    ensures
        ports_on_edges(
            n,
            l,
            contract_of(d.den(), q as nat, u),
            plan_unit(d.den(), q as nat, u).binding,
        ),
{
    lemma_unit(d, q, u);
    reveal(coral_plan_ir::data::ContractData::den);
    reveal(ports_on_edges);
}

/// `plan_on_edges` of plan `q`.
fn check_plan(d: &DeploymentData, n: &KeyParts, l: &Links, q: usize) -> (r: Result<(), EdgeRefused>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> plan_on_edges(d.den(), *n, l@, q as nat),
{
    let units = &d.plans[q].units;
    let ghost dd = d.den();
    let mut u: usize = 0;
    while u < units.len()
        invariant
            u <= units@.len(),
            q < d.plans@.len(),
            *units == d.plans@[q as int].units,
            dd == d.den(),
            forall|x: int|
                0 <= x < u ==> ports_on_edges(
                    *n,
                    l@,
                    contract_of(dd, q as nat, x),
                    (#[trigger] plan_unit(dd, q as nat, x)).binding,
                ),
        decreases units@.len() - u,
    {
        let c = units[u].contract.0;
        if c >= d.contracts.len() as u64 {
            return Err(EdgeRefused { plan: q, unit: u, port: 0, why: EdgeFault::Contract });
        }
        let k = &d.contracts[c as usize];
        if let Err((port, why)) = check_ports(n, l, &units[u].binding, !k.body.is_empty()) {
            return Err(EdgeRefused { plan: q, unit: u, port, why });
        }
        proof {
            lemma_unit_on_edges(*d, *n, l@, q as int, u as int);
        }
        u += 1;
    }
    proof {
        reveal(plan_on_edges);
        reveal(PlanData::den);
    }
    Ok(())
}

/// **Decides `edges_fit`** for the rule `l`, in one pass over the ports. `n` is what the plans'
/// keys count with (`KeyForms::parts`), and `load` the index of the load plan. `Err`: the first
/// port whose key stands for another edge than the rule's.
pub fn check_edges(d: &DeploymentData, n: &KeyParts, l: &Links, load: usize) -> (r: Result<
    (),
    EdgeRefused,
>)
    ensures
        r is Ok ==> edges_fit(d.den(), *n, l@, load as int),
{
    let ghost dd = d.den();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            dd == d.den(),
            forall|x: nat| x < q && x != load ==> #[trigger] plan_on_edges(dd, *n, l@, x),
        decreases d.plans@.len() - q,
    {
        if q != load {
            check_plan(d, n, l, q)?;
        }
        q += 1;
    }
    proof {
        reveal(edges_fit);
        assert(dd.plans.len() == d.plans@.len());
    }
    Ok(())
}

} // verus!
