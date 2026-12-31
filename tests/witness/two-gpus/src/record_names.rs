//! **A record of either two-GPU plan meets the naming half of its validity**
//! (`invocation_names_ok`), from what its names and steps are: no concrete run needed.
//!
//! A serving record's names give every item a serving step that loads from the named load step,
//! with the shape's lengths (`serve_names_ok`); a load record's names give the load key a load step
//! (`load_names_ok`). Every named step is one of the record's steps (`keys_in_record`), and every
//! serving step of the record reaches a load step, if anything, along the load edge
//! (`steps_staged`). Then:
//! - clauses 1 to 3 (each item's body value is instantiated at a step of the record; ports name
//!   exactly their inputs' windows; two items run two steps) come from each unit's binding
//!   (`startup_bind`'s unit lemmas) and its item key;
//! - clause 4 (no value defined twice): each unit defines only its one body node, and no two units
//!   of a plan share one;
//! - clause 5 (inputs of instantiated values are instantiated): an input in the optimized graph is
//!   the current step's value of a node of the same stage, or the load step's value of a load node
//!   (`lemma_full_input`).
use crate::copy::*;
use crate::deploy::*;
use crate::full::*;
use crate::gather::*;
use crate::head_model::*;
use crate::head_units::*;
use crate::ingress_copy::*;
use crate::local::*;
use crate::member_inst::*;
use crate::model::*;
use crate::permute::*;
use crate::terms::*;
use crate::ranks::*;
use crate::token::*;
use crate::sampler::*;
use crate::startup_bind::*;
use crate::unit::*;
use crate::units::*;
use crate::uploads::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The record's steps
/// Every named step of the record's kind is one of its steps: item steps for a serving record, the
/// load step for a load record.
pub open spec fn keys_in_record(st: PlanInvocation) -> bool {
    &&& st.plan == 1 ==> forall|i: int| #[trigger]
        st.names.contains_key(ItemKey { group: -2, index: i }) ==> st.steps.contains(
            st.names[ItemKey { group: -2, index: i }],
        )
    &&& st.plan == 0 ==> (st.names.contains_key(load_key()) ==> st.steps.contains(
        st.names[load_key()],
    ))
}

/// Every serving step of the record has, along the load edge, a load step or nothing.
pub open spec fn steps_staged(w: EvaluationContext, st: PlanInvocation) -> bool {
    forall|s: StepId| #[trigger]
        st.steps.contains(s) && s.0 < w.step_graph.steps.len()
            && w.step_graph.steps[s.0 as int].stage == split_stage() ==> match parent(
            w.step_graph,
            s,
            load_edge(),
        ) {
            Some(q) => w.step_graph.steps[q.0 as int].stage == load_stage(),
            None => true,
        }
}

/// The record's units are a prefix of its plan's, each run with the record's arguments, which fit
/// the plan's frame. (`invocation_shape_ok` and `invocation_args_ok` give it; the names do not need
/// the rest of them.)
pub open spec fn record_fits(d: Deployment, st: PlanInvocation) -> bool {
    &&& st.plan < d.plans.len()
    &&& st.units.len() <= d.plans[st.plan as int].units.len()
    &&& forall|u: int| 0 <= u < st.units.len() ==> (#[trigger] st.units[u]).args == st.args
    &&& coral_spec::execution::plan_verifier::args_ok(d, st.plan, st.args)
}

// ---------------------------------------------------------------- Clause 5: inputs
/// An input in the optimized graph: the current step's value of a node on the same side of the load
/// stage, or the load step's value of a load node read by a serving node.
pub proof fn lemma_full_input(g: OperatorGraph, n: GraphNodeId, i: int)
    requires
        is_full(g),
        g.nodes.contains_key(n),
        0 <= i < g.nodes[n].inputs.len(),
    ensures
        is_full_node(g.nodes[n].inputs[i].source),
        (g.nodes[n].inputs[i] == cur(g.nodes[n].inputs[i].source) && (is_full_load(
            g.nodes[n].inputs[i].source,
        ) <==> is_full_load(n))) || (g.nodes[n].inputs[i] == loaded(g.nodes[n].inputs[i].source)
            && is_full_load(g.nodes[n].inputs[i].source) && !is_full_load(n)),
{
    reveal(is_full);
    assert(g.nodes[n] == crate::full::full_node(n));
}

/// A node of the whole graph is in the stage of its side of the load stage.
pub proof fn lemma_full_in_stage(g: OperatorGraph, s: StageId, n: GraphNodeId)
    requires
        is_full(g),
        s == split_stage() || s == load_stage(),
        is_full_node(n),
        is_full_load(n) <==> s == load_stage(),
    ensures
        g.stages.contains_key(s),
        g.stages[s].contains(n),
        g.nodes.contains_key(n),
{
    reveal(is_full);
}

/// The load window of step `s`: its load-edge parent, or nothing.
pub proof fn lemma_load_window_of(d: StepGraph, s: StepId, n: GraphNodeId)
    ensures
        parent(d, s, load_edge()) is None ==> window_steps(d, s, loaded(n).window).len() == 0,
        parent(d, s, load_edge()) matches Some(q) ==> window_steps(d, s, loaded(n).window) =~= seq![
            q,
        ],
{
    reveal_with_fuel(depth, 1);
    if let Some(q) = parent(d, s, load_edge()) {
        lemma_load_window(d, s, q, n);
    }
}

/// One input member of a value the record instantiates is instantiated.
proof fn lemma_record_input(w: EvaluationContext, st: PlanInvocation, id: ValueId, i: int, j: int)
    requires
        is_full(w.operator_graph),
        steps_staged(w, st),
        instantiated(w.operator_graph, w.step_graph, id),
        st.steps.contains(id.step),
        0 <= i < input_ids(w.operator_graph, w.step_graph, id).len(),
        0 <= j < input_ids(w.operator_graph, w.step_graph, id)[i].len(),
    ensures
        instantiated(
            w.operator_graph,
            w.step_graph,
            input_ids(w.operator_graph, w.step_graph, id)[i][j],
        ),
{
    let (g, d) = (w.operator_graph, w.step_graph);
    let inp = g.nodes[id.node].inputs[i];
    let stage = d.steps[id.step.0 as int].stage;
    lemma_full_input(g, id.node, i);
    lemma_full_stage(g, stage, id.node);
    let ws = window_steps(d, id.step, inp.window);
    assert(input_ids(g, d, id)[i] == ws.map_values(
        |s: StepId| ValueId { step: s, node: inp.source },
    ));
    if inp == cur(inp.source) {
        lemma_now_window(d, id.step, inp.source);
        lemma_full_in_stage(g, stage, inp.source);
    } else {
        lemma_load_window_of(d, id.step, inp.source);
        let q = parent(d, id.step, load_edge()).unwrap();
        assert(d.steps[q.0 as int].stage == load_stage());
        lemma_full_in_stage(g, load_stage(), inp.source);
    }
}

/// **Clause 5**: every input of a value the record instantiates is instantiated.
pub proof fn lemma_record_inputs(w: EvaluationContext, st: PlanInvocation)
    requires
        is_full(w.operator_graph),
        steps_staged(w, st),
    ensures
        forall|id: ValueId, i: int, j: int|
            #![trigger instantiated(w.operator_graph, w.step_graph, id), input_ids(w.operator_graph, w.step_graph, id)[i][j]]
            instantiated(w.operator_graph, w.step_graph, id) && st.steps.contains(id.step) && 0 <= i
                < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j < input_ids(
                w.operator_graph,
                w.step_graph,
                id,
            )[i].len() ==> instantiated(
                w.operator_graph,
                w.step_graph,
                input_ids(w.operator_graph, w.step_graph, id)[i][j],
            ),
{
    assert forall|id: ValueId, i: int, j: int|
        #![trigger instantiated(w.operator_graph, w.step_graph, id), input_ids(w.operator_graph, w.step_graph, id)[i][j]]
        instantiated(w.operator_graph, w.step_graph, id) && st.steps.contains(id.step) && 0 <= i
            < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j < input_ids(
            w.operator_graph,
            w.step_graph,
            id,
        )[i].len() implies instantiated(
        w.operator_graph,
        w.step_graph,
        input_ids(w.operator_graph, w.step_graph, id)[i][j],
    ) by {
        lemma_record_input(w, st, id, i, j);
    }
}

// ---------------------------------------------------------------- Each unit's item key and body
// node
/// Body unit `k`'s (serving unit `12 + k`) item key node, and its body node (none for the copies).
pub open spec fn body_key(k: int) -> GraphNodeId {
    if k < 2 {
        n_norm(k as nat)
    } else if k < 4 {
        n_part((k - 2) as nat)
    } else if k == 4 {
        n_sum()
    } else if k < 7 {
        n_fnorm((k - 5) as nat)
    } else if k < 9 {
        n_hpart((k - 7) as nat)
    } else if k < 12 {
        n_logits()
    } else {
        n_token()
    }
}

/// Client-input copy `u` (0 to 11) carries value `u / 4`.
pub open spec fn copy_unit_value(u: int) -> nat {
    (u / 4) as nat
}

/// Serving unit `u`'s item key node, and its body node: the copies (the client inputs', the
/// permutes and the token readback) and the host's read have none.
pub open spec fn serve_key(u: int) -> GraphNodeId {
    if u < 12 {
        feed(client_of(copy_unit_value(u)), 0, sample_codecs(CodecId(0))).node
    } else {
        body_key(u - 12)
    }
}

pub open spec fn serve_node(u: int) -> Option<GraphNodeId> {
    if u < 12 || u == 22 || u == 23 || u == 25 || u == 26 {
        None
    } else {
        Some(serve_key(u))
    }
}

/// The node of slice `u` of the load plan (the body weight's two, then the head weight's two).
pub open spec fn load_slice(u: int) -> GraphNodeId {
    if u < 2 {
        n_slice(u as nat)
    } else {
        n_hslice((u - 2) as nat)
    }
}

/// Shard `u` of the load plan: a cut and a copy move it.
pub open spec fn load_shard(u: int) -> Shard {
    if u < 2 {
        w_shard(u as nat)
    } else {
        hw_shard((u - 2) as nat)
    }
}

/// Load unit `u`'s slice: the host cuts define it, the copies name it.
pub open spec fn load_part(u: int) -> GraphNodeId {
    load_slice(lane(u))
}

pub open spec fn load_node(u: int) -> Option<GraphNodeId> {
    if host_place(u) {
        Some(load_slice(lane(u)))
    } else {
        None
    }
}

/// A binding keyed by the item: item `i` names `(-2, i)`; it has node `n` as its one body node, or
/// none.
pub open spec fn item_keyed(b: Binding, key: GraphNodeId, node: Option<GraphNodeId>) -> bool {
    &&& b.item_group == item_target(key).group
    &&& b.item_index == item_target(key).index
    &&& match node {
        Some(n) => b.body_nodes == seq![n],
        None => b.body_nodes.len() == 0,
    }
}

/// A binding keyed by the load step.
pub open spec fn load_keyed(b: Binding, key: GraphNodeId, node: Option<GraphNodeId>) -> bool {
    &&& b.item_group == load_target(key).group
    &&& b.item_index == load_target(key).index
    &&& match node {
        Some(n) => b.body_nodes == seq![n],
        None => b.body_nodes.len() == 0,
    }
}

proof fn lemma_local_keyed(ln: LocalNames, n: GraphNodeId)
    requires
        ln.out == item_target(n),
    ensures
        item_keyed(local_binding(ln), n, Some(n)),
{
    lemma_local_bound(ln);
    lemma_item_target(n);
}

/// The serving units' bindings are keyed by the item, but for the host's read, which has no item.
pub proof fn lemma_serve_keyed(codec: CodecId, u: int)
    requires
        0 <= u < 26,
    ensures
        item_keyed(serve_plan(codec).units[u].binding, serve_key(u), serve_node(u)),
{
    lemma_serve_plan_units(codec);
    if u < 12 {
        let (v, r) = (copy_unit_value(u), (u % 2) as nat);
        if host_place(u) {
            assert(u == 4 * v + r);
        } else {
            assert(u == 4 * v + 2 + r);
        }
        lemma_copy_bound(item_target(feed_of(v, codec).node));
        assert(feed_of(v, codec).node == feed(client_of(v), 0, sample_codecs(CodecId(0))).node);
    } else if u < 14 {
        lemma_local_keyed(norm_names((u - 12) as nat), n_norm((u - 12) as nat));
    } else if u < 16 {
        lemma_part_names((u - 14) as nat);
        lemma_local_keyed(part_names((u - 14) as nat), n_part((u - 14) as nat));
    } else if u == 16 {
        lemma_reduce_bound();
    } else if u < 19 {
        lemma_fnorm_names((u - 17) as nat);
        lemma_local_keyed(fnorm_names((u - 17) as nat), n_fnorm((u - 17) as nat));
    } else if u < 21 {
        lemma_share_names((u - 19) as nat);
        lemma_local_keyed(share_names((u - 19) as nat), n_hpart((u - 19) as nat));
    } else if u == 21 {
        lemma_gather_binding();
    } else if u < 24 {
        lemma_permute_binding();
    } else if u == 24 {
        lemma_sampler_binding();
    } else {
        lemma_copy_bound(item_target(n_token()));
    }
}

/// The load units' bindings are keyed by the load step.
pub proof fn lemma_load_keyed(codec: CodecId, u: int)
    requires
        0 <= u < 8,
    ensures
        load_keyed(load_plan(codec).units[u].binding, load_part(u), load_node(u)),
{
    lemma_load_plan_units(codec);
    let s = load_shard(lane(u));
    lemma_load_target(s.part);
    if host_place(u) {
        lemma_local_bound(shard_names(s));
    } else {
        lemma_copy_bound(shard_target(s));
    }
}

/// No two serving units, nor two load units, share a body node.
pub proof fn lemma_nodes_apart(u1: int, u2: int)
    ensures
        0 <= u1 < 27 && 0 <= u2 < 27 && u1 != u2 && serve_node(u1) is Some ==> serve_node(u1)
            != serve_node(u2),
        0 <= u1 < 8 && 0 <= u2 < 8 && u1 != u2 && load_node(u1) is Some ==> load_node(u1)
            != load_node(u2),
{
}

/// An item-keyed binding's body value of item `i` is its body node at the step `names` gives
/// `(-2, i)`.
pub proof fn lemma_item_body(
    m: Mem,
    args: Args,
    names: Names,
    b: Binding,
    key: GraphNodeId,
    node: Option<GraphNodeId>,
    i: int,
    bi: int,
)
    requires
        item_keyed(b, key, node),
    ensures
        body_value_id(m, args, names, b, i, bi) is Some ==> names.contains_key(
            ItemKey { group: -2, index: i },
        ) && body_value_id(m, args, names, b, i, bi) == Some(
            ValueId { step: names[ItemKey { group: -2, index: i }], node: b.body_nodes[bi] },
        ),
{
    lemma_item_key(m, args, seq![i], key);
}

/// A load-keyed binding's body value is its body node at the load step.
pub proof fn lemma_load_body(
    m: Mem,
    args: Args,
    names: Names,
    b: Binding,
    key: GraphNodeId,
    node: Option<GraphNodeId>,
    i: int,
    bi: int,
)
    requires
        load_keyed(b, key, node),
    ensures
        body_value_id(m, args, names, b, i, bi) is Some ==> names.contains_key(load_key())
            && body_value_id(m, args, names, b, i, bi) == Some(
            ValueId { step: names[load_key()], node: b.body_nodes[bi] },
        ),
{
    lemma_load_key(m, args, seq![i], key);
}

// ---------------------------------------------------------------- One unit's clauses
/// Unit `u`'s share of each clause. Opaque: each is revealed only where it is proved or used.
#[verifier::opaque]
pub open spec fn unit_body_clause(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
) -> bool {
    forall|i: int, bi: int|
        #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
        0 <= i < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && 0 <= bi
            < contract_of(d, st.plan, u).body.len() ==> match body_value_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i,
            bi,
        ) {
            Some(id) => st.steps.contains(id.step) && instantiated(
                w.operator_graph,
                w.step_graph,
                id,
            ) && !is_pad(w.operator_graph, w.step_graph, id.step),
            None => false,
        }
}

#[verifier::opaque]
pub open spec fn unit_member_clause(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
) -> bool {
    forall|i: int, p: int, j: int|
        #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
        0 <= i < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && 0 <= p
            < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u).inputs[p],
            i,
        ) ==> member_in(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
            i,
            p,
            j,
        )
}

#[verifier::opaque]
pub open spec fn unit_zero_clause(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
) -> bool {
    forall|p: int|
        0 <= p < contract_of(d, st.plan, u).inputs.len() ==> zeros_are_padding(
            w,
            #[trigger] contract_of(d, st.plan, u).inputs[p],
            plan_unit(d, st.plan, u).binding.inputs[p],
            st.args,
            st.names,
            entry(st.units[u]),
        )
}

#[verifier::opaque]
pub open spec fn unit_exact_clause(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
) -> bool {
    forall|i: int, bi: int, a: int|
        0 <= i < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && 0 <= bi
            < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
            d,
            st.plan,
            u,
        ).body[bi].args.len() ==> #[trigger] members_exact(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
            i,
            bi,
            a,
        )
}

#[verifier::opaque]
pub open spec fn unit_distinct_clause(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
) -> bool {
    forall|i1: int, i2: int|
        0 <= i1 < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && 0 <= i2
            < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && i1 != i2
            ==> #[trigger] item_step(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i1,
        ) != #[trigger] item_step(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i2,
        )
}

/// What unit `u` defines is its body node.
#[verifier::opaque]
pub open spec fn unit_defines_clause(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    node: Option<GraphNodeId>,
) -> bool {
    forall|id: ValueId| #[trigger]
        defines(
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        ) ==> node == Some(id.node)
}

/// Unit `u`'s share of every clause.
pub open spec fn unit_named(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
    node: Option<GraphNodeId>,
) -> bool {
    &&& unit_body_clause(w, d, st, u)
    &&& unit_member_clause(w, d, st, u)
    &&& unit_zero_clause(w, d, st, u)
    &&& unit_exact_clause(w, d, st, u)
    &&& unit_distinct_clause(w, d, st, u)
    &&& unit_defines_clause(d, st, u, node)
}

/// The binding's body clause gives clause 1 once every body value's step is in the record.
proof fn lemma_unit_named(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
    node: Option<GraphNodeId>,
)
    requires
        unit_binds(w, d, st, u),
        st.units[u].args == st.args,
        forall|i: int, bi: int|
            #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
            body_value_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i,
                bi,
            ) is Some ==> st.steps.contains(
                body_value_id(
                    entry(st.units[u]),
                    st.args,
                    st.names,
                    plan_unit(d, st.plan, u).binding,
                    i,
                    bi,
                ).unwrap().step,
            ) && body_value_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i,
                bi,
            ).unwrap().node == plan_unit(d, st.plan, u).binding.body_nodes[bi],
        match node {
            Some(n) => plan_unit(d, st.plan, u).binding.body_nodes == seq![n],
            None => plan_unit(d, st.plan, u).binding.body_nodes.len() == 0,
        },
        unit_member_clause(w, d, st, u),
    ensures
        unit_named(w, d, st, u, node),
{
    reveal(unit_body_clause);
    reveal(unit_zero_clause);
    reveal(unit_exact_clause);
    reveal(unit_distinct_clause);
    reveal(unit_defines_clause);
    let (k, b, m) = (
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        entry(st.units[u]),
    );
    assert forall|p: int| 0 <= p < k.inputs.len() implies zeros_are_padding(
        w,
        #[trigger] k.inputs[p],
        b.inputs[p],
        st.args,
        st.names,
        m,
    ) by {
        assert(port_zero_ok(w, k, k.inputs[p], b.inputs[p], st.args, st.names, m));
    }
    assert(cover_ports(w, k, b, st.args, st.names, m));
    assert forall|id: ValueId| #[trigger] defines(k, b, st.units[u], st.names, id) implies node
        == Some(id.node) by {
        let ib = choose|ib: (int, int)|
            0 <= ib.0 < item_count(entry(st.units[u]), st.units[u].args, k) && 0 <= ib.1
                < k.body.len() && #[trigger] body_value_id(
                entry(st.units[u]),
                st.units[u].args,
                st.names,
                b,
                ib.0,
                ib.1,
            ) == Some(id);
        assert(body_value_id(m, st.args, st.names, b, ib.0, ib.1) == Some(id));
    }
}

/// The members clause of a unit with a body.
proof fn lemma_body_members(w: EvaluationContext, d: Deployment, st: PlanInvocation, u: int)
    requires
        unit_binds(w, d, st, u),
        st.units[u].args == st.args,
        inputs_in(w, st),
        body_plain(contract_of(d, st.plan, u)),
        forall|i: int, bi: int|
            #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
            body_value_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i,
                bi,
            ) matches Some(id) ==> st.steps.contains(id.step),
    ensures
        unit_member_clause(w, d, st, u),
{
    hide(binding_ok);
    reveal(unit_member_clause);
    let (k, b, m) = (
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        entry(st.units[u]),
    );
    lemma_binding_mirrors(w, k, b, st.args, st.names, m);
    reveal(body_plain);
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, st.args, st.names, b.inputs[p], i, j)]
        0 <= i < item_count(m, st.args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            st.args,
            k.inputs[p],
            i,
        ) implies member_in(w, k, b, st.args, st.names, m, i, p, j) by {
        assert(mirror_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b, p));
        lemma_body_member(w, st, k, b, m, i, p, j);
    }
}

/// The members clause of a copy: its one port names, for item `i`, node `n` at the item's step, or
/// at the load step.
proof fn lemma_copy_members(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
    c: Copy,
    n: GraphNodeId,
    load: bool,
    b: nat,
)
    requires
        contract_of(d, st.plan, u).inputs == copy_contract(c).inputs,
        plan_unit(d, st.plan, u).binding == copy_binding(
            if load {
                load_target(n)
            } else {
                item_target(n)
            },
        ),
        item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) == b,
        is_full(w.operator_graph),
        is_full_node(n),
        is_full_load(n) <==> load,
        load ==> st.names.contains_key(load_key()) && st.names[load_key()].0
            < w.step_graph.steps.len() && w.step_graph.steps[st.names[load_key()].0 as int].stage
            == load_stage(),
        !load ==> forall|i: int|
            0 <= i < b ==> #[trigger] st.names.contains_key(ItemKey { group: -2, index: i })
                && st.names[(ItemKey { group: -2, index: i })].0 < w.step_graph.steps.len()
                && w.step_graph.steps[st.names[(ItemKey { group: -2, index: i })].0 as int].stage
                == split_stage(),
    ensures
        unit_member_clause(w, d, st, u),
{
    reveal(unit_member_clause);
    let (k, m) = (contract_of(d, st.plan, u), entry(st.units[u]));
    let t = if load {
        load_target(n)
    } else {
        item_target(n)
    };
    lemma_copy_contract(c);
    lemma_copy_bound(t);
    lemma_item_target(n);
    lemma_load_target(n);
    lemma_full_in_stage(
        w.operator_graph,
        if load {
            load_stage()
        } else {
            split_stage()
        },
        n,
    );
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, st.args, st.names, copy_binding(t).inputs[p], i, j)]
        0 <= i < b && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            st.args,
            k.inputs[p],
            i,
        ) implies member_in(w, k, copy_binding(t), st.args, st.names, m, i, p, j) by {
        assert(p == 0);
        if load {
            lemma_load_key(m, st.args, seq![i, j], n);
        } else {
            lemma_item_key(m, st.args, seq![i, j], n);
            assert(st.names.contains_key(ItemKey { group: -2, index: i }));
        }
    }
}

/// A serving record's batch: `p_b()` items, each a serving step (the head's item facts give it).
proof fn lemma_serve_batch(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        serve_at(w, d, st, z, codec, u),
    ensures
        st.args.ints.contains_key(p_b()),
        st.args.ints[p_b()] == st.args.ints[p_b()] as nat,
        head_ok(w, st.names, head_sizes(z), st.args.ints[p_b()] as nat),
{
    reveal(serve_ctx);
}

/// A copy keyed by the item: its `p_b()` items are serving steps, and it has `p_b()` items.
proof fn lemma_item_copy(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
    c: Copy,
)
    requires
        serve_at(w, d, st, z, codec, u),
        contract_of(d, 1, u).items == copy_contract(c).items,
        c.items == param(p_b()),
    ensures
        item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u))
            == st.args.ints[p_b()] as nat,
        forall|i: int|
            0 <= i < st.args.ints[p_b()] as nat ==> #[trigger] st.names.contains_key(
                ItemKey { group: -2, index: i },
            ) && st.names[(ItemKey { group: -2, index: i })].0 < w.step_graph.steps.len()
                && w.step_graph.steps[st.names[(ItemKey { group: -2, index: i })].0 as int].stage
                == split_stage(),
{
    lemma_serve_batch(w, d, st, z, codec, u);
    let b = st.args.ints[p_b()] as nat;
    lemma_copy_contract(c);
    lemma_lin_var(st.args, Seq::empty(), Var::Param(p_b()), b as int);
    lemma_aff_without_words(entry(st.units[u]), st.args, Seq::empty(), param(p_b()));
    assert forall|i: int| 0 <= i < b implies #[trigger] st.names.contains_key(
        ItemKey { group: -2, index: i },
    ) && st.names[ItemKey { group: -2, index: i }].0 < w.step_graph.steps.len()
        && w.step_graph.steps[st.names[ItemKey { group: -2, index: i }].0 as int].stage
        == split_stage() by {
        assert(head_item(w, st.names, head_sizes(z), i));
    }
}

/// Client-input copy `u`'s copy: the host's, or the rank's.
pub open spec fn ingress_copy_of(u: int, codec: CodecId) -> Copy {
    if host_place(u) {
        inbox_copy(feed_of(copy_unit_value(u), codec), (u % 2) as nat)
    } else {
        stage_copy(feed_of(copy_unit_value(u), codec), (u % 2) as nat)
    }
}

/// Client-input copy `u`'s contract has its copy's port and items, and its binding names the client
/// value at the item.
proof fn lemma_ingress_unit(d: Deployment, codec: CodecId, u: int)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        0 <= u < 12,
    ensures
        contract_of(d, 1, u).inputs == copy_contract(ingress_copy_of(u, codec)).inputs,
        contract_of(d, 1, u).items == copy_contract(ingress_copy_of(u, codec)).items,
        ingress_copy_of(u, codec).items == param(p_b()),
        plan_unit(d, 1, u).binding == copy_binding(
            item_target(feed_of(copy_unit_value(u), codec).node),
        ),
{
    let (v, r) = (copy_unit_value(u), (u % 2) as nat);
    if host_place(u) {
        assert(u == 4 * v + r);
        lemma_inbox_unit(d, codec, v, r);
    } else {
        assert(u == 4 * v + 2 + r);
        lemma_stage_unit(d, codec, v, r);
    }
}

/// The host's copy of value `v` for rank `r` (unit 4 v + r).
proof fn lemma_inbox_unit(d: Deployment, codec: CodecId, v: nat, r: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        v < 3,
        r < 2,
    ensures
        contract_of(d, 1, (4 * v + r) as int).inputs == copy_contract(
            inbox_copy(feed_of(v, codec), r),
        ).inputs,
        contract_of(d, 1, (4 * v + r) as int).items == copy_contract(
            inbox_copy(feed_of(v, codec), r),
        ).items,
        plan_unit(d, 1, (4 * v + r) as int).binding == copy_binding(
            item_target(feed_of(v, codec).node),
        ),
{
    let f = feed_of(v, codec);
    lemma_split_ingress_contracts(codec, v, r);
    lemma_serve_plan_host(codec);
}

/// Rank `r`'s copy of value `v` (unit 4 v + 2 + r).
proof fn lemma_stage_unit(d: Deployment, codec: CodecId, v: nat, r: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        v < 3,
        r < 2,
    ensures
        contract_of(d, 1, (4 * v + 2 + r) as int).inputs == copy_contract(
            stage_copy(feed_of(v, codec), r),
        ).inputs,
        contract_of(d, 1, (4 * v + 2 + r) as int).items == copy_contract(
            stage_copy(feed_of(v, codec), r),
        ).items,
        plan_unit(d, 1, (4 * v + 2 + r) as int).binding == copy_binding(
            item_target(feed_of(v, codec).node),
        ),
{
    let f = feed_of(v, codec);
    lemma_split_ingress_contracts(codec, v, r);
    lemma_serve_plan_stage(codec);
    lemma_fact_copy(stage_copy(f, r), feed_facts(client_of(v), b_rank(client_of(v), r)));
}

/// The members clause of client-input copy `u` (0 to 11): item `i` names the client value at the
/// item's step.
proof fn lemma_ingress_members(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        serve_at(w, d, st, z, codec, u),
        0 <= u < 12,
        is_full(w.operator_graph),
    ensures
        unit_member_clause(w, d, st, u),
{
    let c = ingress_copy_of(u, codec);
    lemma_ingress_unit(d, codec, u);
    lemma_item_copy(w, d, st, z, codec, u, c);
    lemma_copy_members(
        w,
        d,
        st,
        u,
        c,
        feed_of(copy_unit_value(u), codec).node,
        false,
        st.args.ints[p_b()] as nat,
    );
}

/// Permute `q`'s contract (unit 22 + q) is its copy's, and its binding names the logits at the
/// item.
proof fn lemma_permute_unit(d: Deployment, codec: CodecId, q: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        q < 2,
    ensures
        contract_of(d, 1, (22 + q) as int) == copy_contract(permute_copy(q, codec)),
        plan_unit(d, 1, (22 + q) as int).binding == copy_binding(item_target(n_logits())),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    lemma_permute_copy(q, codec);
}

/// The members clause of permute `q` (unit 22 + q): item `i` names the logits at the item's step.
proof fn lemma_permute_members(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    q: nat,
)
    requires
        serve_at(w, d, st, z, codec, (22 + q) as int),
        q < 2,
        is_full(w.operator_graph),
    ensures
        unit_member_clause(w, d, st, (22 + q) as int),
{
    let u = (22 + q) as int;
    let c = permute_copy(q, codec);
    lemma_permute_unit(d, codec, q);
    lemma_item_copy(w, d, st, z, codec, u, c);
    lemma_copy_members(w, d, st, u, c, n_logits(), false, st.args.ints[p_b()] as nat);
}

/// The token readback's contract (unit 25) is its copy's, and its binding names the token at the
/// item.
proof fn lemma_readback_unit(d: Deployment, codec: CodecId)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
    ensures
        contract_of(d, 1, 25) == copy_contract(readback_copy(codec)),
        plan_unit(d, 1, 25).binding == copy_binding(item_target(n_token())),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
}

/// The members clause of the token readback: item `i` names the token at the item's step.
proof fn lemma_readback_members(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
)
    requires
        serve_at(w, d, st, z, codec, 25),
        is_full(w.operator_graph),
    ensures
        unit_member_clause(w, d, st, 25),
{
    let c = readback_copy(codec);
    lemma_readback_unit(d, codec);
    lemma_item_copy(w, d, st, z, codec, 25, c);
    lemma_copy_members(w, d, st, 25, c, n_token(), false, st.args.ints[p_b()] as nat);
}

/// The host's read has no port, so its members clause holds.
proof fn lemma_read_members(w: EvaluationContext, d: Deployment, st: PlanInvocation, codec: CodecId)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        st.plan == 1,
    ensures
        unit_member_clause(w, d, st, 26),
{
    reveal(unit_member_clause);
    lemma_serve_plan_body(codec);
    lemma_split_contract_at(codec, c_read());
}

/// Every output of `k` stores a body value, and no port of `k` has a pin. Opaque: each contract's
/// lemma below.
#[verifier::opaque]
pub open spec fn body_plain(k: KernelContract) -> bool {
    &&& body_outs(k)
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).pin.get() is None
}

/// A local kernel is plain with a body.
proof fn lemma_local_plain(l: Local)
    ensures
        body_plain(local_contract(l)),
{
    reveal(body_plain);
    lemma_local_contract(l);
}

/// The all-reduce, the gather and the sampler are plain with a body.
proof fn lemma_reduce_body_plain(codec: CodecId)
    ensures
        body_plain(reduce_contract(codec)),
{
    reveal(body_plain);
    reveal(reduce_contract);
    reveal(crate::joint::joint_contract);
    lemma_no_pin();
}

proof fn lemma_gather_body_plain(codec: CodecId)
    ensures
        body_plain(gather_contract(codec)),
{
    reveal(body_plain);
    reveal(gather_contract);
    lemma_no_pin();
}

proof fn lemma_sampler_body_plain(c: SampleCodecs)
    ensures
        body_plain(sampler_contract(c)),
{
    reveal(body_plain);
    reveal(sampler_contract);
    lemma_no_pin();
}

/// Norm `r` (unit 12 + r) is plain with a body.
proof fn lemma_norm_plain(d: Deployment, codec: CodecId, r: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        r < 2,
    ensures
        body_plain(contract_of(d, 1, (12 + r) as int)),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    lemma_local_plain(norm_local(r, codec));
}

/// Part `r` (unit 14 + r) is plain with a body.
proof fn lemma_part_plain(d: Deployment, codec: CodecId, r: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        r < 2,
    ensures
        body_plain(contract_of(d, 1, (14 + r) as int)),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    lemma_local_plain(part_local(r, codec));
}

/// The all-reduce (unit 16) is plain with a body.
proof fn lemma_reduce_plain(d: Deployment, codec: CodecId, r: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        r == 0,
    ensures
        body_plain(contract_of(d, 1, 16)),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, 16) == reduce_contract(codec));
    lemma_reduce_body_plain(codec);
}

/// Final norm `r` (unit 17 + r) is plain with a body.
proof fn lemma_fnorm_plain(d: Deployment, codec: CodecId, r: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        r < 2,
    ensures
        body_plain(contract_of(d, 1, (17 + r) as int)),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    lemma_local_plain(fnorm_local(r, codec));
}

/// Share `r` (unit 19 + r) is plain with a body.
proof fn lemma_share_plain(d: Deployment, codec: CodecId, r: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        r < 2,
    ensures
        body_plain(contract_of(d, 1, (19 + r) as int)),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    lemma_local_plain(share_local(r, codec));
}

/// The gather (unit 21) is plain with a body.
proof fn lemma_gather_plain(d: Deployment, codec: CodecId, r: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        r == 0,
    ensures
        body_plain(contract_of(d, 1, 21)),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, 21) == gather_contract(codec));
    lemma_gather_body_plain(codec);
}

/// The sampler (unit 24) is plain with a body.
proof fn lemma_sampler_plain(d: Deployment, codec: CodecId, r: nat)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        r == 0,
    ensures
        body_plain(contract_of(d, 1, 24)),
{
    lemma_serve_plan_body(codec);
    lemma_split_contracts(codec);
    assert(contract_of(d, 1, 24) == sampler_contract(sample_codecs(codec)));
    lemma_sampler_body_plain(sample_codecs(codec));
}

/// The serving plan's body and head units but the permutes (12 to 24, not 22 or 23) are plain with
/// a body.
proof fn lemma_serve_body_plain(d: Deployment, codec: CodecId, u: int)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[1].units == serve_plan(codec).units,
        12 <= u < 25,
        u != 22 && u != 23,
    ensures
        body_plain(contract_of(d, 1, u)),
{
    if u < 14 {
        lemma_norm_plain(d, codec, (u - 12) as nat);
    } else if u < 16 {
        lemma_part_plain(d, codec, (u - 14) as nat);
    } else if u == 16 {
        lemma_reduce_plain(d, codec, 0);
    } else if u < 19 {
        lemma_fnorm_plain(d, codec, (u - 17) as nat);
    } else if u < 21 {
        lemma_share_plain(d, codec, (u - 19) as nat);
    } else if u == 21 {
        lemma_gather_plain(d, codec, 0);
    } else {
        lemma_sampler_plain(d, codec, 0);
    }
}

/// A serving unit's members clause.
proof fn lemma_serve_members(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        serve_at(w, d, st, z, codec, u),
        0 <= u < 27,
        unit_binds(w, d, st, u),
        is_full(w.operator_graph),
        inputs_in(w, st),
        forall|i: int, bi: int|
            #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
            body_value_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i,
                bi,
            ) matches Some(id) ==> st.steps.contains(id.step),
    ensures
        unit_member_clause(w, d, st, u),
{
    hide(unit_binds);
    if u < 12 {
        lemma_ingress_members(w, d, st, z, codec, u);
    } else if u == 22 || u == 23 {
        lemma_permute_members(w, d, st, z, codec, (u - 22) as nat);
    } else if u == 25 {
        lemma_readback_members(w, d, st, z, codec);
    } else if u == 26 {
        reveal(serve_at);
        lemma_read_members(w, d, st, codec);
    } else {
        reveal(serve_at);
        lemma_serve_body_plain(d, codec, u);
        lemma_body_members(w, d, st, u);
    }
}

/// Load cut `u` is plain with a body.
proof fn lemma_load_cut_plain(d: Deployment, codec: CodecId, u: int)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[0].units == load_plan(codec).units,
        0 <= u < 8,
        host_place(u),
    ensures
        body_plain(contract_of(d, 0, u)),
{
    crate::load_table::lemma_load_unit(codec, u);
    assert(load_shard(lane(u)) == crate::load_table::up_shard(lane(u)));
    lemma_local_plain(shard_local(load_shard(lane(u)), codec));
}

/// Load copy `u` is its shard's copy, keyed by the load step.
proof fn lemma_load_copy_unit(d: Deployment, codec: CodecId, u: int)
    requires
        d.contracts == split_contracts(codec),
        d.plans.len() == 2,
        d.plans[0].units == load_plan(codec).units,
        0 <= u < 8,
        !host_place(u),
    ensures
        contract_of(d, 0, u) == copy_contract(shard_copy(load_shard(lane(u)), codec)),
        plan_unit(d, 0, u).binding == copy_binding(load_target(load_shard(lane(u)).part)),
{
    crate::load_table::lemma_load_unit(codec, u);
    assert(load_shard(lane(u)) == crate::load_table::up_shard(lane(u)));
}

/// A load unit's members clause.
proof fn lemma_load_members(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        load_at(w, d, st, z, codec, u),
        0 <= u < 8,
        unit_binds(w, d, st, u),
        is_full(w.operator_graph),
        inputs_in(w, st),
        forall|i: int, bi: int|
            #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
            body_value_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i,
                bi,
            ) matches Some(id) ==> st.steps.contains(id.step),
    ensures
        unit_member_clause(w, d, st, u),
{
    hide(unit_binds);
    if host_place(u) {
        lemma_load_cut_plain(d, codec, u);
        lemma_body_members(w, d, st, u);
    } else {
        lemma_load_copy_unit(d, codec, u);
        let s = load_shard(lane(u));
        let c = shard_copy(s, codec);
        assert(load_names_ok(w, st.names, z)) by {
            reveal(load_ctx);
        }
        lemma_copy_contract(c);
        lemma_lin_const(st.args, Seq::empty(), 1);
        lemma_aff_without_words(entry(st.units[u]), st.args, Seq::empty(), lin(1, seq![]));
        lemma_copy_members(w, d, st, u, c, s.part, true, 1);
    }
}

/// The host's read names nothing: it has no item, no port and no body.
proof fn lemma_read_named(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
)
    requires
        serve_at(w, d, st, z, codec, 26),
    ensures
        unit_named(w, d, st, 26, None),
{
    lemma_serve_plan_units(codec);
    lemma_split_contracts(codec);
    let k = contract_of(d, st.plan, 26);
    assert(k == read_contract(codec));
    lemma_lin_const(st.args, Seq::empty(), 0);
    lemma_aff_without_words(entry(st.units[26]), st.args, Seq::empty(), lin(0, seq![]));
    assert(item_count(entry(st.units[26]), st.args, k) == 0);
    reveal(unit_body_clause);
    reveal(unit_member_clause);
    reveal(unit_zero_clause);
    reveal(unit_exact_clause);
    reveal(unit_distinct_clause);
    reveal(unit_defines_clause);
}

/// A serving unit's clauses.
pub proof fn lemma_serve_unit_named(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        serve_at(w, d, st, z, codec, u),
        u < 27,
        keys_in_record(st),
        is_full(w.operator_graph),
        inputs_in(w, st),
    ensures
        unit_named(w, d, st, u, serve_node(u)),
{
    if u == 26 {
        lemma_read_named(w, d, st, z, codec);
        return;
    }
    if u < 12 {
        lemma_serve_unit_copies(w, d, st, z, codec, u);
    } else if u < 19 {
        lemma_serve_unit_body(w, d, st, z, codec, u);
    } else if u < 25 {
        lemma_serve_unit_head(w, d, st, z, codec, u);
    } else {
        lemma_serve_readback(w, d, st, z, codec);
    }
    lemma_serve_keyed(codec, u);
    let b = plan_unit(d, st.plan, u).binding;
    assert(b == serve_plan(codec).units[u].binding);
    assert forall|i: int, bi: int|
        #![trigger body_value_id(entry(st.units[u]), st.args, st.names, b, i, bi)]
        body_value_id(
            entry(st.units[u]),
            st.args,
            st.names,
            b,
            i,
            bi,
        ) is Some implies st.steps.contains(
        body_value_id(entry(st.units[u]), st.args, st.names, b, i, bi).unwrap().step,
    ) && body_value_id(entry(st.units[u]), st.args, st.names, b, i, bi).unwrap().node
        == b.body_nodes[bi] by {
        lemma_item_body(
            entry(st.units[u]),
            st.args,
            st.names,
            b,
            serve_key(u),
            serve_node(u),
            i,
            bi,
        );
    }
    assert(unit_member_clause(w, d, st, u)) by {
        lemma_serve_members(w, d, st, z, codec, u);
    }
    lemma_unit_named(w, d, st, u, serve_node(u));
}

/// A load unit's clauses.
pub proof fn lemma_load_unit_named(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    z: RunShape,
    codec: CodecId,
    u: int,
)
    requires
        load_at(w, d, st, z, codec, u),
        0 <= u < 8,
        keys_in_record(st),
        is_full(w.operator_graph),
        inputs_in(w, st),
    ensures
        unit_named(w, d, st, u, load_node(u)),
{
    lemma_load_unit_at(w, d, st, z, codec, u);
    lemma_load_keyed(codec, u);
    let b = plan_unit(d, st.plan, u).binding;
    assert(b == load_plan(codec).units[u].binding);
    assert forall|i: int, bi: int|
        #![trigger body_value_id(entry(st.units[u]), st.args, st.names, b, i, bi)]
        body_value_id(
            entry(st.units[u]),
            st.args,
            st.names,
            b,
            i,
            bi,
        ) is Some implies st.steps.contains(
        body_value_id(entry(st.units[u]), st.args, st.names, b, i, bi).unwrap().step,
    ) && body_value_id(entry(st.units[u]), st.args, st.names, b, i, bi).unwrap().node
        == b.body_nodes[bi] by {
        lemma_load_body(
            entry(st.units[u]),
            st.args,
            st.names,
            b,
            load_part(u),
            load_node(u),
            i,
            bi,
        );
    }
    assert(unit_member_clause(w, d, st, u)) by {
        lemma_load_members(w, d, st, z, codec, u);
    }
    lemma_unit_named(w, d, st, u, load_node(u));
}

// ---------------------------------------------------------------- A record's names
/// Clause `unit_body_clause` of `invocation_names_ok`, from every unit's.
proof fn lemma_clause_body(w: EvaluationContext, d: Deployment, st: PlanInvocation)
    requires
        forall|u: int| 0 <= u < st.units.len() ==> #[trigger] unit_body_clause(w, d, st, u),
    ensures
        forall|u: int, i: int, bi: int|
            #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
            0 <= u < st.units.len() && 0 <= i < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= bi < contract_of(d, st.plan, u).body.len() ==> match body_value_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i,
                bi,
            ) {
                Some(id) => st.steps.contains(id.step) && instantiated(
                    w.operator_graph,
                    w.step_graph,
                    id,
                ) && !is_pad(w.operator_graph, w.step_graph, id.step),
                None => false,
            },
{
    reveal(unit_body_clause);
    assert forall|u: int, i: int, bi: int|
        #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() implies match body_value_id(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding,
        i,
        bi,
    ) {
        Some(id) => st.steps.contains(id.step) && instantiated(w.operator_graph, w.step_graph, id)
            && !is_pad(w.operator_graph, w.step_graph, id.step),
        None => false,
    } by {
        assert(unit_body_clause(w, d, st, u));
    }
}

/// Clause `unit_member_clause` of `invocation_names_ok`, from every unit's.
proof fn lemma_clause_member(w: EvaluationContext, d: Deployment, st: PlanInvocation)
    requires
        forall|u: int| 0 <= u < st.units.len() ==> #[trigger] unit_member_clause(w, d, st, u),
    ensures
        forall|u: int, i: int, p: int, j: int|
            #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
            0 <= u < st.units.len() && 0 <= i < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u).inputs[p],
                i,
            ) ==> member_in(
                w,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.args,
                st.names,
                entry(st.units[u]),
                i,
                p,
                j,
            ),
{
    reveal(unit_member_clause);
    assert forall|u: int, i: int, p: int, j: int|
        #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u).inputs[p],
            i,
        ) implies member_in(
        w,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.args,
        st.names,
        entry(st.units[u]),
        i,
        p,
        j,
    ) by {
        assert(unit_member_clause(w, d, st, u));
    }
}

/// Clause `unit_zero_clause` of `invocation_names_ok`, from every unit's.
proof fn lemma_clause_zero(w: EvaluationContext, d: Deployment, st: PlanInvocation)
    requires
        forall|u: int| 0 <= u < st.units.len() ==> #[trigger] unit_zero_clause(w, d, st, u),
    ensures
        forall|u: int, p: int|
            0 <= u < st.units.len() && 0 <= p < contract_of(d, st.plan, u).inputs.len()
                ==> zeros_are_padding(
                w,
                #[trigger] contract_of(d, st.plan, u).inputs[p],
                plan_unit(d, st.plan, u).binding.inputs[p],
                st.args,
                st.names,
                entry(st.units[u]),
            ),
{
    reveal(unit_zero_clause);
    assert forall|u: int, p: int|
        0 <= u < st.units.len() && 0 <= p < contract_of(
            d,
            st.plan,
            u,
        ).inputs.len() implies zeros_are_padding(
        w,
        #[trigger] contract_of(d, st.plan, u).inputs[p],
        plan_unit(d, st.plan, u).binding.inputs[p],
        st.args,
        st.names,
        entry(st.units[u]),
    ) by {
        assert(unit_zero_clause(w, d, st, u));
    }
}

/// Clause `unit_exact_clause` of `invocation_names_ok`, from every unit's.
proof fn lemma_clause_exact(w: EvaluationContext, d: Deployment, st: PlanInvocation)
    requires
        forall|u: int| 0 <= u < st.units.len() ==> #[trigger] unit_exact_clause(w, d, st, u),
    ensures
        forall|u: int, i: int, bi: int, a: int|
            0 <= u < st.units.len() && 0 <= i < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
                d,
                st.plan,
                u,
            ).body[bi].args.len() ==> #[trigger] members_exact(
                w,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.args,
                st.names,
                entry(st.units[u]),
                i,
                bi,
                a,
            ),
{
    reveal(unit_exact_clause);
    assert forall|u: int, i: int, bi: int, a: int|
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
            d,
            st.plan,
            u,
        ).body[bi].args.len() implies #[trigger] members_exact(
        w,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.args,
        st.names,
        entry(st.units[u]),
        i,
        bi,
        a,
    ) by {
        assert(unit_exact_clause(w, d, st, u));
    }
}

/// Clause `unit_distinct_clause` of `invocation_names_ok`, from every unit's.
proof fn lemma_clause_distinct(w: EvaluationContext, d: Deployment, st: PlanInvocation)
    requires
        forall|u: int| 0 <= u < st.units.len() ==> #[trigger] unit_distinct_clause(w, d, st, u),
    ensures
        forall|u: int, i1: int, i2: int|
            0 <= u < st.units.len() && 0 <= i1 < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= i2 < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && i1
                != i2 ==> #[trigger] item_step(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i1,
            ) != #[trigger] item_step(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i2,
            ),
{
    reveal(unit_distinct_clause);
    assert forall|u: int, i1: int, i2: int|
        0 <= u < st.units.len() && 0 <= i1 < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= i2 < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)) && i1
            != i2 implies #[trigger] item_step(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding,
        i1,
    ) != #[trigger] item_step(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding,
        i2,
    ) by {
        assert(unit_distinct_clause(w, d, st, u));
    }
}

/// The no-double-definition clause of `invocation_names_ok`, from every unit's body node.
proof fn lemma_clause_defines(
    d: Deployment,
    st: PlanInvocation,
    node: spec_fn(int) -> Option<GraphNodeId>,
)
    requires
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] unit_defines_clause(d, st, u, node(u)),
        forall|u1: int, u2: int|
            0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] node(
                u1,
            ) is Some ==> node(u1) != #[trigger] node(u2),
    ensures
        forall|u1: int, u2: int, id: ValueId|
            0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] defines(
                contract_of(d, st.plan, u1),
                plan_unit(d, st.plan, u1).binding,
                st.units[u1],
                st.names,
                id,
            ) ==> !(#[trigger] defines(
                contract_of(d, st.plan, u2),
                plan_unit(d, st.plan, u2).binding,
                st.units[u2],
                st.names,
                id,
            )),
{
    reveal(unit_defines_clause);
    assert forall|u1: int, u2: int, id: ValueId|
        0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] defines(
            contract_of(d, st.plan, u1),
            plan_unit(d, st.plan, u1).binding,
            st.units[u1],
            st.names,
            id,
        ) implies !(#[trigger] defines(
        contract_of(d, st.plan, u2),
        plan_unit(d, st.plan, u2).binding,
        st.units[u2],
        st.names,
        id,
    )) by {
        assert(unit_defines_clause(d, st, u1, node(u1)));
        assert(unit_defines_clause(d, st, u2, node(u2)));
        if defines(
            contract_of(d, st.plan, u2),
            plan_unit(d, st.plan, u2).binding,
            st.units[u2],
            st.names,
            id,
        ) {
            assert(node(u1) == Some(id.node) && node(u2) == Some(id.node));
        }
    }
}

/// The clauses from every unit's: each unit's clauses and nodes, and the inputs clause.
proof fn lemma_names_from_units(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    node: spec_fn(int) -> Option<GraphNodeId>,
)
    requires
        forall|u: int| 0 <= u < st.units.len() ==> #[trigger] unit_named(w, d, st, u, node(u)),
        forall|u1: int, u2: int|
            0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] node(
                u1,
            ) is Some ==> node(u1) != #[trigger] node(u2),
        forall|id: ValueId, i: int, j: int|
            #![trigger instantiated(w.operator_graph, w.step_graph, id), input_ids(w.operator_graph, w.step_graph, id)[i][j]]
            instantiated(w.operator_graph, w.step_graph, id) && st.steps.contains(id.step) && 0 <= i
                < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j < input_ids(
                w.operator_graph,
                w.step_graph,
                id,
            )[i].len() ==> instantiated(
                w.operator_graph,
                w.step_graph,
                input_ids(w.operator_graph, w.step_graph, id)[i][j],
            ),
    ensures
        invocation_names_ok(w, d, st),
{
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_body_clause(
        w,
        d,
        st,
        u,
    ) by {
        assert(unit_named(w, d, st, u, node(u)));
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_member_clause(
        w,
        d,
        st,
        u,
    ) by {
        assert(unit_named(w, d, st, u, node(u)));
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_zero_clause(
        w,
        d,
        st,
        u,
    ) by {
        assert(unit_named(w, d, st, u, node(u)));
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_exact_clause(
        w,
        d,
        st,
        u,
    ) by {
        assert(unit_named(w, d, st, u, node(u)));
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_distinct_clause(
        w,
        d,
        st,
        u,
    ) by {
        assert(unit_named(w, d, st, u, node(u)));
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_defines_clause(
        d,
        st,
        u,
        node(u),
    ) by {
        assert(unit_named(w, d, st, u, node(u)));
    }
    lemma_clause_body(w, d, st);
    lemma_clause_member(w, d, st);
    lemma_clause_zero(w, d, st);
    lemma_clause_exact(w, d, st);
    lemma_clause_distinct(w, d, st);
    lemma_clause_defines(d, st, node);
}

/// What a serving record's names, steps and arguments give the units.
proof fn lemma_serve_record_at(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
    u: int,
)
    requires
        split_source_ok(g1, p),
        shape_ok(z),
        w.operator_graph == optimized_graph(d_split(g1, p, z, codec)),
        record_fits(d_split(g1, p, z, codec), st),
        st.plan == 1,
        serve_names_ok(w, st.names, z, st.args.ints[p_b()] as nat),
        0 <= u < st.units.len(),
    ensures
        serve_at(w, d_split(g1, p, z, codec), st, z, codec, u),
        st.units.len() <= 27,
{
    reveal(serve_ctx);
    let d = d_split(g1, p, z, codec);
    lemma_split_frames(g1, p, z, codec);
    lemma_serve_plan_units(codec);
    lemma_optimized_graph_full(g1, p, z, codec);
    lemma_serve_args(g1, p, z, codec, st.args);
    assert(d.plans[1].units == serve_plan(codec).units);
}

/// **A serving record's names are valid** (`invocation_names_ok`).
pub proof fn lemma_serve_record_names(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
)
    requires
        split_source_ok(g1, p),
        shape_ok(z),
        w.operator_graph == optimized_graph(d_split(g1, p, z, codec)),
        record_fits(d_split(g1, p, z, codec), st),
        st.plan == 1,
        serve_names_ok(w, st.names, z, st.args.ints[p_b()] as nat),
        keys_in_record(st),
        steps_staged(w, st),
    ensures
        invocation_names_ok(w, d_split(g1, p, z, codec), st),
{
    let d = d_split(g1, p, z, codec);
    lemma_optimized_graph_full(g1, p, z, codec);
    assert(inputs_in(w, st)) by {
        reveal(inputs_in);
        lemma_record_inputs(w, st);
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_named(
        w,
        d,
        st,
        u,
        serve_node(u),
    ) by {
        lemma_serve_record_at(w, g1, p, z, codec, st, u);
        lemma_serve_unit_named(w, d, st, z, codec, u);
    }
    if st.units.len() > 0 {
        lemma_serve_record_at(w, g1, p, z, codec, st, 0);
    }
    assert forall|u1: int, u2: int|
        0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] serve_node(
            u1,
        ) is Some implies serve_node(u1) != #[trigger] serve_node(u2) by {
        lemma_nodes_apart(u1, u2);
    }
    lemma_record_inputs(w, st);
    lemma_names_from_units(w, d, st, |u: int| serve_node(u));
}

/// What a load record's names, steps and arguments give the units.
proof fn lemma_load_record_at(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
    u: int,
)
    requires
        split_source_ok(g1, p),
        w.operator_graph == optimized_graph(d_split(g1, p, z, codec)),
        record_fits(d_split(g1, p, z, codec), st),
        st.plan == 0,
        load_names_ok(w, st.names, z),
        0 <= u < st.units.len(),
    ensures
        load_at(w, d_split(g1, p, z, codec), st, z, codec, u),
        st.units.len() <= 8,
{
    reveal(load_ctx);
    let d = d_split(g1, p, z, codec);
    lemma_split_frames(g1, p, z, codec);
    lemma_load_plan_units(codec);
    lemma_optimized_graph_full(g1, p, z, codec);
    lemma_load_args(g1, p, z, codec, st.args);
    assert(d.plans[0].units == load_plan(codec).units);
}

/// **A load record's names are valid** (`invocation_names_ok`).
pub proof fn lemma_load_record_names(
    w: EvaluationContext,
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
)
    requires
        split_source_ok(g1, p),
        w.operator_graph == optimized_graph(d_split(g1, p, z, codec)),
        record_fits(d_split(g1, p, z, codec), st),
        st.plan == 0,
        load_names_ok(w, st.names, z),
        keys_in_record(st),
        steps_staged(w, st),
    ensures
        invocation_names_ok(w, d_split(g1, p, z, codec), st),
{
    let d = d_split(g1, p, z, codec);
    lemma_optimized_graph_full(g1, p, z, codec);
    assert(inputs_in(w, st)) by {
        reveal(inputs_in);
        lemma_record_inputs(w, st);
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_named(
        w,
        d,
        st,
        u,
        load_node(u),
    ) by {
        lemma_load_record_at(w, g1, p, z, codec, st, u);
        lemma_load_unit_named(w, d, st, z, codec, u);
    }
    if st.units.len() > 0 {
        lemma_load_record_at(w, g1, p, z, codec, st, 0);
    }
    assert forall|u1: int, u2: int|
        0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] load_node(
            u1,
        ) is Some implies load_node(u1) != #[trigger] load_node(u2) by {
        lemma_nodes_apart(u1, u2);
    }
    lemma_record_inputs(w, st);
    lemma_names_from_units(w, d, st, |u: int| load_node(u));
}

} // verus!
