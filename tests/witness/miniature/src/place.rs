//! **The deployment as plan data gives it, and the step rule checked against it.** The op list has
//! one family, `MiniOp`: every op of the model, by its number, with the meaning and the acceptance
//! that `model` writes out.
//!
//! `lemma_mini_verified`: the deployment passes the startup check with its length facts.
//! `lemma_mini_rule_checked`: the rule `ArgmaxOne` was checked against it, for any plan data that
//! says it (`says_mini`). That there is such data is not shown: it holds vectors, which no proof
//! can build.
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::e2e_more::*;
use crate::model::*;
use crate::rule::*;
#[cfg(verus_keep_ghost)]
use crate::seal_t1::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::lemma_rule_checked;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{cert_den, GraphData, NodeData, OpKindData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::{links_at_bases, output_kept, output_unsliced, words_kept};
use coral_plan_ir::plugin::decode::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::specs::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::*;
use coral_plan_ir::plugin::links::*;
use coral_graph_ir::plugin::list::*;
use coral_graph_ir::plugin::op::*;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lens_ok, verified};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{request_map::lemma_no_kind_fits, step_rule::rule_checked};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_kinds_ok;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{
    LinksV, no_lookback_reads, closed_over_request_local, reads_parent, input_token_edge,
    output_computed, input_token_look_back_confined,
};

verus! {

// ---------------------------------------------------------------- The op list
/// The number that the model's lemmas take. Nothing they say depends on it.
pub open spec fn mini_tol() -> real {
    1real / 1000real
}

/// How many ops the model has.
pub const MINI_OPS: u64 = 11;

/// Every op of the model. Its one word is the op's number.
pub struct MiniOp;

impl Named for MiniOp {
    open spec fn id() -> Seq<char> {
        "coral-witness/miniature-op"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral-witness/miniature-op"
    }
}

impl OpSpec for MiniOp {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
    }

    /// These are many small operators in one, so the words say the class.
    open spec fn class(w: Seq<nat>) -> OpClass {
        if Self::kind(w) is Discrete {
            OpClass::Decision
        } else {
            OpClass::Rounded
        }
    }

    fn class_exec(w: &[u64]) -> (r: Option<OpClass>) {
        match Self::check(w)? {
            OpKind::Discrete => Some(OpClass::Decision),
            _ => Some(OpClass::Rounded),
        }
    }

    /// No list names a contract of these ops, so nothing reads it.
    fn meaning_exec() -> [u8; 32] {
        [0;32]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 1 && w[0] < MINI_OPS
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        b1_kind_of_op(OpId(w[0]))
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if Self::wf(w) {
            b1_exact(OpId(w[0]), ins)
        } else {
            None
        }
    }

    open spec fn decides(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        Self::wf(w) && b1_rel(mini_tol(), OpId(w[0]), ins, out)
    }

    /// Only the argmax makes a choice, and it accepts its exact result alone.
    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
        if Self::kind(w) is Discrete {
            reveal(b1_kind_of_op);
            assert(OpId(w[0]) == b1_op_argmax());
        }
    }

    /// It has no rule for the lengths, so the exec check would refuse the graph. `e2e_more` proves
    /// the lengths instead.
    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        let _ = (w, lens);
        None
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 1 || w[0] >= MINI_OPS {
            return None;
        }
        assert(attr_words(w@)[0] == w@[0]);
        proof {
            reveal(b1_kind_of_op);
        }
        if w[0] == 0 {
            Some(OpKind::ClientInput)
        } else if w[0] == 1 {
            Some(OpKind::Weight)
        } else if w[0] == 8 {
            Some(OpKind::Discrete)
        } else {
            Some(OpKind::Continuous)
        }
    }
}

/// The op families of the deployment.
pub type MiniOps = Cons<MiniOp, ()>;

// ---------------------------------------------------------------- The plan data
/// The op rows: row `i` is the op of number `i`.
pub open spec fn mini_ops(ops: Seq<RegisteredSpec>) -> bool {
    ops.len() == MINI_OPS && forall|i: int|
        0 <= i < ops.len() ==> (#[trigger] ops[i]).id@ == MiniOp::id() && attr_words(
            ops[i].attributes@,
        ) == seq![i as nat]
}

/// The decode rows: the one step rule, which takes no words.
pub open spec fn mini_decode(specs: Seq<RegisteredSpec>) -> bool {
    specs.len() == 1 && specs[0].id@ == ArgmaxOne::id() && attr_words(specs[0].attributes@)
        == Seq::<nat>::empty()
}

/// **`dd` is plan data of this deployment, with these rows.**
pub open spec fn says_mini(dd: DeploymentData) -> bool {
    dd.den() == b1_deployment() && mini_ops(dd.policy.ops@) && mini_decode(dd.policy.decode@)
}

/// The policy that the rows give is the model's.
proof fn lemma_mini_policy(ops: Seq<RegisteredSpec>)
    requires
        mini_ops(ops),
    ensures
        operator_semantics_of::<MiniOps>(ops) == b1_policy_eps(mini_tol()),
{
    reveal(operator_semantics_of);
    reveal(b1_policy_eps);
    reveal(b1_kind_of_op);
    let (a, b) = (operator_semantics_of::<MiniOps>(ops), b1_policy_eps(mini_tol()));
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor| #[trigger]
        (a.rel)(op, ins, out) == (b.rel)(op, ins, out) by {
        assert(op == OpId(op.0));
        if op.0 < ops.len() {
            assert(ops[op.0 as int].id@ == MiniOp::id() && attr_words(ops[op.0 as int].attributes@)
                == seq![op.0]);
        } else {
            lemma_no_mini_op(op, ins);
        }
    }
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>| #[trigger]
        (a.exact)(op, ins) == (b.exact)(op, ins) by {
        assert(op == OpId(op.0));
        if op.0 < ops.len() {
            assert(ops[op.0 as int].id@ == MiniOp::id() && attr_words(ops[op.0 as int].attributes@)
                == seq![op.0]);
        } else {
            lemma_no_mini_op(op, ins);
        }
    }
    assert(a.rel =~= b.rel);
    assert(a.exact =~= b.exact);
}

/// A number past the list is no op.
proof fn lemma_no_mini_op(op: OpId, ins: Seq<Seq<Tensor>>)
    requires
        op.0 >= MINI_OPS,
    ensures
        b1_exact(op, ins) is None,
{
    reveal(b1_exact);
}

// ---------------------------------------------------------------- The rule's place
/// An input of a node: over edge 0 from a node of a serving stage that is not the token, or over
/// the load edge from the load stage.
proof fn lemma_mini_input(n: GraphNodeId, i: int)
    requires
        b1_reference_graph().nodes.contains_key(n),
        0 <= i < b1_reference_graph().nodes[n].inputs.len(),
    ensures
        ({
            let inp = b1_reference_graph().nodes[n].inputs[i];
            let b = inp.source.base;
            &&& !b1_in_load(n.base) && inp.source.sub == 0 && b < 14
            &&& if b1_in_load(b) {
                inp.window == (DepWindow {
                    edge: EdgeId(1),
                    lo: 1,
                    hi: Some(2nat),
                    pick: Pick::Each,
                })
            } else {
                inp.window.edge == EdgeId(0) && inp.window.lo == 0 && inp.window.pick is Each
            }
        }),
{
    reveal(b1_node_of);
    lemma_b1_reference_graph_node(n);
}

/// Every kind of step has its stage, and no step reads the token before it.
proof fn lemma_mini_stages()
    ensures
        stages_ok(b1_reference_graph(), argmax_links()),
        windows_ok(b1_reference_graph(), argmax_links()),
        device_feed_ok(b1_reference_graph(), argmax_links()),
{
    let (g, l) = (b1_reference_graph(), argmax_links());
    assert forall|st: StageId| !#[trigger] reads_back(g, l, st) by {
        reveal(reads_back);
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() implies !reads_parent(
            g.nodes[n].inputs[i],
            l,
        ) by {
            lemma_mini_input(n, i);
        }
    }
    lemma_b1_reference_graph_stage(StageId(0), l.input_node);
    lemma_b1_reference_graph_stage(StageId(1), l.input_node);
    reveal(stages_ok);
    assert(windows_ok(g, l)) by {
        reveal(windows_ok);
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            in_rule_stage(g, l, n) && g.nodes.contains_key(n) && 0 <= i
                < g.nodes[n].inputs.len() implies window_ok(g.nodes[n].inputs[i], l) by {
            lemma_mini_input(n, i);
        }
    }
    reveal(device_feed_ok);
}

/// The one client leaf is the row's.
proof fn lemma_mini_leaves()
    ensures
        leaves_covered(b1_reference_graph(), argmax_links()),
        local_leaves_stay(b1_reference_graph(), argmax_links()),
{
    let (g, l) = (b1_reference_graph(), argmax_links());
    assert(leaves_covered(g, l)) by {
        reveal(leaves_covered);
        reveal(LinksV::names);
        reveal(b1_node_of);
        reveal(b1_kind_of_op);
        lemma_b1_reference_graph_node(l.input_node);
        lemma_b1_reference_graph_kind(b1_op_in());
        assert forall|n: GraphNodeId| #[trigger] is_client_leaf(g, n) implies n == l.input_node by {
            lemma_b1_reference_graph_node(n);
            lemma_b1_reference_graph_kind(g.nodes[n].op);
        }
    }
    // No node reads the output.
    let t = ISet::<GraphNodeId>::empty().insert(l.output);
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() implies !t.contains(
        g.nodes[n].inputs[i].source,
    ) by {
        lemma_mini_input(n, i);
    }
    assert(closed_over_request_local(g, l, t)) by {
        reveal(closed_over_request_local);
    }
    assert(no_lookback_reads(g, l, t)) by {
        reveal(no_lookback_reads);
    }
    reveal(local_leaves_stay);
}

/// The weights and the table are nodes of the load stage alone, and are read over the load edge
/// alone.
proof fn lemma_mini_weights()
    ensures
        weights_loaded(b1_reference_graph(), argmax_links()),
{
    let (g, l) = (b1_reference_graph(), argmax_links());
    assert(load_stage_ok(g, l)) by {
        reveal(load_stage_ok);
        reveal(b1_node_of);
        reveal(b1_kind_of_op);
        lemma_b1_reference_graph_stage(StageId(2), l.input_node);
        assert forall|n: GraphNodeId| #[trigger]
            g.nodes.contains_key(n) && kind_of(g, g.nodes[n].op) == Some(
                OpKind::Weight,
            ) implies g.stages[l.load_stage].contains(n) by {
            lemma_b1_reference_graph_node(n);
            lemma_b1_reference_graph_kind(g.nodes[n].op);
            lemma_b1_reference_graph_stage(StageId(2), n);
        }
        assert forall|n: GraphNodeId| #[trigger]
            g.stages[l.load_stage].contains(n) implies !is_client_leaf(g, n) && !in_rule_stage(
            g,
            l,
            n,
        ) by {
            lemma_b1_reference_graph_stage(StageId(2), n);
            lemma_b1_reference_graph_stage(StageId(0), n);
            lemma_b1_reference_graph_stage(StageId(1), n);
            lemma_b1_reference_graph_node(n);
            lemma_b1_reference_graph_kind(g.nodes[n].op);
        }
    }
    reveal(weights_loaded);
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() implies load_input_ok(
        g.nodes[n].inputs[i],
        l,
        g.stages[l.load_stage].contains(n),
        g.stages[l.load_stage].contains(g.nodes[n].inputs[i].source),
    ) by {
        lemma_mini_input(n, i);
        lemma_b1_reference_graph_stage(StageId(2), n);
        lemma_b1_reference_graph_stage(StageId(2), g.nodes[n].inputs[i].source);
    }
}

/// **The rule's place fits the model graph**, and the certificate leaves its output node as it is.
pub proof fn lemma_mini_place()
    ensures
        links_ok(b1_reference_graph(), argmax_links()),
        links_at_bases(argmax_links()),
        rewrite_of(b1_cert(), argmax_links().output) is Identity,
        output_unsliced(b1_reference_graph(), b1_cert(), argmax_links()),
        words_kept(b1_reference_graph(), b1_cert(), argmax_links()),
{
    lemma_mini_stages();
    lemma_mini_leaves();
    lemma_mini_weights();
    assert(output_computed(b1_reference_graph(), argmax_links())) by {
        reveal(b1_node_of);
        reveal(b1_kind_of_op);
        lemma_b1_reference_graph_node(argmax_links().output);
        lemma_b1_reference_graph_kind(b1_reference_graph().nodes[argmax_links().output].op);
    }
    assert(input_token_look_back_confined(b1_reference_graph(), argmax_links())) by {
        reveal(input_token_look_back_confined);
        let (g, l) = (b1_reference_graph(), argmax_links());
        assert forall|st: StageId, e: EdgeId|
            (st == l.input_stage || l.input_first && st == l.first_stage || l.fed && st == l.stage)
                && #[trigger] stage_looks_back(g, st, e) implies input_token_edge(g, l, e) by {
            let (n, i) = choose|n: GraphNodeId, i: int|
                #![trigger g.nodes[n].inputs[i]]
                g.stages[st].contains(n) && g.nodes.contains_key(n) && 0 <= i
                    < g.nodes[n].inputs.len() && looks_back(g.nodes[n].inputs[i])
                    && g.nodes[n].inputs[i].window.edge == e;
            lemma_mini_input(n, i);
        }
    }
    assert(aux_input_kinds_ok(b1_reference_graph(), argmax_links())) by {
        let g = b1_reference_graph();
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i
                < g.nodes[n].inputs.len() implies g.nodes[n].inputs[i].window.pick is Each by {
            lemma_mini_input(n, i);
        }
        lemma_no_kind_fits(g, argmax_links());
    }
    // The rule keeps no edge.
    reveal(keeps_values);
    reveal(links_ok);
    reveal(links_at_bases);
    reveal(words_kept);
    lemma_b1_cert_rewrites(argmax_links().output);
    assert(output_unsliced(b1_reference_graph(), b1_cert(), argmax_links())) by {
        reveal(output_unsliced);
        let g = b1_reference_graph();
        assert forall|c: GraphNodeId, i: int|
            #![trigger partition_ops_of(g, b1_cert(), c), g.nodes[c].inputs[i]]
            g.nodes.contains_key(c) && 0 <= i
                < g.nodes[c].inputs.len() implies g.nodes[c].inputs[i].source
            != argmax_links().output by {
            lemma_mini_input(c, i);
        }
    }
}

// ---------------------------------------------------------------- The checks
/// The plan data's node 14 is the argmax, of one element.
proof fn lemma_mini_output(dd: DeploymentData)
    requires
        says_mini(dd),
    ensures
        puts_out_one(dd),
{
    reveal(GraphData::den);
    reveal(b1_node_of);
    reveal(b1_kind_of_op);
    reveal(b1_width_of);
    lemma_b1_deployment();
    lemma_b1_reference_graph_lens();
    let (g, n) = (dd.reference_graph, b1_nid(14));
    assert(g.den() == b1_reference_graph());
    lemma_b1_reference_graph_node(n);
    assert(g.den().nodes.contains_key(n) && g.den().nodes[n] == g.nodes@[14].den());
    let op = g.nodes@[14].op;
    assert(OpId(op as nat) == b1_op_argmax());
    lemma_b1_reference_graph_kind(b1_op_argmax());
    assert(g.den().kinds.contains_key(OpId(op as nat)) && g.den().kinds[OpId(op as nat)]
        == g.kinds@[op as int].den());
    let v = ValueId { step: StepId(0), node: n };
    assert((g.den().lens)(v) == (b1_reference_graph().lens)(v));
}

/// Every decode row of the plan data fits, and the op list has one id.
proof fn lemma_mini_decode(dd: DeploymentData)
    requires
        says_mini(dd),
    ensures
        decode_ok::<MiniOps, Cons<ArgmaxOne, ()>>(dd),
        ids_distinct::<MiniOps>(),
{
    lemma_mini_place();
    lemma_mini_output(dd);
    lemma_b1_deployment();
    assert(dd.reference_graph.den() == b1_reference_graph() && cert_den(dd.cert@) == b1_cert());
    assert(decode_spec_ok::<MiniOps, Cons<ArgmaxOne, ()>>(dd, 0));
    reveal(decode_ok);
    reveal(ids_distinct);
}

/// **The deployment passes the startup check, with the lengths that serving asks for.**
pub proof fn lemma_mini_verified()
    ensures
        verified(b1_deployment(), b1_pe(mini_tol())),
{
    let (d, pe) = (b1_deployment(), b1_pe(mini_tol()));
    lemma_b1_static_premises(mini_tol());
    lemma_b1_deployment();
    assert(d.reference_graph.padding.pad is None) by {
        reveal(b1_reference_graph);
    }
    assert(lens_ok(d, pe)) by {
        reveal(lens_ok);
        assert forall|step_graph: StepGraph| #[trigger]
            exact_lens_ok(pe.policy, d.reference_graph, step_graph) by {
            lemma_b1_exact_lens_at(mini_tol(), step_graph);
        }
        assert forall|step_graph: StepGraph| #[trigger]
            pad_slices_ok(pe.policy, d.reference_graph, d.cert, step_graph) by {
            lemma_b1_pad_slices_at(mini_tol(), step_graph);
        }
    }
}

/// **The step rule was checked against the deployment**, for any plan data that says it.
pub proof fn lemma_mini_rule_checked(dd: DeploymentData)
    requires
        says_mini(dd),
    ensures
        rule_checked::<MiniOps, ArgmaxOne>(b1_deployment(), b1_pe(mini_tol()), ArgmaxOne),
{
    lemma_mini_decode(dd);
    lemma_mini_policy(dd.policy.ops@);
    lemma_b1_static_premises(mini_tol());
    assert(ArgmaxOne::id() == dd.policy.decode@[0].id@);
    lemma_rule_checked::<MiniOps, ArgmaxOne, _, Cons<ArgmaxOne, ()>>(
        b1_deployment(),
        b1_pe(mini_tol()),
        dd,
        0,
        ArgmaxOne,
    );
}

} // verus!
