//! Names at the concrete records: what each unit's item, port members and body values name at
//! `b1_args(s)` / `b1_names(s)` over the miniature's step graph, so that `invocations_names_ok`
//! holds on the two runs (`run_names.rs`).
//!
//! Items are keyed `(0, pos)` (the load step's `(-1, 0)`); current-step targets name the step
//! itself, load-step targets the load step 0, and the KV window target the prefill step then the
//! step itself. A port then holds exactly its graph input's window
//! (`lemma_b1_port_members_are_window`), which gives `members_exact` for every unit
//! (`lemma_b1_members_one`, and the fused unit's two body nodes in `lemma_b1_members_fused`).
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::run::*;
use crate::chains::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::optimized_graph::*;
use crate::layout::*;
use crate::model::*;
use crate::plans::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

/// The one item and the one member: the constant 1.
pub proof fn lemma_b1_one_eval(m: Mem, args: Args, pt: Point)
    ensures
        eval_affine(m, args, pt, b1_one()) == Some(1int),
{
    lemma_b1_const_eval(m, args, pt, 1);
}

/// The position term at step `s`'s arguments.
pub proof fn lemma_b1_pos_eval(m: Mem, s: nat, pt: Point)
    ensures
        eval_affine(m, b1_args(s), pt, aff(b1_pos_lin(), Seq::empty())) == Some(b1_pos(s)),
{
    lemma_b1_args(s);
    let ts = b1_pos_lin().terms;
    assert(ts.len() == 1 && ts[0] == (1int, Var::Param(b1_p_pos())));
    assert(sum_terms(b1_args(s), pt, ts, 0) == Some(0int));
    assert(var_val(b1_args(s), pt, ts[0].1) == Some(b1_pos(s)));
    assert(sum_terms(b1_args(s), pt, ts, 1) == Some(b1_pos(s)));
}

/// At step `s >= 1`, an item keyed `(0, pos)` runs step `s`, and a current-step target names step
/// `s`'s value of its node (the load step 0 names only the load key).
pub proof fn lemma_b1_cur(m: Mem, s: nat, b: Binding, node: GraphNodeId, i: int, j: int)
    requires
        1 <= s,
    ensures
        member_id(m, b1_args(s), b1_names(s), b1_t_cur(node), i, j) == Some(
            ValueId { step: StepId(s), node },
        ),
        (b.item_group == b1_item_group() && b.item_index == b1_item_index()) ==> item_step(
            m,
            b1_args(s),
            b1_names(s),
            b,
            i,
        ) == Some(StepId(s)),
{
    lemma_b1_names(s);
    lemma_b1_t_cur(node);
    lemma_b1_const_eval(m, b1_args(s), seq![i, j], 0);
    lemma_b1_pos_eval(m, s, seq![i, j]);
    lemma_b1_const_eval(m, b1_args(s), seq![i], 0);
    lemma_b1_pos_eval(m, s, seq![i]);
}

/// At any step, a load-step target names the load step's value of its node.
pub proof fn lemma_b1_load_id(m: Mem, s: nat, node: GraphNodeId, i: int, j: int)
    ensures
        member_id(m, b1_args(s), b1_names(s), b1_t_load(node), i, j) == Some(
            ValueId { step: StepId(0), node },
        ),
{
    lemma_b1_names(s);
    lemma_b1_t_load(node);
    lemma_b1_const_eval(m, b1_args(s), seq![i, j], b1_load_key().group);
    lemma_b1_const_eval(m, b1_args(s), seq![i, j], 0);
}

/// The step a dense unit's item runs: the load step for a load-keyed unit (`ld`), step `s`
/// otherwise.
pub open spec fn b1_item_run(s: nat, ld: bool) -> StepId {
    if ld {
        StepId(0)
    } else {
        StepId(s)
    }
}

/// A dense unit's item key affines.
pub open spec fn b1_keyed(b: Binding, ld: bool) -> bool {
    &&& b.item_group == (if ld {
        b1_load_group()
    } else {
        b1_item_group()
    })
    &&& b.item_index == (if ld {
        b1_load_index()
    } else {
        b1_item_index()
    })
}

/// The step a dense unit's item runs, and its key affines read no point dimension past the item.
pub proof fn lemma_b1_item(m: Mem, s: nat, b: Binding, ld: bool, i: int)
    requires
        ld || 1 <= s,
        b1_keyed(b, ld),
    ensures
        item_step(m, b1_args(s), b1_names(s), b, i) == Some(b1_item_run(s, ld)),
        affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1),
{
    lemma_b1_item_affines();
    if ld {
        lemma_b1_names(s);
        lemma_b1_const_eval(m, b1_args(s), seq![i], b1_load_key().group);
        lemma_b1_const_eval(m, b1_args(s), seq![i], 0);
        assert(b1_load_group().linear.terms.len() == 0 && b1_load_index().linear.terms.len() == 0);
    } else {
        lemma_b1_cur(m, s, b, b1_n_tok(), i, 0);
    }
}

/// Member `j` of a decode step's KV window: the prefill step's value (step 1), then the running
/// step's.
pub proof fn lemma_b1_window_id(m: Mem, step: nat, node: GraphNodeId, i: int, j: int)
    requires
        step >= 2,
        0 <= j <= b1_pos(step),
    ensures
        member_id(m, b1_args(step), b1_names(step), b1_t_window(node), i, j) == Some(
            ValueId {
                step: if j == 0 {
                    StepId(1)
                } else {
                    StepId(step)
                },
                node,
            },
        ),
{
    let (args, pt) = (b1_args(step), seq![i, j]);
    lemma_b1_t_window(node);
    lemma_b1_eval_aff(m, args, pt, b1_konst(0));
    lemma_b1_const_eval(m, args, pt, 0);
    lemma_b1_eval_aff(m, args, pt, lin(0, seq![(1int, dim(1))]));
    lemma_b1_eval_dim1(args, pt);
    lemma_b1_names(step);
}

/// The window port's member count.
pub proof fn lemma_b1_kv_count(m: Mem, step: nat, i: int)
    ensures
        eval_affine(m, b1_args(step), seq![i], b1_kv_members()) == Some(1 + b1_pos(step)),
{
    lemma_b1_eval_aff(m, b1_args(step), seq![i], lin(1, seq![(1int, Var::Param(b1_p_pos()))]));
    lemma_b1_eval_pos(step, seq![i]);
}

/// Body node `n` computes contract body node `x` from the ports, port `a` feeding operand `a`.
#[verifier::opaque]
pub open spec fn b1_node_reads_ports(
    k: KernelContract,
    b: Binding,
    n: GraphNodeId,
    x: BodyNode,
) -> bool {
    let nd = b1_optimized_graph_node(n);
    &&& b1_optimized_graph_id(n)
    &&& nd.op == x.op && x.op.0 < b1_n_ops()
    &&& b1_kind_of_op(x.op) is Continuous || b1_kind_of_op(x.op) is Discrete
    &&& nd.inputs.len() == x.args.len()
    &&& forall|a: int|
        #![trigger x.args[a]]
        0 <= a < x.args.len() ==> x.args[a] == Operand::Input(a as nat) && a < k.inputs.len()
            && nd.inputs[a].source == b.inputs[a].node
}

/// Port `p` at target `t` holds graph input `inp` at step `s`: one current-step member, one
/// load-step member, or the KV window of a decode step.
pub open spec fn b1_port_reads(p: Port, t: TargetName, inp: Input, s: nat) -> bool {
    &&& p.pin.get() is None
    &&& {
        ||| p.members == b1_one() && t == b1_t_cur(t.node) && inp == b1_cur(t.node)
        ||| p.members == b1_one() && t == b1_t_load(t.node) && inp == b1_load(t.node)
        ||| p.members == b1_kv_members() && t == b1_t_window(t.node) && inp == b1_prefix(t.node)
            && s >= 2
    }
}

/// Such a port's members are exactly the input's window, in order.
// verus-lint: allow(spinoff-prover-cap): rlimit 736594 -> 193369 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_port_members_are_window(m: Mem, s: nat, p: Port, t: TargetName, inp: Input)
    requires
        1 <= s < 4,
        b1_port_reads(p, t, inp, s),
    ensures
        member_count(m, b1_args(s), p, 0) == window_steps(
            b1_step_graph(),
            StepId(s),
            inp.window,
        ).len(),
        forall|j: int|
            0 <= j < window_steps(b1_step_graph(), StepId(s), inp.window).len()
                ==> #[trigger] member_id(m, b1_args(s), b1_names(s), t, 0, j) == Some(
                ValueId {
                    step: window_steps(b1_step_graph(), StepId(s), inp.window)[j],
                    node: inp.source,
                },
            ),
{
    // Hidden: 231,031 with it, 282,509 without (dearest of four seeds).
    hide(window_steps);
    hide(member_id);
    hide(eval_affine);
    lemma_no_pin();
    let args = b1_args(s);
    let n = t.node;
    lemma_b1_one_eval(m, args, seq![0int]);
    if p.members == b1_one() && t == b1_t_cur(n) && inp == b1_cur(n) {
        lemma_b1_win_cur(s, n);
        lemma_b1_cur(m, s, b1_bind_fused(), n, 0, 0);
    } else if p.members == b1_one() && t == b1_t_load(n) && inp == b1_load(n) {
        lemma_b1_win_load(s, n);
        lemma_b1_load_id(m, s, n, 0, 0);
    } else {
        lemma_b1_win_prefix(s, n);
        lemma_b1_kv_count(m, s, 0);
        lemma_b1_window_id(m, s, n, 0, 0);
        lemma_b1_window_id(m, s, n, 0, 1);
    }
}

/// The clauses of `binding_ok` that read the optimized graph through the names.
#[verifier::opaque]
pub open spec fn b1_bind_members(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    let n = item_count(m, args, k);
    &&& forall|i: int, bi: int, a: int|
        0 <= i < n && 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
            ==> #[trigger] members_exact(w, k, b, args, names, m, i, bi, a)
    &&& forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, b, i, bi)]
        0 <= i < n && 0 <= bi < k.body.len() ==> match body_value_id(m, args, names, b, i, bi) {
            Some(id) => instantiated(w.operator_graph, w.step_graph, id),
            None => false,
        }
}

/// The nodes prefill (step 1) and the decode steps (2 and 3) run.
pub open spec fn b1_runs(s: nat, n: GraphNodeId) -> bool {
    b1_optimized_graph_id(n) && if s == 1 {
        b1_in_prefill(n.base)
    } else {
        b1_in_decode(n.base)
    }
}

/// Such a node is instantiated in its step.
pub proof fn lemma_b1_inst(w: EvaluationContext, s: nat, n: GraphNodeId)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        1 <= s < 4,
        b1_runs(s, n),
    ensures
        instantiated(w.operator_graph, w.step_graph, ValueId { step: StepId(s), node: n }),
{
    reveal(b1_optimized_graph_shape);
    assert(w.step_graph.steps[s as int].stage == if s == 1 {
        b1_stage_prefill()
    } else {
        b1_stage_decode()
    });
}

/// A unit of one body node that reads its ports in order: every port holds its input's window, and
/// the node runs in the step.
// verus-lint: allow(spinoff-prover-cap): rlimit 1135964 -> 348299 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_members_one(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    s: nat,
    m: Mem,
)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        1 <= s < 4,
        k.items == b1_one(),
        b.item_group == b1_item_group() && b.item_index == b1_item_index(),
        k.body.len() == 1 && b.body_nodes.len() == 1,
        b1_node_reads_ports(k, b, b.body_nodes[0], k.body[0]),
        b1_runs(s, b.body_nodes[0]),
        forall|a: int|
            #![trigger b.inputs[a]]
            0 <= a < k.body[0].args.len() ==> b1_port_reads(
                k.inputs[a],
                b.inputs[a],
                b1_optimized_graph_node(b.body_nodes[0]).inputs[a],
                s,
            ),
    ensures
        b1_bind_members(w, k, b, b1_args(s), b1_names(s), m),
{
    hide(window_steps);
    hide(member_id);
    hide(member_count);
    hide(eval_affine);
    hide(item_step);
    hide(instantiated);
    hide(b1_port_reads);
    hide(b1_optimized_graph_id);
    reveal(b1_node_reads_ports);
    reveal(b1_bind_members);
    let (args, names, n) = (b1_args(s), b1_names(s), b.body_nodes[0]);
    lemma_b1_one_eval(m, args, Seq::empty());
    lemma_b1_cur(m, s, b, n, 0, 0);
    lemma_b1_optimized_graph_at(w.operator_graph, n);
    lemma_b1_inst(w, s, n);
    assert forall|i: int, bi: int, a: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a
            < k.body[bi].args.len() implies #[trigger] members_exact(
        w,
        k,
        b,
        args,
        names,
        m,
        i,
        bi,
        a,
    ) by {
        assert(i == 0 && bi == 0);
        assert(k.body[0].args[a] == Operand::Input(a as nat));
        lemma_b1_port_members_are_window(
            m,
            s,
            k.inputs[a],
            b.inputs[a],
            b1_optimized_graph_node(n).inputs[a],
        );
    }
}

/// The fused unit as data: its ports hold the add's two inputs, and its two body nodes run in every
/// decode step.
pub proof fn lemma_b1_fused_ports_read(s: nat)
    requires
        2 <= s < 4,
    ensures
        b1_k_fused().body.len() == 2 && b1_k_fused().body[0].args == seq![
            Operand::Input(0),
            Operand::Input(1),
        ],
        b1_k_fused().body[1].args == seq![Operand::Body(0)],
        b1_bind_fused().body_nodes[0] == b1_n_add() && b1_bind_fused().body_nodes[1] == b1_n_act(),
        b1_bind_fused().item_group == b1_item_group() && b1_bind_fused().item_index
            == b1_item_index(),
        b1_port_reads(
            b1_k_fused().inputs[0],
            b1_bind_fused().inputs[0],
            b1_optimized_graph_node(b1_n_add()).inputs[0],
            s,
        ),
        b1_port_reads(
            b1_k_fused().inputs[1],
            b1_bind_fused().inputs[1],
            b1_optimized_graph_node(b1_n_add()).inputs[1],
            s,
        ),
        b1_runs(s, b1_n_add()) && b1_runs(s, b1_n_act()),
{
    reveal(b1_node_of);
    lemma_no_pin();
    reveal(b1_optimized_graph_node);
    lemma_b1_k_fused();
    lemma_b1_t_cur(b1_n_tok());
    lemma_b1_t_cur(b1_n_attn());
}

/// An operand read from a port gets the port's window, for any contract of one item.
pub proof fn lemma_b1_operand_gets_port_window(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    s: nat,
    m: Mem,
    bi: int,
    a: int,
    inp: Input,
)
    requires
        w.step_graph == b1_step_graph(),
        1 <= s < 4,
        a >= 0,
        k.body[bi].args[a] == Operand::Input(a as nat),
        w.operator_graph.nodes[b.body_nodes[bi]].inputs[a] == inp,
        item_step(m, b1_args(s), b1_names(s), b, 0) == Some(StepId(s)),
        b1_port_reads(k.inputs[a], b.inputs[a], inp, s),
    ensures
        members_exact(w, k, b, b1_args(s), b1_names(s), m, 0, bi, a),
{
    lemma_b1_port_members_are_window(m, s, k.inputs[a], b.inputs[a], inp);
}

/// Operand `a` of the add, as data.
pub proof fn lemma_b1_fused_add_operand(s: nat, a: int)
    requires
        2 <= s < 4,
        0 <= a < 2,
    ensures
        b1_k_fused().body[0].args[a] == Operand::Input(a as nat),
        b1_bind_fused().body_nodes[0] == b1_n_add(),
        b1_bind_fused().item_group == b1_item_group() && b1_bind_fused().item_index
            == b1_item_index(),
        b1_port_reads(
            b1_k_fused().inputs[a],
            b1_bind_fused().inputs[a],
            b1_optimized_graph_node(b1_n_add()).inputs[a],
            s,
        ),
{
    lemma_b1_fused_ports_read(s);
    if a == 0 {
    } else {
        assert(a == 1);
    }
}

/// The add's operands are the ports' windows.
pub proof fn lemma_b1_fused_exact_add(w: EvaluationContext, s: nat, m: Mem, a: int)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= s < 4,
        0 <= a < 2,
    ensures
        members_exact(w, b1_k_fused(), b1_bind_fused(), b1_args(s), b1_names(s), m, 0, 0, a),
{
    let (k, b) = (b1_k_fused(), b1_bind_fused());
    lemma_b1_fused_add_operand(s, a);
    lemma_b1_cur(m, s, b, b1_n_add(), 0, 0);
    lemma_b1_optimized_graph_at(w.operator_graph, b1_n_add());
    lemma_b1_operand_gets_port_window(
        w,
        k,
        b,
        s,
        m,
        0,
        a,
        b1_optimized_graph_node(b1_n_add()).inputs[a],
    );
}

/// The relu's operand is the add, inside the item.
pub proof fn lemma_b1_fused_exact_relu(w: EvaluationContext, s: nat, m: Mem)
    requires
        2 <= s < 4,
    ensures
        members_exact(w, b1_k_fused(), b1_bind_fused(), b1_args(s), b1_names(s), m, 0, 1, 0),
{
    lemma_b1_fused_ports_read(s);
    lemma_b1_cur(m, s, b1_bind_fused(), b1_n_add(), 0, 0);
}

/// The fused unit's named clauses.
// verus-lint: allow(spinoff-prover-cap): rlimit 1084888 -> 277754 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_members_fused(w: EvaluationContext, s: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= s < 4,
    ensures
        b1_bind_members(w, b1_k_fused(), b1_bind_fused(), b1_args(s), b1_names(s), m),
{
    hide(members_exact);
    hide(item_count);
    hide(body_value_id);
    hide(member_id);
    hide(instantiated);
    hide(b1_bind_fused);
    reveal(b1_bind_members);
    let (args, names, k, b) = (b1_args(s), b1_names(s), b1_k_fused(), b1_bind_fused());
    lemma_b1_k_fused_items(m, args);
    lemma_b1_fused_nodes(w, s, m);
    assert forall|i: int, bi: int, a: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a
            < k.body[bi].args.len() implies #[trigger] members_exact(
        w,
        k,
        b,
        args,
        names,
        m,
        i,
        bi,
        a,
    ) by {
        assert(i == 0);
        if bi == 0 {
            lemma_b1_fused_exact_add(w, s, m, a);
        } else {
            lemma_b1_fused_exact_relu(w, s, m);
        }
    }
}

/// Body node `bi`'s value: the running step's.
pub proof fn lemma_b1_body_value_id(m: Mem, step: nat, b: Binding, i: int, bi: int)
    requires
        step >= 1,
        b.item_group == b1_item_group(),
        b.item_index == b1_item_index(),
    ensures
        body_value_id(m, b1_args(step), b1_names(step), b, i, bi) == Some(
            ValueId { step: StepId(step), node: b.body_nodes[bi] },
        ),
{
    lemma_b1_cur(m, step, b, b1_n_tok(), i, 0);
}

/// The fused unit's two body nodes: their ids at the running step, both instantiated.
pub proof fn lemma_b1_fused_nodes(w: EvaluationContext, s: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= s < 4,
    ensures
        b1_k_fused().body.len() == 2 && b1_k_fused().body[0].args.len() == 2
            && b1_k_fused().body[1].args.len() == 1,
        forall|bi: int|
            0 <= bi < 2 ==> #[trigger] body_value_id(
                m,
                b1_args(s),
                b1_names(s),
                b1_bind_fused(),
                0,
                bi,
            ) == Some(ValueId { step: StepId(s), node: b1_bind_fused().body_nodes[bi] }),
        instantiated(
            w.operator_graph,
            w.step_graph,
            ValueId { step: StepId(s), node: b1_bind_fused().body_nodes[0] },
        ),
        instantiated(
            w.operator_graph,
            w.step_graph,
            ValueId { step: StepId(s), node: b1_bind_fused().body_nodes[1] },
        ),
{
    let b = b1_bind_fused();
    lemma_b1_fused_ports_read(s);
    lemma_b1_body_value_id(m, s, b, 0, 0);
    lemma_b1_body_value_id(m, s, b, 0, 1);
    lemma_b1_inst(w, s, b1_n_add());
    lemma_b1_inst(w, s, b1_n_act());
    assert(b.body_nodes[0] == b1_n_add() && b.body_nodes[1] == b1_n_act());
}

// ---------------------------------------------------------------- Per unit
/// Norm copy `r`.
pub proof fn lemma_b1_members_norm(w: EvaluationContext, s: nat, m: Mem, r: nat)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        1 <= s < 4,
        r < 2,
    ensures
        b1_bind_members(w, b1_k_norm(r), b1_bind_norm(r), b1_args(s), b1_names(s), m),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_reads_ports);
    reveal(b1_node_of);
    lemma_no_pin();
    reveal(b1_optimized_graph_node);
    lemma_b1_k_norm(r);
    lemma_b1_t_cur(b1_n_tok());
    lemma_b1_t_load(b1_n_w_norm());
    lemma_b1_members_one(w, b1_k_norm(r), b1_bind_norm(r), s, m);
}

/// `kv`, from norm copy 0.
pub proof fn lemma_b1_members_kv(w: EvaluationContext, s: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        1 <= s < 4,
    ensures
        b1_bind_members(w, b1_k_kv(), b1_bind_kv(), b1_args(s), b1_names(s), m),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_reads_ports);
    lemma_no_pin();
    reveal(b1_optimized_graph_node);
    lemma_b1_k_kv();
    lemma_b1_t_cur(b1_n2_norm(0));
    lemma_b1_t_load(b1_n_w_attn());
    lemma_b1_members_one(w, b1_k_kv(), b1_bind_kv(), s, m);
}

/// `q`, from norm copy 1 and the startup table.
pub proof fn lemma_b1_members_q(w: EvaluationContext, s: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= s < 4,
    ensures
        b1_bind_members(w, b1_k_q(), b1_bind_q(), b1_args(s), b1_names(s), m),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_reads_ports);
    lemma_no_pin();
    reveal(b1_optimized_graph_node);
    lemma_b1_k_q();
    lemma_b1_t_cur(b1_n2_norm(1));
    lemma_b1_t_load(b1_n_table());
    lemma_b1_members_one(w, b1_k_q(), b1_bind_q(), s, m);
}

/// The attention chain: the query, and the KV window in order.
pub proof fn lemma_b1_members_attn(w: EvaluationContext, s: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= s < 4,
    ensures
        b1_bind_members(w, b1_k_attn(), b1_bind_attn(), b1_args(s), b1_names(s), m),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_reads_ports);
    reveal(b1_node_of);
    lemma_no_pin();
    reveal(b1_optimized_graph_node);
    lemma_b1_k_attn();
    lemma_b1_t_cur(b1_n_q());
    lemma_b1_t_window(b1_n_kv());
    lemma_b1_members_one(w, b1_k_attn(), b1_bind_attn(), s, m);
}

/// `mlp`'s part `r`.
pub proof fn lemma_b1_members_mlp_part(w: EvaluationContext, s: nat, m: Mem, r: nat)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= s < 4,
        r < 2,
    ensures
        b1_bind_members(w, b1_k_mlp_part(r), b1_bind_mlp_part(r), b1_args(s), b1_names(s), m),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_reads_ports);
    lemma_no_pin();
    reveal(b1_optimized_graph_node);
    lemma_b1_k_mlp_part(r);
    lemma_b1_t_cur(b1_n_act());
    lemma_b1_t_load(b1_n_w_mlp());
    lemma_b1_members_one(w, b1_k_mlp_part(r), b1_bind_mlp_part(r), s, m);
}

/// The joint AllReduce: `mlp` is the sum of its two parts.
pub proof fn lemma_b1_members_allreduce(w: EvaluationContext, s: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= s < 4,
    ensures
        b1_bind_members(w, b1_k_allreduce(), b1_bind_allreduce(), b1_args(s), b1_names(s), m),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_reads_ports);
    lemma_no_pin();
    reveal(b1_optimized_graph_node);
    lemma_b1_k_allreduce();
    lemma_b1_t_cur(b1_n2_mlp(0));
    lemma_b1_t_cur(b1_n2_mlp(1));
    lemma_b1_members_one(w, b1_k_allreduce(), b1_bind_allreduce(), s, m);
}

/// The head.
pub proof fn lemma_b1_members_logits(w: EvaluationContext, s: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= s < 4,
    ensures
        b1_bind_members(w, b1_k_logits(), b1_bind_logits(), b1_args(s), b1_names(s), m),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_reads_ports);
    reveal(b1_node_of);
    lemma_no_pin();
    reveal(b1_optimized_graph_node);
    lemma_b1_k_logits();
    lemma_b1_t_cur(b1_n_mlp());
    lemma_b1_t_load(b1_n_w_head());
    lemma_b1_members_one(w, b1_k_logits(), b1_bind_logits(), s, m);
}

/// The argmax, the one discrete node.
pub proof fn lemma_b1_members_next(w: EvaluationContext, s: nat, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
        2 <= s < 4,
    ensures
        b1_bind_members(w, b1_k_next(), b1_bind_next(), b1_args(s), b1_names(s), m),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_reads_ports);
    reveal(b1_node_of);
    lemma_no_pin();
    reveal(b1_optimized_graph_node);
    lemma_b1_k_next();
    lemma_b1_t_cur(b1_n_logits());
    lemma_b1_members_one(w, b1_k_next(), b1_bind_next(), s, m);
}

/// A unit with no body node names no body value and states no `members_exact` (the copies, the
/// page-table write and the readback).
pub proof fn lemma_b1_members_none(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        k.body.len() == 0,
    ensures
        b1_bind_members(w, k, b, args, names, m),
{
    reveal(b1_bind_members);
}

/// The load step's table unit: one body node (the table, a leaf: no operand), keyed at the load
/// key.
pub proof fn lemma_b1_members_table(w: EvaluationContext, m: Mem)
    requires
        b1_optimized_graph_shape(w.operator_graph),
        w.step_graph == b1_step_graph(),
    ensures
        b1_bind_members(w, b1_k_table(), b1_bind_table(), b1_args(0), b1_names(0), m),
{
    reveal(b1_bind_members);
    lemma_b1_k_table();
    let (args, names, k, b) = (b1_args(0), b1_names(0), b1_k_table(), b1_bind_table());
    lemma_b1_one_eval(m, args, Seq::empty());
    lemma_b1_item(m, 0, b, true, 0);
    assert(b.body_nodes[0] == b1_n_table());
    lemma_b1_optimized_graph_at(w.operator_graph, b1_n_table());
    reveal(b1_optimized_graph_shape);
    assert(w.step_graph.steps[0].stage == b1_stage_load());
    assert(body_value_id(m, args, names, b, 0, 0) == Some(
        ValueId { step: StepId(0), node: b1_n_table() },
    ));
}

} // verus!
