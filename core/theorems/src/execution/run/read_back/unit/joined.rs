//! **What the unit that joins the token leaves** (`lemma_join_unit`): one use of the core's unit
//! step in the run's own world, over what the unit found (`found_env`), read back in the seen run.
//! The step asks of the values before it only that they are known (`lemma_unit_step_known`), so the
//! read word may stand at an output that is a fault, or another number, in the run's valuation.
//!
//! A join has the value that `join_right` allows of the word alone. Any other node takes nothing
//! from the leaf or a fed output (`unit_apart`), so it reads what it read. A copy of a fed output
//! holds the word that its port held (`lemma_fed_member`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::evals::chain_safe;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::unit_step::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::took::lemma_out_value;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use super::beside::*;
#[cfg(verus_keep_ghost)]
use super::same::*;
#[cfg(verus_keep_ghost)]
use super::{lemma_kept_submap, lemma_node_kept, unit_gives, unit_ready, words_sized};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::known::*;
use vstd::prelude::*;

verus! {

/// Unit `u` of invocation `j`, as it ran.
spec fn call_of(sn: ReadRun, j: int, u: int) -> RanUnit {
    let st = sn.r.invocations[j];
    RanUnit {
        u: plan_unit(sn.d, st.plan, u),
        k: contract_of(sn.d, st.plan, u),
        ev: st.units[u],
        names: st.names,
    }
}

/// The call as the core's facts about it read it.
#[verifier::opaque]
spec fn ready_call(sn: ReadRun, x: RanUnit) -> bool {
    &&& binding_ok_opaque(
        evaluation_context_of(sn.sem, sn.d, sn.r),
        x.k,
        x.u.binding,
        x.ev.args,
        x.names,
        entry(x.ev),
    )
    &&& chain_safe(x.k, x.ev) && words_stable(x.k, x.u.binding, x.ev)
}

/// What is asked of the join's unit and of the valuation before it: its ports hold the leaves as
/// held, a port that names a fed output holds also the read words, and its operands are apart
/// (`unit_apart`).
#[verifier::opaque]
spec fn ready(sn: ReadRun, x: RanUnit, taint: ISet<ValueId>, env: Env) -> bool {
    let (k, b) = (x.k, x.u.binding);
    &&& join_right(sn.sem, sn.d, sn.a) && join_placed(sn.d, sn.a)
    &&& one_feed(sn.r.step_graph, sn.a) && words_sized(sn.d, sn.r, sn.a, sn.rd)
    &&& step_graph_wf(sn.r.step_graph)
    &&& explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env)
    &&& explains(evaluation_context_of(sn.sem, sn.d, sn.r), taint, leaf_env(sn.d, sn.r))
    &&& binding_ok(evaluation_context_of(sn.sem, sn.d, sn.r), k, b, x.ev.args, x.names, entry(x.ev))
        && ready_call(sn, x)
    &&& given_as(sn.sem.codecs, x, as_held(sn.d, sn.r, sn.a, env))
    &&& forall|p: int|
        0 <= p < k.inputs.len() && is_source(sn.a, (#[trigger] b.inputs[p]).node) ==> port_stored(
            sn.sem.codecs,
            entry(x.ev),
            x.ev.args,
            x.names,
            k.inputs[p],
            b.inputs[p],
            read_words(sn.rd, sn.a),
        )
    &&& forall|bi: int, o: int|
        0 <= bi < k.body.len() && 0 <= o < k.body[bi].args.len() ==> #[trigger] operand_apart(
            k,
            b,
            sn.a,
            bi,
            o,
        )
}

// ---------------------------------------------------------------- What the ports hold
/// One place of a port: it stores what the unit found.
proof fn lemma_found_point(sn: ReadRun, env: Env, x: RanUnit, v: View, t: TargetName, pt: Point)
    requires
        stores_at(
            sn.sem.codecs,
            entry(x.ev),
            x.ev.args,
            x.names,
            v,
            t,
            as_held(sn.d, sn.r, sn.a, env),
            pt,
        ),
        is_source(sn.a, t.node) ==> stores_at(
            sn.sem.codecs,
            entry(x.ev),
            x.ev.args,
            x.names,
            v,
            t,
            read_words(sn.rd, sn.a),
            pt,
        ),
    ensures
        stores_at(sn.sem.codecs, entry(x.ev), x.ev.args, x.names, v, t, found_env(sn, env), pt),
{
}

/// One port: it holds what the unit found.
proof fn lemma_found_port(sn: ReadRun, env: Env, x: RanUnit, q: Port, t: TargetName)
    requires
        port_stored(
            sn.sem.codecs,
            entry(x.ev),
            x.ev.args,
            x.names,
            q,
            t,
            as_held(sn.d, sn.r, sn.a, env),
        ),
        is_source(sn.a, t.node) ==> port_stored(
            sn.sem.codecs,
            entry(x.ev),
            x.ev.args,
            x.names,
            q,
            t,
            read_words(sn.rd, sn.a),
        ),
    ensures
        port_stored(sn.sem.codecs, entry(x.ev), x.ev.args, x.names, q, t, found_env(sn, env)),
{
    let (cx, m, args, names, v) = (sn.sem.codecs, entry(x.ev), x.ev.args, x.names, q.view);
    let (held, words, found) = (
        as_held(sn.d, sn.r, sn.a, env),
        read_words(sn.rd, sn.a),
        found_env(sn, env),
    );
    assert forall|pt: Point| #[trigger]
        stores_at(cx, m, args, names, v, t, held, pt) && (is_source(sn.a, t.node) ==> stores_at(
            cx,
            m,
            args,
            names,
            v,
            t,
            words,
            pt,
        )) implies stores_at(cx, m, args, names, v, t, found, pt) by {
        lemma_found_point(sn, env, x, v, t, pt);
    }
    if q.zero.len() == 0 {
        let a = MemAssert::Stores { view: v, target: t };
        assert(holds(cx, m, args, names, a, held));
        assert(is_source(sn.a, t.node) ==> holds(cx, m, args, names, a, words));
        assert(holds(cx, m, args, names, a, found));
    }
}

/// **The ports hold what the unit found.**
proof fn lemma_found_inputs(sn: ReadRun, x: RanUnit, taint: ISet<ValueId>, env: Env)
    requires
        ready(sn, x, taint, env),
    ensures
        given_as(sn.sem.codecs, x, found_env(sn, env)),
{
    reveal(ready);
    let (k, b) = (x.k, x.u.binding);
    let (cx, m, args, names) = (sn.sem.codecs, entry(x.ev), x.ev.args, x.names);
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies match member_id(m, args, names, b.inputs[p], i, j) {
        Some(id) => found_env(sn, env).contains_key(id),
        None => false,
    } by {
        assert(member_id(m, args, names, b.inputs[p], i, j) is Some);
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies port_stored(
        cx,
        m,
        args,
        names,
        #[trigger] k.inputs[p],
        b.inputs[p],
        found_env(sn, env),
    ) by {
        assert(b.inputs[p] == b.inputs[p]);
        lemma_found_port(sn, env, x, k.inputs[p], b.inputs[p]);
    }
}

// ---------------------------------------------------------------- The valuations after the unit
/// The valuations around the unit: `env1` is the seen run's after it, `ef1` the one over what the
/// unit found. Both keep what was known, and have the same outcome for each value that the unit
/// computed.
#[verifier::opaque]
spec fn after(sn: ReadRun, x: RanUnit, env: Env, env1: Env, ef1: Env) -> bool {
    &&& kept(env, env1) && kept(found_env(sn, env), ef1)
    &&& forall|id: ValueId| #[trigger]
        env1.contains_key(id) <==> env.contains_key(id) || defines(
            x.k,
            x.u.binding,
            x.ev,
            x.names,
            id,
        )
    &&& forall|id: ValueId| #[trigger]
        ef1.contains_key(id) <==> env.contains_key(id) || defines(
            x.k,
            x.u.binding,
            x.ev,
            x.names,
            id,
        )
    &&& forall|id: ValueId| #[trigger]
        defines(x.k, x.u.binding, x.ev, x.names, id) ==> env1[id] == ef1[id] && id.node != sn.a.leaf
            && !env.contains_key(id)
}

/// The value is one of a join, or of another node, that item `ib.0` of the unit computed.
spec fn computed(x: RanUnit, ib: (int, int), id: ValueId) -> bool {
    &&& 0 <= ib.0 < item_count(entry(x.ev), x.ev.args, x.k) && 0 <= ib.1 < x.k.body.len()
    &&& body_value_id(entry(x.ev), x.ev.args, x.names, x.u.binding, ib.0, ib.1) == Some(id)
}

/// Value `arg.1` that operand `arg.0` takes from a port is the port's member of that number, and it
/// was known.
proof fn lemma_port_member(
    sn: ReadRun,
    x: RanUnit,
    taint: ISet<ValueId>,
    env: Env,
    ib: (int, int),
    id: ValueId,
    arg: (int, int),
)
    requires
        ready(sn, x, taint, env) && computed(x, ib, id),
        0 <= arg.0 < x.k.body[ib.1].args.len() && x.k.body[ib.1].args[arg.0] is Input,
        0 <= arg.1 < input_ids(optimized_graph(sn.d), sn.r.step_graph, id)[arg.0].len(),
    ensures
        env.contains_key(input_ids(optimized_graph(sn.d), sn.r.step_graph, id)[arg.0][arg.1]),
{
    reveal(operand_follows);
    reveal(ready);
    let (k, b, w) = (x.k, x.u.binding, evaluation_context_of(sn.sem, sn.d, sn.r));
    let (m, args, names) = (entry(x.ev), x.ev.args, x.names);
    let p = x.k.body[ib.1].args[arg.0]->Input_0;
    let g = optimized_graph(sn.d);
    assert(g.nodes.contains_key(b.body_nodes[ib.1]));
    assert(operand_follows(w.operator_graph, k, b, ib.1, arg.0));
    assert(members_exact(w, k, b, args, names, m, ib.0, ib.1, arg.0));
    let v = input_ids(g, sn.r.step_graph, id)[arg.0][arg.1];
    assert(member_id(m, args, names, b.inputs[p as int], ib.0, arg.1) == Some(v));
    assert(as_held(sn.d, sn.r, sn.a, env).contains_key(v));
}

/// What a node that is no join takes from the values before the unit, as value `arg.1` of operand
/// `arg.0`, is the same in both: it takes nothing from the leaf or a fed output.
proof fn lemma_other_operand(
    sn: ReadRun,
    x: RanUnit,
    taint: ISet<ValueId>,
    e: (Env, Env, Env),
    ib: (int, int),
    id: ValueId,
    arg: (int, int),
)
    requires
        ready(sn, x, taint, e.0) && computed(x, ib, id),
        after(sn, x, e.0, e.1, e.2),
        !sn.a.joins.contains(id.node),
        0 <= arg.0 < x.k.body[ib.1].args.len(),
        0 <= arg.1 < input_ids(optimized_graph(sn.d), sn.r.step_graph, id)[arg.0].len(),
        e.2.contains_key(input_ids(optimized_graph(sn.d), sn.r.step_graph, id)[arg.0][arg.1]),
    ensures
        ({
            let v = input_ids(optimized_graph(sn.d), sn.r.step_graph, id)[arg.0][arg.1];
            e.1.contains_key(v) && e.1[v] == e.2[v]
        }),
{
    reveal(operand_follows);
    let (env, env1, ef1) = e;
    let (k, b, w) = (x.k, x.u.binding, evaluation_context_of(sn.sem, sn.d, sn.r));
    let g = optimized_graph(sn.d);
    let v = input_ids(g, sn.r.step_graph, id)[arg.0][arg.1];
    let gi = g.nodes[id.node].inputs[arg.0];
    assert(join_placed(sn.d, sn.a) && step_graph_wf(sn.r.step_graph) && g.nodes.contains_key(
        id.node,
    ) && arg.0 < g.nodes[id.node].inputs.len() && operand_follows(
        w.operator_graph,
        k,
        b,
        ib.1,
        arg.0,
    ) && operand_apart(k, b, sn.a, ib.1, arg.0)) by {
        reveal(ready);
        assert(g.nodes.contains_key(b.body_nodes[ib.1]));
    }
    lemma_other_ids(sn, id);
    assert(v.node == gi.source);
    if let Operand::Body(c) = k.body[ib.1].args[arg.0] {
        lemma_own_value(g, sn.r.step_graph, id, arg.0, arg.1);
        let at = (ib.0, c as int);
        assert(body_value_id(entry(x.ev), x.ev.args, x.names, b, at.0, at.1) == Some(v));
        assert(defines(k, b, x.ev, x.names, v));
        reveal(after);
    } else {
        assert(!is_source(sn.a, v.node)) by {
            lemma_apart_source(k, b, sn.a, gi, ib.1, arg.0);
        }
        lemma_kept_value(sn, x, e, v);
    }
}

/// A value that an operand takes from the item itself is of the item's step.
proof fn lemma_own_value(g: OperatorGraph, d: StepGraph, id: ValueId, o: int, j: int)
    requires
        0 <= o < g.nodes[id.node].inputs.len(),
        g.nodes[id.node].inputs[o].window.lo == 0 && g.nodes[id.node].inputs[o].window.hi == Some(
            1nat,
        ) && g.nodes[id.node].inputs[o].window.pick is Each,
        0 <= j < input_ids(g, d, id)[o].len(),
    ensures
        input_ids(g, d, id)[o][j] == (ValueId {
            step: id.step,
            node: g.nodes[id.node].inputs[o].source,
        }),
{
    assert(window_steps(d, id.step, g.nodes[id.node].inputs[o].window) =~= seq![id.step]) by {
        reveal_with_fuel(ancestor, 1);
    }
}

/// An operand of a node that is no join, taken from a port, is of a node that is no fed output.
proof fn lemma_apart_source(
    k: KernelContract,
    b: Binding,
    a: TokenSources,
    gi: Input,
    bi: int,
    o: int,
)
    requires
        !takes_word_port(b, a, k.body[bi].args[o]),
        match k.body[bi].args[o] {
            Operand::Body(_) => false,
            Operand::Input(p) => gi.source == b.inputs[p as int].node,
            Operand::Carry { init, body, cont } => carry_follows(gi, k, b, init, body, cont),
            Operand::Extended { .. } => extended_follows(gi, k, b, bi, k.body[bi].args[o]),
        },
    ensures
        !is_source(a, gi.source),
{
    reveal(carry_follows);
    reveal(extended_follows);
}

/// A value of a node that is neither the leaf nor a fed output is the same in both.
proof fn lemma_kept_value(sn: ReadRun, x: RanUnit, e: (Env, Env, Env), v: ValueId)
    requires
        after(sn, x, e.0, e.1, e.2),
        e.2.contains_key(v) && v.node != sn.a.leaf && !is_source(sn.a, v.node),
    ensures
        e.1.contains_key(v) && e.1[v] == e.2[v],
{
    reveal(after);
    if !defines(x.k, x.u.binding, x.ev, x.names, v) {
        assert(e.0.contains_key(v));
        assert(found_env(sn, e.0).contains_key(v));
    }
}

/// A join that the unit computed is explained in the seen run.
proof fn lemma_join_explained(
    sn: ReadRun,
    x: RanUnit,
    taint: ISet<ValueId>,
    e: (Env, Env, Env),
    ib: (int, int),
    id: ValueId,
)
    requires
        ready(sn, x, taint, e.0) && computed(x, ib, id),
        after(sn, x, e.0, e.1, e.2),
        sn.a.joins.contains(id.node),
        !is_pad(optimized_graph(sn.d), sn.r.step_graph, id.step),
    ensures
        sides_agree(sn, e.1, e.2, id),
{
    let (env, env1, ef1) = e;
    let g = optimized_graph(sn.d);
    let ids = input_ids(g, sn.r.step_graph, id);
    assert(join_placed(sn.d, sn.a)) by {
        reveal(ready);
    }
    lemma_join_ids(sn.d, sn.a, id.node, g, sn.r.step_graph, id.step);
    assert(ids.len() == x.k.body[ib.1].args.len() && forall|o: int|
        0 <= o < ids.len() ==> (#[trigger] x.k.body[ib.1].args[o]) is Input) by {
        reveal(ready);
        assert(g.nodes.contains_key(x.u.binding.body_nodes[ib.1]));
        assert forall|o: int| 0 <= o < ids.len() implies (
        #[trigger] x.k.body[ib.1].args[o]) is Input by {
            assert(operand_apart(x.k, x.u.binding, sn.a, ib.1, o));
        }
    }
    let leaf = ValueId { step: id.step, node: sn.a.leaf };
    assert(x.k.body[ib.1].args[0] is Input);
    lemma_port_member(sn, x, taint, env, ib, id, (0, 0));
    assert(env.contains_key(leaf));
    assert forall|q: int| 0 <= q < sn.a.feeds.len() implies (#[trigger] fed_by(
        sn.r.step_graph,
        sn.a,
        id.step,
        q,
    ) matches Some(o) ==> env.contains_key(o)) by {
        if fed_by(sn.r.step_graph, sn.a, id.step, q) is Some {
            assert(x.k.body[ib.1].args[q + 1] is Input);
            lemma_port_member(sn, x, taint, env, ib, id, (q + 1, 0));
        }
    }
    reveal(ready);
    lemma_sides(sn, taint, env, id.step);
    reveal(after);
    lemma_sides_kept(sn, env, found_env(sn, env), env1, ef1, id.step);
    lemma_sides_agree(sn, env1, ef1, id);
}

/// A value that the unit computed is explained in the seen run.
proof fn lemma_after_explained(
    sn: ReadRun,
    x: RanUnit,
    taint: ISet<ValueId>,
    e: (Env, Env, Env),
    ib: (int, int),
    id: ValueId,
)
    requires
        ready(sn, x, taint, e.0) && computed(x, ib, id),
        after(sn, x, e.0, e.1, e.2),
        node_ok(evaluation_context_of(sn.sem, sn.d, sn.r), taint, e.2, id),
    ensures
        node_ok(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, e.1, id),
{
    let (env, env1, ef1) = e;
    let g = optimized_graph(sn.d);
    let (w, z) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
    );
    let (k, b, m) = (x.k, x.u.binding, entry(x.ev));
    assert(env1.contains_key(id) && env1[id] == ef1[id]) by {
        reveal(after);
        assert(body_value_id(m, x.ev.args, x.names, b, ib.0, ib.1) == Some(id));
        assert(defines(k, b, x.ev, x.names, id));
    }
    lemma_stage_same(g, sn.r, sn.a, sn.rd);
    lemma_seen_rest(sn.r, sn.a, sn.rd);
    assert(join_placed(sn.d, sn.a) && step_graph_wf(sn.r.step_graph) && !is_pad(
        g,
        sn.r.step_graph,
        id.step,
    ) && g.nodes.contains_key(id.node) && g.nodes[id.node].op == k.body[ib.1].op
        && g.nodes[id.node].inputs.len() == k.body[ib.1].args.len() && !(
    g.kinds[k.body[ib.1].op] is ClientInput) && !(g.kinds[k.body[ib.1].op] is Weight)) by {
        reveal(ready);
        assert(body_value_id(m, x.ev.args, x.names, b, ib.0, ib.1) is Some);
        assert(w.operator_graph.nodes.contains_key(b.body_nodes[ib.1]));
    }
    if sn.a.joins.contains(id.node) {
        lemma_join_explained(sn, x, taint, e, ib, id);
    } else {
        let iw = input_ids(g, sn.r.step_graph, id);
        lemma_other_ids(sn, id);
        assert forall|i: int, j: int|
            0 <= i < iw.len() && 0 <= j < iw[i].len() && ef1.contains_key(
                #[trigger] iw[i][j],
            ) implies env1.contains_key(iw[i][j]) && env1[iw[i][j]] == ef1[iw[i][j]] by {
            lemma_other_operand(sn, x, taint, e, ib, id, (i, j));
        }
        lemma_same_values(sn, ef1, env1, id);
    }
}

// ---------------------------------------------------------------- What the unit left in memory
/// Element `el` of a member of a port that stores two valuations is that of both.
proof fn lemma_one_element(
    sn: ReadRun,
    x: RanUnit,
    e: (Env, Env),
    at: (int, int, int),
    id: ValueId,
    el: int,
)
    requires
        ({
            let (k, b) = (x.k, x.u.binding);
            let (cx, m, args, names) = (sn.sem.codecs, entry(x.ev), x.ev.args, x.names);
            let (i, p, j) = at;
            &&& binding_ok_opaque(evaluation_context_of(sn.sem, sn.d, sn.r), k, b, args, names, m)
            &&& 0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
                m,
                args,
                k.inputs[p],
                i,
            ) && 0 <= el < member_len(args, k.inputs[p].view, i, j)
            &&& inputs_hold_opaque(cx, m, args, names, k, b, e.0)
            &&& port_stored(cx, m, args, names, k.inputs[p], b.inputs[p], e.1)
            &&& member_id(m, args, names, b.inputs[p], i, j) == Some(id)
        }),
        !is_pad(optimized_graph(sn.d), sn.r.step_graph, id.step),
        e.0[id] is Ok && e.1[id] is Ok,
    ensures
        ok_value(e.0[id])[el] == ok_value(e.1[id])[el],
{
    let (i, p, j) = at;
    let (k, b, w) = (x.k, x.u.binding, evaluation_context_of(sn.sem, sn.d, sn.r));
    let (cx, m, args, names) = (sn.sem.codecs, entry(x.ev), x.ev.args, x.names);
    let (q, t) = (k.inputs[p], b.inputs[p]);
    lemma_bok_port_point(w, k, b, args, names, m, i, p, j, el);
    lemma_bok_ordered(w, k, b, args, names, m, p);
    lemma_elem_point(m, args, q.view, i, j, el);
    let pt = elem_point(m, args, q.view, i, j, el).unwrap();
    lemma_bok_in_elem(w, k, b, args, names, m, p);
    lemma_bok_pin_in(w, k, b, args, names, m, p, pt);
    lemma_target_member(m, args, names, t, pt);
    if zero_at(m, args, q, pt) {
        lemma_bok_zero_point(w, k, b, args, names, m, p, pt);
    }
    lemma_ih_point(cx, m, args, names, k, b, e.0, p, pt);
    if q.zero.len() == 0 {
        lemma_holds_stores(cx, m, args, names, q.view, t, e.1, pt);
    }
    assert(stores_at(cx, m, args, names, q.view, t, e.1, pt));
}

/// **A port that names a fed output holds one word**: if the output's value is a number, it is the
/// word that the host read, for the port stores both.
proof fn lemma_fed_member(
    sn: ReadRun,
    x: RanUnit,
    taint: ISet<ValueId>,
    env: Env,
    at: (int, int, int),
    id: ValueId,
)
    requires
        ready(sn, x, taint, env),
        0 <= at.0 < item_count(entry(x.ev), x.ev.args, x.k),
        0 <= at.1 < x.k.inputs.len() && is_source(sn.a, x.u.binding.inputs[at.1].node),
        0 <= at.2 < member_count(entry(x.ev), x.ev.args, x.k.inputs[at.1], at.0),
        member_id(entry(x.ev), x.ev.args, x.names, x.u.binding.inputs[at.1], at.0, at.2) == Some(
            id,
        ),
        env.contains_key(id) && env[id] is Ok && word_out(sn.rd, sn.a, id) is Some,
    ensures
        env[id] == Outcome::Ok(word_out(sn.rd, sn.a, id)->0),
{
    let (i, p, j) = at;
    let (k, b, w) = (x.k, x.u.binding, evaluation_context_of(sn.sem, sn.d, sn.r));
    let (cx, m, args, names) = (sn.sem.codecs, entry(x.ev), x.ev.args, x.names);
    let held = as_held(sn.d, sn.r, sn.a, env);
    let words = read_words(sn.rd, sn.a);
    let (v, word) = (ok_value(env[id]), word_out(sn.rd, sn.a, id)->0);
    let n = member_len(args, k.inputs[p].view, i, j);
    assert(binding_ok_opaque(w, k, b, args, names, m) && inputs_hold_opaque(
        cx,
        m,
        args,
        names,
        k,
        b,
        held,
    ) && port_stored(cx, m, args, names, k.inputs[p], b.inputs[p], words) && join_placed(
        sn.d,
        sn.a,
    )) by {
        reveal(ready);
        reveal(ready_call);
        reveal(inputs_hold_opaque);
    }
    lemma_bok_cov_port(w, k, b, args, names, m, i, p, j);
    lemma_no_source(sn);
    assert(held[id] == env[id]);
    assert(v.len() == n && word.len() == n && !is_pad(
        optimized_graph(sn.d),
        sn.r.step_graph,
        id.step,
    )) by {
        reveal(ready);
        reveal(words_sized);
        assert(node_ok(
            evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
            taint,
            env,
            id,
        ));
    }
    assert forall|el: int| 0 <= el < n implies v[el] == word[el] by {
        lemma_one_element(sn, x, (held, words), at, id, el);
    }
    assert(v =~= word);
}

/// A place of a copy is named, at the unit's end, by a member of the copied port.
proof fn lemma_copied_name(sn: ReadRun, x: RanUnit, o: int, p: nat, pt: Point)
    requires
        ready_call(sn, x),
        0 <= o < x.k.outputs.len() && x.k.outputs[o].source == Operand::Input(p),
        point_ok(exit(x.ev), x.ev.args, x.k.outputs[o].view, pt),
    ensures
        p < x.k.inputs.len() && pt.len() >= 3,
        0 <= pt[0] < item_count(entry(x.ev), x.ev.args, x.k),
        0 <= pt[1] < member_count(entry(x.ev), x.ev.args, x.k.inputs[p as int], pt[0]),
        member_id(
            entry(x.ev),
            x.ev.args,
            x.names,
            x.u.binding.inputs[p as int],
            pt[0],
            pt[1],
        ) matches Some(id) && target_id(exit(x.ev), x.ev.args, x.names, x.u.binding.outputs[o], pt)
            == Some((id, pt[2])),
{
    reveal(ready_call);
    let (k, b, w) = (x.k, x.u.binding, evaluation_context_of(sn.sem, sn.d, sn.r));
    let (m, args, names) = (entry(x.ev), x.ev.args, x.names);
    lemma_out_item(w, k, b, x.ev, names, o, pt);
    let (i, j, pp) = (pt[0], pt[1], p as int);
    lemma_bok_out_follows(w, k, b, args, names, m, o);
    lemma_bok_sizes(w, k, b, args, names, m);
    assert(0 <= j < member_count(m, args, k.inputs[pp], i));
    lemma_bok_cov_port(w, k, b, args, names, m, i, pp, j);
    lemma_bok_in_elem(w, k, b, args, names, m, pp);
    lemma_out_stable(k, b, x.ev, o, pt);
    lemma_guards_moved(m, exit(x.ev), args, pt, k.outputs[o].view.guards);
    lemma_bok_pin_copy(w, k, b, args, names, m, o, p, pt);
    lemma_target_member(m, args, names, b.inputs[pp], pt);
    lemma_target_mems(m, exit(x.ev), args, names, b.outputs[o], pt);
}

/// A place where the unit stored what it computed holds the same in both.
proof fn lemma_after_body(
    sn: ReadRun,
    x: RanUnit,
    taint: ISet<ValueId>,
    e: (Env, Env, Env),
    o: int,
    pt: Point,
)
    requires
        ready(sn, x, taint, e.0) && after(sn, x, e.0, e.1, e.2),
        0 <= o < x.k.outputs.len() && x.k.outputs[o].source is Body,
        point_ok(exit(x.ev), x.ev.args, x.k.outputs[o].view, pt),
    ensures
        target_id(exit(x.ev), x.ev.args, x.names, x.u.binding.outputs[o], pt) matches Some((id, el))
            && as_held(sn.d, sn.r, sn.a, e.1).contains_key(id) && as_held(sn.d, sn.r, sn.a, e.1)[id]
            == e.2[id],
{
    let (k, b, w) = (x.k, x.u.binding, evaluation_context_of(sn.sem, sn.d, sn.r));
    assert(ready_call(sn, x)) by {
        reveal(ready);
    }
    reveal(ready_call);
    lemma_out_value(w, k, b, x.ev, x.names, o, pt);
    let ib = (pt[0], k.outputs[o].source->Body_0 as int);
    let id = body_value_id(entry(x.ev), x.ev.args, x.names, b, ib.0, ib.1)->0;
    assert(defines(k, b, x.ev, x.names, id));
    reveal(after);
}

/// A place where the unit copied a port holds, in the seen run's valuation, what it holds in the
/// one over what the unit found: a copy of a fed output that is a fault may hold anything.
proof fn lemma_after_copy(
    sn: ReadRun,
    x: RanUnit,
    taint: ISet<ValueId>,
    e: (Env, Env, Env),
    o: int,
    p: nat,
    pt: Point,
)
    requires
        ready(sn, x, taint, e.0) && after(sn, x, e.0, e.1, e.2),
        0 <= o < x.k.outputs.len() && x.k.outputs[o].source == Operand::Input(p),
        point_ok(exit(x.ev), x.ev.args, x.k.outputs[o].view, pt),
    ensures
        target_id(exit(x.ev), x.ev.args, x.names, x.u.binding.outputs[o], pt) matches Some((id, el))
            && as_held(sn.d, sn.r, sn.a, e.1).contains_key(id) && (as_held(
            sn.d,
            sn.r,
            sn.a,
            e.1,
        )[id] == e.2[id] || as_held(sn.d, sn.r, sn.a, e.1)[id] is Fault),
{
    let (env, env1, ef1) = e;
    let (m, args, names) = (entry(x.ev), x.ev.args, x.names);
    let held = as_held(sn.d, sn.r, sn.a, env);
    assert(ready_call(sn, x) && join_placed(sn.d, sn.a) && given_as(sn.sem.codecs, x, held)) by {
        reveal(ready);
    }
    lemma_copied_name(sn, x, o, p, pt);
    let t = x.u.binding.inputs[p as int];
    let id = member_id(m, args, names, t, pt[0], pt[1])->0;
    assert(id.node == t.node);
    assert(member_id(m, args, names, t, pt[0], pt[1]) == Some(id));
    assert(held.contains_key(id));
    assert(found_env(sn, env).contains_key(id));
    reveal(after);
    assert(env1[id] == env[id] && ef1[id] == found_env(sn, env)[id]);
    if is_source(sn.a, id.node) {
        lemma_no_source(sn);
        if env[id] is Ok && word_out(sn.rd, sn.a, id) is Some {
            lemma_fed_member(sn, x, taint, env, (pt[0], p as int, pt[1]), id);
        }
    }
}

/// One place of what the unit left.
proof fn lemma_after_point(
    sn: ReadRun,
    x: RanUnit,
    taint: ISet<ValueId>,
    e: (Env, Env, Env),
    o: int,
    pt: Point,
)
    requires
        ready(sn, x, taint, e.0) && after(sn, x, e.0, e.1, e.2),
        0 <= o < x.k.outputs.len(),
        point_ok(exit(x.ev), x.ev.args, x.k.outputs[o].view, pt),
        stores_at(
            sn.sem.codecs,
            exit(x.ev),
            x.ev.args,
            x.names,
            x.k.outputs[o].view,
            x.u.binding.outputs[o],
            e.2,
            pt,
        ),
    ensures
        stores_at(
            sn.sem.codecs,
            exit(x.ev),
            x.ev.args,
            x.names,
            x.k.outputs[o].view,
            x.u.binding.outputs[o],
            as_held(sn.d, sn.r, sn.a, e.1),
            pt,
        ),
{
    match x.k.outputs[o].source {
        Operand::Body(_) => lemma_after_body(sn, x, taint, e, o, pt),
        Operand::Input(p) => lemma_after_copy(sn, x, taint, e, o, p, pt),
        Operand::Carry { .. } | Operand::Extended { .. } => {
            assert(output_follows(x.k, x.u.binding, o)) by {
                reveal(ready);
            }
        },
    }
}

/// What the unit left in memory, by the seen run's valuation.
proof fn lemma_after_outputs(sn: ReadRun, x: RanUnit, taint: ISet<ValueId>, e: (Env, Env, Env))
    requires
        ready(sn, x, taint, e.0) && after(sn, x, e.0, e.1, e.2),
        stored_as(sn.sem.codecs, x, e.2),
    ensures
        stored_as(sn.sem.codecs, x, as_held(sn.d, sn.r, sn.a, e.1)),
{
    let (k, b) = (x.k, x.u.binding);
    let (cx, m, args, names) = (sn.sem.codecs, exit(x.ev), x.ev.args, x.names);
    let held = as_held(sn.d, sn.r, sn.a, e.1);
    assert forall|o: int| 0 <= o < k.outputs.len() implies holds(
        cx,
        m,
        args,
        names,
        MemAssert::Stores { view: #[trigger] k.outputs[o].view, target: b.outputs[o] },
        held,
    ) by {
        let (v, t) = (k.outputs[o].view, b.outputs[o]);
        assert(holds(cx, m, args, names, MemAssert::Stores { view: v, target: t }, e.2));
        assert forall|pt: Point|
            point_ok(m, args, v, pt) && #[trigger] stores_at(
                cx,
                m,
                args,
                names,
                v,
                t,
                e.2,
                pt,
            ) implies stores_at(cx, m, args, names, v, t, held, pt) by {
            lemma_after_point(sn, x, taint, e, o, pt);
        }
    }
}

// ---------------------------------------------------------------- The unit
/// What the unit was given, as the parts above ask it.
proof fn lemma_ready(sn: ReadRun, join: GraphNodeId, j: int, u: int, taint: ISet<ValueId>, env: Env)
    requires
        join_right(sn.sem, sn.d, sn.a),
        join_placed(sn.d, sn.a),
        join_apart(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a),
        joins_took_words(sn.sem, sn.d, sn.r, sn.a, sn.rd),
        words_sized(sn.d, sn.r, sn.a, sn.rd),
        unit_ready(sn, j, u, taint, env),
        joins_as(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a, join),
    ensures
        ready(sn, call_of(sn, j, u), taint, env),
        has_join(call_of(sn, j, u).u.binding, sn.a),
{
    reveal(unit_ready);
    let x = call_of(sn, j, u);
    let (k, b, w) = (x.k, x.u.binding, evaluation_context_of(sn.sem, sn.d, sn.r));
    assert(has_join(b, sn.a)) by {
        reveal(has_join);
    }
    assert(ready_call(sn, x)) by {
        assert(binding_ok_opaque(w, k, b, x.ev.args, x.names, entry(x.ev))) by {
            reveal(binding_ok_opaque);
        }
        assert(frame_met_opaque(k, sn.sem, x.ev)) by {
            reveal(frame_met_opaque);
        }
        lemma_mok_events(k, sn.sem, x.ev);
        reveal(ready_call);
    }
    assert(unit_apart(k, b, sn.a)) by {
        reveal(join_apart);
        assert(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding == b);
    }
    reveal(unit_apart);
    reveal(joins_took_words);
    reveal(ready);
}

/// The core's unit step over what the unit found.
proof fn lemma_found_step(sn: ReadRun, j: int, u: int, taint: ISet<ValueId>, env: Env)
    requires
        unit_ready(sn, j, u, taint, env),
        ready(sn, call_of(sn, j, u), taint, env),
        has_join(call_of(sn, j, u).u.binding, sn.a),
    ensures
        ({
            let (x, w) = (call_of(sn, j, u), evaluation_context_of(sn.sem, sn.d, sn.r));
            let ef1 = extend(w, x.u, x.k, x.ev, x.names, found_env(sn, env));
            &&& after(sn, x, env, seen_extend(sn, sn.r.invocations[j], u, env), ef1)
            &&& forall|id: ValueId| #[trigger]
                defines(x.k, x.u.binding, x.ev, x.names, id) ==> node_ok(w, taint, ef1, id)
            &&& stored_as(sn.sem.codecs, x, ef1)
        }),
{
    let (x, w) = (call_of(sn, j, u), evaluation_context_of(sn.sem, sn.d, sn.r));
    let found = found_env(sn, env);
    assert(known(w, found)) by {
        reveal(ready);
        lemma_found_known(sn, taint, env);
    }
    lemma_found_inputs(sn, x, taint, env);
    reveal(unit_ready);
    assert(sem_of(w) == sn.sem);
    lemma_unit_step_known(w, x.u, x.k, x.ev, x.names, taint, found);
    let ef1 = extend(w, x.u, x.k, x.ev, x.names, found);
    lemma_submap_kept(found, ef1);
    assert forall|id: ValueId| #[trigger]
        defines(x.k, x.u.binding, x.ev, x.names, id) implies id.node != sn.a.leaf by {
        lemma_defined_node(x.k, x.u.binding, x.ev, x.names, id);
        let bi = choose|bi: int|
            0 <= bi < x.u.binding.body_nodes.len() && x.u.binding.body_nodes[bi] == id.node;
        reveal(ready);
        reveal(join_placed);
        assert(w.operator_graph.nodes[x.u.binding.body_nodes[bi]].op == x.k.body[bi].op);
    }
    reveal(after);
}

/// **The unit that joins the token, whatever else it computes**: what it gives the seen run.
pub(super) proof fn lemma_join_unit(
    sn: ReadRun,
    join: GraphNodeId,
    j: int,
    u: int,
    taint: ISet<ValueId>,
    env: Env,
)
    requires
        join_right(sn.sem, sn.d, sn.a),
        join_placed(sn.d, sn.a),
        join_apart(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a),
        joins_took_words(sn.sem, sn.d, sn.r, sn.a, sn.rd),
        words_sized(sn.d, sn.r, sn.a, sn.rd),
        unit_ready(sn, j, u, taint, env),
        joins_as(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a, join),
    ensures
        unit_gives(sn, j, u, taint, env),
{
    let (x, w) = (call_of(sn, j, u), evaluation_context_of(sn.sem, sn.d, sn.r));
    let z = evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd));
    let env1 = seen_extend(sn, sn.r.invocations[j], u, env);
    let ef1 = extend(w, x.u, x.k, x.ev, x.names, found_env(sn, env));
    let e = (env, env1, ef1);
    lemma_ready(sn, join, j, u, taint, env);
    lemma_found_step(sn, j, u, taint, env);
    assert(kept(env, env1) && forall|id: ValueId| #[trigger]
        env1.contains_key(id) <==> env.contains_key(id) || defines(
            x.k,
            x.u.binding,
            x.ev,
            x.names,
            id,
        )) by {
        reveal(after);
    }
    lemma_kept_submap(env, env1);
    assert(explains(z, taint, env)) by {
        reveal(ready);
    }
    assert forall|id: ValueId| #[trigger] env1.contains_key(id) implies node_ok(
        z,
        taint,
        env1,
        id,
    ) by {
        if env.contains_key(id) {
            lemma_node_kept(z, taint, env, env1, id);
        } else {
            assert(defines(x.k, x.u.binding, x.ev, x.names, id));
            let ib = choose|ib: (int, int)|
                0 <= ib.0 < item_count(entry(x.ev), x.ev.args, x.k) && 0 <= ib.1 < x.k.body.len()
                    && #[trigger] body_value_id(
                    entry(x.ev),
                    x.ev.args,
                    x.names,
                    x.u.binding,
                    ib.0,
                    ib.1,
                ) == Some(id);
            lemma_after_explained(sn, x, taint, e, ib, id);
        }
    }
    lemma_after_outputs(sn, x, taint, e);
    reveal(unit_gives);
}

} // verus!
