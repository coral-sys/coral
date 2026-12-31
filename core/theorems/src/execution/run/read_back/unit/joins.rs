//! The items of a unit that join the outputs of others: what they read, that they run once, and
//! what they take.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{*, KernelContract, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{*, Names};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{*, Env};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use super::{
    Ran, feed_fault, flat_world, join_asked, join_env, join_item, join_takes, join_there,
    operand_ids, ran_of, unit_ready,
};
#[cfg(verus_keep_ghost)]
use super::same::{
    lemma_defined_node, lemma_held_leaf, lemma_join_ids, lemma_port_agree, lemma_stage_same,
};
use vstd::prelude::*;

verus! {

/// A port of the join's unit that names a feed's output holds the read words where the unit starts.
proof fn lemma_fed_port_words(sn: ReadRun, j: int, u: int, p: int)
    requires
        joins_took_words(sn.sem, sn.d, sn.r, sn.a, sn.rd),
        0 <= j < sn.r.invocations.len() && 0 <= u < sn.r.invocations[j].units.len(),
        0 <= p < contract_of(sn.d, sn.r.invocations[j].plan, u).inputs.len(),
        has_join(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a),
        is_source(sn.a, plan_unit(sn.d, sn.r.invocations[j].plan, u).binding.inputs[p].node),
    ensures
        port_stored(
            sn.sem.codecs,
            entry(sn.r.invocations[j].units[u]),
            sn.r.invocations[j].units[u].args,
            sn.r.invocations[j].names,
            contract_of(sn.d, sn.r.invocations[j].plan, u).inputs[p],
            plan_unit(sn.d, sn.r.invocations[j].plan, u).binding.inputs[p],
            read_words(sn.rd, sn.a),
        ),
{
    reveal(joins_took_words);
}

/// The inputs of the join's unit hold with the read words.
pub(super) proof fn lemma_join_inputs(
    sn: ReadRun,
    join: GraphNodeId,
    j: int,
    u: int,
    taint: ISet<ValueId>,
    env: Env,
)
    requires
        join_placed(sn.d, sn.a),
        join_apart(sn.d, sn.a),
        joins_took_words(sn.sem, sn.d, sn.r, sn.a, sn.rd),
        unit_ready(sn, j, u, taint, env),
        joins_as(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a, join),
    ensures
        inputs_hold(
            sn.sem.codecs,
            entry(sn.r.invocations[j].units[u]),
            sn.r.invocations[j].units[u].args,
            sn.r.invocations[j].names,
            contract_of(sn.d, sn.r.invocations[j].plan, u),
            plan_unit(sn.d, sn.r.invocations[j].plan, u).binding,
            join_env(sn.d, sn.r, sn.a, join, sn.rd, env),
        ),
{
    reveal(join_reads);
    reveal(has_join);
    reveal(is_source);
    reveal(unit_ready);
    reveal(join_placed);
    let st = sn.r.invocations[j];
    let (k, un, ev) = (contract_of(sn.d, st.plan, u), plan_unit(sn.d, st.plan, u), st.units[u]);
    let (b, m, args, cx) = (un.binding, entry(ev), ev.args, sn.sem.codecs);
    let (held, je) = (as_held(sn.d, sn.r, sn.a, env), join_env(sn.d, sn.r, sn.a, join, sn.rd, env));
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] b.inputs[p]).node == sn.a.leaf
        || is_source(sn.a, b.inputs[p].node) by {
        reveal(join_apart);
        assert(sn.d.plans[st.plan as int].units[u].binding.inputs[p] == b.inputs[p]);
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies port_stored(
        cx,
        m,
        args,
        st.names,
        #[trigger] k.inputs[p],
        b.inputs[p],
        je,
    ) by {
        let (pp, t) = (k.inputs[p], b.inputs[p]);
        assert(port_stored(cx, m, args, st.names, pp, t, held));
        if t.node == sn.a.leaf {
            lemma_port_agree(cx, m, args, st.names, pp, t, (held, je));
        } else {
            lemma_fed_port_words(sn, j, u, p);
            assert forall|pt: Point| #[trigger]
                stores_at(cx, m, args, st.names, pp.view, t, held, pt) && stores_at(
                    cx,
                    m,
                    args,
                    st.names,
                    pp.view,
                    t,
                    read_words(sn.rd, sn.a),
                    pt,
                ) implies stores_at(cx, m, args, st.names, pp.view, t, je, pt) by {}
            if pp.zero.len() == 0 {
                let x = MemAssert::Stores { view: pp.view, target: t };
                assert(holds(cx, m, args, st.names, x, held) && holds(
                    cx,
                    m,
                    args,
                    st.names,
                    x,
                    read_words(sn.rd, sn.a),
                ));
                assert(holds(cx, m, args, st.names, x, je));
            }
        }
    }
    assert forall|i: int, p: int, q: int|
        #![trigger member_id(m, args, st.names, b.inputs[p], i, q)]
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= q < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies match member_id(m, args, st.names, b.inputs[p], i, q) {
        Some(id) => je.contains_key(id),
        None => false,
    } by {
        assert(b.inputs[p].node == sn.a.leaf || is_source(sn.a, b.inputs[p].node));
    }
}

/// The join's unit has no operand that reads the item before it: that value would be a join's, and
/// no join takes one in.
pub(super) proof fn lemma_join_no_carry(
    sn: ReadRun,
    join: GraphNodeId,
    k: KernelContract,
    b: Binding,
    x: int,
)
    requires
        join_placed(sn.d, sn.a) && sn.a.joins.contains(join),
        k.body.len() == 1 && b.body_nodes[0] == join,
        0 <= x < k.body[0].args.len() && k.body[0].args.len() == sn.a.feeds.len() + 1,
        operand_follows(optimized_graph(sn.d), k, b, 0, x),
    ensures
        !(k.body[0].args[x] is Carry),
{
    reveal(join_placed);
    reveal(join_reads);
    reveal(carry_follows);
    let gi = optimized_graph(sn.d).nodes[join].inputs[x];
    assert(join_reads(optimized_graph(sn.d), sn.a, join));
    if x > 0 {
        assert(gi.source == sn.a.feeds[x - 1].output);
    }
}

/// What the binding says of one operand of the join's item.
pub(super) proof fn lemma_join_exact(
    sn: ReadRun,
    join: GraphNodeId,
    ran: Ran,
    e: Env,
    at: (int, StepId),
    x: int,
)
    requires
        join_asked(sn, join, ran, e, at.0, at.1),
        0 <= x < ran.k.body[0].args.len(),
    ensures
        operand_follows(
            evaluation_context_of(sn.sem, sn.d, sn.r).operator_graph,
            ran.k,
            ran.un.binding,
            0,
            x,
        ),
        members_exact(
            evaluation_context_of(sn.sem, sn.d, sn.r),
            ran.k,
            ran.un.binding,
            ran.ev.args,
            ran.names,
            entry(ran.ev),
            at.0,
            0,
            x,
        ),
{
    reveal(join_asked);
}

/// The graph names those values by the window of the join's input `x`.
pub(super) proof fn lemma_operand_ids(sn: ReadRun, join: GraphNodeId, s: StepId, x: int)
    requires
        join_placed(sn.d, sn.a) && sn.a.joins.contains(join),
        0 <= x <= sn.a.feeds.len(),
    ensures
        ({
            let w = evaluation_context_of(sn.sem, sn.d, sn.r);
            let gi = w.operator_graph.nodes[join].inputs[x];
            let ws = window_steps(w.step_graph, s, gi.window);
            &&& ws.len() == operand_ids(sn, s, x).len()
            &&& forall|q: int|
                0 <= q < ws.len() ==> #[trigger] operand_ids(sn, s, x)[q] == (ValueId {
                    step: ws[q],
                    node: gi.source,
                })
        }),
{
    let w = evaluation_context_of(sn.sem, sn.d, sn.r);
    lemma_join_ids(sn.d, sn.a, join, w.operator_graph, w.step_graph, s);
    let gi = w.operator_graph.nodes[join].inputs[x];
    let ws = window_steps(w.step_graph, s, gi.window);
    let ids = input_ids(w.operator_graph, w.step_graph, ValueId { step: s, node: join })[x];
    assert(ids =~= ws.map_values(|t: StepId| ValueId { step: t, node: gi.source }));
    assert(ids == operand_ids(sn, s, x)) by {
        if x > 0 {
            let _ = fed_by(sn.r.step_graph, sn.a, s, x - 1);
        }
    }
}

/// Operand `x` of the join reads a port, whose members are just the values of `operand_ids`.
pub(super) proof fn lemma_join_port(
    sn: ReadRun,
    join: GraphNodeId,
    ran: Ran,
    e: Env,
    at: (int, StepId),
    x: int,
) -> (p: nat)
    requires
        join_asked(sn, join, ran, e, at.0, at.1),
        0 <= x < ran.k.body[0].args.len(),
    ensures
        ran.k.body[0].args[x] == Operand::Input(p),
        member_count(entry(ran.ev), ran.ev.args, ran.k.inputs[p as int], at.0) == operand_ids(
            sn,
            at.1,
            x,
        ).len(),
        forall|q: int|
            0 <= q < operand_ids(sn, at.1, x).len() ==> #[trigger] member_id(
                entry(ran.ev),
                ran.ev.args,
                ran.names,
                ran.un.binding.inputs[p as int],
                at.0,
                q,
            ) == Some(operand_ids(sn, at.1, x)[q]),
{
    let (i, s) = at;
    let (w, k, b) = (evaluation_context_of(sn.sem, sn.d, sn.r), ran.k, ran.un.binding);
    lemma_join_exact(sn, join, ran, e, at, x);
    assert(join_placed(sn.d, sn.a) && sn.a.joins.contains(join) && k.body.len() == 1
        && k.body[0].args.len() == sn.a.feeds.len() + 1 && b.body_nodes[0] == join && item_step(
        entry(ran.ev),
        ran.ev.args,
        ran.names,
        b,
        i,
    ) == Some(s)) by {
        reveal(join_asked);
    }
    lemma_operand_ids(sn, join, s, x);
    assert(k.body[0].args[x] is Input) by {
        lemma_join_no_carry(sn, join, k, b, x);
    }
    k.body[0].args[x]->Input_0
}

/// Operand `x` of the join is a fault just if its feed brings one: the leaf, operand 0, is none.
pub(super) proof fn lemma_join_operand(
    sn: ReadRun,
    join: GraphNodeId,
    judge: Sem,
    ran: Ran,
    e: Env,
    at: (int, StepId),
    x: int,
)
    requires
        join_asked(sn, join, ran, e, at.0, at.1),
        0 <= x < ran.k.body[0].args.len(),
    ensures
        operand_faulted(
            UnitRun {
                sem: judge,
                k: ran.k,
                b: ran.un.binding,
                ev: ran.ev,
                names: ran.names,
                env: e,
            },
            at.0,
            0,
            ran.k.body[0].args[x],
        ) == (x > 0 && feed_fault(sn.r.step_graph, sn.a, at.1, e, x - 1)),
{
    let (i, s) = at;
    let (k, b, names, m, args) = (ran.k, ran.un.binding, ran.names, entry(ran.ev), ran.ev.args);
    let p = lemma_join_port(sn, join, ran, e, at, x);
    let ids = operand_ids(sn, s, x);
    let word = ValueId { step: s, node: sn.a.leaf };
    assert(k.body[0].args.len() == sn.a.feeds.len() + 1 && e.contains_key(word) && e[word] is Ok)
        by {
        reveal(join_asked);
    }
    lemma_input_faulted(UnitRun { sem: judge, k, b, ev: ran.ev, names, env: e }, i, 0, p);
    if input_has_fault(m, args, names, k, b, e, i, p as int) {
        let q = choose|q: int|
            #![trigger member_id(m, args, names, b.inputs[p as int], i, q)]
            0 <= q < member_count(m, args, k.inputs[p as int], i) && (match member_id(
                m,
                args,
                names,
                b.inputs[p as int],
                i,
                q,
            ) {
                Some(id) => e.contains_key(id) && e[id] is Fault,
                None => false,
            });
        assert(q == 0 && member_id(m, args, names, b.inputs[p as int], i, q) == Some(ids[0]));
    }
    if x > 0 && feed_fault(sn.r.step_graph, sn.a, s, e, x - 1) {
        assert(member_id(m, args, names, b.inputs[p as int], i, 0) == Some(ids[0]));
    }
}

/// The one body value of the join's item is a fault just if the item is tainted or a feed of its
/// step brings a fault.
pub(super) proof fn lemma_join_fault(
    sn: ReadRun,
    join: GraphNodeId,
    judge: Sem,
    ran: Ran,
    e: Env,
    i: int,
    s: StepId,
)
    requires
        join_placed(sn.d, sn.a) && sn.a.joins.contains(join),
        binding_ok(
            evaluation_context_of(sn.sem, sn.d, sn.r),
            ran.k,
            ran.un.binding,
            ran.ev.args,
            ran.names,
            entry(ran.ev),
        ),
        ran.k.body.len() == 1,
        ran.k.body[0].args.len() == sn.a.feeds.len() + 1,
        ran.un.binding.body_nodes[0] == join,
        0 <= i < item_count(entry(ran.ev), ran.ev.args, ran.k),
        item_step(entry(ran.ev), ran.ev.args, ran.names, ran.un.binding, i) == Some(s),
        e.contains_key(ValueId { step: s, node: sn.a.leaf }),
        e[(ValueId { step: s, node: sn.a.leaf })] is Ok,
    ensures
        body_faulted_at(
            UnitRun {
                sem: judge,
                k: ran.k,
                b: ran.un.binding,
                ev: ran.ev,
                names: ran.names,
                env: e,
            },
            i,
            0,
        ) == (item_tainted(judge, ran.k, ran.ev, i) || exists|x: int| #[trigger]
            feed_fault(sn.r.step_graph, sn.a, s, e, x)),
{
    let (k, b, ev, names) = (ran.k, ran.un.binding, ran.ev, ran.names);
    let r = UnitRun { sem: judge, k, b, ev, names, env: e };
    lemma_body_faulted_at(r, i, 0);
    assert(join_asked(sn, join, ran, e, i, s)) by {
        reveal(join_asked);
    }
    assert forall|x: int| 0 <= x < k.body[0].args.len() implies operand_faulted(
        r,
        i,
        0,
        #[trigger] k.body[0].args[x],
    ) == (x > 0 && feed_fault(sn.r.step_graph, sn.a, s, e, x - 1)) by {
        lemma_join_operand(sn, join, judge, ran, e, (i, s), x);
    }
    if exists|x: int| #[trigger] feed_fault(sn.r.step_graph, sn.a, s, e, x) {
        let x = choose|x: int| #[trigger] feed_fault(sn.r.step_graph, sn.a, s, e, x);
        assert(operand_faulted(r, i, 0, k.body[0].args[x + 1]));
    } else if body_faulted_at(r, i, 0) && !item_tainted(judge, k, ev, i) {
        let x = choose|x: int|
            0 <= x < k.body[0].args.len() && operand_faulted(r, i, 0, #[trigger] k.body[0].args[x]);
        assert(feed_fault(sn.r.step_graph, sn.a, s, e, x - 1));
    }
}

/// **The word was read**: the join of the placeholder and the word, which the unit computed, is the
/// join of the word alone, which the seen run has.
pub(super) proof fn lemma_join_read(
    sn: ReadRun,
    join: GraphNodeId,
    taint: ISet<ValueId>,
    fe: Env,
    env1: Env,
    id: ValueId,
    x: int,
)
    requires
        join_right(sn.sem, sn.d, sn.a),
        join_placed(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a),
        join_there(sn.d, sn.r, sn.a, join, id),
        node_ok(flat_world(sn.sem, sn.d, sn.r, Some(join)), ISet::full(), fe, id),
        word_read(sn.r, sn.a, sn.rd, id.step) is Some,
        0 <= x < sn.a.feeds.len(),
        fed_by(sn.r.step_graph, sn.a, id.step, x) matches Some(o) && fe[o] == Outcome::Ok(
            word_read(sn.r, sn.a, sn.rd, id.step)->0,
        ),
        fe[(ValueId { step: id.step, node: sn.a.leaf })] is Ok,
        env1.contains_key(ValueId { step: id.step, node: sn.a.leaf }),
        env1[(ValueId { step: id.step, node: sn.a.leaf })] == Outcome::Ok(
            word_read(sn.r, sn.a, sn.rd, id.step)->0,
        ),
        env1.contains_key(id) && env1[id] == fe[id],
        env1[id] is Fault ==> taint.contains(id),
    ensures
        node_ok(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env1, id),
{
    reveal(is_feed);
    let (z, f) = (
        evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
        flat_world(sn.sem, sn.d, sn.r, Some(join)),
    );
    let (s, leaf, n) = (
        id.step,
        ValueId { step: id.step, node: sn.a.leaf },
        sn.a.feeds.len() as int,
    );
    lemma_join_ids(sn.d, sn.a, join, f.operator_graph, sn.r.step_graph, s);
    lemma_join_ids(sn.d, sn.a, join, optimized_graph(sn.d), seen_step_graph(sn.r, sn.a, sn.rd), s);
    lemma_seen_rest(sn.r, sn.a, sn.rd);
    lemma_stage_same(optimized_graph(sn.d), sn.r, sn.a, sn.rd);
    let (fi, zi) = (
        input_ids(f.operator_graph, f.step_graph, id),
        input_ids(z.operator_graph, z.step_graph, id),
    );
    let (o, t) = (fed_by(sn.r.step_graph, sn.a, s, x)->0, word_read(sn.r, sn.a, sn.rd, s)->0);
    assert forall|p: int| 0 < p < zi.len() implies (#[trigger] zi[p]).len() == 0 by {
        lemma_seen_parent(sn.r, sn.a, sn.rd, s, sn.a.feeds[p - 1].edge);
        assert(is_feed(sn.a, sn.a.feeds[p - 1].edge));
        assert(fed_by(z.step_graph, sn.a, s, p - 1) is None);
    }
    assert forall|p: int| 0 < p < fi.len() && p != x + 1 implies (#[trigger] fi[p]).len() == 0 by {
        reveal(one_feed);
        assert(fed_by(sn.r.step_graph, sn.a, s, p - 1) is None);
    }
    assert(fi[x + 1] == seq![o]);
    let h = ok_value(fe[leaf]);
    assert(ok_values(env1, zi) =~~= from_leaf(sn.a, t));
    assert(ok_values(fe, fi) =~~= from_feed(sn.a, h, x, t));
    assert(all_ok(env1, zi));
    assert(all_ok(fe, fi));
    if env1[id] is Ok {
        assert((sn.sem.policy.rel)(
            optimized_graph(sn.d).nodes[join].op,
            from_feed(sn.a, h, x, t),
            ok_value(fe[id]),
        ));
        reveal(join_right);
    }
}

/// **No word was read**: the seen run has the step as it was, and the valuations agree on what it
/// takes in.
pub(super) proof fn lemma_join_unread(
    sn: ReadRun,
    join: GraphNodeId,
    taint: ISet<ValueId>,
    fe: Env,
    env1: Env,
    id: ValueId,
)
    requires
        join_placed(sn.d, sn.a),
        join_there(sn.d, sn.r, sn.a, join, id),
        node_ok(flat_world(sn.sem, sn.d, sn.r, Some(join)), ISet::full(), fe, id),
        word_read(sn.r, sn.a, sn.rd, id.step) is None,
        env1.contains_key(ValueId { step: id.step, node: sn.a.leaf }) && env1[(ValueId {
            step: id.step,
            node: sn.a.leaf,
        })] == fe[(ValueId { step: id.step, node: sn.a.leaf })],
        forall|x: int|
            0 <= x < sn.a.feeds.len() ==> (#[trigger] fed_by(
                sn.r.step_graph,
                sn.a,
                id.step,
                x,
            ) matches Some(o) ==> env1.contains_key(o) && env1[o] == fe[o]),
        env1.contains_key(id) && env1[id] == fe[id],
        env1[id] is Fault ==> taint.contains(id) || exists|x: int| #[trigger]
            feed_fault(sn.r.step_graph, sn.a, id.step, env1, x),
    ensures
        node_ok(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env1, id),
{
    let (z, f) = (
        evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
        flat_world(sn.sem, sn.d, sn.r, Some(join)),
    );
    let (s, n) = (id.step, sn.a.feeds.len() as int);
    lemma_join_ids(sn.d, sn.a, join, f.operator_graph, sn.r.step_graph, s);
    lemma_join_ids(sn.d, sn.a, join, optimized_graph(sn.d), seen_step_graph(sn.r, sn.a, sn.rd), s);
    lemma_seen_rest(sn.r, sn.a, sn.rd);
    lemma_stage_same(optimized_graph(sn.d), sn.r, sn.a, sn.rd);
    let (fi, zi) = (
        input_ids(f.operator_graph, f.step_graph, id),
        input_ids(z.operator_graph, z.step_graph, id),
    );
    assert forall|p: int| 0 <= p < fi.len() implies #[trigger] zi[p] == fi[p] by {
        if p > 0 {
            lemma_seen_parent(sn.r, sn.a, sn.rd, s, sn.a.feeds[p - 1].edge);
            assert(fed_by(z.step_graph, sn.a, s, p - 1) == fed_by(sn.r.step_graph, sn.a, s, p - 1));
        }
    }
    assert(zi =~= fi);
    assert forall|p: int, q: int|
        0 <= p < fi.len() && 0 <= q < fi[p].len() implies env1.contains_key(#[trigger] fi[p][q])
        && env1[fi[p][q]] == fe[fi[p][q]] by {
        if p > 0 {
            assert(fed_by(sn.r.step_graph, sn.a, s, p - 1) is Some);
        }
    }
    assert(all_ok(env1, zi) == all_ok(fe, fi));
    assert(ok_values(env1, zi) =~~= ok_values(fe, fi));
    if exists|y: int| #[trigger] feed_fault(sn.r.step_graph, sn.a, s, env1, y) {
        let y = choose|y: int| #[trigger] feed_fault(sn.r.step_graph, sn.a, s, env1, y);
        assert(zi[y + 1][0] == fed_by(sn.r.step_graph, sn.a, s, y)->0);
        assert(!(env1[zi[y + 1][0]] is Ok));
    }
}

/// The join's unit has the join as its one body node, with the leaf and each feed as its operands.
pub(super) proof fn lemma_join_body(
    sn: ReadRun,
    join: GraphNodeId,
    st: PlanInvocation,
    u: int,
    args: Args,
    m: Mem,
)
    requires
        join_placed(sn.d, sn.a),
        join_apart(sn.d, sn.a),
        0 <= st.plan < sn.d.plans.len() && 0 <= u < sn.d.plans[st.plan as int].units.len(),
        binding_ok_opaque(
            evaluation_context_of(sn.sem, sn.d, sn.r),
            contract_of(sn.d, st.plan, u),
            plan_unit(sn.d, st.plan, u).binding,
            args,
            st.names,
            m,
        ),
        joins_as(plan_unit(sn.d, st.plan, u).binding, sn.a, join),
    ensures
        contract_of(sn.d, st.plan, u).body.len() == 1,
        contract_of(sn.d, st.plan, u).body[0].args.len() == sn.a.feeds.len() + 1,
        plan_unit(sn.d, st.plan, u).binding.body_nodes.len() == 1,
        plan_unit(sn.d, st.plan, u).binding.body_nodes[0] == join,
        optimized_graph(sn.d).kinds.contains_key(optimized_graph(sn.d).nodes[join].op),
        optimized_graph(sn.d).kinds[optimized_graph(sn.d).nodes[join].op] is Continuous
            || optimized_graph(sn.d).kinds[optimized_graph(sn.d).nodes[join].op] is Discrete,
{
    reveal(join_reads);
    reveal(has_join);
    reveal(is_source);
    let (w, k, b) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        contract_of(sn.d, st.plan, u),
        plan_unit(sn.d, st.plan, u).binding,
    );
    assert(b.body_nodes.len() == 1 && b.body_nodes[0] == join) by {
        reveal(join_apart);
        assert(joins_as(sn.d.plans[st.plan as int].units[u].binding, sn.a, join));
    }
    lemma_bok_sizes(w, k, b, args, st.names, m);
    lemma_bok_body(w, k, b, args, st.names, m, 0);
    reveal(join_placed);
}

/// The join's unit does not define another node's value.
pub(super) proof fn lemma_no_other_defined(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    join: GraphNodeId,
    x: ValueId,
)
    requires
        k.body.len() == 1 && b.body_nodes.len() == 1 && b.body_nodes[0] == join && x.node != join,
    ensures
        !defines(k, b, ev, names, x),
{
    if defines(k, b, ev, names, x) {
        lemma_defined_node(k, b, ev, names, x);
        assert(b.body_nodes.contains(x.node));
    }
}

/// The join's unit defines nothing but joins.
pub(super) proof fn lemma_only_joins(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    a: TokenSources,
    join: GraphNodeId,
)
    requires
        k.body.len() == 1 && b.body_nodes.len() == 1 && b.body_nodes[0] == join,
    ensures
        forall|x: ValueId| x.node != join ==> !#[trigger] defines(k, b, ev, names, x),
{
    assert forall|x: ValueId| x.node != join implies !#[trigger] defines(k, b, ev, names, x) by {
        lemma_no_other_defined(k, b, ev, names, join, x);
    }
}

/// The value of a tainted item is in the unit's taint.
pub(super) proof fn lemma_item_taints(
    sem: Sem,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    i: int,
    id: ValueId,
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && k.body.len() == 1,
        body_value_id(entry(ev), ev.args, names, b, i, 0) == Some(id),
        item_tainted(sem, k, ev, i),
    ensures
        unit_taint(sem, k, b, ev, names).contains(id),
{
    reveal(unit_taint);
    let ib = (i, 0int);
    assert(body_value_id(entry(ev), ev.args, names, b, ib.0, ib.1) == Some(id));
}

/// The binding of a unit that is ready, its place in the plan, and its taint.
pub(super) proof fn lemma_ready_binding(sn: ReadRun, j: int, u: int, taint: ISet<ValueId>, env: Env)
    requires
        unit_ready(sn, j, u, taint, env),
    ensures
        ({
            let st = sn.r.invocations[j];
            let (k, b, ev) = (
                contract_of(sn.d, st.plan, u),
                plan_unit(sn.d, st.plan, u).binding,
                st.units[u],
            );
            &&& 0 <= st.plan < sn.d.plans.len() && 0 <= u < sn.d.plans[st.plan as int].units.len()
            &&& binding_ok_opaque(
                evaluation_context_of(sn.sem, sn.d, sn.r),
                k,
                b,
                ev.args,
                st.names,
                entry(ev),
            )
            &&& unit_taint(sn.sem, k, b, ev, st.names).subset_of(taint)
        }),
{
    hide(binding_ok);
    hide(explains);
    hide(inputs_hold);
    hide(words_stable);
    reveal(unit_ready);
    reveal(binding_ok_opaque);
}

/// `join_item`, from its parts, for any run of a unit.
pub(super) proof fn lemma_item_joins(sn: ReadRun, join: GraphNodeId, ran: Ran, id: ValueId, i: int)
    requires
        sn.a.joins.contains(join) && id.node == join && ran.un.binding.body_nodes[0] == join,
        binding_ok_opaque(
            evaluation_context_of(sn.sem, sn.d, sn.r),
            ran.k,
            ran.un.binding,
            ran.ev.args,
            ran.names,
            entry(ran.ev),
        ),
        ran.k.body.len() == 1 && ran.k.body[0].args.len() == sn.a.feeds.len() + 1,
        0 <= i < item_count(entry(ran.ev), ran.ev.args, ran.k) && item_step(
            entry(ran.ev),
            ran.ev.args,
            ran.names,
            ran.un.binding,
            i,
        ) == Some(id.step),
        defines(ran.k, ran.un.binding, ran.ev, ran.names, id) && item_and_body_index_of(
            ran.k,
            ran.un.binding,
            ran.ev,
            ran.names,
            id,
        ) == (i, 0int),
        forall|x: ValueId|
            x.node != join ==> !#[trigger] defines(ran.k, ran.un.binding, ran.ev, ran.names, x),
    ensures
        join_item(sn, join, ran, id, i),
{
    reveal(join_item);
    reveal(binding_ok_opaque);
}

/// The item that computes `id` in a unit of one body node.
pub(super) proof fn lemma_one_body_ix(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    id: ValueId,
)
    requires
        defines(k, b, ev, names, id) && k.body.len() == 1,
    ensures
        item_and_body_index_of(k, b, ev, names, id) == (
            item_and_body_index_of(k, b, ev, names, id).0,
            0int,
        ) && 0 <= item_and_body_index_of(k, b, ev, names, id).0 < item_count(entry(ev), ev.args, k),
        body_value_id(
            entry(ev),
            ev.args,
            names,
            b,
            item_and_body_index_of(k, b, ev, names, id).0,
            0,
        ) == Some(id),
{
    lemma_item_and_body_index_of(k, b, ev, names, id);
    let ib = item_and_body_index_of(k, b, ev, names, id);
    assert(ib.1 == 0);
}

/// Which item computes join `id`: its unit has the one body node, and defines nothing but joins. A
/// fault or a miss of that item is in the taint.
pub(super) proof fn lemma_join_ix(
    sn: ReadRun,
    join: GraphNodeId,
    j: int,
    u: int,
    taint: ISet<ValueId>,
    env: Env,
    id: ValueId,
) -> (i: int)
    requires
        join_placed(sn.d, sn.a),
        join_apart(sn.d, sn.a),
        unit_ready(sn, j, u, taint, env),
        joins_as(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a, join),
        defines(
            contract_of(sn.d, sn.r.invocations[j].plan, u),
            plan_unit(sn.d, sn.r.invocations[j].plan, u).binding,
            sn.r.invocations[j].units[u],
            sn.r.invocations[j].names,
            id,
        ),
    ensures
        join_item(sn, join, ran_of(sn, j, u), id, i),
        join_there(sn.d, sn.r, sn.a, join, id),
        item_tainted(sn.sem, ran_of(sn, j, u).k, ran_of(sn, j, u).ev, i) ==> taint.contains(id),
{
    let st = sn.r.invocations[j];
    let (k, b, ev) = (
        contract_of(sn.d, st.plan, u),
        plan_unit(sn.d, st.plan, u).binding,
        st.units[u],
    );
    let (m, args, w) = (entry(ev), ev.args, evaluation_context_of(sn.sem, sn.d, sn.r));
    lemma_ready_binding(sn, j, u, taint, env);
    lemma_join_body(sn, join, st, u, args, m);
    lemma_only_joins(k, b, ev, st.names, sn.a, join);
    lemma_one_body_ix(k, b, ev, st.names, id);
    let i = item_and_body_index_of(k, b, ev, st.names, id).0;
    assert(body_value_id(m, args, st.names, b, i, 0) == Some(id));
    lemma_bok_inst(w, k, b, args, st.names, m, i, 0);
    if item_tainted(sn.sem, k, ev, i) {
        lemma_item_taints(sn.sem, k, b, ev, st.names, i, id);
    }
    lemma_item_joins(sn, join, ran_of(sn, j, u), id, i);
    i
}

pub(super) proof fn lemma_join_takes(
    sn: ReadRun,
    join: GraphNodeId,
    j: int,
    u: int,
    taint: ISet<ValueId>,
    env: Env,
    id: ValueId,
)
    requires
        join_placed(sn.d, sn.a),
        join_apart(sn.d, sn.a),
        unit_ready(sn, j, u, taint, env),
        joins_as(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a, join),
        defines(
            contract_of(sn.d, sn.r.invocations[j].plan, u),
            plan_unit(sn.d, sn.r.invocations[j].plan, u).binding,
            sn.r.invocations[j].units[u],
            sn.r.invocations[j].names,
            id,
        ),
        ({
            let st = sn.r.invocations[j];
            let (k, un, ev, f) = (
                contract_of(sn.d, st.plan, u),
                plan_unit(sn.d, st.plan, u),
                st.units[u],
                flat_world(sn.sem, sn.d, sn.r, Some(join)),
            );
            explains(
                f,
                ISet::full(),
                extend(f, un, k, ev, st.names, join_env(sn.d, sn.r, sn.a, join, sn.rd, env)),
            )
        }),
    ensures
        join_takes(sn.r, sn.a, join, sn.rd, env, join_env(sn.d, sn.r, sn.a, join, sn.rd, env), id),
{
    reveal(join_reads);
    let _ = lemma_join_ix(sn, join, j, u, taint, env, id);
    let st = sn.r.invocations[j];
    let (k, un, ev, f) = (
        contract_of(sn.d, st.plan, u),
        plan_unit(sn.d, st.plan, u),
        st.units[u],
        flat_world(sn.sem, sn.d, sn.r, Some(join)),
    );
    lemma_ready_binding(sn, j, u, taint, env);
    lemma_join_body(sn, join, st, u, ev.args, entry(ev));
    lemma_only_joins(k, un.binding, ev, st.names, sn.a, join);
    let je = join_env(sn.d, sn.r, sn.a, join, sn.rd, env);
    let fe = extend(f, un, k, ev, st.names, je);
    let (s, leaf) = (id.step, ValueId { step: id.step, node: sn.a.leaf });
    lemma_join_ids(sn.d, sn.a, join, f.operator_graph, sn.r.step_graph, s);
    let fi = input_ids(f.operator_graph, f.step_graph, id);
    assert(fe.contains_key(id));
    assert(node_ok(f, ISet::full(), fe, id));
    assert(sn.a.leaf != join && (forall|x: int|
        0 <= x < sn.a.feeds.len() ==> (#[trigger] sn.a.feeds[x]).output != join
            && sn.a.feeds[x].output != sn.a.leaf)) by {
        reveal(join_placed);
    }
    assert(fe.contains_key(fi[0][0]) && fi[0][0] == leaf);
    assert(je.contains_key(leaf) && env.contains_key(leaf));
    assert(explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env)
        && explains(evaluation_context_of(sn.sem, sn.d, sn.r), taint, leaf_env(sn.d, sn.r))) by {
        reveal(unit_ready);
    }
    lemma_held_leaf(sn, taint, env, leaf);
    assert(je[leaf] == as_held(sn.d, sn.r, sn.a, env)[leaf]);
    assert forall|x: int|
        0 <= x < sn.a.feeds.len() && #[trigger] fed_by(
            sn.r.step_graph,
            sn.a,
            s,
            x,
        ) is Some implies {
        let o = fed_by(sn.r.step_graph, sn.a, s, x)->0;
        o.node != join && env.contains_key(o) && je.contains_key(o) && je[o] == match word_out(
            sn.rd,
            sn.a,
            o,
        ) {
            Some(t) => Outcome::Ok(t),
            None => env[o],
        }
    } by {
        let o = fed_by(sn.r.step_graph, sn.a, s, x)->0;
        assert(fi[x + 1] == seq![o]);
        assert(fe.contains_key(fi[x + 1][0]));
    }
    reveal(join_takes);
}

} // verus!
