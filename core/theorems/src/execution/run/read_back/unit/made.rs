//! What a join makes of its operands, item by item, and that the unit behind it is explained.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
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
use crate::execution::run::emissions_explained::env_facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use super::{
    Around, Ran, adds_join, agree_on, fault_fed, feed_fault, flat_world, join_env, join_item,
    join_made, join_takes, join_there, lemma_binding_flat, lemma_flat_explained, lemma_flat_taint,
    lemma_held_sized, lemma_kept_submap, lemma_node_kept, mirrors_rested, or_fault, ran_of,
    unit_gives, unit_ready, words_sized,
};
#[cfg(verus_keep_ghost)]
use super::joins::{
    lemma_join_fault, lemma_join_inputs, lemma_join_ix, lemma_join_read, lemma_join_takes,
    lemma_join_unread,
};
#[cfg(verus_keep_ghost)]
use super::same::lemma_holds_agree;
use vstd::prelude::*;

verus! {

/// What a unit that computes join `id` alone adds to a valuation `e`, in a world `w`: that value,
/// by its item's fault, and nothing else.
pub(super) proof fn lemma_one_extended(
    sn: ReadRun,
    join: GraphNodeId,
    w: EvaluationContext,
    ran: Ran,
    e: Env,
    id: ValueId,
    i: int,
)
    requires
        join_item(sn, join, ran, id, i),
    ensures
        adds_join(
            e,
            extend(w, ran.un, ran.k, ran.ev, ran.names, e),
            id,
            or_fault(
                body_faulted_at(
                    UnitRun {
                        sem: sem_of(w),
                        k: ran.k,
                        b: ran.un.binding,
                        ev: ran.ev,
                        names: ran.names,
                        env: e,
                    },
                    i,
                    0,
                ),
                ran.ev.body_values[(i, 0int)],
            ),
        ),
{
    reveal(adds_join);
    reveal(join_item);
    let e1 = extend(w, ran.un, ran.k, ran.ev, ran.names, e);
    assert forall|x: ValueId|
        x.node != join && #[trigger] e.contains_key(x) implies e1.contains_key(x) && e1[x]
        == e[x] by {
        assert(!defines(ran.k, ran.un.binding, ran.ev, ran.names, x));
    }
}

/// The value of join `id` in the extended valuation: a fault if its item is tainted or a feed
/// brings one, else what the unit left.
pub(super) proof fn lemma_join_extended(
    sn: ReadRun,
    join: GraphNodeId,
    w: EvaluationContext,
    ran: Ran,
    e: Env,
    id: ValueId,
    i: int,
)
    requires
        join_placed(sn.d, sn.a),
        join_item(sn, join, ran, id, i),
        e.contains_key(ValueId { step: id.step, node: sn.a.leaf }) && e[(ValueId {
            step: id.step,
            node: sn.a.leaf,
        })] is Ok,
    ensures
        adds_join(
            e,
            extend(w, ran.un, ran.k, ran.ev, ran.names, e),
            id,
            or_fault(
                item_tainted(sem_of(w), ran.k, ran.ev, i) || fault_fed(
                    sn.r.step_graph,
                    sn.a,
                    id.step,
                    e,
                ),
                ran.ev.body_values[(i, 0int)],
            ),
        ),
{
    hide(binding_ok);
    hide(defines);
    hide(extend);
    lemma_one_extended(sn, join, w, ran, e, id, i);
    reveal(join_item);
    lemma_join_fault(sn, join, sem_of(w), ran, e, i, id.step);
    reveal(fault_fed);
}

/// The seen run's value of join `id` after the unit: a join whose word was read is a fault only if
/// its own item is; any other also if a feed brings one.
pub(super) proof fn lemma_join_seen(
    sn: ReadRun,
    join: GraphNodeId,
    j: int,
    u: int,
    env: Env,
    id: ValueId,
    i: int,
)
    requires
        join_placed(sn.d, sn.a),
        join_item(sn, join, ran_of(sn, j, u), id, i),
        env.contains_key(ValueId { step: id.step, node: sn.a.leaf }) && env[(ValueId {
            step: id.step,
            node: sn.a.leaf,
        })] is Ok,
    ensures
        adds_join(
            env,
            seen_extend(sn, sn.r.invocations[j], u, env),
            id,
            or_fault(
                item_tainted(sn.sem, ran_of(sn, j, u).k, ran_of(sn, j, u).ev, i) || (word_read(
                    sn.r,
                    sn.a,
                    sn.rd,
                    id.step,
                ) is None && fault_fed(sn.r.step_graph, sn.a, id.step, env)),
                ran_of(sn, j, u).ev.body_values[(i, 0int)],
            ),
        ),
{
    reveal(adds_join);
    let w = evaluation_context_of(sn.sem, sn.d, sn.r);
    assert(sem_of(w) == sn.sem);
    lemma_join_extended(sn, join, w, ran_of(sn, j, u), env, id, i);
    reveal(join_item);
}

/// The unit's own value of join `id`, in the flat world over `je`: with the taint of the run, since
/// the flat world judges the item alike.
pub(super) proof fn lemma_join_flat_value(
    sn: ReadRun,
    join: GraphNodeId,
    ran: Ran,
    je: Env,
    id: ValueId,
    i: int,
)
    requires
        join_placed(sn.d, sn.a),
        join_item(sn, join, ran, id, i),
        je.contains_key(ValueId { step: id.step, node: sn.a.leaf }) && je[(ValueId {
            step: id.step,
            node: sn.a.leaf,
        })] is Ok,
    ensures
        adds_join(
            je,
            extend(
                flat_world(sn.sem, sn.d, sn.r, Some(join)),
                ran.un,
                ran.k,
                ran.ev,
                ran.names,
                je,
            ),
            id,
            or_fault(
                item_tainted(sn.sem, ran.k, ran.ev, i) || fault_fed(
                    sn.r.step_graph,
                    sn.a,
                    id.step,
                    je,
                ),
                ran.ev.body_values[(i, 0int)],
            ),
        ),
{
    hide(extend);
    hide(flat_world);
    assert(ran.k.body.len() == 1 && ran.k.body[0].args.len() > 0) by {
        reveal(join_item);
    }
    lemma_flat_taint(sn.sem, sn.d, sn.r, join, ran.k, ran.ev, i);
    lemma_join_extended(sn, join, flat_world(sn.sem, sn.d, sn.r, Some(join)), ran, je, id, i);
}

/// Both valuations have the leaf that join `id` takes in, and no fault in it.
pub(super) proof fn lemma_takes_leaf(sn: ReadRun, join: GraphNodeId, env: Env, je: Env, id: ValueId)
    requires
        join_takes(sn.r, sn.a, join, sn.rd, env, je, id),
    ensures
        env.contains_key(ValueId { step: id.step, node: sn.a.leaf }) && env[(ValueId {
            step: id.step,
            node: sn.a.leaf,
        })] is Ok,
        je.contains_key(ValueId { step: id.step, node: sn.a.leaf }) && je[(ValueId {
            step: id.step,
            node: sn.a.leaf,
        })] is Ok,
{
    reveal(join_takes);
}

/// What the unit and the seen run make of join `id`, from the item that computes it.
pub(super) proof fn lemma_join_made(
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
        join_takes(sn.r, sn.a, join, sn.rd, env, join_env(sn.d, sn.r, sn.a, join, sn.rd, env), id),
    ensures
        ({
            let st = sn.r.invocations[j];
            let (k, un, ev, f) = (
                contract_of(sn.d, st.plan, u),
                plan_unit(sn.d, st.plan, u),
                st.units[u],
                flat_world(sn.sem, sn.d, sn.r, Some(join)),
            );
            let je = join_env(sn.d, sn.r, sn.a, join, sn.rd, env);
            &&& join_made(
                sn,
                Around {
                    env,
                    je,
                    env1: seen_extend(sn, st, u, env),
                    fe: extend(f, un, k, ev, st.names, je),
                },
                id,
                item_tainted(sn.sem, k, ev, i),
                ev.body_values[(i, 0int)],
            )
            &&& item_tainted(sn.sem, k, ev, i) ==> taint.contains(id)
            &&& join_there(sn.d, sn.r, sn.a, join, id)
        }),
{
    let i = lemma_join_ix(sn, join, j, u, taint, env, id);
    let ran = ran_of(sn, j, u);
    let je = join_env(sn.d, sn.r, sn.a, join, sn.rd, env);
    lemma_takes_leaf(sn, join, env, je, id);
    lemma_join_flat_value(sn, join, ran, je, id, i);
    lemma_join_seen(sn, join, j, u, env, id, i);
    reveal(join_made);
    i
}

/// From what the join takes in and what is made of it: the seen run explains it, and both
/// valuations have one value for it.
pub(super) proof fn lemma_join_explained(
    sn: ReadRun,
    join: GraphNodeId,
    taint: ISet<ValueId>,
    e: Around,
    id: ValueId,
    tainted: bool,
    v: Tensor,
)
    requires
        join_right(sn.sem, sn.d, sn.a),
        join_placed(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a),
        join_there(sn.d, sn.r, sn.a, join, id),
        join_takes(sn.r, sn.a, join, sn.rd, e.env, e.je, id),
        join_made(sn, e, id, tainted, v),
        tainted ==> taint.contains(id),
        node_ok(flat_world(sn.sem, sn.d, sn.r, Some(join)), ISet::full(), e.fe, id),
    ensures
        e.env1[id] == e.fe[id],
        node_ok(
            evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
            taint,
            e.env1,
            id,
        ),
{
    hide(node_ok);
    reveal(join_reads);
    let (env, je, env1, fe) = (e.env, e.je, e.env1, e.fe);
    reveal(join_takes);
    reveal(join_made);
    reveal(adds_join);
    reveal(fault_fed);
    let (s, leaf, n) = (
        id.step,
        ValueId { step: id.step, node: sn.a.leaf },
        sn.a.feeds.len() as int,
    );
    assert(sn.a.leaf != join) by {
        reveal(join_placed);
    }
    assert(env1[leaf] == env[leaf] && fe[leaf] == je[leaf]);
    if let Some(t) = word_read(sn.r, sn.a, sn.rd, s) {
        let x = lemma_word_feed(sn.r, sn.a, sn.rd, s);
        assert(je[fed_by(sn.r.step_graph, sn.a, s, x)->0] == Outcome::Ok(t));
        assert forall|y: int| !#[trigger] feed_fault(sn.r.step_graph, sn.a, s, je, y) by {
            if feed_fault(sn.r.step_graph, sn.a, s, je, y) {
                reveal(one_feed);
                assert(fed_by(sn.r.step_graph, sn.a, s, y) is Some && fed_by(
                    sn.r.step_graph,
                    sn.a,
                    s,
                    x,
                ) is Some);
            }
        }
        lemma_join_read(sn, join, taint, fe, env1, id, x);
    } else {
        assert forall|y: int|
            0 <= y < n && #[trigger] fed_by(sn.r.step_graph, sn.a, s, y) is Some implies word_out(
            sn.rd,
            sn.a,
            fed_by(sn.r.step_graph, sn.a, s, y)->0,
        ) is None by {
            if read_over(sn.r, sn.a, sn.rd, s, y) {
                lemma_over_is_read(sn.r, sn.a, sn.rd, s, y);
            }
        }
        assert forall|y: int| #[trigger]
            feed_fault(sn.r.step_graph, sn.a, s, je, y) == feed_fault(
                sn.r.step_graph,
                sn.a,
                s,
                env,
                y,
            ) by {}
        assert forall|y: int| #[trigger]
            feed_fault(sn.r.step_graph, sn.a, s, env, y) implies feed_fault(
            sn.r.step_graph,
            sn.a,
            s,
            je,
            y,
        ) && feed_fault(sn.r.step_graph, sn.a, s, env1, y) by {}
        lemma_join_unread(sn, join, taint, fe, env1, id);
    }
}

/// The join of one item, as the flat world has it over the read words, is the join of the seen run.
pub(super) proof fn lemma_join_item(
    sn: ReadRun,
    join: GraphNodeId,
    j: int,
    u: int,
    taint: ISet<ValueId>,
    env: Env,
    id: ValueId,
)
    requires
        join_right(sn.sem, sn.d, sn.a),
        join_placed(sn.d, sn.a),
        join_apart(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a),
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
        ({
            let st = sn.r.invocations[j];
            let (k, un, ev, f) = (
                contract_of(sn.d, st.plan, u),
                plan_unit(sn.d, st.plan, u),
                st.units[u],
                flat_world(sn.sem, sn.d, sn.r, Some(join)),
            );
            let env1 = seen_extend(sn, st, u, env);
            &&& id.node == join
            &&& env1.contains_key(id)
            &&& env1[id] == extend(
                f,
                un,
                k,
                ev,
                st.names,
                join_env(sn.d, sn.r, sn.a, join, sn.rd, env),
            )[id]
            &&& node_ok(
                evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
                taint,
                env1,
                id,
            )
        }),
{
    hide(node_ok);
    let st = sn.r.invocations[j];
    let (k, un, ev, f) = (
        contract_of(sn.d, st.plan, u),
        plan_unit(sn.d, st.plan, u),
        st.units[u],
        flat_world(sn.sem, sn.d, sn.r, Some(join)),
    );
    let je = join_env(sn.d, sn.r, sn.a, join, sn.rd, env);
    let (env1, fe) = (seen_extend(sn, st, u, env), extend(f, un, k, ev, st.names, je));
    lemma_join_takes(sn, join, j, u, taint, env, id);
    let i = lemma_join_made(sn, join, j, u, taint, env, id);
    assert(env1.contains_key(id) && fe.contains_key(id)) by {
        reveal(join_made);
        reveal(adds_join);
    }
    assert(node_ok(f, ISet::full(), fe, id));
    lemma_join_explained(
        sn,
        join,
        taint,
        Around { env, je, env1, fe },
        id,
        item_tainted(sn.sem, k, ev, i),
        ev.body_values[(i, 0int)],
    );
}

/// **The node of the join's unit rests on each port that something reads**: it is the unit's one
/// node, and no output copies a port, for each output is the join.
proof fn lemma_join_rests(g: OperatorGraph, a: TokenSources, k: KernelContract, b: Binding, q: int)
    requires
        k.body.len() == 1 && b.body_nodes.len() == 1 && a.joins.contains(b.body_nodes[0]),
        forall|x: int| 0 <= x < k.body[0].args.len() ==> #[trigger] operand_follows(g, k, b, 0, x),
        forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, b, o),
        forall|o: int|
            0 <= o < k.outputs.len() ==> a.joins.contains((#[trigger] b.outputs[o]).node),
        0 <= q < k.inputs.len() && port_used(k, q) && k.inputs[q].mirror is None,
        !a.joins.contains(b.inputs[q].node),
    ensures
        body_reads(k, 0, q as nat),
{
    if exists|bi: int, x: int|
        0 <= bi < k.body.len() && 0 <= x < k.body[bi].args.len() && (#[trigger] k.body[bi].args[x]
            == Operand::Input(q as nat) || (k.body[bi].args[x] matches Operand::Carry { init, .. }
            && init == q)) {
        let (bi, x) = choose|bi: int, x: int|
            0 <= bi < k.body.len() && 0 <= x < k.body[bi].args.len() && (
            #[trigger] k.body[bi].args[x] == Operand::Input(q as nat) || (
            k.body[bi].args[x] matches Operand::Carry { init, .. } && init == q));
        assert(operand_follows(g, k, b, 0, x));
        // A carry that starts at the port would name the join itself.
        reveal(carry_follows);
        assert(k.body[0].args[x] == Operand::Input(q as nat));
    } else {
        let o = choose|o: int|
            0 <= o < k.outputs.len() && #[trigger] k.outputs[o].source == Operand::Input(q as nat);
        assert(output_follows(k, b, o));
        assert(a.joins.contains(b.outputs[o].node));
        assert(false);
    }
}

/// The node of the join's unit rests on every port that has a copy on another card.
proof fn lemma_join_mirrors_rest(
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
        unit_ready(sn, j, u, taint, env),
        joins_as(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a, join),
    ensures
        mirrors_rested(contract_of(sn.d, sn.r.invocations[j].plan, u)),
{
    reveal(mirrors_rested);
    let st = sn.r.invocations[j];
    let (k, b, ev, w) = (
        contract_of(sn.d, st.plan, u),
        plan_unit(sn.d, st.plan, u).binding,
        st.units[u],
        evaluation_context_of(sn.sem, sn.d, sn.r),
    );
    assert(binding_ok(w, k, b, ev.args, st.names, entry(ev)) && 0 <= st.plan < sn.d.plans.len() && 0
        <= u < sn.d.plans[st.plan as int].units.len()) by {
        reveal(unit_ready);
    }
    assert(sn.d.plans[st.plan as int].units[u].binding == b);
    assert(has_join(b, sn.a)) by {
        reveal(has_join);
    }
    assert(b.body_nodes.len() == 1 && b.body_nodes[0] == join) by {
        reveal(join_apart);
    }
    assert(!sn.a.joins.contains(sn.a.leaf)) by {
        reveal(join_placed);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies sn.a.joins.contains(
        (#[trigger] b.outputs[o]).node,
    ) by {
        reveal(join_apart);
        assert(joins_as(b, sn.a, sn.d.plans[st.plan as int].units[u].binding.outputs[o].node));
    }
    assert forall|p: int, bi: int|
        #![trigger k.inputs[p], k.body[bi]]
        0 <= p < k.inputs.len() && 0 <= bi < k.body.len()
            && k.inputs[p].mirror is Some implies body_reads(k, bi, k.inputs[p].mirror->Some_0) by {
        let q = k.inputs[p].mirror->Some_0 as int;
        assert(mirror_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b, p));
        assert(port_used(k, q));
        assert(!sn.a.joins.contains(b.inputs[q].node)) by {
            reveal(join_apart);
            reveal(join_placed);
            reveal(is_source);
            assert(sn.d.plans[st.plan as int].units[u].binding.inputs[q] == b.inputs[q]);
        }
        lemma_join_rests(w.operator_graph, sn.a, k, b, q);
    }
}

/// The premises of `lemma_unit_step` for the join's unit in the flat world over the read words.
pub(super) proof fn lemma_join_flat(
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
        one_feed(sn.r.step_graph, sn.a),
        joins_took_words(sn.sem, sn.d, sn.r, sn.a, sn.rd),
        words_sized(sn.d, sn.r, sn.a, sn.rd),
        unit_ready(sn, j, u, taint, env),
        joins_as(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a, join),
    ensures
        ({
            let st = sn.r.invocations[j];
            let (k, un, ev, f) = (
                contract_of(sn.d, st.plan, u),
                plan_unit(sn.d, st.plan, u),
                st.units[u],
                flat_world(sn.sem, sn.d, sn.r, Some(join)),
            );
            let fe = extend(f, un, k, ev, st.names, join_env(sn.d, sn.r, sn.a, join, sn.rd, env));
            &&& explains(f, ISet::full(), fe)
            &&& outputs_hold(sn.sem.codecs, exit(ev), ev.args, st.names, k, un.binding, fe)
        }),
{
    reveal(has_join);
    reveal(is_source);
    lemma_join_inputs(sn, join, j, u, taint, env);
    reveal(unit_ready);
    let st = sn.r.invocations[j];
    let (k, un, ev, f) = (
        contract_of(sn.d, st.plan, u),
        plan_unit(sn.d, st.plan, u),
        st.units[u],
        flat_world(sn.sem, sn.d, sn.r, Some(join)),
    );
    let je = join_env(sn.d, sn.r, sn.a, join, sn.rd, env);
    lemma_held_sized(sn, taint, env);
    assert forall|id: ValueId| #[trigger] je.contains_key(id) implies {
        &&& instantiated(optimized_graph(sn.d), sn.r.step_graph, id) && Some(join) != Some(id.node)
        &&& je[id] is Ok ==> ok_value(je[id]).len() == (optimized_graph(sn.d).lens)(id)
        &&& is_pad(optimized_graph(sn.d), sn.r.step_graph, id.step) ==> je[id] == Outcome::Ok(
            zero_tensor((optimized_graph(sn.d).lens)(id)),
        )
    } by {
        assert(as_held(sn.d, sn.r, sn.a, env).contains_key(id));
        reveal(words_sized);
    }
    lemma_flat_explained(sn.sem, sn.d, sn.r, Some(join), je);
    assert forall|bi: int| 0 <= bi < k.body.len() implies Some(join) == Some(
        #[trigger] un.binding.body_nodes[bi],
    ) by {
        reveal(join_apart);
        assert(joins_as(sn.d.plans[st.plan as int].units[u].binding, sn.a, join));
    }
    lemma_join_mirrors_rest(sn, join, j, u, taint, env);
    lemma_binding_flat(sn, Some(join), k, un.binding, ev.args, st.names, entry(ev));
    assert(fresh(je, k, un.binding, ev, st.names)) by {
        assert forall|id: ValueId| #[trigger]
            defines(k, un.binding, ev, st.names, id) implies !je.contains_key(id) by {}
    }
    lemma_unit_step(f, un, k, ev, st.names, ISet::full(), je);
}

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
    reveal(join_reads);
    reveal(has_join);
    reveal(is_source);
    lemma_join_flat(sn, join, j, u, taint, env);
    reveal(unit_ready);
    reveal(unit_gives);
    let st = sn.r.invocations[j];
    let (k, un, ev, f) = (
        contract_of(sn.d, st.plan, u),
        plan_unit(sn.d, st.plan, u),
        st.units[u],
        flat_world(sn.sem, sn.d, sn.r, Some(join)),
    );
    let (b, z) = (un.binding, evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)));
    let fe = extend(f, un, k, ev, st.names, join_env(sn.d, sn.r, sn.a, join, sn.rd, env));
    let env1 = seen_extend(sn, st, u, env);
    let held1 = as_held(sn.d, sn.r, sn.a, env1);
    assert forall|id: ValueId| #[trigger] env.contains_key(id) implies env1.contains_key(id)
        && env1[id] == env[id] by {
        assert(!defines(k, b, ev, st.names, id));
    }
    assert(kept(env, env1));
    lemma_kept_submap(env, env1);
    assert forall|id: ValueId| #[trigger] env1.contains_key(id) implies node_ok(
        z,
        taint,
        env1,
        id,
    ) by {
        if defines(k, b, ev, st.names, id) {
            lemma_join_item(sn, join, j, u, taint, env, id);
        } else {
            assert(node_ok(z, taint, env, id));
            lemma_node_kept(z, taint, env, env1, id);
        }
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies holds(
        sn.sem.codecs,
        exit(ev),
        ev.args,
        st.names,
        MemAssert::Stores { view: #[trigger] k.outputs[o].view, target: b.outputs[o] },
        held1,
    ) by {
        assert(b.outputs[o].node == join) by {
            reveal(join_apart);
            assert(sn.d.plans[st.plan as int].units[u].binding.outputs[o] == b.outputs[o]);
        }
        assert(agree_on(fe, held1, join)) by {
            assert forall|id: ValueId|
                id.node == join && #[trigger] fe.contains_key(id) implies held1.contains_key(id)
                && held1[id] == fe[id] by {
                assert(defines(k, b, ev, st.names, id));
                lemma_join_item(sn, join, j, u, taint, env, id);
                reveal(join_placed);
            }
        }
        lemma_holds_agree(
            sn.sem.codecs,
            exit(ev),
            ev.args,
            st.names,
            k.outputs[o].view,
            b.outputs[o],
            (fe, held1),
        );
    }
}

} // verus!
