//! **A wrong binding fails `bindings_static_ok`**, though that clause speaks only of the
//! invocations that ran as their contracts say. The miniature's overflow run has such invocations
//! (`lemma_b1_load_ran`), so the clause is not empty. Take the miniature's deployment and let one
//! unit call every element that it stores element 0 of its value (`misnamed`): the same run still
//! ran as the contracts say, for a contract knows no name, and the clause is false of the new
//! deployment.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::run::*;
use crate::bindings::*;
use crate::deployment::*;
use crate::contracts_table_copy_head::*;
use crate::device::*;
use crate::reach_int::*;
use crate::model::*;
use crate::run::*;
use crate::run_ingress::*;
use crate::run_names::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use crate::seal_t1::*;
use vstd::prelude::*;

verus! {

/// What `bindings_static_ok` asks of an invocation before it says anything of its units.
pub open spec fn ran(w: EvaluationContext, d: Deployment, st: PlanInvocation) -> bool {
    &&& w.operator_graph == optimized_graph(d) && step_graph_wf(w.step_graph)
    &&& invocation_shape_ok(d, st) && invocation_args_ok(d, st) && invocation_names_ok(w, d, st)
    &&& int_entry_holds(d, st) && events_physical_ok(d, st) && events_int_pre(d, st)
}

/// The term that is 0 at every point.
pub open spec fn always_zero() -> Affine {
    Affine {
        linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// `b`, but its first output calls each element that it stores element 0.
pub open spec fn misnamed_binding(b: Binding) -> Binding {
    Binding {
        outputs: b.outputs.update(0, TargetName { element: always_zero(), ..b.outputs[0] }),
        ..b
    }
}

/// `d`, but unit `u` of plan `q` names its first output wrongly. Contracts, frames, facts and the
/// graph are `d`'s.
pub open spec fn misnamed(d: Deployment, q: int, u: int) -> Deployment {
    let p = d.plans[q];
    let un = p.units[u];
    let un2 = Unit { binding: misnamed_binding(un.binding), ..un };
    Deployment {
        plans: d.plans.update(q, ExecutionPlan { units: p.units.update(u, un2), ..p }),
        ..d
    }
}

/// Two bindings that differ in their outputs alone.
pub open spec fn same_but_outputs(b: Binding, b2: Binding) -> bool {
    &&& b2.body_nodes == b.body_nodes && b2.inputs == b.inputs
    &&& b2.item_group == b.item_group && b2.item_index == b.item_index
}

/// The members of a port do not read the outputs.
proof fn lemma_port_kept(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    b2: Binding,
    x: ItemContext,
    p: nat,
)
    requires
        same_but_outputs(b, b2),
    ensures
        port_members_exact(w, gi, k, b2, x, p) == port_members_exact(w, gi, k, b, x, p),
        port_in_own_past(w, gi, k, b2, x, p) == port_in_own_past(w, gi, k, b, x, p),
{
    reveal(port_members_exact);
    reveal(port_in_own_past);
}

/// Nor do those of an operand.
proof fn lemma_members_kept(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    b2: Binding,
    at: (Args, Names, Mem),
    i: int,
    bi: int,
    a: int,
)
    requires
        same_but_outputs(b, b2),
    ensures
        members_exact(w, k, b2, at.0, at.1, at.2, i, bi, a) == members_exact(
            w,
            k,
            b,
            at.0,
            at.1,
            at.2,
            i,
            bi,
            a,
        ),
{
    let (args, names, m) = at;
    let gi = w.operator_graph.nodes[b.body_nodes[bi]].inputs[a];
    assert(item_step(m, args, names, b2, i) == item_step(m, args, names, b, i));
    if let Some(s) = item_step(m, args, names, b, i) {
        if let Operand::Carry { init, cont, .. } = k.body[bi].args[a] {
            let x = ItemContext { args, names, m, i, s };
            lemma_port_kept(w, gi, k, b, b2, x, init);
            assert(item_step(m, args, names, b2, i - 1) == item_step(m, args, names, b, i - 1));
            assert(carry_members_exact(w, gi, k, b2, x, init, cont) == carry_members_exact(
                w,
                gi,
                k,
                b,
                x,
                init,
                cont,
            )) by {
                reveal(carry_members_exact);
            }
        }
        if k.body[bi].args[a] is Extended {
            let o = k.body[bi].args[a];
            let x = ItemContext { args, names, m, i, s };
            assert forall|h: int|
                #![trigger item_step(m, args, names, b, h)]
                #![trigger item_step(m, args, names, b2, h)]
                item_step(m, args, names, b2, h) == item_step(m, args, names, b, h) by {}
            assert(extended_members_exact(w, gi, k, b2, x, o) == extended_members_exact(
                w,
                gi,
                k,
                b,
                x,
                o,
            )) by {
                reveal(extended_members_exact);
            }
        }
    }
}

/// Nor do the values that the unit defines.
proof fn lemma_defines_kept(
    k: KernelContract,
    b: Binding,
    b2: Binding,
    names: Names,
    ev: UnitEvent,
    id: ValueId,
)
    requires
        same_but_outputs(b, b2),
        defines(k, b, ev, names, id),
    ensures
        defines(k, b2, ev, names, id),
{
    let (m, args) = (entry(ev), ev.args);
    let ib = choose|ib: (int, int)|
        0 <= ib.0 < item_count(m, args, k) && 0 <= ib.1 < k.body.len() && #[trigger] body_value_id(
            m,
            args,
            names,
            b,
            ib.0,
            ib.1,
        ) == Some(id);
    assert(body_value_id(m, args, names, b2, ib.0, ib.1) == Some(id));
}

/// Every unit of `misnamed` has the contract that it had, and its names but for the outputs.
proof fn lemma_misnamed_units(d: Deployment, q: int, u: int)
    requires
        0 <= q < d.plans.len(),
        0 <= u < d.plans[q].units.len(),
    ensures
        ({
            let d2 = misnamed(d, q, u);
            &&& optimized_graph(d2) == optimized_graph(d)
            &&& d2.plans.len() == d.plans.len()
            &&& forall|p: nat|
                p < d.plans.len() ==> {
                    &&& (#[trigger] d2.plans[p as int]).units.len() == d.plans[p as int].units.len()
                    &&& d2.plans[p as int].frame == d.plans[p as int].frame
                    &&& d2.plans[p as int].entry == d.plans[p as int].entry
                }
            &&& forall|p: nat, v: int|
                p < d.plans.len() && 0 <= v < d.plans[p as int].units.len()
                    ==> #[trigger] contract_of(d2, p, v) == contract_of(d, p, v)
            &&& forall|p: nat, v: int|
                p < d.plans.len() && 0 <= v < d.plans[p as int].units.len() ==> same_but_outputs(
                    plan_unit(d, p, v).binding,
                    (#[trigger] plan_unit(d2, p, v)).binding,
                )
        }),
{
}

/// **What ran under `d` ran under `misnamed(d, q, u)`.**
proof fn lemma_misnamed_ran(w: EvaluationContext, d: Deployment, st: PlanInvocation, q: int, u: int)
    requires
        ran(w, d, st),
        0 <= q < d.plans.len(),
        0 <= u < d.plans[q].units.len(),
    ensures
        ran(w, misnamed(d, q, u), st),
{
    let d2 = misnamed(d, q, u);
    lemma_misnamed_units(d, q, u);
    assert(st.units.len() == d.plans[st.plan as int].units.len());
    assert(d2.plans[st.plan as int].frame == d.plans[st.plan as int].frame);
    assert(writes_apart(d2, st.plan, st.args)) by {
        reveal(writes_apart);
        assert forall|v: int, b1: BufferId, b2: BufferId|
            #![trigger events_write(contract_of(d2, st.plan, v), b1), unit_touches(contract_of(d2, st.plan, v), b2)]
            0 <= v < d2.plans[st.plan as int].units.len() && b1 != b2 && events_write(
                contract_of(d2, st.plan, v),
                b1,
            ) && unit_touches(contract_of(d2, st.plan, v), b2) implies buffer_bytes(
            st.args,
            d2.plans[st.plan as int].frame,
            b1,
        ).disjoint(buffer_bytes(st.args, d2.plans[st.plan as int].frame, b2)) by {
            assert(events_write(contract_of(d, st.plan, v), b1) && unit_touches(
                contract_of(d, st.plan, v),
                b2,
            ));
        }
    }
    assert(invocation_args_ok(d2, st));
    assert(int_entry_holds(d2, st));
    assert(events_physical_ok(d2, st));
    assert(events_int_pre(d2, st));
    lemma_names_ok_kept(w, d, d2, st);
}

/// What `invocation_names_ok` asks of one unit: `k` is its contract, `b` its names and `ev` its
/// record.
#[verifier::opaque]
spec fn unit_names_ok(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    st: PlanInvocation,
    ev: UnitEvent,
) -> bool {
    &&& forall|i: int, bi: int|
        #![trigger body_value_id(entry(ev), st.args, st.names, b, i, bi)]
        0 <= i < item_count(entry(ev), st.args, k) && 0 <= bi < k.body.len()
            ==> match body_value_id(entry(ev), st.args, st.names, b, i, bi) {
            Some(id) => st.steps.contains(id.step) && instantiated(
                w.operator_graph,
                w.step_graph,
                id,
            ) && !is_pad(w.operator_graph, w.step_graph, id.step),
            None => false,
        }
    &&& forall|i: int, bi: int, a: int|
        0 <= i < item_count(entry(ev), st.args, k) && 0 <= bi < k.body.len() && 0 <= a
            < k.body[bi].args.len() ==> #[trigger] members_exact(
            w,
            k,
            b,
            st.args,
            st.names,
            entry(ev),
            i,
            bi,
            a,
        )
    &&& forall|i: int, p: int, j: int|
        #![trigger member_id(entry(ev), st.args, st.names, b.inputs[p], i, j)]
        0 <= i < item_count(entry(ev), st.args, k) && 0 <= p < k.inputs.len() && 0 <= j
            < member_count(entry(ev), st.args, k.inputs[p], i) ==> match member_id(
            entry(ev),
            st.args,
            st.names,
            b.inputs[p],
            i,
            j,
        ) {
            Some(id) => instantiated(w.operator_graph, w.step_graph, id),
            None => false,
        }
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> zeros_are_padding(
            w,
            #[trigger] k.inputs[p],
            b.inputs[p],
            st.args,
            st.names,
            entry(ev),
        )
    &&& forall|i1: int, i2: int|
        0 <= i1 < item_count(entry(ev), st.args, k) && 0 <= i2 < item_count(entry(ev), st.args, k)
            && i1 != i2 ==> #[trigger] item_step(entry(ev), st.args, st.names, b, i1)
            != #[trigger] item_step(entry(ev), st.args, st.names, b, i2)
}

/// Each unit of a record whose names are right has right names.
proof fn lemma_unit_names_ok(w: EvaluationContext, d: Deployment, st: PlanInvocation, u: int)
    requires
        invocation_names_ok(w, d, st),
        0 <= u < st.units.len(),
    ensures
        unit_names_ok(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st,
            st.units[u],
        ),
{
    reveal(unit_names_ok);
}

/// They stay right where the outputs alone change.
proof fn lemma_unit_names_kept(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    b2: Binding,
    st: PlanInvocation,
    ev: UnitEvent,
)
    requires
        unit_names_ok(w, k, b, st, ev),
        same_but_outputs(b, b2),
    ensures
        unit_names_ok(w, k, b2, st, ev),
{
    let m = entry(ev);
    reveal(unit_names_ok);
    assert forall|i: int, bi: int| #[trigger]
        body_value_id(m, st.args, st.names, b2, i, bi) == body_value_id(
            m,
            st.args,
            st.names,
            b,
            i,
            bi,
        ) by {}
    assert forall|i: int| #[trigger]
        item_step(m, st.args, st.names, b2, i) == item_step(m, st.args, st.names, b, i) by {}
    assert forall|i: int, bi: int, a: int| #[trigger]
        members_exact(w, k, b2, st.args, st.names, m, i, bi, a) == members_exact(
            w,
            k,
            b,
            st.args,
            st.names,
            m,
            i,
            bi,
            a,
        ) by {
        lemma_members_kept(w, k, b, b2, (st.args, st.names, m), i, bi, a);
    }
}

/// A record's names are right where those of each unit are, no value has two units and what a value
/// is made of is in the run too.
proof fn lemma_names_ok_of_units(w: EvaluationContext, d: Deployment, st: PlanInvocation)
    requires
        forall|u: int|
            0 <= u < st.units.len() ==> unit_names_ok(
                w,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st,
                #[trigger] st.units[u],
            ),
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
        assert(unit_names_ok(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st,
            st.units[u],
        ));
        reveal(unit_names_ok);
    }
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
        assert(unit_names_ok(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st,
            st.units[u],
        ));
        reveal(unit_names_ok);
    }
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
        ) implies match member_id(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding.inputs[p],
        i,
        j,
    ) {
        Some(id) => instantiated(w.operator_graph, w.step_graph, id),
        None => false,
    } by {
        assert(unit_names_ok(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st,
            st.units[u],
        ));
        reveal(unit_names_ok);
    }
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
        assert(unit_names_ok(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st,
            st.units[u],
        ));
        reveal(unit_names_ok);
    }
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
        assert(unit_names_ok(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st,
            st.units[u],
        ));
        reveal(unit_names_ok);
    }
}

/// No value has two units under `d2` where none has under `d`.
proof fn lemma_unique_kept(w: EvaluationContext, d: Deployment, d2: Deployment, st: PlanInvocation)
    requires
        invocation_names_ok(w, d, st),
        forall|v: int|
            0 <= v < st.units.len() ==> {
                &&& contract_of(d2, st.plan, v) == contract_of(d, st.plan, v)
                &&& same_but_outputs(
                    plan_unit(d, st.plan, v).binding,
                    (#[trigger] plan_unit(d2, st.plan, v)).binding,
                )
            },
    ensures
        forall|u1: int, u2: int, id: ValueId|
            0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] defines(
                contract_of(d2, st.plan, u1),
                plan_unit(d2, st.plan, u1).binding,
                st.units[u1],
                st.names,
                id,
            ) ==> !(#[trigger] defines(
                contract_of(d2, st.plan, u2),
                plan_unit(d2, st.plan, u2).binding,
                st.units[u2],
                st.names,
                id,
            )),
{
    assert forall|u1: int, u2: int, id: ValueId|
        0 <= u1 < st.units.len() && 0 <= u2 < st.units.len() && u1 != u2 && #[trigger] defines(
            contract_of(d2, st.plan, u1),
            plan_unit(d2, st.plan, u1).binding,
            st.units[u1],
            st.names,
            id,
        ) implies !(#[trigger] defines(
        contract_of(d2, st.plan, u2),
        plan_unit(d2, st.plan, u2).binding,
        st.units[u2],
        st.names,
        id,
    )) by {
        let (k1, b1, c1) = (
            contract_of(d, st.plan, u1),
            plan_unit(d, st.plan, u1).binding,
            plan_unit(d2, st.plan, u1).binding,
        );
        let (k2, b2, c2) = (
            contract_of(d, st.plan, u2),
            plan_unit(d, st.plan, u2).binding,
            plan_unit(d2, st.plan, u2).binding,
        );
        lemma_defines_kept(k1, c1, b1, st.names, st.units[u1], id);
        if defines(k2, c2, st.units[u2], st.names, id) {
            lemma_defines_kept(k2, c2, b2, st.names, st.units[u2], id);
        }
    }
}

/// The names of a record are right under `d2` where the units differ from those of `d` in their
/// outputs alone.
proof fn lemma_names_ok_kept(
    w: EvaluationContext,
    d: Deployment,
    d2: Deployment,
    st: PlanInvocation,
)
    requires
        invocation_names_ok(w, d, st),
        forall|v: int|
            0 <= v < st.units.len() ==> {
                &&& contract_of(d2, st.plan, v) == contract_of(d, st.plan, v)
                &&& same_but_outputs(
                    plan_unit(d, st.plan, v).binding,
                    (#[trigger] plan_unit(d2, st.plan, v)).binding,
                )
            },
    ensures
        invocation_names_ok(w, d2, st),
{
    assert forall|u: int| 0 <= u < st.units.len() implies unit_names_ok(
        w,
        contract_of(d2, st.plan, u),
        plan_unit(d2, st.plan, u).binding,
        st,
        #[trigger] st.units[u],
    ) by {
        lemma_unit_names_ok(w, d, st, u);
        lemma_unit_names_kept(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            plan_unit(d2, st.plan, u).binding,
            st,
            st.units[u],
        );
    }
    lemma_unique_kept(w, d, d2, st);
    lemma_names_ok_of_units(w, d2, st);
}

/// **A unit that names an output wrongly is not bound right**, at any memory.
proof fn lemma_misnamed_unbound(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        k.outputs.len() > 0,
        b.outputs.len() > 0,
    ensures
        !binding_ok(w, k, misnamed_binding(b), args, names, m),
{
    let b2 = misnamed_binding(b);
    assert(b2.outputs[0].element == always_zero());
    assert(elem_affine().linear.terms.len() == 1 && always_zero().linear.terms.len() == 0);
    assert(!output_follows(k, b2, 0));
}

/// **The clause is false where one unit of one invocation that ran names an output wrongly.**
pub proof fn lemma_misnamed_refused(w: EvaluationContext, d: Deployment, st: PlanInvocation, u: int)
    requires
        bindings_static_ok(d),
        ran(w, d, st),
        0 <= u < st.units.len(),
        contract_of(d, st.plan, u).outputs.len() > 0,
    ensures
        !bindings_static_ok(misnamed(d, st.plan as int, u)),
{
    let (q, ev) = (st.plan as int, st.units[u]);
    let d2 = misnamed(d, q, u);
    let (k, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
    lemma_misnamed_ran(w, d, st, q, u);
    lemma_misnamed_units(d, q, u);
    assert(all_int_pre(k, ev)) by {
        assert forall|j: int| 0 <= j < k.events.len() implies ints_hold(
            #[trigger] k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        ) by {
            assert(ints_hold(k.events[j].int_pre, st.units[u].events[j].m0, st.args));
        }
    }
    assert(binding_ok(w, k, b, st.args, st.names, entry(ev)));
    lemma_misnamed_unbound(w, k, b, st.args, st.names, entry(ev));
    assert(plan_unit(d2, st.plan, u).binding == misnamed_binding(b));
    assert(contract_of(d2, st.plan, u) == k);
}

/// The events of the load step kept their contract.
proof fn lemma_b1_load_kept()
    ensures
        events_physical_ok(b1_deployment(), b1_run().invocations[0]),
{
    let (d, st) = (b1_deployment(), b1_run().invocations[0]);
    lemma_b1_run_with(false);
    lemma_b1_w_all_meet(0real, false);
    assert forall|u: int, j: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies event_ok(
        contract_of(d, st.plan, u).events[j],
        st.args,
        #[trigger] st.units[u].events[j],
    ) by {
        assert(meets(contract_of(d, st.plan, u), b1_sem(0real), st.units[u]));
    }
}

/// **The load step of the miniature's overflow run ran as its contracts say.**
pub proof fn lemma_b1_load_ran()
    ensures
        ran(b1_nworld(false), b1_deployment(), b1_run().invocations[0]),
{
    let (d, r) = (b1_deployment(), b1_run());
    let st = r.invocations[0];
    lemma_b1_run_with(false);
    lemma_b1_rw_run_wf(false);
    lemma_b1_rw_invocations_args_ok(false);
    lemma_b1_rw_step_names(false, 0);
    lemma_b1_nworld(false);
    assert(invocation_shape_ok(d, st) && step_graph_wf(r.step_graph));
    assert(int_entry_holds(d, st)) by {
        lemma_b1_rw_startup_ints_ok(false);
    }
    lemma_b1_load_kept();
    lemma_b1_reaching_defs_int_ok();
}

/// **A wrong binding is refused**: the miniature's bindings are right, and with the output of the
/// load step's unit misnamed they are not.
pub proof fn witness_wrong_binding_refused()
    ensures
        bindings_static_ok(b1_deployment()),
        !bindings_static_ok(misnamed(b1_deployment(), 0, 0)),
{
    lemma_b1_bindings_static_ok();
    lemma_b1_run_with(false);
    lemma_b1_load_ran();
    let st = b1_run().invocations[0];
    assert(st == b1_run_record(false, 0));
    assert(st.plan == 0 && st.units.len() == 1);
    assert(contract_of(b1_deployment(), 0, 0).outputs.len() > 0) by {
        lemma_b1_deployment();
        reveal(b1_contract_of);
        lemma_b1_k_table();
    }
    lemma_misnamed_refused(b1_nworld(false), b1_deployment(), st, 0);
}

} // verus!
