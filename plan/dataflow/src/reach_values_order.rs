//! Reaching definitions, value half: producers come first (`prod_ok`, which `reach_values`
//! assumes).
//!
//! A member a port reads is a value of the port's target node (`member_id`), and a unit that
//! defines a value names it by one of its body nodes (`body_value_id`, through `defines`). So when
//! no unit at or after the reader has the port's node among its body nodes (`port_nodes_before`),
//! every unit defining a member the port reads comes first, whatever the item keys. No entry
//! freshness, coverage or uniqueness of definitions is needed. A plan whose kernel both computes a
//! node and reads it through a window in the same unit is refused, never unsound.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use crate::reach_values::*;
use vstd::prelude::*;

verus! {

/// No unit at or after `u` has the node input `p` of `u` reads among its body nodes.
#[verifier::opaque]
pub open spec fn port_nodes_before(d: Deployment, q: nat, u: int, p: int) -> bool {
    forall|u2: int, bi: int|
        u <= u2 < d.plans[q as int].units.len() && 0 <= bi < contract_of(d, q, u2).body.len()
            ==> #[trigger] plan_unit(d, q, u2).binding.body_nodes[bi] != plan_unit(
            d,
            q,
            u,
        ).binding.inputs[p].node
}

/// Every input port of every plan meets `port_nodes_before`.
#[verifier::opaque]
pub open spec fn nodes_ordered(d: Deployment) -> bool {
    forall|q: nat, u: int, p: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= p < contract_of(
            d,
            q,
            u,
        ).inputs.len() ==> #[trigger] port_nodes_before(d, q, u, p)
}

/// A member read: one member of an item, at a port of a unit, naming value `id`.
pub struct MemberRead {
    /// The reading unit.
    pub unit: int,
    /// The input port of `u`.
    pub port: int,
    /// The item.
    pub item: int,
    /// The member within item `i`.
    pub member: int,
    /// The value the member names.
    pub id: ValueId,
}

/// One member read through a port whose node no later unit names: every unit defining it comes
/// first.
pub proof fn lemma_member_first(d: Deployment, st: PlanInvocation, r: MemberRead, u2: int)
    requires
        st.units.len() == d.plans[st.plan as int].units.len(),
        port_nodes_before(d, st.plan, r.unit, r.port),
        0 <= u2 < st.units.len(),
        member_id(
            entry(st.units[r.unit]),
            st.args,
            st.names,
            plan_unit(d, st.plan, r.unit).binding.inputs[r.port],
            r.item,
            r.member,
        ) == Some(r.id),
        defines(
            contract_of(d, st.plan, u2),
            plan_unit(d, st.plan, u2).binding,
            st.units[u2],
            st.names,
            r.id,
        ),
    ensures
        u2 < r.unit,
{
    reveal(port_nodes_before);
    let q = st.plan;
    let b2 = plan_unit(d, q, u2).binding;
    let ib = choose|ib: (int, int)|
        0 <= ib.0 < item_count(entry(st.units[u2]), st.units[u2].args, contract_of(d, q, u2)) && 0
            <= ib.1 < contract_of(d, q, u2).body.len() && #[trigger] body_value_id(
            entry(st.units[u2]),
            st.units[u2].args,
            st.names,
            b2,
            ib.0,
            ib.1,
        ) == Some(r.id);
    assert(r.id.node == b2.body_nodes[ib.1]);
    assert(r.id.node == plan_unit(d, q, r.unit).binding.inputs[r.port].node);
    if r.unit <= u2 {
        assert(plan_unit(d, q, u2).binding.body_nodes[ib.1] != plan_unit(
            d,
            q,
            r.unit,
        ).binding.inputs[r.port].node);
    }
}

/// **`producers_first`** for a record whose plan meets `nodes_ordered`.
pub proof fn lemma_producers_first(d: Deployment, st: PlanInvocation)
    requires
        invocation_shape_ok(d, st),
        nodes_ordered(d),
    ensures
        producers_first(d, st),
{
    reveal(nodes_ordered);
    let q = st.plan;
    assert forall|u: int, u2: int, p: int, i: int, j: int, id: ValueId|
        0 <= u < st.units.len() && 0 <= u2 < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, q, u),
        ) && 0 <= p < contract_of(d, q, u).inputs.len() && 0 <= j < member_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, q, u).inputs[p],
            i,
        ) && #[trigger] member_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, q, u).binding.inputs[p],
            i,
            j,
        ) == Some(id) && #[trigger] defines(
            contract_of(d, q, u2),
            plan_unit(d, q, u2).binding,
            st.units[u2],
            st.names,
            id,
        ) implies u2 < u by {
        assert(st.units.len() == d.plans[q as int].units.len());
        assert(port_nodes_before(d, q, u, p));
        lemma_member_first(d, st, MemberRead { unit: u, port: p, item: i, member: j, id }, u2);
    }
}

/// **Producers first**, for every record the premises admit.
pub proof fn lemma_prod_ok(d: Deployment)
    requires
        nodes_ordered(d),
    ensures
        prod_ok(d),
{
    reveal(prod_ok);
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && entry_fresh(d, st) implies producers_first(d, st) by {
        lemma_producers_first(d, st);
    }
}

} // verus!
