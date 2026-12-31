//! Rule `Order`: happens-before points forward and is closed (the core's `plans_forward` and
//! `plans_closed`), in one pass over the plan data. Inside a contract, every event's predecessors
//! are earlier events and a predecessor's predecessors are listed too
//! (`events::check_predecessors_earlier`, `events::check_predecessors_closed`). Between units,
//! every unit waits only for earlier units (`waits_back`); the plan's `sync` is the closure of the
//! waits and the stream order (`data::sync_den`), so it then points forward (`lemma_sync_forward`)
//! and is closed (`lemma_ordered_trans`). The cost is one step per wait and per predecessor pair.
//!
//! `lemma_plan_hb_data` reads the core's `plan_hb` off the data: a direct predecessor in one unit,
//! the closed waits between units.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use crate::events::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::add_steps;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

/// Every unit waits only for earlier units, computed.
pub fn check_waits_earlier(us: &Vec<UnitData>, steps: &mut u64) -> (ok: bool)
    ensures
        ok == waits_back(us@),
{
    proof {
        reveal(waits_back);
    }
    let mut v: usize = 0;
    while v < us.len()
        invariant
            v <= us@.len(),
            forall|vv: int, i: int|
                0 <= vv < v && 0 <= i < us@[vv].waits@.len() ==> #[trigger] us@[vv].waits@[i].0
                    < vv,
        decreases us@.len() - v,
    {
        let mut i: usize = 0;
        while i < us[v].waits.len()
            invariant
                v < us@.len(),
                i <= us@[v as int].waits@.len(),
                forall|vv: int, k: int|
                    0 <= vv < v && 0 <= k < us@[vv].waits@.len() ==> #[trigger] us@[vv].waits@[k].0
                        < vv,
                forall|k: int| 0 <= k < i ==> #[trigger] us@[v as int].waits@[k].0 < v,
            decreases us@[v as int].waits@.len() - i,
        {
            *steps = add_steps(*steps, 1);
            if us[v].waits[i].0 >= v as u64 {
                proof {
                    reveal(waits_back);
                    assert(us@[v as int].waits@[i as int].0 >= v);
                }
                return false;
            }
            i += 1;
        }
        v += 1;
    }
    proof {
        reveal(waits_back);
    }
    true
}

/// Contract `c`'s predecessors point back and are closed.
// verus-lint: allow(no-new-open-spec): the per-contract order facts the Order rule's loop records; unfolded where it is read
pub open spec fn contract_order_ok(d: DeploymentData, c: int) -> bool {
    preds_back(d.contracts@[c].events@) && preds_closed(d.contracts@[c].events@)
}

/// The contracts' predecessors point back and are closed, and every plan's units wait only for
/// earlier units.
#[verifier::opaque]
pub open spec fn order_data_ok(d: DeploymentData) -> bool {
    &&& forall|c: int| 0 <= c < d.contracts@.len() ==> #[trigger] contract_order_ok(d, c)
    &&& forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] waits_back(d.plans@[q].units@)
}

/// Contract `c` is denoted with the data's events.
proof fn lemma_den_contract(d: DeploymentData, c: ContractId)
    requires
        c.0 < d.contracts@.len(),
    ensures
        d.den().contracts.contains_key(c),
        d.den().contracts[c] == d.contracts@[c.0 as int].den(),
        d.den().contracts[c].events.len() == d.contracts@[c.0 as int].events@.len(),
{
    reveal(ContractData::den);
}

/// Contract `c`'s denoted event `j` lists the data's predecessors.
proof fn lemma_den_preds(d: DeploymentData, c: ContractId, j: int)
    requires
        c.0 < d.contracts@.len(),
        0 <= j < d.contracts@[c.0 as int].events@.len(),
    ensures
        d.den().contracts[c].events[j].preds.len()
            == d.contracts@[c.0 as int].events@[j].preds@.len(),
        forall|k: int|
            0 <= k < d.contracts@[c.0 as int].events@[j].preds@.len()
                ==> #[trigger] d.den().contracts[c].events[j].preds[k] == EventId(
                d.contracts@[c.0 as int].events@[j].preds@[k] as nat,
            ),
{
    reveal(ContractData::den);
    reveal(EventData::den);
    lemma_den_contract(d, c);
    assert(d.den().contracts[c].events[j] == d.contracts@[c.0 as int].events@[j].den());
}

/// The contracts half of `plans_forward` and `plans_closed`.
proof fn lemma_contracts_order(d: DeploymentData)
    requires
        order_data_ok(d),
    ensures
        forall|c: ContractId, j: int, p: int|
            d.den().contracts.contains_key(c) && 0 <= j < d.den().contracts[c].events.len() && 0
                <= p < d.den().contracts[c].events[j].preds.len() ==> (
            #[trigger] d.den().contracts[c].events[j].preds[p]).0 < j,
        forall|c: ContractId, j: int, p: int, p2: int|
            d.den().contracts.contains_key(c) && 0 <= j < d.den().contracts[c].events.len() && 0
                <= p < d.den().contracts[c].events[j].preds.len() && 0
                <= d.den().contracts[c].events[j].preds[p].0 < d.den().contracts[c].events.len()
                && 0 <= p2
                < d.den().contracts[c].events[d.den().contracts[c].events[j].preds[p].0 as int].preds.len()
                ==> d.den().contracts[c].events[j].preds.contains(
                #[trigger] d.den().contracts[c].events[d.den().contracts[c].events[j].preds[p].0 as int].preds[p2],
            ),
{
    reveal(order_data_ok);
    reveal(preds_back);
    reveal(preds_closed);
    reveal(waits_back);
    let g = d.den();
    assert forall|c: ContractId, j: int, p: int|
        g.contracts.contains_key(c) && 0 <= j < g.contracts[c].events.len() && 0 <= p
            < g.contracts[c].events[j].preds.len() implies (
    #[trigger] g.contracts[c].events[j].preds[p]).0 < j by {
        assert(c.0 < d.contracts@.len());
        lemma_den_contract(d, c);
        lemma_den_preds(d, c, j);
        let es = d.contracts@[c.0 as int].events@;
        assert(contract_order_ok(d, c.0 as int));
        assert(es[j].preds@[p] < j);
        assert(g.contracts[c].events[j].preds[p] == EventId(es[j].preds@[p] as nat));
    }
    assert forall|c: ContractId, j: int, p: int, p2: int|
        g.contracts.contains_key(c) && 0 <= j < g.contracts[c].events.len() && 0 <= p
            < g.contracts[c].events[j].preds.len() && 0 <= g.contracts[c].events[j].preds[p].0
            < g.contracts[c].events.len() && 0 <= p2
            < g.contracts[c].events[g.contracts[c].events[j].preds[p].0 as int].preds.len() implies g.contracts[c].events[j].preds.contains(
    #[trigger] g.contracts[c].events[g.contracts[c].events[j].preds[p].0 as int].preds[p2]) by {
        assert(c.0 < d.contracts@.len());
        let es = d.contracts@[c.0 as int].events@;
        lemma_den_contract(d, c);
        lemma_den_preds(d, c, j);
        let x = es[j].preds@[p];
        assert(g.contracts[c].events[j].preds[p] == EventId(x as nat));
        lemma_den_preds(d, c, x as int);
        let y = es[x as int].preds@[p2];
        assert(g.contracts[c].events[x as int].preds[p2] == EventId(y as nat));
        assert(contract_order_ok(d, c.0 as int));
        assert(es[j].preds@.contains(y));
        let k = choose|k: int| 0 <= k < es[j].preds@.len() && es[j].preds@[k] == y;
        assert(g.contracts[c].events[j].preds[k] == EventId(y as nat));
        assert(g.contracts[c].events[x as int].preds[p2] == EventId(y as nat));
    }
}

/// The plans half of `plans_forward` and `plans_closed`.
proof fn lemma_plans_order(d: DeploymentData)
    requires
        order_data_ok(d),
    ensures
        forall|q: int, u: nat, v: nat|
            0 <= q < d.den().plans.len() && #[trigger] d.den().plans[q].sync.contains((u, v)) ==> u
                < v,
        forall|q: int, u1: nat, u2: nat, u3: nat|
            0 <= q < d.den().plans.len() && #[trigger] d.den().plans[q].sync.contains((u1, u2))
                && #[trigger] d.den().plans[q].sync.contains((u2, u3))
                ==> d.den().plans[q].sync.contains((u1, u3)),
{
    reveal(order_data_ok);
    reveal(waits_back);
    reveal(PlanData::den);
    let g = d.den();
    assert forall|q: int, u: nat, v: nat|
        0 <= q < g.plans.len() && #[trigger] g.plans[q].sync.contains((u, v)) implies u < v by {
        let us = d.plans@[q].units@;
        assert(g.plans[q] == d.plans@[q].den());
        assert(waits_back(us));
        lemma_sync_forward(us);
    }
    assert forall|q: int, u1: nat, u2: nat, u3: nat|
        0 <= q < g.plans.len() && #[trigger] g.plans[q].sync.contains((u1, u2))
            && #[trigger] g.plans[q].sync.contains((u2, u3)) implies g.plans[q].sync.contains(
        (u1, u3),
    ) by {
        let us = d.plans@[q].units@;
        assert(g.plans[q] == d.plans@[q].den());
        lemma_ordered_trans(us, u1, u2, u3);
    }
}

/// **The data's order facts give the core's `plans_forward` and `plans_closed`.**
pub proof fn lemma_order_rule(d: DeploymentData)
    requires
        order_data_ok(d),
    ensures
        plans_forward(d.den()),
        plans_closed(d.den()),
{
    reveal(plans_forward);
    reveal(plans_closed);
    lemma_contracts_order(d);
    lemma_plans_order(d);
}

/// **Rule `Order`**: happens-before points forward and is closed, or the refusal naming the
/// contract or plan.
pub fn check_order_rule(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> plans_forward(d.den()) && plans_closed(d.den()),
{
    proof {
        reveal(plans_closed);
        reveal(plans_forward);
        reveal(preds_back);
        reveal(preds_closed);
        reveal(waits_back);
    }
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            forall|k: int| 0 <= k < c ==> #[trigger] contract_order_ok(*d, k),
        decreases d.contracts@.len() - c,
    {
        proof {
            reveal(plans_closed);
            reveal(plans_forward);
            reveal(preds_back);
            reveal(preds_closed);
            reveal(waits_back);
        }
        let site = Site {
            plan: None,
            unit: None,
            contract: Some(ContractIx(c as u64)),
            buffer: None,
            port: None,
            node: None,
        };
        if !check_predecessors_earlier(&d.contracts[c].events, steps) {
            return Err(
                Refusal::Failed {
                    rule: Rule::Order,
                    cause: "an event's predecessor is not an earlier event",
                    site,
                    values: vec![c as i64],
                },
            );
        }
        if !check_predecessors_closed(&d.contracts[c].events, steps) {
            return Err(
                Refusal::Failed {
                    rule: Rule::Order,
                    cause: "an event's predecessor has a predecessor the event does not list",
                    site,
                    values: vec![c as i64],
                },
            );
        }
        assert(contract_order_ok(*d, c as int));
        c += 1;
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|k: int| 0 <= k < d.contracts@.len() ==> #[trigger] contract_order_ok(*d, k),
            forall|k: int| 0 <= k < q ==> #[trigger] waits_back(d.plans@[k].units@),
        decreases d.plans@.len() - q,
    {
        proof {
            reveal(plans_closed);
            reveal(plans_forward);
            reveal(preds_back);
            reveal(preds_closed);
            reveal(waits_back);
        }
        if !check_waits_earlier(&d.plans[q].units, steps) {
            let site = Site {
                plan: Some(q as u64),
                unit: None,
                contract: None,
                buffer: None,
                port: None,
                node: None,
            };
            return Err(
                Refusal::Failed {
                    rule: Rule::Order,
                    cause: "a unit waits for a later unit",
                    site,
                    values: vec![q as i64],
                },
            );
        }
        q += 1;
    }
    proof {
        reveal(order_data_ok);
        lemma_order_rule(*d);
    }
    Ok(())
}

/// Event number `j2` is in the list `ps`.
#[verifier::opaque]
pub open spec fn contract_lists_predecessor(ps: Seq<u64>, j2: int) -> bool {
    exists|k: int| 0 <= k < ps.len() && ps[k] as int == j2
}

/// **The core's `plan_hb` on the plan data**: the two events meet (`events_meet`) and, in one unit,
/// the first is a direct predecessor of the contract's event; between units, the closure of the
/// waits and the stream order holds.
pub proof fn lemma_plan_hb_data(d: DeploymentData, q: int, u2: int, j2: int, u: int, j: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
        0 <= j < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len(),
        0 <= u2,
        0 <= j2,
    ensures
        plan_hb(d.den(), q as nat, u2, j2, u, j) <==> {
            &&& events_meet(
                d.den().plans[q].frame,
                contract_of(d.den(), q as nat, u2).events[j2],
                contract_of(d.den(), q as nat, u).events[j],
            )
            &&& {
                ||| (u2 == u && contract_lists_predecessor(
                    d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[j].preds@,
                    j2,
                ))
                ||| (u2 != u && ordered(d.plans@[q].units@, u2 as nat, u as nat))
            }
        },
{
    reveal(contract_lists_predecessor);
    reveal(ordered);
    reveal(PlanData::den);
    let g = d.den();
    let ud = d.plans@[q].units@[u];
    let c = ContractId(ud.contract.0 as nat);
    assert(g.plans[q] == d.plans@[q].den());
    assert(g.plans[q].units[u] == ud.den());
    assert(contract_of(g, q as nat, u) == g.contracts[c]);
    lemma_den_contract(d, c);
    lemma_den_preds(d, c, j);
    let ps = d.contracts@[c.0 as int].events@[j].preds@;
    let gp = g.contracts[c].events[j].preds;
    if contract_lists_predecessor(ps, j2) {
        let k = choose|k: int| 0 <= k < ps.len() && ps[k] as int == j2;
        assert(gp[k] == EventId(j2 as nat));
    }
    if gp.contains(EventId(j2 as nat)) {
        let k = choose|k: int| 0 <= k < gp.len() && gp[k] == EventId(j2 as nat);
        assert(gp[k] == EventId(ps[k] as nat));
    }
}

} // verus!
