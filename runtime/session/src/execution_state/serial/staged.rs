//! **What a staged copy stored lies in its contract's bytes**, and one fact that the join takes: a
//! unit with an upload has only that event.
use super::build::*;
use super::received::*;
use super::records::*;
use super::rows::*;
use super::scene::*;
#[cfg(verus_keep_ghost)]
use super::units::uploads_alone;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_built::{copies_checked, lemma_checked_copies};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::peer_writes::lemma_peer_one_event;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::ev_of;

verus! {

// ---------------------------------------------------------------- A staged copy stays in its event
/// **A staged op stayed inside its contract's bytes**: it read nothing, and stored the bytes that
/// the host staged. These are the bytes that the contract writes, in the memory where the op
/// started.
pub proof fn lemma_staged_stayed(c: SerialRunInputs, w: Run, mem0: Mem, i: int)
    requires
        over(c, w, mem0) && uploads_staged(c.d, w),
        0 <= i < w.trace.ops.len() && w.trace.ops[i].staged is Some,
    ensures
        op_stayed(c.d, w, i),
{
    let n = lemma_op_at(c, w, mem0, i);
    let (es, o) = (events_of(c), w.trace.ops[i]);
    let e = es[n];
    assert(log_rules(c.d, c.r) && log_rules(c.d, w) && alike(c.r, w)) by {
        reveal(over);
    }
    assert(o.staged == staged_for(c, e) && op_ref(o) == e);
    let b = staged_for(c, e)->0;
    lemma_staged_effect(c, e);
    lemma_records_are_ops(c, w, mem0);
    assert(rec_is_op(w, i));
    lemma_staged_bytes(c, w, e);
    let (m, x) = (stand_at(c, mem0, n as nat), effect(c, e));
    assert(o.event == moved(x, m));
    assert(o.plan == c.r.invocations[e.step as int].plan && w.invocations[e.step as int].plan
        == c.r.invocations[e.step as int].plan) by {
        lemma_run_events(c.r.invocations, c.r.invocations.len());
        assert(es.contains(e));
    }
    let (ae, args) = (ev_of(c.d, w, i), w.invocations[o.step as int].args);
    assert(ae == event_of(c.d, w, e));
    assert(event_write_bytes(c.d, w, e) =~= views_write_bytes(o.event.m0, args, ae.writes)) by {
        reveal(event_write_bytes);
    }
    assert(o.event.stores == b.bytes.dom() && o.event.loads == ISet::<Addr>::empty());
    assert(same_outside(o.event.m0, o.event.m1, o.event.stores));
}

/// The staged bytes of an event are at the addresses that its contract writes, in a run with the
/// same logs.
proof fn lemma_staged_bytes(c: SerialRunInputs, w: Run, e: EventRef)
    requires
        w.logs == c.r.logs && log_rules(c.d, w) && uploads_staged(c.d, w) && staged_for(
            c,
            e,
        ) is Some,
    ensures
        (staged_for(c, e)->0).bytes.dom() == event_write_bytes(c.d, w, e),
{
    reveal(staged_for);
    let at = choose|at: (DeviceId, int)| is_staged_entry_of(c, e, at);
    assert(is_staged_entry_of(c, e, at));
    assert(w.logs[at.0][at.1] is Op && w.logs[at.0][at.1]->Op_at == e) by {
        reveal(entry_has);
    }
    reveal(uploads_staged);
}

// ---------------------------------------------------------------- What the join takes
/// **A copy from the host is the only event of its contract**: its launch names a peer, and the
/// plan's copy check says that such a contract has one event.
pub proof fn lemma_uploads_alone(d: Deployment)
    requires
        copies_checked(d) && plans_have_contracts(d),
    ensures
        uploads_alone(d),
{
    let x = lemma_checked_copies(d);
    reveal(uploads_alone);
    assert forall|q: nat, u: int, j: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(
            d,
            q,
            u,
        ).events.len() && event_uploads(
            d,
            q,
            #[trigger] contract_of(d, q, u).events[j],
        ) implies contract_of(d, q, u).events.len() == 1 by {
        let p = x.plans@[q as int];
        assert(d.plans.len() == x.plans@.len() && d.plans[q as int] == p.den());
        lemma_plan_den(p);
        assert(d.plans[q as int].units.len() == p.units@.len() && d.plans[q as int].units[u]
            == p.units@[u].den());
        let n = p.units@[u].contract.0;
        assert(d.contracts.contains_key(plan_unit(d, q, u).contract));
        assert(n < x.contracts@.len());
        lemma_unit_contract(x, q as int, u);
        let k = x.contracts@[n as int];
        lemma_contract_den(k);
        lemma_event_den(k.events@[j]);
        reveal(event_uploads);
        assert(k.events@[j].launches@.len() == 1);
        lemma_launch_den(k.events@[j].launches@[0]);
        assert(k.events@[j].launches@[0].peer is Some);
        lemma_peer_one_event(x, n as int, j, 0);
    }
}

} // verus!
