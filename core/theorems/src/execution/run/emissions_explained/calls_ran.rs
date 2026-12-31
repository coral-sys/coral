//! `calls_ran` of a served run: every call ran, and a miss is a declared contract's, never the
//! server's own.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::inputs_there::{lemma_inputs_named, lemma_inputs_there};
#[cfg(verus_keep_ghost)]
use super::named_holds::{named_serve_holds, run_judged_once};
#[cfg(verus_keep_ghost)]
use super::serve_proof::theorem_named_serve;
#[cfg(verus_keep_ghost)]
use super::pre::{lemma_pre_intro, lemma_pre_loads, lemma_reachable_meets};
#[cfg(verus_keep_ghost)]
use crate::execution::run::run_miss::lemma_engine_unit_no_miss;
#[cfg(verus_keep_ghost)]
use crate::execution::run::physical_safety::lemma_invocation_physical;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::lemma_frame;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, MemAssert, agree_on, footprint, holds};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::{call_ran, calls_ran, entry_fact, entry_int_pre_holds};
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Unit `u` of invocation `k` met the integer facts of its contract, at the memories of its
/// invocation.
proof fn lemma_unit_ints(d: Deployment, r: Run, k: int, u: int)
    requires
        invocation_physical(d, r.invocations[k]),
        0 <= u < r.invocations[k].units.len(),
        r.invocations[k].units[u].events.len() == contract_of(
            d,
            r.invocations[k].plan,
            u,
        ).events.len(),
    ensures
        all_int_pre(contract_of(d, r.invocations[k].plan, u), r.invocations[k].units[u]),
{
    reveal(invocation_physical);
    let (st, c) = (r.invocations[k], contract_of(d, r.invocations[k].plan, u));
    let ev = st.units[u];
    assert(ev.args == st.args);
    assert forall|j: int| 0 <= j < c.events.len() implies ints_hold(
        #[trigger] c.events[j].int_pre,
        ev.events[j].m0,
        ev.args,
    ) by {
        assert(ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            st.units[u].events[j].m0,
            st.args,
        ));
    }
}

/// A fact that no event before event `e` can break held when the call started, if it holds when `e`
/// starts.
proof fn lemma_fact_at_start(k: KernelContract, ev: UnitEvent, e: int, a: MemAssert)
    requires
        event_chain_ok(ev) && ev.events.len() == k.events.len() && 0 <= e < k.events.len(),
        forall|j: int|
            0 <= j < k.events.len() ==> event_ok(#[trigger] k.events[j], ev.args, ev.events[j]),
        all_int_pre(k, ev),
        entry_fact(k, ev.args, e, a),
        holds(no_codecs(), ev.events[e].m0, ev.args, IMap::empty(), a, IMap::empty()),
    ensures
        holds(no_codecs(), entry(ev), ev.args, IMap::empty(), a, IMap::empty()),
    decreases e,
{
    reveal(entry_fact);
    if e > 0 {
        let (se, before) = (ev.events[e - 1], k.events[e - 1]);
        assert(ev.events[e - 1].m1 == ev.events[e].m0);
        assert(event_ok(before, ev.args, se) && ints_hold(before.int_pre, se.m0, ev.args));
        assert(writes_disjoint_from_fact(before, ev.args, a));
        assert(views_write_bytes(se.m0, ev.args, before.writes).disjoint(
            footprint(se.m1, ev.args, a),
        ));
        assert(agree_on(se.m1, se.m0, footprint(se.m1, ev.args, a))) by {
            assert forall|x: Addr| #[trigger]
                footprint(se.m1, ev.args, a).contains(x) implies se.stores.complement().contains(
                x,
            ) by {
                assert(!views_write_bytes(se.m0, ev.args, before.writes).contains(x));
            }
        }
        lemma_frame(no_codecs(), se.m1, se.m0, ev.args, IMap::empty(), a, IMap::empty());
        assert(entry_fact(k, ev.args, e - 1, a));
        lemma_fact_at_start(k, ev, e - 1, a);
    }
}

/// **The memory that a call started from had the facts that its contract asks of it**, those that a
/// later event alone names among them.
proof fn lemma_start_facts(k: KernelContract, cx: CodecEnv, ev: UnitEvent)
    requires
        event_chain_ok(ev) && meets_frame(k, cx, ev) && all_int_pre(k, ev),
    ensures
        entry_int_pre_holds(k, ev.args, entry(ev)),
{
    reveal(meets_frame);
    reveal(entry_int_pre_holds);
    assert forall|e: int, x: int|
        #![trigger k.events[e].int_pre[x]]
        0 <= e < k.events.len() && 0 <= x < k.events[e].int_pre.len() && entry_fact(
            k,
            ev.args,
            e,
            k.events[e].int_pre[x],
        ) implies !(k.events[e].int_pre[x] is Stores) && holds(
        no_codecs(),
        entry(ev),
        ev.args,
        IMap::empty(),
        k.events[e].int_pre[x],
        IMap::empty(),
    ) by {
        assert(ints_hold(k.events[e].int_pre, ev.events[e].m0, ev.args));
        lemma_fact_at_start(k, ev, e, k.events[e].int_pre[x]);
    }
}

/// Every op of the unit read what its invocation holds and is what its invocation replays.
proof fn lemma_unit_agrees(d: Deployment, r: Run, k: int, u: int)
    requires
        invocations_replay(d, r),
        submission_prefix_rules(d, r),
        loads_agree(d, r),
    ensures
        unit_ops_agree(r, k, u),
{
    lemma_ops_name_events(d, r);
    reveal(unit_ops_agree);
}

/// A finished unit that the engine built makes numbers from numbers: the engine shows it of each
/// such unit (`host_built_ok`).
proof fn lemma_engine_unit_numbers(sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        host_built_ok(sem, d, r),
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len(),
        unit_engine_built(d, r, k, u) && unit_finished(r, k, u),
    ensures
        numbers_stay(sem, contract_of(d, r.invocations[k].plan, u), r.invocations[k].units[u]),
{
}

/// **Every call of a served run ran, and none of its misses is the server's**, under the premises
/// of `theorem_serve`.
pub proof fn lemma_calls_ran(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        seal_data(d, pe) && policy_env_ok(pe) && env_matches(pe, sem) && seal_physical(d),
        reachable(sem, d, r),
    ensures
        calls_ran(sem, d, r),
{
    lemma_pre_intro(pe, sem, d, r);
    lemma_pre_loads(pe, sem, d, r);
    theorem_named_serve(pe, sem, d, r);
    assert(run_judged_once(d, r)) by {
        reveal(named_serve_holds);
    }
    lemma_reachable_meets(sem, d, r);
    lemma_reachable_int_carry(sem, d, r);
    reveal(calls_ran);
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u
            < d.plans[r.invocations[k].plan as int].units.len() implies #[trigger] call_ran(
        sem,
        d,
        r,
        k,
        u,
    ) by {
        reveal(reachable);
        lemma_submission_prefix_rules(d, r);
        lemma_invocation_physical(d, r, k);
        assert(u < r.invocations[k].units.len()) by {
            reveal(invocation_physical);
        }
        assert(r.invocations[k].units[u].events.len() == contract_of(
            d,
            r.invocations[k].plan,
            u,
        ).events.len()) by {
            assert(invocation_framed(sem, d, r.invocations[k]));
            reveal(invocation_framed);
            reveal(meets_frame);
        }
        lemma_unit_finished(d, r, k, u);
        lemma_unit_agrees(d, r, k, u);
        lemma_inputs_named(pe, sem, d, r, k, u);
        lemma_inputs_there(pe, sem, d, r, k, u);
        lemma_unit_ints(d, r, k, u);
        assert(entry_int_pre_holds(
            contract_of(d, r.invocations[k].plan, u),
            r.invocations[k].units[u].args,
            entry(r.invocations[k].units[u]),
        )) by {
            assert(event_chain_ok(r.invocations[k].units[u])) by {
                reveal(invocation_physical);
            }
            assert(meets_frame(
                contract_of(d, r.invocations[k].plan, u),
                sem.codecs,
                r.invocations[k].units[u],
            )) by {
                assert(invocation_framed(sem, d, r.invocations[k]));
                reveal(invocation_framed);
            }
            lemma_start_facts(
                contract_of(d, r.invocations[k].plan, u),
                sem.codecs,
                r.invocations[k].units[u],
            );
        }
        if unit_engine_built(d, r, k, u) {
            lemma_engine_unit_no_miss(sem, d, r, k, u);
            lemma_engine_unit_numbers(sem, d, r, k, u);
            assert(copied_values_exact(
                sem.codecs,
                contract_of(d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            )) by {
                assert(invocation_framed(sem, d, r.invocations[k]));
                reveal(invocation_framed);
                reveal(meets_frame);
                reveal(copied_values_exact);
            }
        }
        reveal(call_ran);
    }
}

} // verus!
