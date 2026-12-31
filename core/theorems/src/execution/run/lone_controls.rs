//! **Plans of one unit, and runs whose entries do not wait: what every such plan and run has.** For
//! the controls of the test crates, which make small runs by hand; no theorem reads it. A change of
//! a rule that breaks one of these facts is then red here, in the core, and not first in a crate of
//! tests.
#[cfg(verus_keep_ghost)]
use super::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Plans
/// A contract of one event that waits for no other, asks no fact before it, and takes and gives no
/// value. A fact after it is allowed.
pub open spec fn lone_contract(k: KernelContract) -> bool {
    &&& k.events.len() == 1 && k.events[0].preds.len() == 0 && k.events[0].int_pre.len() == 0
    &&& k.inputs.len() == 0 && k.body.len() == 0 && k.outputs.len() == 0
}

/// Every plan runs one unit, of such a contract, and has no edge and no entry or exit fact.
#[verifier::opaque]
pub open spec fn lone_plans(d: Deployment) -> bool {
    &&& forall|q: int|
        0 <= q < d.plans.len() ==> (#[trigger] d.plans[q]).units.len() == 1 && d.plans[q].sync
            == ISet::<(nat, nat)>::empty() && d.plans[q].entry.len() == 0 && d.plans[q].exit.len()
            == 0 && d.contracts.contains_key(d.plans[q].units[0].contract)
    &&& forall|c: ContractId| #[trigger]
        d.contracts.contains_key(c) ==> lone_contract(d.contracts[c])
}

/// What that says of plan `q`.
proof fn lemma_lone_plan(d: Deployment, q: nat)
    requires
        lone_plans(d) && q < d.plans.len(),
    ensures
        d.plans[q as int].units.len() == 1 && lone_contract(contract_of(d, q, 0))
            && d.plans[q as int].exit.len() == 0,
{
    reveal(lone_plans);
}

/// One event conflicts with nothing in its own invocation.
proof fn lemma_lone_conflicts(d: Deployment)
    requires
        lone_plans(d),
        forall|q: nat, args: Args, m: Mem|
            q < d.plans.len() && args_ok(d, q, args) ==> #[trigger] event_within_buffers(
                d,
                q,
                0,
                0,
                args,
                m,
            ),
    ensures
        plan_accesses_safe(d),
{
    assert(events_within_buffers(d)) by {
        assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
            #![trigger event_within_buffers(d, q, u, j, args, m)]
            0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
                && args_ok(d, q, args) implies event_within_buffers(d, q, u, j, args, m) by {
            lemma_lone_plan(d, q);
            assert(u == 0 && j == 0);
        }
    }
    assert forall|q: nat, u: int, j: int, u2: int, j2: int|
        q < d.plans.len() implies !#[trigger] plan_unordered(d, q, u, j, u2, j2) by {
        lemma_lone_plan(d, q);
    }
    reveal(plan_accesses_safe);
}

/// An invocation of one such unit is asked no fact and no value, and owes none.
proof fn lemma_lone_step(d: Deployment, st: PlanInvocation, cx: CodecEnv, env: Env)
    requires
        lone_plans(d) && st.plan < d.plans.len() && st.units.len() == 1,
    ensures
        st.units[0].events.len() == 1 ==> events_int_pre(d, st),
        int_exit_holds(d, st) && producers_first(d, st) && unit_inputs_stored(cx, d, st, env, 0)
            && exit_holds(cx, d, st, env),
{
    lemma_lone_plan(d, st.plan);
    assert forall|u: int| 0 <= u < 1 implies (#[trigger] contract_of(d, st.plan, u)).inputs.len()
        == 0 by {
        assert(u == 0);
    }
    assert forall|u: int, j: int| 0 <= u < 1 && 0 <= j < 1 implies (#[trigger] contract_of(
        d,
        st.plan,
        u,
    ).events[j]).int_pre.len() == 0 by {
        assert(u == 0 && j == 0);
    }
}

/// A step of such plans has nothing to produce, to read or to leave.
proof fn lemma_lone_values(d: Deployment, w: EvaluationContext, st: PlanInvocation, env: Env)
    requires
        lone_plans(d) && reach_premises(d, w, st, env),
    ensures
        producers_first(d, st),
        forall|u: int|
            0 <= u < st.units.len() && #[trigger] outputs_before(w.codecs, d, st, env, u)
                ==> unit_inputs_stored(w.codecs, d, st, env, u),
        exit_holds(w.codecs, d, st, env),
{
    lemma_lone_plan(d, st.plan);
    lemma_lone_step(d, st, w.codecs, env);
    assert(st.units.len() == 1);
}

/// So every fact and value that a plan asks for has its giver.
proof fn lemma_lone_reaching(d: Deployment)
    requires
        lone_plans(d),
    ensures
        reaching_defs_ok(d),
{
    assert(int_facts_sourced(d)) by {
        assert forall|q: nat, u: int, j: int|
            q < d.plans.len() && #[trigger] plan_event(d, q, u, j) implies contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() == 0 by {
            lemma_lone_plan(d, q);
        }
        reveal(lone_plans);
    }
    assert(reaching_defs_int_ok(d)) by {
        assert forall|st: PlanInvocation| #[trigger]
            invocation_shape_ok(d, st) && invocation_args_ok(d, st) implies events_int_pre(d, st)
            && int_exit_holds(d, st) by {
            lemma_lone_plan(d, st.plan);
            lemma_lone_step(d, st, arbitrary(), arbitrary());
        }
    }
    assert(reaching_values_ok(d)) by {
        assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
            reach_premises(d, w, st, env) implies {
            &&& producers_first(d, st)
            &&& forall|u: int|
                0 <= u < st.units.len() && #[trigger] outputs_before(w.codecs, d, st, env, u)
                    ==> unit_inputs_stored(w.codecs, d, st, env, u)
            &&& outputs_before(w.codecs, d, st, env, st.units.len() as int) ==> exit_holds(
                w.codecs,
                d,
                st,
                env,
            )
        } by {
            lemma_lone_values(d, w, st, env);
        }
    }
}

/// **Such plans are sealed**, once their launches sit on their devices and their accesses lie in
/// their frames.
pub proof fn lemma_lone_sealed(d: Deployment)
    requires
        lone_plans(d),
        devices_ok(d) && events_touch_own_devices(d) && joints_plain(d)
            && collectives_call_every_device(d),
        forall|q: nat, args: Args, m: Mem|
            q < d.plans.len() && args_ok(d, q, args) ==> #[trigger] event_within_buffers(
                d,
                q,
                0,
                0,
                args,
                m,
            ),
    ensures
        seal_physical(d),
{
    lemma_lone_conflicts(d);
    lemma_lone_reaching(d);
    reveal(lone_plans);
}

// ---------------------------------------------------------------- Runs
/// Every entry is an `Op` that waits for nothing and held no token; and in each log the entries
/// stand in the order of their occurrences, with growing numbers, each on a stream of its own. (Two
/// entries of one stream are ordered by it, waits or not.)
#[verifier::opaque]
pub open spec fn quiet_logs(r: Run) -> bool {
    &&& forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> (
        #[trigger] r.logs[x][n] matches Submission::Op { waits, known, .. } && waits == ISet::<
            Wait,
        >::empty() && known == ISet::<Know>::empty())
    &&& forall|x: DeviceId, n: int, n2: int|
        r.logs.contains_key(x) && 0 <= n < n2 < r.logs[x].len() ==> ref_lt(
            (#[trigger] r.logs[x][n])->Op_at,
            (#[trigger] r.logs[x][n2])->Op_at,
        ) && r.logs[x][n]->Op_num < r.logs[x][n2]->Op_num && r.logs[x][n]->Op_stream
            != r.logs[x][n2]->Op_stream
}

/// Nothing waits for anything, so the run has no fence.
pub proof fn lemma_quiet_no_wait(r: Run)
    requires
        quiet_logs(r),
    ensures
        forall|a: Part, b: Part| !#[trigger] waits_for(r.logs, a, b),
        run_fences(r) == ISet::<(EventRef, EventRef)>::empty(),
        submitted_waits(r.logs) == ISet::<(EventRef, EventRef)>::empty(),
{
    reveal(quiet_logs);
    reveal(entry_has);
    assert forall|a: Part, b: Part| !#[trigger] waits_for(r.logs, a, b) by {
        assert(!stream_wait(r.logs, a, b)) by {
            reveal(stream_wait);
        }
        assert(!captured_wait(r.logs, a, b)) by {
            reveal(captured_wait);
        }
        assert(!device_wait(r.logs, a, b)) by {
            reveal(device_wait);
        }
        assert(!host_seen_wait(r.logs, a, b)) by {
            reveal(host_seen_wait);
        }
        reveal(waits_for);
        reveal(wait_kind);
    }
    reveal(submitted_waits);
    reveal(run_fences);
    assert(submitted_waits(r.logs) =~= ISet::<(EventRef, EventRef)>::empty());
}

/// Two ops with no edge between any have no path: there is no first step.
proof fn lemma_no_path(d: Deployment, f: Fences, t: DeviceTrace, i: int, i2: int)
    requires
        forall|a: int, b: int|
            0 <= a < t.ops.len() && 0 <= b < t.ops.len() ==> !#[trigger] hb_edge(
                d,
                f,
                t.ops[a],
                t.ops[b],
            ),
    ensures
        !hb(d, f, t, i, i2),
{
    if hb(d, f, t, i, i2) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
        let k: int = 0;
        assert(0 <= path[k] < t.ops.len() && 0 <= path[k + 1] < t.ops.len());
        assert(hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
    }
}

/// So nothing orders two ops of such plans.
pub proof fn lemma_quiet_unordered(d: Deployment, r: Run)
    requires
        lone_plans(d) && quiet_logs(r),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> op_in_plan(d, #[trigger] r.trace.ops[i]),
    ensures
        forall|i: int, i2: int| !#[trigger] hb(d, run_fences(r), r.trace, i, i2),
{
    reveal(lone_plans);
    lemma_quiet_no_wait(r);
    let (f, t) = (run_fences(r), r.trace);
    assert forall|a: int, b: int|
        0 <= a < t.ops.len() && 0 <= b < t.ops.len() implies !#[trigger] hb_edge(
        d,
        f,
        t.ops[a],
        t.ops[b],
    ) by {
        let (x, y) = (t.ops[a], t.ops[b]);
        assert(op_in_plan(d, x) && op_in_plan(d, y));
        assert(d.plans[x.plan as int].units.len() == 1 && d.plans[y.plan as int].units.len() == 1);
        assert(lone_contract(contract_of(d, x.plan, 0)) && lone_contract(
            contract_of(d, y.plan, 0),
        ));
        assert(x.unit == 0 && y.unit == 0 && y.local == 0);
    }
    assert forall|i: int, i2: int| !#[trigger] hb(d, f, t, i, i2) by {
        lemma_no_path(d, f, t, i, i2);
    }
}

/// **Such a run keeps every rule about waits, tokens and replays.** Left to its maker: the slots
/// (or `lemma_quiet_slots`), what its calls are (`submitted_launches_ok`, `comm_ordered`), which
/// ops ran (`ops_name_events`, `early_parts_apart`), and the host's rules.
pub proof fn lemma_quiet_rules(d: Deployment, r: Run)
    requires
        lone_plans(d) && quiet_logs(r),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> op_in_plan(d, #[trigger] r.trace.ops[i]),
    ensures
        submissions_at_most_once(r) && logs_ordered(r) && tokens_ok(r),
        waits_named(d, r) && waits_backed_by_tokens(d, r) && replays_match(d, r),
        fences_forward(r) && waits_cover_hb(d, r),
{
    reveal(lone_plans);
    reveal(quiet_logs);
    reveal(entry_has);
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
        assert forall|x: DeviceId, n: int, n2: int, e: EventRef| #[trigger]
            logged(r.logs, x, n, e) && #[trigger] logged(r.logs, x, n2, e) implies n == n2 by {
            assert(r.logs[x][n]->Op_at == e && r.logs[x][n2]->Op_at == e);
        }
    }
    assert(logs_ordered(r)) by {
        reveal(logs_ordered);
    }
    assert(tokens_ok(r)) by {
        reveal(tokens_ok);
    }
    assert(waits_named(d, r)) by {
        reveal(waits_named);
    }
    assert(waits_backed_by_tokens(d, r)) by {
        reveal(waits_backed_by_tokens);
    }
    assert(replays_match(d, r)) by {
        reveal(replays_match);
        reveal(replay_ok);
    }
    lemma_quiet_no_wait(r);
    lemma_quiet_unordered(d, r);
    assert(plan_edges_logged(d, r)) by {
        reveal(plan_edges_logged);
        assert forall|e1: EventRef, e2: EventRef| !#[trigger] plan_edge(d, r, e1, e2) by {
            if plan_edge(d, r, e1, e2) {
                let q = r.invocations[e2.step as int].plan;
                assert(d.plans[q as int].units.len() == 1 && lone_contract(contract_of(d, q, 0)));
            }
        }
    }
    assert(ordered_parts_have_waits(d, r)) by {
        reveal(ordered_parts_have_waits);
    }
}

/// With no upload and nothing staged, no slot is in use.
pub proof fn lemma_quiet_slots(d: Deployment, r: Run)
    requires
        quiet_logs(r),
        forall|x: DeviceId, n: int|
            r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> (
            #[trigger] r.logs[x][n])->Op_staged is None && !is_upload(d, r, r.logs[x][n]->Op_at),
    ensures
        slots_kept(d, r) && uploads_staged(d, r),
{
    reveal(quiet_logs);
    reveal(entry_has);
    reveal(slots_kept);
    reveal(uploads_staged);
}

// ---------------------------------------------------------------- The conditions are not idle
/// Refused as `lone_plans`: a plan with an edge.
proof fn control_edge_is_not_lone(d: Deployment, q: int, e: (nat, nat))
    requires
        0 <= q < d.plans.len() && d.plans[q].sync.contains(e),
    ensures
        !lone_plans(d),
{
    reveal(lone_plans);
}

/// Refused as `quiet_logs`: an entry that waits; and two entries of one stream, though neither
/// waits, since the stream orders them.
proof fn control_not_quiet(r: Run, x: DeviceId, n: int, w: Wait)
    requires
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && r.logs[x][n] is Op,
        entry_waits(r.logs[x][n]).contains(w) || (n > 0 && r.logs[x][0] is Op
            && r.logs[x][0]->Op_stream == r.logs[x][n]->Op_stream),
    ensures
        !quiet_logs(r),
{
    reveal(quiet_logs);
    if entry_waits(r.logs[x][n]).contains(w) {
        assert(r.logs[x][n]->Op_waits.contains(w));
    } else {
        assert(r.logs[x][0]->Op_stream == r.logs[x][n]->Op_stream);
    }
}

} // verus!
