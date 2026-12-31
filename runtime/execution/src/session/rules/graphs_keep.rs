//! **The session's graphs keep the plan's order** (`graphs_keep_plan`), from the session's list
//! alone, for a graph of any number of lines.
//!
//! A replay entry of the session's logs is a slice of a listed record (`lemma_logged_replay`), also
//! of a record that failed half way. Its edges are the order that its graph keeps, and that
//! order has every pair that the items of the slice name (`keeps_after`). What an item names is
//! what the record's plan puts before its event (`item_after`). So two calls of one graph which
//! the plan orders are joined by an edge, whatever way the plan's order goes. Of two that it leaves
//! unordered nothing is said.
//!
//! Group: the submission rules. It names and uses no trusted premise about devices.
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::built::{built, built_item},
    crate::session::control::planned::{
        item_after, lemma_planned_at, record_planned, runs_subs, works_planned,
    },
    crate::session::opened_plans::OpenedPlans,
    crate::session::producer::{lemma_holds_run, lemma_listed_steps},
    crate::session::session_run::{lemma_session_runs, session_runs, SessionParts},
    coral_runtime_runner::runner::order::logs::{edge_path, graphs_keep_plan},
    coral_runtime_runner::runner::record::kept::{
        lemma_logged_replay, LoggedHostRead, InvocationSubmission,
    },
    coral_runtime_runner::runner::record::listed::{
        lemma_listed_entries, listed, owners::lemma_listed_number,
    },
    coral_runtime_runner::runner::record::logged_all::steps_of_subs,
    coral_runtime_runner::runner::record::replayed::{
        lemma_replay_keeps_after, lemma_replay_lists_on, lemma_replay_run,
    },
    coral_runtime_runner::runner::record::{
        lemma_device_owner, lemma_host_owner, lemma_item_parts, log_of, occurrence, replay_of,
        run_of_record, LogOwner,
    },
    coral_runtime_runner::runner::run_order::plan_before,
    coral_runtime_runner::runner::sides::{run_log, Sides},
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_spec::execution::plan_verifier::{
        contract_of, plan_hb, plan_unit, plans_forward, Deployment, SemanticsEnv,
    },
    coral_spec::execution::kernel_contract::EventId,
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::written::SubmittedInvocation,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// The plan's order goes forward: of two events that it orders, the one of the earlier occurrence
/// comes first.
proof fn lemma_ordered_forward(d: Deployment, r: Run, e1: EventRef, e2: EventRef)
    requires
        plans_forward(d),
        plan_ordered(d, r, e1, e2) && ref_lt(e1, e2),
        r.invocations[e1.step as int].plan < d.plans.len(),
        d.contracts.contains_key(
            plan_unit(d, r.invocations[e1.step as int].plan, e1.unit as int).contract,
        ),
        e1.local < contract_of(d, r.invocations[e1.step as int].plan, e1.unit as int).events.len(),
    ensures
        e1.step == e2.step,
        plan_before(
            d,
            r.invocations[e2.step as int].plan,
            e2.unit as int,
            e2.local as int,
        ).contains((e1.unit, e1.local)),
{
    reveal(plan_ordered);
    reveal(plan_before);
    let q = r.invocations[e1.step as int].plan;
    if plan_hb(d, q, e2.unit as int, e2.local as int, e1.unit as int, e1.local as int) {
        // Then the later occurrence would come first.
        if e1.unit == e2.unit {
            let c = plan_unit(d, q, e1.unit as int).contract;
            let preds = d.contracts[c].events[e1.local as int].preds;
            let p = choose|p: int| 0 <= p < preds.len() && preds[p] == EventId(e2.local);
            assert(d.contracts[c].events[e1.local as int].preds[p].0 < e1.local);
        } else {
            assert(d.plans[q as int].sync.contains((e2.unit, e1.unit)));
        }
        assert(false);
    }
}

/// Item `i` of the listed record `q` names what the record's plan puts before it.
proof fn lemma_item_after<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    q: int,
    i: int,
)
    requires
        works_planned(d, s, host, o, l),
        0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len(),
    ensures
        item_after(d, l.1[q].plan, l.0[q].ws[i]),
{
    reveal(works_planned);
    assert(record_planned(d, s, host, o, l.0[q].k, l.1[q], l.0[q].ws));
    reveal(record_planned);
}

/// Two occurrences of entry `at.1` of device `at.0`'s log which the plan orders are joined by an
/// edge of the entry.
proof fn lemma_entry_keeps_plan<'a, B: Backend, K: HostKernel<B>>(
    sides: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    dr: (Deployment, Run),
    at: (DeviceId, int),
    e: (EventRef, EventRef),
)
    requires
        sides.logs_are(dr.1.logs),
        listed(host, sides, l, dr.0),
        works_planned(dr.0, sides, host, o, (l.0, l.2)),
        runs_subs(dr.1, l.2) && steps_of_subs(dr.0, dr.1, l.2),
        plans_forward(dr.0),
        logged(dr.1.logs, at.0, at.1, e.0) && logged(dr.1.logs, at.0, at.1, e.1),
        ref_lt(e.0, e.1) && plan_ordered(dr.0, dr.1, e.0, e.1),
    ensures
        entry_edges(dr.1.logs[at.0][at.1]).contains(e),
{
    let (d, r) = dr;
    let (dev, n) = at;
    let s = r.logs[dev][n];
    reveal(entry_has);
    if !(s is Replay) {
        return;
    }
    reveal(Sides::logs_are);
    sides.lemma_counts();
    lemma_listed_entries(host, sides, l, d);
    let ds = sides.devices();
    let hs = sides.hosts();
    if exists|x: int| 0 <= x < ds.len() && #[trigger] ds[x].view().device == dev {
        let x = choose|x: int| 0 <= x < ds.len() && #[trigger] ds[x].view().device == dev;
        let row = LogOwner::Device(x as usize);
        lemma_device_owner(sides, x as usize);
        assert(r.logs[dev] == run_log(ds[x].view()));
        assert(log_of(sides, row) == r.logs[dev]);
        let qi = lemma_logged_replay(host, sides, l.0, l.1, row, n);
        let rec = (l.0[qi.0].k, l.0[qi.0].frame, l.0[qi.0].ws);
        let fr = lemma_replay_run(rec, qi.1, dev, s, ds[x].view().captured, l.0[qi.0].held);
        lemma_planned_at(d, r, sides, host, o, l, qi.0);
        let j = choose|j: int|
            0 <= j < s->Replay_launches.len() && (#[trigger] s->Replay_launches[j]).0 == e.0;
        let i = lemma_replay_lists_on(rec, fr.0, fr.1, dev, s, j);
        assert(0 <= i < rec.2.len()) by {
            reveal(run_of_record);
        }
        lemma_item_parts(sides, rec.0, rec.2[i]);
        assert(built_item::<B, K>(d, r, sides, host, qi.0 as nat, rec.2, i)) by {
            reveal(built);
        }
        reveal(built_item);
        lemma_listed_number(host, sides, l, d);
        assert(r.invocations[qi.0].plan < d.plans.len()) by {
            reveal(steps_of_subs);
        }
        lemma_ordered_forward(d, r, e.0, e.1);
        assert forall|i: int|
            0 <= i < rec.2.len() && #[trigger] occurrence(rec.0, rec.2[i])
                == e.1 implies rec.2[i].after@.contains((e.0.unit, e.0.local)) by {
            lemma_item_after(d, sides, host, o, (l.0, l.2), qi.0, i);
            lemma_item_parts(sides, rec.0, rec.2[i]);
        }
        lemma_replay_keeps_after(rec, fr, dev, s, ds[x].view().captured, l.0[qi.0].held, e);
    } else {
        // A host captures nothing, so it has no replay.
        let j = choose|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == dev;
        let row = LogOwner::Host(j as usize);
        lemma_host_owner(sides, j as usize);
        assert(r.logs[dev] == hs[j].log());
        assert(log_of(sides, row) == r.logs[dev]);
        let qi = lemma_logged_replay(host, sides, l.0, l.1, row, n);
        let rec = (l.0[qi.0].k, l.0[qi.0].frame, l.0[qi.0].ws);
        let fr = lemma_replay_run(
            rec,
            qi.1,
            dev,
            s,
            IMap::<nat, RecordedGraph>::empty(),
            l.0[qi.0].held,
        );
        reveal(replay_of);
    }
}

/// **A graph keeps the plan's order of its calls**: the session's part of what `parts_ordered`
/// rests on.
pub proof fn lemma_session_keeps_plan<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
        plans_forward(d),
    ensures
        graphs_keep_plan(d, r),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_listed_steps(d, r, h.lists.2);
    reveal(graphs_keep_plan);
    assert forall|x: DeviceId, n: int, e1: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e1) && #[trigger] logged(r.logs, x, n, e2) && ref_lt(e1, e2)
            && plan_ordered(d, r, e1, e2) implies edge_path(entry_edges(r.logs[x][n]), e1, e2) by {
        lemma_entry_keeps_plan(h.sides, h.host, h.opened.0, h.lists, (d, r), (x, n), (e1, e2));
        let p = seq![e1, e2];
        assert(entry_edges(r.logs[x][n]).contains((p[0], p[1])));
        assert(p.len() >= 2 && p[0] == e1 && p.last() == e2);
        reveal(edge_path);
    }
}

} // verus!
