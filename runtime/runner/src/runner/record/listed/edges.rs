//! **What row 31 reads, from the session's list**, for any number of GPUs and with replays.
//! `lemma_edges_ctx` is the one lemma that gives `edges_ctx`. Each premise comes from the list
//! itself (`listed`), from verified startup or from the plan verifier. The one exception is
//! `reads_wait_named`: the readback that a host read waits on is the one that its plan names. The
//! list takes any readback of the read's record, so it does not say that.
//!
//! It names none of the six facts that rest on the submitter's rules.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::edges_logged::{
    edges_ctx, held_nonempty, host_ops, lemma_entry_listed, read_units_listed, reads_own_owner,
    reads_wait_named, recs_in_order, recs_owners_fit, owners_match, works_cover_all,
};
#[cfg(verus_keep_ghost)]
use super::super::logged_all::{lemma_part_listed, records_cover, steps_of_subs, ExitReads};
#[cfg(verus_keep_ghost)]
use super::super::replayed::lemma_replay_lists;
#[cfg(verus_keep_ghost)]
use super::super::owner_order::{holds_token, lemma_sets_named, sets_named};
#[cfg(verus_keep_ghost)]
use crate::runner::held::waits_name_earlier;
#[cfg(verus_keep_ghost)]
use crate::runner::order::logs::{graphs_keep_plan, logs_in_order};
#[cfg(verus_keep_ghost)]
use crate::runner::plan_meet::reads::{lemma_read_alone, reads_have_own_hosts};
#[cfg(verus_keep_ghost)]
use crate::runner::plan_meet::{
    event_at, events_in, host_only, meet_cases, preds_share, read_of, runs_on,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, plans_forward, plans_have_contracts};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_num, is_event, logged, parts};

verus! {

// ---------------------------------------------------------------- What the list alone gives
/// A host's log holds `Op`s and `Saw`s only: a replay is of launches, which are on a device.
proof fn lemma_host_ops<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
)
    requires
        entries_placed(k, s, recs, reads),
    ensures
        host_ops(s),
{
    reveal(host_ops);
    assert forall|owner: LogOwner, n: int|
        owner is Host && owner_in(s, owner) && 0 <= n < log_of(
            s,
            owner,
        ).len() implies #[trigger] log_of(s, owner)[n] is Op || log_of(s, owner)[n] is Saw by {
        let ent = log_of(s, owner)[n];
        if ent is Replay {
            let (q, i) = lemma_logged_replay(k, s, recs, reads, owner, n);
            let rec = (recs[q].k, recs[q].frame, recs[q].ws);
            let fr = lemma_replay_lists(
                rec,
                i,
                owner_id(s, owner),
                ent,
                captures_of(s, owner),
                recs[q].held,
            );
            reveal(run_of_record);
            assert(fr.1[i - fr.0].ix == fr.1[i - fr.0].ix);
            assert(rec.2[fr.0 + (i - fr.0)].owner is Device);
        }
    }
}

/// A `Done` that the list has names its entry's occurrence, so it holds a token.
proof fn lemma_done_nonempty<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    ts: ISet<Know>,
) -> (kn: Know)
    requires
        submissions_logged(s, recs),
        host_reads_logged(s, reads),
        done_listed(s, recs, reads, ts),
    ensures
        ts.contains(kn),
{
    reveal(done_listed);
    reveal(entry_dones);
    if exists|p: int, i: int|
        0 <= p < recs.len() && 0 <= i < recs[p].placed.len() && #[trigger] done_of_event(
            s,
            recs[p],
            i,
            ts,
        ) {
        let (p, i) = choose|p: int, i: int|
            0 <= p < recs.len() && 0 <= i < recs[p].placed.len() && #[trigger] done_of_event(
                s,
                recs[p],
                i,
                ts,
            );
        lemma_submission_logged(s, recs, p, i);
        let (owner, e) = (recs[p].ws[i].owner, occurrence(recs[p].k, recs[p].ws[i]));
        let ent = log_of(s, owner)[recs[p].placed[i].1 as int];
        assert(entry_has(ent, e));
        let kn = Know::Done(s.sid(), entry_num(ent), e, owner_id(s, owner));
        assert(entry_dones(s.sid(), owner_id(s, owner), ent).contains(kn));
        kn
    } else {
        let q = choose|q: int| 0 <= q < reads.len() && #[trigger] is_done_of_read(s, reads[q], ts);
        let x = reads[q];
        reveal(host_reads_logged);
        let ent = s.hosts()[x.j as int].log()[x.n as int];
        assert(entry_has(ent, x.at)) by {
            reveal(entry_has);
        }
        let kn = Know::Done(s.sid(), entry_num(ent), x.at, s.hosts()[x.j as int].host());
        assert(entry_dones(s.sid(), s.hosts()[x.j as int].host(), ent).contains(kn));
        kn
    }
}

/// Every set of tokens that a listed record's call held holds a token.
proof fn lemma_held_nonempty<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
)
    requires
        submissions_logged(s, recs),
        submissions_held(s, recs),
        host_reads_logged(s, reads),
        held_named(s, recs, reads),
    ensures
        held_nonempty(recs),
{
    reveal(held_nonempty);
    assert forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len() implies #[trigger] sets_named(
        recs[q].held[i].1,
    ) by {
        lemma_submission_held(s, recs, q);
        assert(held_listed(s, recs, reads, recs[q])) by {
            reveal(held_named);
        }
        let ts = recs[q].held[i].1;
        assert forall|t: int| 0 <= t < ts.len() implies holds_token(#[trigger] ts[t]) by {
            assert(done_listed(s, recs, reads, ts[t])) by {
                reveal(held_listed);
                assert(recs[q].held[i] == recs[q].held[i]);
            }
            let kn = lemma_done_nonempty(s, recs, reads, ts[t]);
            reveal(holds_token);
            assert(ts[t].contains(kn));
        }
        lemma_sets_named(ts);
    }
}

/// Every record's work list is in order, and its host work is what is on its one host.
proof fn lemma_recs_fit<'a, B: Backend>(recs: Seq<InvocationSubmission<'a>>, n: nat, s: Sides<B>)
    requires
        records_fit(recs, n, s),
    ensures
        recs_in_order(recs),
        recs_owners_fit(recs),
{
    reveal(recs_in_order);
    reveal(recs_owners_fit);
    assert forall|q: int, i: int| 0 <= q < recs.len() && 0 <= i < recs[q].ws.len() implies ((
    #[trigger] recs[q].ws[i]).work is Host <==> recs[q].ws[i].owner is Host) by {
        assert(works_fit(recs[q].ws, n, s));
    }
    assert forall|q: int, i1: int, i2: int|
        0 <= q < recs.len() && 0 <= i1 < recs[q].ws.len() && 0 <= i2 < recs[q].ws.len() && (
        #[trigger] recs[q].ws[i1]).work is Host && (
        #[trigger] recs[q].ws[i2]).work is Host implies recs[q].ws[i1].owner
        == recs[q].ws[i2].owner by {
        assert(works_fit(recs[q].ws, n, s));
    }
}

// ---------------------------------------------------------------- What the list gives with the
// plans
/// **No item of a listed record is of a unit that reads an exit fact** (`xs`, by plan): the host
/// makes those reads after the record, and the list keeps them apart (`LoggedHostRead`).
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the list's items; the session's giver shows it
#[verifier::opaque]
pub open spec fn items_no_read<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    subs: Seq<SubmittedInvocation>,
    xs: ExitReads,
) -> bool {
    forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].ws.len() ==> !read_of(
            xs(subs[q].plan as int),
            (#[trigger] recs[q].ws[i]).unit as int,
        )
}

/// Every part of every event of a listed record has an item, but for the reads of exit facts.
proof fn lemma_cover_all<'a, B: Backend>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    xs: ExitReads,
    recs: Seq<InvocationSubmission<'a>>,
    subs: Seq<SubmittedInvocation>,
)
    requires
        steps_of_subs(d, r, subs),
        recs.len() == subs.len(),
        records_cover(d, s, xs, recs, subs),
    ensures
        works_cover_all(d, r, s, recs, xs),
{
    reveal(works_cover_all);
    assert forall|e: EventRef, x: DeviceId|
        e.step < recs.len() && is_event(d, r, e) && !read_of(
            xs(r.invocations[e.step as int].plan as int),
            e.unit as int,
        ) && #[trigger] parts(d, r, e).contains(x) implies exists|i: int|
        0 <= i < recs[e.step as int].ws.len() && #[trigger] occurrence(
            e.step,
            recs[e.step as int].ws[i],
        ) == e && owner_in(s, recs[e.step as int].ws[i].owner) && owner_id(
            s,
            recs[e.step as int].ws[i].owner,
        ) == x by {
        let i = lemma_part_listed(d, r, s, xs, (recs, subs), e, x);
        assert(occurrence(e.step, recs[e.step as int].ws[i]) == e);
    }
}

/// **A read unit that is on a log is a host read of the list**: it is no item of its record.
proof fn lemma_read_units_listed<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    dx: DeploymentData,
    r: Run,
    xs: ExitReads,
)
    requires
        s.inv(),
        entries_placed(k, s, l.0, l.1),
        submissions_logged(s, l.0),
        submissions_held(s, l.0),
        submissions_numbered(l.0),
        recs_in_order(l.0),
        s.logs_are(r.logs),
        logs_in_order(r),
        steps_of_subs(dx.den(), r, l.2),
        l.0.len() == l.2.len(),
        items_no_read(l.0, l.2, xs),
    ensures
        read_units_listed(dx, r, l.1, xs),
{
    let (recs, reads, subs) = l;
    reveal(read_units_listed);
    assert forall|e: EventRef, x: DeviceId, n: int|
        is_event(dx.den(), r, e) && read_of(
            xs(r.invocations[e.step as int].plan as int),
            e.unit as int,
        ) && #[trigger] logged(r.logs, x, n, e) implies exists|q: int|
        0 <= q < reads.len() && (#[trigger] reads[q]).at == e by {
        lemma_entry_listed(k, s, recs, reads, r, (x, n, e));
        if !(exists|q: int| 0 <= q < reads.len() && (#[trigger] reads[q]).at == e) {
            let q = e.step as int;
            let i = choose|i: int|
                0 <= i < recs[q].ws.len() && #[trigger] occurrence(e.step, recs[q].ws[i]) == e;
            assert(r.invocations[q].plan == subs[q].plan) by {
                reveal(steps_of_subs);
            }
            reveal(items_no_read);
            assert(recs[q].ws[i].unit == e.unit);
        }
    }
}

/// Every read of an exit fact has its host to itself.
proof fn lemma_own_owner(dx: DeploymentData, xs: ExitReads)
    requires
        forall|q: int| 0 <= q < dx.plans@.len() ==> #[trigger] reads_have_own_hosts(dx, q, xs(q)),
    ensures
        reads_own_owner(dx, xs),
{
    reveal(reads_own_owner);
    assert forall|q: int, u: int|
        #![trigger read_of(xs(q), u), dx.plans@[q]]
        0 <= q < dx.plans@.len() && 0 <= u < dx.plans@[q].units@.len() && read_of(
            xs(q),
            u,
        ) implies {
        &&& events_in(dx, q, u) == 1
        &&& exists|h: u64| #[trigger]
            host_only(dx, event_at(dx, q, u, 0), h) && forall|w: int, c: int|
                #![trigger runs_on(event_at(dx, q, w, c), h)]
                0 <= w < dx.plans@[q].units@.len() && w != u && 0 <= c < events_in(dx, q, w)
                    ==> !runs_on(event_at(dx, q, w, c), h)
    } by {
        assert(reads_have_own_hosts(dx, q, xs(q)));
        let h = lemma_read_alone(dx, q, xs(q), u);
    }
}

/// **`edges_ctx` from the session's list**: the list against the logs, the devices and hosts, what
/// verified startup checked of each plan, and that each host read waits on its plan's readback.
/// `dx` is the plans and each plan's reads of exit facts.
pub proof fn lemma_edges_ctx<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    dr: (Deployment, Run),
    dx: (DeploymentData, ExitReads),
)
    requires
        listed(k, s, l, dr.0),
        s.inv() && s.logs_are(dr.1.logs) && logs_in_order(dr.1) && waits_name_earlier(dr.1)
            && graphs_keep_plan(dr.0, dr.1),
        owners_match(dr.0, s),
        input_bounds_ok(dx.0) && dr.0 == dx.0.den() && plans_forward(dr.0) && plans_have_contracts(
            dr.0,
        ),
        forall|q: int| 0 <= q < dx.0.plans@.len() ==> #[trigger] meet_cases(dx.0, q, dx.1(q)),
        forall|q: int| 0 <= q < dx.0.plans@.len() ==> #[trigger] preds_share(dx.0, q),
        forall|q: int|
            0 <= q < dx.0.plans@.len() ==> #[trigger] reads_have_own_hosts(dx.0, q, dx.1(q)),
        steps_of_subs(dr.0, dr.1, l.2),
        records_cover(dr.0, s, dx.1, l.0, l.2),
        items_no_read(l.0, l.2, dx.1),
        reads_wait_named(dx.0, dr.1, l.1, dx.1),
    ensures
        edges_ctx(k, s, (l.0, l.1), dr, dx),
{
    let (recs, reads, subs) = l;
    let (d, r) = dr;
    reveal(listed);
    assert(recs.len() == subs.len()) by {
        reveal(subs_fit);
    }
    lemma_host_ops(k, s, recs, reads);
    lemma_held_nonempty(s, recs, reads);
    lemma_recs_fit(recs, k.1.len() as nat, s);
    lemma_cover_all(d, r, s, dx.1, recs, subs);
    lemma_read_units_listed(k, s, l, dx.0, r, dx.1);
    lemma_own_owner(dx.0, dx.1);
    assert forall|q: int| #![trigger dx.0.plans@[q]] 0 <= q < dx.0.plans@.len() implies meet_cases(
        dx.0,
        q,
        dx.1(q),
    ) && preds_share(dx.0, q) by {
        assert(meet_cases(dx.0, q, dx.1(q)));
        assert(preds_share(dx.0, q));
    }
    reveal(edges_ctx);
}

} // verus!
