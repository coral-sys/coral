//! **Each host read waits on the one readback that copies its bytes, and no readback is without a
//! read** (`check_reads_paired`, `count_readbacks`, once a plan at open). A record brings back one
//! outbox for each readback, and the session reads one outbox for each host read: so a plan has as
//! many of the one as of the other (`readback_count`), and `events_of` pairs a read with an entry
//! of its list (`PlannedHostRead::readback`). The pair is right when that readback is the only
//! event of the plan that the runner's third case joins to the read (`read_case`): a copy to the
//! read's host of a buffer that the read reads, in a unit that the read names in its waits. With a
//! second one the session could wait on the wrong copy, and the plan's edge from the other would
//! have no wait.
use super::*;
use crate::runner::plan_events::{Doing, PlanEvent, PlanEvents};
#[cfg(verus_keep_ghost)]
use crate::runner::record::edges_logged::read_case;

verus! {

/// The number of readbacks among the first `n` entries of `out`.
// verus-lint: allow(no-new-open-spec): a count over the list, which the session compares with the same count over a record's work
pub open spec fn readback_count(out: Seq<PlanEvent>, n: int) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        readback_count(out, n - 1) + (if out[n - 1].doing is Read {
            1nat
        } else {
            0nat
        })
    }
}

/// Some host makes event `ua` of plan `q` a readback that the read of unit `u`, the unit's one
/// event, waits on.
spec fn lands_for(d: DeploymentData, q: int, xs: Seq<PlanRead>, ua: (int, int), u: int) -> bool {
    exists|h: u64| #[trigger] read_case(d, q, xs, ua, (u, 0), h)
}

/// Entry `ev` is the one readback that the read of unit `u` waits on.
spec fn waits_on_one(d: DeploymentData, q: int, xs: Seq<PlanRead>, u: int, ev: PlanEvent) -> bool {
    &&& ev.doing is Read
    &&& ev.unit < d.plans@[q].units@.len() && ev.local < events_in(d, q, ev.unit as int)
    &&& forall|v: int, j: int|
        0 <= v < d.plans@[q].units@.len() && 0 <= j < events_in(d, q, v) ==> (#[trigger] lands_for(
            d,
            q,
            xs,
            (v, j),
            u,
        ) <==> v == ev.unit && j == ev.local)
}

/// **Each read of `xs` waits on exactly the readback that `pe` pairs it with**, among all events of
/// plan `q`.
pub closed spec fn reads_paired(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    pe: PlanEvents,
) -> bool {
    &&& pe.reads@.len() == xs.len()
    &&& forall|x: int|
        #![trigger pe.reads@[x]]
        0 <= x < xs.len() ==> pe.reads@[x].unit == xs[x].0 && pe.reads@[x].readback
            < pe.events@.len() && waits_on_one(
            d,
            q,
            xs,
            xs[x].0 as int,
            pe.events@[pe.reads@[x].readback as int],
        )
}

/// **What `reads_paired` says of read `x`**, for a reader outside this module: its pair is a
/// readback of the list, some host makes that the readback on which the read waits, and no other
/// event is one for any host.
pub proof fn lemma_read_paired(d: DeploymentData, q: int, xs: Seq<PlanRead>, pe: PlanEvents, x: int)
    requires
        reads_paired(d, q, xs, pe),
        0 <= x < xs.len(),
    ensures
        ({
            let (r, u) = (pe.reads@[x], xs[x].0 as int);
            let ev = pe.events@[r.readback as int];
            &&& r.unit == u && r.readback < pe.events@.len() && ev.doing is Read
            &&& ev.unit < d.plans@[q].units@.len() && ev.local < events_in(d, q, ev.unit as int)
            &&& exists|h: u64| #[trigger]
                read_case(d, q, xs, (ev.unit as int, ev.local as int), (u, 0), h)
            &&& forall|v: int, j: int, h: u64|
                0 <= v < d.plans@[q].units@.len() && 0 <= j < events_in(d, q, v)
                    && #[trigger] read_case(d, q, xs, (v, j), (u, 0), h) ==> v == ev.unit && j
                    == ev.local
        }),
{
    let (r, u) = (pe.reads@[x], xs[x].0 as int);
    let ev = pe.events@[r.readback as int];
    assert(waits_on_one(d, q, xs, u, ev));
    assert(lands_for(d, q, xs, (ev.unit as int, ev.local as int), u));
    assert forall|v: int, j: int, h: u64|
        0 <= v < d.plans@[q].units@.len() && 0 <= j < events_in(d, q, v) && #[trigger] read_case(
            d,
            q,
            xs,
            (v, j),
            (u, 0),
            h,
        ) implies v == ev.unit && j == ev.local by {
        assert(lands_for(d, q, xs, (v, j), u));
    }
}

/// A readback among the first `n` entries is counted.
proof fn lemma_counted(out: Seq<PlanEvent>, n: int, i: int)
    requires
        0 <= i < n,
        out[i].doing is Read,
    ensures
        readback_count(out, n) >= 1,
    decreases n,
{
    if i < n - 1 {
        lemma_counted(out, n - 1, i);
    }
}

/// **A list with at most one readback has it at one place.**
pub proof fn lemma_one_readback(out: Seq<PlanEvent>, n: int, i: int, j: int)
    requires
        readback_count(out, n) <= 1,
        0 <= i < n && 0 <= j < n,
        out[i].doing is Read && out[j].doing is Read,
    ensures
        i == j,
    decreases n,
{
    if i < n - 1 && j < n - 1 {
        lemma_one_readback(out, n - 1, i, j);
    } else if i < n - 1 {
        lemma_counted(out, n - 1, i);
    } else if j < n - 1 {
        lemma_counted(out, n - 1, j);
    }
}

/// The number of readbacks in `out`.
pub fn count_readbacks(out: &[PlanEvent]) -> (r: usize)
    ensures
        r == readback_count(out@, out@.len() as int),
{
    let mut n: usize = 0;
    let mut k: usize = 0;
    while k < out.len()
        invariant
            k <= out@.len(),
            n == readback_count(out@, k as int),
            n <= k,
        decreases out@.len() - k,
    {
        if matches!(out[k].doing, Doing::Read { .. }) {
            n += 1;
        }
        k += 1;
    }
    n
}

/// Whether event `e` is a copy between a device that is no host and host `h`.
fn copies_with(d: &DeploymentData, e: &EventData, h: u64) -> (r: bool)
    ensures
        r == gpu_copy(*d, *e, h),
{
    e.launches.len() == 1 && !check_device_is_host(d, e.launches[0].device) && e.launches[0].peer
        == Some(h)
}

/// The read of unit `u` runs on host `h`. An event that is no copy to or from `h` is no readback
/// that this read waits on.
proof fn lemma_no_copy_lands_nothing(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    ua: (int, int),
    u: int,
    h: u64,
)
    requires
        host_only(d, event_at(d, q, u, 0), h),
        !gpu_copy(d, event_at(d, q, ua.0, ua.1), h),
    ensures
        !lands_for(d, q, xs, ua, u),
{
    if lands_for(d, q, xs, ua, u) {
        let h2 = choose|h2: u64| #[trigger] read_case(d, q, xs, ua, (u, 0), h2);
        lemma_host_only_first(d, event_at(d, q, u, 0), h);
        lemma_host_only_first(d, event_at(d, q, u, 0), h2);
    }
}

/// Host `h` is where the read of unit `u` runs. The result is a unit of plan `q` with an event
/// other than `ev`'s that copies to or from `h`, or `ev`'s own unit when its event does not bring
/// what the read reads. `None`: `ev` is the one readback that the read waits on.
fn other_copy(
    d: &DeploymentData,
    q: usize,
    host_reads: &[PlanRead],
    u: usize,
    h: u64,
    ev: &PlanEvent,
) -> (r: Option<usize>)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len(),
        events_in(*d, q as int, u as int) > 0,
        host_only(*d, event_at(*d, q as int, u as int, 0), h),
        read_of(host_reads@, u as int),
        ev.doing is Read,
        ev.unit < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[ev.unit as int].contract.0 < d.contracts@.len(),
        ev.local < events_in(*d, q as int, ev.unit as int),
    ensures
        r is None ==> waits_on_one(*d, q as int, host_reads@, u as int, *ev),
{
    let us = &d.plans[q].units;
    // The number of contracts fits a usize, so their indices do.
    let _nc = d.contracts.len();
    let ec = &d.contracts[us[u].contract.0 as usize].events[0];
    let ea = &d.contracts[us[ev.unit].contract.0 as usize].events[ev.local];
    let ghost ua = (ev.unit as int, ev.local as int);
    proof {
        assert(*ec == event_at(*d, q as int, u as int, 0));
        assert(*ea == event_at(*d, q as int, ua.0, ua.1));
    }
    if !copies_with(d, ea, h) || !check_writes_read(ea, ec) || !check_unit_waits_for(
        us.as_slice(),
        u,
        ev.unit,
    ) {
        return Some(ev.unit);
    }
    proof {
        assert(read_case(*d, q as int, host_reads@, ua, (u as int, 0), h));
        assert(lands_for(*d, q as int, host_reads@, ua, u as int));
    }
    let mut v: usize = 0;
    while v < us.len()
        invariant
            q < d.plans@.len(),
            *us == d.plans@[q as int].units,
            v <= us@.len(),
            ua == (ev.unit as int, ev.local as int),
            host_only(*d, event_at(*d, q as int, u as int, 0), h),
            lands_for(*d, q as int, host_reads@, ua, u as int),
            forall|v2: int, j: int|
                0 <= v2 < v && 0 <= j < events_in(*d, q as int, v2) && #[trigger] lands_for(
                    *d,
                    q as int,
                    host_reads@,
                    (v2, j),
                    u as int,
                ) ==> (v2, j) == ua,
        decreases us@.len() - v,
    {
        let k = us[v].contract.0;
        if k >= d.contracts.len() as u64 {
            return Some(v);
        }
        let es = &d.contracts[k as usize].events;
        let mut j: usize = 0;
        while j < es.len()
            invariant
                *us == d.plans@[q as int].units,
                v < us@.len(),
                k == us@[v as int].contract.0 && k < d.contracts@.len(),
                *es == d.contracts@[k as int].events,
                j <= es@.len(),
                ua == (ev.unit as int, ev.local as int),
                host_only(*d, event_at(*d, q as int, u as int, 0), h),
                forall|j2: int|
                    0 <= j2 < j && #[trigger] lands_for(
                        *d,
                        q as int,
                        host_reads@,
                        (v as int, j2),
                        u as int,
                    ) ==> (v as int, j2) == ua,
            decreases es@.len() - j,
        {
            let other = copies_with(d, &es[j], h) && !(v == ev.unit && j == ev.local);
            if other {
                return Some(v);
            }
            proof {
                assert(es@[j as int] == event_at(*d, q as int, v as int, j as int));
                if (v as int, j as int) != ua {
                    lemma_no_copy_lands_nothing(
                        *d,
                        q as int,
                        host_reads@,
                        (v as int, j as int),
                        u as int,
                        h,
                    );
                }
            }
            j += 1;
        }
        v += 1;
    }
    None
}

/// **Every read of an exit fact that `host_reads` lists waits on exactly the readback that `pe`
/// pairs it with.** Otherwise the first read that does not, and a unit: that of another copy on
/// which it could wait, that of its pair when the pair brings nothing that it reads, or its own
/// when it has no pair.
pub fn check_reads_paired(
    d: &DeploymentData,
    q: usize,
    host_reads: &[PlanRead],
    pe: &PlanEvents,
) -> (r: Result<(), (usize, usize)>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> reads_paired(*d, q as int, host_reads@, *pe),
{
    let us = &d.plans[q].units;
    let nc = d.contracts.len();
    let mut x: usize = 0;
    while x < host_reads.len()
        invariant
            q < d.plans@.len(),
            *us == d.plans@[q as int].units,
            nc == d.contracts@.len(),
            x <= host_reads@.len(),
            x <= pe.reads@.len(),
            forall|y: int|
                #![trigger pe.reads@[y]]
                0 <= y < x ==> pe.reads@[y].unit == host_reads@[y].0 && pe.reads@[y].readback
                    < pe.events@.len() && waits_on_one(
                    *d,
                    q as int,
                    host_reads@,
                    host_reads@[y].0 as int,
                    pe.events@[pe.reads@[y].readback as int],
                ),
        decreases host_reads@.len() - x,
    {
        let u = host_reads[x].0;
        if x >= pe.reads.len() || pe.reads[x].unit != u || pe.reads[x].readback >= pe.events.len() {
            return Err((u, u));
        }
        let ev = &pe.events[pe.reads[x].readback];
        if !matches!(ev.doing, Doing::Read { .. }) || u >= us.len() || us[u].contract.0 >= nc as u64
            || ev.unit >= us.len() || us[ev.unit].contract.0 >= nc as u64 {
            return Err((u, u));
        }
        let ec = &d.contracts[us[u].contract.0 as usize].events;
        if ec.is_empty() || ev.local >= d.contracts[us[ev.unit].contract.0 as usize].events.len() {
            return Err((u, u));
        }
        let Some(h) = find_only_host(d, &ec[0]) else {
            return Err((u, u));
        };
        proof {
            assert(ec@[0] == event_at(*d, q as int, u as int, 0));
            lemma_read_of(host_reads@, u as int, x as int);
        }
        if let Some(v) = other_copy(d, q, host_reads, u, h, ev) {
            return Err((u, v));
        }
        x += 1;
    }
    if pe.reads.len() != host_reads.len() {
        let u = pe.reads[host_reads.len()].unit;
        return Err((u, u));
    }
    Ok(())
}

} // verus!
