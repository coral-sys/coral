//! **A host read of an exit fact has its host to itself** (`check_reads_alone`, once a plan at
//! open): its unit has one event, on one host, and no other unit of the plan has an event on that
//! host. The runner makes the read after its record, so nothing else on that host may be ordered
//! after it. The check goes over the plan's units once for each read.
use super::*;

verus! {

/// No unit of plan `q` but `u` has an event on device `h`.
pub closed spec fn owner_free(d: DeploymentData, q: int, u: int, h: u64) -> bool {
    forall|w: int, c: int|
        #![trigger event_at(d, q, w, c)]
        0 <= w < d.plans@[q].units@.len() && w != u && 0 <= c < events_in(d, q, w) ==> !runs_on(
            event_at(d, q, w, c),
            h,
        )
}

/// Unit `u` of plan `q` has one event, all on one host, where no other unit of the plan has an
/// event.
pub closed spec fn read_has_own_host(d: DeploymentData, q: int, u: int) -> bool {
    events_in(d, q, u) == 1 && exists|h: u64| #[trigger]
        host_only(d, event_at(d, q, u, 0), h) && owner_free(d, q, u, h)
}

/// **Every unit that `xs` lists as a read of an exit fact has its host to itself.**
pub closed spec fn reads_have_own_hosts(d: DeploymentData, q: int, xs: Seq<PlanRead>) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> read_has_own_host(d, q, (#[trigger] xs[i]).0 as int)
}

/// **What `reads_have_own_hosts` says of one listed read**, for a reader outside this module: its
/// host.
pub proof fn lemma_read_alone(d: DeploymentData, q: int, xs: Seq<PlanRead>, u: int) -> (h: u64)
    requires
        reads_have_own_hosts(d, q, xs),
        read_of(xs, u),
    ensures
        events_in(d, q, u) == 1,
        host_only(d, event_at(d, q, u, 0), h),
        forall|w: int, c: int|
            #![trigger runs_on(event_at(d, q, w, c), h)]
            0 <= w < d.plans@[q].units@.len() && w != u && 0 <= c < events_in(d, q, w) ==> !runs_on(
                event_at(d, q, w, c),
                h,
            ),
{
    let i = choose|i: int| 0 <= i < xs.len() && #[trigger] xs[i].0 == u;
    assert(read_has_own_host(d, q, xs[i].0 as int));
    choose|h: u64| #[trigger] host_only(d, event_at(d, q, u, 0), h) && owner_free(d, q, u, h)
}

/// The unit of plan `q` other than `u` that has an event on device `h`, or whose contract is not
/// listed. `None`: no unit.
fn other_on(d: &DeploymentData, q: usize, u: usize, h: u64) -> (r: Option<usize>)
    requires
        q < d.plans@.len(),
    ensures
        r is None ==> owner_free(*d, q as int, u as int, h),
{
    let us = &d.plans[q].units;
    let mut w: usize = 0;
    while w < us.len()
        invariant
            *us == d.plans@[q as int].units,
            w <= us@.len(),
            forall|w2: int, c: int|
                #![trigger event_at(*d, q as int, w2, c)]
                0 <= w2 < w && w2 != u && 0 <= c < events_in(*d, q as int, w2) ==> !runs_on(
                    event_at(*d, q as int, w2, c),
                    h,
                ),
        decreases us@.len() - w,
    {
        if w != u {
            let k = us[w].contract.0;
            if k >= d.contracts.len() as u64 {
                return Some(w);
            }
            let es = &d.contracts[k as usize].events;
            let mut c: usize = 0;
            while c < es.len()
                invariant
                    *us == d.plans@[q as int].units,
                    w < us@.len(),
                    k == us@[w as int].contract.0 && k < d.contracts@.len(),
                    *es == d.contracts@[k as int].events,
                    c <= es@.len(),
                    forall|c2: int|
                        #![trigger event_at(*d, q as int, w as int, c2)]
                        0 <= c2 < c ==> !runs_on(event_at(*d, q as int, w as int, c2), h),
                decreases es@.len() - c,
            {
                if check_event_runs_on(&es[c], h) {
                    return Some(w);
                }
                proof {
                    assert(es@[c as int] == event_at(*d, q as int, w as int, c as int));
                }
                c += 1;
            }
        }
        w += 1;
    }
    None
}

/// **Every read of an exit fact that `host_reads` lists has its host to itself**; otherwise the
/// first that has not, with the unit that has work on its host. That is the read itself when it is
/// not one event on one host.
pub fn check_reads_alone(d: &DeploymentData, q: usize, host_reads: &[PlanRead]) -> (r: Result<
    (),
    (usize, usize),
>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> reads_have_own_hosts(*d, q as int, host_reads@),
{
    let us = &d.plans[q].units;
    let mut i: usize = 0;
    while i < host_reads.len()
        invariant
            q < d.plans@.len(),
            *us == d.plans@[q as int].units,
            i <= host_reads@.len(),
            forall|i2: int|
                0 <= i2 < i ==> read_has_own_host(
                    *d,
                    q as int,
                    (#[trigger] host_reads@[i2]).0 as int,
                ),
        decreases host_reads@.len() - i,
    {
        let u = host_reads[i].0;
        if u >= us.len() || us[u].contract.0 >= d.contracts.len() as u64 {
            return Err((u, u));
        }
        let es = &d.contracts[us[u].contract.0 as usize].events;
        if es.len() != 1 {
            return Err((u, u));
        }
        let Some(h) = find_only_host(d, &es[0]) else {
            return Err((u, u));
        };
        if let Some(w) = other_on(d, q, u, h) {
            return Err((u, w));
        }
        proof {
            assert(es@[0] == event_at(*d, q as int, u as int, 0));
            assert(host_only(*d, event_at(*d, q as int, u as int, 0), h) && owner_free(
                *d,
                q as int,
                u as int,
                h,
            ));
        }
        i += 1;
    }
    Ok(())
}

} // verus!
