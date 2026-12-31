//! A [`Sides`] as a ghost value, from its parts, and its invariant from its clauses. They have one
//! use: the check that a session's open premises do not contradict each other needs a value to
//! speak of. No code can run with one, and no proof of the session uses them in place of what
//! `Sides::new` or a call promises.
use super::*;

verus! {

/// The sides that have these fields.
pub proof fn lemma_sides_of<B: Backend>(
    devs: Vec<B>,
    hosts: Vec<HostSide>,
    live: bool,
    arena: SealedArena,
) -> (x: Sides<B>)
    ensures
        x.devices() == devs@,
        x.hosts() == hosts@,
        x.live() == live,
        x.arena() == arena,
        x.sid() == devs@[0].view().sid,
{
    Sides { devs, hosts, live, arena }
}

/// `ordered` from its clauses.
pub proof fn lemma_ordered_intro(log: SubmitLog, gpu: bool)
    requires
        log_on_queues(log, gpu),
        forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
            #![trigger entry_has(log[n1], o1), entry_has(log[n2], o2)]
            0 <= n1 < n2 < log.len() && entry_has(log[n1], o1) && entry_has(log[n2], o2) ==> ref_lt(
                o1,
                o2,
            ),
        forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
            #![trigger entry_saw(log[n1]).contains(o1), entry_has(log[n2], o2)]
            0 <= n1 < n2 < log.len() && entry_saw(log[n1]).contains(o1) && entry_has(log[n2], o2)
                ==> ref_lt(o1, o2),
        entries_wf(log),
    ensures
        ordered(log, gpu),
{
    reveal(ordered);
}

/// **The invariant of `x` from its clauses**, `logs` being the logs of its owners.
pub proof fn lemma_sides_inv_of<B: Backend>(x: Sides<B>, logs: IMap<DeviceId, SubmitLog>)
    requires
        x.devices().len() > 0,
        forall|d: int|
            0 <= d < x.devices().len() ==> {
                let v = (#[trigger] x.devices()[d]).view();
                &&& x.devices()[d].wf()
                &&& v.sid == x.sid()
                &&& ordered(run_log(v), x.uses_copy_stream())
                &&& v.usable ==> v.maybe_in_flight.len() == 0
                &&& x.live() ==> v.usable
            },
        forall|d1: int, d2: int|
            0 <= d1 < d2 < x.devices().len() ==> (#[trigger] x.devices()[d1]).view().device != (
            #[trigger] x.devices()[d2]).view().device,
        forall|j: int|
            0 <= j < x.hosts().len() ==> (#[trigger] x.hosts()[j]).wf() && x.hosts()[j].sid()
                == x.sid() && ordered(x.hosts()[j].log(), false),
        forall|j: int, d: int|
            0 <= j < x.hosts().len() && 0 <= d < x.devices().len() ==> (
            #[trigger] x.hosts()[j]).host() != (#[trigger] x.devices()[d]).view().device,
        forall|j1: int, j2: int|
            0 <= j1 < j2 < x.hosts().len() ==> (#[trigger] x.hosts()[j1]).host() != (
            #[trigger] x.hosts()[j2]).host(),
        x.logs_are(logs),
        saw_refs_logged(logs),
        saws_list_nothing(logs),
        forall|j: int, n: int|
            0 <= j < x.hosts().len() && 0 <= n < x.hosts()[j].log().len() ==> ((
            #[trigger] x.hosts()[j].log()[n]) is Op && x.hosts()[j].log()[n]->Op_staged is None)
                || x.hosts()[j].log()[n] is Saw,
        tokens_inv(logs, x.sid()),
        tickets_kept(logs, x.dev_ids()),
        every_registered_device(x.arena().registered(), x.devices(), x.hosts()) && x.arena().sid()
            == x.sid(),
    ensures
        x.inv(),
        x.logs() == logs,
{
    let (ds, hs) = (x.devices(), x.hosts());
    assert(x.devs@.len() == x.devs.len() && x.hosts@.len() == x.hosts.len());
    assert(x.owners_apart()) by {
        assert forall|d1: int, d2: int|
            0 <= d1 < ds.len() && 0 <= d2 < ds.len() && d1 != d2 implies (
        #[trigger] ds[d1]).view().device != (#[trigger] ds[d2]).view().device by {
            if d1 > d2 {
                assert(ds[d2].view().device != ds[d1].view().device);
            }
        }
        assert forall|j1: int, j2: int|
            0 <= j1 < hs.len() && 0 <= j2 < hs.len() && j1 != j2 implies (#[trigger] hs[j1]).host()
            != (#[trigger] hs[j2]).host() by {
            if j1 > j2 {
                assert(hs[j2].host() != hs[j1].host());
            }
        }
    }
    x.lemma_logs_self();
    let m = x.logs();
    assert(logs =~= m) by {
        reveal(Sides::logs_are);
        assert forall|y: DeviceId|
            (#[trigger] logs.contains_key(y) <==> m.contains_key(y)) && (logs.contains_key(y)
                ==> logs[y] == m[y]) by {
            if exists|d: int| 0 <= d < ds.len() && #[trigger] ds[d].view().device == y {
                let d = choose|d: int| 0 <= d < ds.len() && #[trigger] ds[d].view().device == y;
                assert(logs[ds[d].view().device] == m[ds[d].view().device]);
            } else if exists|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == y {
                let j = choose|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == y;
                assert(logs[hs[j].host()] == m[hs[j].host()]);
            }
        }
    }
    assert(x.logs_kept()) by {
        reveal(Sides::logs_kept);
    }
    assert forall|d: int| 0 <= d < x.devs@.len() implies x.dev_ok(#[trigger] x.devs@[d]) by {
        assert(ds[d].view().sid == x.sid());
    }
}

} // verus!
