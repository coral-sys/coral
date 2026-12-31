//! **What ties a trace to the devices.** A [`DeviceRecordsSeen`] says what every registered device
//! of one session held at one moment: each device's whole log, its captured graphs, the memory it
//! was given, its joins, and the host's work. Only [`look`] makes one, and it looks at EVERY
//! registered device of the session, since a claim about a world that leaves one out says nothing
//! of what that device did.
//!
//! **The moment.** `look` borrows every handle and every side in one call, and each call that
//! writes a record needs its handle or side as `&mut`. So nothing is submitted, captured, given or
//! joined while it looks. Whoever then releases a token has to show that the trace's world is the
//! one that was seen ([`super::gate::Gate::release_token`]). A function that holds its session as
//! `&self` from the look to the release can show that, since a trace is a function of that session.
//! An older `DeviceRecordsSeen` stays true of its own moment, and the gate refuses it for a later
//! trace.
#[cfg(verus_keep_ghost)]
use crate::plugin::arena::every_registered_device;
use crate::plugin::arena::SealedArena;
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::{Device, HandleView};
use crate::plugin::host::HostSide;
use crate::plugin::records::DeviceRecords;
#[cfg(verus_keep_ghost)]
use crate::plugin::records::{device_on_record, RecordsSeen};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::session::SubmissionRecords;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{SessionId, SubmitLog};
use vstd::prelude::*;

verus! {

/// **What every registered device of one session held at one moment.**
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost fields"))]
pub tracked struct DeviceRecordsSeen {
    ghost w: SubmissionRecords,
}

impl DeviceRecordsSeen {
    /// The world it saw.
    pub closed spec fn says(&self) -> SubmissionRecords {
        self.w
    }
}

/// All that a device may have received: what its log holds, then what a failed call may have left
/// in flight.
// verus-lint: allow(no-new-open-spec): one concatenation, which whoever compares the trace's logs unfolds
pub open spec fn log_and_in_flight(v: HandleView) -> SubmitLog {
    v.log + v.maybe_in_flight
}

/// The memory that handles `0..n` were given: handle after handle in the order of `devs`, each
/// one's in the order of its allocations.
// verus-lint: allow(no-new-open-spec): one concatenation a handle, which whoever compares the trace's memory unfolds
pub open spec fn given_by<B: Device>(devs: Seq<B>, n: int) -> Seq<(DeviceId, int, nat)>
    decreases n,
{
    if n <= 0 || n > devs.len() {
        Seq::empty()
    } else {
        given_by(devs, n - 1) + devs[n - 1].view().given
    }
}

/// Device id `x` is a handle's.
// verus-lint: allow(no-new-open-spec): one membership over the handles
#[verifier::opaque]
pub open spec fn of_gpu<B: Device>(devs: Seq<B>, x: DeviceId) -> bool {
    exists|d: int| 0 <= d < devs.len() && (#[trigger] devs[d]).view().device == x
}

/// Device id `x` is a side's.
// verus-lint: allow(no-new-open-spec): one membership over the sides
#[verifier::opaque]
pub open spec fn of_host(hosts: Seq<HostSide>, x: DeviceId) -> bool {
    exists|h: int| 0 <= h < hosts.len() && (#[trigger] hosts[h]).host() == x
}

/// **`w` is what the handles `devs` and the sides `hosts` of session `sid` hold, field by field,
/// and nothing else.** Two worlds for which this holds are equal (`lemma_one_world`).
#[verifier::opaque]
pub open spec fn world_is<B: Device>(
    w: SubmissionRecords,
    sid: SessionId,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
) -> bool {
    &&& w.sid
        == sid
    // The logs: each handle's with what may be in flight, each side's, and no other.
    &&& forall|d: int|
        0 <= d < devs.len() ==> w.logs.contains_key((#[trigger] devs[d]).view().device)
            && w.logs[devs[d].view().device] == log_and_in_flight(devs[d].view())
    &&& forall|h: int|
        0 <= h < hosts.len() ==> w.logs.contains_key((#[trigger] hosts[h]).host())
            && w.logs[hosts[h].host()] == hosts[h].log()
    &&& forall|x: DeviceId| #[trigger]
        w.logs.contains_key(x) ==> of_gpu(devs, x) || of_host(
            hosts,
            x,
        )
    // The captured graphs, by device and graph.
    &&& forall|d: int, g: nat|
        0 <= d < devs.len() ==> (#[trigger] w.captured.contains_key((devs[d].view().device, g))
            <==> devs[d].view().captured.contains_key(g))
    &&& forall|d: int, g: nat|
        0 <= d < devs.len() && devs[d].view().captured.contains_key(g) ==> #[trigger] w.captured[(
            devs[d].view().device,
            g,
        )] == devs[d].view().captured[g]
    &&& forall|k: (DeviceId, nat)| #[trigger]
        w.captured.contains_key(k) ==> of_gpu(
            devs,
            k.0,
        )
    // The host's work, by device id and entry.
    &&& forall|h: int, n: int|
        0 <= h < hosts.len() ==> (#[trigger] w.ran.contains_key((hosts[h].host(), n)) <==> 0 <= n
            < hosts[h].ran().len())
    &&& forall|h: int, n: int|
        0 <= h < hosts.len() && 0 <= n < hosts[h].ran().len() ==> #[trigger] w.ran[(
            hosts[h].host(),
            n,
        )] == hosts[h].ran()[n]
    &&& forall|k: (DeviceId, int)| #[trigger]
        w.ran.contains_key(k) ==> of_host(
            hosts,
            k.0,
        )
    // The lists, in the order of `devs`.
    &&& w.given == given_by(devs, devs.len() as int)
    &&& w.device_handles == devs.map_values(|b: B| b.view().device.0 as u64)
    &&& w.joins == devs.map_values(|b: B| b.view().joins)
}

/// Each handle and each side is well formed and of session `sid`.
#[verifier::opaque]
pub open spec fn all_of_session<B: Device>(
    sid: SessionId,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
) -> bool {
    &&& forall|d: int|
        0 <= d < devs.len() ==> (#[trigger] devs[d]).wf() && devs[d].view().sid == sid
    &&& forall|h: int| 0 <= h < hosts.len() ==> (#[trigger] hosts[h]).wf() && hosts[h].sid() == sid
}

/// The place of device id `x` among the first `n` handles, or -1 if none has it.
spec fn gpu_at<B: Device>(devs: Seq<B>, x: DeviceId, n: int) -> int
    decreases n,
{
    if n <= 0 || n > devs.len() {
        -1
    } else if devs[n - 1].view().device == x {
        n - 1
    } else {
        gpu_at(devs, x, n - 1)
    }
}

/// The place of device id `x` among the first `n` sides, or -1 if none has it.
spec fn host_at(hosts: Seq<HostSide>, x: DeviceId, n: int) -> int
    decreases n,
{
    if n <= 0 || n > hosts.len() {
        -1
    } else if hosts[n - 1].host() == x {
        n - 1
    } else {
        host_at(hosts, x, n - 1)
    }
}

/// The world that `world_is` speaks of.
spec fn world_of<B: Device>(
    sid: SessionId,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
) -> SubmissionRecords {
    let gpu = |x: DeviceId| gpu_at(devs, x, devs.len() as int);
    let host = |x: DeviceId| host_at(hosts, x, hosts.len() as int);
    SubmissionRecords {
        sid,
        logs: IMap::new(
            |x: DeviceId| gpu(x) >= 0 || host(x) >= 0,
            |x: DeviceId|
                if gpu(x) >= 0 {
                    log_and_in_flight(devs[gpu(x)].view())
                } else {
                    hosts[host(x)].log()
                },
        ),
        captured: IMap::new(
            |k: (DeviceId, nat)| gpu(k.0) >= 0 && devs[gpu(k.0)].view().captured.contains_key(k.1),
            |k: (DeviceId, nat)| devs[gpu(k.0)].view().captured[k.1],
        ),
        given: given_by(devs, devs.len() as int),
        ran: IMap::new(
            |k: (DeviceId, int)| host(k.0) >= 0 && 0 <= k.1 < hosts[host(k.0)].ran().len(),
            |k: (DeviceId, int)| hosts[host(k.0)].ran()[k.1],
        ),
        device_handles: devs.map_values(|b: B| b.view().device.0 as u64),
        joins: devs.map_values(|b: B| b.view().joins),
    }
}

/// What the search for a handle finds: a handle of that device id, or that there is none.
proof fn lemma_gpu_at<B: Device>(devs: Seq<B>, x: DeviceId, n: int)
    requires
        0 <= n <= devs.len(),
    ensures
        -1 <= gpu_at(devs, x, n) < n,
        gpu_at(devs, x, n) >= 0 ==> devs[gpu_at(devs, x, n)].view().device == x,
        gpu_at(devs, x, n) < 0 ==> forall|d: int|
            0 <= d < n ==> (#[trigger] devs[d]).view().device != x,
    decreases n,
{
    if n > 0 {
        lemma_gpu_at(devs, x, n - 1);
    }
}

/// `lemma_gpu_at` for the sides.
proof fn lemma_host_at(hosts: Seq<HostSide>, x: DeviceId, n: int)
    requires
        0 <= n <= hosts.len(),
    ensures
        -1 <= host_at(hosts, x, n) < n,
        host_at(hosts, x, n) >= 0 ==> hosts[host_at(hosts, x, n)].host() == x,
        host_at(hosts, x, n) < 0 ==> forall|h: int|
            0 <= h < n ==> (#[trigger] hosts[h]).host() != x,
    decreases n,
{
    if n > 0 {
        lemma_host_at(hosts, x, n - 1);
    }
}

/// If each device id is there once, a search for the device id of a handle or a side finds that
/// handle or side, and a search that finds one says which device id it has.
proof fn lemma_found<B: Device>(registered: ISet<u64>, devs: Seq<B>, hosts: Seq<HostSide>)
    requires
        every_registered_device(registered, devs, hosts),
    ensures
        forall|d: int|
            0 <= d < devs.len() ==> gpu_at(
                devs,
                (#[trigger] devs[d]).view().device,
                devs.len() as int,
            ) == d,
        forall|h: int|
            0 <= h < hosts.len() ==> host_at(
                hosts,
                (#[trigger] hosts[h]).host(),
                hosts.len() as int,
            ) == h && gpu_at(devs, hosts[h].host(), devs.len() as int) < 0,
        forall|x: DeviceId| #[trigger] gpu_at(devs, x, devs.len() as int) >= 0 ==> of_gpu(devs, x),
        forall|x: DeviceId| #[trigger]
            host_at(hosts, x, hosts.len() as int) >= 0 ==> of_host(hosts, x),
{
    reveal(every_registered_device);
    reveal(of_gpu);
    reveal(of_host);
    let (n, m) = (devs.len() as int, hosts.len() as int);
    assert forall|d: int| 0 <= d < n implies gpu_at(devs, (#[trigger] devs[d]).view().device, n)
        == d by {
        lemma_gpu_at(devs, devs[d].view().device, n);
        let e = gpu_at(devs, devs[d].view().device, n);
        assert(devs[e].view().device == devs[d].view().device);
        assert(!(e < d) && !(d < e));
    }
    assert forall|h: int| 0 <= h < m implies host_at(hosts, (#[trigger] hosts[h]).host(), m) == h
        && gpu_at(devs, hosts[h].host(), n) < 0 by {
        lemma_host_at(hosts, hosts[h].host(), m);
        lemma_gpu_at(devs, hosts[h].host(), n);
        let e = host_at(hosts, hosts[h].host(), m);
        assert(hosts[e].host() == hosts[h].host());
        assert(!(e < h) && !(h < e));
    }
    assert forall|x: DeviceId| #[trigger] gpu_at(devs, x, n) >= 0 implies of_gpu(devs, x) by {
        lemma_gpu_at(devs, x, n);
    }
    assert forall|x: DeviceId| #[trigger] host_at(hosts, x, m) >= 0 implies of_host(hosts, x) by {
        lemma_host_at(hosts, x, m);
    }
}

/// `world_of` is what `world_is` says.
proof fn lemma_world<B: Device>(
    registered: ISet<u64>,
    sid: SessionId,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
)
    requires
        every_registered_device(registered, devs, hosts),
    ensures
        world_is(world_of(sid, devs, hosts), sid, devs, hosts),
{
    reveal(world_is);
    lemma_found(registered, devs, hosts);
}

/// Each of the first `n` handles showed its records, with the view that it has.
spec fn all_shown<B: Device>(asked: Map<int, RecordsSeen>, devs: Seq<B>, n: int) -> bool {
    forall|d: int|
        0 <= d < n ==> #[trigger] asked.contains_key(d) && asked[d].says() == device_on_record(
            devs[d].view(),
        )
}

/// The only function that makes a [`DeviceRecordsSeen`]. It requires every handle's own answer.
proof fn seen_of<B: Device>(
    tracked asked: Map<int, RecordsSeen>,
    registered: ISet<u64>,
    sid: SessionId,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
) -> (tracked r: DeviceRecordsSeen)
    requires
        all_shown(asked, devs, devs.len() as int),
        every_registered_device(registered, devs, hosts),
    ensures
        world_is(DeviceRecordsSeen::says(&r), sid, devs, hosts),
{
    lemma_world(registered, sid, devs, hosts);
    DeviceRecordsSeen { w: world_of(sid, devs, hosts) }
}

/// **Looks at every registered device of a session at one moment.** `arena` says which device ids
/// the session registered; `devs` and `hosts` are the handles and sides of exactly those, and all
/// are of its session. It takes the running session's own handles and sides, not a proof's idea of
/// them, so it is no proof function.
///
/// **It asks each handle for its records and waits for the answer**, though it reads nothing of the
/// answer when it runs. That a handle's view is what its trusted records hold (`records_are`) is
/// promised only by a call that returned: of a handle whose `records` never returns nothing would
/// be known.
#[cfg_attr(not(verus_keep_ghost), allow(unused_variables, reason = "only proofs read what it borrows"))]
pub fn look<B: DeviceRecords>(arena: &SealedArena, devs: &[B], hosts: &[HostSide]) -> (r: Tracked<
    DeviceRecordsSeen,
>)
    requires
        every_registered_device(arena.registered(), devs@, hosts@),
        all_of_session(arena.sid(), devs@, hosts@),
    ensures
        world_is(DeviceRecordsSeen::says(&r@), arena.sid(), devs@, hosts@),
{
    let mut d: usize = 0;
    let tracked mut asked = Map::<int, RecordsSeen>::tracked_empty();
    while d < devs.len()
        invariant
            d <= devs@.len(),
            all_shown(asked, devs@, d as int),
            all_of_session(arena.sid(), devs@, hosts@),
        decreases devs@.len() - d,
    {
        proof {
            reveal(all_of_session);
        }
        let Tracked(one) = devs[d].records().shown(Ghost(devs[d as int].view()));
        proof {
            asked.tracked_insert(d as int, one);
        }
        d += 1;
    }
    Tracked(seen_of(asked, arena.registered(), arena.sid(), devs@, hosts@))
}

/// **There is only one such world.** So whoever shows `world_is` of a trace's world, for the
/// handles and sides that were looked at, has shown that it is the world that was seen.
pub proof fn lemma_one_world<B: Device>(
    a: SubmissionRecords,
    b: SubmissionRecords,
    sid: SessionId,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
)
    requires
        world_is(a, sid, devs, hosts),
        world_is(b, sid, devs, hosts),
    ensures
        a == b,
{
    reveal(world_is);
    reveal(of_gpu);
    reveal(of_host);
    assert forall|x: DeviceId| #[trigger] a.logs.contains_key(x) <==> b.logs.contains_key(x) by {}
    assert forall|x: DeviceId| #[trigger] a.logs.contains_key(x) implies a.logs[x]
        == b.logs[x] by {}
    assert(a.logs =~= b.logs);
    assert forall|k: (DeviceId, nat)|
        (#[trigger] a.captured.contains_key(k) <==> b.captured.contains_key(k)) && (
        a.captured.contains_key(k) ==> a.captured[k] == b.captured[k]) by {
        if of_gpu(devs, k.0) {
            let d = choose|d: int| 0 <= d < devs.len() && (#[trigger] devs[d]).view().device == k.0;
            assert(k == (devs[d].view().device, k.1));
        }
    }
    assert(a.captured =~= b.captured);
    assert forall|k: (DeviceId, int)|
        (#[trigger] a.ran.contains_key(k) <==> b.ran.contains_key(k)) && (a.ran.contains_key(k)
            ==> a.ran[k] == b.ran[k]) by {
        if of_host(hosts, k.0) {
            let h = choose|h: int| 0 <= h < hosts.len() && (#[trigger] hosts[h]).host() == k.0;
            assert(k == (hosts[h].host(), k.1));
        }
    }
    assert(a.ran =~= b.ran);
}

} // verus!
