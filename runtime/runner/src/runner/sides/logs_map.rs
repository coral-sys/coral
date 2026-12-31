//! **The run's logs as a map** (`Sides::logs`): each device's run log and each host's log at its
//! id, found by a search of the handles and the sides. When no two handles share a device, no host
//! is a device and no two host sides share a host (`owners_apart`), the search does not depend on
//! their order: the map is what `logs_are` says (`lemma_logs_self`). This module also shows how one
//! call changes the map (one log is replaced), and what the logs keep in shape and order.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::runner::order::two_queues::off_step_stream;

verus! {

/// The run log of the last handle among `ds[..n]` whose device is `x`, if any.
pub closed spec fn dev_log<B: Backend>(ds: Seq<B>, x: DeviceId, n: int) -> Option<SubmitLog>
    decreases n,
{
    if n <= 0 || n > ds.len() {
        None
    } else if ds[n - 1].view().device == x {
        Some(run_log(ds[n - 1].view()))
    } else {
        dev_log(ds, x, n - 1)
    }
}

/// Handles with the same devices and run logs give the same log for each device.
pub(super) proof fn lemma_dev_log_same<B: Backend>(a: Seq<B>, b: Seq<B>, x: DeviceId, n: int)
    requires
        a.len() == b.len() && n <= a.len(),
        forall|d: int|
            0 <= d < a.len() ==> (#[trigger] b[d]).view().device == a[d].view().device && run_log(
                b[d].view(),
            ) == run_log(a[d].view()),
    ensures
        dev_log(b, x, n) == dev_log(a, x, n),
    decreases n,
{
    if n > 0 {
        assert(b[n - 1].view().device == a[n - 1].view().device);
        lemma_dev_log_same(a, b, x, n - 1);
    }
}

/// The log of the last host side among `hs[..n]` whose host is `x`, if any.
pub closed spec fn host_log(hs: Seq<HostSide>, x: DeviceId, n: int) -> Option<SubmitLog>
    decreases n,
{
    if n <= 0 || n > hs.len() {
        None
    } else if hs[n - 1].host() == x {
        Some(hs[n - 1].log())
    } else {
        host_log(hs, x, n - 1)
    }
}

/// The host work of the last host side among `hs[..n]` whose host is `x`, if any: one item for each
/// entry of its log.
pub closed spec fn host_ran(hs: Seq<HostSide>, x: DeviceId, n: int) -> Option<Seq<HostWorkEntry>>
    decreases n,
{
    if n <= 0 || n > hs.len() {
        None
    } else if hs[n - 1].host() == x {
        Some(hs[n - 1].ran())
    } else {
        host_ran(hs, x, n - 1)
    }
}

/// With the devices apart, the search finds handle `d`'s run log.
pub(crate) proof fn lemma_dev_log_found<B: Backend>(ds: Seq<B>, x: DeviceId, n: int, d: int)
    requires
        0 <= d < n <= ds.len(),
        ds[d].view().device == x,
        forall|d1: int, d2: int|
            0 <= d1 < ds.len() && 0 <= d2 < ds.len() && d1 != d2 ==> (
            #[trigger] ds[d1]).view().device != (#[trigger] ds[d2]).view().device,
    ensures
        dev_log(ds, x, n) == Some(run_log(ds[d].view())),
    decreases n,
{
    if d < n - 1 {
        assert(ds[n - 1].view().device != ds[d].view().device);
        lemma_dev_log_found(ds, x, n - 1, d);
    }
}

/// A found run log is some handle's of device `x`.
pub(crate) proof fn lemma_dev_log_some<B: Backend>(ds: Seq<B>, x: DeviceId, n: int) -> (d: int)
    requires
        dev_log(ds, x, n) is Some,
    ensures
        0 <= d < n && d < ds.len() && ds[d].view().device == x && dev_log(ds, x, n) == Some(
            run_log(ds[d].view()),
        ),
    decreases n,
{
    if ds[n - 1].view().device == x {
        n - 1
    } else {
        lemma_dev_log_some(ds, x, n - 1)
    }
}

/// With the owners apart, the search finds side `j`'s log.
pub(crate) proof fn lemma_host_log_found(hs: Seq<HostSide>, x: DeviceId, n: int, j: int)
    requires
        0 <= j < n <= hs.len(),
        hs[j].host() == x,
        forall|j1: int, j2: int|
            0 <= j1 < hs.len() && 0 <= j2 < hs.len() && j1 != j2 ==> (#[trigger] hs[j1]).host() != (
            #[trigger] hs[j2]).host(),
    ensures
        host_log(hs, x, n) == Some(hs[j].log()),
    decreases n,
{
    if j < n - 1 {
        assert(hs[n - 1].host() != hs[j].host());
        lemma_host_log_found(hs, x, n - 1, j);
    }
}

/// A log that the search finds is that of some side whose host is `x`.
pub(crate) proof fn lemma_host_log_some(hs: Seq<HostSide>, x: DeviceId, n: int) -> (j: int)
    requires
        host_log(hs, x, n) is Some,
    ensures
        0 <= j < n && j < hs.len() && hs[j].host() == x && host_log(hs, x, n) == Some(hs[j].log()),
    decreases n,
{
    if hs[n - 1].host() == x {
        n - 1
    } else {
        lemma_host_log_some(hs, x, n - 1)
    }
}

/// With the owners apart, the search finds side `j`'s work.
pub(crate) proof fn lemma_host_ran_found(hs: Seq<HostSide>, x: DeviceId, n: int, j: int)
    requires
        0 <= j < n <= hs.len(),
        hs[j].host() == x,
        forall|j1: int, j2: int|
            0 <= j1 < j2 < hs.len() ==> (#[trigger] hs[j1]).host() != (#[trigger] hs[j2]).host(),
    ensures
        host_ran(hs, x, n) == Some(hs[j].ran()),
    decreases n,
{
    if j < n - 1 {
        assert(hs[j].host() != hs[n - 1].host());
        lemma_host_ran_found(hs, x, n - 1, j);
    }
}

/// Work that the search finds is that of some side whose host is `x`.
pub(crate) proof fn lemma_host_ran_some(hs: Seq<HostSide>, x: DeviceId, n: int) -> (j: int)
    requires
        host_ran(hs, x, n) is Some,
    ensures
        0 <= j < n && j < hs.len() && hs[j].host() == x && host_ran(hs, x, n) == Some(hs[j].ran()),
    decreases n,
{
    if hs[n - 1].host() == x {
        n - 1
    } else {
        lemma_host_ran_some(hs, x, n - 1)
    }
}

/// The search after a call on handle `d` that kept its device and every other handle: on that
/// device it finds the new run log once it has reached `d`; on any other it finds what it found
/// before.
proof fn lemma_dev_log_put<B: Backend>(ds0: Seq<B>, ds1: Seq<B>, x: DeviceId, n: int, d: int)
    requires
        0 <= d < ds0.len(),
        0 <= n <= ds0.len(),
        ds1.len() == ds0.len(),
        forall|d2: int| 0 <= d2 < ds0.len() && d2 != d ==> #[trigger] ds1[d2] == ds0[d2],
        ds1[d].view().device == ds0[d].view().device,
        forall|d2: int|
            0 <= d2 < ds0.len() && d2 != d ==> (#[trigger] ds0[d2]).view().device
                != ds0[d].view().device,
    ensures
        dev_log(ds1, x, n) == if x == ds0[d].view().device && d < n {
            Some(run_log(ds1[d].view()))
        } else {
            dev_log(ds0, x, n)
        },
    decreases n,
{
    if n > 0 {
        lemma_dev_log_put(ds0, ds1, x, n - 1, d);
        if n - 1 != d {
            assert(ds1[n - 1] == ds0[n - 1]);
            assert(ds0[n - 1].view().device != ds0[d].view().device);
        }
    }
}

/// `lemma_dev_log_put` for the hosts: side `j` kept its host and every other side stayed.
proof fn lemma_host_log_put(hs0: Seq<HostSide>, hs1: Seq<HostSide>, x: DeviceId, n: int, j: int)
    requires
        0 <= j < hs0.len(),
        0 <= n <= hs0.len(),
        hs1.len() == hs0.len(),
        forall|j2: int| 0 <= j2 < hs0.len() && j2 != j ==> #[trigger] hs1[j2] == hs0[j2],
        hs1[j].host() == hs0[j].host(),
        forall|j2: int|
            0 <= j2 < hs0.len() && j2 != j ==> (#[trigger] hs0[j2]).host() != hs0[j].host(),
    ensures
        host_log(hs1, x, n) == if x == hs0[j].host() && j < n {
            Some(hs1[j].log())
        } else {
            host_log(hs0, x, n)
        },
    decreases n,
{
    if n > 0 {
        lemma_host_log_put(hs0, hs1, x, n - 1, j);
        if n - 1 != j {
            assert(hs1[n - 1] == hs0[n - 1]);
            assert(hs0[n - 1].host() != hs0[j].host());
        }
    }
}

impl<B: Backend> Sides<B> {
    /// The logs `logs_are` speaks of are exactly `logs()`.
    pub proof fn lemma_logs_are_logs(&self, l: IMap<DeviceId, SubmitLog>)
        requires
            self.inv(),
        ensures
            self.logs_are(l) <==> l == self.logs(),
    {
        reveal(Sides::logs_are);
        self.lemma_owners_apart();
        self.lemma_logs_self();
        let ds = self.devices();
        let hs = self.hosts();
        let m = self.logs();
        assert(self.logs_are(m));
        if self.logs_are(l) {
            assert forall|x: DeviceId| #[trigger] l.contains_key(x) <==> m.contains_key(x) by {
                if m.contains_key(x) {
                    if exists|d2: int| 0 <= d2 < ds.len() && #[trigger] ds[d2].view().device == x {
                        let c = choose|d2: int|
                            0 <= d2 < ds.len() && #[trigger] ds[d2].view().device == x;
                        assert(l.contains_key(ds[c].view().device));
                    } else {
                        let c = choose|j2: int| 0 <= j2 < hs.len() && #[trigger] hs[j2].host() == x;
                        assert(l.contains_key(hs[c].host()));
                    }
                }
            }
            assert forall|x: DeviceId| #[trigger] l.contains_key(x) implies l[x] == m[x] by {
                if exists|d2: int| 0 <= d2 < ds.len() && #[trigger] ds[d2].view().device == x {
                    let c = choose|d2: int|
                        0 <= d2 < ds.len() && #[trigger] ds[d2].view().device == x;
                    assert(l[ds[c].view().device] == run_log(ds[c].view()));
                } else {
                    let c = choose|j2: int| 0 <= j2 < hs.len() && #[trigger] hs[j2].host() == x;
                    assert(l[hs[c].host()] == hs[c].log());
                }
            }
            assert(l =~= m);
        }
    }

    /// **`logs()` is what `logs_are` says**, when the owners are apart.
    pub proof fn lemma_logs_self(&self)
        requires
            self.owners_apart(),
        ensures
            self.logs_are(self.logs()),
    {
        reveal(Sides::logs_are);
        let ds = self.devices();
        let hs = self.hosts();
        let m = self.logs();
        assert forall|d: int| 0 <= d < ds.len() implies m.contains_key(
            (#[trigger] ds[d]).view().device,
        ) && m[ds[d].view().device] == run_log(ds[d].view()) by {
            lemma_dev_log_found(ds, ds[d].view().device, ds.len() as int, d);
        }
        assert forall|j: int| 0 <= j < hs.len() implies m.contains_key((#[trigger] hs[j]).host())
            && m[hs[j].host()] == hs[j].log() by {
            let x = hs[j].host();
            lemma_host_log_found(hs, x, hs.len() as int, j);
            if dev_log(ds, x, ds.len() as int) is Some {
                let d = lemma_dev_log_some(ds, x, ds.len() as int);
                assert(hs[j].host() != ds[d].view().device);
            }
        }
        assert forall|x: DeviceId| #[trigger] m.contains_key(x) implies (exists|d: int|
            0 <= d < ds.len() && #[trigger] ds[d].view().device == x) || (exists|j: int|
            0 <= j < hs.len() && #[trigger] hs[j].host() == x) by {
            if dev_log(ds, x, ds.len() as int) is Some {
                let d = lemma_dev_log_some(ds, x, ds.len() as int);
            } else {
                let j = lemma_host_log_some(hs, x, hs.len() as int);
            }
        }
    }

    /// Fresh handles and sides have empty logs.
    pub(crate) proof fn lemma_logs_fresh(&self)
        requires
            self.owners_apart(),
            forall|d: int|
                0 <= d < self.devices().len() ==> run_log(
                    (#[trigger] self.devices()[d]).view(),
                ).len() == 0,
            forall|j: int|
                0 <= j < self.hosts().len() ==> (#[trigger] self.hosts()[j]).log().len() == 0,
        ensures
            forall|x: DeviceId| #[trigger]
                self.logs().contains_key(x) ==> self.logs()[x].len() == 0,
    {
        self.lemma_logs_self();
        reveal(Sides::logs_are);
        let ds = self.devices();
        let hs = self.hosts();
        assert forall|x: DeviceId| #[trigger]
            self.logs().contains_key(x) implies self.logs()[x].len() == 0 by {
            if exists|d: int| 0 <= d < ds.len() && #[trigger] ds[d].view().device == x {
                let d = choose|d: int| 0 <= d < ds.len() && #[trigger] ds[d].view().device == x;
                assert(self.logs()[ds[d].view().device] == run_log(ds[d].view()));
            } else {
                let j = choose|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == x;
                assert(self.logs()[hs[j].host()] == hs[j].log());
            }
        }
    }

    /// **What the logs' shapes keep**: each log's replays are well formed, every occurrence a `Saw`
    /// lists is logged, and before every occurrence of a later entry of its log.
    pub proof fn lemma_shapes_ok(&self)
        requires
            self.inv(),
        ensures
            forall|x: DeviceId| #[trigger]
                self.logs().contains_key(x) ==> entries_wf(self.logs()[x]),
            saw_refs_logged(self.logs()),
            saws_before(self.logs()),
    {
        reveal(Sides::logs_kept);
        reveal(ordered);
        reveal(saws_before);
        self.lemma_owners_apart();
        self.lemma_logs_self();
        reveal(Sides::logs_are);
        let ds = self.devices();
        let hs = self.hosts();
        let m = self.logs();
        assert forall|x: DeviceId| #[trigger] m.contains_key(x) implies exists|gpu: bool|
            ordered(m[x], gpu) by {
            if exists|d: int| 0 <= d < ds.len() && #[trigger] ds[d].view().device == x {
                let d = choose|d: int| 0 <= d < ds.len() && #[trigger] ds[d].view().device == x;
                assert(self.dev_ok(self.devices()[d]));
                assert(m[ds[d].view().device] == run_log(ds[d].view()));
                assert(ordered(m[x], self.uses_copy_stream()));
            } else {
                let j = choose|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == x;
                assert(m[hs[j].host()] == hs[j].log());
                assert(ordered(m[x], false));
            }
        }
        assert forall|x: DeviceId| #[trigger] m.contains_key(x) implies entries_wf(m[x]) by {
            let gpu = choose|gpu: bool| ordered(m[x], gpu);
        }
        assert forall|x: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
            m.contains_key(x) && 0 <= n < n2 && #[trigger] entry_saw(m[x][n]).contains(e)
                && #[trigger] logged(m, x, n2, e2) implies ref_lt(e, e2) by {
            let gpu = choose|gpu: bool| ordered(m[x], gpu);
            assert(entry_has(m[x][n2], e2));
        }
    }

    /// **A host has one queue**: every entry of its log that is an `Op` is on the steps' number.
    pub proof fn lemma_host_queue(&self, j: int, n: int)
        requires
            self.inv(),
            0 <= j < self.hosts().len() && 0 <= n < self.hosts()[j].log().len(),
            self.hosts()[j].log()[n] is Op,
        ensures
            entry_stream(self.hosts()[j].log()[n]) == Some(STEPS as nat),
    {
        reveal(ordered);
        reveal(log_on_queues);
        assert(on_queues(self.hosts()[j].log()[n], false));
    }

    /// **Every log of the run is on its queues**.
    pub proof fn lemma_logs_on_streams(&self, r: coral_spec::execution::run::Run)
        requires
            self.inv(),
            self.logs_are(r.logs),
        ensures
            logs_on_streams(r),
    {
        reveal(logs_on_streams);
        reveal(log_on_queues);
        reveal(ordered);
        reveal(Sides::logs_are);
        assert forall|x: DeviceId| #[trigger] r.logs.contains_key(x) implies log_on_queues(
            r.logs[x],
            true,
        ) by {
            if exists|d: int|
                0 <= d < self.devices().len() && #[trigger] self.devices()[d].view().device == x {
                let d = choose|d: int|
                    0 <= d < self.devices().len() && #[trigger] self.devices()[d].view().device
                        == x;
                assert(self.dev_ok(self.devices()[d]));
                assert(log_on_queues(r.logs[x], self.uses_copy_stream()));
            } else {
                let j = choose|j: int|
                    0 <= j < self.hosts().len() && #[trigger] self.hosts()[j].host() == x;
                assert(log_on_queues(r.logs[x], false));
            }
        }
    }

    /// **Where the copies have no queue of their own, nothing is on the copy stream**: every entry
    /// of every log that starts something is on the steps' queue.
    pub proof fn lemma_none_off_step_stream(&self, r: coral_spec::execution::run::Run)
        requires
            self.inv(),
            !self.uses_copy_stream(),
            self.logs_are(r.logs),
        ensures
            forall|x: DeviceId, n: int|
                r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> !off_step_stream(
                    #[trigger] r.logs[x][n],
                ),
    {
        reveal(log_on_queues);
        reveal(ordered);
        reveal(Sides::logs_are);
        assert forall|x: DeviceId, n: int|
            r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies !off_step_stream(
            #[trigger] r.logs[x][n],
        ) by {
            if exists|d: int|
                0 <= d < self.devices().len() && #[trigger] self.devices()[d].view().device == x {
                let d = choose|d: int|
                    0 <= d < self.devices().len() && #[trigger] self.devices()[d].view().device
                        == x;
                assert(self.dev_ok(self.devices()[d]));
                assert(log_on_queues(r.logs[x], false));
            } else {
                let j = choose|j: int|
                    0 <= j < self.hosts().len() && #[trigger] self.hosts()[j].host() == x;
                assert(log_on_queues(r.logs[x], false));
            }
            assert(on_queues(r.logs[x][n], false));
        }
    }

    /// **One log's entries are in occurrence order**: every occurrence of an entry comes before
    /// every occurrence of a later entry of the same log, on every log of the run.
    pub proof fn lemma_logs_ops(&self, logs: IMap<DeviceId, SubmitLog>)
        requires
            self.inv(),
            self.logs_are(logs),
        ensures
            forall|x: DeviceId, n1: int, n2: int, o1: EventRef, o2: EventRef|
                #![trigger entry_has(logs[x][n1], o1), entry_has(logs[x][n2], o2)]
                logs.contains_key(x) && 0 <= n1 < n2 < logs[x].len() && entry_has(logs[x][n1], o1)
                    && entry_has(logs[x][n2], o2) ==> ref_lt(o1, o2),
    {
        reveal(Sides::logs_are);
        reveal(ordered);
        assert forall|x: DeviceId| #[trigger] logs.contains_key(x) implies exists|gpu: bool|
            ordered(logs[x], gpu) by {
            if exists|d: int|
                0 <= d < self.devices().len() && #[trigger] self.devices()[d].view().device == x {
                let d = choose|d: int|
                    0 <= d < self.devices().len() && #[trigger] self.devices()[d].view().device
                        == x;
                assert(self.dev_ok(self.devices()[d]));
                assert(ordered(logs[x], self.uses_copy_stream()));
            } else {
                let j = choose|j: int|
                    0 <= j < self.hosts().len() && #[trigger] self.hosts()[j].host() == x;
                assert(ordered(logs[x], false));
            }
        }
    }

    /// After a call on device `d` that kept its id and every other handle and side: the logs are
    /// the old ones with device `d`'s run log replaced.
    pub(crate) proof fn lemma_logs_dev(&self, old_self: Self, d: int)
        requires
            old_self.inv(),
            0 <= d < old_self.devices().len(),
            self.hosts() == old_self.hosts(),
            self.devices().len() == old_self.devices().len(),
            forall|d2: int|
                0 <= d2 < self.devices().len() && d2 != d ==> #[trigger] self.devices()[d2]
                    == old_self.devices()[d2],
            self.devices()[d].view().device == old_self.devices()[d].view().device,
        ensures
            old_self.logs().contains_key(old_self.devices()[d].view().device),
            old_self.logs()[old_self.devices()[d].view().device] == run_log(
                old_self.devices()[d].view(),
            ),
            self.logs() == old_self.logs().insert(
                old_self.devices()[d].view().device,
                run_log(self.devices()[d].view()),
            ),
            self.dev_ids() == old_self.dev_ids(),
    {
        old_self.lemma_owners_apart();
        self.lemma_logs_put(old_self, d);
        self.lemma_dev_ids_kept(old_self);
    }

    /// The logs as in `lemma_logs_dev`, read off the search alone: all that it asks of the old
    /// state is that its owners are apart.
    proof fn lemma_logs_put(&self, old_self: Self, d: int)
        requires
            old_self.owners_apart(),
            0 <= d < old_self.devices().len(),
            self.hosts() == old_self.hosts(),
            self.devices().len() == old_self.devices().len(),
            forall|d2: int|
                0 <= d2 < self.devices().len() && d2 != d ==> #[trigger] self.devices()[d2]
                    == old_self.devices()[d2],
            self.devices()[d].view().device == old_self.devices()[d].view().device,
        ensures
            old_self.logs().contains_key(old_self.devices()[d].view().device),
            old_self.logs()[old_self.devices()[d].view().device] == run_log(
                old_self.devices()[d].view(),
            ),
            self.logs() == old_self.logs().insert(
                old_self.devices()[d].view().device,
                run_log(self.devices()[d].view()),
            ),
    {
        let ds0 = old_self.devices();
        let ds1 = self.devices();
        let n = ds0.len() as int;
        let id = ds0[d].view().device;
        lemma_dev_log_found(ds0, id, n, d);
        assert forall|x: DeviceId| #[trigger]
            dev_log(ds1, x, n) == if x == id {
                Some(run_log(ds1[d].view()))
            } else {
                dev_log(ds0, x, n)
            } by {
            lemma_dev_log_put(ds0, ds1, x, n, d);
        }
        assert(self.logs() =~= old_self.logs().insert(id, run_log(ds1[d].view())));
    }

    /// Handles that kept their devices are on the same devices.
    proof fn lemma_dev_ids_kept(&self, old_self: Self)
        requires
            self.devices().len() == old_self.devices().len(),
            forall|d: int|
                0 <= d < self.devices().len() ==> (#[trigger] self.devices()[d]).view().device
                    == old_self.devices()[d].view().device,
        ensures
            self.dev_ids() == old_self.dev_ids(),
    {
        reveal(Sides::dev_ids);
        let ds0 = old_self.devices();
        let ds1 = self.devices();
        assert forall|x: DeviceId| #[trigger]
            self.dev_ids().contains(x) <==> old_self.dev_ids().contains(x) by {
            if self.dev_ids().contains(x) {
                let w = choose|w: int| 0 <= w < ds1.len() && #[trigger] ds1[w].view().device == x;
                assert(ds0[w].view().device == x);
            }
            if old_self.dev_ids().contains(x) {
                let w = choose|w: int| 0 <= w < ds0.len() && #[trigger] ds0[w].view().device == x;
                assert(ds1[w].view().device == x);
            }
        }
        assert(self.dev_ids() =~= old_self.dev_ids());
    }

    /// After a call on host `owner` that kept its id, every handle and every other side, the logs
    /// are the old ones with that host's log replaced.
    pub(crate) proof fn lemma_logs_host(&self, old_self: Self, owner: int)
        requires
            old_self.inv(),
            0 <= owner < old_self.hosts().len(),
            self.devices() == old_self.devices(),
            self.hosts().len() == old_self.hosts().len(),
            forall|j: int|
                0 <= j < self.hosts().len() && j != owner ==> #[trigger] self.hosts()[j]
                    == old_self.hosts()[j],
            self.hosts()[owner].host() == old_self.hosts()[owner].host(),
        ensures
            old_self.logs().contains_key(old_self.hosts()[owner].host()),
            old_self.logs()[old_self.hosts()[owner].host()] == old_self.hosts()[owner].log(),
            self.logs() == old_self.logs().insert(
                old_self.hosts()[owner].host(),
                self.hosts()[owner].log(),
            ),
    {
        old_self.lemma_owners_apart();
        self.lemma_logs_put_host(old_self, owner);
    }

    /// The logs as in `lemma_logs_host`, read off the search alone: all that it asks of the old
    /// state is that its owners are apart.
    proof fn lemma_logs_put_host(&self, old_self: Self, owner: int)
        requires
            old_self.owners_apart(),
            0 <= owner < old_self.hosts().len(),
            self.devices() == old_self.devices(),
            self.hosts().len() == old_self.hosts().len(),
            forall|j: int|
                0 <= j < self.hosts().len() && j != owner ==> #[trigger] self.hosts()[j]
                    == old_self.hosts()[j],
            self.hosts()[owner].host() == old_self.hosts()[owner].host(),
        ensures
            old_self.logs().contains_key(old_self.hosts()[owner].host()),
            old_self.logs()[old_self.hosts()[owner].host()] == old_self.hosts()[owner].log(),
            self.logs() == old_self.logs().insert(
                old_self.hosts()[owner].host(),
                self.hosts()[owner].log(),
            ),
    {
        let ds = self.devices();
        let hs0 = old_self.hosts();
        let hs1 = self.hosts();
        let n = hs0.len() as int;
        let h = hs0[owner].host();
        lemma_host_log_found(hs0, h, n, owner);
        // The device search finds nothing on a host, so the map takes the host's log.
        if dev_log(ds, h, ds.len() as int) is Some {
            let d = lemma_dev_log_some(ds, h, ds.len() as int);
            assert(hs0[owner].host() != ds[d].view().device);
        }
        assert forall|x: DeviceId| #[trigger]
            host_log(hs1, x, n) == if x == h {
                Some(hs1[owner].log())
            } else {
                host_log(hs0, x, n)
            } by {
            lemma_host_log_put(hs0, hs1, x, n, owner);
        }
        assert(self.logs() =~= old_self.logs().insert(h, hs1[owner].log()));
    }
}

} // verus!
