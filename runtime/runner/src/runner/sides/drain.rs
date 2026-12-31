//! The end of a session's device work: every handle is asked to abort, and is then waited for or
//! given up. One thread drives all of them. Once the handles are in `Sides`, only the teardown
//! begins an abort from the session's side, so none begins while another call of the session runs.
//! Of handles that no `Sides` holds yet, such as those of a startup, nothing is said here. A watch
//! beside the session may have begun the aborts already, after a wait that did not end; the aborts
//! here then find them begun, and nothing changes.
use super::*;
use coral_runtime_plugin::plugin::backend::FaultAt;
#[cfg(verus_keep_ghost)]
use super::logs_map::lemma_dev_log_same;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Drained;
use coral_runtime_plugin::plugin::close;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::joined::handle_ids;
use coral_runtime_plugin::plugin::joined::{begin_all, AllAbortsBegun};

verus! {

/// `v1` is `v0` after a drain that ended: everything handed to the device is retired, and the
/// handle is usable only if it was and no abort had begun.
pub closed spec fn drained(v0: HandleView, v1: HandleView) -> bool {
    &&& v1 == (HandleView { retired: v0.log.len(), settled: true, usable: v1.usable, ..v0 })
    &&& v1.usable ==> v0.usable
}

/// `drained`, opened: what the later steps of a teardown (`destroy_graph`, `end_comms`) ask of a
/// handle.
pub proof fn lemma_drained(v0: HandleView, v1: HandleView)
    requires
        drained(v0, v1),
    ensures
        v1 == (HandleView { retired: v0.log.len(), settled: true, usable: v1.usable, ..v0 }),
        v1.log == v0.log && v1.retired == v1.log.len() && v1.settled,
        v1.usable ==> v0.usable,
{
}

/// `drained` from a handle that was only asked to abort first is `drained` from the handle before
/// that.
proof fn lemma_drained_since(v0: HandleView, va: HandleView, v1: HandleView)
    requires
        va == v0 || va == (HandleView { usable: false, ..v0 }),
        drained(va, v1),
    ensures
        drained(v0, v1),
{
}

/// Element `d` taken out and `x` put back in its place: the list with `x` at `d`.
proof fn lemma_put_back<A>(s: Seq<A>, d: int, x: A)
    requires
        0 <= d < s.len(),
    ensures
        s.remove(d).insert(d, x) == s.update(d, x),
{
    assert(s.remove(d).insert(d, x) =~= s.update(d, x));
}

impl<B: Backend> Sides<B> {
    /// After every device was asked to abort: the invariant holds, of a session that is over.
    proof fn lemma_all_asked(&self, s0: Self)
        requires
            self.arena == s0.arena,
            s0.inv(),
            self.hosts == s0.hosts,
            self.devs@.len() == s0.devs@.len(),
            forall|d: int|
                0 <= d < s0.devs@.len() ==> (#[trigger] self.devs@[d]).wf() && self.devs@[d].view()
                    == (HandleView { usable: false, ..s0.devs@[d].view() }),
            !self.live,
        ensures
            self.inv(),
            self.sid() == s0.sid(),
    {
        assert(self.devs@[0].wf());
        assert forall|x: DeviceId| #[trigger]
            dev_log(self.devs@, x, self.devs@.len() as int) == dev_log(
                s0.devs@,
                x,
                s0.devs@.len() as int,
            ) by {
            lemma_dev_log_same(s0.devs@, self.devs@, x, s0.devs@.len() as int);
        }
        assert(self.logs() =~= s0.logs());
        reveal(Sides::logs_kept);
        reveal(Sides::dev_ids);
        assert(self.dev_ids() =~= s0.dev_ids()) by {
            assert forall|x: DeviceId| #[trigger]
                self.dev_ids().contains(x) == s0.dev_ids().contains(x) by {
                if self.dev_ids().contains(x) {
                    let d = choose|d: int|
                        0 <= d < self.devices().len() && #[trigger] self.devices()[d].view().device
                            == x;
                    assert(s0.devices()[d].view().device == x);
                }
                if s0.dev_ids().contains(x) {
                    let d = choose|d: int|
                        0 <= d < s0.devices().len() && #[trigger] s0.devices()[d].view().device
                            == x;
                    assert(self.devices()[d].view().device == x);
                }
            }
        }
        assert forall|d: int| 0 <= d < self.devs@.len() implies self.dev_ok(
            #[trigger] self.devs@[d],
        ) by {
            assert(s0.dev_ok(s0.devs@[d]));
        }
        assert forall|d1: int, d2: int| 0 <= d1 < d2 < self.devs@.len() implies (
        #[trigger] self.devs@[d1]).view().device != (#[trigger] self.devs@[d2]).view().device by {
            assert(s0.devs@[d1].view().device != s0.devs@[d2].view().device);
        }
        assert forall|j: int, d: int|
            0 <= j < self.hosts@.len() && 0 <= d < self.devs@.len() implies (
        #[trigger] self.hosts@[j]).host() != (#[trigger] self.devs@[d]).view().device by {
            assert(s0.hosts@[j].host() != s0.devs@[d].view().device);
        }
        self.lemma_registrations_kept(s0);
    }

    /// The first `d` handles are those of `sa` drained, and all else but `live` is as in `sa`:
    /// where a drain of `sa` stands before device `d`. Opaque: the loop of `drain` carries it
    /// whole.
    #[verifier::opaque]
    spec fn drained_to(&self, sa: Self, d: int) -> bool {
        &&& self.hosts == sa.hosts && self.arena == sa.arena && self.sid() == sa.sid()
        &&& self.devs@.len() == sa.devs@.len()
        &&& forall|i: int|
            0 <= i < d ==> drained(sa.devs@[i].view(), (#[trigger] self.devs@[i]).view())
        &&& forall|i: int| d <= i < sa.devs@.len() ==> #[trigger] self.devs@[i] == sa.devs@[i]
    }

    /// Before the first device nothing is drained yet.
    proof fn lemma_drained_to_start(&self)
        ensures
            self.drained_to(*self, 0),
    {
        reveal(Sides::drained_to);
    }

    /// After device `d` was waited for, with the result `r`: the invariant holds, and an Ok takes
    /// the drain one device on.
    proof fn lemma_drain_step(&self, s0: Self, sa: Self, d: int, r: Result<Drained, Fault>)
        requires
            s0.inv(),
            s0.drained_to(sa, d),
            0 <= d < s0.devs@.len(),
            self.hosts == s0.hosts && self.arena == s0.arena,
            self.devs@ == s0.devs@.update(d, self.devs@[d]),
            self.devs@[d].wf(),
            r matches Ok(h) ==> self.devs@[d].view() == (HandleView {
                retired: s0.devs@[d].view().log.len(),
                settled: true,
                usable: s0.devs@[d].view().usable && h is Clean,
                ..s0.devs@[d].view()
            }),
            r is Err ==> kept(s0.devs@[d].view(), self.devs@[d].view(), false),
            self.live == (s0.live && r == Ok::<Drained, Fault>(Drained::Clean)),
        ensures
            self.inv(),
            r is Ok ==> self.drained_to(sa, d + 1),
    {
        assert(s0.dev_ok(s0.devs@[d]));
        if r is Err {
            self.lemma_kept_step(s0, d, false);
        } else {
            self.lemma_device_swapped(s0, d, arbitrary());
            reveal(Sides::drained_to);
        }
    }

    /// After the last device: every handle is drained since `s0`, which `sa` was before it was
    /// asked to abort.
    proof fn lemma_drained_to_end(&self, s0: Self, sa: Self)
        requires
            self.drained_to(sa, sa.devs@.len() as int),
            sa.devs@.len() == s0.devs@.len(),
            forall|d: int|
                0 <= d < s0.devices().len() ==> (#[trigger] sa.devices()[d]).view() == (HandleView {
                    usable: false,
                    ..s0.devices()[d].view()
                }),
        ensures
            self.arena() == sa.arena() && self.sid() == sa.sid() && self.hosts() == sa.hosts(),
            self.devices().len() == s0.devices().len(),
            forall|d: int|
                0 <= d < s0.devices().len() ==> drained(
                    s0.devices()[d].view(),
                    (#[trigger] self.devices()[d]).view(),
                ),
    {
        reveal(Sides::drained_to);
        assert forall|d: int| 0 <= d < s0.devices().len() implies drained(
            s0.devices()[d].view(),
            (#[trigger] self.devices()[d]).view(),
        ) by {
            assert(sa.devices()[d].view() == (HandleView {
                usable: false,
                ..s0.devices()[d].view()
            }));
            assert(drained(sa.devs@[d].view(), self.devs@[d].view()));
            lemma_drained_since(s0.devs@[d].view(), sa.devs@[d].view(), self.devs@[d].view());
        }
    }

    /// **Asks every handle to begin the abort of all its communicators, without waiting**: the
    /// session is over. `Ok`: every abort began, which the [`AllAbortsBegun`] says. If a handle
    /// faults, the others are still asked, and then every handle of the session is given up and the
    /// fault returned. No log moves. Only the drain calls it, so nobody who holds the sides can
    /// begin their aborts and go on with them:
    ///
    /// ```compile_fail,E0624
    /// use coral_runtime_runner::runner::sides::Sides;
    /// use coral_runtime_plugin::plugin::backend::Backend;
    /// fn early<B: Backend>(sides: Sides<B>) -> bool {
    ///     sides.begin().is_ok()
    /// }
    /// ```
    fn begin(self) -> (r: Result<(Self, AllAbortsBegun<B>), FaultAt>)
        requires
            self.inv(),
        ensures
            r matches Ok((s, begun)) ==> {
                &&& s.inv() && !s.live()
                &&& s.arena() == self.arena() && s.sid() == self.sid() && s.hosts() == self.hosts()
                &&& s.devices().len() == self.devices().len()
                &&& forall|d: int|
                    0 <= d < self.devices().len() ==> (#[trigger] s.devices()[d]).view() == (
                    HandleView { usable: false, ..self.devices()[d].view() })
                &&& begun.of() == handle_ids(self.devices())
            },
    {
        hide(Sides::inv);
        let ghost s0 = self;
        proof {
            assert forall|d: int| 0 <= d < self.devs@.len() implies (
            #[trigger] self.devs@[d]).wf() by {
                self.lemma_inv_dev(d);
            }
        }
        let (devs, begun) = begin_all(self.devs);
        let begun = match begun {
            Ok(x) => x,
            Err(f) => {
                close::give_up(devs);
                return Err(f);
            },
        };
        let s = Sides { devs, hosts: self.hosts, live: false, arena: self.arena };
        proof {
            s.lemma_all_asked(s0);
        }
        Ok((s, begun))
    }

    /// **Begins every abort, then waits until nothing that was ever submitted still runs, on any
    /// handle.** The session is over, and what ran need not have done its work. A half of a
    /// collective that waits for a missing one ends too. A fault at any handle gives up every
    /// handle of the session, so none comes back: the memory that work may still touch is never
    /// freed. The [`AllAbortsBegun`] opens the seal of the tokens once the graphs are gone. Only
    /// the teardown calls it, which takes the sides and gives none back.
    pub(super) fn drain(self) -> (r: Result<(Self, AllAbortsBegun<B>), FaultAt>)
        requires
            self.inv(),
        ensures
            r matches Ok((s, begun)) ==> {
                &&& s.inv() && !s.live()
                &&& s.arena() == self.arena() && s.sid() == self.sid() && s.hosts() == self.hosts()
                &&& s.devices().len() == self.devices().len()
                &&& forall|d: int|
                    0 <= d < self.devices().len() ==> drained(
                        self.devices()[d].view(),
                        (#[trigger] s.devices()[d]).view(),
                    )
                &&& begun.of() == handle_ids(self.devices())
            },
    {
        hide(Sides::inv);
        let (mut s, begun) = self.begin()?;
        let ghost sa = s;
        proof {
            sa.lemma_drained_to_start();
        }
        let n = s.devs.len();
        let mut d: usize = 0;
        while d < n
            invariant
                s.inv() && !s.live(),
                n == s.devs@.len() == sa.devs@.len(),
                d <= n,
                s.drained_to(sa, d as int),
            decreases n - d,
        {
            let ghost s0 = s;
            proof {
                s.lemma_inv_dev(d as int);
            }
            let dev = &mut s.devs[d];
            let r = dev.drain();
            proof {
                lemma_put_back(s0.devs@, d as int, s.devs@[d as int]);
                s.lemma_drain_step(s0, sa, d as int, r);
            }
            if let Err(f) = r {
                // The drain's fault came first, so it is the one returned.
                s.give_up();
                return Err(FaultAt { device: d, fault: f });
            }
            d += 1;
        }
        proof {
            s.lemma_drained_to_end(self, sa);
        }
        Ok((s, begun))
    }

    /// Asks every handle to abort, then gives every one up: the one way out of a teardown step that
    /// failed. The caller returns the step's own fault.
    pub(super) fn give_up(self)
        requires
            self.inv(),
    {
        hide(Sides::inv);
        proof {
            assert forall|d: int| 0 <= d < self.devs@.len() implies (
            #[trigger] self.devs@[d]).wf() by {
                self.lemma_inv_dev(d);
            }
        }
        close::give_up(self.devs);
    }
}

} // verus!
