//! Invariant-preservation lemmas for `Sides` calls that keep a device handle and its run log.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec and proof items, erased by plain cargo")
)]
use super::*;

verus! {

impl<B: Backend> Sides<B> {
    /// After a call on device `d` that `kept` its handle (nothing submitted): the invariant holds.
    pub(super) proof fn lemma_kept_step(&self, old_self: Self, d: int, ok: bool)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            0 <= d < old_self.devs@.len(),
            self.hosts == old_self.hosts,
            self.devs@ == old_self.devs@.update(d, self.devs@[d]),
            self.devs@[d].wf(),
            kept(old_self.devs@[d].view(), self.devs@[d].view(), ok),
            self.live ==> old_self.live && ok,
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        reveal(kept);
        reveal(same_handle);
        old_self.lemma_inv_dev(d);
        self.lemma_device_kept(old_self, d);
    }

    /// After a call on device `d` that kept its handle and its run log: the invariant holds.
    pub(super) proof fn lemma_device_kept(&self, old_self: Self, d: int)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            0 <= d < old_self.devs@.len(),
            self.hosts == old_self.hosts,
            self.devs@ == old_self.devs@.update(d, self.devs@[d]),
            self.devs@[d].wf(),
            same_handle(old_self.devs@[d].view(), self.devs@[d].view()),
            run_log(self.devs@[d].view()) == run_log(old_self.devs@[d].view()),
            self.devs@[d].view().maybe_in_flight == old_self.devs@[d].view().maybe_in_flight,
            self.devs@[d].view().usable ==> old_self.devs@[d].view().usable,
            self.live ==> old_self.live && self.devs@[d].view().usable,
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        reveal(same_handle);
        assert(old_self.dev_ok(old_self.devs@[d]));
        self.lemma_logs_dev(old_self, d);
        assert(self.logs() =~= old_self.logs());
        reveal(Sides::logs_kept);
        if d != 0 {
            assert(self.devs@[0] == old_self.devs@[0]);
        }
        assert forall|d2: int| 0 <= d2 < self.devs@.len() implies self.dev_ok(
            #[trigger] self.devs@[d2],
        ) by {
            if d2 != d {
                assert(old_self.dev_ok(old_self.devs@[d2]));
            }
        }
        assert forall|d1: int, d2: int| 0 <= d1 < d2 < self.devs@.len() implies (
        #[trigger] self.devs@[d1]).view().device != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.devs@[d1].view().device != old_self.devs@[d2].view().device);
        }
        assert forall|j: int, d2: int|
            0 <= j < self.hosts@.len() && 0 <= d2 < self.devs@.len() implies (
        #[trigger] self.hosts@[j]).host() != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.hosts@[j].host() != old_self.devs@[d2].view().device);
        }
        self.lemma_registrations_kept(old_self);
    }
}

} // verus!
