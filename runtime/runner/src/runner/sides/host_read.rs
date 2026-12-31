//! `Sides::host_read`: a host reads the bytes a readback left in its slot.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::{read_sent, ReadOf};
use coral_runtime_plugin::plugin::host::{HostRead, HostReadBytes};

verus! {

/// **What the read `at` put on host `j`**, while every other host stayed as it was: one entry, the
/// read unit's call (code `code`, no words), which waited for `held`.
// verus-lint: allow(bytes): the code is a launch digest, as `Sent.code` holds it
#[verifier::opaque]
pub open spec fn host_read_logged(
    h0: Seq<HostSide>,
    h1: Seq<HostSide>,
    j: int,
    at: EventRef,
    code: Seq<u8>,
    held: Seq<&Done>,
) -> bool {
    let x = h1[j].log().last();
    &&& h1.len() == h0.len() && h1[j].host() == h0[j].host()
    &&& h1[j].log() == h0[j].log().push(x)
    &&& x is Op && x->Op_at == at && x->Op_sent == read_sent(code)
    &&& x->Op_waits == held_waits(Seq::empty(), held) && x->Op_known == held_known(
        Seq::empty(),
        held,
    )
    &&& forall|i: int| 0 <= i < h0.len() && i != j ==> #[trigger] h1[i] == h0[i]
}

impl<B: Backend> Sides<B> {
    /// The host's read of an emission's outbox `src` on host `at_row.1`, as occurrence `call.0`:
    /// the read unit's call (code `call.1`, no words), holding `held`. The call names no range, so
    /// the caller says which range is read: `view`, where the plan's read view lies for this record
    /// at its arguments, and `src` must lie there; and `held` holds the `Done` of the readback on
    /// device `at_row.0` that filled `src`. Returns the read's `Done`, the bytes, which name this
    /// read (`HostReadBytes::of`), and the slot, unchanged.
    ///
    /// **`Err`: an abort began before the read was over** (`HostSide::run_host_read`). The session
    /// has ended, so nothing follows the read's entry on any log; there is no `Done`, and nobody
    /// gets the bytes. It gives the fault, the slot, and the sides as the entry left them, before
    /// they ended.
    #[allow(clippy::type_complexity, reason = "the read's evidence with its bytes, or the slot with what was logged")]
    #[allow(clippy::result_large_err, reason = "a refused read comes once, as the session ends")]
    pub fn host_read(
        &mut self,
        at_owner: (usize, usize),
        call: (Ghost<EventRef>, Ghost<Seq<u8>>),
        view: Ghost<DevRange>,
        src: B::Slot,
        held: Tracked<Seq<&Done>>,
    ) -> (r: Result<(Tracked<Done>, (HostReadBytes, B::Slot)), (Fault, B::Slot, Ghost<Self>)>)
        requires
            old(self).inv(),
            old(self).live(),
            at_owner.0 < old(self).devices().len(),
            old(self).next_on_host(at_owner.1 as int, call.0@),
            dones_of_session(held@, old(self).sid()),
            tokens_before_event(done_sets(held@), call.0@),
            known_named(old(self).logs(), old(self).sid(), held_known(Seq::empty(), held@)),
            B::slot(&src).range == view@,
            B::slot(&src).on == (
                old(self).sid(),
                old(self).devices()[at_owner.0 as int].view().device,
                old(self).devices()[at_owner.0 as int].view().number,
            ),
            view@.device() == old(self).hosts()[at_owner.1 as int].host(),
            old(self).devices()[at_owner.0 as int].view().hosts.contains(view@.device()),
            B::slot(&src).holds matches Some(rb) && dones_back_wait(
                held@,
                old(self).sid(),
                old(self).devices()[at_owner.0 as int].view().device,
                rb,
            ),
        ensures
            ({
                let s = if r is Ok {
                    *final(self)
                } else {
                    r->Err_0.2@
                };
                &&& s.inv() && s.live()
                &&& s.arena() == old(self).arena() && s.sid() == old(self).sid()
                &&& s.devices() == old(self).devices()
                &&& host_read_logged(
                    old(self).hosts(),
                    s.hosts(),
                    at_owner.1 as int,
                    call.0@,
                    call.1@,
                    held@,
                )
                &&& s.hosts()[at_owner.1 as int].ran() == old(
                    self,
                ).hosts()[at_owner.1 as int].ran().push(
                    HostWorkEntry::Read { src: B::slot(&src).range@, bytes: B::slot(&src).bytes },
                )
            }),
            r matches Ok((done, (bytes, slot))) ==> {
                &&& done@.sid() == old(self).sid()
                &&& done@.tokens() == entry_dones(
                    old(self).sid(),
                    old(self).hosts()[at_owner.1 as int].host(),
                    final(self).hosts()[at_owner.1 as int].log().last(),
                )
                &&& bytes@ == B::slot(&src).bytes
                &&& bytes.of() == (ReadOf {
                    host_id: old(self).hosts()[at_owner.1 as int].host(),
                    n: old(self).hosts()[at_owner.1 as int].ran().len(),
                    at: call.0@,
                    src: view@,
                })
                &&& bytes@ == final(self).hosts()[at_owner.1 as int].ran()[old(
                    self,
                ).hosts()[at_owner.1 as int].ran().len() as int]->Read_bytes
                &&& B::slot(&slot) == B::slot(&src) && B::slot(&slot).range == view@
            },
            dones_back_wait(
                held@,
                old(self).sid(),
                old(self).devices()[at_owner.0 as int].view().device,
                B::slot(&src).holds->Some_0,
            ),
            r matches Err((_, slot, s)) ==> {
                &&& B::slot(&slot) == B::slot(
                    &src,
                )
                // A value in a proof, not evidence: nobody holds it.
                &&& exists|d: Done| #[trigger]
                    d.tokens() == entry_dones(
                        old(self).sid(),
                        old(self).hosts()[at_owner.1 as int].host(),
                        s@.hosts()[at_owner.1 as int].log().last(),
                    )
                &&& final(self).inv() && !final(self).live()
                &&& final(self).devices() == s@.devices() && final(self).hosts() == s@.hosts()
                &&& final(self).arena() == s@.arena() && final(self).sid() == s@.sid()
            },
    {
        let (d, owner) = at_owner;
        let at = call.0;
        let ghost old_self = *self;
        let side = &mut self.hosts[owner];
        let c = HostRead { at, code: call.1, dones: held };
        let ghost log0 = side.log();
        let r = side.run_host_read(&self.devs[d], c, src);
        proof {
            let s = self.hosts@[owner as int].log().last();
            assert(self.hosts@[owner as int].log() == log0.push(s));
            assert forall|j: int|
                0 <= j < self.hosts@.len() && j != owner implies #[trigger] self.hosts@[j]
                == old_self.hosts@[j] by {}
            let hs = done_sets(held@);
            reveal(host_read_logged);
            assert forall|i: int| 0 <= i < held@.len() implies (#[trigger] held@[i]).tokens()
                == hs[i] && held@[i].sid() == old_self.sid() by {}
            lemma_held(
                Seq::<&Submitted>::empty(),
                held@,
                old_self.sid(),
                Seq::<ISet<Know>>::empty(),
                hs,
            );
            lemma_known_before_empty(at@);
            lemma_held_no_ticket(held@);
            lemma_appended_of(
                old_self.logs(),
                old_self.sid(),
                ISet::empty(),
                log0,
                s,
                at@,
                (Seq::<ISet<Know>>::empty(), hs),
            );
            self.lemma_host_step(old_self, owner as int, at@);
            if r is Ok {
                lemma_done_sid(r->Ok_0.0@, old_self.sid(), old_self.hosts@[owner as int].host(), s);
            }
        }
        match r {
            Ok(x) => Ok(x),
            Err((f, slot)) => {
                let ghost read = *self;
                self.end();
                Err((f, slot, Ghost(read)))
            },
        }
    }
}

} // verus!
