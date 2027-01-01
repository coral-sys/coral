//! **What this device writes down in Coral's records.** Its entries and ends go through the story
//! (`DeviceStory`), which asks for what makes each of them true. Here is what stands around that:
//! the ticket of an entry with what it stands for, the evidence out of an end, what a failed call
//! may have left running, and the memory that was given.
#[cfg(verus_keep_ghost)]
use super::asks::work_says;
#[cfg(verus_keep_ghost)]
use super::line::{lemma_right_stays, line_goes_on, note_right};
use super::line::TicketNote;
use super::{CompiledDevice, CompiledSlot, CompiledTicket, Finished, Work};
use crate::own::{DeviceOwner, OwnerError};
use coral_backend_compiled_driver::arrays::Waited;
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_records::device_story::ComesToRest;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{dones_held, SeenEnd};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::records::records_say;
use coral_runtime_plugin::plugin::records::{BorrowedRecords, DeviceRecords};
use coral_runtime_submission::grants::record::record_grant;
use coral_runtime_submission::in_flight::record::record_in_flight;
use coral_runtime_submission::tokens::Submitted;
use coral_spec::execution::run::Submission;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::quiet;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::may_tell;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    completes, dones_of, same, same_handle, saw_pushed, Device,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{dones, evidence_of, lemma_held, tokens};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::recorded;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{HoldsDone, HoldsSubmitted};
use vstd::prelude::*;
use vstd::proph::Prophecy;

verus! {

/// The owner comes to rest by its drain.
impl<D: ProgramDriver> ComesToRest for DeviceOwner<D> {
    type Rest = Result<Waited, OwnerError>;

    open(super) spec fn may_rest(&self) -> bool {
        self.wf()
    }

    open(super) spec fn came_to_rest(r: &Result<Waited, OwnerError>) -> bool {
        r matches Ok(Waited::Done)
    }

    fn rest(&mut self) -> (r: Result<Waited, OwnerError>) {
        let ghost was = *self;
        let r = self.drain();
        proof {
            was.lemma_calls();
            self.lemma_calls();
            reveal(quiet);
        }
        r
    }
}

impl<D: ProgramDriver> DeviceRecords for CompiledDevice<D> {
    fn records(&self) -> (r: BorrowedRecords<'_>) {
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
            reveal(records_say);
            self.story.lemma_kept_log();
        }
        self.story.records(&self.captures, &self.grants, &self.in_flight, Ghost(self.hv()))
    }
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// **The ticket of an entry that was written down**, and what it stands for. The device and the
    /// ticket keep the same note of that.
    pub(super) fn ticket(
        &mut self,
        work: Work,
        slot: Option<CompiledSlot>,
        token: Tracked<Submitted>,
        note: Ghost<TicketNote>,
    ) -> (t: CompiledTicket)
        requires
            note@.submitted == token@,
            token@.sid() == old(self).mark@.sid() && token@.dev() == old(self).mark@.dev(),
            old(self).mark@.id() == old(self).notes@.id(),
            !old(self).notes@@.contains_key(token@.num()),
            work_says(work, note@),
            note@.slot == (match slot {
                Some(s) => Some(s.is()),
                None => None,
            }),
        ensures
            t.handle == old(self).handle && t.work == work && t.slot == slot && t.token == token,
            t.entry@.id() == old(self).notes@.id() && t.entry@@ == (token@.num(), note@),
            final(self).notes@.id() == old(self).notes@.id(),
            final(self).notes@@ == old(self).notes@@.insert(token@.num(), note@),
            // All else is as it was.
            *final(self) == (CompiledDevice { notes: final(self).notes, ..*old(self) }),
    {
        let tracked own = self.notes.borrow_mut().insert(token@.num(), note@);
        let tracked entry = own.persist();
        CompiledTicket {
            handle: self.handle,
            work,
            slot,
            token,
            entry: Tracked(entry),
            mark: Tracked(self.mark.borrow().again()),
            came: Prophecy::new(),
        }
    }

    /// **The evidence that a ticket's work is over**: the story tells it, and only once the driver
    /// told of the entry's end and of all ends before it.
    pub(super) fn seen_over(&self, t: &CompiledTicket) -> (r: Tracked<Finished>)
        requires
            self.story.keeps(),
            self.story.book().is_of(t.token@, t.entry@@.1.n),
            may_tell(self.story.calls(), self.story.story(), t.entry@@.1.n),
        ensures
            dones_of(tokens(t), dones(&r@)) && completes(t.submitted(), r@.done()),
    {
        let ghost n = t.entry@@.1.n;
        let d = self.story.tell_end(Tracked(t.token.borrow()), Ghost(n));
        proof {
            reveal(dones_of);
            reveal(completes);
        }
        Tracked(Finished { end: SeenEnd::of(d.get()) })
    }

    /// The session saw these ends.
    pub(super) fn note_saw(&mut self, done: Tracked<Seq<&Finished>>)
        requires
            old(self).story.kept_once(),
            evidence_of(done@, old(self).story.book().sid()),
        ensures
            final(self).story.kept_once(),
            old(self).story.keeps() ==> final(self).story.keeps(),
            final(self).story.driver() == old(self).story.driver(),
            final(self).story.book().goes_on(old(self).story.book()),
            final(self).story.story() == old(self).story.story(),
            saw_pushed(
                old(self).story.book().log().entries(),
                final(self).story.book().log().entries(),
                Seq::new(done@.len(), |i: int| dones(done@[i])),
            ),
            *final(self) == (CompiledDevice { story: final(self).story, ..*old(self) }),
    {
        let tracked ds = dones_held(done.borrow(), done@.len());
        proof {
            let sets = Seq::new(done@.len(), |i: int| dones(done@[i]));
            assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).tokens() == sets[i]
                && ds[i].sid() == self.story.book().sid() by {
                reveal(evidence_of);
            }
            lemma_held(Seq::<&Submitted>::empty(), ds, self.story.book().sid(), Seq::empty(), sets);
        }
        self.story.note_saw(Tracked(ds));
        proof {
            reveal(saw_pushed);
            reveal(recorded);
        }
    }

    /// **The session saw these ends**, as the traits ask it: also of a handle that has ended but is
    /// not given up yet, whose log says no more than what the host held.
    pub(super) fn saw_ends(&mut self, done: Tracked<Seq<&Finished>>)
        requires
            old(self).handle_wf(),
            old(self).hv().usable,
            evidence_of(done@, old(self).hv().sid),
        ensures
            final(self).handle_wf(),
            same(old(self).hv(), final(self).hv()) && final(self).hv().usable,
            final(self).hv().maybe_in_flight == old(self).hv().maybe_in_flight,
            final(self).hv().settled == old(self).hv().settled,
            saw_pushed(
                old(self).hv().log,
                final(self).hv().log,
                Seq::new(done@.len(), |i: int| dones(done@[i])),
            ),
    {
        let ghost was = *self;
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
        }
        self.note_saw(done);
        proof {
            reveal(same_handle);
            if self.ended is None {
                reveal(CompiledDevice::speaks);
                let (book, view) = (self.story.book(), self.story.driver().view());
                assert(line_goes_on(view, view)) by {
                    reveal(line_goes_on);
                }
                assert forall|k: nat| #[trigger]
                    self.notes@@.contains_key(k) implies self.notes@@[k].submitted.num() == k
                    && note_right(book, view, self.notes@@[k]) by {
                    lemma_right_stays(was.story.book(), view, book, view, was.notes@@[k]);
                }
            }
        }
    }

    /// The device may have taken a call that failed: `op` would have been its entry.
    pub(super) fn note_maybe_running(&mut self, op: Ghost<Submission>)
        ensures
            final(self).in_flight.entries() == old(self).in_flight.entries().push(op@),
            final(self).in_flight.sid() == old(self).in_flight.sid(),
            final(self).in_flight.dev() == old(self).in_flight.dev(),
            *final(self) == (CompiledDevice { in_flight: final(self).in_flight, ..*old(self) }),
    {
        record_in_flight(&mut self.in_flight, op);
    }
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// The device gave these bytes.
    pub(super) fn note_grant(&mut self, base: u64, len: u64)
        ensures
            *final(self) == (CompiledDevice { grants: final(self).grants, ..*old(self) }),
            final(self).grants.given() == old(self).grants.given().push(
                (old(self).grants.dev(), base as int, len as nat),
            ),
            final(self).grants.joins() == old(self).grants.joins(),
            final(self).grants.sid() == old(self).grants.sid() && final(self).grants.dev() == old(
                self,
            ).grants.dev(),
    {
        let gave = record_grant(&mut self.grants, base, len);
        self.grants.keep(gave);
    }
}

} // verus!
