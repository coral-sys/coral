//! **When a call is over.** One is said to be over only when each call before it in the handle's
//! log is, and none of them failed. A wait that gives no evidence ends the handle.
//!
//! **The only way to evidence is the driver's word** (`asks::all_ended`): the owner says that all
//! is over up to the ticket's last number, the number stands for the ticket's entry (`note_right`),
//! and so the story lets the end be told. Once a wait has failed, `ended` is set for good, and
//! every later wait is refused.
use super::asks::*;
#[cfg(verus_keep_ghost)]
use super::line::*;
use super::stopped::{fault, in_time, told, CallStopped};
use super::words;
use super::{CompiledDevice, CompiledSlot, CompiledTicket, Finished, Work};
#[cfg(verus_keep_ghost)]
use crate::own::view::quiet;
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::device_story::LogBook;
use coral_runtime_plugin::plugin::backend::{Drained, Fault, FaultKind};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    completes, dones_of, kept, same_handle, HandleView, SlotView,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{dones, tokens};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SessionId;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{HoldsDone, HoldsSubmitted};
use vstd::prelude::*;

verus! {

impl CompiledTicket {
    /// What it stands for.
    pub(super) open(super) spec fn note(self) -> TicketNote {
        self.entry@.value()
    }

    /// The session, the device and the number of the handle that gave it, as the traits ask.
    pub(super) open(super) spec fn on(self) -> (SessionId, DeviceId, nat) {
        (self.token@.sid(), self.token@.dev(), self.handle as nat)
    }

    /// **A ticket's note is of its own entry, work and slot.** A ticket reaches a wait with nothing
    /// said of it, so it brings this along.
    #[verifier::type_invariant]
    pub(super) open(super) spec fn says(self) -> bool {
        &&& self.entry@.key() == self.token@.num() && self.note().submitted == self.token@
        &&& self.mark@.sid() == self.token@.sid() && self.mark@.dev() == self.token@.dev()
        &&& self.mark@.id() == self.entry@.id()
        &&& work_says(self.work, self.note())
        &&& self.note().slot == match self.slot {
            Some(slot) => Some(slot.is()),
            None => None,
        }
    }

    /// **The slot as it will come back.** Of a read-back it has the bytes that the entry laid if
    /// they come. The driver may still fail when they are fetched. Then the slot is the one that
    /// was handed over, the handle has ended, and `no_abort_yet` says so to whoever reads the slot.
    pub(super) open(super) spec fn comes_back(self) -> Option<SlotView> {
        match self.note().slot {
            Some(slot) => Some(
                if self.work is Read && self.came@ {
                    SlotView { bytes: self.note().bytes, ..slot }
                } else {
                    slot
                },
            ),
            None => None,
        }
    }
}

// ---------------------------------------------------------------- The device
impl<D: ProgramDriver> CompiledDevice<D> {
    /// Ticket `t` is of this handle, by the words that the traits ask of it. The marks of the two
    /// show that it is one that this very handle gave (`DeviceMark::lemma_same`).
    pub(super) open(super) spec fn gave(&self, t: CompiledTicket) -> bool {
        t.on() == (self.hv().sid, self.hv().device, self.hv().number)
    }

    /// **A question for an end leaves the handle right**, and all of it that the traits speak of as
    /// it was.
    pub(super) proof fn lemma_asked_device(&self, was: Self)
        requires
            was.handle_wf(),
            was.ended is None,
            asked_on(was.story, self.story),
            self.memory.told().map.allocations == was.memory.told().map.allocations,
            *self == (CompiledDevice { story: self.story, memory: self.memory, ..was }),
        ensures
            self.on_record(),
            kept(was.hv(), self.hv(), true),
            asked_well(was.story, was.memory, self.story, self.memory) ==> self.handle_wf(),
    {
        assert(was.on_record() && was.speaks()) by {
            reveal(CompiledDevice::handle_wf);
        }
        assert(self.on_record()) by {
            reveal(CompiledDevice::on_record);
            reveal(asked_on);
            self.story.lemma_kept_on(was.story);
        }
        assert(self.hv() == was.hv()) by {
            reveal(asked_on);
        }
        assert(kept(was.hv(), self.hv(), true)) by {
            reveal(kept);
            reveal(same_handle);
        }
        if asked_well(was.story, was.memory, self.story, self.memory) {
            assert(self.speaks()) by {
                reveal(CompiledDevice::speaks);
                reveal(asked_on);
                reveal(can_ask);
                reveal(same_bytes);
                reveal(asked_well);
                let (v, v2) = (was.story.driver().view(), self.story.driver().view());
                assert(v2.programs == v.programs && v2.chips == v.chips) by {
                    reveal(line_goes_on);
                }
                self.programs.lemma_stays(v, v2);
                assert forall|k: nat| #[trigger] self.notes@@.contains_key(k) implies {
                    &&& self.notes@@[k].submitted.num() == k
                    &&& note_right(self.story.book(), self.story.driver().view(), self.notes@@[k])
                } by {
                    lemma_right_after(
                        was.story,
                        was.memory,
                        self.story,
                        self.memory,
                        was.notes@@[k],
                    );
                }
            }
            reveal(CompiledDevice::handle_wf);
        }
    }

    /// What the handle knows of a ticket that it gave, while it can be asked.
    proof fn lemma_gave(tracked &self, tracked t: &CompiledTicket)
        requires
            self.handle_wf(),
            self.gave(*t),
            self.ended is None,
        ensures
            can_ask(self.story, self.memory),
            note_right(self.story.book(), self.story.driver().view(), t.note()),
            work_says(t.work, t.note()),
            t.note().submitted == t.token@,
    {
        use_type_invariant(t);
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        t.mark.borrow().lemma_same(self.mark.borrow());
        t.entry.borrow().agree(self.notes.borrow());
        reveal(CompiledDevice::speaks);
        reveal(can_ask);
        assert(self.notes@@.contains_key(t.token@.num()));
    }

    /// Whether a ticket's call and all calls before it are over. **After an end it is refused, for
    /// good.**
    fn over(&mut self, t: &CompiledTicket, wait: bool) -> (r: Result<bool, Fault>)
        requires
            old(self).handle_wf(),
            old(self).gave(*t),
        ensures
            final(self).handle_wf(),
            kept(old(self).hv(), final(self).hv(), r is Ok),
            old(self).ended is Some ==> r is Err && final(self).ended is Some,
            r is Ok ==> final(self).ended is None && final(self).story.keeps() && (wait
                ==> r->Ok_0),
            r matches Ok(true) ==> final(self).story.book().is_of(t.token@, t.note().n) && may_tell(
                final(self).story.calls(),
                final(self).story.story(),
                t.note().n,
            ),
    {
        let ghost was = *self;
        if t.handle != self.handle {
            // The trait has it so: a wait that gives no evidence ends the handle.
            self.usable = false;
            proof {
                self.lemma_unusable(was);
            }
            return Err(fault(FaultKind::Device, words::OTHER_HANDLE));
        }
        if let Some(ended) = self.ended {
            self.usable = false;
            proof {
                self.lemma_unusable(was);
            }
            return Err(ended.fault(FaultKind::Device));
        }
        proof {
            self.lemma_gave(t);
        }
        let asked = all_ended(&mut self.story, &mut self.memory, &t.work, Ghost(t.note()), wait);
        proof {
            self.lemma_asked_device(was);
        }
        match asked {
            Ok(over) => {
                proof {
                    reveal(asked_well);
                    reveal(can_ask);
                }
                Ok(over)
            },
            Err(why) => {
                let ghost asked = *self;
                let said = self.no_evidence(why);
                proof {
                    self.lemma_no_evidence(asked, was);
                }
                Err(said)
            },
        }
    }

    /// A handle that may not be used any more is right, and the same but for that.
    proof fn lemma_unusable(&self, was: Self)
        requires
            was.handle_wf(),
            *self == (CompiledDevice { usable: false, ..was }),
        ensures
            self.handle_wf(),
            kept(was.hv(), self.hv(), false),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        reveal(CompiledDevice::speaks);
        reveal(kept);
        reveal(same_handle);
    }

    /// After a question that failed the handle has ended, and is right as one that has.
    proof fn lemma_no_evidence(&self, asked: Self, was: Self)
        requires
            asked.on_record(),
            kept(was.hv(), asked.hv(), true),
            self.ended is Some,
            *self == (CompiledDevice { usable: false, ended: self.ended, ..asked }),
        ensures
            self.handle_wf(),
            kept(was.hv(), self.hv(), false),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        reveal(kept);
        reveal(same_handle);
    }

    /// **Waits for a ticket's end.** Evidence comes from the story alone, and after an end never
    /// again.
    pub(super) fn waited(&mut self, t: &CompiledTicket) -> (r: Result<Tracked<Finished>, Fault>)
        requires
            old(self).handle_wf(),
            old(self).gave(*t),
        ensures
            final(self).handle_wf(),
            kept(old(self).hv(), final(self).hv(), r is Ok),
            r matches Ok(c) ==> dones_of(tokens(t), dones(&c@)) && completes(t.token@, c@.done()),
            old(self).ended is Some ==> r is Err && final(self).ended is Some,
            r is Ok ==> final(self).ended is None,
    {
        self.over(t, true)?;
        Ok(self.seen_over(t))
    }

    /// Asks for a ticket's end.
    pub(super) fn queried(&mut self, t: &CompiledTicket) -> (r: Result<
        Option<Tracked<Finished>>,
        Fault,
    >)
        requires
            old(self).handle_wf(),
            old(self).gave(*t),
        ensures
            final(self).handle_wf(),
            kept(old(self).hv(), final(self).hv(), r is Ok),
            r matches Ok(Some(c)) ==> dones_of(tokens(t), dones(&c@)) && completes(
                t.token@,
                c@.done(),
            ),
            old(self).ended is Some ==> r is Err && final(self).ended is Some,
            r is Ok ==> final(self).ended is None,
    {
        if !self.over(t, false)? {
            return Ok(None);
        }
        Ok(Some(self.seen_over(t)))
    }

    /// **The slot of a copy that was seen to end**, with the bytes of a readback in it: while the
    /// handle has not ended, they are those that the entry laid.
    pub(super) fn slot_back(&mut self, t: CompiledTicket) -> (s: Option<CompiledSlot>)
        requires
            old(self).handle_wf(),
            old(self).gave(t),
        ensures
            final(self).handle_wf(),
            kept(old(self).hv(), final(self).hv(), true),
            t.comes_back() == match s {
                Some(s) => Some(s.is()),
                None => None,
            },
            old(self).ended is Some ==> final(self).ended is Some,
            final(self).ended is None && t.work is Read ==> s is Some && slot_holds(
                final(self).story.story(),
                t.note().n,
                s->0.is().bytes,
            ),
    {
        let ghost was = *self;
        let ghost note = t.note();
        proof {
            use_type_invariant(&t);
            if self.ended is None {
                self.lemma_gave(&t);
            }
        }
        let CompiledTicket { handle, work, slot, came, .. } = t;
        if handle != self.handle {
            // No refusal is left here. The bytes of the slot are not to be believed, and
            // `no_abort_yet` says so.
            self.end(CallStopped::lost(words::OTHER_HANDLE));
            came.resolve(&false);
            proof {
                self.lemma_ended(was, was);
            }
            return slot;
        }
        let (read, mut slot) = match (work, slot) {
            (Work::Read(read), Some(slot)) => (read, slot),
            (_, slot) => {
                came.resolve(&false);
                proof {
                    reveal(kept);
                    reveal(same_handle);
                }
                return slot;
            },
        };
        if self.ended.is_some() {
            // Nobody believes a slot of a handle that has ended, so it goes back as it is.
            came.resolve(&false);
            proof {
                reveal(kept);
                reveal(same_handle);
            }
            return Some(slot);
        }
        // The readback was seen to end, so the owner has its bytes. If not, nobody can speak for
        // the device, and `no_abort_yet` says so to whoever reads the slot.

        let gave = bytes_of(&mut self.story, &self.memory, read, Ghost(note));
        let ghost asked = *self;
        proof {
            self.lemma_asked_device(was);
        }
        let why = match gave {
            Ok(bytes) => if bytes.len() as u64 == slot.range.length() {
                let ghost had = slot.is();
                slot.bytes = bytes;
                assert(slot.is() == (SlotView { bytes: note.bytes, ..had })) by {
                    assert(slot.is().bytes =~= note.bytes);
                }
                came.resolve(&true);
                return Some(slot);
            } else {
                CallStopped::lost(words::WRONG_ANSWER)
            },
            Err(why) => why,
        };
        came.resolve(&false);
        self.end(why);
        proof {
            self.lemma_ended(asked, was);
        }
        Some(slot)
    }

    /// A handle that has ended is right, and what the traits speak of is as it was.
    pub(super) proof fn lemma_ended(&self, asked: Self, was: Self)
        requires
            asked.on_record() || asked.handle_wf(),
            asked.hv() == was.hv() || kept(was.hv(), asked.hv(), true),
            self.ended is Some,
            *self == (CompiledDevice { ended: self.ended, ..asked }),
        ensures
            self.handle_wf(),
            kept(was.hv(), self.hv(), true),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        reveal(kept);
        reveal(same_handle);
    }

    /// **Waits until nothing runs.** `Ok` only by the driver's own word on every call that it got.
    pub(super) fn drained(&mut self) -> (r: Result<Drained, Fault>)
        requires
            old(self).handle_wf(),
        ensures
            final(self).handle_wf(),
            r matches Ok(d) ==> d is Clean && final(self).hv() == (HandleView {
                retired: old(self).hv().log.len(),
                settled: true,
                ..old(self).hv()
            }),
            r is Err ==> kept(old(self).hv(), final(self).hv(), false),
            old(self).ended is Some ==> final(self).ended is Some,
    {
        let ghost was = *self;
        let done = if self.ended.is_some() {
            self.drained_late()
        } else {
            self.all_drained()
        };
        match done {
            Ok(()) => {
                self.settled = Ghost(true);
                proof {
                    reveal(CompiledDevice::handle_wf);
                    reveal(CompiledDevice::on_record);
                    reveal(CompiledDevice::speaks);
                }
                Ok(Drained::Clean)
            },
            Err(why) => {
                let ghost asked = *self;
                let said = self.no_evidence(why);
                proof {
                    self.lemma_no_evidence(asked, was);
                }
                Err(said)
            },
        }
    }

    /// Everything that was written down is over, and the log is retired.
    fn all_drained(&mut self) -> (r: Result<(), CallStopped>)
        requires
            old(self).handle_wf(),
            old(self).ended is None,
        ensures
            final(self).ended is None,
            r is Ok ==> final(self).handle_wf() && final(self).hv() == (HandleView {
                retired: old(self).hv().log.len(),
                ..old(self).hv()
            }),
            r is Err ==> final(self).on_record() && kept(old(self).hv(), final(self).hv(), true),
    {
        let ghost was = *self;
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
            reveal(CompiledDevice::speaks);
            reveal(can_ask);
        }
        let gave = match told(self.story.ask().drain()) {
            Ok(waited) => in_time(waited),
            Err(why) => Err(why),
        };
        proof {
            if gave is Ok {
                lemma_asked(was.story, self.story, self.memory);
            } else {
                lemma_calls_of(was.story, self.story);
                reveal(asked_on);
                reveal(quiet);
            }
            self.lemma_asked_device(was);
        }
        gave?;
        let ghost rests = *self;
        let gave = give_up(&mut self.story, &mut self.memory);
        proof {
            lemma_calls_of(rests.story, self.story);
            self.lemma_asked_device(rests);
            reveal(kept);
            reveal(same_handle);
        }
        gave?;
        let ghost over = *self;
        proof {
            reveal(asked_well);
        }
        self.story.retire_all();
        proof {
            self.lemma_retired(over);
        }
        Ok(())
    }

    /// The handle is right when its whole log is retired.
    proof fn lemma_retired(&self, was: Self)
        requires
            was.handle_wf(),
            was.ended is None,
            self.story.keeps(),
            self.story.driver() == was.story.driver(),
            self.story.book().retired() == self.story.book().log().entries().len(),
            self.story.book().log() == was.story.book().log(),
            self.story.book().table() == was.story.book().table(),
            self.story.story() == was.story.story(),
            *self == (CompiledDevice { story: self.story, ..was }),
        ensures
            self.handle_wf(),
            self.hv() == (HandleView { retired: was.hv().log.len(), ..was.hv() }),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        self.story.lemma_keeps_once();
        assert(self.speaks()) by {
            reveal(CompiledDevice::speaks);
            assert forall|k: nat| #[trigger] self.notes@@.contains_key(k) implies {
                &&& self.notes@@[k].submitted.num() == k
                &&& note_right(self.story.book(), self.story.driver().view(), self.notes@@[k])
            } by {
                assert(was.notes@@.contains_key(k));
                reveal(note_right);
                reveal(LogBook::is_of);
            }
        }
    }

    /// **A drain of a handle that has ended.** The log cannot grow any more. The owner may still
    /// live, and then its word counts: every call that its driver got has ended, written down or
    /// not.
    fn drained_late(&mut self) -> (r: Result<(), CallStopped>)
        requires
            old(self).handle_wf(),
            old(self).ended is Some,
        ensures
            final(self).ended == old(self).ended,
            final(self).on_record(),
            r is Ok ==> final(self).handle_wf() && final(self).hv() == (HandleView {
                retired: old(self).hv().log.len(),
                ..old(self).hv()
            }),
            r is Err ==> kept(old(self).hv(), final(self).hv(), true),
    {
        let ghost was = *self;
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
        }
        let gave = match told(self.story.rest()) {
            Ok(waited) => in_time(waited),
            Err(why) => Err(why),
        };
        proof {
            assert(self.hv() == was.hv());
            reveal(kept);
            reveal(same_handle);
        }
        gave?;
        self.rests_late();
        Ok(())
    }

    /// Nothing of a handle that has ended runs any more, by the driver's own word.
    fn rests_late(&mut self)
        requires
            old(self).ended is Some,
            at_rest(old(self).story.calls()),
        ensures
            *final(self) == (CompiledDevice {
                rested: Ghost(Some(old(self).hv().log.len())),
                ..*old(self)
            }),
    {
        self.rested = Ghost(Some(self.hv().log.len()));
    }

    /// The fault of a call that waits.
    fn no_evidence(&mut self, why: CallStopped) -> (f: Fault)
        ensures
            final(self).ended is Some,
            *final(self) == (CompiledDevice {
                usable: false,
                ended: final(self).ended,
                ..*old(self)
            }),
    {
        self.usable = false;
        let words = self.end(why);
        words.fault(FaultKind::Device)
    }

    /// Whether nobody can speak for the device any more.
    pub(super) fn speaks_still(&self) -> (r: Result<(), Fault>)
        ensures
            r is Ok <==> self.ended is None,
    {
        match self.ended {
            Some(ended) => Err(ended.fault(FaultKind::Device)),
            None => Ok(()),
        }
    }
}

} // verus!
