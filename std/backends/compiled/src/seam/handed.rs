//! **What stands once a call was handed over, or was not.** An entry joined the story and the
//! memory is the story's again: the handle is right, and the traits' promise (`pushed`) holds. Or
//! the device may have taken the call: then the handle has ended, its book is as it was, and the op
//! stands among those that may be in flight. Proofs alone.
#[cfg(verus_keep_ghost)]
use super::life::COPY_DIGEST;
#[cfg(verus_keep_ghost)]
use super::line::*;
#[cfg(verus_keep_ghost)]
use super::submits::op_handed;
use super::CompiledDevice;
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::CallMade;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::device_story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::grows::entry_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{done_sets, ticket_sets};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The words of a copy as the traits say them are those of the story.
pub(super) proof fn lemma_copy_sent(from: DevRange, to: DevRange)
    ensures
        copy_sent(COPY_DIGEST@, seq![(from, to)]).words == copy_words(from@, to@),
{
    reveal(copy_sent);
    let words = copy_sent(COPY_DIGEST@, seq![(from, to)]).words;
    assert(words.len() == 3);
    assert(words[0] == copy_words(from@, to@)[0]);
    assert(words[1] == copy_words(from@, to@)[1]);
    assert(words[2] == copy_words(from@, to@)[2]);
    assert(words =~= copy_words(from@, to@));
}

/// Bytes that one memory holds on a range of the device, the other holds as well.
// verus-lint: allow(bytes): what `holds_at` says of a range
pub(super) proof fn lemma_holds_same(dev: DeviceId, m0: Mem, m1: Mem, at: MemRange, bytes: Seq<u8>)
    requires
        holds_at(m0, at, bytes),
        same_on(dev, m0, m1),
        at.device == dev,
    ensures
        holds_at(m1, at, bytes),
{
    reveal(holds_at);
    reveal(same_on);
    assert forall|i: int|
        #![trigger m1.bytes[Addr { device: at.device(), offset: at.base() + i }]]
        #![trigger m1.bytes.contains_key(Addr { device: at.device(), offset: at.base() + i })]
        0 <= i < bytes.len() implies m1.bytes.contains_key(
        Addr { device: at.device(), offset: at.base() + i },
    ) && m1.bytes[Addr { device: at.device(), offset: at.base() + i }] == bytes[i] by {
        let x = Addr { device: at.device(), offset: at.base() + i };
        assert(m0.bytes[x] == bytes[i]);
        assert(m0.bytes.contains_key(x));
    }
}

/// The two are the same on the device, seen from the other one, and through a third.
pub(super) proof fn lemma_same_through(dev: DeviceId, a: Mem, b: Mem, c: Mem)
    requires
        same_on(dev, a, b),
        same_on(dev, c, b),
    ensures
        same_on(dev, a, c),
{
    reveal(same_on);
    assert forall|x: Addr| x.device == dev implies (#[trigger] a.bytes.contains_key(x)
        <==> c.bytes.contains_key(x)) && (a.bytes.contains_key(x) ==> a.bytes[x] == c.bytes[x]) by {
        assert(c.bytes.contains_key(x) <==> b.bytes.contains_key(x));
    }
}

/// The memory of a longer story: that before the entry, and what the entry laid.
pub(super) proof fn lemma_memory_after(s: Story, e: StoryEntry)
    ensures
        laid_at(Story { entries: s.entries.push(e), ..s }, s.entries.len() as int + 1) == laid_at(
            s,
            s.entries.len() as int,
        ) + lays(e.note),
{
    lemma_laid_at_push(s, e, s.entries.len() as int);
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// What the traits say of an op, by the number that the log gave it.
    pub(super) proof fn lemma_op(
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        waits: Waits<'_, Self>,
        n: nat,
    )
        requires
            held_known(held.tickets@, held.dones@) == known_of(
                ticket_sets(waits.device@),
                done_sets(waits.host@),
            ),
            held_waits(held.tickets@, held.dones@) == waits_of(
                waits.sid@,
                ticket_sets(waits.device@),
                done_sets(waits.host@),
            ),
        ensures
            op_of(n, at, stream, e, held) == op_handed::<D>(
                at,
                stream,
                seq![e.sent],
                coral_backend_compiled_model::noted::staged_by(e.note),
                waits,
            )(n),
    {
    }

    /// **An entry joined, and the memory is the story's: the handle is right.**
    pub(super) proof fn lemma_handed(
        &self,
        was: Self,
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        t: Option<Submitted>,
    )
        requires
            was.handle_wf(),
            was.ended is None,
            *self == (CompiledDevice { story: self.story, memory: self.memory, ..was }),
            self.story.keeps(),
            self.story.driver().wf(),
            self.story.driver().view().live,
            self.story.book().joined(was.story.book(), at, stream, e, held, t),
            line_goes_on(was.story.driver().view(), self.story.driver().view()),
            self.programs.wf(was.story.driver().view()) ==> self.programs.wf(
                self.story.driver().view(),
            ),
            self.memory.told().map.allocations == was.memory.told().map.allocations,
            self.memory.wf(self.story.driver().view(), self.story.book().dev()),
            same_on(self.story.book().dev(), self.memory.mem(), self.story.book().memory()),
        ensures
            self.handle_wf(),
    {
        assert(was.on_record() && was.speaks()) by {
            reveal(CompiledDevice::handle_wf);
        }
        assert(self.on_record()) by {
            reveal(CompiledDevice::on_record);
            self.story.lemma_keeps_once();
        }
        assert(self.speaks()) by {
            reveal(CompiledDevice::speaks);
            let (book, view) = (self.story.book(), self.story.driver().view());
            assert(was.story.book().story().entries.is_prefix_of(book.story().entries));
            assert forall|k: nat| #[trigger]
                self.notes@@.contains_key(k) implies self.notes@@[k].submitted.num() == k
                && note_right(book, view, self.notes@@[k]) by {
                lemma_right_stays(
                    was.story.book(),
                    was.story.driver().view(),
                    book,
                    view,
                    was.notes@@[k],
                );
            }
        }
        reveal(CompiledDevice::handle_wf);
    }

    /// **The traits' promise of a call that was handed over.**
    pub(super) proof fn lemma_pushed(
        &self,
        was: Self,
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        waits: Waits<'_, Self>,
        t: Option<Submitted>,
    )
        requires
            was.handle_wf() && was.usable && was.ended is None,
            self.usable && self.hv() == (HandleView { log: self.hv().log, ..was.hv() }),
            self.story.book().joined(was.story.book(), at, stream, e, held, t),
            held_known(held.tickets@, held.dones@) == known_of(
                ticket_sets(waits.device@),
                done_sets(waits.host@),
            ),
            held_waits(held.tickets@, held.dones@) == waits_of(
                waits.sid@,
                ticket_sets(waits.device@),
                done_sets(waits.host@),
            ),
        ensures
            pushed(
                was.hv(),
                self.hv(),
                op_handed::<D>(
                    at,
                    stream,
                    seq![e.sent],
                    coral_backend_compiled_model::noted::staged_by(e.note),
                    waits,
                ),
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                t is Some,
                Ok(
                    match t {
                        Some(t) => Some(t.tokens()),
                        None => None,
                    },
                ),
            ),
    {
        reveal(pushed);
        reveal(same_handle);
        reveal(LogBook::op_joined);
        reveal(recorded);
        let n = entry_num(self.story.book().log().entries().last());
        Self::lemma_op(at, stream, e, held, waits, n);
        assert(num_after(was.hv().log, held_known(held.tickets@, held.dones@), n));
    }

    /// The view of a handle whose entry joined differs in the log alone.
    pub(super) proof fn lemma_view_handed(
        &self,
        was: Self,
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        t: Option<Submitted>,
    )
        requires
            was.handle_wf() && was.ended is None,
            *self == (CompiledDevice { story: self.story, memory: self.memory, ..was }),
            self.story.book().joined(was.story.book(), at, stream, e, held, t),
        ensures
            self.hv() == (HandleView { log: self.hv().log, ..was.hv() }),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
    }

    /// **The token of the entry that joined is for a ticket of this handle**: its number is that of
    /// no ticket before, and its session and device are those of the handle's mark.
    pub(super) proof fn lemma_new_number(
        &self,
        was: Self,
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        t: Submitted,
    )
        requires
            was.handle_wf() && was.ended is None,
            self.story.book().joined(was.story.book(), at, stream, e, held, Some(t)),
        ensures
            !was.notes@@.contains_key(t.num()),
            t.sid() == was.mark@.sid() && t.dev() == was.mark@.dev(),
            was.mark@.id() == was.notes@.id(),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::speaks);
        reveal(CompiledDevice::on_record);
        assert(t.sid() == was.story.book().sid() && t.dev() == was.story.book().dev()) by {
            reveal(LogBook::op_joined);
            reveal(recorded);
        }
        let log = was.story.book().log().entries();
        assert(num_after(log, held_known(held.tickets@, held.dones@), t.num())) by {
            reveal(LogBook::op_joined);
            reveal(recorded);
        }
        if was.notes@@.contains_key(t.num()) {
            let note = was.notes@@[t.num()];
            assert(note_right(was.story.book(), was.story.driver().view(), note));
            reveal(note_right);
            reveal(LogBook::is_of);
            let i = choose|i: int| #[trigger] entry_of(log, note.submitted, note.n, i);
            reveal(entry_of);
            reveal(num_after);
            assert(entry_num(log[i]) < t.num());
        }
    }

    /// **One more ticket, whose note is right, leaves the handle right.**
    pub(super) proof fn lemma_ticketed(&self, was: Self, note: TicketNote)
        requires
            was.handle_wf() && was.ended is None,
            *self == (CompiledDevice { notes: self.notes, ..was }),
            self.notes@.id() == was.notes@.id(),
            self.notes@@ == was.notes@@.insert(note.submitted.num(), note),
            note_right(was.story.book(), was.story.driver().view(), note),
        ensures
            self.handle_wf(),
            self.hv() == was.hv(),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        reveal(CompiledDevice::speaks);
    }

    /// **The owner ended before anything was written down.** What holds of a handle for ever holds
    /// still, and the traits see no change yet.
    pub(super) proof fn lemma_lost(&self, was: Self)
        requires
            was.handle_wf(),
            *self == (CompiledDevice { story: self.story, memory: self.memory, ..was }),
            self.story.book() == was.story.book(),
            self.story.driver().wf(),
            was.story.calls().is_prefix_of(self.story.calls()),
            self.memory.told().map.allocations == was.memory.told().map.allocations,
        ensures
            self.on_record(),
            self.hv() == was.hv(),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        self.story.lemma_kept_on(was.story);
    }

    /// **The traits' promise of a call that the device may have taken**: the log is as it was, and
    /// the op stands among those that may be in flight.
    pub(super) proof fn lemma_maybe_pushed(
        &self,
        was: Self,
        op: spec_fn(nat) -> Submission,
        known: ISet<Know>,
        n: nat,
        record: bool,
        kind: FaultKind,
    )
        requires
            num_after(was.hv().log, known, n),
            self.hv() == (HandleView {
                usable: false,
                settled: false,
                maybe_in_flight: seq![op(n)],
                ..was.hv()
            }),
            !(kind is NotEnqueued),
        ensures
            pushed(was.hv(), self.hv(), op, known, record, Err(kind)),
    {
        reveal(pushed);
        reveal(same_handle);
    }

    /// The traits' promise of a refusal: nothing changed.
    pub(super) proof fn lemma_not_pushed(
        &self,
        was: Self,
        op: spec_fn(nat) -> Submission,
        known: ISet<Know>,
        record: bool,
        kind: FaultKind,
    )
        requires
            was.hv().usable,
            self.hv() == was.hv(),
            kind is NotEnqueued,
        ensures
            pushed(was.hv(), self.hv(), op, known, record, Err(kind)),
    {
        reveal(pushed);
        reveal(kept);
        reveal(same_handle);
    }
}

} // verus!
