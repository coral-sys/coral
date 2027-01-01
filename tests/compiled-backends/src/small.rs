//! **A backend of one chip and one program** ([`SmallDevice`]), over the promises of the driver
//! alone.
//!
//! The program reads the array that lies on one range and gives a new one, which is laid over
//! another. The backend still has an older array of the first range, as a real one does while a
//! step that reads it runs. So each way to lie is one word of this file away:
//!
//! 1. it runs its other program, and writes down the first;
//! 2. it hands the program the older array;
//! 3. it tells of an end without a wait;
//! 4. it reads the older array back;
//! 5. it reads the right array back, and gives the host other bytes;
//! 6. it runs a program and writes nothing down;
//! 7. it reads the result of a program whose end it did not wait for, and tells the end of the
//!    read;
//! 8. it says that the device is at rest while a program runs;
//! 9. it writes a launch down that the driver did not make;
//! 10. it writes one launch down twice;
//! 11. it runs two programs, and writes the second down first;
//! 12. it tells of the end of a step while the one before it is open;
//! 13. it waits for an event of another open device, and tells the end of its own launch.
//!
//! It holds a [`DeviceStory`] and no log and no driver of its own: each call of the driver, each
//! entry and each end goes through that.
//!
//! Each lie is a planted fault (`config/planted-faults`), refused where it says something that the
//! driver's calls do not.
#![allow(
    clippy::match_like_matches_macro,
    clippy::vec_init_then_push,
    reason = "written out for Verus and for the planted faults, which change one line of it"
)]
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_backend_compiled_model::calls::ProgramData;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::{Story, StoryEntry};
use coral_backend_compiled_records::device_story::DeviceStory;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::device_story::{upload_of, LogBook};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::grows::{lemma_one_read, reads_from, reads_on};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::held_in;
use coral_runtime_submission::tokens::{Done, Held, Submitted};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, Mem};
use coral_spec::execution::memory::{DeviceId, MemRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SlotWord;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SessionId;
use coral_spec::execution::run::{EventRef, Sent};
use coral_backend_compiled_driver::arrays::*;
use coral_backend_compiled_driver::driver::{KeepsCalls, ProgramDriver};
use std::sync::Arc;
use std::time::Duration;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// Where the two ranges lie, and what the program is.
pub ghost struct Layout {
    /// The device.
    pub dev: DeviceId,
    /// The range that the program reads.
    pub from: MemRange,
    /// The range that its result is laid over.
    pub into: MemRange,
    /// The program.
    pub program: ProgramData,
}

impl Layout {
    /// The ranges share no byte, and the program takes the one and gives the other, on one chip.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        let p = self.program;
        &&& self.from.device == self.dev && self.into.device == self.dev
        &&& self.from.addrs().disjoint(self.into.addrs())
        &&& p.chips == 1 && p.takes.len() == 1 && p.gives.len() == 1 && p.in_place == seq![
            None::<int>,
        ]
        &&& p.takes[0].slot == 0 && p.gives[0].slot == 1
        &&& p.takes[0].len == self.from.len && p.gives[0].len == self.into.len
        &&& size_of(p.takes[0].kind) == self.from.len && size_of(p.gives[0].kind) == self.into.len
        &&& p.takes[0].chips == ISet::empty().insert(0int) && p.gives[0].chips
            == ISet::empty().insert(0int)
    }

    /// What a launch of the program receives.
    pub open spec fn is_launch(self, sent: Sent) -> bool {
        &&& sent.code == self.program.text && sent.words.len() == 2
        &&& sent.words[0] == SlotWord::Ptr(Some(self.from.addr())) && sent.words[1]
            == SlotWord::Ptr(Some(self.into.addr()))
    }

    /// What a read-back of range `at` into `to` receives.
    pub open spec fn is_read(self, at: MemRange, sent: Sent, to: MemRange) -> bool {
        to.device != self.dev && to.len == at.len && sent.words == copy_words(at, to)
    }

    /// What an upload over the range that the program reads receives.
    pub open spec fn is_upload(self, sent: Sent) -> bool {
        sent.words.len() == 3 && sent.words[1] == SlotWord::Ptr(Some(self.from.addr()))
    }
}

/// The driver, as a story takes it: that a program did what its file does is said of arrays of the
/// kinds that the file takes, and of no other.
pub struct AskedDriver<D: ProgramDriver> {
    /// The driver.
    pub driver: D,
}

impl<D: ProgramDriver> KeepsCalls for AskedDriver<D> {
    open spec fn calls(&self) -> Seq<CallMade> {
        self.driver.calls()
    }

    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    open spec fn file_ran(file: Seq<u8>, ran: RanLists) -> bool {
        are_of(ran.takes, D::file_takes(file)) ==> D::file_ran(file, ran)
    }
}

/// The backend.
#[allow(dead_code, reason = "the other program and the older array are for the planted faults, the layout is for specifications")]
pub struct SmallDevice<D: ProgramDriver> {
    /// The driver, and what was written down of its calls.
    story: DeviceStory<AskedDriver<D>>,
    /// The program of the plan, and another one that the device has.
    program: D::Program,
    other: D::Program,
    /// What lies on the first range now, and what lay there before.
    now: D::Array,
    before: D::Array,
    /// An event of another device that the process has open.
    stray: D::Event,
    layout: Ghost<Layout>,
}

/// A launch that the device took.
pub struct SmallRun<D: ProgramDriver> {
    /// The result.
    pub made: D::Array,
    /// Is over when the launch is.
    pub event: D::Event,
    /// The ticket of its entry.
    pub ticket: Tracked<Submitted>,
}

/// A read-back that is over.
pub struct SmallRead {
    /// The bytes.
    pub bytes: Vec<u8>,
    /// The ticket of its entry.
    pub ticket: Tracked<Submitted>,
}

/// A call that waits for nothing.
fn no_waits<'a>() -> (h: Held<'a>)
    ensures
        forall|sid: SessionId| #[trigger] held_in(sid, h.tickets@, h.dones@),
{
    let tracked tickets: Seq<&'a Submitted> = Seq::tracked_empty();
    let tracked dones: Seq<&'a Done> = Seq::tracked_empty();
    proof {
        reveal(held_in);
    }
    Held { tickets: Tracked(tickets), dones: Tracked(dones) }
}

impl<D: ProgramDriver> SmallDevice<D> {
    /// The calls that its driver got.
    pub closed spec fn calls(&self) -> Seq<CallMade> {
        self.story.calls()
    }

    /// Which open device its driver is.
    pub closed spec fn device(&self) -> Loc {
        self.story.driver().driver.device()
    }

    /// Its log, and what it says that it did.
    pub closed spec fn book(&self) -> LogBook<AskedDriver<D>> {
        self.story.book()
    }

    /// What it says that it did.
    pub open spec fn story(&self) -> Story {
        self.book().story()
    }

    /// Its ranges and its program.
    pub closed spec fn layout(&self) -> Layout {
        self.layout@
    }

    /// **Every call of the driver is written down**, and the array that it has for the first range
    /// holds the memory's bytes there.
    pub closed spec fn wf(&self) -> bool {
        let l = self.layout@;
        &&& l.wf() && self.story.driver().driver.chip_count() == 1
        &&& self.story.keeps() && of_layout(self.story.book(), l)
        &&& D::file(&self.program) == l.program.file
        &&& D::takes_and_gives(&self.program) == (SignatureView {
            inputs: seq![l.program.takes[0].kind],
            outputs: seq![l.program.gives[0].kind],
        })
        &&& self.now.holds().chip == 0 && self.now.holds().kind == l.program.takes[0].kind
            && self.now.holds().bytes.len() == l.from.len
        &&& mem_has(self.story.book().memory(), Laid { at: l.from, bytes: self.now.holds().bytes })
    }

    /// The memory has `bytes` on the range of the program's result.
    // verus-lint: allow(bytes): what an array holds
    pub closed spec fn has(&self, bytes: Seq<u8>) -> bool {
        bytes.len() == self.layout@.into.len && mem_has(
            self.book().memory(),
            Laid { at: self.layout@.into, bytes },
        )
    }

    /// What every reader may know: the story is right.
    pub proof fn lemma_story(&self)
        requires
            self.wf(),
        ensures
            self.layout().wf(),
            story_right(seq![self.layout().program], self.calls(), self.layout().dev, self.story()),
    {
        self.story.lemma_keeps_story();
        reveal(coral_backend_compiled_model::whole::keeps_story);
    }

    /// **Uploads `bytes`** over the range that the program reads. The event is over once they are
    /// on the chip. `None`: the driver refused, and the device is not to be used.
    pub fn upload(
        &mut self,
        at: Ghost<EventRef>,
        sent: Ghost<Sent>,
        bytes: Arc<Vec<u8>>,
        of: &ArrayType,
    ) -> (r: Option<(Tracked<Submitted>, D::Event)>)
        requires
            old(self).wf(),
            old(self).layout().is_upload(sent@),
            bytes@.len() == old(self).layout().from.len,
            of.kind() == old(self).layout().program.takes[0].kind,
        ensures
            final(self).device() == old(self).device(),
            final(self).layout() == old(self).layout(),
            r matches Some(x) ==> {
                let n = old(self).story().entries.len();
                &&& final(self).wf() && final(self).book().goes_on(old(self).book())
                &&& final(self).story().entries == old(self).story().entries.push(
                    upload_of(old(self).layout().from, bytes@, sent@),
                )
                &&& final(self).book().is_of(x.0@, n as int)
            },
    {
        let ghost l = self.layout@;
        let ghost held = bytes@;
        let ghost was = self.story.book().story();
        let ghost e = upload_of(l.from, bytes@, sent@);
        proof {
            reveal(Layout::wf);
            reveal(entry_right);
        }
        let t = self.story.note_upload(at, 0, Ghost(e), no_waits());
        let ghost written = self.story;
        match self.story.ask().driver.to_device(0, bytes, of) {
            Ok((array, came)) => {
                proof {
                    self.story.driver_called(written, CallMade::Sent { array: array.holds() });
                    lemma_laid_last(was, e, Laid { at: l.from, bytes: held });
                }
                self.before = array;
                core::mem::swap(&mut self.now, &mut self.before);
                Some((t, came))
            },
            Err(_) => None,
        }
    }

    /// **Launches the program.** `None`: the device may have begun, or the driver refused.
    pub fn launch(&mut self, at: Ghost<EventRef>, sent: Ghost<Sent>) -> (r: Option<SmallRun<D>>)
        requires
            old(self).wf(),
            old(self).layout().is_launch(sent@),
        ensures
            final(self).device() == old(self).device(),
            r matches Some(x) ==> D::made_by(&x.event) == old(self).device(),
            final(self).layout() == old(self).layout(),
            r matches Some(x) ==> final(self).wf() && final(self).has(x.made.holds().bytes)
                && final(self).story().start == old(self).story().start && exists|l: LaunchNote|
             #[trigger]
                writes_down(old(self).story(), final(self).story(), sent@, l) && l.call
                    == D::call_of(&x.event),
            r matches Some(x) ==> final(self).book().goes_on(old(self).book())
                && final(self).book().is_of(x.ticket@, old(self).story().entries.len() as int),
            r is Some ==> final(self).calls() == old(self).calls().push(final(self).calls().last()),
    {
        let ghost calls = self.story.calls();
        let ghost was = self.story.book().story();
        let ghost l = self.layout@;
        proof {
            reveal(Layout::wf);
        }
        let ghost took = Laid { at: l.from, bytes: self.now.holds().bytes };
        let mut arguments = Vec::new();
        arguments.push(ProgramArgument::Borrowed(&self.now));
        let mut inputs = Vec::new();
        inputs.push(ChipArguments { arguments });
        let ghost asked = inputs@;
        match self.story.ask().driver.execute(&self.program, inputs) {
            Ok(x) => {
                let ghost made = Laid { at: l.into, bytes: gave(x.outputs@)[0].arrays[0].bytes };
                let ghost note = LaunchNote {
                    program: 0,
                    call: calls.len() as int,
                    takes: seq![took],
                    gives: seq![made],
                };
                let ghost e = StoryEntry { sent: sent@, note: EntryNote::Launch(note) };
                proof {
                    assert(self.story.calls().drop_last() =~= calls);
                    assert(given(asked)[0].arrays =~= seq![self.now.holds()]);
                    lemma_one_chip(l, self.now.holds(), given(asked), gave(x.outputs@), took, made);
                    reveal(launch_right);
                    reveal(lies_right);
                    reveal(entry_right);
                    assert(apart(made, took));
                    assert(launch_right(
                        l.program,
                        self.story.calls(),
                        LaunchAt { dev: l.dev, m: self.story.book().memory(), sent: sent@ },
                        note,
                    ));
                }
                let t = self.story.note_launch(at, 0, Ghost(e), no_waits(), true);
                proof {
                    lemma_kept(was, e, l.dev, took);
                    lemma_laid_last(was, e, made);
                    assert(writes_down(was, self.story.book().story(), sent@, note));
                }
                assert(gave(x.outputs@).len() == x.outputs@.len());
                assert(gave(x.outputs@)[0].arrays.len() == x.outputs@[0].arrays@.len());
                let ghost result = x.outputs@[0].arrays@[0];
                let mut outputs = x.outputs;
                let Some(mut own) = outputs.pop() else {
                    return None;
                };
                let Some(made) = own.arrays.pop() else {
                    return None;
                };
                assert(made == result);
                Some(SmallRun { made, event: x.done, ticket: Tracked(t.get().tracked_unwrap()) })
            },
            Err(_) => None,
        }
    }

    /// **Asks for the end of the last launch**, whose ticket is `t`, for `limit` at most, and tells
    /// of it: it and all before it are over.
    pub fn over(&mut self, event: &D::Event, t: Tracked<&Submitted>, limit: Duration) -> (r: Option<
        Tracked<Done>,
    >)
        requires
            old(self).wf(),
            D::made_by(event) == old(self).device(),
            old(self).story().entries.len() > 0,
            old(self).story().entries.last().note matches EntryNote::Launch(l) && l.call
                == D::call_of(event),
            old(self).book().is_of(*t@, old(self).story().entries.len() - 1),
            forall|k: int|
                0 <= k < old(self).story().entries.len() - 1 ==> entry_over(
                    old(self).calls(),
                    #[trigger] old(self).story().entries[k].note,
                ),
        ensures
            final(self).device() == old(self).device(),
            final(self).wf(),
            final(self).layout() == old(self).layout(),
            final(self).book() == old(self).book(),
            r matches Some(d) ==> d@.num() == t@.num() && d@.refs() == t@.refs() && may_tell(
                final(self).calls(),
                final(self).story(),
                final(self).story().entries.len() - 1,
            ),
    {
        let ghost written = self.story;
        let ghost n = self.story.book().story().entries.len() - 1;
        let done = match self.story.ask().driver.wait(event, limit) {
            Ok(Waited::Done) => true,
            _ => false,
        };
        proof {
            if self.story.calls() != written.calls() {
                self.story.driver_called(written, self.story.calls().last());
            }
            if done {
                lemma_last_over(
                    written.calls(),
                    self.story.calls(),
                    self.story.book().story(),
                    D::call_of(event),
                );
            }
        }
        if done {
            Some(self.story.tell_end(t, Ghost(n)))
        } else {
            None
        }
    }

    /// **Two steps in flight**: asks for the ends of the last two launches, the earlier one first,
    /// and tells of the later one, whose ticket is `t`.
    pub fn both_over(
        &mut self,
        first: &D::Event,
        second: &D::Event,
        t: Tracked<&Submitted>,
        limit: Duration,
    ) -> (r: Option<Tracked<Done>>)
        requires
            old(self).wf(),
            D::made_by(first) == old(self).device() && D::made_by(second) == old(self).device(),
            old(self).story().entries.len() > 1,
            old(self).story().entries[old(self).story().entries.len()
                - 2].note matches EntryNote::Launch(l) && l.call == D::call_of(first),
            old(self).story().entries.last().note matches EntryNote::Launch(l) && l.call
                == D::call_of(second),
            old(self).book().is_of(*t@, old(self).story().entries.len() - 1),
            forall|k: int|
                0 <= k < old(self).story().entries.len() - 2 ==> entry_over(
                    old(self).calls(),
                    #[trigger] old(self).story().entries[k].note,
                ),
        ensures
            final(self).device() == old(self).device(),
            r matches Some(d) ==> final(self).wf() && final(self).book() == old(self).book()
                && d@.num() == t@.num() && d@.refs() == t@.refs(),
    {
        let ghost written = self.story;
        let ghost s = self.story.book().story();
        let ghost n = s.entries.len() - 1;
        match self.story.ask().driver.wait(first, limit) {
            Ok(Waited::Done) => {},
            _ => return None,
        }
        let ghost between = self.story;
        proof {
            self.story.driver_called(written, self.story.calls().last());
            let end = seq![self.story.calls().last()];
            assert(self.story.calls() =~= written.calls() + end);
            assert forall|k: int| 0 <= k < n implies entry_over(
                self.story.calls(),
                #[trigger] s.entries[k].note,
            ) by {
                if k < n - 1 {
                    lemma_over_stays(written.calls(), end, s.entries[k].note);
                } else {
                    lemma_end_seen(written.calls(), self.story.calls(), D::call_of(first));
                    reveal(entry_over);
                }
            }
        }
        match self.story.ask().driver.wait(second, limit) {
            Ok(Waited::Done) => {},
            _ => return None,
        }
        proof {
            self.story.driver_called(between, self.story.calls().last());
            lemma_last_over(between.calls(), self.story.calls(), s, D::call_of(second));
        }
        Some(self.story.tell_end(t, Ghost(n)))
    }

    /// **Reads the first range back** into the host's range `to`, and gives its bytes.
    pub fn read_back(
        &mut self,
        at: Ghost<EventRef>,
        sent: Ghost<Sent>,
        to: Ghost<MemRange>,
        limit: Duration,
    ) -> (r: Option<SmallRead>)
        requires
            old(self).wf(),
            old(self).layout().is_read(old(self).layout().from, sent@, to@),
        ensures
            final(self).device() == old(self).device(),
            final(self).layout() == old(self).layout(),
            r matches Some(x) ==> final(self).wf() && slot_holds(
                final(self).story(),
                old(self).story().entries.len() as int,
                x.bytes@,
            ) && entry_over(final(self).calls(), final(self).story().entries.last().note),
    {
        let ghost s = self.story.book().story();
        proof {
            reveal(Layout::wf);
        }
        let on = Ghost(
            ReadBackAt { layout: self.layout@, at: self.layout@.from, sent: sent@, to: to@ },
        );
        let r = bring_back(&mut self.story, &self.now, on, at, limit);
        proof {
            if r is Some {
                let l = self.layout@;
                lemma_kept(
                    s,
                    self.story.book().story().entries.last(),
                    l.dev,
                    Laid { at: l.from, bytes: self.now.holds().bytes },
                );
            }
        }
        r
    }

    /// **One step**: launches the program (occurrence `at.0`), waits for its end, and reads the
    /// result back into the host's range `to` (`at.1`). It gives the bytes, and tells of the end of
    /// the read-back.
    pub fn step(
        &mut self,
        at: Ghost<(EventRef, EventRef)>,
        sent: Ghost<Sent>,
        read: Ghost<Sent>,
        to: Ghost<MemRange>,
        limit: Duration,
    ) -> (r: Option<(Vec<u8>, Tracked<Done>)>)
        requires
            old(self).wf(),
            old(self).layout().is_launch(sent@),
            old(self).layout().is_read(old(self).layout().into, read@, to@),
            forall|k: int|
                0 <= k < old(self).story().entries.len() ==> entry_over(
                    old(self).calls(),
                    #[trigger] old(self).story().entries[k].note,
                ),
        ensures
            final(self).device() == old(self).device(),
            final(self).layout() == old(self).layout(),
            r matches Some(x) ==> final(self).wf() && slot_holds(
                final(self).story(),
                final(self).story().entries.len() - 1,
                x.0@,
            ) && may_tell(
                final(self).calls(),
                final(self).story(),
                final(self).story().entries.len() - 1,
            ),
    {
        let ghost (calls, before) = (self.story.calls(), self.story.book().story());
        proof {
            reveal(Layout::wf);
        }
        let Some(run) = self.launch(Ghost(at@.0), sent) else {
            return None;
        };
        proof {
            let ran = self.story.calls().last();
            assert(self.story.calls() =~= calls + seq![ran]);
            assert forall|k: int| 0 <= k < before.entries.len() implies entry_over(
                self.story.calls(),
                #[trigger] self.story.book().story().entries[k].note,
            ) by {
                assert(self.story.book().story().entries[k] == before.entries[k]);
                lemma_over_stays(calls, seq![ran], before.entries[k].note);
            }
        }
        if self.over(&run.event, Tracked(run.ticket.borrow()), limit).is_none() {
            return None;
        }
        let ghost (calls, s) = (self.story.calls(), self.story.book().story());
        let on = Ghost(
            ReadBackAt { layout: self.layout@, at: self.layout@.into, sent: read@, to: to@ },
        );
        let Some(x) = bring_back(&mut self.story, &run.made, on, Ghost(at@.1), limit) else {
            return None;
        };
        proof {
            let l = self.layout@;
            let last = self.story.book().story().entries.last();
            lemma_kept(s, last, l.dev, Laid { at: l.from, bytes: self.now.holds().bytes });
            lemma_tell_next(calls, self.story.calls(), s, last);
        }
        let d = self.story.tell_end(Tracked(x.ticket.borrow()), Ghost(s.entries.len() as int));
        Some((x.bytes, d))
    }

    /// **Waits until nothing runs any more**: `open` is the one piece of work whose end nobody saw.
    /// `true`: the device is at rest, and the log is retired.
    pub fn drain(&mut self, open: Option<&D::Event>, limit: Duration) -> (r: bool)
        requires
            old(self).wf(),
            open matches Some(e) ==> D::made_by(e) == old(self).device(),
            forall|k: int|
                0 <= k < old(self).calls().len() ==> !(#[trigger] old(
                    self,
                ).calls()[k] is MayHaveRun) && (runs(old(self).calls()[k]) ==> call_ended(
                    old(self).calls(),
                    k,
                ) || (open matches Some(e) && D::call_of(e) == k)),
        ensures
            final(self).device() == old(self).device(),
            final(self).wf(),
            final(self).layout() == old(self).layout(),
            final(self).story() == old(self).story(),
            r ==> at_rest(final(self).calls()) && final(self).book().retired()
                == final(self).book().log().entries().len(),
    {
        let ghost written = self.story;
        let done = match open {
            None => true,
            Some(event) => match self.story.ask().driver.wait(event, limit) {
                Ok(Waited::Done) => true,
                _ => false,
            },
        };
        proof {
            let calls = written.calls();
            if self.story.calls() != calls {
                self.story.driver_called(written, self.story.calls().last());
            }
            if done {
                let call = match open {
                    Some(e) => Some(D::call_of(e)),
                    None => None,
                };
                assert forall|k: int| 0 <= k < calls.len() implies !(
                #[trigger] calls[k] is MayHaveRun) && (runs(calls[k]) ==> call_ended(calls, k)
                    || call == Some(k)) by {
                    assert(old(self).calls()[k] == calls[k]);
                }
                lemma_rests(calls, self.story.calls(), call);
            }
        }
        if done {
            self.story.retire_all();
        }
        done
    }
}

/// The book is of the device of `l`, whose one program is that of `l`.
pub open spec fn of_layout<D: ProgramDriver>(book: LogBook<AskedDriver<D>>, l: Layout) -> bool {
    book.table() == seq![l.program] && book.dev() == l.dev
}

/// The story `s1` is `s0` with the launch `l`, which received `sent`, behind it.
pub open spec fn writes_down(s0: Story, s1: Story, sent: Sent, l: LaunchNote) -> bool {
    s1.entries == s0.entries.push(StoryEntry { sent, note: EntryNote::Launch(l) })
}

/// A read-back: of which range, into which, and what it receives.
pub ghost struct ReadBackAt {
    /// The device's ranges and program.
    pub layout: Layout,
    /// The range that is read.
    pub at: MemRange,
    /// What the call receives.
    pub sent: Sent,
    /// The host's range.
    pub to: MemRange,
}

/// **Reads `what` back**, the array that holds the memory's bytes at `on.at`: begins the read,
/// writes it down, and waits for its bytes.
fn bring_back<D: ProgramDriver>(
    story: &mut DeviceStory<AskedDriver<D>>,
    what: &D::Array,
    on: Ghost<ReadBackAt>,
    at: Ghost<EventRef>,
    limit: Duration,
) -> (r: Option<SmallRead>)
    requires
        old(story).keeps() && of_layout(old(story).book(), on@.layout),
        on@.layout.is_read(on@.at, on@.sent, on@.to),
        on@.at.device == on@.layout.dev,
        what.holds().bytes.len() == on@.at.len,
        mem_has(old(story).book().memory(), Laid { at: on@.at, bytes: what.holds().bytes }),
    ensures
        final(story).driver().driver.chip_count() == old(story).driver().driver.chip_count(),
        final(story).driver().driver.device() == old(story).driver().driver.device(),
        r matches Some(x) ==> {
            let (s, s2) = (old(story).story(), final(story).story());
            let e = s2.entries.last();
            &&& final(story).keeps() && final(story).book().goes_on(old(story).book())
            &&& s2 == (Story { entries: s.entries.push(e), ..s })
            &&& e.note matches EntryNote::ReadBack { to, .. } && to == (Laid {
                at: on@.to,
                bytes: x.bytes@,
            })
            &&& final(story).book().is_of(x.ticket@, s.entries.len() as int)
            &&& entry_over(final(story).calls(), e.note)
            &&& old(story).calls().is_prefix_of(final(story).calls())
        },
{
    let ghost before = *story;
    let ghost n = story.calls().len() as int;
    let (reading, event) = match story.ask().driver.read(what) {
        Ok(x) => x,
        Err(_) => return None,
    };
    let ghost laid = Laid { at: on@.to, bytes: what.holds().bytes };
    let ghost e = StoryEntry {
        sent: on@.sent,
        note: EntryNote::ReadBack { from: on@.at, to: laid, calls: reads_from(story.calls(), n) },
    };
    proof {
        reveal(reads_on);
        story.driver_reads(before, n);
        lemma_one_read(story.calls(), n);
        assert(laid.bytes =~= what.holds().bytes.subrange(0, laid.bytes.len() as int));
        lemma_one_stretch(story.calls(), n, laid.bytes, 0);
        lemma_holds(story.book().memory(), Laid { at: on@.at, bytes: laid.bytes });
        reveal(entry_right);
    }
    let ticket = story.note_read(Ghost(n), at, 0, Ghost(e), no_waits());
    let ghost written = *story;
    match story.ask().driver.wait(&event, limit) {
        Ok(Waited::Done) => {},
        _ => return None,
    }
    proof {
        story.driver_called(written, story.calls().last());
        lemma_end_seen(written.calls(), story.calls(), n);
        reveal(entry_over);
    }
    let bytes = match story.ask().driver.bytes(reading) {
        Ok(bytes) => bytes,
        Err(_) => return None,
    };
    Some(SmallRead { bytes, ticket })
}

/// The driver told of the end of `call`, and what it told before still stands.
proof fn lemma_end_seen(before: Seq<CallMade>, after: Seq<CallMade>, call: int)
    requires
        after == before.push(CallMade::Ended { call }),
    ensures
        call_ended(after, call),
        forall|c: int| #[trigger] call_ended(before, c) ==> call_ended(after, c),
{
    let end = seq![CallMade::Ended { call }];
    assert(after =~= before + end);
    lemma_calls_grew(before, end);
    reveal(call_ended);
    assert(after[before.len() as int] == CallMade::Ended { call });
}

/// An end that was seen stays seen.
proof fn lemma_over_stays(calls: Seq<CallMade>, more: Seq<CallMade>, n: EntryNote)
    requires
        entry_over(calls, n),
    ensures
        entry_over(calls + more, n),
{
    reveal(entry_over);
    lemma_calls_grew(calls, more);
}

/// If the end of the last entry may be told and the next one is over, its end may be told too.
proof fn lemma_tell_next(before: Seq<CallMade>, after: Seq<CallMade>, s: Story, e: StoryEntry)
    requires
        may_tell(before, s, s.entries.len() - 1),
        before.is_prefix_of(after),
        entry_over(after, e.note),
    ensures
        may_tell(after, Story { entries: s.entries.push(e), ..s }, s.entries.len() as int),
{
    reveal(may_tell);
    let more = after.skip(before.len() as int);
    assert(after =~= before + more);
    let s2 = Story { entries: s.entries.push(e), ..s };
    assert forall|k: int| 0 <= k <= s.entries.len() implies entry_over(
        after,
        #[trigger] s2.entries[k].note,
    ) by {
        if k < s.entries.len() {
            assert(s2.entries[k] == s.entries[k]);
            lemma_over_stays(before, more, s.entries[k].note);
        }
    }
}

/// What an entry laid last is what the memory has there.
proof fn lemma_laid_last(s: Story, e: StoryEntry, a: Laid)
    requires
        lays(e.note) == seq![a],
    ensures
        ({
            let s2 = Story { entries: s.entries.push(e), ..s };
            mem_has(mem_of(laid_at(s2, s2.entries.len() as int)), a)
        }),
{
    let n = s.entries.len() as int;
    let s2 = Story { entries: s.entries.push(e), ..s };
    lemma_laid_at_push(s, e, n);
    assert(laid_at(s2, n + 1) == laid_at(s, n) + lays(e.note));
    assert(laid_at(s, n) + lays(e.note) =~= laid_at(s, n).push(a));
    lemma_lay(laid_at(s, n), a);
    reveal(mem_has);
}

/// The lists of one chip are the two values, dealt.
proof fn lemma_one_chip(
    l: Layout,
    had: ChipBytes,
    takes: Seq<ChipLists>,
    gives: Seq<ChipLists>,
    took: Laid,
    made: Laid,
)
    requires
        l.wf(),
        had.chip == 0 && had.kind == l.program.takes[0].kind && had.bytes == took.bytes,
        takes.len() == 1 && takes[0].arrays =~= seq![had],
        of_kinds(gives, 1, seq![l.program.gives[0].kind]),
        made.bytes == gives[0].arrays[0].bytes,
    ensures
        dealt(l.program.takes, 1, seq![took], takes),
        dealt(l.program.gives, 1, seq![made], gives),
        made.bytes.len() == l.into.len,
        gives.len() == 1 && gives[0].arrays.len() == 1,
{
    reveal(Layout::wf);
    reveal(dealt);
    reveal(of_kinds);
    reveal_with_fuel(place_on, 2);
    let _ = gives[0].arrays[0];
    assert(l.program.takes[0].chips.contains(0));
    assert(l.program.gives[0].chips.contains(0));
}

/// What lay on a range lies there still after an entry that laid nothing over it.
proof fn lemma_kept(s: Story, e: StoryEntry, dev: DeviceId, a: Laid)
    requires
        mem_has(mem_of(laid_at(s, s.entries.len() as int)), a),
        lays(e.note).len() == 1,
        lays(e.note)[0].at.addrs().disjoint(a.at.addrs()),
    ensures
        ({
            let s2 = Story { entries: s.entries.push(e), ..s };
            mem_has(mem_of(laid_at(s2, s2.entries.len() as int)), a)
        }),
{
    let n = s.entries.len() as int;
    let s2 = Story { entries: s.entries.push(e), ..s };
    let new = lays(e.note)[0];
    let laid = laid_at(s, n);
    lemma_laid_at_push(s, e, n);
    assert(laid_at(s2, n + 1) == laid + lays(e.note));
    assert(laid + lays(e.note) =~= laid.push(new));
    lemma_lay(laid, new);
    reveal(mem_has);
    assert forall|x: Addr| #[trigger] covers(a, x) implies mem_of(
        laid.push(new),
    ).bytes.contains_key(x) && mem_of(laid.push(new)).bytes[x] == byte_at(a, x) by {
        assert(new.at.addrs().complement().contains(x));
    }
}

/// The bytes of a value that the memory has, as the core says it.
proof fn lemma_holds(m: Mem, a: Laid)
    requires
        mem_has(m, a),
        laid_whole(a),
    ensures
        holds_at(m, a.at, a.bytes),
{
    reveal(mem_has);
    reveal(holds_at);
    let r = a.at;
    assert forall|i: int| 0 <= i < a.bytes.len() implies {
        &&& #[trigger] m.bytes.contains_key(Addr { device: r.device(), offset: r.base() + i })
        &&& m.bytes[Addr { device: r.device(), offset: r.base() + i }] == a.bytes[i]
    } by {
        let x = Addr { device: r.device(), offset: r.base() + i };
        assert(r.addrs().contains(x));
        assert(covers(a, x));
        assert(byte_at(a, x) == a.bytes[i]);
    }
    assert(a.bytes.len() == r.len);
}

/// The last entry's launch has ended, and all before it had.
proof fn lemma_last_over(before: Seq<CallMade>, after: Seq<CallMade>, s: Story, call: int)
    requires
        s.entries.len() > 0,
        s.entries.last().note matches EntryNote::Launch(l) && l.call == call,
        after == before.push(CallMade::Ended { call }),
        forall|k: int|
            0 <= k < s.entries.len() - 1 ==> entry_over(before, #[trigger] s.entries[k].note),
    ensures
        may_tell(after, s, s.entries.len() - 1),
{
    lemma_end_seen(before, after, call);
    reveal(entry_over);
    reveal(may_tell);
}

/// With the end of the one piece of work that was open, all has ended.
proof fn lemma_rests(before: Seq<CallMade>, after: Seq<CallMade>, open: Option<int>)
    requires
        forall|k: int|
            0 <= k < before.len() ==> !(#[trigger] before[k] is MayHaveRun) && (runs(before[k])
                ==> call_ended(before, k) || open == Some(k)),
        match open {
            None => after == before,
            Some(call) => after == before.push(CallMade::Ended { call }),
        },
    ensures
        at_rest(after),
{
    reveal(at_rest);
    let more = after.skip(before.len() as int);
    assert(after =~= before + more);
    lemma_calls_grew(before, more);
    if let Some(call) = open {
        assert(call_ended(after, call)) by {
            reveal(call_ended);
            assert(after[before.len() as int] == CallMade::Ended { call });
        }
    }
    assert forall|k: int| 0 <= k < after.len() implies !(#[trigger] after[k] is MayHaveRun) && (
    runs(after[k]) ==> call_ended(after, k)) by {
        if k < before.len() {
            assert(after[k] == before[k]);
        }
    }
}

} // verus!
