//! **Handing a launch or a copy over.** A refusal is `NotEnqueued` only where every byte is as it
//! was. Any other fault ends the handle, and what the device may have taken is written down.
#[cfg(verus_keep_ghost)]
use super::asks::{joins_of, work_says};
#[cfg(verus_keep_ghost)]
use super::handed::*;
#[cfg(verus_keep_ghost)]
use super::life::COPY_DIGEST;
#[cfg(verus_keep_ghost)]
use super::line::*;
#[cfg(verus_keep_ghost)]
use super::memory::{
    is_launch, launch_of, launched, read_brings, read_right, LaunchOf, MemoryAt, RangeContents,
};
use super::memory::ReadPlan;
#[cfg(verus_keep_ghost)]
use super::memory::Reading;
#[cfg(verus_keep_ghost)]
use super::programs::Call;
#[cfg(verus_keep_ghost)]
use super::slots::{filled_up, SlotOf};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::is_whole;
use super::words;
use super::words::{fault, told_after, LastWords, CallStopped};
use super::{CompiledDevice, CompiledLaunch, CompiledSlot, CompiledTicket, Work};
#[cfg(verus_keep_ghost)]
use crate::own::line::lemma_quiet_none;
#[cfg(verus_keep_ghost)]
use crate::own::view::{quiet, went_on, went_on_but_values, OwnerView};
#[cfg(verus_keep_ghost)]
use crate::own::{did, read_began, DeviceOwner, DeviceValue};
use crate::own::{StepTicket, WatchThread};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::{launch_right, CallMade, EntryNote, LaunchAt, LaunchNote};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::staged_by;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::device_story::{file_does, lemma_staged, LogBook};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::grows::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::*;
use coral_runtime_plugin::plugin::backend::{DevRange, Fault, FaultKind, PackIn, Waits};
use coral_runtime_plugin::plugin::held::held_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{done_sets, ticket_sets, tokens, waits_in};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::joined::parts_right;
use coral_runtime_plugin::plugin::joined::{parts_refusal, JoinedCommunicators};
use coral_runtime_plugin::plugin::resolve::resolve;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::resolve::{sent_of, sents};
use coral_runtime_submission::tokens::Held;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{
    held_in, held_known, held_waits, lemma_number_after, num_after, recorded, Submitted,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::run::{EventRef, Submission};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{Sent, SessionId};
use vstd::prelude::*;

verus! {

fn refused(why: &'static str) -> (r: Fault)
    ensures
        r.kind is NotEnqueued,
{
    fault(FaultKind::NotEnqueued, why)
}

/// The op that a call hands over, by the number that its entry will get: in the words of the
/// traits.
pub(super) open spec fn op_handed<D: ProgramDriver>(
    at: EventRef,
    stream: u32,
    sent: Seq<Sent>,
    staged: Option<Mem>,
    waits: Waits<'_, CompiledDevice<D>>,
) -> spec_fn(nat) -> Submission {
    |n: nat|
        Submission::Op {
            at,
            num: n,
            stream: stream as nat,
            sent,
            staged,
            waits: waits_of(waits.sid@, ticket_sets(waits.device@), done_sets(waits.host@)),
            known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
        }
}

impl CompiledLaunch {
    /// The session, the device and the number of the handle that packed it.
    pub(super) closed spec fn is_on(&self) -> (SessionId, DeviceId, nat) {
        (self.on@.0, self.on@.1, self.handle as nat)
    }

    /// **Its call is what the launch receives**: the program's text and the address of each
    /// argument. An event without a launch here receives nothing.
    #[verifier::type_invariant]
    pub(super) open(super) spec fn says(&self) -> bool {
        match self.call {
            Some(c) => self.sent@.len() == 1 && c.is_of(self.sent@[0], self.on@.1),
            None => self.sent@.len() == 0,
        }
    }
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// The launch of one event. A session packs every event of a plan, also one that runs elsewhere
    /// and has no launch here.
    pub(super) fn packed(&mut self, x: &PackIn<'_>) -> (r: Result<CompiledLaunch, Fault>)
        requires
            old(self).handle_wf(),
        ensures
            *final(self) == *old(self),
            r matches Err(f) ==> f.kind is NotEnqueued,
            r matches Ok(p) ==> p.is_on() == (
                old(self).hv().sid,
                old(self).hv().device,
                old(self).hv().number,
            ) && forall|m: Mem| #[trigger]
                packs(
                    pack_denotation(*x).0,
                    old(self).hv().device,
                    pack_denotation(*x).1,
                    m,
                    p.sent@,
                ),
            r is Ok ==> parts_right(
                pack_denotation(*x).0,
                old(self).hv().device,
                old(self).hv().joins,
            ),
    {
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
        }
        let none = JoinedCommunicators::none();
        if parts_refusal(x.launches, self.row, &none).is_some() {
            return Err(refused(words::NO_GROUP));
        }
        let resolved = match resolve(x, self.row, &none) {
            Ok(resolved) => resolved,
            Err(why) => return Err(why.fault()),
        };
        if resolved.len() > 1 {
            return Err(refused(words::ONE_LAUNCH));
        }
        let call = if resolved.is_empty() {
            None
        } else {
            match self.programs.call(&resolved[0], self.row) {
                Ok(call) => Some(call),
                Err(why) => return Err(refused(why)),
            }
        };
        let ghost sent = sents(resolved@);
        let ghost on = (self.hv().sid, self.hv().device);
        Ok(CompiledLaunch { handle: self.handle, call, sent: Ghost(sent), on: Ghost(on) })
    }

    /// **Hands a launch over**, as the trait's `launch` promises it.
    pub(super) fn launched(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &CompiledLaunch,
        waits: &Waits<'_, Self>,
        record: bool,
    ) -> (r: Result<Option<CompiledTicket>, Fault>)
        requires
            old(self).handle_wf(),
            old(self).hv().usable,
            waits.sid@ == old(self).hv().sid,
            waits_in(waits.device@, waits.host@, waits.sid@),
            op.is_on() == (old(self).hv().sid, old(self).hv().device, old(self).hv().number),
        ensures
            final(self).handle_wf(),
            pushed(
                old(self).hv(),
                final(self).hv(),
                op_handed(at@, stream, op.sent@, None, *waits),
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                record,
                match r {
                    Ok(Some(t)) => Ok(Some(tokens(&t))),
                    Ok(None) => Ok(None),
                    Err(f) => Err(f.kind),
                },
            ),
            r matches Ok(Some(t)) ==> t.on() == (
                old(self).hv().sid,
                old(self).hv().device,
                old(self).hv().number,
            ),
    {
        let ghost was = *self;
        let held = held_of(waits.device, &waits.host, waits.sid);
        let ghost ops = op_handed(at@, stream, op.sent@, None, *waits);
        let step = match self.send(op) {
            Ok(step) => step,
            Err(why) => {
                return Err(self.not_taken(why, Ghost(was), Ghost(ops), &held, Ghost(record)));
            },
        };
        let ghost sent_on = *self;
        let ghost mut l: LaunchNote = arbitrary();
        proof {
            l = self.lemma_launch_entry(was, *op, step);
        }
        let ghost e = StoryEntry { sent: op.sent@[0], note: EntryNote::Launch(l) };
        let token = self.story.note_launch(at, stream, Ghost(e), held, record);
        proof {
            assert(op.sent@ =~= seq![e.sent]);
            self.lemma_laid_memory(was, sent_on, at@, stream, e, held, token@);
            self.lemma_handed(was, at@, stream, e, held, token@);
            self.lemma_view_handed(was, at@, stream, e, held, token@);
            self.lemma_pushed(was, at@, stream, e, held, *waits, token@);
        }
        if !record {
            return Ok(None);
        }
        let token = Tracked(token.get().tracked_unwrap());
        let work = Work::Call(step);
        let ghost note = TicketNote {
            n: was.story.story().entries.len() as int,
            submitted: token@,
            numbers: seq![step.at()],
            joins: None,
            bytes: Seq::empty(),
            slot: None,
        };
        proof {
            self.lemma_new_number(was, at@, stream, e, held, token@);
            self.lemma_token_on(was, at@, stream, e, held, token@);
            self.lemma_now(work, note);
        }
        let ghost noted = *self;
        let t = self.ticket(work, None, token, Ghost(note));
        proof {
            self.lemma_ticketed(noted, note);
        }
        Ok(Some(t))
    }

    /// **Hands an upload over**, as the trait's `upload` promises it.
    pub(super) fn uploaded(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: CompiledSlot,
        dst: &DevRange,
        waits: &Waits<'_, Self>,
    ) -> (r: Result<CompiledTicket, (Fault, Option<CompiledSlot>)>)
        requires
            old(self).handle_wf(),
            old(self).hv().usable,
            waits.sid@ == old(self).hv().sid,
            waits_in(waits.device@, waits.host@, waits.sid@),
            slot.is().device == old(self).hv().device,
            slot.is().range.len() == dst.len(),
            old(self).hv().hosts.contains(slot.is().range.device()),
            dst.device() == old(self).hv().device,
        ensures
            final(self).handle_wf(),
            pushed(
                old(self).hv(),
                final(self).hv(),
                op_handed(
                    at@,
                    stream,
                    seq![copy_sent(COPY_DIGEST@, seq![(slot.is().range, *dst)])],
                    Some(staged_mem(*dst, slot.is().bytes)),
                    *waits,
                ),
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                true,
                match r {
                    Ok(t) => Ok(Some(tokens(&t))),
                    Err(f) => Err(f.0.kind),
                },
            ),
            r matches Err(f) ==> (f.1 is Some <==> f.0.kind is NotEnqueued) && (f.1 matches Some(s)
                ==> s.is() == slot.is()),
            r is Ok ==> slot.handle == old(self).handle,
            r matches Ok(t) ==> t.on() == (
                old(self).hv().sid,
                old(self).hv().device,
                old(self).hv().number,
            ),
            r matches Ok(t) ==> (t.comes_back() matches Some(v) && behind_copy(slot.is(), v)),
    {
        let ghost was = *self;
        let mut slot = slot;
        let ghost given = slot.is();
        let held = held_of(waits.device, &waits.host, waits.sid);
        let ghost sent = copy_sent(COPY_DIGEST@, seq![(given.range, *dst)]);
        let ghost to = Laid { at: dst@, bytes: given.bytes };
        let ghost e = StoryEntry { sent, note: EntryNote::Upload { to } };
        let ghost op = op_handed(
            at@,
            stream,
            seq![sent],
            Some(staged_mem(*dst, given.bytes)),
            *waits,
        );
        let ghost known = known_of(ticket_sets(waits.device@), done_sets(waits.host@));
        let work = match self.send_upload(&mut slot, dst) {
            Ok(work) => work,
            Err(why) => return Err(self.copy_refused(why, slot, Ghost(was), Ghost(op), &held)),
        };
        proof {
            self.lemma_upload_entry(was, given, *dst, sent);
        }
        let ghost sent_on = *self;
        let token = self.story.note_upload(at, stream, Ghost(e), held);
        let ghost note = TicketNote {
            n: was.story.story().entries.len() as int,
            submitted: token@,
            numbers: seq![work->Call_0.at()],
            joins: None,
            bytes: Seq::empty(),
            slot: Some(slot.is()),
        };
        proof {
            assert(was.memory.told().laid + lays(e.note) =~= was.memory.told().laid.push(to));
            self.lemma_laid_memory(was, sent_on, at@, stream, e, held, Some(token@));
            self.lemma_handed(was, at@, stream, e, held, Some(token@));
            self.lemma_view_handed(was, at@, stream, e, held, Some(token@));
            lemma_staged_mem(*dst, given.bytes, sent);
            self.lemma_pushed(was, at@, stream, e, held, *waits, Some(token@));
            self.lemma_new_number(was, at@, stream, e, held, token@);
            self.lemma_token_on(was, at@, stream, e, held, token@);
            self.lemma_now(work, note);
        }
        let ghost noted = *self;
        let t = self.ticket(work, Some(slot), token, Ghost(note));
        proof {
            self.lemma_ticketed(noted, note);
        }
        Ok(t)
    }

    /// **Begins a readback**, as the trait's `read_into` promises it.
    pub(super) fn read_begun(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: CompiledSlot,
        waits: &Waits<'_, Self>,
    ) -> (r: Result<CompiledTicket, (Fault, Option<CompiledSlot>)>)
        requires
            old(self).handle_wf(),
            old(self).hv().usable,
            waits.sid@ == old(self).hv().sid,
            waits_in(waits.device@, waits.host@, waits.sid@),
            slot.is().device == old(self).hv().device,
            slot.is().range.len() == src.len(),
            old(self).hv().hosts.contains(slot.is().range.device()),
            src.device() == old(self).hv().device,
            !slot.is().one_copy,
        ensures
            final(self).handle_wf(),
            pushed(
                old(self).hv(),
                final(self).hv(),
                op_handed(
                    at@,
                    stream,
                    seq![copy_sent(COPY_DIGEST@, seq![(*src, slot.is().range)])],
                    None,
                    *waits,
                ),
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                true,
                match r {
                    Ok(t) => Ok(Some(tokens(&t))),
                    Err(f) => Err(f.0.kind),
                },
            ),
            r matches Err(f) ==> (f.1 is Some <==> f.0.kind is NotEnqueued) && (f.1 matches Some(s)
                ==> s.is() == slot.is()),
            r is Ok ==> slot.handle == old(self).handle,
            r matches Ok(t) ==> t.on() == (
                old(self).hv().sid,
                old(self).hv().device,
                old(self).hv().number,
            ),
            r matches Ok(t) ==> (t.comes_back() matches Some(v) && v.device == slot.is().device
                && v.range == slot.is().range && v.holds == Some(at@) && v.on == slot.is().on
                && v.one_copy == slot.is().one_copy),
    {
        let ghost was = *self;
        let mut slot = slot;
        let ghost given = slot.is();
        let held = held_of(waits.device, &waits.host, waits.sid);
        let ghost sent = copy_sent(COPY_DIGEST@, seq![(*src, given.range)]);
        let ghost op = op_handed(at@, stream, seq![sent], None, *waits);
        let work = match self.send_read(src, &mut slot) {
            Ok(work) => work,
            Err(why) => return Err(self.copy_refused(why, slot, Ghost(was), Ghost(op), &held)),
        };
        let ghost calls = was.story.calls().len() as int;
        let ghost by = reads_from(self.story.calls(), calls);
        let ghost bytes = brought_bytes(work, slot, self.story.calls());
        let ghost to = Laid { at: given.range@, bytes };
        let ghost e = StoryEntry { sent, note: EntryNote::ReadBack { from: src@, to, calls: by } };
        proof {
            self.lemma_read_entry(was, work, slot, *src, given, sent);
        }
        let ghost sent_on = *self;
        let token = self.story.note_read(Ghost(calls), at, stream, Ghost(e), held);
        let ghost n = was.story.story().entries.len() as int;
        slot.of = Ghost(SlotOf { holds: Some(at@), entry: Some(n), ..slot.of@ });
        let ghost note = TicketNote {
            n,
            submitted: token@,
            numbers: if work is Call {
                seq![work->Call_0.at()]
            } else {
                seq![work->Read_0.read.at()]
            },
            joins: if work is Call {
                None
            } else {
                Some(joins_of(work->Read_0.asked))
            },
            bytes,
            slot: Some(slot.is()),
        };
        proof {
            self.lemma_read_memory(was, sent_on, at@, stream, e, held, token@);
            self.lemma_handed(was, at@, stream, e, held, Some(token@));
            self.lemma_view_handed(was, at@, stream, e, held, Some(token@));
            self.lemma_pushed(was, at@, stream, e, held, *waits, Some(token@));
            self.lemma_new_number(was, at@, stream, e, held, token@);
            self.lemma_token_on(was, at@, stream, e, held, token@);
            self.lemma_read_now(was, work, *src, note);
        }
        let ghost noted = *self;
        let t = self.ticket(work, Some(slot), token, Ghost(note));
        proof {
            self.lemma_ticketed(noted, note);
        }
        Ok(t)
    }
}

/// The launch that `op` is, over the memory of the story.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
spec fn launch_for<D: ProgramDriver>(was: CompiledDevice<D>, op: CompiledLaunch) -> LaunchOf {
    let program = op.call->0.program as int;
    let book = was.story.book();
    LaunchOf {
        program,
        data: book.table()[program],
        on: LaunchAt { dev: book.dev(), m: book.memory(), sent: op.sent@[0] },
    }
}

/// The ranges and the owner of a handle at one moment.
spec fn memory_at<D: ProgramDriver>(d: CompiledDevice<D>) -> MemoryAt {
    MemoryAt { told: d.memory.told(), owner: d.story.driver().view() }
}

/// **The device took the launch `op`**, a call of a program of the table, and its number is `step`.
#[verifier::opaque]
spec fn launch_taken<D: ProgramDriver>(
    was: CompiledDevice<D>,
    now: CompiledDevice<D>,
    op: CompiledLaunch,
    step: StepTicket,
) -> bool {
    let of = launch_for(was, op);
    &&& op.call is Some && op.sent@.len() == 1
    &&& 0 <= of.program < was.story.book().table().len()
    &&& of.on.sent.code == of.data.text && of.data.in_place.len() == of.data.gives.len()
    &&& launched(of, memory_at(was), memory_at(now), step.at(), did::<D>())
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// Sends the program of a launch.
    fn send(&mut self, op: &CompiledLaunch) -> (r: Result<StepTicket, CallStopped>)
        requires
            old(self).handle_wf(),
            op.is_on() == (old(self).hv().sid, old(self).hv().device, old(self).hv().number),
        ensures
            r is Ok ==> old(self).ended is None,
            r matches Err(why) && why.lost_it() ==> asked_for(*old(self), *final(self)) && old(
                self,
            ).ended is None,
            r matches Err(why) && !why.lost_it() ==> final(self).handle_wf() && final(self).hv()
                == old(self).hv(),
            r matches Ok(step) ==> {
                &&& asked_for(*old(self), *final(self)) && lives_on(*old(self), *final(self))
                &&& launch_taken(*old(self), *final(self), *op, step)
            },
    {
        let ghost was = *self;
        proof {
            use_type_invariant(op);
        }
        if let Err(why) = self.takes_from(op.handle) {
            return Err(why);
        }
        let Some(call) = &op.call else {
            return Err(CallStopped::Refused(words::NOTHING_TO_LAUNCH));
        };
        proof {
            self.lemma_speaks();
        }
        let program = match self.programs.of(call) {
            Ok(program) => program,
            Err(why) => return Err(why),
        };
        let ghost p = *program;
        let sent = self.memory.launch(self.story.ask(), program, call);
        proof {
            was.story.driver().lemma_calls();
            self.story.driver().lemma_calls();
            assert(asked_for(was, *self)) by {
                reveal(asked_for);
            }
            if sent is Ok {
                let step = sent->Ok_0;
                let of = launch_for(was, *op);
                assert(was.story.book().table() == was.programs.table() && same_on(
                    was.story.book().dev(),
                    was.memory.mem(),
                    was.story.book().memory(),
                )) by {
                    reveal(CompiledDevice::handle_wf);
                    reveal(CompiledDevice::speaks);
                }
                assert(launch_of(of, p, *call, was.memory.told())) by {
                    was.memory.lemma_mem();
                    reveal(launch_of);
                }
                assert(launched(of, memory_at(was), memory_at(*self), step.at(), did::<D>()));
                assert(launch_taken(was, *self, *op, step)) by {
                    reveal(launch_taken);
                    reveal(Call::is_of);
                }
                self.lemma_launch_lives(was, *op, step);
            } else if !sent->Err_0.lost_it() {
                self.lemma_refused(was);
            }
        }
        sent
    }

    /// After a launch the owner lives, and its line went on.
    proof fn lemma_launch_lives(&self, was: Self, op: CompiledLaunch, step: StepTicket)
        requires
            launch_taken(was, *self, op, step),
            self.memory.wf(self.story.driver().view(), self.story.book().dev()),
        ensures
            lives_on(was, *self),
    {
        reveal(launch_taken);
        reveal(launched);
        reveal(lives_on);
        let v = was.story.driver().view();
        let v2 = self.story.driver().view();
        assert(line_goes_on(v, v2)) by {
            reveal(line_goes_on);
            reveal(quiet);
            assert(v.calls.is_prefix_of(v2.calls.drop_last()));
            assert(v2.calls.drop_last().is_prefix_of(v2.calls));
        }
    }

    /// **The driver's last call is the launch**, on what the memory has where it points: what the
    /// story asks to write it down. `l` is what its program was given and gave, as values over
    /// their ranges.
    proof fn lemma_launch_entry(&self, was: Self, op: CompiledLaunch, step: StepTicket) -> (l:
        LaunchNote)
        requires
            was.handle_wf() && was.ended is None,
            asked_for(was, *self),
            launch_taken(was, *self, op, step),
        ensures
            self.story.book() == was.story.book(),
            self.story.calls().len() > 0 && self.story.calls().last() is RanFile,
            self.story.book().written_to(self.story.calls().drop_last()),
            op.sent@.len() == 1,
            l.call == self.story.calls().len() - 1,
            entry_right(
                self.story.book().table(),
                self.story.calls(),
                self.story.book().dev(),
                self.story.book().memory(),
                StoryEntry { sent: op.sent@[0], note: EntryNote::Launch(l) },
            ),
            self.memory.mem() == mem_of(was.memory.told().laid + l.gives),
            numbered(self.story.driver().view(), Work::Call(step)),
    {
        was.lemma_speaks();
        was.story.driver().lemma_calls();
        self.story.driver().lemma_calls();
        reveal(asked_for);
        reveal(launch_taken);
        reveal(launched);
        let of = launch_for(was, op);
        let l = choose|l: LaunchNote| #[trigger] is_launch(of, memory_at(was), memory_at(*self), l);
        self.memory.lemma_mem();
        reveal(is_launch);
        lemma_quiet_as_files(
            self.story.driver(),
            was.story.calls(),
            self.story.calls().drop_last(),
        );
        self.story.driver_ran(was.story);
        assert(entry_right(
            self.story.book().table(),
            self.story.calls(),
            self.story.book().dev(),
            self.story.book().memory(),
            StoryEntry { sent: op.sent@[0], note: EntryNote::Launch(l) },
        )) by {
            reveal(entry_right);
            reveal(launch_right);
        }
        reveal(numbered);
        l
    }
}

/// Whatever the owner answered, the handle holds what holds for ever: the book is as it was, the
/// driver's calls only grew, and the same ranges were given.
#[verifier::opaque]
spec fn asked_for<D: ProgramDriver>(was: CompiledDevice<D>, now: CompiledDevice<D>) -> bool {
    &&& now == (CompiledDevice { story: now.story, memory: now.memory, ..was })
    &&& now.story.book() == was.story.book() && now.story.driver().wf()
    &&& was.story.calls().is_prefix_of(now.story.calls())
    &&& now.memory.told().map.allocations == was.memory.told().map.allocations
    &&& now.memory.told().dev == was.memory.told().dev
}

/// The owner lives, its programs and chips are those from before, its line went on, and the ranges
/// are right for it.
#[verifier::opaque]
spec fn lives_on<D: ProgramDriver>(was: CompiledDevice<D>, now: CompiledDevice<D>) -> bool {
    let (v, v2) = (was.story.driver().view(), now.story.driver().view());
    &&& v2.live && v2.programs == v.programs && v2.chips == v.chips
    &&& line_goes_on(v, v2)
    &&& now.memory.wf(v2, now.story.book().dev())
}

/// The bytes that a readback brings: those that the host had, or the part of the array that was
/// read.
// verus-lint: allow(bytes): what a slot gets
spec fn brought_bytes(work: Work, slot: CompiledSlot, calls: Seq<CallMade>) -> Seq<u8> {
    match work {
        Work::Call(_) => slot.is().bytes,
        Work::Read(r) => calls.last()->Read_array.bytes.subrange(
            r.asked@.1,
            r.asked@.1 + r.asked@.2,
        ),
    }
}

/// What was staged, in the words of the traits.
// verus-lint: allow(bytes): what a slot holds
proof fn lemma_staged_mem(dst: DevRange, bytes: Seq<u8>, sent: Sent)
    ensures
        staged_by(EntryNote::Upload { to: Laid { at: dst@, bytes } }) == Some(
            staged_mem(dst, bytes),
        ),
{
    lemma_staged(dst@, bytes, sent);
    let m = staged_by(EntryNote::Upload { to: Laid { at: dst@, bytes } })->0;
    assert(m.bytes =~= staged_mem(dst, bytes).bytes);
}

/// **The number of the call was given just now**: it stands behind all calls of the driver. A
/// readback's names the last of them, which read enough bytes.
#[verifier::opaque]
spec fn numbered(v: OwnerView, work: Work) -> bool {
    match work {
        Work::Call(c) => v.line.contains_key(c.at()) && v.line[c.at()] == v.calls.len(),
        Work::Read(r) => {
            let n = r.read.at();
            &&& v.line.contains_key(n) && v.line[n] == v.calls.len()
            &&& v.reads.contains_key(n) && v.reads[n] == v.calls.len() - 1 && v.calls.len() > 0
            &&& v.calls.last() is Read && 0 <= r.asked@.1 && 0 <= r.asked@.2 && r.asked@.1
                + r.asked@.2 <= v.calls.last()->Read_array.bytes.len()
        },
    }
}

/// **The bytes of a readback are the memory's on its range**: those that the host had, and the
/// driver was asked for nothing; or a part of the array of the one read that it was asked for.
#[verifier::opaque]
spec fn read_so<D: ProgramDriver>(
    was: CompiledDevice<D>,
    now: CompiledDevice<D>,
    work: Work,
    slot: CompiledSlot,
    at: MemRange,
) -> bool {
    let (before, calls) = (was.story.calls(), now.story.calls());
    &&& holds_at(was.memory.mem(), at, brought_bytes(work, slot, calls))
    &&& match work {
        Work::Call(_) => calls == before,
        Work::Read(r) => {
            &&& calls.len() > 0 && calls.last() is Read && quiet(
                before,
                calls.drop_last(),
                did::<D>(),
            )
            &&& 0 <= r.asked@.1 && 0 <= r.asked@.2 && r.asked@.1 + r.asked@.2
                <= calls.last()->Read_array.bytes.len()
        },
    }
}

/// Of a list that did not grow there is no read since.
proof fn lemma_reads_none(calls: Seq<CallMade>)
    ensures
        reads_from(calls, calls.len() as int) == Seq::<int>::empty(),
{
}

/// What the owner says of its calls is what the story asks.
proof fn lemma_quiet_as_files<D: ProgramDriver>(
    owner: DeviceOwner<D>,
    before: Seq<CallMade>,
    after: Seq<CallMade>,
)
    requires
        quiet(before, after, did::<D>()),
    ensures
        quiet(before, after, file_does::<DeviceOwner<D>>()),
{
    owner.lemma_calls();
    reveal(quiet);
}

/// An owner with the same calls and the same numbers has a line that went on.
proof fn lemma_line_same(v: OwnerView, v2: OwnerView)
    requires
        v2.calls == v.calls && v2.line == v.line && v2.reads == v.reads,
        v2.programs == v.programs && v2.chips == v.chips,
    ensures
        line_goes_on(v, v2),
{
    assert(v.calls.is_prefix_of(v2.calls));
    reveal(line_goes_on);
}

/// Bytes as many as the slot has are what it holds.
// verus-lint: allow(bytes): what a slot holds
proof fn lemma_filled_whole(bytes: Seq<u8>, len: nat)
    requires
        bytes.len() == len,
        len <= usize::MAX,
    ensures
        filled_up(bytes, (len as usize) as nat) == bytes,
{
    assert(filled_up(bytes, len) =~= bytes);
}

/// A call that got a number and gave the device nothing to run.
proof fn lemma_note_lives<D: ProgramDriver>(
    was: CompiledDevice<D>,
    before: CompiledDevice<D>,
    now: CompiledDevice<D>,
    step: StepTicket,
)
    requires
        lives_on(was, before) && before.story.keeps(),
        now == (CompiledDevice { story: now.story, ..before }),
        now.story.book() == before.story.book(),
        !before.story.driver().view().line.contains_key(step.at()),
        now.story.driver().view() == (OwnerView {
            line: before.story.driver().view().line.insert(
                step.at(),
                before.story.driver().view().calls.len() as int,
            ),
            ..before.story.driver().view()
        }),
    ensures
        lives_on(was, now) && now.story.keeps(),
        numbered(now.story.driver().view(), Work::Call(step)),
        now.story.calls() == before.story.calls(),
{
    let (v, v2) = (before.story.driver().view(), now.story.driver().view());
    before.story.driver().lemma_calls();
    now.story.driver().lemma_calls();
    reveal(lives_on);
    reveal(numbered);
    assert(line_goes_on(v, v2)) by {
        reveal(line_goes_on);
    }
    lemma_line_goes_on(was.story.driver().view(), v, v2);
    let dev = before.story.book().dev();
    assert forall|x: DeviceValue| #[trigger] before.memory.names(x) implies v2.values.contains_key(
        x,
    ) && v2.values[x] == v.values[x] by {
        before.memory.lemma_named(v, dev, x);
    }
    before.memory.lemma_owner_went_on(v, v2, dev);
}

/// A readback that was begun.
proof fn lemma_read_lives<D: ProgramDriver>(
    was: CompiledDevice<D>,
    now: CompiledDevice<D>,
    reading: Reading,
    at: MemRange,
)
    requires
        was.story.driver().view().live,
        was.story.book().dev() == now.story.book().dev(),
        now.memory == was.memory,
        now.memory.wf(now.story.driver().view(), now.story.book().dev()),
        read_right::<D>(
            was.story.driver().view(),
            now.story.driver().view(),
            was.memory.mem(),
            at,
            ReadPlan::Begun(reading),
        ),
    ensures
        lives_on(was, now),
        numbered(now.story.driver().view(), Work::Read(reading)),
        forall|slot: CompiledSlot| #[trigger] read_so(was, now, Work::Read(reading), slot, at),
        is_whole(reading.asked@.0.place),
{
    let (v, v2) = (was.story.driver().view(), now.story.driver().view());
    was.story.driver().lemma_calls();
    now.story.driver().lemma_calls();
    reveal(read_right);
    reveal(read_brings);
    reveal(read_began);
    reveal(lives_on);
    reveal(numbered);
    reveal(read_so);
    let n = reading.read.at();
    assert(line_goes_on(v, v2)) by {
        reveal(line_goes_on);
        reveal(quiet);
        assert(v.calls.is_prefix_of(v2.calls.drop_last()));
        assert(v2.calls.drop_last().is_prefix_of(v2.calls));
    }
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// What the invariant says of a handle that has not ended.
    proof fn lemma_speaks(&self)
        requires
            self.handle_wf() && self.ended is None,
        ensures
            self.story.keeps() && self.story.driver().wf() && self.story.driver().view().live,
            self.memory.wf(self.story.driver().view(), self.story.book().dev()),
            self.memory.told().dev == self.story.book().dev(),
            self.programs.wf(self.story.driver().view()) && self.programs.covered(),
            self.rested@ is None,
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        reveal(CompiledDevice::speaks);
        self.memory.lemma_on_dev(self.story.driver().view(), self.story.book().dev());
    }

    /// **Nothing came of a call.** The memory has the same bytes, and the owner is the same but for
    /// calls that ran nothing and for values that the memory gave up or cut anew: the handle is
    /// right, and the traits see no change.
    proof fn lemma_refused(&self, was: Self)
        requires
            was.handle_wf() && was.ended is None,
            asked_for(was, *self),
            self.memory.mem() == was.memory.mem(),
            self.memory.wf(self.story.driver().view(), was.story.book().dev()),
            went_on_but_values(was.story.driver().view(), self.story.driver().view(), did::<D>()),
        ensures
            self.handle_wf(),
            self.hv() == was.hv(),
    {
        let v = was.story.driver().view();
        let v2 = self.story.driver().view();
        was.lemma_speaks();
        reveal(asked_for);
        self.lemma_lost(was);
        assert(self.speaks()) by {
            was.story.driver().lemma_calls();
            self.story.driver().lemma_calls();
            lemma_quiet_as_files(self.story.driver(), v.calls, v2.calls);
            self.story.driver_went_on(was.story);
            assert(line_goes_on(v, v2)) by {
                reveal(line_goes_on);
                reveal(quiet);
            }
            self.programs.lemma_stays(v, v2);
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::speaks);
            assert forall|k: nat| #[trigger]
                self.notes@@.contains_key(k) implies self.notes@@[k].submitted.num() == k
                && note_right(self.story.book(), v2, self.notes@@[k]) by {
                lemma_right_stays(was.story.book(), v, self.story.book(), v2, was.notes@@[k]);
            }
        }
        reveal(CompiledDevice::handle_wf);
    }

    /// The same of a readback, which leaves the ranges as they were.
    proof fn lemma_only_asked(&self, was: Self)
        requires
            was.handle_wf() && was.ended is None,
            asked_for(was, *self),
            self.memory == was.memory,
            went_on(was.story.driver().view(), self.story.driver().view(), did::<D>()),
        ensures
            self.handle_wf(),
            self.hv() == was.hv(),
    {
        let v = was.story.driver().view();
        let v2 = self.story.driver().view();
        was.lemma_speaks();
        let dev = was.story.book().dev();
        assert forall|x: DeviceValue| #[trigger] was.memory.names(x) implies v2.values.contains_key(
            x,
        ) && v2.values[x] == v.values[x] by {
            was.memory.lemma_named(v, dev, x);
        }
        was.memory.lemma_owner_went_on(v, v2, dev);
        self.lemma_refused(was);
    }

    /// A refusal that said all it had to say changes nothing else.
    proof fn lemma_said(&self, before: Self)
        requires
            before.handle_wf(),
            *self == (CompiledDevice { said_in_full: self.said_in_full, ..before }),
        ensures
            self.handle_wf(),
            self.hv() == before.hv(),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        reveal(CompiledDevice::speaks);
    }

    /// The number that the entry would have got.
    proof fn lemma_next_number(&self, was: Self, held: &Held) -> (n: nat)
        requires
            was.handle_wf() && was.ended is None,
        ensures
            num_after(was.hv().log, held_known(held.tickets@, held.dones@), n),
    {
        was.lemma_speaks();
        assert(was.story.book().log().wf()) by {
            reveal(LogBook::written_to);
            reveal(LogBook::stands);
        }
        lemma_number_after(&was.story.book().log(), held)
    }

    /// The handle once it has ended, with the op that may be in flight.
    proof fn lemma_ended_with(&self, was: Self, before: Self, op: Submission)
        requires
            was.handle_wf() && was.usable && before.on_record() && before.hv() == was.hv(),
            op is Op && self.ended is Some && !self.usable && !self.settled@,
            *self == (CompiledDevice {
                usable: self.usable,
                settled: self.settled,
                in_flight: self.in_flight,
                ended: self.ended,
                ..before
            }),
            self.in_flight.entries() == before.in_flight.entries().push(op),
            self.in_flight.sid() == before.in_flight.sid(),
            self.in_flight.dev() == before.in_flight.dev(),
            before.rested@ is None,
        ensures
            self.handle_wf(),
            self.hv() == (HandleView {
                usable: false,
                settled: false,
                maybe_in_flight: seq![op],
                ..was.hv()
            }),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        assert(was.in_flight.entries().len() == 0);
        assert(before.in_flight.entries() =~= Seq::empty());
        assert(self.in_flight.entries() =~= seq![op]);
    }

    /// An upload is what its call received, over the memory of the story.
    proof fn lemma_upload_entry(&self, was: Self, given: SlotView, dst: DevRange, sent: Sent)
        requires
            was.handle_wf() && was.ended is None,
            asked_for(was, *self),
            dst.device() == was.hv().device && given.bytes.len() == dst.len(),
            sent == copy_sent(COPY_DIGEST@, seq![(given.range, dst)]),
        ensures
            self.story.book() == was.story.book(),
            entry_right(
                self.story.book().table(),
                self.story.calls(),
                self.story.book().dev(),
                self.story.book().memory(),
                StoryEntry {
                    sent,
                    note: EntryNote::Upload { to: Laid { at: dst@, bytes: given.bytes } },
                },
            ),
    {
        lemma_copy_sent(given.range, dst);
        reveal(asked_for);
        reveal(entry_right);
    }

    /// After a launch or an upload the ranges hold what the longer story has.
    proof fn lemma_laid_memory(
        &self,
        was: Self,
        sent_on: Self,
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        t: Option<Submitted>,
    )
        requires
            was.handle_wf() && was.ended is None,
            asked_for(was, sent_on) && lives_on(was, sent_on),
            *self == (CompiledDevice { story: self.story, ..sent_on }),
            self.story.driver() == sent_on.story.driver(),
            self.story.book().joined(sent_on.story.book(), at, stream, e, held, t),
            sent_on.memory.mem() == mem_of(was.memory.told().laid + lays(e.note)),
        ensures
            *self == (CompiledDevice { story: self.story, memory: self.memory, ..was }),
            self.story.driver().wf() && self.story.driver().view().live,
            self.story.book().joined(was.story.book(), at, stream, e, held, t),
            line_goes_on(was.story.driver().view(), self.story.driver().view()),
            self.programs.wf(was.story.driver().view()) ==> self.programs.wf(
                self.story.driver().view(),
            ),
            self.memory.told().map.allocations == was.memory.told().map.allocations,
            self.memory.wf(self.story.driver().view(), self.story.book().dev()),
            same_on(self.story.book().dev(), self.memory.mem(), self.story.book().memory()),
    {
        reveal(asked_for);
        reveal(lives_on);
        assert(same_on(was.story.book().dev(), was.memory.mem(), was.story.book().memory())) by {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::speaks);
        }
        was.memory.lemma_mem();
        let s = was.story.story();
        lemma_memory_after(s, e);
        lemma_same_lay(
            was.story.book().dev(),
            was.memory.told().laid,
            laid_at(s, s.entries.len() as int),
            lays(e.note),
        );
        if self.programs.wf(was.story.driver().view()) {
            self.programs.lemma_stays(was.story.driver().view(), self.story.driver().view());
        }
    }

    /// A readback names the reads that brought its bytes, and these are the memory's.
    proof fn lemma_read_entry(
        &self,
        was: Self,
        work: Work,
        slot: CompiledSlot,
        src: DevRange,
        given: SlotView,
        sent: Sent,
    )
        requires
            was.handle_wf() && was.ended is None,
            asked_for(was, *self) && lives_on(was, *self),
            self.memory == was.memory,
            src.device() == was.hv().device && given.range.len() == src.len(),
            was.hv().hosts.contains(given.range.device()),
            sent == copy_sent(COPY_DIGEST@, seq![(src, given.range)]),
            read_so(was, *self, work, slot, src@),
        ensures
            self.story.book() == was.story.book(),
            self.story.reads_since(was.story.calls().len() as int),
            work matches Work::Read(_) ==> reads_from(
                self.story.calls(),
                was.story.calls().len() as int,
            ) == seq![self.story.calls().len() - 1],
            ({
                let calls = self.story.calls();
                let to = Laid { at: given.range@, bytes: brought_bytes(work, slot, calls) };
                let by = reads_from(calls, was.story.calls().len() as int);
                entry_right(
                    self.story.book().table(),
                    calls,
                    self.story.book().dev(),
                    self.story.book().memory(),
                    StoryEntry { sent, note: EntryNote::ReadBack { from: src@, to, calls: by } },
                )
            }),
    {
        reveal(asked_for);
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        reveal(CompiledDevice::speaks);
        let (before, calls) = (was.story.calls(), self.story.calls());
        let dev = was.story.book().dev();
        let bytes = brought_bytes(work, slot, calls);
        was.story.driver().lemma_calls();
        self.story.driver().lemma_calls();
        was.born@.lemma_opened(dev);
        lemma_copy_sent(src, given.range);
        reveal(read_so);
        lemma_holds_same(dev, was.memory.mem(), was.story.book().memory(), src@, bytes);
        let by = reads_from(calls, before.len() as int);
        match work {
            Work::Call(_) => {
                assert(calls == before);
                lemma_reads_none(calls);
                lemma_quiet_none(calls, file_does::<DeviceOwner<D>>());
                lemma_quiet_reads_on(before, calls, file_does::<DeviceOwner<D>>());
            },
            Work::Read(r) => {
                lemma_quiet_as_files(self.story.driver(), before, calls.drop_last());
                lemma_read_behind_quiet(before, calls, file_does::<DeviceOwner<D>>());
                lemma_one_stretch(calls, calls.len() - 1, bytes, r.asked@.1);
            },
        }
        self.story.driver_reads(was.story, before.len() as int);
        assert(brought_by(calls, by, bytes)) by {
            if by.len() == 0 {
                reveal(brought_by);
            }
        }
        reveal(entry_right);
    }

    /// A readback leaves the device's memory as it was: it lays its bytes over a range of the host.
    proof fn lemma_read_memory(
        &self,
        was: Self,
        sent_on: Self,
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        t: Submitted,
    )
        requires
            was.handle_wf() && was.ended is None,
            asked_for(was, sent_on) && lives_on(was, sent_on),
            sent_on.memory == was.memory,
            *self == (CompiledDevice { story: self.story, ..sent_on }),
            self.story.driver() == sent_on.story.driver(),
            self.story.book().joined(sent_on.story.book(), at, stream, e, held, Some(t)),
            e.note matches EntryNote::ReadBack { to, .. } && was.hv().hosts.contains(to.at.device),
        ensures
            *self == (CompiledDevice { story: self.story, memory: self.memory, ..was }),
            self.story.driver().wf() && self.story.driver().view().live,
            self.story.book().joined(was.story.book(), at, stream, e, held, Some(t)),
            line_goes_on(was.story.driver().view(), self.story.driver().view()),
            self.programs.wf(was.story.driver().view()) ==> self.programs.wf(
                self.story.driver().view(),
            ),
            self.memory.told().map.allocations == was.memory.told().map.allocations,
            self.memory.wf(self.story.driver().view(), self.story.book().dev()),
            same_on(self.story.book().dev(), self.memory.mem(), self.story.book().memory()),
    {
        reveal(asked_for);
        reveal(lives_on);
        let dev = was.story.book().dev();
        assert(same_on(dev, was.memory.mem(), was.story.book().memory()) && was.born@.right(dev))
            by {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::speaks);
            reveal(CompiledDevice::on_record);
        }
        was.born@.lemma_opened(dev);
        let s = was.story.story();
        lemma_memory_after(s, e);
        lemma_same_elsewhere(dev, laid_at(s, s.entries.len() as int), lays(e.note));
        lemma_same_through(
            dev,
            was.memory.mem(),
            was.story.book().memory(),
            self.story.book().memory(),
        );
        if self.programs.wf(was.story.driver().view()) {
            self.programs.lemma_stays(was.story.driver().view(), self.story.driver().view());
        }
    }

    /// The token of an entry that joined is of this session and this device.
    proof fn lemma_token_on(
        &self,
        was: Self,
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        t: Submitted,
    )
        requires
            self.story.book().joined(was.story.book(), at, stream, e, held, Some(t)),
        ensures
            t.sid() == was.hv().sid && t.dev() == was.hv().device,
    {
        reveal(LogBook::op_joined);
        reveal(recorded);
    }

    /// The ticket of a call whose number was given just now is right.
    proof fn lemma_now(&self, work: Work, note: TicketNote)
        requires
            numbered(self.story.driver().view(), work) && work is Call,
            note.numbers == seq![work->Call_0.at()],
            self.story.keeps(),
            self.story.book().is_of(note.submitted, note.n),
            0 <= note.n < self.story.story().entries.len(),
            note.joins is None,
        ensures
            note_right(self.story.book(), self.story.driver().view(), note),
    {
        reveal(numbered);
        self.story.driver().lemma_calls();
        lemma_right_now(self.story.book(), self.story.driver().view(), note);
    }

    /// The ticket of a readback is right: its last number stands behind the read that brings its
    /// bytes, or behind all calls.
    proof fn lemma_read_now(&self, was: Self, work: Work, src: DevRange, note: TicketNote)
        requires
            self.story.keeps(),
            self.story.book().is_of(note.submitted, note.n),
            self.story.story().entries.len() > 0,
            note.n == self.story.story().entries.len() - 1,
            work_says(work, note),
            numbered(self.story.driver().view(), work),
            self.story.story().entries.last().note matches EntryNote::ReadBack { to, calls: by, .. }
                && to.bytes == note.bytes && by == reads_from(
                self.story.calls(),
                was.story.calls().len() as int,
            ) && (work matches Work::Read(r) ==> by == seq![self.story.calls().len() - 1]
                && note.bytes == self.story.calls().last()->Read_array.bytes.subrange(
                r.asked@.1,
                r.asked@.1 + r.asked@.2,
            )),
        ensures
            note_right(self.story.book(), self.story.driver().view(), note),
    {
        let v = self.story.driver().view();
        self.story.driver().lemma_calls();
        reveal(numbered);
        match work {
            Work::Call(_) => {
                lemma_right_now(self.story.book(), v, note);
            },
            Work::Read(r) => {
                assert(note.numbers =~= seq![r.read.at()]);
                assert(brings(self.story.story(), v, note)) by {
                    reveal(brings);
                    let by = seq![v.calls.len() - 1];
                    assert(brought(v.calls, by[0]) == v.calls.last()->Read_array.bytes);
                }
                lemma_read_right_now(self.story.book(), v, note);
            },
        }
    }

    /// A copy that was not taken. A refusal gives the slot back.
    fn copy_refused(
        &mut self,
        why: CallStopped,
        slot: CompiledSlot,
        was: Ghost<Self>,
        op: Ghost<spec_fn(nat) -> Submission>,
        held: &Held,
    ) -> (r: (Fault, Option<CompiledSlot>))
        requires
            was@.handle_wf() && was@.usable,
            why.lost_it() ==> asked_for(was@, *old(self)) && was@.ended is None,
            !why.lost_it() ==> old(self).handle_wf() && old(self).hv() == was@.hv(),
            forall|n: nat| #[trigger] op@(n) is Op,
        ensures
            final(self).handle_wf(),
            pushed(
                was@.hv(),
                final(self).hv(),
                op@,
                held_known(held.tickets@, held.dones@),
                true,
                Err(r.0.kind),
            ),
            r.1 is Some <==> r.0.kind is NotEnqueued,
            r.1 matches Some(s) ==> s == slot && !why.lost_it(),
    {
        let back = if why.is_lost() {
            None
        } else {
            Some(slot)
        };
        (self.not_taken(why, was, op, held, Ghost(true)), back)
    }

    fn send_upload(&mut self, slot: &mut CompiledSlot, dst: &DevRange) -> (r: Result<
        Work,
        CallStopped,
    >)
        requires
            old(self).handle_wf(),
            old(slot).is().range.len() == dst.len(),
            dst.device() == old(self).hv().device,
        ensures
            r is Ok ==> old(slot).handle == old(self).handle && old(self).ended is None,
            r matches Err(why) && why.lost_it() ==> asked_for(*old(self), *final(self)) && old(
                self,
            ).ended is None,
            r matches Err(why) && !why.lost_it() ==> final(self).handle_wf() && final(self).hv()
                == old(self).hv() && *final(slot) == *old(slot),
            r matches Ok(work) ==> {
                let given = old(slot).is();
                &&& asked_for(*old(self), *final(self)) && lives_on(*old(self), *final(self))
                &&& final(self).story.keeps() && work is Call
                &&& numbered(final(self).story.driver().view(), work)
                &&& given.bytes.len() == dst.len()
                &&& final(self).memory.mem() == mem_of(
                    old(self).memory.told().laid.push(Laid { at: dst@, bytes: given.bytes }),
                )
                &&& behind_copy(given, final(slot).is()) && final(slot).of == old(slot).of
            },
    {
        let ghost was = *self;
        if let Err(why) = self.takes_from(slot.handle) {
            return Err(why);
        }
        if dst.length() != slot.range.length() {
            return Err(CallStopped::Refused(words::OUTSIDE));
        }
        proof {
            self.lemma_speaks();
        }
        let laid = self.memory.upload(self.story.ask(), dst.base_addr(), slot);
        proof {
            was.story.driver().lemma_calls();
            self.story.driver().lemma_calls();
            reveal(asked_for);
        }
        if let Err(why) = laid {
            proof {
                if !why.lost_it() {
                    lemma_quiet_none(was.story.driver().view().calls, did::<D>());
                    self.lemma_refused(was);
                }
            }
            return Err(why);
        }
        let ghost laid_on = *self;
        proof {
            lemma_line_same(was.story.driver().view(), self.story.driver().view());
            reveal(lives_on);
        }
        self.nothing_to_run(Ghost(was))
    }

    fn send_read(&mut self, src: &DevRange, slot: &mut CompiledSlot) -> (r: Result<
        Work,
        CallStopped,
    >)
        requires
            old(self).handle_wf(),
            old(slot).is().range.len() == src.len(),
            src.device() == old(self).hv().device,
        ensures
            r is Ok ==> old(slot).handle == old(self).handle && old(self).ended is None,
            r matches Err(why) && why.lost_it() ==> asked_for(*old(self), *final(self)) && old(
                self,
            ).ended is None,
            r matches Err(why) && !why.lost_it() ==> final(self).handle_wf() && final(self).hv()
                == old(self).hv() && *final(slot) == *old(slot),
            r matches Ok(work) ==> {
                &&& asked_for(*old(self), *final(self)) && lives_on(*old(self), *final(self))
                &&& final(self).memory == old(self).memory
                &&& numbered(final(self).story.driver().view(), work)
                &&& read_so(*old(self), *final(self), work, *final(slot), src@)
                &&& final(slot).handle == old(slot).handle && final(slot).range == old(slot).range
                &&& final(slot).one_copy == old(slot).one_copy && final(slot).of == old(slot).of
                &&& work matches Work::Read(r) ==> is_whole(r.asked@.0.place)
            },
    {
        let ghost was = *self;
        if let Err(why) = self.takes_from(slot.handle) {
            return Err(why);
        }
        if src.length() != slot.range.length() {
            return Err(CallStopped::Refused(words::OUTSIDE));
        }
        proof {
            self.lemma_speaks();
        }
        let plan = self.memory.read(self.story.ask(), src.base_addr(), src.length());
        proof {
            was.story.driver().lemma_calls();
            self.story.driver().lemma_calls();
            reveal(asked_for);
        }
        match plan {
            Err(why) => {
                proof {
                    if !why.lost_it() {
                        self.lemma_only_asked(was);
                    }
                }
                Err(why)
            },
            Ok(ReadPlan::Begun(reading)) => {
                proof {
                    lemma_read_lives(was, *self, reading, src@);
                }
                Ok(Work::Read(reading))
            },
            Ok(ReadPlan::Bytes(bytes)) => {
                proof {
                    reveal(read_right);
                    reveal(holds_at);
                }
                let ghost had = bytes@;
                slot.bytes = bytes;
                proof {
                    lemma_line_same(was.story.driver().view(), self.story.driver().view());
                    reveal(lives_on);
                    assert(slot.bytes@.len() == slot.bytes.len());
                    lemma_filled_whole(had, slot.range.len());
                }
                let ghost asked = *self;
                let work = self.nothing_to_run(Ghost(was));
                proof {
                    if work is Ok {
                        reveal(read_so);
                        reveal(read_right);
                    }
                }
                work
            },
        }
    }

    /// The number of a call that gave the device nothing to run. The call was made, so a refusal of
    /// it is an end.
    fn nothing_to_run(&mut self, was: Ghost<Self>) -> (r: Result<Work, CallStopped>)
        requires
            was@.handle_wf(),
            old(self).story.keeps(),
            asked_for(was@, *old(self)) && lives_on(was@, *old(self)),
        ensures
            asked_for(was@, *final(self)),
            final(self).memory == old(self).memory,
            r is Ok ==> final(self).story.calls() == old(self).story.calls(),
            r matches Err(why) ==> why.lost_it(),
            r matches Ok(work) ==> lives_on(was@, *final(self)) && final(self).story.keeps()
                && work is Call && numbered(final(self).story.driver().view(), work),
    {
        let ghost before = *self;
        proof {
            reveal(asked_for);
        }
        let noted = told_after(self.story.ask().note());
        proof {
            before.story.driver().lemma_calls();
            self.story.driver().lemma_calls();
            assert(before.story.calls().is_prefix_of(self.story.calls())) by {
                reveal(quiet);
            }
            assert(was@.story.calls().is_prefix_of(self.story.calls()));
        }
        match noted {
            Ok(step) => {
                proof {
                    lemma_note_lives(was@, before, *self, step);
                }
                Ok(Work::Call(step))
            },
            Err(why) => Err(why),
        }
    }

    /// Refuses a thing that another handle made, before anything else is asked of it, and work for
    /// a device that was given up.
    fn takes_from(&self, handle: u64) -> (r: Result<(), CallStopped>)
        ensures
            r is Ok ==> handle == self.handle && self.ended is None && self.usable,
            r matches Err(why) ==> !why.lost_it(),
    {
        if handle != self.handle {
            return Err(CallStopped::Refused(words::OTHER_HANDLE));
        }
        if let Some(ended) = self.ended {
            return Err(CallStopped::Refused(ended.why));
        }
        if !self.usable {
            return Err(CallStopped::Refused(words::ENDED));
        }
        Ok(())
    }

    /// The fault of a call that submits. Where the device may have taken it, that is written down.
    fn not_taken(
        &mut self,
        why: CallStopped,
        was: Ghost<Self>,
        op: Ghost<spec_fn(nat) -> Submission>,
        held: &Held,
        record: Ghost<bool>,
    ) -> (r: Fault)
        requires
            was@.handle_wf() && was@.usable,
            why.lost_it() ==> asked_for(was@, *old(self)) && was@.ended is None,
            !why.lost_it() ==> old(self).handle_wf() && old(self).hv() == was@.hv(),
            forall|n: nat| #[trigger] op@(n) is Op,
        ensures
            final(self).handle_wf(),
            pushed(
                was@.hv(),
                final(self).hv(),
                op@,
                held_known(held.tickets@, held.dones@),
                record@,
                Err(r.kind),
            ),
            r.kind is NotEnqueued <==> !why.lost_it(),
    {
        let ghost known = held_known(held.tickets@, held.dones@);
        let ghost before = *self;
        match why {
            CallStopped::Refused(why) => {
                proof {
                    self.lemma_not_pushed(was@, op@, known, record@, FaultKind::NotEnqueued);
                }
                refused(why)
            },
            CallStopped::InFull(said) => {
                let words = if self.said_in_full {
                    LastWords::fixed(&said)
                } else {
                    self.said_in_full = true;
                    LastWords::of::<WatchThread>(&CallStopped::InFull(said))
                };
                proof {
                    self.lemma_said(before);
                    self.lemma_not_pushed(was@, op@, known, record@, FaultKind::NotEnqueued);
                }
                words.fault(FaultKind::NotEnqueued)
            },
            CallStopped::Lost(cause) => {
                let ghost mut n = 0;
                proof {
                    was@.lemma_speaks();
                    reveal(asked_for);
                    self.lemma_lost(was@);
                    n = self.lemma_next_number(was@, held);
                }
                self.usable = false;
                self.settled = Ghost(false);
                self.note_maybe_running(Ghost(op@(n)));
                let words = self.end(CallStopped::Lost(cause));
                proof {
                    self.lemma_ended_with(was@, before, op@(n));
                    self.lemma_maybe_pushed(was@, op@, known, n, record@, FaultKind::MaybeEnqueued);
                }
                words.fault(FaultKind::MaybeEnqueued)
            },
        }
    }
}

} // verus!
