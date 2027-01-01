//! **A device that runs compiled programs, as the device of a session** ([`CompiledDevice`]).
//!
//! `EagerBackend<CompiledDevice<_>>` of `coral-runtime-plugin` is the whole backend. One launch of
//! a plan is one execution of one program, found by the launch's digest, which is the SHA-256 of
//! the program's text.
//!
//! **Memory by value.** An allocation is a range of names, and the device is not asked for it. What
//! lies on a range is an array of the device, or bytes of the host. Each byte of a range is that of
//! the newest one laid over it. A launch turns each of its addresses into an array of the format,
//! shape and place that its program names there.
//!
//! - The bytes of an upload are copied when the call returns, and the host's copy is the memory. An
//!   argument out of it is an array of its own, sent with the launch that takes it, and once more
//!   after an upload has changed a byte of it.
//! - An array that a program gave is taken whole, or not at all.
//! - A result in place comes back over the range of its argument, and a fresh one is laid from the
//!   first byte of its own.
//! - A byte that nothing was laid over is zero, for a program and for a readback alike.
//!
//! **Order.** The driver runs what it is given in the order of the calls, and a launch takes arrays
//! that the one before it has not made yet. So a wait of one stream for another needs no call.
//!
//! **An end is told in order.** A launch, an upload or a readback is said to be over only when each
//! call before it in the handle's log is, and none of them failed. So a failure is the answer to
//! the first wait after it, whatever that wait is for. The slot of an upload comes back after the
//! launches that were sent before it. An upload has done its own work when the host's bytes are
//! copied; if they do not reach the device, the launch that takes them fails.
//!
//! **Faults.** Only a check before the driver took anything is `NotEnqueued`, and it leaves every
//! byte as it was. Any other fault ends the handle: nothing is sent or read after it, and no wait
//! gives evidence.
//!
//! **The files.** `slots` gives memory and staging slots, `submits` hands a launch or a copy over,
//! `ends` says when one is over, `early` sends the weights before the first launch, `life` opens
//! and closes. The device holds the owner and the log in one `DeviceStory`, which alone writes an
//! entry or tells an end; `noted` has the records of memory and of failed calls. `memory` says what
//! lies on the ranges and `programs` which program a launch means. The traits' methods stand here,
//! each as one call into these files.
//!
//! **Verus checks the whole crate.** What it proves rests on what the driver promises
//! (`coral_backend_compiled_driver::driver`); `README.md` says what else is trusted.
use coral_backend_compiled_driver::driver::ProgramDriver;
use crate::own::{DeviceOwner, StepTicket, WatchThread};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::same_on;
use coral_backend_compiled_records::device_story::DeviceStory;
use coral_plan_schema::program::ProgramWire;
use coral_runtime_plugin::plugin::backend::{
    DevRange, Device, DeviceStream, Drained, Fault, PackIn, Waits,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{kept, same_handle, HandleView, SlotView};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::host_set;
use coral_runtime_plugin::plugin::held::{HoldsDone, HoldsSubmitted, SeenEnd, SharesCompletion};
use coral_runtime_submission::grants::Grants;
use coral_runtime_submission::in_flight::MaybeRunning;
use coral_runtime_submission::mark::DeviceMark;
use coral_runtime_submission::tokens::{Captures, Submitted};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::Done;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::CommId;
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::RecordedGraph;
use coral_spec::execution::run::{EventRef, Sent, SessionId};
use vstd::prelude::*;
use vstd::proph::Prophecy;
use vstd::resource::map::{GhostMapAuth, GhostPersistentPointsTo};

mod early;
mod ends;
mod asks;
mod handed;
mod life;
mod lies;
mod line;
mod memory;
mod noted;
mod programs;
mod slots;
mod spread;
mod stopped;
mod submits;
mod tells;
pub mod words;

#[cfg(verus_keep_ghost)]
pub use life::all_ported;
#[cfg(verus_keep_ghost)]
pub use programs::given_files;
#[cfg(verus_keep_ghost)]
use line::note_right;
use line::TicketNote;
use life::Born;
pub use life::{CompiledOpener, COPY_DIGEST, REFUSED, UNCOVERED};
pub use memory::{EarlyWeights, EarlyZeros, HearsSent, HostHolds, StayedCopy, HOST_HOLDS, HOST_KEEPS};
use memory::{RangeContents, Reading};
use programs::{Call, Programs};
pub use slots::CompiledSlot;
use slots::HostSlots;
#[cfg(verus_keep_ghost)]
use slots::grants_tell;
use words::{LastWords, CallStopped};

verus! {

/// **One program as the start gives it**: what it takes and gives, and the file that the vendor's
/// compiler made of its text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramFile {
    /// What a launch of it takes and gives, and the digest of its text.
    pub wire: ProgramWire,
    /// The compiled file.
    pub bytes: Vec<u8>,
    /// The file's SHA-256, as its maker wrote it down.
    pub sha256: [u8; 32],
}

/// **The open device.** It has no driver and no log of its own: both are in the `story`, which
/// lends the driver only while each call of it is written down.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
#[verifier::reject_recursive_types(D)]
pub struct CompiledDevice<D: ProgramDriver> {
    row: u64,
    /// The handle's own number, which every slot, launch and ticket of it holds.
    handle: u64,
    /// The owner of the arrays, with the log of what it was asked.
    story: DeviceStory<DeviceOwner<D>>,
    programs: Programs,
    memory: RangeContents,
    /// The host's addresses of its slots.
    slots: HostSlots,
    usable: bool,
    /// What the handle says once nobody can speak for the device any more. Then no wait gives
    /// evidence.
    ended: Option<LastWords>,
    /// Whether a refusal has said all that it had to say. Only the first one does.
    said_in_full: bool,
    captures: Captures,
    grants: Grants,
    in_flight: MaybeRunning,
    /// What the start's check showed of its device.
    born: Ghost<Born>,
    /// Whether what a failed call may have submitted is retired too.
    settled: Ghost<bool>,
    /// How long the log was when a drain found the device at rest after the handle had ended. None
    /// of these entries runs any more, and no op joins the log.
    rested: Ghost<Option<nat>>,
    /// What each ticket stands for, by the number of its entry.
    notes: Tracked<GhostMapAuth<nat, TicketNote>>,
    /// That the device id has this handle in its session, the one with these notes. Each ticket has
    /// it too.
    mark: Tracked<DeviceMark>,
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// The handle, as the traits speak of it.
    pub(super) closed spec fn hv(&self) -> HandleView {
        let (book, born) = (self.story.book(), self.born@);
        HandleView {
            device: book.dev(),
            host: born.home,
            hosts: host_set(born.d),
            host_given: self.slots.given(),
            sid: book.sid(),
            deployment: born.d,
            programs: self.programs.files(),
            log: book.log().entries(),
            captured: self.captures.graphs(),
            graph_comms: IMap::empty(),
            usable: self.usable,
            maybe_in_flight: self.in_flight.entries(),
            live: self.slots.live(),
            number: self.handle as nat,
            given: self.grants.given(),
            retired: match self.rested@ {
                Some(n) => n,
                None => book.retired(),
            },
            settled: self.settled@,
            joins: self.grants.joins(),
        }
    }

    /// **What holds for ever, also of a handle that has ended**: its records are of its session and
    /// its device, its story was right up to the last call before a fault (`kept_once`), and the
    /// story's programs are those that it loaded.
    #[verifier::opaque]
    pub(super) closed spec fn on_record(&self) -> bool {
        let (sid, dev) = (self.story.book().sid(), self.story.book().dev());
        &&& self.story.kept_once() && self.story.driver().wf()
        &&& dev == DeviceId(self.row as nat) && sid == self.born@.sid && self.born@.right(dev)
        &&& self.mark@.sid() == sid && self.mark@.dev() == dev && self.mark@.id()
            == self.notes@.id()
        &&& self.captures.sid() == sid && self.captures.dev() == dev && self.captures.graphs()
            == IMap::<nat, RecordedGraph>::empty()
        &&& self.grants.sid() == sid && self.grants.dev() == dev && self.grants.joins() == IMap::<
            CommId,
            CommPlace,
        >::empty()
        &&& grants_tell(self.grants.given(), dev, self.memory.told().map.allocations)
        &&& self.in_flight.sid() == sid && self.in_flight.dev() == dev
        &&& forall|i: int|
            0 <= i < self.in_flight.entries().len() ==> !(
            #[trigger] self.in_flight.entries()[i] is Replay)
        &&& self.slots.wf() && self.programs.kept() && self.story.book().table()
            == self.programs.table()
        &&& self.usable ==> self.in_flight.entries().len() == 0
        &&& self.rested@ matches Some(n) ==> self.ended is Some && n
            <= self.story.book().log().entries().len()
    }

    /// **What holds while the handle can speak for the device**: every call of the driver is
    /// written down, the owner lives, its programs are those of the story, what lies on the ranges
    /// is the memory of the story, and of each ticket the device knows what it stands for
    /// (`note_right`).
    #[verifier::opaque]
    pub(super) closed spec fn speaks(&self) -> bool {
        let (book, owner) = (self.story.book(), self.story.driver());
        &&& self.story.keeps() && owner.view().live
        &&& book.table() == self.programs.table() && self.programs.wf(owner.view())
            && self.programs.covered()
        &&& self.memory.wf(owner.view(), book.dev())
        &&& same_on(book.dev(), self.memory.mem(), book.memory())
        &&& forall|k: nat| #[trigger]
            self.notes@@.contains_key(k) ==> self.notes@@[k].submitted.num() == k && note_right(
                book,
                owner.view(),
                self.notes@@[k],
            )
    }

    /// Nobody can speak for the device any more. The first cause is what the handle says from now
    /// on.
    fn end(&mut self, why: CallStopped) -> (words: LastWords)
        ensures
            *final(self) == (CompiledDevice { ended: Some(words), ..*old(self) }),
    {
        match self.ended {
            Some(words) => words,
            None => {
                let words = LastWords::of::<WatchThread>(&why);
                self.ended = Some(words);
                words
            },
        }
    }

    /// **The invariant of the handle.**
    #[verifier::opaque]
    pub(super) closed spec fn handle_wf(&self) -> bool {
        self.on_record() && (self.ended is None ==> self.speaks())
    }
}

/// What a ticket waits for. Each has its number in the owner's one line of calls.
enum Work {
    /// A program, or a call that gave the device nothing to run.
    Call(StepTicket),
    /// A readback.
    Read(Reading),
}

/// A launch or a copy that was handed over.
#[allow(dead_code, reason = "ghost fields, read only by specifications")]
pub struct CompiledTicket {
    /// The number of the handle that gave it.
    handle: u64,
    work: Work,
    slot: Option<CompiledSlot>,
    /// The ticket of its entry in the log.
    token: Tracked<Submitted>,
    /// What it stands for, as the device has it.
    entry: Tracked<GhostPersistentPointsTo<nat, TicketNote>>,
    /// Which handle its device id has in its session: the one whose notes have the entry.
    mark: Tracked<DeviceMark>,
    /// Whether the bytes of a read will have come when the slot goes back. The driver may still
    /// fail then.
    came: Prophecy<bool>,
}

/// That it is over: the end of its entry, told by the story (`DeviceStory::tell_end`). It has no
/// value outside a proof.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub tracked struct Finished {
    tracked end: SeenEnd,
}

impl HoldsDone for Finished {
    closed spec fn done(&self) -> Done {
        self.end.done()
    }

    proof fn held_done(tracked &self) -> (tracked r: &Done) {
        self.end.held()
    }
}

impl SharesCompletion for Finished {
    proof fn end(tracked &self) -> (tracked e: SeenEnd) {
        self.end.again()
    }
}

/// The launch of one event on this device, with its program.
#[allow(dead_code, reason = "ghost fields, read only by specifications")]
pub struct CompiledLaunch {
    /// The number of the handle that packed it.
    handle: u64,
    /// `None`: the event has no launch on this device.
    call: Option<Call>,
    /// What the launch receives: one call, or none.
    sent: Ghost<Seq<Sent>>,
    /// The session and the device of the handle.
    on: Ghost<(SessionId, DeviceId)>,
}

impl HoldsSubmitted for CompiledTicket {
    closed spec fn submitted(&self) -> Submitted {
        self.token@
    }

    fn held(&self) -> (r: Tracked<&Submitted>) {
        Tracked(self.token.borrow())
    }
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// The programs that it loaded: what each takes and gives, and the SHA-256 of its file, in the
    /// order of the start.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    pub closed spec fn files(&self) -> Seq<(ProgramWire, Seq<u8>)> {
        self.programs.files()
    }

    /// They are the programs of its view, so the session knows that a handle keeps them.
    pub proof fn lemma_files_shown(&self)
        ensures
            self.view().programs == self.files(),
    {
    }

    /// Whether this device has loaded the program whose text has this SHA-256.
    pub fn has_program(&self, text_sha256: &[u8]) -> (r: bool)
        ensures
            r ==> exists|k: int|
                0 <= k < self.files().len() && (#[trigger] self.files()[k]).0.text_sha256@
                    == text_sha256@,
    {
        let place = self.programs.place(text_sha256);
        proof {
            self.programs.lemma_files();
            if let Some(i) = place {
                assert(self.programs.table()[i as int].text == text_sha256@);
                assert(self.files()[i as int].0.text_sha256@ == text_sha256@);
            }
        }
        place.is_some()
    }
}

impl<D: ProgramDriver> Device for CompiledDevice<D> {
    type Ticket = CompiledTicket;

    type Completed = Finished;

    type Packed = CompiledLaunch;

    type Slot = CompiledSlot;

    closed spec fn view(&self) -> HandleView {
        self.hv()
    }

    closed spec fn wf(&self) -> bool {
        self.handle_wf()
    }

    closed spec fn ticket_slot(t: &CompiledTicket) -> Option<SlotView> {
        t.comes_back()
    }

    closed spec fn ticket_on(t: &CompiledTicket) -> (SessionId, DeviceId, nat) {
        t.on()
    }

    closed spec fn packed(p: &CompiledLaunch) -> Seq<Sent> {
        p.sent@
    }

    /// It joins no group.
    closed spec fn packed_comms(p: &CompiledLaunch) -> ISet<CommId> {
        ISet::empty()
    }

    // verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>
    closed spec fn copy_code() -> Seq<u8> {
        COPY_DIGEST@
    }

    closed spec fn slot(s: &CompiledSlot) -> SlotView {
        s.is()
    }

    closed spec fn packed_on(p: &CompiledLaunch) -> (SessionId, DeviceId, nat) {
        p.is_on()
    }

    proof fn lemma_wf(&self) {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        self.story.lemma_kept_log();
        self.born@.lemma_opened(self.story.book().dev());
    }

    fn opened(&self) {
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
            self.born@.lemma_opened(self.story.book().dev());
        }
    }

    fn device_id(&self) -> (d: u64) {
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
        }
        self.row
    }

    fn copy_digest() -> (c: Vec<u8>) {
        life::copy_digest()
    }
}

impl<D: ProgramDriver> DeviceStream for CompiledDevice<D> {
    fn pack(&mut self, x: &PackIn<'_>) -> (r: Result<CompiledLaunch, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        let packed = self.packed(x)?;
        self.note_packed(&packed);
        Ok(packed)
    }

    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &CompiledLaunch,
        waits: &Waits<'_, Self>,
        record: bool,
    ) -> (r: Result<Option<CompiledTicket>, Fault>) {
        let gave = self.launched(stream, at, op, waits, record)?;
        self.note_launched();
        Ok(gave)
    }

    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: CompiledSlot,
        dst: &DevRange,
        waits: &Waits<'_, Self>,
    ) -> (r: Result<CompiledTicket, (Fault, Option<CompiledSlot>)>) {
        let gave = self.uploaded(stream, at, slot, dst, waits)?;
        // Last of all: whatever comes of it, the upload was made.
        self.sent_early(Some((dst.base_addr(), dst.length())));
        Ok(gave)
    }

    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: CompiledSlot,
        waits: &Waits<'_, Self>,
    ) -> (r: Result<CompiledTicket, (Fault, Option<CompiledSlot>)>) {
        self.read_begun(stream, at, src, slot, waits)
    }

    fn saw(&mut self, done: Tracked<Seq<&Finished>>) {
        self.saw_ends(done);
    }

    fn host_wait(&mut self, t: &CompiledTicket) -> (r: Result<Tracked<Finished>, Fault>) {
        self.sent_early(None);
        self.waited(t)
    }

    fn host_query(&mut self, t: &CompiledTicket) -> (r: Result<Option<Tracked<Finished>>, Fault>) {
        self.queried(t)
    }

    /// This device joins no group, so it begins no abort. Once nobody can speak for it, this says
    /// so: no bytes of a slot are believed then.
    fn no_abort_yet(&self) -> (r: Result<(), Fault>) {
        self.speaks_still()
    }

    fn recycle_event(&mut self, t: CompiledTicket, _c: Tracked<&Finished>) -> (r: Option<
        CompiledSlot,
    >) {
        self.slot_back(t)
    }

    fn drain(&mut self) -> (r: Result<Drained, Fault>) {
        self.drained()
    }

    fn close(self) -> (r: Result<(), Fault>) {
        self.closed()
    }

    fn abandon(self) {
        self.left_running();
    }
}

} // verus!
#[cfg(test)]
mod tests;
