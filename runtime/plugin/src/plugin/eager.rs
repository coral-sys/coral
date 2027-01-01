//! **A device without graph capture and without collectives, as a whole backend**
//! ([`EagerBackend`]). A device with memory, streams and records serves plans that ask for neither.
//! Nothing falls back by itself: a plan says whether it is to be captured (`captured`), a plan that
//! asks for a graph is refused as the session opens, and one with a collective is refused before a
//! device opens.
//!
//! Beside the three traits the device has to provide one step, [`MarkUnusable::mark_unusable`]. By
//! the contracts of the three only a call that fails makes a usable handle unusable, and nothing
//! says that a call fails. But a refused capture and an abort have to end the handle at once, and
//! `abandon` takes only a handle that has ended. With this step the backend has no state of its
//! own: its view is the device's view, each contract of the three is the device's own, and all that
//! it ever changes is `usable = false`.
//!
//! **An abort needs nothing beyond the contracts.** `DeviceCollective` says in words that once the
//! first abort of a communicator of the session begins, no handle of the session submits or gives
//! evidence. No `ensures` states that, so no proof here uses it. It holds here because no such
//! abort begins: a session has one backend type, so each of its handles is one of these and joined
//! nothing (`wf`), and by its contract `abort_comm` of such a handle begins nothing. That sentence
//! is about one session and one process only. If a call of the device fails, for whatever cause,
//! the device reports it by the contracts of its three traits, and its answer is passed on
//! unchanged.
use crate::device_order::LaneOrder;
use coral_collections::ragged::RaggedRef;
use crate::plugin::arena::AllocPermit;
use crate::plugin::backend::{
    Backend, DevRange, Device, DeviceCollective, DeviceGraph, DeviceMemory, DeviceStream, Drained,
    Fault, FaultKind, FaultOrigin, HandleView, PackIn, Waits,
};
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::{kept, pushed, same_handle, SlotView};
use crate::plugin::fill::{HostExecPermit, HostReadPermit};
#[cfg(verus_keep_ghost)]
use crate::plugin::held::dones_held;
use crate::plugin::joined::{GpuCommunicators, JoinedCommunicators};
#[cfg(verus_keep_ghost)]
use crate::plugin::joined::handle_id;
use crate::plugin::open::{BackendOpener, RegisteredDevice, JoinAnswer, DeviceOpenRefused};
#[cfg(verus_keep_ghost)]
use crate::plugin::open::{opened_new, token_right};
use crate::plugin::records::{DeviceRecords, BorrowedRecords};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::CommId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use coral_runtime_submission::tokens::ReplayShape;
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{RecordedGraph, Sent, SessionId};
use std::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// The words of a refused capture.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NO_GRAPHS: &'static str = "a device without graphs was asked for one";

/// **The right to mark one handle of the device `D` unusable, once**, as the handle is now, if it
/// joined no communicator. Only [`EagerBackend`] makes one, for the device that it has.
///
/// Checked code cannot misuse it. Plain Rust is stopped by the assert of a device that can join
/// ([`MarkUnusable::mark_unusable`]).
///
/// Seven uses that do not compile:
///
/// ```compile_fail,E0061
/// use coral_runtime_plugin::plugin::eager::MarkUnusable;
/// fn no_permit<D: MarkUnusable>(d: &mut D) {
///     d.mark_unusable();
/// }
/// ```
///
/// ```compile_fail,E0451
/// use coral_runtime_plugin::plugin::eager::{MarkPermit, MarkUnusable};
/// fn made_up<D: MarkUnusable>(d: &mut D) {
///     d.mark_unusable(MarkPermit { at: vstd::prelude::Ghost::assume_new(), of: std::marker::PhantomData });
/// }
/// ```
///
/// ```compile_fail,E0624
/// use coral_runtime_plugin::plugin::eager::{MarkPermit, MarkUnusable};
/// fn asked_for<D: MarkUnusable>(d: &mut D) {
///     let mut call = ();
///     d.mark_unusable(MarkPermit::of(&mut call, vstd::prelude::Ghost::assume_new()));
/// }
/// ```
///
/// ```compile_fail,E0277
/// use coral_runtime_plugin::plugin::eager::MarkPermit;
/// fn cloned<T: Clone>(_: &T) {}
/// fn two<D>(p: &MarkPermit<'_, D>) {
///     cloned(p);
/// }
/// ```
///
/// ```compile_fail,E0382
/// use coral_runtime_plugin::plugin::eager::{MarkPermit, MarkUnusable};
/// fn twice<D: MarkUnusable>(d: &mut D, p: MarkPermit<'_, D>) {
///     d.mark_unusable(p);
///     d.mark_unusable(p);
/// }
/// ```
///
/// ```compile_fail,E0308
/// use coral_runtime_plugin::plugin::eager::{MarkPermit, MarkUnusable};
/// fn of_another_type<D: MarkUnusable, E: MarkUnusable>(e: &mut E, p: MarkPermit<'_, D>) {
///     e.mark_unusable(p);
/// }
/// ```
///
/// ```compile_fail,E0521
/// use coral_runtime_plugin::plugin::eager::MarkPermit;
/// fn kept<D: 'static>(p: MarkPermit<'_, D>, all: &mut Vec<MarkPermit<'static, D>>) {
///     all.push(p);
/// }
/// ```
///
/// One that does, which plain Rust can bring about between two handles:
///
/// ```
/// use coral_runtime_plugin::plugin::eager::{MarkPermit, MarkUnusable};
/// fn of_one_type<D: MarkUnusable>(other: &mut D, p: MarkPermit<'_, D>) {
///     other.mark_unusable(p);
/// }
/// ```
pub struct MarkPermit<'a, D> {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    at: Ghost<HandleView>,
    /// The device type, and the borrow that ends with the backend's call.
    of: PhantomData<&'a mut D>,
}

impl<'a, D> MarkPermit<'a, D> {
    /// It is the right to mark the handle whose whole view is `v`, and which joined nothing. So it
    /// is of no use once anything of the handle has changed.
    pub closed spec fn for_handle(&self, v: HandleView) -> bool {
        self.at@ == v && v.joins == IMap::<CommId, CommPlace>::empty()
    }

    /// A handle that it is for joined nothing.
    pub proof fn lemma_joined_nothing(&self, v: HandleView)
        requires
            self.for_handle(v),
        ensures
            v.joins == IMap::<CommId, CommPlace>::empty(),
    {
    }

    /// The right to mark the handle that is `v`, for as long as `call` is borrowed. (Mutably: Rust
    /// makes a shared borrow of a constant last for ever.)
    fn of(call: &'a mut (), v: Ghost<HandleView>) -> (p: MarkPermit<'a, D>)
        requires
            v@.joins == IMap::<CommId, CommPlace>::empty(),
        ensures
            p.for_handle(v@),
    {
        let _ = call;
        MarkPermit { at: v, of: PhantomData }
    }
}

/// **A device whose handle can be marked unusable**, though it never failed.
///
/// The step promises what [`DeviceCollective::abort_comm`] ensures of a whole backend, under a name
/// of its own for a device that has no communicators. Neither is defined by the other, since a
/// whole backend need not have this trait. `abort_ensures_the_mark` and [`EagerBackend`]'s
/// `abort_comm` are checked and show that the two promises agree; a test compares their texts.
///
/// **Work may still be running afterwards, on a device that never failed.** `abandon` has to be
/// right then too: it leaks all that the work may touch, including each slot and ticket that is
/// dropped later, and it waits for nothing.
pub trait MarkUnusable: DeviceStream {
    /// Makes the handle unusable: no work may be submitted to it from here on. **It stops nothing
    /// that was submitted**, cancels nothing, waits for nothing and frees nothing. Evidence taken
    /// before stays good, and a wait for submitted work may still give evidence. The call shows
    /// nothing about the work, so the view keeps everything but `usable`, also on a second call.
    /// `drain` and then `close` may follow, or `abandon` at once.
    ///
    /// It takes the right to be called ([`MarkPermit`]), which exists only for a handle that joined
    /// no communicator. A handle that joined one has a peer that may wait for its half, so its end
    /// begins with `abort_comm`. Checked code cannot misuse the permit, but plain Rust can. So **a
    /// device that can join and still has this trait asserts here that it joined nothing**, in
    /// debug and release builds. A whole backend is better off without this trait.
    fn mark_unusable(&mut self, permit: MarkPermit<'_, Self>)
        requires
            old(self).wf(),
            permit.for_handle(old(self).view()),
        ensures
            final(self).wf(),
            final(self).view() == (HandleView { usable: false, ..old(self).view() }),
    ;
}

/// Control: what `abort_comm` ensures of any whole backend is all that `mark_unusable` promises.
#[allow(dead_code, reason = "a check for Verus, which nobody runs")]
fn abort_ensures_the_mark<B: Backend>(b: &mut B)
    requires
        old(b).wf(),
    ensures
        final(b).wf(),
        final(b).view() == (HandleView { usable: false, ..old(b).view() }),
{
    let _asked = b.abort_comm();
}

/// **A device without graph capture and without collectives, as a whole backend.** Only
/// [`EagerOpener`] makes one, from a device that just opened, so it joined nothing and captured
/// nothing. It has no `Drop`: `close` and `abandon` move the device out, and Rust refuses that for
/// a type with one.
pub struct EagerBackend<D> {
    device: D,
}

impl<D> EagerBackend<D> {
    /// The device inside.
    pub closed spec fn inner(&self) -> D {
        self.device
    }

    /// The device inside, to read: a target asks it which programs it holds.
    pub fn device(&self) -> (d: &D)
        ensures
            *d == self.inner(),
    {
        &self.device
    }
}

impl<D: DeviceMemory + DeviceRecords + MarkUnusable> EagerBackend<D> {
    /// Its view is that of the device inside, also of a backend that nobody says is well formed: so
    /// what a view has of a handle as it was opened, such as its programs, is said of that device.
    pub proof fn lemma_view(&self)
        ensures
            self.view() == self.inner().view(),
    {
    }

    /// **What a well formed backend says of the device inside**: that one is well formed too, its
    /// view is the backend's, and it captured nothing.
    pub proof fn lemma_inner(&self)
        requires
            self.wf(),
        ensures
            self.inner().wf(),
            self.inner().view() == self.view(),
            self.view().captured == IMap::<nat, RecordedGraph>::empty(),
    {
    }
}

/// A captured graph. Nothing here makes one, and nobody else can.
pub struct NoGraph {
    #[allow(dead_code, reason = "a private field, so that no other code makes one")]
    none: (),
}

/// A communicator. Nothing here makes one, and nobody else can.
pub struct NoComm {
    #[allow(dead_code, reason = "a private field, so that no other code makes one")]
    none: (),
}

/// The waits `w`, as the device inside takes them: the same tickets, evidence and session.
fn inner_waits<'t, D: DeviceMemory + DeviceRecords + MarkUnusable>(
    w: &Waits<'t, EagerBackend<D>>,
) -> (r: Waits<'t, D>)
    ensures
        r.device@ == w.device@ && r.host@ == w.host@ && r.sid@ == w.sid@,
{
    let tracked host = dones_held(w.host.borrow(), w.host@.len());
    assert(host =~= w.host@);
    Waits { device: w.device, host: Tracked(host), sid: w.sid }
}

impl<D: DeviceMemory + DeviceRecords + MarkUnusable> Device for EagerBackend<D> {
    type Ticket = D::Ticket;

    type Completed = D::Completed;

    type Packed = D::Packed;

    type Slot = D::Slot;

    /// The device's own view.
    closed spec fn view(&self) -> HandleView {
        self.device.view()
    }

    /// The device is well formed, joined nothing and captured nothing.
    closed spec fn wf(&self) -> bool {
        &&& self.device.wf()
        &&& self.device.view().joins == IMap::<CommId, CommPlace>::empty()
        &&& self.device.view().captured == IMap::<nat, RecordedGraph>::empty()
        &&& self.device.view().graph_comms.dom().is_empty()
    }

    closed spec fn ticket_slot(t: &D::Ticket) -> Option<SlotView> {
        D::ticket_slot(t)
    }

    closed spec fn ticket_on(t: &D::Ticket) -> (SessionId, DeviceId, nat) {
        D::ticket_on(t)
    }

    closed spec fn packed(p: &D::Packed) -> Seq<Sent> {
        D::packed(p)
    }

    closed spec fn packed_comms(p: &D::Packed) -> ISet<CommId> {
        D::packed_comms(p)
    }

    // verus-lint: allow(no-new-open-spec): the device's own copy code; who opens the device reads it off its row
    // verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>
    /// The device's own. Open, so that what opening the device says of its registered copies is
    /// said of the device's own code.
    open spec fn copy_code() -> Seq<u8> {
        D::copy_code()
    }

    closed spec fn slot(s: &D::Slot) -> SlotView {
        D::slot(s)
    }

    closed spec fn packed_on(p: &D::Packed) -> (SessionId, DeviceId, nat) {
        D::packed_on(p)
    }

    proof fn lemma_wf(&self) {
        self.device.lemma_wf();
    }

    fn opened(&self) {
        self.device.opened()
    }

    fn device_id(&self) -> (d: u64) {
        self.device.device_id()
    }

    fn copy_digest() -> (c: Vec<u8>) {
        D::copy_digest()
    }
}

impl<D: DeviceMemory + DeviceRecords + MarkUnusable> DeviceRecords for EagerBackend<D> {
    fn records(&self) -> (r: BorrowedRecords<'_>) {
        self.device.records()
    }
}

impl<D: DeviceMemory + DeviceRecords + MarkUnusable> DeviceMemory for EagerBackend<D> {
    fn slot_grain() -> (n: u64) {
        D::slot_grain()
    }

    fn alloc(&mut self, permit: AllocPermit<'_>, len: u64) -> (r: Result<DevRange, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        self.device.alloc(permit, len)
    }

    fn alloc_slot(&mut self, permit: AllocPermit<'_>, host: u64, len: u64, one_copy: bool) -> (r:
        Result<D::Slot, Fault>) {
        proof {
            reveal(same_handle);
        }
        self.device.alloc_slot(permit, host, len, one_copy)
    }

    fn free_slot(&mut self, s: D::Slot) {
        proof {
            reveal(same_handle);
        }
        self.device.free_slot(s)
    }

    fn fill_slot<'a>(permit: HostExecPermit<'a>, s: &'a mut D::Slot, bytes: &[u8]) {
        D::fill_slot(permit, s, bytes)
    }

    fn slot_read<'a>(permit: HostReadPermit<'a>, s: &'a D::Slot) -> (v: Vec<u8>) {
        D::slot_read(permit, s)
    }

    fn slot_range(s: &D::Slot) -> (r: DevRange) {
        D::slot_range(s)
    }
}

impl<D: DeviceMemory + DeviceRecords + MarkUnusable> DeviceStream for EagerBackend<D> {
    fn pack(&mut self, x: &PackIn) -> (r: Result<D::Packed, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        self.device.pack(x)
    }

    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &D::Packed,
        waits: &Waits<Self>,
        record: bool,
    ) -> (r: Result<Option<D::Ticket>, Fault>) {
        proof {
            reveal(pushed);
            reveal(kept);
            reveal(same_handle);
        }
        let w = inner_waits(waits);
        self.device.launch(stream, at, op, &w, record)
    }

    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: D::Slot,
        dst: &DevRange,
        waits: &Waits<Self>,
    ) -> (r: Result<D::Ticket, (Fault, Option<D::Slot>)>) {
        proof {
            reveal(pushed);
            reveal(kept);
            reveal(same_handle);
        }
        let w = inner_waits(waits);
        self.device.upload(stream, at, slot, dst, &w)
    }

    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: D::Slot,
        waits: &Waits<Self>,
    ) -> (r: Result<D::Ticket, (Fault, Option<D::Slot>)>) {
        proof {
            reveal(pushed);
            reveal(kept);
            reveal(same_handle);
        }
        let w = inner_waits(waits);
        self.device.read_into(stream, at, src, slot, &w)
    }

    fn saw(&mut self, done: Tracked<Seq<&D::Completed>>) {
        proof {
            reveal(same_handle);
        }
        self.device.saw(done)
    }

    fn host_wait(&mut self, t: &D::Ticket) -> (r: Result<Tracked<D::Completed>, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        self.device.host_wait(t)
    }

    fn host_query(&mut self, t: &D::Ticket) -> (r: Result<Option<Tracked<D::Completed>>, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        self.device.host_query(t)
    }

    fn no_abort_yet(&self) -> (r: Result<(), Fault>) {
        self.device.no_abort_yet()
    }

    fn recycle_event(&mut self, t: D::Ticket, c: Tracked<&D::Completed>) -> (s: Option<D::Slot>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        self.device.recycle_event(t, c)
    }

    fn drain(&mut self) -> (r: Result<Drained, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        self.device.drain()
    }

    /// The device's own close, after the caller drained. `abandon` is the other way to end.
    fn close(self) -> (r: Result<(), Fault>) {
        self.device.close()
    }

    /// The device's own `abandon`, at once: the handle has ended, so the device has too. It covers
    /// each slot and ticket that is dropped later, since they are the device's own.
    fn abandon(self) {
        self.device.abandon()
    }
}

impl<D: DeviceMemory + DeviceRecords + MarkUnusable> DeviceGraph for EagerBackend<D> {
    type Graph = NoGraph;

    closed spec fn graph_id(g: &NoGraph) -> nat {
        0
    }

    closed spec fn graph_on(g: &NoGraph) -> (SessionId, DeviceId, nat) {
        (0, DeviceId(0), 0)
    }

    /// Always refuses, and ends the handle, as the contract says of every refused capture. Nothing
    /// was submitted.
    fn capture(&mut self, ops: &[&D::Packed], needs: RaggedRef<'_, usize>) -> (r: Result<
        (NoGraph, LaneOrder),
        Fault,
    >) {
        let mut call = ();
        let permit = MarkPermit::of(&mut call, Ghost(self.device.view()));
        self.device.mark_unusable(permit);
        Err(Fault::ours(FaultKind::Device, FaultOrigin::Backend, NO_GRAPHS, None))
    }

    /// No caller has a graph to give. It refuses, and nothing was submitted.
    fn replay(
        &mut self,
        stream: u32,
        g: &NoGraph,
        shape: Ghost<ReplayShape>,
        waits: &Waits<Self>,
        record: bool,
    ) -> (r: Result<Option<D::Ticket>, Fault>) {
        proof {
            reveal(pushed);
            reveal(kept);
            reveal(same_handle);
        }
        Err(Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Backend, NO_GRAPHS, None))
    }

    /// No caller has a graph to give. It refuses and never says that one was destroyed.
    fn destroy_graph(&mut self, g: NoGraph) -> (r: Result<(), Fault>) {
        proof {
            reveal(same_handle);
        }
        let mut call = ();
        let permit = MarkPermit::of(&mut call, Ghost(self.device.view()));
        self.device.mark_unusable(permit);
        Err(Fault::ours(FaultKind::Device, FaultOrigin::Backend, NO_GRAPHS, None))
    }
}

impl<D: DeviceMemory + DeviceRecords + MarkUnusable> DeviceCollective for EagerBackend<D> {
    type Comm = NoComm;

    closed spec fn comm_id(c: &NoComm) -> CommId {
        CommId(0)
    }

    closed spec fn comm_on(c: &NoComm) -> (SessionId, DeviceId, nat) {
        (0, DeviceId(0), 0)
    }

    fn joined_at(&self) -> (r: JoinedCommunicators) {
        JoinedCommunicators::none()
    }

    /// There is no communicator to end. The handle ends, as the contract says.
    fn end_comms(&mut self, all: Vec<NoComm>) -> (r: Result<(), Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        let mut call = ();
        let permit = MarkPermit::of(&mut call, Ghost(self.device.view()));
        self.device.mark_unusable(permit);
        Ok(())
    }

    /// `Ok` on a handle that joined nothing: the ensures allow it, and the CPU backend answers the
    /// same. It takes no work after it.
    fn abort_comm(&mut self) -> (r: Result<(), Fault>) {
        let mut call = ();
        let permit = MarkPermit::of(&mut call, Ghost(self.device.view()));
        self.device.mark_unusable(permit);
        Ok(())
    }
}

/// **How such a device opens.** It joins no group, so nothing is asked about one.
pub trait OpensEager: Sized {
    /// The device.
    type D: DeviceMemory + DeviceRecords + MarkUnusable;

    /// The target the device reports, spelled as a device table's backend ids.
    spec fn device_target(&self) -> Seq<char>;

    /// `d` was opened with every file of this opener: the author's own definition.
    spec fn files_in(&self, d: &Self::D) -> bool;

    /// The target the device reports.
    fn target(&self) -> (t: String)
        ensures
            t@ == self.device_target(),
    ;

    /// Closes a device that was opened for no device id (`BackendOpener::close`).
    fn close(self) -> (r: Result<(), Fault>);

    /// Opens the device for `registered`, with its files. A device that is refused is closed here.
    /// `registered.into_registration()` says that the registered copies carry the device's own copy
    /// code, since that of `EagerBackend<D>` is `D`'s.
    fn open(self, registered: RegisteredDevice<EagerBackend<Self::D>>) -> (r: Result<
        Self::D,
        DeviceOpenRefused,
    >)
        ensures
            r matches Ok(d) ==> d.wf() && opened_new(
                d.view(),
                registered.d(),
                registered.at(),
                registered.home(),
                registered.sid(),
                IMap::empty(),
            ) && self.files_in(&d),
    ;
}

/// The only way to an [`EagerBackend`]: wraps the device that `opener` opens.
pub struct EagerOpener<O> {
    /// The device's opener.
    pub opener: O,
}

impl<O: OpensEager> EagerOpener<O> {
    /// A backend with the files of this opener has a device with the files of the device's opener.
    pub proof fn lemma_files_in(&self, b: &EagerBackend<O::D>)
        requires
            self.files_in(b),
        ensures
            self.opener.files_in(&b.inner()),
    {
    }
}

impl<O: OpensEager> BackendOpener for EagerOpener<O> {
    type B = EagerBackend<O::D>;

    type Join = ();

    closed spec fn asked(&self) -> IMap<CommId, CommPlace> {
        IMap::empty()
    }

    closed spec fn to_join(j: &()) -> IMap<CommId, CommPlace> {
        IMap::empty()
    }

    closed spec fn device_target(&self) -> Seq<char> {
        self.opener.device_target()
    }

    closed spec fn files_in(&self, b: &EagerBackend<O::D>) -> bool {
        self.opener.files_in(&b.device)
    }

    fn target(&self) -> (t: String) {
        self.opener.target()
    }

    fn asks(&self) -> (j: JoinedCommunicators) {
        JoinedCommunicators::none()
    }

    fn close(self) -> (r: Result<(), Fault>) {
        self.opener.close()
    }

    fn open(self, registered: RegisteredDevice<EagerBackend<O::D>>) -> (r: Result<
        (EagerBackend<O::D>, ()),
        DeviceOpenRefused,
    >) {
        proof {
            reveal(opened_new);
        }
        match self.opener.open(registered) {
            Ok(device) => {
                assert(device.view().graph_comms.dom() =~= ISet::empty());
                Ok((EagerBackend { device }, ()))
            },
            Err(why) => Err(why),
        }
    }

    fn join(b: EagerBackend<O::D>, j: ()) -> (r: JoinAnswer<EagerBackend<O::D>>) {
        proof {
            reveal(token_right);
        }
        let of = Ghost(handle_id(b.view()));
        Ok((b, GpuCommunicators::new(Vec::new(), of)))
    }
}

} // verus!
#[cfg(test)]
mod tests {
    /// The text from `ensures` to the end of the declaration of `fn name` in `source`, without its
    /// white space.
    fn promise(source: &str, name: &str) -> String {
        let from = source
            .find(&format!("fn {name}(&mut self"))
            .expect("the method");
        let of = &source[from..];
        let of = &of[of.find("ensures").expect("a promise")..];
        of[..of.find(';').expect("an end")]
            .split_whitespace()
            .collect()
    }

    /// `mark_unusable` promises what `abort_comm` promises, in the same words. Neither is defined
    /// by the other, so an edit of one has to be an edit of both.
    #[test]
    fn a_mark_and_an_abort_promise_the_same() {
        let (eager, backend) = (include_str!("eager.rs"), include_str!("backend.rs"));
        let promised = promise(eager, "mark_unusable");
        assert!(promised.contains("usable:false"), "{promised}");
        assert_eq!(promised, promise(backend, "abort_comm"));
    }
}
