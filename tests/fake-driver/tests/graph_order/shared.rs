//! **A served target whose GPUs the program shares with the session** ([`Shared`]): the target's
//! own files, checks and handles, each handle behind a lock, of which the program keeps a share.
//! The session makes every call through it as it would on the handle itself; once the session
//! rests, the program makes the calls of a step again on the same GPU, memory and graphs.
use crate::card::{Backend as Inner, Opener, PendingGroupJoin};
use coral_backend_gpu::backend::SimtComm;
#[cfg(coral_graph_probe)]
use coral_backend_gpu::device::probe::ProbeCall;
use coral_collections::ragged::RaggedRef;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_runtime_plugin::device_order::LaneOrder;
use coral_runtime_plugin::plugin::arena::AllocPermit;
use coral_runtime_plugin::plugin::backend::{
    Device, DeviceMemory, DeviceStream, DeviceGraph, DeviceCollective, DevRange, Drained, Fault,
    FaultKind, FaultOrigin, PackIn, Waits,
};
use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
use coral_runtime_plugin::plugin::joined::{GpuCommunicators, JoinedCommunicators};
use coral_runtime_plugin::plugin::open::{
    BackendOpener, RegisteredDevice, JoinAnswer, JoinRefused, DeviceOpenRefused,
};
use coral_runtime_plugin::plugin::records::{DeviceRecords, BorrowedRecords};
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_submission::grants::Grants;
use coral_runtime_submission::in_flight::MaybeRunning;
use coral_runtime_submission::registration::SessionAuthority;
use coral_runtime_submission::tokens::{Captures, Log, ReplayShape};
use coral_spec::execution::run::EventRef;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use vstd::prelude::*;

/// One GPU's handle. It is gone once the session gave the GPU up.
pub type Handle = Arc<Mutex<Option<Inner>>>;

/// The program's share: each GPU's handle by its row of the device table, in the order in which
/// they opened.
pub type Handles = Arc<Mutex<Vec<(u64, Handle)>>>;

/// `m`, also after a panic elsewhere.
pub fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The handle as the session has it, what the program does right after each good wait of the host
/// for its work, and records to show whoever looks: the handle's own are behind the lock and cannot
/// be lent. These are a row's of a session that has no other use, and hold nothing; only proofs
/// read a record, and Verus does not check this program.
pub struct Gpu(Handle, AfterWait, Shown);

/// One row's records.
type Shown = (Log, Captures, Grants, MaybeRunning);

/// What the program does once, right after the host copied the bytes of a slot and before it goes
/// on: a slot is read without a handle, so the order is the process's.
type AfterRead = Box<dyn FnOnce() + Send>;

static AFTER_READ: Mutex<Option<AfterRead>> = Mutex::new(None);

/// Orders `f` for the next read of a slot, in the place of the order before. Whether that one was
/// still waiting.
#[allow(dead_code, reason = "graph_order orders nothing")]
pub fn after_the_next_read(f: Option<AfterRead>) -> bool {
    std::mem::replace(&mut *locked(&AFTER_READ), f).is_some()
}

/// What the program does with a GPU after each allocation of its memory, before the session goes
/// on.
#[cfg(coral_graph_probe)]
pub type AfterAlloc = fn(&mut Inner) -> Result<(), String>;

#[cfg(coral_graph_probe)]
static AFTER_ALLOC: Mutex<Option<AfterAlloc>> = Mutex::new(None);

/// Orders `f` after each allocation from now on.
#[cfg(coral_graph_probe)]
#[allow(dead_code, reason = "aborted_read orders nothing")]
pub fn after_each_alloc(f: AfterAlloc) {
    *locked(&AFTER_ALLOC) = Some(f);
}

/// The launches outside a graph that the session asked for while the GPU's probe kept what it was
/// asked for: by its row of the device table, in order. A program without the probe
/// (`aborted_read`) notes none.
#[cfg(coral_graph_probe)]
static LOOSE: Mutex<Vec<(u64, ProbeCall)>> = Mutex::new(vec![]);

/// Notes the launches of `op`, which `b` makes next. One that the launch refuses is not noted: the
/// launch says why.
#[cfg(coral_graph_probe)]
fn note(b: &mut Inner, op: &<Inner as Device>::Packed) {
    if b.probe_dev().probe().on {
        let (at, calls) = (b.device_id(), b.probe_packed(op).unwrap_or_default());
        locked(&LOOSE).extend(calls.into_iter().map(|c| (at, c)));
    }
}

/// The launches outside a graph that were noted of `b`. They are noted no more.
#[cfg(coral_graph_probe)]
#[allow(dead_code, reason = "aborted_read asks for none")]
pub fn loose(b: &Inner) -> Vec<ProbeCall> {
    let (at, mut all) = (b.device_id(), locked(&LOOSE));
    let (own, others): (Vec<_>, Vec<_>) = all.drain(..).partition(|(of, _)| *of == at);
    *all = others;
    own.into_iter().map(|(_, c)| c).collect()
}

/// What the program does with a GPU after a good wait for its work, before the wait's caller goes
/// on.
pub type AfterWait = fn(&mut Inner);

/// The fault of a call on a GPU that its owner has taken back.
fn gone() -> Fault {
    Fault::ours(
        FaultKind::NotEnqueued,
        FaultOrigin::Backend,
        "the shared GPU was taken back",
        None,
    )
}

impl Gpu {
    fn with<X>(&self, call: impl FnOnce(&mut Inner) -> Result<X, Fault>) -> Result<X, Fault> {
        locked(&self.0).as_mut().map_or(Err(gone()), call)
    }
    fn read<X>(&self, call: impl FnOnce(&mut Inner) -> X) -> Option<X> {
        locked(&self.0).as_mut().map(call)
    }
}

/// The session's waits, for the handle: the same tickets.
fn waits<'t>(w: &Waits<'t, Gpu>) -> Waits<'t, Inner> {
    Waits {
        device: w.device,
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

impl Device for Gpu {
    type Ticket = <Inner as Device>::Ticket;
    type Completed = <Inner as Device>::Completed;
    type Packed = <Inner as Device>::Packed;
    type Slot = <Inner as Device>::Slot;

    fn opened(&self) {
        self.read(|b| b.opened()).unwrap_or(())
    }
    fn device_id(&self) -> u64 {
        self.read(|b| b.device_id()).unwrap_or(u64::MAX)
    }
    fn copy_digest() -> Vec<u8> {
        Inner::copy_digest()
    }
}

impl DeviceRecords for Gpu {
    fn records(&self) -> BorrowedRecords<'_> {
        let (log, caps, grants, in_flight) = &self.2;
        BorrowedRecords::of(log, caps, grants, in_flight, Ghost::assume_new())
    }
}

impl DeviceMemory for Gpu {
    fn alloc(&mut self, permit: AllocPermit<'_>, len: u64) -> Result<DevRange, Fault> {
        let made = self.with(|b| b.alloc(permit, len))?;
        #[cfg(coral_graph_probe)]
        if let Some(f) = *locked(&AFTER_ALLOC) {
            self.with(|b| {
                f(b).map_err(|why| {
                    println!("after an allocation: {why}");
                    gone()
                })
            })?;
        }
        Ok(made)
    }
    fn alloc_slot(
        &mut self,
        permit: AllocPermit<'_>,
        host: u64,
        len: u64,
        one_copy: bool,
    ) -> Result<Self::Slot, Fault> {
        self.with(|b| b.alloc_slot(permit, host, len, one_copy))
    }
    fn free_slot(&mut self, s: Self::Slot) {
        self.read(|b| b.free_slot(s)).unwrap_or(())
    }
    fn fill_slot<'a>(permit: HostExecPermit<'a>, s: &'a mut Self::Slot, bytes: &[u8]) {
        Inner::fill_slot(permit, s, bytes)
    }
    fn slot_read<'a>(permit: HostReadPermit<'a>, s: &'a Self::Slot) -> Vec<u8> {
        let bytes = Inner::slot_read(permit, s);
        let after = locked(&AFTER_READ).take();
        if let Some(f) = after {
            f();
        }
        bytes
    }
    fn slot_range(s: &Self::Slot) -> DevRange {
        Inner::slot_range(s)
    }
}

impl DeviceStream for Gpu {
    fn pack(&mut self, x: &PackIn) -> Result<Self::Packed, Fault> {
        self.with(|b| b.pack(x))
    }
    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &Self::Packed,
        w: &Waits<Self>,
        record: bool,
    ) -> Result<Option<Self::Ticket>, Fault> {
        self.with(|b| {
            #[cfg(coral_graph_probe)]
            note(b, op);
            b.launch(stream, at, op, &waits(w), record)
        })
    }
    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: Self::Slot,
        dst: &DevRange,
        w: &Waits<Self>,
    ) -> Result<Self::Ticket, (Fault, Option<Self::Slot>)> {
        match locked(&self.0).as_mut() {
            Some(b) => b.upload(stream, at, slot, dst, &waits(w)),
            None => Err((gone(), Some(slot))),
        }
    }
    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: Self::Slot,
        w: &Waits<Self>,
    ) -> Result<Self::Ticket, (Fault, Option<Self::Slot>)> {
        match locked(&self.0).as_mut() {
            Some(b) => b.read_into(stream, at, src, slot, &waits(w)),
            None => Err((gone(), Some(slot))),
        }
    }
    fn saw(&mut self, done: Tracked<Seq<&Self::Completed>>) {
        self.read(|b| b.saw(done)).unwrap_or(())
    }
    fn host_wait(&mut self, t: &Self::Ticket) -> Result<Tracked<Self::Completed>, Fault> {
        let after = self.1;
        self.with(|b| b.host_wait(t).inspect(|_| after(b)))
    }
    fn host_query(&mut self, t: &Self::Ticket) -> Result<Option<Tracked<Self::Completed>>, Fault> {
        self.with(|b| b.host_query(t))
    }
    fn no_abort_yet(&self) -> Result<(), Fault> {
        self.with(|b| b.no_abort_yet())
    }
    fn recycle_event(
        &mut self,
        t: Self::Ticket,
        c: Tracked<&Self::Completed>,
    ) -> Option<Self::Slot> {
        self.read(|b| b.recycle_event(t, c)).flatten()
    }
    fn drain(&mut self) -> Result<Drained, Fault> {
        self.with(|b| b.drain())
    }
    fn close(self) -> Result<(), Fault> {
        locked(&self.0).take().map_or(Ok(()), |b| b.close())
    }
    fn abandon(self) {
        if let Some(b) = locked(&self.0).take() {
            b.abandon();
        }
    }
}

impl DeviceGraph for Gpu {
    type Graph = <Inner as DeviceGraph>::Graph;
    fn capture(
        &mut self,
        ops: &[&Self::Packed],
        needs: RaggedRef<'_, usize>,
    ) -> Result<(Self::Graph, LaneOrder), Fault> {
        self.with(|b| b.capture(ops, needs))
    }
    fn replay(
        &mut self,
        stream: u32,
        g: &Self::Graph,
        shape: Ghost<ReplayShape>,
        w: &Waits<Self>,
        record: bool,
    ) -> Result<Option<Self::Ticket>, Fault> {
        self.with(|b| b.replay(stream, g, shape, &waits(w), record))
    }
    fn destroy_graph(&mut self, g: Self::Graph) -> Result<(), Fault> {
        self.with(|b| b.destroy_graph(g))
    }
}

impl DeviceCollective for Gpu {
    type Comm = SimtComm;
    fn joined_at(&self) -> JoinedCommunicators {
        self.read(|b| b.joined_at())
            .unwrap_or_else(JoinedCommunicators::none)
    }
    fn end_comms(&mut self, all: Vec<Self::Comm>) -> Result<(), Fault> {
        self.with(|b| b.end_comms(all))
    }
    fn abort_comm(&mut self) -> Result<(), Fault> {
        self.with(|b| b.abort_comm())
    }
}

/// One GPU, ready to open behind a lock.
pub struct SharedOpener {
    inner: Opener,
    handles: Handles,
    after: AfterWait,
}

impl BackendOpener for SharedOpener {
    type B = Gpu;
    type Join = PendingGroupJoin;

    fn target(&self) -> String {
        self.inner.target()
    }
    fn asks(&self) -> JoinedCommunicators {
        self.inner.asks()
    }
    fn close(self) -> Result<(), Fault> {
        self.inner.close()
    }
    fn open(
        self,
        registered: RegisteredDevice<Gpu>,
    ) -> Result<(Gpu, PendingGroupJoin), DeviceOpenRefused> {
        let (b, join) = self
            .inner
            .open(registered.recast().ok_or(DeviceOpenRefused {
                code: -1,
                file: None,
                held: None,
            })?)?;
        let (at, handle) = (b.device_id(), Arc::new(Mutex::new(Some(b))));
        locked(&self.handles).push((at, Arc::clone(&handle)));
        let registration = SessionAuthority::open()
            .register(at)
            .ok_or(DeviceOpenRefused {
                code: -1,
                file: None,
                held: None,
            })?;
        Ok((Gpu(handle, self.after, registration.into_records()), join))
    }
    fn join(b: Gpu, j: PendingGroupJoin) -> JoinAnswer<Gpu> {
        let mut held = locked(&b.0);
        let Some(inner) = held.take() else {
            return Err(JoinRefused {
                code: -1,
                back: None,
            });
        };
        let (refused, back) = match Opener::join(inner, j) {
            Ok(x) => (None, Some(x)),
            Err(x) => (Some(x.code), x.back),
        };
        let back = back.map(|(inner, tokens)| {
            *held = Some(inner);
            GpuCommunicators::new(tokens.into_all(), Ghost::assume_new())
        });
        drop(held);
        match (refused, back) {
            (None, Some(tokens)) => Ok((b, tokens)),
            (code, tokens) => Err(JoinRefused {
                code: code.unwrap_or(-1),
                back: tokens.map(|t| (b, t)),
            }),
        }
    }
}

/// `inner`, whose GPUs the program shares.
pub struct Shared<T> {
    inner: T,
    handles: Handles,
    after: AfterWait,
}

impl<T> Shared<T> {
    /// `inner`; each GPU that it opens is put into `handles`, and `after` is called after each good
    /// wait of the host.
    pub fn new(inner: T, handles: Handles, after: AfterWait) -> Self {
        Shared {
            inner,
            handles,
            after,
        }
    }
}

impl<T> ServedTarget for Shared<T>
where
    T: ServedTarget<B = Inner, Comm = SimtComm, Opener = Opener, Join = PendingGroupJoin>,
{
    type B = Gpu;
    type Comm = SimtComm;
    type Opener = SharedOpener;
    type Join = PendingGroupJoin;
    type Files = T::Files;

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<(T::Files, Vec<NamedDigest>), TargetRefused> {
        self.inner.check(given, at)
    }
    fn openers(
        &self,
        f: T::Files,
        d: &DeploymentData,
        at: &[u32],
        secs: u32,
    ) -> Result<Vec<SharedOpener>, TargetRefused> {
        let all = self.inner.openers(f, d, at, secs)?.into_iter();
        Ok(all
            .map(|inner| SharedOpener {
                inner,
                handles: Arc::clone(&self.handles),
                after: self.after,
            })
            .collect())
    }
    fn has_code(b: &Gpu, l: &LaunchData) -> bool {
        b.read(|b| T::has_code(b, l)).unwrap_or(false)
    }
}
