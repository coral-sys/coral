//! The recorder: a `Backend` that wraps another, passes every call on, and keeps what each shows at
//! run time in a `Recording`. Test support: an impl of a trait with ghost items lives only in test
//! code, which `cargo verus` never compiles (in the library, the Verus build of this crate asks for
//! the trait's ghost items); its `Tracked`/`Ghost` arguments are erased in a plain build.
#![allow(dead_code, reason = "each test target uses part of the support")]
use coral_collections::ragged::RaggedRef;
use coral_premise_checker::print::{launch_print, names};
use coral_premise_checker::recording::{ended, span, BackendCall, Ended, Recording, SubmitCall, Work};
use coral_runtime_plugin::device_order::LaneOrder;
use coral_runtime_plugin::plugin::arena::AllocPermit;
use coral_runtime_plugin::plugin::backend::{
    Backend, Device, DeviceMemory, DeviceStream, DeviceGraph, DeviceCollective, DevRange, Drained,
    Fault, FaultKind, FaultOrigin, PackIn, Waits,
};
use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
use coral_runtime_plugin::plugin::held::HoldsSubmitted;
use coral_runtime_plugin::plugin::joined::JoinedCommunicators;
use coral_runtime_plugin::plugin::records::{DeviceRecords, BorrowedRecords};
use coral_runtime_submission::tokens::{ReplayShape, Submitted};
use coral_spec::execution::run::EventRef;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use vstd::prelude::*;

/// A ticket of the wrapped backend with the recorder's number.
pub struct RecTicket<T> {
    inner: T,
    id: u64,
    /// The bytes of the slot an upload holds. `None` for a slot for one copy, too: nothing is said
    /// of its bytes behind the copy.
    filled: Option<Vec<u8>>,
    /// The slot it holds is for one copy.
    one_copy: bool,
}

impl<T: HoldsSubmitted> HoldsSubmitted for RecTicket<T> {
    fn held(&self) -> Tracked<&Submitted> {
        self.inner.held()
    }
}

/// A packed event of the wrapped backend, with the number of the pack call that made it, in the
/// recording it is of.
pub struct RecPacked<P> {
    inner: P,
    call: usize,
    rec: Arc<Mutex<Recording>>,
}

/// A captured graph of the wrapped backend, with a number of its own and the pack calls of its
/// events, in the recording they are of: a replay is recorded with both.
pub struct RecGraph<G> {
    inner: G,
    number: u64,
    packed: Arc<[usize]>,
    rec: Arc<Mutex<Recording>>,
}

/// A slot of the wrapped backend. The recorder has no right to read one, so it keeps its own copy
/// of the bytes that the host's calls carry: a fill's here, for the upload that sends them, and a
/// host read's in the recording.
pub struct RecSlot<S> {
    inner: S,
    /// What the last fill wrote. `None`: no fill since the slot was given or read into.
    filled: Option<Vec<u8>>,
    /// It is for one copy after each fill.
    one_copy: bool,
    rec: Arc<Mutex<Recording>>,
}

/// The recording, also after a panic elsewhere.
fn locked(rec: &Mutex<Recording>) -> MutexGuard<'_, Recording> {
    rec.lock().unwrap_or_else(|e| e.into_inner())
}

/// A fault the recorder answers in place of the wrapped backend, at its n-th submission: a test's
/// way to make a record fail half way without touching the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inject {
    /// Refused before anything was handed over (`NotEnqueued`): the wrapped backend is not called.
    Refused,
    /// Failed after the work was handed over (`MaybeEnqueued`): the wrapped backend ran it, and its
    /// ticket is dropped.
    HandedOver,
}

/// The variable that names the directory a recording server writes its recordings to.
/// `tests/hardware/live-server/with-server.sh` takes a binary for a recording build when it holds
/// this text, so the recorder reads the variable in every build it is in.
pub const RECORD_DIR: &str = "CORAL_RECORD_DIR";

/// The recording wrapper.
pub struct Recorder<B: Backend> {
    inner: B,
    rec: Arc<Mutex<Recording>>,
    fail: Option<(usize, Inject)>,
    subs: usize,
    dir: Option<PathBuf>,
}

/// A fault of kind `kind` from the recorder (no driver said it).
fn fault(kind: FaultKind) -> Fault {
    Fault::ours(kind, FaultOrigin::Backend, "injected by the recorder", None)
}

/// The wrapped backend's answer, or the injected fault in its place once the work was handed over.
fn answer<T>(inj: Option<Inject>, r: Result<T, Fault>) -> Result<T, Fault> {
    match (inj, r) {
        (Some(Inject::HandedOver), Ok(_)) => Err(fault(FaultKind::MaybeEnqueued)),
        (_, r) => r,
    }
}

impl<B: Backend> Recorder<B> {
    /// Wraps `inner`; the recording is shared with the caller.
    pub fn new(inner: B) -> (Recorder<B>, Arc<Mutex<Recording>>) {
        let rec = Arc::new(Mutex::new(Recording::default()));
        (
            Recorder {
                inner,
                rec: rec.clone(),
                fail: None,
                subs: 0,
                dir: std::env::var_os(RECORD_DIR).map(PathBuf::from),
            },
            rec,
        )
    }

    /// The same recorder, answering its `n`-th submission (from 1) with the fault `how`.
    pub fn fail_at(self, n: usize, how: Inject) -> Recorder<B> {
        Recorder {
            fail: Some((n, how)),
            ..self
        }
    }

    /// Counts a submission; the fault to answer it with, if this is the one.
    fn inject(&mut self) -> Option<Inject> {
        self.subs += 1;
        self.fail.filter(|f| f.0 == self.subs).map(|f| f.1)
    }

    /// Where the owner of this recorder writes its recording, if [`RECORD_DIR`] says so.
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The wrapped backend.
    pub fn inner(&self) -> &B {
        &self.inner
    }

    fn lock(&self) -> MutexGuard<'_, Recording> {
        locked(&self.rec)
    }

    fn push(&self, c: BackendCall) {
        self.lock().calls.push(c);
    }

    /// Refuses `what`, made by the recorder of `rec`, if that is another one (each device has its
    /// own): its pack calls and its graph's number are another recording's.
    fn own(&self, what: &str, rec: &Arc<Mutex<Recording>>) {
        assert!(
            Arc::ptr_eq(rec, &self.rec),
            "device {}: {what} of another recorder",
            self.inner.device_id()
        );
    }

    fn submitted(
        &self,
        stream: u32,
        work: Work,
        waits: &Waits<Self>,
        record: bool,
        got: Result<bool, &Fault>,
    ) -> Option<u64> {
        let mut r = self.lock();
        let ticket = matches!(got, Ok(true)).then(|| r.ticket());
        let s = SubmitCall {
            at: r.at.clone(),
            stream,
            work,
            waits: waits.device.iter().map(|t| t.id).collect(),
            record,
            ticket,
            ended: got.map_or_else(ended, |_| Ended::Ok),
        };
        r.calls.push(BackendCall::Submit(s));
        ticket
    }
}

/// The wrapped backend's waits for ours: the same tickets, the same host evidence and session
/// (ghost).
fn inner<'t, B: Backend>(refs: &'t [&'t B::Ticket]) -> Waits<'t, B> {
    Waits {
        device: refs,
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

impl<B: Backend> Device for Recorder<B> {
    type Ticket = RecTicket<B::Ticket>;
    type Completed = B::Completed;
    type Packed = RecPacked<B::Packed>;
    type Slot = RecSlot<B::Slot>;

    fn opened(&self) {
        self.inner.opened()
    }

    fn device_id(&self) -> u64 {
        self.inner.device_id()
    }

    fn copy_digest() -> Vec<u8> {
        B::copy_digest()
    }
}

impl<B: Backend> DeviceRecords for Recorder<B> {
    fn records(&self) -> BorrowedRecords<'_> {
        self.inner.records()
    }
}

impl<B: Backend> DeviceMemory for Recorder<B> {
    fn alloc(&mut self, permit: AllocPermit<'_>, len: u64) -> Result<DevRange, Fault> {
        let r = self.inner.alloc(permit, len);
        self.push(BackendCall::Alloc {
            len,
            got: r.as_ref().ok().map(span),
        });
        r
    }

    fn alloc_slot(
        &mut self,
        permit: AllocPermit<'_>,
        host: u64,
        len: u64,
        one_copy: bool,
    ) -> Result<Self::Slot, Fault> {
        let r = self.inner.alloc_slot(permit, host, len, one_copy);
        self.push(BackendCall::AllocSlot {
            host,
            len,
            one_copy,
            got: r.as_ref().ok().map(|s| span(&B::slot_range(s))),
        });
        r.map(|inner| RecSlot {
            inner,
            filled: None,
            one_copy,
            rec: self.rec.clone(),
        })
    }

    fn free_slot(&mut self, s: Self::Slot) {
        self.inner.free_slot(s.inner)
    }

    fn fill_slot<'a>(permit: HostExecPermit<'a>, s: &'a mut Self::Slot, bytes: &[u8]) {
        s.filled = Some(bytes.to_vec());
        B::fill_slot(permit, &mut s.inner, bytes)
    }

    fn slot_read<'a>(permit: HostReadPermit<'a>, s: &'a Self::Slot) -> Vec<u8> {
        let bytes = B::slot_read(permit, &s.inner);
        locked(&s.rec).calls.push(BackendCall::HostRead {
            slot: span(&B::slot_range(&s.inner)),
            bytes: bytes.clone(),
        });
        bytes
    }

    fn slot_range(s: &Self::Slot) -> DevRange {
        B::slot_range(&s.inner)
    }
}

impl<B: Backend> DeviceStream for Recorder<B> {
    fn pack(&mut self, x: &PackIn) -> Result<Self::Packed, Fault> {
        let r = self.inner.pack(x);
        let call = self.lock().calls.len();
        self.push(BackendCall::Pack {
            bases: x.frame.bases.clone(),
            params: x.frame.params.clone(),
            launches: x
                .launches
                .iter()
                .map(|l| (l.kernel, l.device, launch_print(l)))
                .collect(),
            names: names(
                x.launches
                    .iter()
                    .filter(|l| l.device == self.inner.device_id()),
            ),
            ok: r.is_ok(),
        });
        r.map(|inner| RecPacked {
            inner,
            call,
            rec: self.rec.clone(),
        })
    }

    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &Self::Packed,
        waits: &Waits<Self>,
        record: bool,
    ) -> Result<Option<Self::Ticket>, Fault> {
        self.own("a launch of an event", &op.rec);
        let work = Work::Launch { packed: op.call };
        let inj = self.inject();
        if inj == Some(Inject::Refused) {
            let f = fault(FaultKind::NotEnqueued);
            self.submitted(stream, work, waits, record, Err(&f));
            return Err(f);
        }
        let refs: Vec<&B::Ticket> = waits.device.iter().map(|t| &t.inner).collect();
        let r = answer(
            inj,
            self.inner
                .launch(stream, at, &op.inner, &inner::<B>(&refs), record),
        );
        let id = self.submitted(stream, work, waits, record, r.as_ref().map(|t| t.is_some()));
        r.map(|t| {
            t.map(|inner| RecTicket {
                inner,
                id: id.unwrap_or(0),
                filled: None,
                one_copy: false,
            })
        })
    }

    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: Self::Slot,
        dst: &DevRange,
        waits: &Waits<Self>,
    ) -> Result<Self::Ticket, (Fault, Option<Self::Slot>)> {
        let Some(bytes) = slot.filled.clone() else {
            panic!("an upload of a slot that no host unit filled")
        };
        let slot_at = span(&Self::slot_range(&slot));
        let work = Work::Upload {
            slot: slot_at,
            bytes,
            dst: span(dst),
        };
        let inj = self.inject();
        if inj == Some(Inject::Refused) {
            let f = fault(FaultKind::NotEnqueued);
            self.submitted(stream, work, waits, true, Err(&f));
            return Err((f, Some(slot)));
        }
        let refs: Vec<&B::Ticket> = waits.device.iter().map(|t| &t.inner).collect();
        let RecSlot {
            inner: slot,
            filled,
            one_copy,
            rec,
        } = slot;
        let r = match (
            inj,
            self.inner.upload(stream, at, slot, dst, &inner::<B>(&refs)),
        ) {
            (Some(Inject::HandedOver), Ok(_)) => Err((fault(FaultKind::MaybeEnqueued), None)),
            (_, r) => r,
        };
        let id = self.submitted(
            stream,
            work,
            waits,
            true,
            r.as_ref().map(|_| true).map_err(|e| &e.0),
        );
        match r {
            Ok(inner) => Ok(RecTicket {
                inner,
                id: id.unwrap_or(0),
                filled: filled.filter(|_| !one_copy),
                one_copy,
            }),
            Err((f, slot)) => Err((
                f,
                slot.map(|inner| RecSlot {
                    inner,
                    filled,
                    one_copy,
                    rec,
                }),
            )),
        }
    }

    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: Self::Slot,
        waits: &Waits<Self>,
    ) -> Result<Self::Ticket, (Fault, Option<Self::Slot>)> {
        assert!(!slot.one_copy, "a read back into a slot for one copy");
        let work = Work::Read {
            src: span(src),
            slot: span(&Self::slot_range(&slot)),
        };
        let inj = self.inject();
        if inj == Some(Inject::Refused) {
            let f = fault(FaultKind::NotEnqueued);
            self.submitted(stream, work, waits, true, Err(&f));
            return Err((f, Some(slot)));
        }
        let refs: Vec<&B::Ticket> = waits.device.iter().map(|t| &t.inner).collect();
        let RecSlot {
            inner: slot,
            filled,
            one_copy,
            rec,
        } = slot;
        let r = match (
            inj,
            self.inner
                .read_into(stream, at, src, slot, &inner::<B>(&refs)),
        ) {
            (Some(Inject::HandedOver), Ok(_)) => Err((fault(FaultKind::MaybeEnqueued), None)),
            (_, r) => r,
        };
        let id = self.submitted(
            stream,
            work,
            waits,
            true,
            r.as_ref().map(|_| true).map_err(|e| &e.0),
        );
        match r {
            Ok(inner) => Ok(RecTicket {
                inner,
                id: id.unwrap_or(0),
                filled: None,
                one_copy,
            }),
            Err((f, slot)) => Err((
                f,
                slot.map(|inner| RecSlot {
                    inner,
                    filled,
                    one_copy,
                    rec,
                }),
            )),
        }
    }

    fn saw(&mut self, done: Tracked<Seq<&Self::Completed>>) {
        self.inner.saw(done);
        self.push(BackendCall::Saw);
    }

    fn host_wait(&mut self, t: &Self::Ticket) -> Result<Tracked<Self::Completed>, Fault> {
        let r = self.inner.host_wait(&t.inner);
        self.push(BackendCall::HostWait {
            ticket: t.id,
            done: r.is_ok(),
        });
        r
    }

    fn host_query(&mut self, t: &Self::Ticket) -> Result<Option<Tracked<Self::Completed>>, Fault> {
        let r = self.inner.host_query(&t.inner);
        self.push(BackendCall::HostQuery {
            ticket: t.id,
            done: matches!(r, Ok(Some(_))),
        });
        r
    }

    fn no_abort_yet(&self) -> Result<(), Fault> {
        self.inner.no_abort_yet()
    }

    fn recycle_event(
        &mut self,
        t: Self::Ticket,
        c: Tracked<&Self::Completed>,
    ) -> Option<Self::Slot> {
        let id = t.id;
        let slot = self.inner.recycle_event(t.inner, c);
        self.push(BackendCall::Recycle { ticket: id });
        slot.map(|inner| RecSlot {
            inner,
            filled: t.filled,
            one_copy: t.one_copy,
            rec: self.rec.clone(),
        })
    }

    fn drain(&mut self) -> Result<Drained, Fault> {
        let r = self.inner.drain();
        self.push(BackendCall::Drain {
            got: r.as_ref().ok().copied(),
        });
        r
    }

    fn close(self) -> Result<(), Fault> {
        let rec = self.rec.clone();
        let r = self.inner.close();
        locked(&rec)
            .calls
            .push(BackendCall::Close { ok: r.is_ok() });
        r
    }

    fn abandon(self) {
        self.push(BackendCall::Abandon);
        self.inner.abandon()
    }
}

impl<B: Backend> DeviceGraph for Recorder<B> {
    type Graph = RecGraph<B::Graph>;

    fn capture(
        &mut self,
        ops: &[&Self::Packed],
        needs: RaggedRef<'_, usize>,
    ) -> Result<(Self::Graph, LaneOrder), Fault> {
        ops.iter()
            .for_each(|p| self.own("a capture of an event", &p.rec));
        let inner: Vec<&B::Packed> = ops.iter().map(|p| &p.inner).collect();
        let r = self.inner.capture(&inner, needs);
        let packed: Arc<[usize]> = ops.iter().map(|p| p.call).collect();
        let mut rec = self.lock();
        let graph = r.is_ok().then(|| rec.graph());
        rec.calls.push(BackendCall::Capture {
            graph,
            packed: packed.clone(),
        });
        drop(rec);
        r.map(|(inner, order)| {
            let graph = RecGraph {
                inner,
                number: graph.unwrap_or(0),
                packed,
                rec: self.rec.clone(),
            };
            (graph, order)
        })
    }

    fn replay(
        &mut self,
        stream: u32,
        g: &Self::Graph,
        shape: Ghost<ReplayShape>,
        waits: &Waits<Self>,
        record: bool,
    ) -> Result<Option<Self::Ticket>, Fault> {
        self.own("a replay of a graph", &g.rec);
        let work = Work::Replay {
            graph: g.number,
            packed: g.packed.clone(),
        };
        let inj = self.inject();
        if inj == Some(Inject::Refused) {
            let f = fault(FaultKind::NotEnqueued);
            self.submitted(stream, work, waits, record, Err(&f));
            return Err(f);
        }
        let refs: Vec<&B::Ticket> = waits.device.iter().map(|t| &t.inner).collect();
        let r = answer(
            inj,
            self.inner
                .replay(stream, &g.inner, shape, &inner::<B>(&refs), record),
        );
        let id = self.submitted(stream, work, waits, record, r.as_ref().map(|t| t.is_some()));
        r.map(|t| {
            t.map(|inner| RecTicket {
                inner,
                id: id.unwrap_or(0),
                filled: None,
                one_copy: false,
            })
        })
    }

    fn destroy_graph(&mut self, g: Self::Graph) -> Result<(), Fault> {
        self.inner.destroy_graph(g.inner)
    }
}

impl<B: Backend> DeviceCollective for Recorder<B> {
    type Comm = B::Comm;

    fn joined_at(&self) -> JoinedCommunicators {
        self.inner.joined_at()
    }

    fn end_comms(&mut self, all: Vec<Self::Comm>) -> Result<(), Fault> {
        self.inner.end_comms(all)
    }

    fn abort_comm(&mut self) -> Result<(), Fault> {
        let r = self.inner.abort_comm();
        self.push(BackendCall::AbortComm { ok: r.is_ok() });
        r
    }
}
