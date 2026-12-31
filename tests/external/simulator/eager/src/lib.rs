//! **A whole device used as one without graphs and communicators**: [`Counted`] hands on the
//! memory, streams and records of any device, and nothing else of it. `EagerBackend` makes a
//! backend of that. Plain Rust, and nothing of it is proved. It counts the launches and copies that
//! it is asked for.
//!
//! The tests run Coral's simulated CPU so, and ask what a session does then.
#![forbid(unsafe_code)]
use coral_runtime_plugin::plugin::arena::AllocPermit;
use coral_runtime_plugin::plugin::backend::{
    Backend, DevRange, Device, DeviceMemory, DeviceStream, Drained, Fault, PackIn, Waits,
};
use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
use coral_runtime_plugin::plugin::joined::JoinedCommunicators;
use coral_runtime_plugin::plugin::open::{BackendOpener, RegisteredDevice, DeviceOpenRefused};
use coral_runtime_plugin::plugin::records::{DeviceRecords, BorrowedRecords};
use coral_spec::execution::run::EventRef;
use coral_runtime_plugin::plugin::eager::{EagerBackend, MarkPermit, MarkUnusable, OpensEager};
use external_simulator_client::tokens::held_again;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use vstd::prelude::*;

/// The panic message when [`Counted`] is marked unusable although the device inside has joined a
/// communicator.
pub const JOINED: &str = "a device with a live communicator was marked unusable";

/// What was asked of a device, counted.
#[derive(Default)]
pub struct Asked {
    /// The launches and copies that were tried, taken or not: each is counted as the call comes in.
    pub tried: AtomicUsize,
}

/// A device of which only the memory, the streams and the records are handed on.
pub struct Counted<D> {
    device: D,
    asked: Arc<Asked>,
}

impl<D: Backend> Counted<D> {
    /// The waits of a call, as the device inside takes them: the same tickets and evidence.
    fn waits<'t>(w: &Waits<'t, Self>) -> Waits<'t, D> {
        Waits {
            device: w.device,
            host: held_again(&w.host),
            sid: w.sid,
        }
    }

    /// A launch or a copy comes in.
    fn tried(&self) {
        self.asked.tried.fetch_add(1, Ordering::SeqCst);
    }
}

impl<D: Backend> Device for Counted<D> {
    type Ticket = D::Ticket;
    type Completed = D::Completed;
    type Packed = D::Packed;
    type Slot = D::Slot;

    fn opened(&self) {
        self.device.opened()
    }

    fn device_id(&self) -> u64 {
        self.device.device_id()
    }

    fn copy_digest() -> Vec<u8> {
        D::copy_digest()
    }
}

impl<D: Backend> DeviceRecords for Counted<D> {
    fn records(&self) -> BorrowedRecords<'_> {
        self.device.records()
    }
}

impl<D: Backend> DeviceMemory for Counted<D> {
    fn alloc(&mut self, permit: AllocPermit<'_>, len: u64) -> Result<DevRange, Fault> {
        self.device.alloc(permit, len)
    }

    fn alloc_slot(
        &mut self,
        permit: AllocPermit<'_>,
        host: u64,
        len: u64,
        one_copy: bool,
    ) -> Result<D::Slot, Fault> {
        self.device.alloc_slot(permit, host, len, one_copy)
    }

    fn free_slot(&mut self, s: D::Slot) {
        self.device.free_slot(s)
    }

    fn fill_slot<'a>(permit: HostExecPermit<'a>, s: &'a mut D::Slot, bytes: &[u8]) {
        D::fill_slot(permit, s, bytes)
    }

    fn slot_read<'a>(permit: HostReadPermit<'a>, s: &'a D::Slot) -> Vec<u8> {
        D::slot_read(permit, s)
    }

    fn slot_range(s: &D::Slot) -> DevRange {
        D::slot_range(s)
    }
}

impl<D: Backend> DeviceStream for Counted<D> {
    fn pack(&mut self, x: &PackIn<'_>) -> Result<D::Packed, Fault> {
        self.device.pack(x)
    }

    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &D::Packed,
        waits: &Waits<'_, Self>,
        record: bool,
    ) -> Result<Option<D::Ticket>, Fault> {
        self.tried();
        self.device
            .launch(stream, at, op, &Self::waits(waits), record)
    }

    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: D::Slot,
        dst: &DevRange,
        waits: &Waits<'_, Self>,
    ) -> Result<D::Ticket, (Fault, Option<D::Slot>)> {
        self.tried();
        self.device
            .upload(stream, at, slot, dst, &Self::waits(waits))
    }

    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: D::Slot,
        waits: &Waits<'_, Self>,
    ) -> Result<D::Ticket, (Fault, Option<D::Slot>)> {
        self.tried();
        self.device
            .read_into(stream, at, src, slot, &Self::waits(waits))
    }

    fn saw(&mut self, done: Tracked<Seq<&D::Completed>>) {
        self.device.saw(done)
    }

    fn host_wait(&mut self, t: &D::Ticket) -> Result<Tracked<D::Completed>, Fault> {
        self.device.host_wait(t)
    }

    fn host_query(&mut self, t: &D::Ticket) -> Result<Option<Tracked<D::Completed>>, Fault> {
        self.device.host_query(t)
    }

    fn no_abort_yet(&self) -> Result<(), Fault> {
        self.device.no_abort_yet()
    }

    fn recycle_event(&mut self, t: D::Ticket, c: Tracked<&D::Completed>) -> Option<D::Slot> {
        self.device.recycle_event(t, c)
    }

    fn drain(&mut self) -> Result<Drained, Fault> {
        self.device.drain()
    }

    fn close(self) -> Result<(), Fault> {
        self.device.close()
    }

    fn abandon(self) {
        self.device.abandon()
    }
}

/// What the author of a device without graphs and communicators adds to the three traits. The
/// device inside is a whole one here, so its own abort is that mark: it joined nothing.
impl<D: Backend> MarkUnusable for Counted<D> {
    /// The device inside may be one that can join, so it is asked, in every build: the permit says
    /// that nothing is joined, and plain Rust is not held to that.
    fn mark_unusable(&mut self, _permit: MarkPermit<'_, Self>) {
        assert!(
            self.device.joined_at() == JoinedCommunicators::none(),
            "{JOINED}"
        );
        // It gives `Ok` or the fault of a communicator, and there is none.
        let _asked = self.device.abort_comm();
    }
}

/// Opens the device of `opener`, which has to join nothing, and counts what is asked of it.
pub struct CountedOpener<O> {
    /// The device's own opener.
    pub opener: O,
    /// What is asked of the device.
    pub asked: Arc<Asked>,
}

impl<O: BackendOpener<Join = ()>> OpensEager for CountedOpener<O> {
    type D = Counted<O::B>;

    fn target(&self) -> String {
        self.opener.target()
    }

    fn close(self) -> Result<(), Fault> {
        self.opener.close()
    }

    fn open(
        self,
        registered: RegisteredDevice<EagerBackend<Self::D>>,
    ) -> Result<Self::D, DeviceOpenRefused> {
        let recast = registered.recast::<O::B>().ok_or(DeviceOpenRefused {
            code: -1,
            file: None,
            held: None,
        })?;
        let (device, ()) = self.opener.open(recast)?;
        Ok(Counted {
            device,
            asked: self.asked,
        })
    }
}
