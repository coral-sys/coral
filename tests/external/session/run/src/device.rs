//! **A device of the user's own** ([`Small`]), by Coral's public backend traits: a memory of its
//! own, and each call runs at once, before it returns. It has no graphs and joins no group, so
//! Coral's `EagerBackend` makes a whole backend of it.
//!
//! **Plain Rust: nothing here is proved.** It calls Coral's record functions itself, each right
//! after the work that it speaks of, and only this file's author says so. It does not look for a
//! caller's mistakes, a slot of another handle for one: its one caller is Coral's session, which
//! has proved that it makes none.
use crate::kernels::{works, Kernel, Work, TARGET};
use crate::pages::PageKernel;
use coral::author::device::{
    AllocPermit, BorrowedRecords, Captures, DeploymentData, DevRange, Device, DeviceMemory,
    DeviceOpenRefused, DeviceRecords, DeviceStream, Drained, EagerBackend, EagerOpener, Fault,
    FaultKind, FaultOrigin, Grants, HoldsDone, HoldsSubmitted, HostExecPermit, HostReadPermit,
    JoinedCommunicators, LaunchData, Log, MarkPermit, MarkUnusable, MaybeRunning, NamedDigest,
    NamedGroup, NoComm, OpensEager, PackIn, RegisteredDevice, ResolvedWord, ServedTarget,
    SharesCompletion, Submitted, TargetRefused, Waits, held_of, observe_done, parts_refusal,
    record_grant, record_op, record_saw, resolve,
};
use coral::spec::run::EventRef;
use std::ops::Range;
use vstd::prelude::{Ghost, Seq, Tracked};

/// The digest of the copy between the host's memory and the device's.
pub const COPY: [u8; 32] = *b"external.session/copy\0\0\0\0\0\0\0\0\0\0\0";

/// The device's first address, and the first of the host's memory that it gives out.
const FIRST: u64 = 1 << 20;
const HOST_FIRST: u64 = 1 << 40;

/// The most bytes that the device has.
const MOST: usize = 1 << 28;

/// A launch of a code that the device lacks, or with an argument that is no address of it and no
/// number.
pub const NOT_ITS_LAUNCH: &str = "a launch that no kernel of this device takes";
/// Work outside the device's memory.
pub const OUTSIDE: &str = "an address outside this device's memory";
/// The device has no more memory.
pub const FULL: &str = "this device has no more memory";
/// Work for a handle that has ended.
pub const ENDED: &str = "work for a device that was given up";

/// The device's memory: one list of bytes, which only grows.
#[derive(Clone, Default)]
pub struct Memory(Vec<u8>);

impl Memory {
    /// `len` more bytes, all 0, from a multiple of 256 on.
    fn more(&mut self, len: u64) -> Option<u64> {
        let at = self.0.len().next_multiple_of(256);
        let end = at
            .checked_add(usize::try_from(len).ok()?)
            .filter(|end| *end <= MOST)?;
        self.0.resize(end, 0);
        Some(FIRST + at as u64)
    }

    fn place(&self, at: u64, len: usize) -> Option<Range<usize>> {
        let from = usize::try_from(at.checked_sub(FIRST)?).ok()?;
        let to = from.checked_add(len)?;
        (to <= self.0.len()).then_some(from..to)
    }

    /// The `len` bytes at address `at`.
    pub fn read(&self, at: u64, len: usize) -> Option<&[u8]> {
        self.0.get(self.place(at, len)?)
    }

    /// Stores `bytes` at address `at`.
    pub fn write(&mut self, at: u64, bytes: &[u8]) -> Option<()> {
        let place = self.place(at, bytes.len())?;
        self.0[place].copy_from_slice(bytes);
        Some(())
    }
}

/// The open device.
pub struct Small {
    row: u64,
    memory: Memory,
    /// The first byte of the host's memory that nobody has.
    host: u64,
    lookup: Work,
    attend: Work,
    usable: bool,
    log: Log,
    captures: Captures,
    grants: Grants,
    in_flight: MaybeRunning,
}

/// A block of the host's memory.
pub struct Slot {
    range: DevRange,
    bytes: Vec<u8>,
}

/// What a call gives that has run: the slot that it used.
pub struct Ticket(Option<Slot>);

/// That a call has run. It has no value outside a proof.
pub struct Finished;

/// One launch, with its rows and arguments.
#[derive(Clone)]
struct Call {
    work: Work,
    rows: usize,
    args: Vec<u64>,
}

/// The launches of one event.
pub struct Packed(Vec<Call>);

impl HoldsSubmitted for Ticket {
    fn held(&self) -> Tracked<&Submitted> {
        Tracked::assume_new()
    }
}

impl HoldsDone for Finished {}

impl SharesCompletion for Finished {}

fn refused(kind: FaultKind, reason: &'static str) -> Fault {
    Fault::ours(kind, FaultOrigin::Backend, reason, None)
}

impl Small {
    fn ready(&self) -> Result<(), Fault> {
        if self.usable {
            Ok(())
        } else {
            Err(refused(FaultKind::NotEnqueued, ENDED))
        }
    }

    /// Runs `work` on the memory, whole or not at all, and writes down that it was handed over.
    fn run(
        &mut self,
        work: impl FnOnce(&mut Memory) -> Option<()>,
        (stream, at): (u32, Ghost<EventRef>),
        waits: &Waits<'_, Self>,
        record: bool,
    ) -> Result<(), Fault> {
        self.ready()?;
        let mut memory = self.memory.clone();
        work(&mut memory).ok_or_else(|| refused(FaultKind::NotEnqueued, OUTSIDE))?;
        self.memory = memory;
        let held = held_of(waits.device, &waits.host, waits.sid);
        let _token = record_op(
            &mut self.log,
            at,
            stream,
            Ghost::assume_new(),
            Ghost::assume_new(),
            held,
            record,
        );
        Ok(())
    }
}

impl Device for Small {
    type Ticket = Ticket;
    type Completed = Finished;
    type Packed = Packed;
    type Slot = Slot;

    fn opened(&self) {}

    fn device_id(&self) -> u64 {
        self.row
    }

    fn copy_digest() -> Vec<u8> {
        COPY.to_vec()
    }
}

impl DeviceRecords for Small {
    fn records(&self) -> BorrowedRecords<'_> {
        BorrowedRecords::of(
            &self.log,
            &self.captures,
            &self.grants,
            &self.in_flight,
            Ghost::assume_new(),
        )
    }
}

impl DeviceMemory for Small {
    fn alloc(&mut self, _permit: AllocPermit<'_>, len: u64) -> Result<DevRange, Fault> {
        let Some(base) = self.memory.more(len) else {
            self.usable = false;
            return Err(refused(FaultKind::Device, FULL));
        };
        let gave = record_grant(&mut self.grants, base, len);
        self.grants.keep(gave);
        Ok(DevRange::new(self.row, base, len))
    }

    fn alloc_slot(
        &mut self,
        _permit: AllocPermit<'_>,
        host: u64,
        len: u64,
        _one_copy: bool,
    ) -> Result<Slot, Fault> {
        let end = self
            .host
            .checked_add(len)
            .and_then(|end| end.checked_next_multiple_of(256));
        let (Some(end), Ok(size)) = (end, usize::try_from(len)) else {
            self.usable = false;
            return Err(refused(FaultKind::Device, FULL));
        };
        let base = std::mem::replace(&mut self.host, end);
        Ok(Slot {
            range: DevRange::new(host, base, len),
            bytes: vec![0; size],
        })
    }

    fn free_slot(&mut self, _s: Slot) {}

    fn fill_slot<'a>(_permit: HostExecPermit<'a>, s: &'a mut Slot, bytes: &[u8]) {
        s.bytes.copy_from_slice(bytes);
    }

    fn slot_read<'a>(_permit: HostReadPermit<'a>, s: &'a Slot) -> Vec<u8> {
        s.bytes.clone()
    }

    fn slot_range(s: &Slot) -> DevRange {
        s.range
    }
}

impl DeviceStream for Small {
    fn pack(&mut self, x: &PackIn<'_>) -> Result<Packed, Fault> {
        let none = JoinedCommunicators::none();
        if parts_refusal(x.launches, self.row, &none).is_some() {
            return Err(refused(FaultKind::NotEnqueued, NOT_ITS_LAUNCH));
        }
        let resolved = resolve(x, self.row, &none).map_err(|u| u.fault())?;
        let call = |code: &[u8], words: &[ResolvedWord], grid: &[u32]| {
            let mut listed = works().filter(|(digest, _)| digest[..] == *code);
            let (digest, work) = listed.next()?;
            let work = if digest == Kernel::Lookup.digest() {
                self.lookup
            } else if digest == PageKernel::Attend.digest() {
                self.attend
            } else {
                work
            };
            let arg = |w: &ResolvedWord| match w {
                ResolvedWord::Ptr { device, offset } if *device == self.row => Some(*offset),
                ResolvedWord::Scalar { value, .. } => u64::try_from(*value).ok(),
                _ => None,
            };
            let rows = usize::try_from(*grid.first()?).ok()?;
            Some(Call {
                work,
                rows,
                args: words.iter().map(arg).collect::<Option<_>>()?,
            })
        };
        let calls = resolved
            .iter()
            .map(|r| call(&r.code, &r.words, &r.grid))
            .collect::<Option<_>>();
        calls
            .map(Packed)
            .ok_or_else(|| refused(FaultKind::NotEnqueued, NOT_ITS_LAUNCH))
    }

    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &Packed,
        waits: &Waits<'_, Self>,
        record: bool,
    ) -> Result<Option<Ticket>, Fault> {
        let all = |m: &mut Memory| op.0.iter().try_for_each(|c| (c.work)(c.rows, &c.args, m));
        self.run(all, (stream, at), waits, record)?;
        Ok(record.then_some(Ticket(None)))
    }

    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: Slot,
        dst: &DevRange,
        waits: &Waits<'_, Self>,
    ) -> Result<Ticket, (Fault, Option<Slot>)> {
        match self.run(
            |m| m.write(dst.base_addr(), &slot.bytes),
            (stream, at),
            waits,
            true,
        ) {
            Ok(()) => Ok(Ticket(Some(slot))),
            Err(f) => Err((f, Some(slot))),
        }
    }

    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        mut slot: Slot,
        waits: &Waits<'_, Self>,
    ) -> Result<Ticket, (Fault, Option<Slot>)> {
        let bytes = &mut slot.bytes;
        let copy = |m: &mut Memory| {
            let long = bytes.len();
            bytes.copy_from_slice(m.read(src.base_addr(), long)?);
            Some(())
        };
        match self.run(copy, (stream, at), waits, true) {
            Ok(()) => Ok(Ticket(Some(slot))),
            Err(f) => Err((f, Some(slot))),
        }
    }

    fn saw(&mut self, _done: Tracked<Seq<&Finished>>) {
        record_saw(&mut self.log, Tracked::assume_new());
    }

    /// Its work ran before it had a ticket.
    fn host_wait(&mut self, t: &Ticket) -> Result<Tracked<Finished>, Fault> {
        let _done = observe_done(&self.log, t.held());
        Ok(Tracked::assume_new())
    }

    fn host_query(&mut self, t: &Ticket) -> Result<Option<Tracked<Finished>>, Fault> {
        self.host_wait(t).map(Some)
    }

    fn no_abort_yet(&self) -> Result<(), Fault> {
        Ok(())
    }

    fn recycle_event(&mut self, t: Ticket, _c: Tracked<&Finished>) -> Option<Slot> {
        t.0
    }

    fn drain(&mut self) -> Result<Drained, Fault> {
        Ok(Drained::Clean)
    }

    fn close(self) -> Result<(), Fault> {
        Ok(())
    }

    /// Nothing runs any more when a call has returned, so nothing may still touch what goes here.
    fn abandon(self) {}
}

impl MarkUnusable for Small {
    fn mark_unusable(&mut self, _permit: MarkPermit<'_, Self>) {
        self.usable = false;
    }
}

/// The device, ready to open.
pub struct Opens {
    lookup: Work,
    attend: Work,
}

impl OpensEager for Opens {
    type D = Small;

    fn target(&self) -> String {
        TARGET.to_string()
    }

    fn close(self) -> Result<(), Fault> {
        Ok(())
    }

    fn open(
        self,
        registered: RegisteredDevice<EagerBackend<Small>>,
    ) -> Result<Small, DeviceOpenRefused> {
        let (registration, _host) = registered.into_registration();
        let row = registration.device_id();
        let (log, captures, grants, in_flight) = registration.into_records();
        let (memory, host) = (Memory::default(), HOST_FIRST);
        Ok(Small {
            row,
            memory,
            host,
            lookup: self.lookup,
            attend: self.attend,
            usable: true,
            log,
            captures,
            grants,
            in_flight,
        })
    }
}

/// **The device as a session's start takes it**: one of it, which needs no file.
pub struct OneSmall {
    /// What its look-up does. A test plants a fault here.
    pub lookup: Work,
}

impl ServedTarget for OneSmall {
    type B = EagerBackend<Small>;
    type Comm = NoComm;
    type Opener = EagerOpener<Opens>;
    type Join = ();
    type Files = ();

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<((), Vec<NamedDigest>), TargetRefused> {
        one_device(&given, at)
    }

    fn openers(
        &self,
        (): (),
        _: &DeploymentData,
        _: &[u32],
        _: u32,
    ) -> Result<Vec<EagerOpener<Opens>>, TargetRefused> {
        Ok(vec![EagerOpener {
            opener: Opens {
                lookup: self.lookup,
                attend: PageKernel::Attend.work(),
            },
        }])
    }

    fn has_code(_: &EagerBackend<Small>, l: &LaunchData) -> bool {
        works().any(|(digest, _)| digest[..] == l.digest[..])
    }
}

/// What [`ServedTarget::check`] says of this device.
fn one_device(given: &[NamedGroup], at: &[u32]) -> Result<((), Vec<NamedDigest>), TargetRefused> {
    if given.is_empty() && at == [0] {
        Ok(((), vec![]))
    } else {
        Err(TargetRefused::Device {
            why: "there is one device, and it needs no file".into(),
            held: None,
        })
    }
}

/// **The device with an attention of the caller's own**, for an example whose attention takes one
/// table more.
pub struct OneWithAttention {
    /// What its attention does.
    pub attend: Work,
}

impl ServedTarget for OneWithAttention {
    type B = EagerBackend<Small>;
    type Comm = NoComm;
    type Opener = EagerOpener<Opens>;
    type Join = ();
    type Files = ();

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<((), Vec<NamedDigest>), TargetRefused> {
        one_device(&given, at)
    }

    fn openers(
        &self,
        (): (),
        _: &DeploymentData,
        _: &[u32],
        _: u32,
    ) -> Result<Vec<EagerOpener<Opens>>, TargetRefused> {
        Ok(vec![EagerOpener {
            opener: Opens {
                lookup: Kernel::Lookup.work(),
                attend: self.attend,
            },
        }])
    }

    fn has_code(_: &EagerBackend<Small>, l: &LaunchData) -> bool {
        works().any(|(digest, _)| digest[..] == l.digest[..])
    }
}
