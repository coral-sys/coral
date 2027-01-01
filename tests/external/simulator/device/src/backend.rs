//! **The machine's devices behind Coral's backend traits, in plain Rust.** Verus does not read this
//! file. The trust that a proved backend would have to name is here in the open:
//!
//! - each `record_...` and `observe_done` says something of the device that no proof can know ("it
//!   took this call", "this work is done"). The contracts say when each may be called, and here
//!   only this file's author says that it is called then;
//! - `Ghost::assume_new` stands where a proved backend has to say, for the log, what the device
//!   received. The tokens are the real ones, that the record functions gave
//!   ([`external_simulator_client::tokens`]).
//!
//! The refusals are made at run time, so they hold for a plain caller too. Each has a name, below.
//! The machine takes a call whole or not at all, so no call is ever half taken
//! (`FaultKind::MaybeEnqueued`), and `record_in_flight` has nothing to say.
use crate::kernels::{COPY, KERNELS};
use crate::machine::{Call, Machine, NOTHING, PAST_BUFFER, QUEUES, Work};
use coral_runtime_plugin::plugin::arena::AllocPermit;
use coral_runtime_plugin::plugin::backend::{
    place_at, DevRange, Device, DeviceMemory, DeviceStream, Drained, Fault, FaultKind, FaultOrigin,
    PackIn, Waits,
};
use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
use coral_runtime_plugin::plugin::held::{held_of, HoldsSubmitted};
use coral_runtime_plugin::plugin::joined::{parts_refusal, JoinedCommunicators};
use coral_runtime_plugin::plugin::open::{RegisteredDevice, DeviceOpenRefused};
use coral_runtime_plugin::plugin::records::{DeviceRecords, BorrowedRecords};
use coral_runtime_plugin::plugin::resolve::resolve;
use coral_runtime_submission::grants::record::record_grant;
use coral_runtime_submission::grants::Grants;
use coral_runtime_submission::in_flight::MaybeRunning;
use coral_runtime_submission::tokens::{observe_done, record_op, record_saw, Captures, Log, Submitted};
use coral_spec::execution::run::EventRef;
use coral_runtime_plugin::plugin::eager::{EagerBackend, MarkPermit, MarkUnusable, OpensEager};
use external_simulator_client::tokens::{lent, Finished, Token};
use std::sync::atomic::{AtomicU64, Ordering};
use vstd::prelude::{Ghost, Seq, Tracked};

/// The device's target, as a deployment's table of devices spells it.
pub const TARGET: &str = "external:simulator";

/// Why an opener's device did not open: the machine has none of that number, or a session has it.
pub const NOT_FREE: i32 = -1;

/// The driver's code in the fault of a device that stands still ([`Machine::hang`]). The simulator
/// has no time limit: a wait for such a device fails at once.
pub const HUNG: i32 = 700;

/// A packed launch, a slot or a ticket of another handle.
pub const OTHER_HANDLE: &str = "a packed launch, a slot or a ticket of another handle";
/// A wait for work of another session.
pub const OTHER_SESSION: &str = "a wait on a ticket of another session";
/// Work for a handle that is closed to it after a fault.
pub const DEAD: &str = "work for a device that failed before";
/// A queue that the device lacks.
pub const NO_QUEUE: &str = "a queue that this device has not";
/// A copy whose device range is of another device.
pub const OTHER_ROW: &str = "a copy whose device range is of another device";
/// A copy whose two sides differ in length.
pub const OTHER_LENGTH: &str = "a copy whose two sides differ in length";
/// A launch on a communicator.
pub const NO_GROUP: &str = "a launch on a communicator, which this device never joins";
/// An allocation that the device cannot give.
pub const OUT_OF_MEMORY: &str = "an allocation that this device cannot give";

/// The number of the next handle of this process: no two handles have one number, whatever their
/// sessions, so a ticket, a slot or a packed launch of another handle is told apart.
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(0);

/// A handle, as a value: the device's row and the handle's own number. The session has no value at
/// run time.
type On = (u64, u64);

/// A call that was refused before anything was handed over.
fn refused(origin: FaultOrigin, reason: &'static str) -> Fault {
    Fault::ours(FaultKind::NotEnqueued, origin, reason, None)
}

/// The handle of one device of a [`Machine`].
pub struct Simulator {
    machine: Machine,
    /// The device's number in the machine.
    device: usize,
    on: On,
    usable: bool,
    log: Log,
    captures: Captures,
    grants: Grants,
    in_flight: MaybeRunning,
}

/// What a call that was handed over gives: the step it is, and the slot that the step still uses.
pub struct Ticket {
    machine: Machine,
    step: usize,
    on: On,
    slot: Option<Slot>,
    token: Token,
}

/// The launches of one event, checked.
pub struct Packed {
    calls: Vec<Call>,
    on: On,
}

/// A block of the host's pinned memory. Its bytes are in the machine, where a step reads or writes
/// them when it runs.
pub struct Slot {
    machine: Machine,
    /// The device that gave it, by its number in the machine.
    device: usize,
    range: DevRange,
    on: On,
}

/// The simulator as a session has it: a whole backend, without graphs and communicators.
pub type Whole = EagerBackend<Simulator>;

/// **A dropped slot's memory comes back when its device closes**, as a vendor's pinned memory does,
/// and never once the device was given up.
impl Drop for Slot {
    fn drop(&mut self) {
        self.machine.slot_dropped(self.device);
    }
}

impl HoldsSubmitted for Ticket {
    fn held(&self) -> Tracked<&Submitted> {
        self.token.held()
    }
}

impl Simulator {
    /// Whether the device holds the kernel of digest `code`.
    pub fn has_kernel(&self, code: &[u8]) -> bool {
        KERNELS.iter().any(|k| k.digest == code)
    }

    /// The steps that `waits` names, for queue `queue`, or why the device refuses the call.
    fn admitted(&self, queue: u32, waits: &Waits<'_, Self>) -> Result<Vec<usize>, Fault> {
        if !self.usable {
            return Err(refused(FaultOrigin::Contract, DEAD));
        }
        if queue >= QUEUES {
            return Err(refused(FaultOrigin::Backend, NO_QUEUE));
        }
        if !waits.device.iter().all(|t| t.machine.is(&self.machine)) {
            return Err(refused(FaultOrigin::Contract, OTHER_SESSION));
        }
        Ok(waits.device.iter().map(|t| t.step).collect())
    }

    /// Hands `work` over to a queue, after some steps, and right after that writes the one entry
    /// that says so. A ticket exactly when `record`; `slot` is the slot that the work uses.
    fn submit(
        &mut self,
        (queue, after): (u32, Vec<usize>),
        work: Work,
        slot: Option<Slot>,
        at: Ghost<EventRef>,
        waits: &Waits<'_, Self>,
        record: bool,
    ) -> Option<Ticket> {
        let step = self.machine.hand_over(self.device, queue, after, work);
        let step = step.unwrap_or_else(|| unreachable!("each ticket names a step of this machine"));
        let held = held_of(waits.device, &waits.host, waits.sid);
        let given = record_op(
            &mut self.log,
            at,
            queue,
            Ghost::assume_new(),
            Ghost::assume_new(),
            held,
            record,
        );
        record.then(|| Ticket {
            machine: self.machine.clone(),
            step,
            on: self.on,
            slot,
            token: Token::given(given),
        })
    }

    /// An upload (`up`) or a readback of `range` through `slot`.
    fn copy(
        &mut self,
        up: bool,
        queue: u32,
        at: Ghost<EventRef>,
        slot: Slot,
        range: &DevRange,
        waits: &Waits<'_, Self>,
    ) -> Result<Ticket, (Fault, Option<Slot>)> {
        let (contract, own) = (FaultOrigin::Contract, FaultOrigin::Backend);
        let len = range.length() as usize;
        let wrong = if slot.on != self.on {
            Some((contract, OTHER_HANDLE))
        } else if range.device_id() != self.on.0 {
            Some((contract, OTHER_ROW))
        } else if slot.range.length() != range.length() {
            Some((contract, OTHER_LENGTH))
        } else if len == 0 {
            Some((contract, NOTHING))
        } else if !self.machine.has(self.device, range.base_addr(), len) {
            Some((own, PAST_BUFFER))
        } else {
            None
        };
        if let Some((origin, reason)) = wrong {
            return Err((refused(origin, reason), Some(slot)));
        }
        let after = match self.admitted(queue, waits) {
            Ok(after) => after,
            Err(f) => return Err((f, Some(slot))),
        };
        let work = Work::Copy {
            to_device: up,
            host: slot.range.base_addr(),
            device: range.base_addr(),
            len,
        };
        let ticket = self.submit((queue, after), work, Some(slot), at, waits, true);
        Ok(ticket.unwrap_or_else(|| unreachable!("a copy always has a ticket")))
    }

    /// A ticket of another handle: the handle is not usable after it, as the contract of a failed
    /// wait says.
    fn not_mine(&mut self) -> Fault {
        self.usable = false;
        Fault::ours(FaultKind::Device, FaultOrigin::Contract, OTHER_HANDLE, None)
    }
}

impl Device for Simulator {
    type Ticket = Ticket;
    type Completed = Finished;
    type Packed = Packed;
    type Slot = Slot;

    fn opened(&self) {}

    fn device_id(&self) -> u64 {
        self.on.0
    }

    fn copy_digest() -> Vec<u8> {
        COPY.to_vec()
    }
}

impl DeviceRecords for Simulator {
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

impl DeviceMemory for Simulator {
    /// That the address is a multiple of 256 and the block apart from all others is what
    /// `Memory::alloc` is proved to give.
    fn alloc(&mut self, _permit: AllocPermit<'_>, len: u64) -> Result<DevRange, Fault> {
        let Some(base) = self.machine.alloc(self.device, len) else {
            self.usable = false;
            return Err(Fault::ours(
                FaultKind::Device,
                FaultOrigin::Backend,
                OUT_OF_MEMORY,
                None,
            ));
        };
        let gave = record_grant(&mut self.grants, base, len);
        self.grants.keep(gave);
        Ok(DevRange::new(self.on.0, base, len))
    }

    /// A slot for one copy keeps its bytes behind the copy, like every other: the machine's memory
    /// is this process's own.
    fn alloc_slot(
        &mut self,
        _permit: AllocPermit<'_>,
        host: u64,
        len: u64,
        _one_copy: bool,
    ) -> Result<Slot, Fault> {
        let Some(base) = self.machine.host_alloc(len) else {
            self.usable = false;
            return Err(Fault::ours(
                FaultKind::Device,
                FaultOrigin::Backend,
                OUT_OF_MEMORY,
                None,
            ));
        };
        Ok(Slot {
            machine: self.machine.clone(),
            device: self.device,
            range: DevRange::new(host, base, len),
            on: self.on,
        })
    }

    /// The block stays in the machine and is never given again.
    fn free_slot(&mut self, _s: Slot) {}

    fn fill_slot<'a>(_permit: HostExecPermit<'a>, s: &'a mut Slot, bytes: &[u8]) {
        assert!(
            s.machine.host_write(s.range.base_addr(), bytes),
            "a fill as long as its slot"
        );
    }

    fn slot_read<'a>(_permit: HostReadPermit<'a>, s: &'a Slot) -> Vec<u8> {
        let bytes = s
            .machine
            .host_read(s.range.base_addr(), s.range.length() as usize);
        bytes.unwrap_or_else(|| unreachable!("a slot is a block of the host's memory"))
    }

    fn slot_range(s: &Slot) -> DevRange {
        s.range
    }
}

impl DeviceStream for Simulator {
    fn pack(&mut self, x: &PackIn<'_>) -> Result<Packed, Fault> {
        let none = JoinedCommunicators::none();
        let row = self.on.0;
        let not_packed =
            |origin, reason, at| Fault::ours(FaultKind::NotEnqueued, origin, reason, place_at(at));
        if let Some((_, at)) = parts_refusal(x.launches, row, &none) {
            return Err(not_packed(FaultOrigin::Contract, NO_GROUP, at));
        }
        let resolved = resolve(x, row, &none).map_err(|u| u.fault())?;
        // `resolve` keeps the launches of this device alone; a refusal names the launch by its
        // place among all.
        let places = x
            .launches
            .iter()
            .enumerate()
            .filter(|(_, l)| l.device == row)
            .map(|(at, _)| at);
        let mut calls = Vec::with_capacity(resolved.len());
        for (r, at) in resolved.iter().zip(places) {
            let call = self.machine.call_of(self.device, row, r);
            calls.push(call.map_err(|reason| not_packed(FaultOrigin::Backend, reason, at))?);
        }
        Ok(Packed { calls, on: self.on })
    }

    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &Packed,
        waits: &Waits<'_, Self>,
        record: bool,
    ) -> Result<Option<Ticket>, Fault> {
        if op.on != self.on {
            return Err(refused(FaultOrigin::Contract, OTHER_HANDLE));
        }
        let after = self.admitted(stream, waits)?;
        Ok(self.submit(
            (stream, after),
            Work::Launch(op.calls.clone()),
            None,
            at,
            waits,
            record,
        ))
    }

    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: Slot,
        dst: &DevRange,
        waits: &Waits<'_, Self>,
    ) -> Result<Ticket, (Fault, Option<Slot>)> {
        self.copy(true, stream, at, slot, dst, waits)
    }

    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: Slot,
        waits: &Waits<'_, Self>,
    ) -> Result<Ticket, (Fault, Option<Slot>)> {
        self.copy(false, stream, at, slot, src, waits)
    }

    fn saw(&mut self, done: Tracked<Seq<&Finished>>) {
        record_saw(&mut self.log, lent(done));
    }

    /// Runs steps until the ticket's has run, and only then says that it is done.
    fn host_wait(&mut self, t: &Ticket) -> Result<Tracked<Finished>, Fault> {
        if t.on != self.on {
            return Err(self.not_mine());
        }
        if !self.machine.run_to(t.step) {
            self.usable = false;
            return Err(Fault::driver(FaultKind::Device, HUNG));
        }
        Ok(Finished::seen(observe_done(&self.log, t.held())))
    }

    /// The device works while the host asks: one step for each question.
    fn host_query(&mut self, t: &Ticket) -> Result<Option<Tracked<Finished>>, Fault> {
        if t.on != self.on {
            return Err(self.not_mine());
        }
        self.machine.run_one();
        if !self.machine.has_run(t.step) {
            return Ok(None);
        }
        Ok(Some(Finished::seen(observe_done(&self.log, t.held()))))
    }

    /// No communicator is ever joined, so no abort begins.
    fn no_abort_yet(&self) -> Result<(), Fault> {
        Ok(())
    }

    fn recycle_event(&mut self, t: Ticket, _c: Tracked<&Finished>) -> Option<Slot> {
        t.slot
    }

    fn drain(&mut self) -> Result<Drained, Fault> {
        if !self.machine.run_all_of(self.device) {
            self.usable = false;
            return Err(Fault::driver(FaultKind::Device, HUNG));
        }
        Ok(Drained::Clean)
    }

    /// A last wait, and then all that the handle has comes back. A device that does not come to
    /// rest is given up, as the contract says.
    fn close(mut self) -> Result<(), Fault> {
        let rest = self.drain().map(|_| ());
        match rest {
            Ok(()) => self.machine.closed(self.device),
            Err(_) => self.machine.mark_given_up(self.device),
        }
        rest
    }

    /// It waits for nothing, and nothing comes back: not the memory, and no slot that is dropped
    /// later.
    fn abandon(self) {
        self.machine.mark_given_up(self.device);
    }
}

/// The handle takes no more work. What was handed over stays pending and may still run. This device
/// can join nothing, so there is nothing to check.
impl MarkUnusable for Simulator {
    fn mark_unusable(&mut self, _permit: MarkPermit<'_, Self>) {
        self.usable = false;
    }
}

/// **One device of a machine, ready to open.**
pub struct Opener {
    /// The machine.
    pub machine: Machine,
    /// The device's number in it.
    pub device: usize,
}

impl OpensEager for Opener {
    type D = Simulator;

    fn target(&self) -> String {
        TARGET.to_string()
    }

    fn close(self) -> Result<(), Fault> {
        Ok(())
    }

    /// `registered` gives the handle its log and its other records. Only Coral's start makes a
    /// `RegisteredDevice`, so a handle exists only for a row that was checked.
    fn open(self, registered: RegisteredDevice<Whole>) -> Result<Simulator, DeviceOpenRefused> {
        if !self.machine.take(self.device) {
            return Err(DeviceOpenRefused {
                code: NOT_FREE,
                file: None,
                held: None,
            });
        }
        let (registration, _home) = registered.into_registration();
        let on = (
            registration.device_id(),
            NEXT_HANDLE.fetch_add(1, Ordering::Relaxed),
        );
        let (log, captures, grants, in_flight) = registration.into_records();
        let Opener { machine, device } = self;
        Ok(Simulator {
            machine,
            device,
            on,
            usable: true,
            log,
            captures,
            grants,
            in_flight,
        })
    }
}
