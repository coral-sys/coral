//! The machine: some devices, each with a memory of its own, the pinned memory of their host, and
//! the work that was handed over. All its bytes are in the proved [`Memory`], and what may run next
//! is what the proved [`Queues`] say. The machine only picks among them.
use crate::kernels::{KERNELS, Kind};
use coral_runtime_plugin::plugin::resolve::{ResolvedCall, ResolvedWord};
use external_simulator_client::memory::Memory;
use external_simulator_client::order::Queues;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The queues that each device has.
pub const QUEUES: u32 = 4;

/// A launch whose digest no kernel of the device has.
pub const UNKNOWN_KERNEL: &str = "a launch whose digest no kernel of this device has";
/// A launch with more or fewer arguments than its kernel takes.
pub const WRONG_COUNT: &str = "a launch with another number of arguments than its kernel takes";
/// An argument of another kind, or a number that is no 32-bit word.
pub const WRONG_KIND: &str = "an argument of another kind than its kernel takes";
/// A launch with a grid or a block.
pub const NO_GRID: &str = "a launch with a grid or a block, which this device has not";
/// A pointer into another device's memory.
pub const OTHER_DEVICE: &str = "a pointer into the memory of another device";
/// An array that is not inside one block.
pub const PAST_BUFFER: &str = "a pointer past its buffer";
/// Work of no word or no byte.
pub const NOTHING: &str = "work that does nothing";

/// One kernel launch with checked arguments.
#[derive(Clone)]
pub struct Call {
    kernel: usize,
    args: Vec<u64>,
}

/// What one step does on its device.
pub(crate) enum Work {
    /// The launches of one event, in order.
    Launch(Vec<Call>),
    /// A copy between the host's memory and the device's, each named by the address of its first
    /// byte.
    Copy {
        to_device: bool,
        host: u64,
        device: u64,
        len: usize,
    },
}

/// How a device's handle ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum End {
    /// It did not.
    Open,
    /// It closed at rest, and what it had came back.
    Closed,
    /// It was given up: nothing of it ever comes back.
    GivenUp,
}

/// One device: its memory, and what became of it.
struct Device {
    memory: Memory,
    /// Whether a session has it.
    taken: bool,
    /// Whether it stands still: none of its steps runs any more.
    hung: bool,
    end: End,
    /// The slots that were dropped while it was open: they come back when it closes.
    waiting: usize,
    /// What came back: its memory as one, and each slot.
    freed: usize,
}

struct Inner {
    devices: Vec<Device>,
    host: Memory,
    queues: Queues,
    /// Each step's device and work, by the step's number in `queues`.
    work: Vec<(usize, Work)>,
    /// The steps that ran, in the order they ran.
    ran: Vec<usize>,
    seed: u64,
}

/// **A machine of some devices, shared by all that name it.** One machine serves one session.
#[derive(Clone)]
pub struct Machine(Arc<Mutex<Inner>>);

impl Machine {
    /// A machine of `devices` devices, whose order of work `seed` picks.
    pub fn of(devices: usize, seed: u64) -> Machine {
        let devices = (0..devices)
            .map(|_| Device {
                memory: Memory::empty(),
                taken: false,
                hung: false,
                end: End::Open,
                waiting: 0,
                freed: 0,
            })
            .collect();
        let (host, queues) = (Memory::empty(), Queues::empty());
        Machine(Arc::new(Mutex::new(Inner {
            devices,
            host,
            queues,
            work: vec![],
            ran: vec![],
            seed,
        })))
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether both names are of one machine.
    pub(crate) fn is(&self, other: &Machine) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// The steps that ran so far, in the order they ran, each by its place among all that were
    /// handed over.
    pub fn ran(&self) -> Vec<usize> {
        self.lock().ran.clone()
    }

    /// How many steps were handed over.
    pub fn handed_over(&self) -> usize {
        self.lock().work.len()
    }

    /// Device `device` stands still from here on: nothing that was handed to it runs any more, and
    /// a wait for it fails at once.
    pub fn hang(&self, device: usize) {
        self.lock().devices[device].hung = true;
    }

    fn is_hung(&self, device: usize) -> bool {
        self.lock().devices[device].hung
    }

    /// How many things of device `device` came back: its memory, and each slot.
    pub fn freed(&self, device: usize) -> usize {
        self.lock().devices[device].freed
    }

    /// A slot of the device was dropped.
    pub(crate) fn slot_dropped(&self, device: usize) {
        let d = &mut self.lock().devices[device];
        match d.end {
            End::Open => d.waiting += 1,
            End::Closed => d.freed += 1,
            End::GivenUp => {}
        }
    }

    /// The device came to rest and its handle closed: its memory comes back, and each slot that
    /// waited.
    pub(crate) fn closed(&self, device: usize) {
        let d = &mut self.lock().devices[device];
        (d.end, d.freed, d.waiting) = (End::Closed, d.freed + d.waiting + 1, 0);
    }

    /// The handle was given up.
    pub(crate) fn mark_given_up(&self, device: usize) {
        self.lock().devices[device].end = End::GivenUp;
    }

    /// Takes device `device` for a session. `false`: there is none, or it was taken before.
    pub(crate) fn take(&self, device: usize) -> bool {
        self.lock()
            .devices
            .get_mut(device)
            .is_some_and(|d| !std::mem::replace(&mut d.taken, true))
    }

    /// A block of `len` zeros in the device's memory.
    pub(crate) fn alloc(&self, device: usize, len: u64) -> Option<u64> {
        self.lock().devices[device].memory.alloc(len)
    }

    /// A block of `len` zeros in the host's memory.
    pub(crate) fn host_alloc(&self, len: u64) -> Option<u64> {
        self.lock().host.alloc(len)
    }

    /// Whether one block of the device holds `[at, at + len)`.
    pub(crate) fn has(&self, device: usize, at: u64, len: usize) -> bool {
        self.lock().devices[device].memory.has(at, len)
    }

    /// The host writes its own memory.
    pub(crate) fn host_write(&self, at: u64, bytes: &[u8]) -> bool {
        self.lock().host.write(at, bytes)
    }

    /// The host reads its own memory.
    pub(crate) fn host_read(&self, at: u64, len: usize) -> Option<Vec<u8>> {
        self.lock().host.read(at, len)
    }

    /// The call that a launch resolved to, on device `device`, which is row `row` of the
    /// deployment; or why the device cannot take it.
    pub(crate) fn call_of(
        &self,
        device: usize,
        row: u64,
        r: &ResolvedCall,
    ) -> Result<Call, &'static str> {
        let kernel = KERNELS
            .iter()
            .position(|k| k.digest[..] == r.code[..])
            .ok_or(UNKNOWN_KERNEL)?;
        let kinds = KERNELS[kernel].kinds;
        if r.words.len() != kinds.len() {
            return Err(WRONG_COUNT);
        }
        if !r.grid.is_empty() || !r.block.is_empty() {
            return Err(NO_GRID);
        }
        let mut args = Vec::with_capacity(kinds.len());
        for (word, kind) in r.words.iter().zip(kinds) {
            args.push(match (word, kind) {
                (ResolvedWord::Ptr { device, offset }, Kind::Pointer) if *device == row => *offset,
                (ResolvedWord::Ptr { .. }, Kind::Pointer) => return Err(OTHER_DEVICE),
                (ResolvedWord::Scalar { value, width: 4 }, Kind::Count | Kind::Number) => {
                    u64::from(u32::try_from(*value).map_err(|_| WRONG_KIND)?)
                }
                _ => return Err(WRONG_KIND),
            });
        }
        let count: u64 = kinds
            .iter()
            .zip(&args)
            .filter(|(k, _)| **k == Kind::Count)
            .map(|(_, n)| n)
            .sum();
        if count == 0 {
            return Err(NOTHING);
        }
        let len = usize::try_from(4 * count).map_err(|_| PAST_BUFFER)?;
        let mut pointers = kinds
            .iter()
            .zip(&args)
            .filter(|(k, _)| **k == Kind::Pointer);
        if !pointers.all(|(_, at)| self.has(device, *at, len)) {
            return Err(PAST_BUFFER);
        }
        Ok(Call { kernel, args })
    }

    /// Hands `work` over to queue `queue` of device `device`, after the steps `after`: its number.
    /// Nothing of it runs yet.
    pub(crate) fn hand_over(
        &self,
        device: usize,
        queue: u32,
        after: Vec<usize>,
        work: Work,
    ) -> Option<usize> {
        let m = &mut *self.lock();
        let step = m.queues.submit(device as u32 * QUEUES + queue, after)?;
        m.work.push((device, work));
        Some(step)
    }

    /// Whether step `step` ran.
    pub(crate) fn has_run(&self, step: usize) -> bool {
        self.lock().queues.has_run(step)
    }

    /// **Runs one step**: any that may run now, as the seed picks, of a device that does not stand
    /// still. `false`: there is none.
    pub(crate) fn run_one(&self) -> bool {
        let m = &mut *self.lock();
        let mut ready = m.queues.ready();
        ready.retain(|step| !m.devices[m.work[*step].0].hung);
        if ready.is_empty() {
            return false;
        }
        let step = ready[(m.next_number() % ready.len() as u64) as usize];
        m.run(step);
        m.queues.mark(step);
        m.ran.push(step);
        true
    }

    /// Runs steps until step `step` has run. The proof of `Queues::ready` says that it comes to
    /// that, unless a device stands still: while one step has not run, some step can. `false`: it
    /// never will.
    pub(crate) fn run_to(&self, step: usize) -> bool {
        let device = self.lock().work[step].0;
        while !self.has_run(step) && !self.is_hung(device) && self.run_one() {}
        self.has_run(step)
    }

    /// Whether something that was handed to device `device` has not run.
    fn pending(&self, device: usize) -> bool {
        let m = self.lock();
        let mut steps = m.work.iter().enumerate();
        steps.any(|(i, w)| w.0 == device && !m.queues.has_run(i))
    }

    /// Runs steps until nothing that was handed to device `device` is pending. `false`: something
    /// always will be.
    pub(crate) fn run_all_of(&self, device: usize) -> bool {
        while self.pending(device) && !self.is_hung(device) && self.run_one() {}
        !self.pending(device)
    }
}

impl Inner {
    /// The next number of the seed's sequence (SplitMix64).
    fn next_number(&mut self) -> u64 {
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.seed ^ (self.seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// The work of one step. Its addresses were asked for before it was handed over, and no block
    /// is ever given back.
    fn run(&mut self, step: usize) {
        let (device, work) = &self.work[step];
        let memory = &mut self.devices[*device].memory;
        match work {
            Work::Launch(calls) => calls
                .iter()
                .for_each(|c| (KERNELS[c.kernel].run)(memory, &c.args)),
            Work::Copy {
                to_device,
                host,
                device,
                len,
            } => {
                let stored = if *to_device {
                    self.host
                        .read(*host, *len)
                        .is_some_and(|b| memory.write(*device, &b))
                } else {
                    memory
                        .read(*device, *len)
                        .is_some_and(|b| self.host.write(*host, &b))
                };
                assert!(stored, "the copy's addresses were asked for");
            }
        }
    }
}
