//! The CPU device (trust assumption `cpu-device`): device memory, the kernel table, and the one way
//! a CPU backend runs a kernel and gets its `Done`: `cpu_launch`, or `cpu_replay` for the calls a
//! graph kept (`cpu_capture`). The device plays the vendor's part for the tests and the CPU slice.
//! Both run their kernels on the submitting thread, then record exactly the calls they ran, so a
//! fault records nothing and gives no `Done`. Device memory is verified against exact specs; what
//! is assumed is only that the function registered under a digest ran to its return, touched only
//! the bytes of its contract, and that this is the whole effect of the call. The row says nothing
//! of the numbers that a kernel computes.
use coral_runtime_submission::grants::record::record_grant;
use coral_runtime_submission::grants::{Gave, Grants};
use coral_runtime_submission::tokens::{
    observe_done, record_capture, record_op, record_replay, Captures, Done, Held, Log, ReplayShape,
    Submitted,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{entry_dones, held_known, held_waits, recorded};
use coral_spec::execution::memory::Addr;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, Know, SessionId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_num, RecordedGraph, Sent, SlotWord, Submission};
use coral_spec::execution::run::EventRef;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// The first device address; allocations follow, each aligned to [`ALIGN`].
pub const BASE: u64 = 0x1_0000_0000;

/// The alignment of every allocation's first byte.
pub const ALIGN: u64 = 256;

/// The kind of one kernel argument, from its kinded `abi` line in the kernel manifest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArgKind {
    /// A device address of this device.
    Ptr,
    /// A value, little-endian, zero-extended to 64 bits.
    Scalar,
    /// A negative value, as its two's complement at the slot's width (4 or 8 bytes), zero-extended
    /// to 64 bits.
    Negative,
    /// A slot the plan states must be 0; its word is 0.
    Null,
}

/// One kernel argument: its kind, its word (a pointer: an address of this device; a scalar: its
/// value; a negative scalar: its two's complement at its width; null: 0) and the bytes a scalar is
/// passed in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KernelArg {
    /// What the slot holds.
    pub kind: ArgKind,
    /// The address or the value.
    pub word: u64,
    /// A scalar's width in bytes.
    pub width: u8,
}

/// A read or write outside every allocation (or one that would cross an allocation's end).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OutOfRange;

/// Why a launch did not run to its end.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunFault {
    /// No kernel of the table has the launch's digest.
    UnknownKernel,
    /// The kernel read or wrote outside every allocation.
    OutOfRange,
}

/// This device's memory: one byte array from its first address up, never past its limit, and the
/// allocations in it, in address order.
pub struct DeviceMem {
    bytes: Vec<u8>,
    allocs: Vec<(u64, u64)>,
    base: u64,
    limit: u64,
}

impl DeviceMem {
    /// The array fits below the limit and every allocation lies inside it. Every value of this type
    /// has it: the fields are private, and Verus checks it after each change to one.
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        &&& self.base + self.bytes@.len() <= self.limit
        &&& forall|i: int|
            0 <= i < self.allocs@.len() ==> self.base <= (#[trigger] self.allocs@[i]).0
                && self.allocs@[i].0 + self.allocs@[i].1 <= self.base + self.bytes@.len()
    }

    /// The first address.
    pub closed spec fn first(&self) -> nat {
        self.base as nat
    }

    /// The first address past the memory.
    pub closed spec fn limit(&self) -> nat {
        self.limit as nat
    }

    /// One allocation holds `[a, a + len)`.
    pub closed spec fn covers(&self, a: int, len: int) -> bool {
        exists|i: int|
            0 <= i < self.allocs@.len() && (#[trigger] self.allocs@[i]).0 <= a && a + len
                <= self.allocs@[i].0 + self.allocs@[i].1
    }

    /// The byte at device address `a`, if the array holds one.
    pub closed spec fn byte(&self, a: int) -> Option<u8> {
        if self.base <= a < self.base + self.bytes@.len() {
            Some(self.bytes@[a - self.base])
        } else {
            None
        }
    }

    /// A range one allocation holds lies inside the array.
    proof fn lemma_covers_in(&self, a: int, n: int)
        requires
            self.wf(),
            self.covers(a, n),
            0 <= n,
        ensures
            self.base <= a,
            a + n <= self.base + self.bytes@.len(),
    {
        let i = choose|i: int|
            0 <= i < self.allocs@.len() && (#[trigger] self.allocs@[i]).0 <= a && a + n
                <= self.allocs@[i].0 + self.allocs@[i].1;
        assert(self.base <= self.allocs@[i].0);
    }

    /// Allocations only grow: a range `m0` covers, `m1` covers.
    proof fn lemma_covers_kept(m0: &DeviceMem, m1: &DeviceMem, a: int, n: int)
        requires
            m0.allocs@.len() <= m1.allocs@.len(),
            forall|i: int| 0 <= i < m0.allocs@.len() ==> #[trigger] m1.allocs@[i] == m0.allocs@[i],
            m0.covers(a, n),
        ensures
            m1.covers(a, n),
    {
        let i = choose|i: int|
            0 <= i < m0.allocs@.len() && (#[trigger] m0.allocs@[i]).0 <= a && a + n
                <= m0.allocs@[i].0 + m0.allocs@[i].1;
        assert(m1.allocs@[i] == m0.allocs@[i]);
    }

    /// No allocation yet, from [`BASE`] up.
    #[allow(clippy::new_without_default, reason = "capability-hygiene forbids Default on a type with an invariant")]
    pub fn new() -> (m: DeviceMem)
        ensures
            forall|a: int| #[trigger] m.byte(a) is None,
            forall|a: int, n: int| !#[trigger] m.covers(a, n),
    {
        DeviceMem::new_in(BASE, u64::MAX - BASE)
    }

    /// No allocation yet, in the `size` bytes from `first`.
    pub fn new_in(first: u64, size: u64) -> (m: DeviceMem)
        requires
            first <= u64::MAX - size,
        ensures
            m.first() == first && m.limit() == first + size,
            forall|a: int| #[trigger] m.byte(a) is None,
            forall|a: int, n: int| !#[trigger] m.covers(a, n),
    {
        DeviceMem { bytes: Vec::new(), allocs: Vec::new(), base: first, limit: first + size }
    }

    /// The memory, moved out to change its fields; an empty one stays until the caller stores the
    /// changed value back.
    fn take(&mut self) -> (m: DeviceMem)
        ensures
            m == *old(self),
    {
        let mut m = DeviceMem::new();
        core::mem::swap(self, &mut m);
        m
    }

    /// A zeroed allocation of `len` bytes, aligned to [`ALIGN`]; its first byte's address. `None`
    /// when the address space is used up. Nothing held before changes.
    pub fn alloc(&mut self, len: usize) -> (r: Option<u64>)
        ensures
            r matches Some(b) ==> final(self).covers(b as int, len as int) && forall|a: int|
                b <= a < b + len ==> old(self).byte(a) is None && #[trigger] final(self).byte(a)
                    == Some(0u8),
            forall|a: int| #[trigger]
                old(self).byte(a) is Some ==> final(self).byte(a) == old(self).byte(a),
            forall|a: int, n: int| #[trigger] old(self).covers(a, n) ==> final(self).covers(a, n),
            final(self).first() == old(self).first() && final(self).limit() == old(self).limit(),
            r matches Some(b) ==> old(self).first() <= b && b + len <= old(self).limit(),
    {
        proof {
            use_type_invariant(&*self);
        }
        let len = len as u64;
        let end = self.base + self.bytes.len() as u64;
        let rem = end % ALIGN;
        let pad = if rem == 0 {
            0
        } else {
            ALIGN - rem
        };
        if pad > self.limit - end || len > self.limit - (end + pad) {
            return None;
        }
        let start = end + pad;
        let total = pad + len;
        let m = self.take();
        let mut bytes = m.bytes;
        let mut allocs = m.allocs;
        let mut k: u64 = 0;
        while k < total
            invariant
                k <= total,
                bytes@.len() == old(self).bytes@.len() + k,
                forall|j: int|
                    0 <= j < old(self).bytes@.len() ==> #[trigger] bytes@[j] == old(self).bytes@[j],
                forall|j: int|
                    old(self).bytes@.len() <= j < bytes@.len() ==> #[trigger] bytes@[j] == 0u8,
            decreases total - k,
        {
            bytes.push(0);
            k += 1;
        }
        allocs.push((start, len));
        proof {
            assert forall|i: int| 0 <= i < allocs@.len() implies m.base <= (#[trigger] allocs@[i]).0
                && allocs@[i].0 + allocs@[i].1 <= m.base + bytes@.len() by {
                if i < allocs@.len() - 1 {
                    assert(allocs@[i] == old(self).allocs@[i]);
                }
            }
        }
        *self = DeviceMem { bytes, allocs, base: m.base, limit: m.limit };
        proof {
            assert(forall|i: int|
                0 <= i < old(self).allocs@.len() ==> #[trigger] self.allocs@[i] == old(
                    self,
                ).allocs@[i]);
            assert forall|a: int, n: int| #[trigger] old(self).covers(a, n) implies self.covers(
                a,
                n,
            ) by {
                DeviceMem::lemma_covers_kept(old(self), self, a, n);
            }
            let last = self.allocs@.len() - 1;
            assert(self.allocs@[last].0 <= start && start + len <= self.allocs@[last].0
                + self.allocs@[last].1);
        }
        Some(start)
    }

    /// Whether one allocation holds `[addr, addr + len)`.
    fn find(&self, addr: u64, len: u64) -> (r: bool)
        ensures
            r == self.covers(addr as int, len as int),
    {
        proof {
            use_type_invariant(self);
        }
        let mut i: usize = 0;
        while i < self.allocs.len()
            invariant
                self.wf(),
                0 <= i <= self.allocs@.len(),
                forall|j: int|
                    0 <= j < i ==> !((#[trigger] self.allocs@[j]).0 <= addr && addr + len
                        <= self.allocs@[j].0 + self.allocs@[j].1),
            decreases self.allocs@.len() - i,
        {
            let (b, l) = self.allocs[i];
            proof {
                assert(self.base <= self.allocs@[i as int].0 && self.allocs@[i as int].0
                    + self.allocs@[i as int].1 <= self.base + self.bytes@.len());
            }
            if b <= addr && len <= u64::MAX - addr && addr + len <= b + l {
                return true;
            }
            i += 1;
        }
        false
    }

    /// The `len` bytes at device address `addr`, all inside one allocation.
    pub fn read(&self, addr: u64, len: usize) -> (r: Result<Vec<u8>, OutOfRange>)
        ensures
            r is Err ==> !self.covers(addr as int, len as int),
            r matches Ok(v) ==> self.covers(addr as int, len as int) && v@.len() == len && forall|
                k: int,
            |
                0 <= k < len ==> #[trigger] self.byte(addr + k) == Some(v@[k]),
    {
        let len64 = len as u64;
        if !self.find(addr, len64) {
            return Err(OutOfRange);
        }
        proof {
            use_type_invariant(self);
            self.lemma_covers_in(addr as int, len as int);
        }
        let blen = self.bytes.len();
        assert(addr - self.base + len64 <= blen);
        let off = (addr - self.base) as usize;
        // One bulk copy: a push a byte was half the time of the tests that run a tiny model.
        let part = slice_subrange(self.bytes.as_slice(), off, off + len);
        let mut v: Vec<u8> = Vec::with_capacity(len);
        v.extend_from_slice(part);
        assert(v@ =~= part@);
        Ok(v)
    }

    /// Stores `bytes` at device address `addr`, all inside one allocation; nothing else changes.
    pub fn write(&mut self, addr: u64, bytes: &[u8]) -> (r: Result<(), OutOfRange>)
        ensures
            final(self).first() == old(self).first() && final(self).limit() == old(self).limit(),
            forall|a: int, n: int| #[trigger] final(self).covers(a, n) == old(self).covers(a, n),
            r is Err ==> !old(self).covers(addr as int, bytes@.len() as int) && forall|a: int|
             #[trigger]
                final(self).byte(a) == old(self).byte(a),
            r is Ok ==> old(self).covers(addr as int, bytes@.len() as int) && forall|a: int|
             #[trigger]
                final(self).byte(a) == if addr <= a < addr + bytes@.len() {
                    Some(bytes@[a - addr])
                } else {
                    old(self).byte(a)
                },
    {
        if !self.find(addr, bytes.len() as u64) {
            return Err(OutOfRange);
        }
        proof {
            use_type_invariant(&*self);
            self.lemma_covers_in(addr as int, bytes@.len() as int);
        }
        let blen = self.bytes.len();
        assert(addr - self.base + bytes@.len() <= blen);
        let off = (addr - self.base) as usize;
        let m = self.take();
        let mut held = m.bytes;
        let mut k: usize = 0;
        while k < bytes.len()
            invariant
                blen == held@.len(),
                blen == old(self).bytes@.len(),
                off + bytes@.len() <= blen,
                k <= bytes@.len(),
                forall|j: int|
                    0 <= j < held@.len() ==> #[trigger] held@[j] == if off <= j < off + k {
                        bytes@[j - off]
                    } else {
                        old(self).bytes@[j]
                    },
            decreases bytes@.len() - k,
        {
            held.set(off + k, bytes[k]);
            k += 1;
        }
        *self = DeviceMem { bytes: held, allocs: m.allocs, base: m.base, limit: m.limit };
        Ok(())
    }
}

/// The negative value whose two's complement at `width` bytes (4 or 8) is `word`.
// verus-lint: allow(no-new-open-spec): what the simulated device records, stated for the CPU backend
pub open spec fn negative_value(word: u64, width: u8) -> int {
    if width == 4 {
        word as int - 0x1_0000_0000
    } else {
        word as int - 0x1_0000_0000_0000_0000
    }
}

/// The word slot `a` gives on device `dev`.
// verus-lint: allow(no-new-open-spec): what the simulated device records, stated for the CPU backend
pub open spec fn slot_word(dev: DeviceId, a: KernelArg) -> SlotWord {
    match a.kind {
        ArgKind::Ptr => SlotWord::Ptr(Some(Addr { device: dev, offset: a.word as int })),
        ArgKind::Scalar => SlotWord::Scalar(Some(a.word as int), a.width as nat),
        ArgKind::Negative => SlotWord::Scalar(
            Some(negative_value(a.word, a.width)),
            a.width as nat,
        ),
        ArgKind::Null => SlotWord::Null,
    }
}

/// What a CPU launch's call receives: its digest, the words of its slots, its grid and block. The
/// CPU device runs no collective, so the call is on no communicator.
// verus-lint: allow(no-new-open-spec): what the simulated device records, stated for the CPU backend
pub open spec fn cpu_sent(dev: DeviceId, call: Call) -> Sent {
    Sent {
        code: call.digest@,
        words: call.args@.map_values(|a: KernelArg| slot_word(dev, a)),
        grid: call.grid@.map_values(|g: u32| g as int),
        block: call.block@.map_values(|g: u32| g as int),
        comm: None,
    }
}

/// What the calls of one event's launches on this device receive, in contract order.
// verus-lint: allow(no-new-open-spec): what the simulated device records, stated for the CPU backend
pub open spec fn cpu_sents(dev: DeviceId, calls: Seq<Call>) -> Seq<Sent> {
    calls.map_values(|c: Call| cpu_sent(dev, c))
}

/// One launch as the device runs it: the kernel's digest, its grid and block, and its argument
/// slots.
pub struct Call {
    /// The kernel's code digest.
    pub digest: [u8; 32],
    /// The grid.
    pub grid: [u32; 3],
    /// The block.
    pub block: [u32; 3],
    /// The argument slots, in slot order.
    pub args: Vec<KernelArg>,
}

/// The kernels the device can run, by code digest. Built by plain code (`KernelTable::new`); Verus
/// sees no field.
#[verifier::external_body]
pub struct KernelTable {
    entries: Vec<([u8; 32], CpuKernel)>,
}

/// Run `call`'s kernel over `mem`. Trust assumption `cpu-device`: the function registered under the digest ran to its return,
/// touched only the bytes of its contract through `DeviceMem`'s read and write, and that is the whole effect of the call.
#[verifier::external_body]
fn run_kernel(table: &KernelTable, call: &Call, mem: &mut DeviceMem) -> (r: Result<(), RunFault>)
    ensures
        final(mem).first() == old(mem).first() && final(mem).limit() == old(mem).limit(),
        forall|a: int, n: int| #[trigger] final(mem).covers(a, n) == old(mem).covers(a, n),
        forall|a: int| (#[trigger] final(mem).byte(a) is Some) == (old(mem).byte(a) is Some),
{
    let k = table.get(&call.digest).ok_or(RunFault::UnknownKernel)?;
    k(call.grid, call.block, &call.args, mem).map_err(|_| RunFault::OutOfRange)
}

/// Whether the table has the kernel of every one of `calls`. Trust assumption `cpu-device` (a lookup in plain code).
#[verifier::external_body]
fn has_kernels(table: &KernelTable, calls: &[Call]) -> (r: bool) {
    calls.iter().all(|c| table.get(&c.digest).is_some())
}

/// The CPU device: its memory and its kernel table. The fields are private: a backend reaches its
/// memory only through `alloc` and the wrappers that record (`cpu_launch`, `cpu_replay`,
/// `cpu_write`, `cpu_read`), so no call that returned changes it unrecorded.
pub struct CpuDevice {
    mem: DeviceMem,
    table: KernelTable,
}

impl CpuDevice {
    /// A device with no allocation, its memory the `size` bytes from `first`, running the kernels
    /// of `table`.
    pub fn new(table: KernelTable, first: u64, size: u64) -> (d: CpuDevice)
        requires
            first <= u64::MAX - size,
        ensures
            d.first() == first && d.limit() == first + size,
    {
        CpuDevice { mem: DeviceMem::new_in(first, size), table }
    }

    /// The memory's first address.
    pub closed spec fn first(&self) -> nat {
        self.mem.first()
    }

    /// The first address past the memory.
    pub closed spec fn limit(&self) -> nat {
        self.mem.limit()
    }

    /// The byte at device address `a`, if the memory holds one.
    pub closed spec fn byte(&self, a: int) -> Option<u8> {
        self.mem.byte(a)
    }

    /// A zeroed allocation of `len` bytes inside the memory's range: its first byte's address, and
    /// that the device gave it to the row of `grants`. `None` when the range is used up.
    pub fn alloc(&mut self, grants: &mut Grants, len: usize) -> (r: Option<(u64, Tracked<Gave>)>)
        ensures
            final(self).first() == old(self).first() && final(self).limit() == old(self).limit(),
            r matches Some(p) ==> old(self).first() <= p.0 && p.0 + len <= old(self).limit(),
            *final(grants) == *old(grants),
            r matches Some(p) ==> p.1@.sid() == old(grants).sid() && p.1@.dev() == old(grants).dev()
                && p.1@.gave_base() == p.0 && p.1@.gave_len() == len,
    {
        let base = self.mem.alloc(len)?;
        Some((base, record_grant(grants, base, len as u64)))
    }

    /// Whether it has the kernel of every one of `calls`: a launch and a replay ask it before their
    /// first call runs, and a backend asks it when it packs them.
    pub fn knows(&self, calls: &[Call]) -> bool {
        has_kernels(&self.table, calls)
    }
}

/// A CPU ticket's tokens. Private, so only this file's wrappers make one, each after its call
/// returned; `cpu_done` takes only this, never another backend's ticket.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, erased by plain cargo"))]
pub struct CpuTok {
    tok: Tracked<Submitted>,
}

impl CpuTok {
    /// The tokens.
    pub closed spec fn tok(&self) -> Submitted {
        self.tok@
    }

    /// A borrow of them, for a record call's `Held`.
    pub fn held(&self) -> (r: Tracked<&Submitted>)
        ensures
            *r@ == self.tok(),
    {
        Tracked(self.tok.borrow())
    }
}

/// What a call gives back: when asked for, its ticket and its `Done`.
pub struct Ran {
    /// The ticket.
    pub ticket: Option<CpuTok>,
    /// The evidence that its parts are done.
    pub done: Tracked<Option<Done>>,
}

impl Ran {
    /// The ticket's tokens, if it has one.
    // verus-lint: allow(no-new-open-spec): what the simulated device records, stated for the CPU backend
    pub open spec fn ticket_tok(&self) -> Option<Submitted> {
        match self.ticket {
            Some(t) => Some(t.tok()),
            None => None,
        }
    }
}

/// Run `calls` on this device in order: what a launch and a replay both do. Every digest is looked
/// up before the first kernel runs, so `UnknownKernel` leaves the device as it was. After
/// `OutOfRange` some calls may have run.
fn run_calls(dev: &mut CpuDevice, calls: &[Call]) -> (r: Result<(), RunFault>)
    ensures
        r matches Err(RunFault::UnknownKernel) ==> *final(dev) == *old(dev),
{
    if !dev.knows(calls) {
        return Err(RunFault::UnknownKernel);
    }
    let mut j: usize = 0;
    while j < calls.len()
        invariant
            0 <= j <= calls@.len(),
        decreases calls@.len() - j,
    {
        if run_kernel(&dev.table, &calls[j], &mut dev.mem).is_err() {
            return Err(RunFault::OutOfRange);
        }
        j += 1;
    }
    Ok(())
}

/// What a recorded call that has returned gives back: the ticket `t` its record gave, and its
/// `Done`.
fn ran_of(log: &Log, t: Tracked<Option<Submitted>>, record: bool) -> (p: Ran)
    requires
        t@ is Some <==> record,
        log.entries().len() > 0,
        t@ matches Some(k) ==> k.sid() == log.sid() && k.dev() == log.dev() && k.num() == entry_num(
            log.entries().last(),
        ) && forall|e: EventRef|
            k.refs().contains(e) <==> #[trigger] entry_has(log.entries().last(), e),
    ensures
        p.ticket_tok() == t@,
        p.done@ is Some <==> record,
        p.done@ matches Some(d) ==> d.tokens() == entry_dones(
            log.sid(),
            log.dev(),
            log.entries().last(),
        ),
{
    if record {
        let tracked tok = t.get().tracked_unwrap();
        let d = observe_done(log, Tracked(&tok));
        proof {
            coral_runtime_submission::tokens::lemma_done_of_entry(tok, d@, log.entries().last());
        }
        let tracked dd = d.get();
        Ran { ticket: Some(CpuTok { tok: Tracked(tok) }), done: Tracked(Some(dd)) }
    } else {
        Ran { ticket: None, done: Tracked(None) }
    }
}

/// Run one event's launches on this device in contract order, then record exactly the calls they
/// ran in `log` (after the waits `held` backs) and, when `record`, return its ticket and its
/// `Done`. An unknown digest is refused before any kernel runs; a fault part way records nothing
/// (the backend then treats the device as faulted).
pub fn cpu_launch(
    log: &mut Log,
    at: Ghost<EventRef>,
    stream: u32,
    held: Held,
    dev: &mut CpuDevice,
    calls: &[Call],
    record: bool,
) -> (r: Result<Ran, RunFault>)
    requires
        old(log).wf(),
        coral_runtime_submission::tokens::held_in(old(log).sid(), held.tickets@, held.dones@),
    ensures
        final(log).wf(),
        final(log).sid() == old(log).sid(),
        final(log).dev() == old(log).dev(),
        r is Err ==> final(log).entries() == old(log).entries(),
        r matches Ok(p) ==> recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            held_known(held.tickets@, held.dones@),
            Submission::Op {
                at: at@,
                num: entry_num(final(log).entries().last()),
                stream: stream as nat,
                sent: cpu_sents(old(log).dev(), calls@),
                staged: None,
                waits: held_waits(held.tickets@, held.dones@),
                known: held_known(held.tickets@, held.dones@),
            },
            record,
            p.ticket_tok(),
        ) && (p.done@ is Some <==> record) && (p.done@ matches Some(d) ==> d.tokens()
            == entry_dones(old(log).sid(), old(log).dev(), final(log).entries().last())),
{
    run_calls(dev, calls)?;
    let ghost sent = cpu_sents(log.dev(), calls@);
    let ghost staged: Option<coral_spec::execution::memory::Mem> = None;
    let t = record_op(log, at, stream, Ghost(sent), Ghost(staged), held, record);
    proof {
        reveal(recorded);
    }
    Ok(ran_of(log, t, record))
}

/// A captured graph of this device: the calls it runs, in order, and the id its read-back is
/// recorded under. Private fields, made only by `cpu_capture`, so a replay runs the calls its id's
/// record names.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the id is read by specifications only"))]
pub struct CpuCaptured {
    calls: Vec<Call>,
    id: u64,
}

impl CpuCaptured {
    /// The id of its record in the captures.
    pub closed spec fn id(&self) -> nat {
        self.id as nat
    }
}

/// Keep `calls` as graph `id` of this device and record it in `caps`: its nodes are the calls, one
/// a call, in order, and its edges put each before the next. Nothing runs.
pub fn cpu_capture(caps: &mut Captures, id: u64, calls: Vec<Call>) -> (g: CpuCaptured)
    requires
        !old(caps).graphs().contains_key(id as nat),
    ensures
        g.id() == id as nat,
        final(caps).sid() == old(caps).sid(),
        final(caps).dev() == old(caps).dev(),
        final(caps).graphs() == old(caps).graphs().insert(
            id as nat,
            final(caps).graphs()[id as nat],
        ),
        final(caps).graphs()[id as nat].nodes == cpu_sents(old(caps).dev(), calls@),
        forall|a: nat, b: nat| #[trigger]
            final(caps).graphs()[id as nat].edges.contains((a, b)) <==> b == a + 1 && b
                < calls@.len(),
{
    let ghost read = RecordedGraph {
        nodes: cpu_sents(caps.dev(), calls@),
        edges: ISet::new(|e: (nat, nat)| e.1 == e.0 + 1 && e.1 < calls@.len()),
        library: ISet::empty(),
    };
    record_capture(caps, Ghost(id as nat), Ghost(read));
    CpuCaptured { calls, id }
}

/// Run the calls graph `g` kept on this device, in order, each as `cpu_launch` runs it, then record
/// one replay of `g` in `log` (after the waits `held` backs) and, when `record`, return its ticket
/// and its `Done`. An unknown digest is refused before any kernel runs; a fault part way records
/// nothing (the backend then treats the device as faulted).
pub fn cpu_replay(
    log: &mut Log,
    shape: Ghost<ReplayShape>,
    stream: u32,
    held: Held,
    dev: &mut CpuDevice,
    g: &CpuCaptured,
    record: bool,
) -> (r: Result<Ran, RunFault>)
    requires
        old(log).wf(),
        coral_runtime_submission::tokens::held_in(old(log).sid(), held.tickets@, held.dones@),
    ensures
        final(log).wf(),
        final(log).sid() == old(log).sid(),
        final(log).dev() == old(log).dev(),
        r is Err ==> final(log).entries() == old(log).entries(),
        r matches Ok(p) ==> recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            held_known(held.tickets@, held.dones@),
            Submission::Replay {
                launches: shape@.0,
                num: entry_num(final(log).entries().last()),
                stream: stream as nat,
                graph: g.id(),
                node_of: shape@.1,
                edges: shape@.2,
                waits: held_waits(held.tickets@, held.dones@),
                known: held_known(held.tickets@, held.dones@),
            },
            record,
            p.ticket_tok(),
        ) && (p.done@ is Some <==> record) && (p.done@ matches Some(d) ==> d.tokens()
            == entry_dones(old(log).sid(), old(log).dev(), final(log).entries().last())),
{
    run_calls(dev, g.calls.as_slice())?;
    let t = record_replay(log, shape, stream, Ghost(g.id()), held, record);
    proof {
        reveal(recorded);
    }
    Ok(ran_of(log, t, record))
}

/// The digest every CPU copy call carries: an upload and a readback.
// verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>
// verus-lint: allow(no-new-open-spec): what the simulated device records, stated for the CPU backend
pub open spec fn cpu_copy_code() -> Seq<u8> {
    Seq::new(32, |i: int| 0xc0u8)
}

/// What one CPU copy call receives: the copy digest, the source and destination addresses, and the
/// length (8 bytes).
// verus-lint: allow(no-new-open-spec): what the simulated device records, stated for the CPU backend
pub open spec fn cpu_copy_sent(src: Addr, dst: Addr, len: nat) -> Sent {
    Sent {
        code: cpu_copy_code(),
        words: seq![
            SlotWord::Ptr(Some(src)),
            SlotWord::Ptr(Some(dst)),
            SlotWord::Scalar(Some(len as int), 8),
        ],
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: None,
    }
}

/// The memory an upload stages: `bytes`, from address `dst` on.
// verus-lint: allow(bytes): repeats the core memory model's bytes (Mem.bytes)
// verus-lint: allow(no-new-open-spec): what the simulated device records, stated for the CPU backend
pub open spec fn cpu_staged(dst: Addr, bytes: Seq<u8>) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| x.device == dst.device && dst.offset <= x.offset < dst.offset + bytes.len(),
            |x: Addr| bytes[x.offset - dst.offset],
        ),
    }
}

/// One store into device memory, an upload's: the bytes, where they go and the host address they
/// come from.
pub struct CpuStore<'a> {
    /// The host address the bytes come from.
    pub src: Ghost<Addr>,
    /// The device address they go to.
    pub dst: u64,
    /// The bytes.
    pub bytes: &'a [u8],
}

/// One load from device memory: where it reads, how many bytes, and the host address they go to.
pub struct CpuLoad {
    /// The device address it reads.
    pub src: u64,
    /// The number of bytes.
    pub len: usize,
    /// The host address the bytes go to.
    pub dst: Ghost<Addr>,
}

/// Stores `w.bytes` at device address `w.dst` of this device, then record the call in `log`: one
/// copy from `w.src` after the waits `held` backs. It copies a staging slot, whose bytes the entry
/// holds. Returns the ticket and its `Done`: the store ran to its return before the record. A range
/// outside every allocation is refused before anything is stored or recorded.
pub fn cpu_write(
    log: &mut Log,
    at: Ghost<EventRef>,
    stream: u32,
    held: Held,
    dev: &mut CpuDevice,
    w: CpuStore,
) -> (r: Result<Ran, OutOfRange>)
    requires
        old(log).wf(),
        coral_runtime_submission::tokens::held_in(old(log).sid(), held.tickets@, held.dones@),
    ensures
        final(log).wf(),
        final(log).sid() == old(log).sid(),
        final(log).dev() == old(log).dev(),
        r is Err ==> final(log).entries() == old(log).entries(),
        r matches Ok(p) ==> p.done@ is Some && recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            held_known(held.tickets@, held.dones@),
            Submission::Op {
                at: at@,
                num: entry_num(final(log).entries().last()),
                stream: stream as nat,
                sent: seq![
                    cpu_copy_sent(
                        w.src@,
                        Addr { device: old(log).dev(), offset: w.dst as int },
                        w.bytes@.len(),
                    ),
                ],
                staged: Some(
                    cpu_staged(Addr { device: old(log).dev(), offset: w.dst as int }, w.bytes@),
                ),
                waits: held_waits(held.tickets@, held.dones@),
                known: held_known(held.tickets@, held.dones@),
            },
            true,
            p.ticket_tok(),
        ),
{
    if dev.mem.write(w.dst, w.bytes).is_err() {
        return Err(OutOfRange);
    }
    let ghost d = Addr { device: log.dev(), offset: w.dst as int };
    let ghost sent = seq![cpu_copy_sent(w.src@, d, w.bytes@.len())];
    let ghost st = Some(cpu_staged(d, w.bytes@));
    let t = record_op(log, at, stream, Ghost(sent), Ghost(st), held, true);
    proof {
        reveal(recorded);
    }
    let tracked tok = t.get().tracked_unwrap();
    let dn = observe_done(log, Tracked(&tok));
    let tracked dd = dn.get();
    Ok(Ran { ticket: Some(CpuTok { tok: Tracked(tok) }), done: Tracked(Some(dd)) })
}

/// Read `x.len` bytes at device address `x.src` of this device into the host, then record the call
/// in `log`: one copy to `x.dst` (a staging slot's host bytes) after the waits `held` backs.
/// Returns the bytes, the ticket and its `Done`. A range outside every allocation is refused before
/// anything is read or recorded.
pub fn cpu_read(
    log: &mut Log,
    at: Ghost<EventRef>,
    stream: u32,
    held: Held,
    dev: &CpuDevice,
    x: CpuLoad,
) -> (r: Result<(Vec<u8>, Ran), OutOfRange>)
    requires
        old(log).wf(),
        coral_runtime_submission::tokens::held_in(old(log).sid(), held.tickets@, held.dones@),
    ensures
        final(log).wf(),
        final(log).sid() == old(log).sid(),
        final(log).dev() == old(log).dev(),
        r is Err ==> final(log).entries() == old(log).entries(),
        r matches Ok(p) ==> p.0@.len() == x.len && (forall|k: int|
            0 <= k < x.len ==> #[trigger] dev.byte(x.src + k) == Some(p.0@[k])) && p.1.done@ is Some
            && recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            held_known(held.tickets@, held.dones@),
            Submission::Op {
                at: at@,
                num: entry_num(final(log).entries().last()),
                stream: stream as nat,
                sent: seq![
                    cpu_copy_sent(
                        Addr { device: old(log).dev(), offset: x.src as int },
                        x.dst@,
                        x.len as nat,
                    ),
                ],
                staged: None,
                waits: held_waits(held.tickets@, held.dones@),
                known: held_known(held.tickets@, held.dones@),
            },
            true,
            p.1.ticket_tok(),
        ),
{
    let v = dev.mem.read(x.src, x.len)?;
    let ghost sent = seq![
        cpu_copy_sent(Addr { device: log.dev(), offset: x.src as int }, x.dst@, x.len as nat),
    ];
    let ghost st: Option<Mem> = None;
    let t = record_op(log, at, stream, Ghost(sent), Ghost(st), held, true);
    proof {
        reveal(recorded);
    }
    let tracked tok = t.get().tracked_unwrap();
    let dn = observe_done(log, Tracked(&tok));
    let tracked dd = dn.get();
    Ok((v, Ran { ticket: Some(CpuTok { tok: Tracked(tok) }), done: Tracked(Some(dd)) }))
}

/// The evidence that the parts of ticket `t` are done. `t` was made by `cpu_launch`, `cpu_replay`,
/// `cpu_write` or `cpu_read` (its type has private fields), each of which ran its call to its
/// return before recording it; `log` is the log it was recorded in.
pub fn cpu_done(log: &Log, t: &CpuTok) -> (d: Tracked<Done>)
    requires
        t.tok().sid() == log.sid() && t.tok().dev() == log.dev(),
    ensures
        d@.sid() == t.tok().sid() && d@.num() == t.tok().num() && d@.dev() == t.tok().dev()
            && d@.refs() == t.tok().refs(),
        forall|s: SessionId, n: nat, e: EventRef, x: DeviceId| #[trigger]
            d@.tokens().contains(Know::Done(s, n, e, x)) <==> t.tok().tokens().contains(
                Know::Submitted(s, n, e, x),
            ),
        forall|k: Know| #[trigger] d@.tokens().contains(k) ==> k is Done,
{
    observe_done(log, t.held())
}

} // verus!
/// A CPU kernel: runs the whole grid of one launch over this device's memory.
pub type CpuKernel = fn(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange>;

/// Two entries of a kernel table with one code digest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DuplicateDigest;

impl KernelTable {
    /// A table of these kernels; refused when two share a digest.
    pub fn new(entries: Vec<([u8; 32], CpuKernel)>) -> Result<Self, DuplicateDigest> {
        for (i, (d, _)) in entries.iter().enumerate() {
            if entries[..i].iter().any(|(e, _)| e == d) {
                return Err(DuplicateDigest);
            }
        }
        Ok(KernelTable { entries })
    }

    /// The kernel with code digest `digest`.
    pub fn get(&self, digest: &[u8; 32]) -> Option<CpuKernel> {
        self.entries
            .iter()
            .find(|(d, _)| d == digest)
            .map(|(_, k)| *k)
    }
}

/// Run one launch on a memory of its own with no record: the kernel with code digest `digest`, over
/// the whole grid. For tests that run kernels alone (no backend, no log); a backend's memory is
/// private to its `CpuDevice`, and rule `submit-records-callsite` lets only those tests call this.
pub fn run_alone(
    table: &KernelTable,
    digest: &[u8; 32],
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), RunFault> {
    let k = table.get(digest).ok_or(RunFault::UnknownKernel)?;
    k(grid, block, args, mem).map_err(|_| RunFault::OutOfRange)
}

#[cfg(test)]
mod tests;
