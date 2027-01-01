//! The CPU backend: the `Backend` trait over the CPU device of `coral-runtime-submission`. Every
//! call that reaches the device goes through one of that crate's wrappers (`cpu_launch`,
//! `cpu_replay`, `cpu_write`, `cpu_read`), which runs the call and then records exactly that call,
//! so this file makes no log entry and no token itself. A CPU call runs on the submitting thread,
//! so its parts are done when it returns (`cpu_done`). A captured graph is the packed calls it was
//! captured from, kept in order (`cpu_capture`); a replay runs them as a launch does. Host memory
//! is the slots' own bytes. A call that does nothing (a launch with a zero grid or block dimension,
//! a copy of zero bytes) is refused by name (`NotEnqueued`, reason `EMPTY`), since skipping it
//! would leave a record of a call that never ran.
use coral_collections::ragged::RaggedRef;
use coral_runtime_plugin::device_order::LaneOrder;
use coral_runtime_plugin::plugin::arena::AllocPermit;
use coral_runtime_plugin::plugin::backend::{
    Device, DeviceMemory, DeviceStream, DeviceGraph, DeviceCollective, DevRange, Drained, Fault,
    FaultKind, FaultOrigin, PackIn, Waits,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{apart_given, apart_from_other_devices};
use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
use coral_runtime_plugin::plugin::held::{
    held_of, SeenEnd, HoldsDone, HoldsSubmitted, SharesCompletion,
};
use coral_runtime_plugin::plugin::joined::{parts_refusal, GpuCommunicators, JoinedCommunicators};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::joined::handle_id;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::CommPlace;
use coral_runtime_plugin::plugin::open::{
    BackendOpener, RegisteredDevice, JoinAnswer, DeviceOpenRefused,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::{host_set, opened_new, device_checked, token_right};
use coral_runtime_plugin::plugin::resolve::{resolve, ResolvedCall, ResolvedWord};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{HandleView, SlotView};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    completes, copies_carry_on, copy_sent, dones_of, is_device, kept, known_of, ops_packed, pushed,
    same_handle, saw_pushed, staged_mem, waits_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::kept_order::lemma_chain_keeps;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{done_sets, dones, lemma_held, ticket_sets, tokens};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::resolve::{ints, sent_of, sents};
use coral_simulated_driver::device::{
    cpu_capture, cpu_done, cpu_launch, cpu_read, cpu_replay, cpu_write, ArgKind, Call, CpuCaptured,
    CpuDevice, CpuLoad, CpuStore, CpuTok, KernelArg, RunFault,
};
#[cfg(verus_keep_ghost)]
use coral_simulated_driver::device::{
    cpu_copy_code, cpu_copy_sent, cpu_sent, cpu_sents, cpu_staged, slot_word,
};
use coral_runtime_plugin::plugin::records::{DeviceRecords, BorrowedRecords};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::records::records_say;
use coral_runtime_submission::grants::Grants;
use coral_runtime_submission::in_flight::record::record_in_flight;
use coral_runtime_submission::in_flight::MaybeRunning;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::Done;
use coral_runtime_submission::tokens::{record_saw, Captures, Log, ReplayShape, Submitted};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{
    entry_tokens, held_known, held_waits, lemma_number_after, num_after, recorded,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::is_host;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::kernel_contract::CommId;
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_num, RecordedGraph, Sent, SlotWord, Submission};
use coral_spec::execution::run::{EventRef, SessionId};
use vstd::prelude::*;

mod host_blocks;
use host_blocks::HostBlocks;

verus! {

/// The reason of the refusal of an allocation that does not fit.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OUT_OF_MEMORY: &'static str = "an allocation that does not fit";

/// The alignment of a staging slot's first host byte. A slot takes a whole number of blocks of this
/// size.
pub const SLOT_ALIGN: u64 = 256;

/// The reason of the refusal of a launch whose digest the kernel table lacks.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNKNOWN_KERNEL: &'static str = "a launch whose digest the kernel table lacks";

/// The reason of the refusal of a kernel or a copy that read or wrote outside every allocation.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OUT_OF_RANGE: &'static str =
    "a kernel or a copy that reads or writes outside every allocation";

/// The reason of the refusal of a call this device cannot take (a code of another length, a pointer
/// to another device, a scalar outside its width's range or of a width other than 4 or 8, a grid or
/// block of another rank).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNFIT: &'static str = "a call that this device cannot take";

/// The reason of the refusal of a call that does nothing: a launch with a zero grid or block
/// dimension, or a copy of zero bytes. It is refused, never skipped, since its record would say a
/// call ran.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const EMPTY: &'static str = "a call that does nothing";

/// The reason of the refusal of a packed op, graph or slot made by another handle.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OTHER_HANDLE: &'static str = "a packed op, graph, ticket or slot of another handle";

/// The reason of the refusal of a device allocation whose first byte is not a multiple of 256.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const MISALIGNED: &'static str =
    "a device allocation whose first byte is not a multiple of 256";

/// The reason of the refusal of a device allocation that meets one given before.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OVERLAP: &'static str = "a device allocation that meets one given before";

/// The reason of the refusal of a copy whose device range is of another device. The address alone
/// does not show it, since two rows may use one address.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OTHER_ROW: &'static str = "a copy whose device range is of another device";

/// The reason of the refusal of a copy whose two sides differ in length.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OTHER_LENGTH: &'static str = "a copy whose two sides differ in length";

/// The alignment of every device allocation's first byte.
pub const DEVICE_ALIGN: u64 = 256;

/// The refusal of a call this device cannot take.
fn unfit() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Backend, UNFIT, None)
}

/// The refusal of a call that does nothing.
fn empty() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, EMPTY, None)
}

/// A slot, ticket or packed op of another handle, refused by name.
fn other_handle() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, OTHER_HANDLE, None)
}

/// The refusal of a copy outside every allocation, before anything ran.
fn out_of_range() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Backend, OUT_OF_RANGE, None)
}

/// The refusal of a copy whose range names another memory row, before anything ran.
fn other_row() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, OTHER_ROW, None)
}

/// The refusal of a copy whose two sides differ in length, before anything ran.
fn other_length() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, OTHER_LENGTH, None)
}

/// Three dimensions.
fn dims3(v: &[u32]) -> (d: [u32; 3])
    requires
        v@.len() == 3,
    ensures
        d@ == v@,
{
    let d = [v[0], v[1], v[2]];
    assert(d@ =~= v@);
    d
}

/// A scalar of width 4 or 8 whose value is in that width's range, `[-2^(8w-1), 2^(8w))` (the core's
/// `word_ok`): a value at or above 0 as itself, a negative one as its two's complement at that
/// width (`ArgKind::Negative`), which names the same integer. Any other width or value is refused,
/// never masked.
#[allow(clippy::manual_range_contains, reason = "Verus states the bounds as comparisons")]
fn scalar_arg(value: i128, width: u64) -> (a: Option<KernelArg>)
    ensures
        a matches Some(x) ==> forall|d: DeviceId| #[trigger]
            slot_word(d, x) == SlotWord::Scalar(Some(value as int), width as nat),
{
    if width == 4 {
        if 0 <= value && value < 0x1_0000_0000 {
            Some(KernelArg { kind: ArgKind::Scalar, word: value as u64, width: 4 })
        } else if -0x8000_0000 <= value && value < 0 {
            Some(
                KernelArg {
                    kind: ArgKind::Negative,
                    word: (value + 0x1_0000_0000) as u64,
                    width: 4,
                },
            )
        } else {
            None
        }
    } else if width == 8 {
        if 0 <= value && value <= u64::MAX as i128 {
            Some(KernelArg { kind: ArgKind::Scalar, word: value as u64, width: 8 })
        } else if -0x8000_0000_0000_0000 <= value && value < 0 {
            Some(
                KernelArg {
                    kind: ArgKind::Negative,
                    word: (value + 0x1_0000_0000_0000_0000) as u64,
                    width: 8,
                },
            )
        } else {
            None
        }
    } else {
        None
    }
}

/// The device's call for one resolved launch on device `dev`, if it fits: what the call receives is
/// what the launch resolved to. A launch that names a communicator does not: this device runs no
/// collective.
fn call_of(r: &ResolvedCall, dev: u64) -> (c: Option<Call>)
    ensures
        c matches Some(cc) ==> cpu_sent(DeviceId(dev as nat), cc) == sent_of(*r),
{
    if r.code.len() != 32 || r.grid.len() != 3 || r.block.len() != 3 || r.comm.is_some() {
        return None;
    }
    let mut digest = [0u8;32];
    let mut k: usize = 0;
    while k < 32
        invariant
            k <= 32,
            r.code@.len() == 32,
            forall|j: int| 0 <= j < k ==> #[trigger] digest@[j] == r.code@[j],
        decreases 32 - k,
    {
        digest[k] = r.code[k];
        k += 1;
    }
    assert(digest@ =~= r.code@);
    let grid = dims3(r.grid.as_slice());
    let block = dims3(r.block.as_slice());
    let mut args: Vec<KernelArg> = Vec::new();
    let mut i: usize = 0;
    while i < r.words.len()
        invariant
            i <= r.words@.len(),
            args@.len() == i,
            forall|j: int|
                0 <= j < i ==> slot_word(DeviceId(dev as nat), #[trigger] args@[j])
                    == r.words@[j].den(),
        decreases r.words@.len() - i,
    {
        let a = match &r.words[i] {
            ResolvedWord::Ptr { device, offset } => {
                if *device != dev {
                    return None;
                }
                KernelArg { kind: ArgKind::Ptr, word: *offset, width: 8 }
            },
            ResolvedWord::Scalar { value, width } => scalar_arg(*value, *width)?,
            ResolvedWord::Null => KernelArg { kind: ArgKind::Null, word: 0, width: 0 },
        };
        args.push(a);
        i += 1;
    }
    let c = Call { digest, grid, block, args };
    proof {
        let d = DeviceId(dev as nat);
        assert(c.args@.map_values(|a: KernelArg| slot_word(d, a)) =~= r.words@.map_values(
            |w: ResolvedWord| w.den(),
        ));
        assert(c.grid@.map_values(|g: u32| g as int) =~= ints(r.grid@));
        assert(c.block@.map_values(|g: u32| g as int) =~= ints(r.block@));
    }
    Some(c)
}

/// The device's calls for resolved launches on device `dev`, if every one fits.
fn calls_of(rs: &[ResolvedCall], dev: u64) -> (c: Option<Vec<Call>>)
    ensures
        c matches Some(cs) ==> cpu_sents(DeviceId(dev as nat), cs@) == sents(rs@),
{
    let mut calls: Vec<Call> = Vec::new();
    let mut i: usize = 0;
    while i < rs.len()
        invariant
            i <= rs@.len(),
            calls@.len() == i,
            forall|j: int|
                0 <= j < i ==> cpu_sent(DeviceId(dev as nat), #[trigger] calls@[j]) == sent_of(
                    rs@[j],
                ),
        decreases rs@.len() - i,
    {
        match call_of(&rs[i], dev) {
            Some(c) => calls.push(c),
            None => return None,
        }
        i += 1;
    }
    assert(cpu_sents(DeviceId(dev as nat), calls@) =~= sents(rs@));
    Some(calls)
}

/// A copy of one packed call.
fn copy_of(c: &Call) -> (r: Call)
    ensures
        forall|d: DeviceId| #[trigger] cpu_sent(d, r) == cpu_sent(d, *c),
{
    let mut args: Vec<KernelArg> = Vec::new();
    let mut i: usize = 0;
    while i < c.args.len()
        invariant
            i <= c.args@.len(),
            args@ == c.args@.take(i as int),
        decreases c.args@.len() - i,
    {
        args.push(c.args[i]);
        i += 1;
        assert(args@ =~= c.args@.take(i as int));
    }
    assert(args@ =~= c.args@);
    Call { digest: c.digest, grid: c.grid, block: c.block, args }
}

/// The calls of `ops`, in order: what a graph captured from them keeps.
fn kept_calls(ops: &[&CpuPacked], dev: Ghost<DeviceId>) -> (r: Vec<Call>)
    requires
        forall|i: int| 0 <= i < ops@.len() ==> #[trigger] CpuBackend::packed_on(ops@[i]).1 == dev@,
    ensures
        cpu_sents(dev@, r@) == ops_packed::<CpuBackend>(ops@).all(),
{
    let ghost given = ops_packed::<CpuBackend>(ops@);
    let mut r: Vec<Call> = Vec::new();
    let mut i: usize = 0;
    assert(cpu_sents(dev@, r@) =~= given.upto(0));
    while i < ops.len()
        invariant
            i <= ops@.len(),
            given == ops_packed::<CpuBackend>(ops@),
            forall|k: int|
                0 <= k < ops@.len() ==> #[trigger] CpuBackend::packed_on(ops@[k]).1 == dev@,
            cpu_sents(dev@, r@) == given.upto(i as int),
        decreases ops@.len() - i,
    {
        let calls = &ops[i].calls;
        let ghost before = cpu_sents(dev@, r@);
        let mut j: usize = 0;
        assert(before + cpu_sents(dev@, calls@.take(0)) =~= before);
        while j < calls.len()
            invariant
                j <= calls@.len(),
                cpu_sents(dev@, r@) == before + cpu_sents(dev@, calls@.take(j as int)),
            decreases calls@.len() - j,
        {
            let ghost r0 = r@;
            let c = copy_of(&calls[j]);
            r.push(c);
            proof {
                let sent = cpu_sent(dev@, calls@[j as int]);
                assert(cpu_sent(dev@, c) == sent);
                assert(cpu_sents(dev@, r@) =~= cpu_sents(dev@, r0).push(sent));
                assert(cpu_sents(dev@, calls@.take(j + 1)) =~= cpu_sents(
                    dev@,
                    calls@.take(j as int),
                ).push(sent));
                assert(cpu_sents(dev@, r@) =~= before + cpu_sents(dev@, calls@.take(j + 1)));
            }
            j += 1;
        }
        proof {
            assert(calls@.take(j as int) =~= calls@);
            assert(CpuBackend::packed_on(ops@[i as int]).1 == dev@);
            assert(given.get(i as int) == cpu_sents(dev@, calls@));
        }
        i += 1;
    }
    r
}

/// Every captured graph's id is below `next`: the id a capture takes next is new.
spec fn ids_below(graphs: IMap<nat, RecordedGraph>, next: u64) -> bool {
    forall|id: nat| #[trigger] graphs.contains_key(id) ==> id < next
}

/// Whether some call has a zero grid or block dimension, so runs no thread.
fn has_empty(calls: &[Call]) -> bool {
    let mut i: usize = 0;
    while i < calls.len()
        invariant
            i <= calls@.len(),
        decreases calls@.len() - i,
    {
        let c = &calls[i];
        if c.grid[0] == 0 || c.grid[1] == 0 || c.grid[2] == 0 || c.block[0] == 0 || c.block[1] == 0
            || c.block[2] == 0 {
            return true;
        }
        i += 1;
    }
    false
}

/// Range `[base, base + len)` meets no non-empty range of `allocs` (an empty range meets none).
fn apart_from(allocs: &[(u64, u64)], base: u64, len: u64) -> (r: bool)
    ensures
        r ==> forall|i: int|
            0 <= i < allocs@.len() ==> len == 0 || (#[trigger] allocs@[i]).1 == 0 || allocs@[i].0
                + allocs@[i].1 <= base || base + len <= allocs@[i].0,
{
    let mut i: usize = 0;
    while i < allocs.len()
        invariant
            i <= allocs@.len(),
            forall|j: int|
                0 <= j < i ==> len == 0 || (#[trigger] allocs@[j]).1 == 0 || allocs@[j].0
                    + allocs@[j].1 <= base || base + len <= allocs@[j].0,
        decreases allocs@.len() - i,
    {
        let (b, l) = allocs[i];
        if len != 0 && l != 0 && !((b as u128) + (l as u128) <= base as u128 || (base as u128) + (
        len as u128) <= b as u128) {
            return false;
        }
        i += 1;
    }
    true
}

/// `len` zero bytes.
fn zeros(len: usize) -> (v: Vec<u8>)
    ensures
        v@.len() == len,
        forall|j: int| 0 <= j < len ==> #[trigger] v@[j] == 0u8,
{
    let mut v: Vec<u8> = Vec::new();
    let mut k: usize = 0;
    while k < len
        invariant
            k <= len,
            v@.len() == k,
            forall|j: int| 0 <= j < k ==> #[trigger] v@[j] == 0u8,
        decreases len - k,
    {
        v.push(0);
        k += 1;
    }
    v
}

/// A copy of `v[off .. off + len]`.
fn sub_bytes(v: &[u8], off: usize, len: usize) -> (r: Vec<u8>)
    requires
        off + len <= v@.len(),
    ensures
        r@ == v@.subrange(off as int, off + len),
{
    let n = v.len();
    let mut r: Vec<u8> = Vec::new();
    let mut k: usize = 0;
    while k < len
        invariant
            k <= len,
            n == v@.len(),
            off + len <= v@.len(),
            r@ == v@.subrange(off as int, off + k),
        decreases len - k,
    {
        r.push(v[off + k]);
        k += 1;
        proof {
            assert(r@ =~= v@.subrange(off as int, off + k));
        }
    }
    r
}

/// One copy of the trait (`copy_sent` of one pair) is the CPU device's copy call (`cpu_copy_sent`).
proof fn lemma_one_copy(src: DevRange, dst: DevRange)
    ensures
        copy_sent(cpu_copy_code(), seq![(src, dst)]) == cpu_copy_sent(
            src.addr(),
            dst.addr(),
            src.len(),
        ),
{
    reveal(copy_sent);
    let a = copy_sent(cpu_copy_code(), seq![(src, dst)]);
    let b = cpu_copy_sent(src.addr(), dst.addr(), src.len());
    assert(a.words.len() == 3);
    assert(a.words[0] == b.words[0]);
    assert(a.words[1] == b.words[1]);
    assert(a.words[2] == b.words[2]);
    assert(a.words =~= b.words);
}

/// The trait's staged bytes of an upload are the CPU device's (`cpu_staged`).
proof fn lemma_staged(dst: DevRange, bytes: Seq<u8>)
    requires
        bytes.len() == dst.len(),
    ensures
        staged_mem(dst, bytes) == cpu_staged(dst.addr(), bytes),
{
    assert(staged_mem(dst, bytes).bytes =~= cpu_staged(dst.addr(), bytes).bytes);
}

/// A ticket: the entry's `Submitted` tokens, and the slot an upload or a readback holds.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "fields read by specifications"))]
pub struct CpuTicket {
    tok: CpuTok,
    slot: Option<CpuSlot>,
    /// The device and number of the handle that issued it: a host wait or query on another handle
    /// is refused.
    on: (u64, u64),
}

/// Completion evidence: the `Done` of a ticket's entry.
pub tracked struct CpuDone {
    /// The end that the driver reported.
    pub tracked d: SeenEnd,
}

impl HoldsDone for CpuDone {
    closed spec fn done(&self) -> Done {
        self.d.done()
    }

    proof fn held_done(tracked &self) -> (tracked r: &Done) {
        self.d.held()
    }
}

impl SharesCompletion for CpuDone {
    proof fn end(tracked &self) -> (tracked e: SeenEnd) {
        self.d.again()
    }
}

impl HoldsSubmitted for CpuTicket {
    closed spec fn submitted(&self) -> Submitted {
        self.tok.tok()
    }

    fn held(&self) -> (r: Tracked<&Submitted>) {
        self.tok.held()
    }
}

/// One event's launches on one CPU device, packed: the device's calls, and the session, device and
/// number of the handle that packed them.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the session is read by specifications only"))]
pub struct CpuPacked {
    calls: Vec<Call>,
    dev_id: u64,
    number: u64,
    sid: Ghost<SessionId>,
}

/// A staging slot: its host range, the device it serves, its bytes, the readback that filled it,
/// and the handle that made it. One for one copy keeps its bytes behind the copy like every other:
/// its memory is this process's own.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "fields read by specifications"))]
pub struct CpuSlot {
    range: DevRange,
    device: Ghost<DeviceId>,
    bytes: Vec<u8>,
    holds: Ghost<Option<EventRef>>,
    dev_id: u64,
    number: u64,
    sid: Ghost<SessionId>,
    one_copy: Ghost<bool>,
}

/// A captured graph: the calls it keeps, with the id they are recorded under, and the session,
/// device and number of the handle that captured it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the session is read by specifications only"))]
pub struct CpuGraph {
    cap: CpuCaptured,
    dev_id: u64,
    number: u64,
    sid: Ghost<SessionId>,
}

/// A communicator (the CPU has none yet, so none is ever made).
pub struct CpuComm;

/// The address ranges one CPU handle may use: its slots' host bytes and its device memory, each a
/// first address and a size. The session's opener gives every handle ranges that meet no other
/// handle's and no heap block's name.
pub struct CpuRanges {
    /// The first host address of the slots.
    pub host_first: u64,
    /// The host bytes the slots may take.
    pub host_size: u64,
    /// The device memory's first address.
    pub dev_first: u64,
    /// The device memory's size.
    pub dev_size: u64,
}

/// The backend handle of one CPU device.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "fields read by specifications"))]
pub struct CpuBackend {
    dev: CpuDevice,
    dev_id: u64,
    host_id: u64,
    slots: HostBlocks,
    log: Log,
    caps: Captures,
    /// The memory it was given. It joins no communicator.
    grants: Grants,
    next_graph: u64,
    device: Ghost<DeviceId>,
    host: Ghost<DeviceId>,
    sid: Ghost<SessionId>,
    deployment: Ghost<Deployment>,
    usable: bool,
    /// What a failed call may have left on the device.
    in_flight: MaybeRunning,
    live: Ghost<ISet<Addr>>,
    number: u64,
    allocs: Vec<(u64, u64)>,
    retired: Ghost<nat>,
    settled: Ghost<bool>,
    hosts: Ghost<ISet<DeviceId>>,
    host_given: Ghost<Seq<DevRange>>,
    gcomms: Ghost<IMap<nat, ISet<CommId>>>,
}

/// **One CPU device, ready to open.** It joins no group and opens no file, so its `files_in` says
/// nothing.
pub struct CpuOpener {
    /// The handle's number, its own in the process (the caller's duty).
    pub number: u64,
    /// The kernels.
    pub table: coral_simulated_driver::device::KernelTable,
    /// The addresses it may use.
    pub ranges: CpuRanges,
}

/// The device's addresses run past the last address.
pub const RANGES_PAST_END: i32 = -50;

impl BackendOpener for CpuOpener {
    type B = CpuBackend;

    type Join = ();

    closed spec fn asked(&self) -> IMap<CommId, CommPlace> {
        IMap::empty()
    }

    closed spec fn to_join(j: &()) -> IMap<CommId, CommPlace> {
        IMap::empty()
    }

    closed spec fn device_target(&self) -> Seq<char> {
        "cpu"@
    }

    /// It opens no file.
    closed spec fn files_in(&self, b: &CpuBackend) -> bool {
        true
    }

    fn target(&self) -> (t: String) {
        "cpu".to_string()
    }

    fn asks(&self) -> (j: JoinedCommunicators) {
        JoinedCommunicators::none()
    }

    /// Nothing runs on it.
    fn close(self) -> (r: Result<(), Fault>) {
        Ok(())
    }

    fn open(self, registered: RegisteredDevice<CpuBackend>) -> (r: Result<
        (CpuBackend, ()),
        DeviceOpenRefused,
    >) {
        let ranges = &self.ranges;
        if ranges.host_first > u64::MAX - ranges.host_size || ranges.dev_first > u64::MAX
            - ranges.dev_size {
            return Err(DeviceOpenRefused { code: RANGES_PAST_END, file: None, held: None });
        }
        Ok((CpuBackend::open(self.number, registered, self.table, self.ranges), ()))
    }

    fn join(b: CpuBackend, j: ()) -> (r: JoinAnswer<CpuBackend>) {
        proof {
            reveal(token_right);
        }
        let of = Ghost(handle_id(b.view()));
        Ok((b, GpuCommunicators::new(Vec::new(), of)))
    }
}

impl CpuBackend {
    /// Opens the device of `row`, its slots in `ranges`' host bytes and its memory in `ranges`'
    /// device bytes.
    fn open(
        number: u64,
        registered: RegisteredDevice<CpuBackend>,
        table: coral_simulated_driver::device::KernelTable,
        ranges: CpuRanges,
    ) -> (b: CpuBackend)
        requires
            ranges.host_first <= u64::MAX - ranges.host_size,
            ranges.dev_first <= u64::MAX - ranges.dev_size,
        ensures
            b.wf(),
            opened_new(
                b.hv(),
                registered.d(),
                registered.at(),
                registered.home(),
                registered.sid(),
                IMap::empty(),
            ),
    {
        let ghost (d, sid) = (registered.d(), registered.sid());
        let (registration, host_id) = registered.into_registration();
        let dev_id = registration.device_id();
        let ghost dev = DeviceId(dev_id as nat);
        let (log, caps, grants, in_flight) = registration.into_records();
        proof {
            reveal(host_set);
            reveal(opened_new);
            reveal(device_checked);
        }
        CpuBackend {
            dev: CpuDevice::new(table, ranges.dev_first, ranges.dev_size),
            dev_id,
            host_id,
            slots: HostBlocks::new(ranges.host_first, ranges.host_size),
            log,
            caps,
            grants,
            next_graph: 0,
            device: Ghost(dev),
            host: Ghost(DeviceId(host_id as nat)),
            sid: Ghost(sid),
            deployment: Ghost(d),
            usable: true,
            in_flight,
            live: Ghost(ISet::empty()),
            number,
            allocs: Vec::new(),
            retired: Ghost(0),
            settled: Ghost(true),
            hosts: Ghost(host_set(d)),
            host_given: Ghost(Seq::empty()),
            gcomms: Ghost(IMap::empty()),
        }
    }

    /// The host bytes its slots stay in: from the first address up to the limit.
    pub closed spec fn host_span(&self) -> (nat, nat) {
        self.slots.span()
    }

    /// The host blocks of its slots, given and free.
    pub closed spec fn host_blocks(&self) -> HostBlocks {
        self.slots
    }

    /// The device bytes its memory stays in.
    pub closed spec fn dev_span(&self) -> (nat, nat) {
        (self.dev.first(), self.dev.limit())
    }

    /// The handle's view, for proofs.
    pub closed spec fn hv(&self) -> HandleView {
        HandleView {
            device: self.device@,
            host: self.host@,
            sid: self.sid@,
            deployment: self.deployment@,
            programs: Seq::empty(),
            log: self.log.entries(),
            captured: self.caps.graphs(),
            graph_comms: self.gcomms@,
            usable: self.usable,
            maybe_in_flight: self.in_flight.entries(),
            live: self.live@,
            number: self.number as nat,
            given: self.grants.given(),
            retired: self.retired@,
            settled: self.settled@,
            hosts: self.hosts@,
            host_given: self.host_given@,
            joins: self.grants.joins(),
        }
    }
}

impl Device for CpuBackend {
    type Ticket = CpuTicket;

    type Completed = CpuDone;

    type Packed = CpuPacked;

    type Slot = CpuSlot;

    closed spec fn view(&self) -> HandleView {
        self.hv()
    }

    /// What every handle keeps from its open check on: the copy launches on its device carry this
    /// backend's digest, its device and host are in the device table, its log is well formed and of
    /// its session and device, its captures are of its device and the next graph's id is new, every
    /// live host byte is a byte of a slot that has a block, and every host range ever given lies in
    /// a block of its row.
    closed spec fn wf(&self) -> bool {
        &&& copies_carry_on(self.deployment@, self.device@, cpu_copy_code())
        &&& is_device(self.deployment@, self.device@)
        &&& is_host(self.deployment@.devices, self.host@)
        &&& self.log.wf()
        &&& self.log.sid() == self.sid@
        &&& self.log.dev() == self.device@
        &&& self.caps.sid() == self.sid@ && self.caps.dev() == self.device@
        &&& self.in_flight.sid() == self.sid@ && self.in_flight.dev() == self.device@
        &&& self.usable ==> self.in_flight.entries().len() == 0
        &&& self.grants.sid() == self.sid@ && self.grants.dev() == self.device@
            && self.grants.joins() == IMap::<CommId, CommPlace>::empty()
        &&& ids_below(self.caps.graphs(), self.next_graph)
        &&& self.dev_id as nat == self.device@.0
        &&& self.host_id as nat == self.host@.0
        &&& self.slots.wf()
        &&& self.hosts@.contains(self.host@)
        &&& forall|i: int|
            0 <= i < self.host_given@.len() ==> self.slots.has(#[trigger] self.host_given@[i])
        &&& forall|x: DeviceId| #[trigger]
            self.hosts@.contains(x) ==> is_host(self.deployment@.devices, x)
        &&& forall|a: Addr| #[trigger]
            self.live@.contains(a) ==> self.hosts@.contains(a.device) && self.slots.holds(a)
        &&& self.retired@ <= self.log.entries().len()
        &&& self.allocs@.len() == self.grants.given().len()
        &&& forall|i: int|
            0 <= i < self.grants.given().len() ==> #[trigger] self.grants.given()[i] == (
                self.device@,
                self.allocs@[i].0 as int,
                self.allocs@[i].1 as nat,
            )
    }

    closed spec fn ticket_slot(t: &CpuTicket) -> Option<SlotView> {
        match &t.slot {
            Some(s) => Some(
                SlotView {
                    device: s.device@,
                    range: s.range,
                    bytes: s.bytes@,
                    holds: s.holds@,
                    on: (s.sid@, DeviceId(s.dev_id as nat), s.number as nat),
                    one_copy: s.one_copy@,
                },
            ),
            None => None,
        }
    }

    closed spec fn ticket_on(t: &CpuTicket) -> (SessionId, DeviceId, nat) {
        (t.submitted().sid(), t.submitted().dev(), t.on.1 as nat)
    }

    closed spec fn packed(p: &CpuPacked) -> Seq<Sent> {
        cpu_sents(DeviceId(p.dev_id as nat), p.calls@)
    }

    closed spec fn packed_comms(p: &CpuPacked) -> ISet<CommId> {
        ISet::empty()
    }

    // verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>
    closed spec fn copy_code() -> Seq<u8> {
        cpu_copy_code()
    }

    closed spec fn slot(s: &CpuSlot) -> SlotView {
        SlotView {
            device: s.device@,
            range: s.range,
            bytes: s.bytes@,
            holds: s.holds@,
            on: (s.sid@, DeviceId(s.dev_id as nat), s.number as nat),
            one_copy: s.one_copy@,
        }
    }

    closed spec fn packed_on(p: &CpuPacked) -> (SessionId, DeviceId, nat) {
        (p.sid@, DeviceId(p.dev_id as nat), p.number as nat)
    }

    proof fn lemma_wf(&self) {
    }

    fn opened(&self) {
    }

    fn device_id(&self) -> (d: u64) {
        self.dev_id
    }

    fn copy_digest() -> (c: Vec<u8>) {
        let mut c: Vec<u8> = Vec::new();
        let mut k: usize = 0;
        while k < 32
            invariant
                k <= 32,
                c@.len() == k,
                forall|j: int| 0 <= j < k ==> c@[j] == 0xc0u8,
            decreases 32 - k,
        {
            c.push(0xc0);
            k += 1;
        }
        assert(c@ =~= cpu_copy_code());
        c
    }
}

impl DeviceRecords for CpuBackend {
    fn records(&self) -> (r: BorrowedRecords<'_>) {
        proof {
            reveal(records_say);
        }
        BorrowedRecords::of(
            &self.log,
            &self.caps,
            &self.grants,
            &self.in_flight,
            Ghost(self.view()),
        )
    }
}

impl DeviceMemory for CpuBackend {
    fn alloc(&mut self, _permit: AllocPermit<'_>, len: u64) -> (r: Result<DevRange, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
            reveal(apart_given);
        }
        if len > usize::MAX as u64 {
            self.usable = false;
            return Err(Fault::ours(FaultKind::Device, FaultOrigin::Backend, OUT_OF_MEMORY, None));
        }
        match self.dev.alloc(&mut self.grants, len as usize) {
            Some((base, gave)) => {
                if base % DEVICE_ALIGN != 0 {
                    self.usable = false;
                    return Err(
                        Fault::ours(FaultKind::Device, FaultOrigin::Contract, MISALIGNED, None),
                    );
                }
                if !apart_from(self.allocs.as_slice(), base, len) {
                    self.usable = false;
                    return Err(
                        Fault::ours(FaultKind::Device, FaultOrigin::Contract, OVERLAP, None),
                    );
                }
                let d = DevRange::new(self.dev_id, base, len);
                let ghost g0 = self.grants.given();
                proof {
                    assert forall|i: int|
                        0 <= i < g0.len() && (#[trigger] g0[i]).0 == d.device() implies g0[i].1
                        + g0[i].2 <= d.base() || d.base() + d.len() <= g0[i].1 || d.len() == 0
                        || g0[i].2 == 0 by {
                        assert(g0[i] == (
                            self.device@,
                            self.allocs@[i].0 as int,
                            self.allocs@[i].1 as nat,
                        ));
                    }
                }
                self.allocs.push((base, len));
                self.grants.keep(gave);
                proof {
                    assert forall|i: int|
                        0 <= i < self.grants.given().len() implies #[trigger] self.grants.given()[i]
                        == (self.device@, self.allocs@[i].0 as int, self.allocs@[i].1 as nat) by {
                        if i < g0.len() {
                            assert(self.allocs@[i] == old(self).allocs@[i]);
                        }
                    }
                    assert(self.view() =~= (HandleView {
                        given: old(self).view().given.push((d.device(), d.base() as int, d.len())),
                        ..old(self).view()
                    }));
                }
                Ok(d)
            },
            None => {
                self.usable = false;
                Err(Fault::ours(FaultKind::Device, FaultOrigin::Backend, OUT_OF_MEMORY, None))
            },
        }
    }

    /// A slot at the addresses of the free block of its row and size given back last, else of a new
    /// block. Its bytes are fresh zeros either way.
    fn alloc_slot(&mut self, _permit: AllocPermit<'_>, host: u64, len: u64, one_copy: bool) -> (r:
        Result<CpuSlot, Fault>)
        ensures
            r matches Ok(s) ==> final(self).host_blocks().gave(Self::slot(&s).range),
            len <= usize::MAX && old(self).host_blocks().free_for(DeviceId(host as nat), len as nat)
                ==> {
                &&& r is Ok
                &&& final(self).host_blocks().next() == old(self).host_blocks().next()
            },
    {
        proof {
            reveal(same_handle);
        }
        if len > usize::MAX as u64 {
            self.usable = false;
            return Err(Fault::ours(FaultKind::Device, FaultOrigin::Backend, OUT_OF_MEMORY, None));
        }
        let range = match self.slots.take(host, len) {
            Some(r) => r,
            None => {
                self.usable = false;
                return Err(
                    Fault::ours(FaultKind::Device, FaultOrigin::Backend, OUT_OF_MEMORY, None),
                );
            },
        };
        let bytes = zeros(len as usize);
        proof {
            assert forall|a: Addr| #[trigger] range.addrs().contains(a) implies !old(
                self,
            ).live@.contains(a) by {
                if old(self).live@.contains(a) {
                    assert(old(self).slots.holds(a));
                }
            }
            assert(range.addrs().disjoint(old(self).view().live));
        }
        let ghost g0 = self.host_given@;
        proof {
            reveal(apart_from_other_devices);
            assert forall|i: int|
                0 <= i < g0.len() && (#[trigger] g0[i]).device()
                    != range.device() implies range.len() == 0 || g0[i].len() == 0 || g0[i].base()
                + g0[i].len() <= range.base() || range.base() + range.len() <= g0[i].base() by {
                assert(old(self).slots.has(g0[i]));
            }
        }
        self.live = Ghost(self.live@.union(range.addrs()));
        self.host_given = Ghost(g0.push(range));
        proof {
            assert forall|i: int| 0 <= i < self.host_given@.len() implies self.slots.has(
                #[trigger] self.host_given@[i],
            ) by {
                if i < g0.len() {
                    assert(old(self).slots.has(g0[i]));
                }
            }
            assert forall|a: Addr| #[trigger] self.live@.contains(a) implies self.hosts@.contains(
                a.device,
            ) && self.slots.holds(a) by {
                assert(old(self).live@.contains(a) || range.addrs().contains(a));
            }
        }
        Ok(
            CpuSlot {
                range,
                device: self.device,
                bytes,
                holds: Ghost(None),
                dev_id: self.dev_id,
                number: self.number,
                sid: self.sid,
                one_copy: Ghost(one_copy),
            },
        )
    }

    /// Another handle's slot gives no block back here: a slot of this handle may have the block at
    /// its addresses. In its owner the block stays given for good: the addresses leak and are never
    /// given twice. Its bytes are the slot's own `Vec`, which no handle lists, so they are freed
    /// with it.
    fn free_slot(&mut self, s: CpuSlot)
        ensures
            old(self).host_blocks().gave(Self::slot(&s).range)
                ==> final(self).host_blocks().free_for(
                Self::slot(&s).range.device(),
                Self::slot(&s).range.len(),
            ),
    {
        proof {
            reveal(same_handle);
        }
        if s.dev_id == self.dev_id && s.number == self.number {
            self.slots.give_back(&s.range);
        }
        self.live = Ghost(self.live@.difference(s.range.addrs()));
    }

    fn fill_slot<'a>(_permit: HostExecPermit<'a>, s: &'a mut CpuSlot, bytes: &[u8]) {
        let v = sub_bytes(bytes, 0, bytes.len());
        assert(v@ =~= bytes@);
        s.bytes = v;
        s.holds = Ghost(None);
    }

    fn slot_read<'a>(_permit: HostReadPermit<'a>, s: &'a CpuSlot) -> (v: Vec<u8>) {
        let v = sub_bytes(s.bytes.as_slice(), 0, s.bytes.len());
        assert(v@ =~= s.bytes@);
        v
    }

    fn slot_range(s: &CpuSlot) -> (r: DevRange) {
        s.range
    }
}

impl DeviceStream for CpuBackend {
    fn pack(&mut self, x: &PackIn) -> (r: Result<CpuPacked, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        // This device joins no communicator, so a launch that names one is refused.
        let none = JoinedCommunicators::none();
        if parts_refusal(x.launches, self.dev_id, &none).is_some() {
            return Err(unfit());
        }
        let resolved = match resolve(x, self.dev_id, &none) {
            Ok(v) => v,
            Err(u) => return Err(u.fault()),
        };
        match calls_of(&resolved, self.dev_id) {
            Some(calls) => {
                if has_empty(calls.as_slice()) {
                    return Err(empty());
                }
                if !self.dev.knows(calls.as_slice()) {
                    return Err(
                        Fault::ours(
                            FaultKind::NotEnqueued,
                            FaultOrigin::Backend,
                            UNKNOWN_KERNEL,
                            None,
                        ),
                    );
                }
                assert(DeviceId(self.dev_id as nat) == self.device@);
                Ok(CpuPacked { calls, dev_id: self.dev_id, number: self.number, sid: self.sid })
            },
            None => Err(unfit()),
        }
    }

    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &CpuPacked,
        waits: &Waits<Self>,
        record: bool,
    ) -> (r: Result<Option<CpuTicket>, Fault>) {
        proof {
            reveal(pushed);
            reveal(kept);
            reveal(same_handle);
        }
        if op.dev_id != self.dev_id || op.number != self.number {
            return Err(other_handle());
        }
        let held = held_of(waits.device, &waits.host, waits.sid);
        let ghost known = held_known(held.tickets@, held.dones@);
        let ghost hw = held_waits(held.tickets@, held.dones@);
        let ghost mut nq: nat = 0;
        proof {
            nq = lemma_number_after(&self.log, &held);
            assert(DeviceId(op.dev_id as nat) == self.device@);
        }
        match cpu_launch(&mut self.log, at, stream, held, &mut self.dev, &op.calls, record) {
            Ok(ran) => {
                proof {
                    reveal(recorded);
                    assert(num_after(
                        old(self).log.entries(),
                        known,
                        entry_num(self.log.entries().last()),
                    ));
                    let v0 = old(self).view();
                    let v1 = self.view();
                    let s1 = v1.log.last();
                    assert(v1.log == v0.log.push(s1));
                    assert(v1.sid == v0.sid && v1.device == v0.device);
                    assert(s1 == (Submission::Op {
                        at: at@,
                        num: entry_num(s1),
                        stream: stream as nat,
                        sent: Self::packed(op),
                        staged: None,
                        waits: waits_of(
                            waits.sid@,
                            ticket_sets(waits.device@),
                            done_sets(waits.host@),
                        ),
                        known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    }));
                }
                if record {
                    match ran.ticket {
                        Some(tok) => {
                            let t = CpuTicket { tok, slot: None, on: (self.dev_id, self.number) };
                            proof {
                                assert(tokens(&t) == entry_tokens(
                                    old(self).view().sid,
                                    old(self).view().device,
                                    self.view().log.last(),
                                ));
                            }
                            Ok(Some(t))
                        },
                        None => Err(unfit()),
                    }
                } else {
                    Ok(None)
                }
            },
            Err(RunFault::UnknownKernel) => {
                proof {
                    assert(kept(old(self).view(), self.view(), true));
                }
                Err(Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Backend, UNKNOWN_KERNEL, None))
            },
            Err(RunFault::OutOfRange) => {
                self.usable = false;
                self.settled = Ghost(false);
                let ghost q = seq![
                    Submission::Op {
                        at: at@,
                        num: nq,
                        stream: stream as nat,
                        sent: cpu_sents(self.device@, op.calls@),
                        staged: None,
                        waits: hw,
                        known,
                    },
                ];
                record_in_flight(&mut self.in_flight, Ghost(q[0]));
                proof {
                    assert(num_after(old(self).log.entries(), known, nq));
                    assert(self.in_flight.entries() =~= q);
                    assert(!self.view().usable && self.view().log == old(self).view().log);
                    assert(self.view().maybe_in_flight == seq![
                        Submission::Op {
                            at: at@,
                            num: nq,
                            stream: stream as nat,
                            sent: Self::packed(op),
                            staged: None,
                            waits: waits_of(
                                waits.sid@,
                                ticket_sets(waits.device@),
                                done_sets(waits.host@),
                            ),
                            known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                        },
                    ]);
                }
                Err(Fault::ours(FaultKind::Device, FaultOrigin::Backend, OUT_OF_RANGE, None))
            },
        }
    }

    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: CpuSlot,
        dst: &DevRange,
        waits: &Waits<Self>,
    ) -> (r: Result<CpuTicket, (Fault, Option<CpuSlot>)>) {
        proof {
            reveal(pushed);
            reveal(kept);
            reveal(same_handle);
        }
        if slot.dev_id != self.dev_id || slot.number != self.number {
            return Err((other_handle(), Some(slot)));
        }
        if dst.device_id() != self.dev_id {
            return Err((other_row(), Some(slot)));
        }
        if slot.bytes.len() as u64 != dst.length() {
            return Err((other_length(), Some(slot)));
        }
        if dst.length() == 0 {
            return Err((empty(), Some(slot)));
        }
        let held = held_of(waits.device, &waits.host, waits.sid);
        let ghost known = held_known(held.tickets@, held.dones@);
        match cpu_write(
            &mut self.log,
            at,
            stream,
            held,
            &mut self.dev,
            CpuStore {
                src: Ghost(slot.range.addr()),
                dst: dst.base_addr(),
                bytes: slot.bytes.as_slice(),
            },
        ) {
            Ok(ran) => {
                proof {
                    reveal(recorded);
                    lemma_one_copy(slot.range, *dst);
                    lemma_staged(*dst, slot.bytes@);
                    assert(num_after(
                        old(self).log.entries(),
                        known,
                        entry_num(self.log.entries().last()),
                    ));
                    let v0 = old(self).view();
                    let v1 = self.view();
                    let s1 = v1.log.last();
                    assert(v1.log == v0.log.push(s1));
                    assert(v1.sid == v0.sid && v1.device == v0.device);
                    assert(s1 == (Submission::Op {
                        at: at@,
                        num: entry_num(s1),
                        stream: stream as nat,
                        sent: seq![
                            copy_sent(Self::copy_code(), seq![(Self::slot(&slot).range, *dst)]),
                        ],
                        staged: Some(staged_mem(*dst, Self::slot(&slot).bytes)),
                        waits: waits_of(
                            waits.sid@,
                            ticket_sets(waits.device@),
                            done_sets(waits.host@),
                        ),
                        known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    }));
                }
                match ran.ticket {
                    Some(tok) => Ok(
                        CpuTicket { tok, slot: Some(slot), on: (self.dev_id, self.number) },
                    ),
                    None => Err((out_of_range(), Some(slot))),
                }
            },
            Err(_) => Err((out_of_range(), Some(slot))),
        }
    }

    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: CpuSlot,
        waits: &Waits<Self>,
    ) -> (r: Result<CpuTicket, (Fault, Option<CpuSlot>)>) {
        proof {
            reveal(pushed);
            reveal(kept);
            reveal(same_handle);
        }
        if slot.dev_id != self.dev_id || slot.number != self.number {
            return Err((other_handle(), Some(slot)));
        }
        if src.device_id() != self.dev_id {
            return Err((other_row(), Some(slot)));
        }
        if slot.bytes.len() as u64 != src.length() {
            return Err((other_length(), Some(slot)));
        }
        let mut slot = slot;
        let len = src.length();
        if len == 0 {
            return Err((empty(), Some(slot)));
        }
        if len > usize::MAX as u64 {
            return Err((out_of_range(), Some(slot)));
        }
        let held = held_of(waits.device, &waits.host, waits.sid);
        let ghost known = held_known(held.tickets@, held.dones@);
        match cpu_read(
            &mut self.log,
            at,
            stream,
            held,
            &self.dev,
            CpuLoad { src: src.base_addr(), len: len as usize, dst: Ghost(slot.range.addr()) },
        ) {
            Ok((bytes, ran)) => {
                proof {
                    reveal(recorded);
                    lemma_one_copy(*src, slot.range);
                    assert(num_after(
                        old(self).log.entries(),
                        known,
                        entry_num(self.log.entries().last()),
                    ));
                    let v0 = old(self).view();
                    let v1 = self.view();
                    let s1 = v1.log.last();
                    assert(v1.log == v0.log.push(s1));
                    assert(v1.sid == v0.sid && v1.device == v0.device);
                    assert(s1 == (Submission::Op {
                        at: at@,
                        num: entry_num(s1),
                        stream: stream as nat,
                        sent: seq![
                            copy_sent(Self::copy_code(), seq![(*src, Self::slot(&slot).range)]),
                        ],
                        staged: None,
                        waits: waits_of(
                            waits.sid@,
                            ticket_sets(waits.device@),
                            done_sets(waits.host@),
                        ),
                        known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    }));
                }
                slot.bytes = bytes;
                slot.holds = Ghost(Some(at@));
                match ran.ticket {
                    Some(tok) => Ok(
                        CpuTicket { tok, slot: Some(slot), on: (self.dev_id, self.number) },
                    ),
                    None => Err((out_of_range(), Some(slot))),
                }
            },
            Err(_) => Err((out_of_range(), Some(slot))),
        }
    }

    fn saw(&mut self, done: Tracked<Seq<&CpuDone>>) {
        proof {
            reveal(same_handle);
        }
        let tracked ds = coral_runtime_plugin::plugin::held::dones_held(done.borrow(), done@.len());
        let ghost dsets = Seq::new(done@.len(), |i: int| dones(done@[i]));
        proof {
            assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).tokens() == dsets[i]
                && ds[i].sid() == self.sid@ by {
                reveal(coral_runtime_plugin::plugin::held::evidence_of);
            }
            lemma_held(Seq::<&Submitted>::empty(), ds, self.sid@, Seq::empty(), dsets);
        }
        record_saw(&mut self.log, Tracked(ds));
        proof {
            reveal(saw_pushed);
            reveal(recorded);
            assert(num_after(
                old(self).log.entries(),
                known_of(Seq::empty(), dsets),
                entry_num(self.log.entries().last()),
            ));
        }
    }

    fn host_wait(&mut self, t: &CpuTicket) -> (r: Result<Tracked<CpuDone>, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
            reveal(dones_of);
            reveal(completes);
        }
        if t.on.0 != self.dev_id || t.on.1 != self.number {
            self.usable = false;
            return Err(other_handle());
        }
        let d = cpu_done(&self.log, &t.tok);
        let tracked cd = CpuDone { d: SeenEnd::of(d.get()) };
        Ok(Tracked(cd))
    }

    fn host_query(&mut self, t: &CpuTicket) -> (r: Result<Option<Tracked<CpuDone>>, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
            reveal(dones_of);
            reveal(completes);
        }
        if t.on.0 != self.dev_id || t.on.1 != self.number {
            self.usable = false;
            return Err(other_handle());
        }
        let d = cpu_done(&self.log, &t.tok);
        let tracked cd = CpuDone { d: SeenEnd::of(d.get()) };
        Ok(Some(Tracked(cd)))
    }

    /// This device runs no collective, so nothing is ever aborted.
    fn no_abort_yet(&self) -> (r: Result<(), Fault>) {
        Ok(())
    }

    fn recycle_event(&mut self, t: CpuTicket, c: Tracked<&CpuDone>) -> (s: Option<CpuSlot>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        t.slot
    }

    /// Every CPU call has returned, so nothing handed to this device is still running.
    fn drain(&mut self) -> (r: Result<Drained, Fault>) {
        self.retired = Ghost(self.log.entries().len());
        self.settled = Ghost(true);
        proof {
            assert(self.view() =~= (HandleView {
                retired: old(self).view().log.len(),
                settled: true,
                ..old(self).view()
            }));
        }
        Ok(Drained::Clean)
    }

    /// Every CPU call has returned, so nothing runs here.
    fn close(self) -> (r: Result<(), Fault>) {
        Ok(())
    }

    /// Every CPU call has returned, so no work may still touch this device's memory: it goes with
    /// the handle.
    fn abandon(self) {
    }
}

impl DeviceGraph for CpuBackend {
    type Graph = CpuGraph;

    closed spec fn graph_id(g: &CpuGraph) -> nat {
        g.cap.id()
    }

    closed spec fn graph_on(g: &CpuGraph) -> (SessionId, DeviceId, nat) {
        (g.sid@, DeviceId(g.dev_id as nat), g.number as nat)
    }

    /// A packed op of another handle is refused, and so is a graph past the last id; no op at all
    /// is a graph that runs nothing. A refusal ends the handle, as the trait asks. The CPU runs one
    /// call after the other, so the order is one lane, which keeps whatever `needs` asks.
    fn capture(&mut self, ops: &[&CpuPacked], needs: RaggedRef<'_, usize>) -> (r: Result<
        (CpuGraph, LaneOrder),
        Fault,
    >) {
        let mut i: usize = 0;
        while i < ops.len()
            invariant
                i <= ops@.len(),
                *self == *old(self),
                old(self).wf(),
            decreases ops@.len() - i,
        {
            if ops[i].dev_id != self.dev_id || ops[i].number != self.number {
                self.usable = false;
                return Err(other_handle());
            }
            i += 1;
        }
        let id = self.next_graph;
        if id == u64::MAX {
            self.usable = false;
            return Err(unfit());
        }
        let calls = kept_calls(ops, self.device);
        let cap = cpu_capture(&mut self.caps, id, calls);
        let order = LaneOrder::one_lane(ops.len());
        proof {
            lemma_chain_keeps(
                self.caps.graphs()[id as nat],
                ops_packed::<Self>(ops@),
                order.view(),
            );
        }
        self.next_graph = id + 1;
        self.gcomms = Ghost(
            self.gcomms@.insert(
                id as nat,
                ISet::new(
                    |c: CommId|
                        exists|i: int|
                            0 <= i < ops@.len() && #[trigger] Self::packed_comms(ops@[i]).contains(
                                c,
                            ),
                ),
            ),
        );
        Ok((CpuGraph { cap, dev_id: self.dev_id, number: self.number, sid: self.sid }, order))
    }

    fn replay(
        &mut self,
        stream: u32,
        g: &CpuGraph,
        shape: Ghost<ReplayShape>,
        waits: &Waits<Self>,
        record: bool,
    ) -> (r: Result<Option<CpuTicket>, Fault>) {
        proof {
            reveal(pushed);
            reveal(kept);
            reveal(same_handle);
        }
        if g.dev_id != self.dev_id || g.number != self.number {
            return Err(other_handle());
        }
        let held = held_of(waits.device, &waits.host, waits.sid);
        let ghost known = held_known(held.tickets@, held.dones@);
        let ghost hw = held_waits(held.tickets@, held.dones@);
        let ghost mut nq: nat = 0;
        proof {
            nq = lemma_number_after(&self.log, &held);
        }
        match cpu_replay(&mut self.log, shape, stream, held, &mut self.dev, &g.cap, record) {
            Ok(ran) => {
                proof {
                    reveal(recorded);
                    assert(num_after(
                        old(self).log.entries(),
                        known,
                        entry_num(self.log.entries().last()),
                    ));
                    let v0 = old(self).view();
                    let v1 = self.view();
                    let s1 = v1.log.last();
                    assert(v1.log == v0.log.push(s1));
                    assert(v1.sid == v0.sid && v1.device == v0.device);
                    assert(s1 == (Submission::Replay {
                        launches: shape@.0,
                        num: entry_num(s1),
                        stream: stream as nat,
                        graph: Self::graph_id(g),
                        node_of: shape@.1,
                        edges: shape@.2,
                        waits: waits_of(
                            waits.sid@,
                            ticket_sets(waits.device@),
                            done_sets(waits.host@),
                        ),
                        known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    }));
                }
                if record {
                    match ran.ticket {
                        Some(tok) => {
                            let t = CpuTicket { tok, slot: None, on: (self.dev_id, self.number) };
                            proof {
                                assert(tokens(&t) == entry_tokens(
                                    old(self).view().sid,
                                    old(self).view().device,
                                    self.view().log.last(),
                                ));
                            }
                            Ok(Some(t))
                        },
                        None => Err(unfit()),
                    }
                } else {
                    Ok(None)
                }
            },
            Err(RunFault::UnknownKernel) => {
                proof {
                    assert(kept(old(self).view(), self.view(), true));
                }
                Err(Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Backend, UNKNOWN_KERNEL, None))
            },
            Err(RunFault::OutOfRange) => {
                self.usable = false;
                self.settled = Ghost(false);
                let ghost q = seq![
                    Submission::Replay {
                        launches: shape@.0,
                        num: nq,
                        stream: stream as nat,
                        graph: Self::graph_id(g),
                        node_of: shape@.1,
                        edges: shape@.2,
                        waits: hw,
                        known,
                    },
                ];
                record_in_flight(&mut self.in_flight, Ghost(q[0]));
                proof {
                    assert(num_after(old(self).log.entries(), known, nq));
                    assert(self.in_flight.entries() =~= q);
                    assert(!self.view().usable && self.view().log == old(self).view().log);
                    assert(self.view().maybe_in_flight == seq![
                        Submission::Replay {
                            launches: shape@.0,
                            num: nq,
                            stream: stream as nat,
                            graph: Self::graph_id(g),
                            node_of: shape@.1,
                            edges: shape@.2,
                            waits: waits_of(
                                waits.sid@,
                                ticket_sets(waits.device@),
                                done_sets(waits.host@),
                            ),
                            known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                        },
                    ]);
                }
                Err(Fault::ours(FaultKind::Device, FaultOrigin::Backend, OUT_OF_RANGE, None))
            },
        }
    }

    /// The graph's calls go with it; its record stays in the captures, and its id is never given
    /// again.
    fn destroy_graph(&mut self, g: CpuGraph) -> (r: Result<(), Fault>) {
        proof {
            reveal(same_handle);
        }
        if g.dev_id != self.dev_id || g.number != self.number {
            self.usable = false;
            return Err(other_handle());
        }
        self.gcomms = Ghost(self.gcomms@.remove(g.cap.id()));
        Ok(())
    }
}

impl DeviceCollective for CpuBackend {
    type Comm = CpuComm;

    closed spec fn comm_id(c: &CpuComm) -> CommId {
        CommId(0)
    }

    closed spec fn comm_on(c: &CpuComm) -> (SessionId, DeviceId, nat) {
        (0, DeviceId(0), 0)
    }

    fn joined_at(&self) -> (r: JoinedCommunicators) {
        JoinedCommunicators::none()
    }

    fn end_comms(&mut self, all: Vec<CpuComm>) -> (r: Result<(), Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        self.usable = false;
        Ok(())
    }

    /// This device joins no communicator, so nothing of it waits for another device.
    fn abort_comm(&mut self) -> (r: Result<(), Fault>) {
        self.usable = false;
        Ok(())
    }
}

} // verus!
#[cfg(test)]
mod test_open;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod host_tests;
