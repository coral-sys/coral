//! **What the raw calls ask before any device call, proved**: an op's calls become what the device
//! takes ([`ready`]), a copy's ranges become addresses ([`copy_pairs`]), or they are refused by a
//! code that names the call or the pair. A word is passed as the plan resolved it, a pointer only
//! of this device, a number only at a width that holds it. That a raw call makes the vendor's call
//! from what is given here is trusted.
use super::{CopyDevices, KernelCall};
#[cfg(verus_keep_ghost)]
use super::{has_collective, has_library, sent_of};
use crate::backend::comms::{REFUSED_COLLECTIVE_NO_COMM, REFUSED_COMM_NOT_COLLECTIVE};
use crate::backend::{
    REFUSED_COPY_DEVICE, REFUSED_COPY_LENGTH, REFUSED_COPY_OVERLAP, REFUSED_GRID, REFUSED_MIXED,
    REFUSED_PTR_DEVICE, REFUSED_SCALAR, REFUSED_SIZES, REFUSED_WORDS, REFUSED_ZERO_COPY,
    REFUSED_ZERO_GRID, UNKNOWN_KERNEL,
};
use crate::device::{comm::CollCall, KernelHandle};
use crate::layout::MapAt;
use crate::lib_words;
#[cfg(verus_keep_ghost)]
use crate::lib_words::{is_address, is_number};
#[cfg(verus_keep_ghost)]
use crate::pack::{words_are, words_of};
use crate::pack::{launch_words, PassedWords, Slot};
use coral_driver_ffi::gpu::CollOp;
use coral_driver_ffi::{LibRun, RawAddr};
use coral_runtime_plugin::plugin::backend::DevRange;
use coral_runtime_plugin::plugin::resolve::ResolvedWord;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::slot_word_valid;
use vstd::prelude::*;

verus! {

/// What a collective's call is made of: the driver's plain data, for the proofs to read.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExCollCall(CollCall);

/// One more than the largest number of `width` bytes, for a width of 4 or 8.
spec fn numbers_of(width: u64) -> int {
    if width == 4 {
        0x1_0000_0000
    } else {
        0x1_0000_0000_0000_0000
    }
}

/// **`s` passes the word `w` on device `dev`**: an address of that device, a null, or a number that
/// its width holds, as that many bytes in two's complement.
pub closed spec fn slot_is(w: ResolvedWord, dev: u64, s: Slot) -> bool {
    match w {
        ResolvedWord::Ptr { device, offset } => device == dev && s == Slot::Ptr(offset),
        ResolvedWord::Null => s is Null,
        ResolvedWord::Scalar { value, width } => {
            &&& slot_word_valid(w.den())
            &&& s is Scalar && s->width == width
            &&& s->value == if value < 0 {
                value + numbers_of(width)
            } else {
                value as int
            }
        },
    }
}

/// Each of `slots` passes the word at its place.
pub closed spec fn slots_are(words: Seq<ResolvedWord>, dev: u64, slots: Seq<Slot>) -> bool {
    &&& slots.len() == words.len()
    &&& forall|i: int| 0 <= i < words.len() ==> slot_is(words[i], dev, #[trigger] slots[i])
}

/// **A resolved word as the bindings' slot, on device `dev`.** A pointer passes only when it
/// names `dev`: the record keeps its device, so another device's address would make the entry
/// speak of other bytes. A scalar of width 4 or 8 whose value is in that width's range
/// (`[-2^(8w-1), 2^(8w))`, as the core's `word_ok` asks) is passed as its two's complement
/// bytes, which name the same integer. Any other width or value is refused, never masked.
pub fn slot_of(w: &ResolvedWord, dev: u64) -> (r: Result<Slot, i32>)
    ensures
        r matches Ok(s) ==> slot_is(*w, dev, s),
{
    match *w {
        ResolvedWord::Ptr { device, offset } => if device == dev {
            Ok(Slot::Ptr(offset))
        } else {
            Err(REFUSED_PTR_DEVICE)
        },
        ResolvedWord::Null => Ok(Slot::Null),
        ResolvedWord::Scalar { value, width } => {
            if !lib_words::fits(value, width) {
                return Err(REFUSED_SCALAR);
            }
            reveal(slot_word_valid);
            let all: i128 = if width == 4 {
                0x1_0000_0000
            } else {
                0x1_0000_0000_0000_0000
            };
            let bytes = if value < 0 {
                value + all
            } else {
                value
            };
            Ok(Slot::Scalar { value: bytes as u64, width: width as u8 })
        },
    }
}

fn slots_of(words: &[ResolvedWord], dev: u64) -> (r: Result<Vec<Slot>, i32>)
    ensures
        r matches Ok(s) ==> slots_are(words@, dev, s@),
{
    let mut out: Vec<Slot> = Vec::with_capacity(words.len());
    while out.len() < words.len()
        invariant
            out@.len() <= words@.len(),
            forall|i: int| 0 <= i < out@.len() ==> slot_is(words@[i], dev, #[trigger] out@[i]),
        decreases words@.len() - out@.len(),
    {
        let s = slot_of(&words[out.len()], dev)?;
        out.push(s);
    }
    Ok(out)
}

/// **One kernel launch as the device takes it.**
pub struct TakenKernel {
    /// The kernel.
    pub kernel: KernelHandle,
    /// The call's words, as slots.
    pub slots: Vec<Slot>,
    /// What is passed for each parameter.
    pub words: PassedWords,
    /// The bytes of each parameter.
    pub sizes: Vec<usize>,
    /// The grid.
    pub grid: [u32; 3],
}

/// **An op as the device takes it**: launches of kernels, or a single call of a library.
pub enum TakenOp {
    /// Kernels, in order.
    Kernels(Vec<TakenKernel>),
    /// One BLASLt product.
    Pick(LibRun),
    /// This rank's part of one collective.
    Coll(CollCall),
}

/// **`c` has a communicator if it is a collective, and only then.** What a graph lets run beside a
/// collective is read there (the core's `nothing_beside_a_collective`).
pub closed spec fn comm_fits(c: KernelCall) -> bool {
    c.coll is Some <==> sent_of(c.call).comm is Some
}

/// **`k` is the call `c` on device `dev`**: its kernel, its own words, each parameter made of them,
/// and its grid, which is not empty.
#[verifier::prophetic]
pub closed spec fn kernel_is<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    c: KernelCall,
    dev: u64,
    k: TakenKernel,
    encode: F,
) -> bool {
    &&& c.pick is None && c.coll is None && c.kernel == Some(k.kernel)
    &&& slots_are(c.call.words@, dev, k.slots@) && k.sizes@ == c.sizes@
    &&& words_are(k.slots@, c.sizes@, c.by_value@, words_of(k.words, k.slots@), encode)
    &&& c.call.grid@ == k.grid@ && forall|i: int| 0 <= i < 3 ==> #[trigger] k.grid@[i] > 0
    &&& comm_fits(c)
}

/// `run` is the product `pick` of the words `w`: which word is which operand is `lib_words`'.
pub closed spec fn product_is(pick: u32, w: Seq<ResolvedWord>, dev: u64, run: LibRun) -> bool {
    &&& run.pick == pick && w.len() == lib_words::PRODUCT_WORDS
    &&& is_address(w[lib_words::WEIGHT as int], dev, run.addrs@[0]) && run.addrs@[0] != 0
    &&& is_address(w[lib_words::X as int], dev, run.addrs@[1]) && run.addrs@[1] != 0
    &&& is_address(w[lib_words::D as int], dev, run.addrs@[2]) && run.addrs@[2] != 0
        && run.addrs@[3] == run.addrs@[2]
    &&& is_number(w[lib_words::ROWS as int], run.m)
    &&& is_address(w[lib_words::WORKSPACE as int], dev, run.workspace) || (
    w[lib_words::WORKSPACE as int] is Null && run.workspace == 0)
    &&& is_number(w[lib_words::WORKSPACE_LEN as int], run.workspace_len)
}

/// The collective that a launch names by `op`; `None` for one that is not served.
pub closed spec fn op_named(op: u8) -> Option<CollOp> {
    if op == lib_words::ALL_REDUCE {
        Some(CollOp::AllReduceSum)
    } else if op == lib_words::ALL_GATHER {
        Some(CollOp::AllGather)
    } else if op == lib_words::REDUCE_SCATTER {
        Some(CollOp::ReduceScatterSum)
    } else {
        None
    }
}

/// `call` is the collective `op` of the words `w`: from the first to the last of its buffers, of a
/// count that is not 0.
pub closed spec fn collective_is(
    op: u8,
    dtype: i32,
    w: Seq<ResolvedWord>,
    dev: u64,
    call: CollCall,
) -> bool {
    let last = w.len() - 1;
    &&& op_named(op) == Some(call.op) && call.dtype == dtype && call.count != 0
    &&& w.len() == if op == lib_words::ALL_REDUCE {
        2int
    } else {
        3
    }
    &&& is_address(w[0], dev, call.send) && is_address(w[last - 1], dev, call.recv)
    &&& is_number(w[last], call.count as u64)
}

/// **`op` is what `calls` ask of device `dev`**: each call a kernel, in order, or a library's call
/// that stands alone.
#[verifier::prophetic]
pub closed spec fn op_is<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    calls: Seq<KernelCall>,
    dev: u64,
    op: TakenOp,
    encode: F,
) -> bool {
    match op {
        TakenOp::Kernels(ks) => ks@.len() == calls.len() && forall|i: int|
            0 <= i < calls.len() ==> kernel_is(calls[i], dev, #[trigger] ks@[i], encode),
        TakenOp::Pick(run) => calls.len() == 1 && calls[0].coll is None && calls[0].pick is Some
            && comm_fits(calls[0]) && product_is(calls[0].pick->0, calls[0].call.words@, dev, run),
        TakenOp::Coll(call) => calls.len() == 1 && calls[0].pick is None && calls[0].coll is Some
            && comm_fits(calls[0]) && collective_is(
            (calls[0].coll->0).0,
            (calls[0].coll->0).1,
            calls[0].call.words@,
            dev,
            call,
        ),
    }
}

/// **`op` is made of `calls` for device `dev`**, as a raw call asks it: `op_is` without what each
/// parameter is made of, which holds the driver's bytes of a tensor map.
pub closed spec fn op_of(calls: Seq<KernelCall>, dev: u64, op: TakenOp) -> bool {
    match op {
        TakenOp::Kernels(ks) => ks@.len() == calls.len() && forall|i: int|
            0 <= i < calls.len() ==> {
                let k = #[trigger] ks@[i];
                &&& calls[i].pick is None && calls[i].coll is None
                &&& calls[i].kernel == Some(k.kernel) && k.sizes@ == calls[i].sizes@
                &&& slots_are(calls[i].call.words@, dev, k.slots@)
                &&& calls[i].call.grid@ == k.grid@ && comm_fits(calls[i])
            },
        TakenOp::Pick(run) => calls.len() == 1 && calls[0].pick is Some && calls[0].coll is None
            && comm_fits(calls[0]) && product_is(calls[0].pick->0, calls[0].call.words@, dev, run),
        TakenOp::Coll(call) => calls.len() == 1 && calls[0].coll is Some && comm_fits(calls[0])
            && collective_is(
            (calls[0].coll->0).0,
            (calls[0].coll->0).1,
            calls[0].call.words@,
            dev,
            call,
        ),
    }
}

/// **`ops` are made of the calls of `groups`**, op by op, as `op_of`.
pub closed spec fn ops_of(groups: Seq<&[KernelCall]>, dev: u64, ops: Seq<TakenOp>) -> bool {
    &&& ops.len() == groups.len()
    &&& forall|i: int| 0 <= i < groups.len() ==> op_of(groups[i]@, dev, #[trigger] ops[i])
}

/// An op's kind is that of its calls: kernels alone, one product, or one collective.
proof fn lemma_op_kind(calls: Seq<KernelCall>, dev: u64, op: TakenOp)
    requires
        op_of(calls, dev, op),
    ensures
        has_library(calls) == !(op is Kernels),
        has_collective(calls) == (op is Coll),
{
    match op {
        TakenOp::Kernels(ks) => {
            assert forall|i: int| 0 <= i < calls.len() implies (#[trigger] calls[i]).pick is None
                && calls[i].coll is None by {
                let k = ks@[i];
            }
        },
        TakenOp::Pick(_) => {
            assert(calls[0].pick is Some);
        },
        TakenOp::Coll(_) => {
            assert(calls[0].coll is Some);
        },
    }
}

/// So it is of each op of a capture.
pub proof fn lemma_op_kinds(groups: Seq<&[KernelCall]>, dev: u64, ops: Seq<TakenOp>)
    requires
        ops_of(groups, dev, ops),
    ensures
        ops.len() == groups.len(),
        forall|i: int|
            0 <= i < ops.len() ==> has_library(groups[i]@) == !((#[trigger] ops[i]) is Kernels)
                && has_collective(groups[i]@) == (ops[i] is Coll),
{
    assert forall|i: int| 0 <= i < ops.len() implies has_library(groups[i]@) == !((
    #[trigger] ops[i]) is Kernels) && has_collective(groups[i]@) == (ops[i] is Coll) by {
        lemma_op_kind(groups[i]@, dev, ops[i]);
    }
}

/// A call that has a communicator is a collective.
pub proof fn lemma_comm_of_a_collective(
    groups: Seq<&[KernelCall]>,
    dev: u64,
    ops: Seq<TakenOp>,
    i: int,
    k: int,
)
    requires
        ops_of(groups, dev, ops),
        0 <= i < groups.len() && 0 <= k < groups[i]@.len(),
        sent_of(groups[i]@[k].call()).comm is Some,
    ensures
        has_collective(groups[i]@),
{
    assert(op_of(groups[i]@, dev, ops[i]));
    if let TakenOp::Kernels(ks) = ops[i] {
        let one = ks@[k];
    }
    assert(comm_fits(groups[i]@[k]));
}

/// What `ready` gives is made of its calls.
pub proof fn lemma_op_of<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    calls: Seq<KernelCall>,
    dev: u64,
    op: TakenOp,
    encode: F,
)
    requires
        op_is(calls, dev, op, encode),
    ensures
        op_of(calls, dev, op),
{
}

/// What `ready_ops` gives is made of its calls.
pub proof fn lemma_ops_of<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    groups: Seq<&[KernelCall]>,
    dev: u64,
    ops: Seq<TakenOp>,
    encode: F,
)
    requires
        ops.len() == groups.len(),
        forall|i: int| 0 <= i < groups.len() ==> op_is(groups[i]@, dev, #[trigger] ops[i], encode),
    ensures
        ops_of(groups, dev, ops),
{
    assert forall|i: int| 0 <= i < groups.len() implies op_of(
        groups[i]@,
        dev,
        #[trigger] ops[i],
    ) by {
        lemma_op_of(groups[i]@, dev, ops[i], encode);
    }
}

/// **Op `calls` as device `dev` takes it** (`op_is`), or the vendor code of the first refusal,
/// which names the call by its place after `from`. This is the one check of what `pack`, a launch
/// and a capture refuse before any device call. A product or a collective beside another call is
/// refused (`REFUSED_MIXED`, at the library call), and so is a word that its form does not take.
/// `encode` gives the driver's bytes of a tensor map.
pub fn ready<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    calls: &[KernelCall],
    dev: u64,
    from: usize,
    encode: &F,
) -> (r: Result<TakenOp, i32>)
    requires
        forall|m: &MapAt| encode.requires((m,)),
    ensures
        r matches Ok(op) ==> op_is(calls@, dev, op, *encode),
{
    let mut i: usize = 0;
    while i < calls.len()
        invariant
            i <= calls@.len(),
            forall|k: int|
                0 <= k < i ==> (#[trigger] calls@[k]).pick is None && calls@[k].coll is None,
        decreases calls@.len() - i,
    {
        let c = &calls[i];
        if c.pick.is_some() || c.coll.is_some() {
            let taken = match (calls.len(), c.pick, c.coll) {
                (1, Some(pick), None) => match pick_run(pick, c.call.words.as_slice(), dev) {
                    Ok(run) => Ok(TakenOp::Pick(run)),
                    Err(kind) => Err(kind),
                },
                (1, None, Some((op, dtype))) => match coll_words(
                    op,
                    dtype,
                    c.call.words.as_slice(),
                    dev,
                ) {
                    Ok(call) => Ok(TakenOp::Coll(call)),
                    Err(kind) => Err(kind),
                },
                _ => Err(REFUSED_MIXED),
            };
            return match taken {
                Ok(op) => match own_comm(c) {
                    Ok(()) => Ok(op),
                    Err(kind) => Err(at(kind, from.saturating_add(i))),
                },
                Err(kind) => Err(at(kind, from.saturating_add(i))),
            };
        }
        i += 1;
    }
    let mut out: Vec<TakenKernel> = Vec::with_capacity(calls.len());
    while out.len() < calls.len()
        invariant
            forall|m: &MapAt| encode.requires((m,)),
            out@.len() <= calls@.len(),
            forall|k: int|
                0 <= k < calls@.len() ==> (#[trigger] calls@[k]).pick is None
                    && calls@[k].coll is None,
            forall|k: int|
                0 <= k < out@.len() ==> kernel_is(calls@[k], dev, #[trigger] out@[k], *encode),
        decreases calls@.len() - out@.len(),
    {
        let i = out.len();
        match kernel(&calls[i], dev, encode) {
            Ok(k) => out.push(k),
            Err(kind) => return Err(at(kind, from.saturating_add(i))),
        }
    }
    Ok(TakenOp::Kernels(out))
}

/// **The ops of a capture, each as [`ready`] takes it**: a refusal names its call by its place
/// among all calls.
pub fn ready_ops<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    ops: &[&[KernelCall]],
    dev: u64,
    encode: &F,
) -> (r: Result<Vec<TakenOp>, i32>)
    requires
        forall|m: &MapAt| encode.requires((m,)),
    ensures
        r matches Ok(all) ==> all@.len() == ops@.len() && forall|i: int|
            0 <= i < ops@.len() ==> op_is(ops@[i]@, dev, #[trigger] all@[i], *encode),
{
    let mut from: usize = 0;
    let mut out: Vec<TakenOp> = Vec::with_capacity(ops.len());
    while out.len() < ops.len()
        invariant
            forall|m: &MapAt| encode.requires((m,)),
            out@.len() <= ops@.len(),
            forall|k: int|
                0 <= k < out@.len() ==> op_is(ops@[k]@, dev, #[trigger] out@[k], *encode),
        decreases ops@.len() - out@.len(),
    {
        let calls = ops[out.len()];
        let op = ready(calls, dev, from, encode)?;
        out.push(op);
        from = from.saturating_add(calls.len());
    }
    Ok(out)
}

fn grid_of(grid: &[u32]) -> (r: Result<[u32; 3], i32>)
    ensures
        r matches Ok(g) ==> g@ == grid@ && forall|i: int| 0 <= i < 3 ==> #[trigger] g@[i] > 0,
{
    if grid.len() != 3 {
        return Err(REFUSED_GRID);
    }
    let g = [grid[0], grid[1], grid[2]];
    if g[0] == 0 || g[1] == 0 || g[2] == 0 {
        return Err(REFUSED_ZERO_GRID);
    }
    assert(g@ =~= grid@);
    Ok(g)
}

/// Refused unless `c` has a communicator exactly if it is a collective.
fn own_comm(c: &KernelCall) -> (r: Result<(), i32>)
    ensures
        r is Ok ==> comm_fits(*c),
{
    match (c.coll.is_some(), c.call.comm.is_some()) {
        (true, false) => Err(REFUSED_COLLECTIVE_NO_COMM),
        (false, true) => Err(REFUSED_COMM_NOT_COLLECTIVE),
        _ => Ok(()),
    }
}

/// Kernel call `c` as device `dev` takes it, or the kind of its refusal.
fn kernel<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(c: &KernelCall, dev: u64, encode: &F) -> (r:
    Result<TakenKernel, i32>)
    requires
        forall|m: &MapAt| encode.requires((m,)),
    ensures
        r matches Ok(k) ==> (c.pick is None && c.coll is None ==> kernel_is(*c, dev, k, *encode)),
{
    let slots = slots_of(c.call.words.as_slice(), dev)?;
    let Ok(words) = launch_words(
        slots.as_slice(),
        c.sizes.as_slice(),
        c.by_value.as_slice(),
        encode,
    ) else {
        return Err(REFUSED_SIZES);
    };
    let grid = grid_of(c.call.grid.as_slice())?;
    let Some(kernel) = c.kernel else {
        return Err(UNKNOWN_KERNEL);
    };
    own_comm(c)?;
    let sizes = vstd::slice::slice_to_vec(c.sizes.as_slice());
    Ok(TakenKernel { kernel, slots, words, sizes, grid })
}

/// The vendor code of refusal `kind` at call or pair `i`: `kind * 1000 - i`, which `refusal` reads
/// back.
pub fn at(kind: i32, i: usize) -> i32 {
    let place: i32 = if i > 999 {
        999
    } else {
        i as i32
    };
    kind.wrapping_mul(1000).wrapping_sub(place)
}

/// **`a` is the first address of range `r`, with the kind of memory that its row names**: this
/// device's row is device memory. A host row is mapped host memory, and `r` lies inside a staging
/// allocation of that very row that the copy was handed.
pub closed spec fn address_is(r: DevRange, on: CopyDevices, a: RawAddr) -> bool {
    if r.device() == DeviceId(on.dev_id as nat) {
        a == RawAddr::Device(r.base() as u64)
    } else {
        a == RawAddr::MappedHost(r.base() as u64) && exists|k: int|
            0 <= k < on.slots@.len() && {
                let s = #[trigger] on.slots@[k];
                r.device() == DeviceId(s.0 as nat) && s.1 <= r.base() && r.base() + r.len() <= s.1
                    + s.2
            }
    }
}

/// **`to` copies the range pair `(src, dst)`**: from the first range to the second, all of both,
/// and not onto itself.
pub closed spec fn copy_is(
    src: DevRange,
    dst: DevRange,
    on: CopyDevices,
    to: (RawAddr, RawAddr, usize),
) -> bool {
    &&& address_is(dst, on, to.0) && address_is(src, on, to.1)
    &&& to.2 == src.len() && src.len() == dst.len() && src.len() > 0
    &&& src.device() == dst.device() ==> src.base() + src.len() <= dst.base() || dst.base()
        + dst.len() <= src.base()
}

/// **`pairs` are the copies of `ranges`**, each its own range pair's (`copy_is`), in order.
pub closed spec fn copies_of(
    ranges: Seq<(DevRange, DevRange)>,
    on: CopyDevices,
    pairs: Seq<(RawAddr, RawAddr, usize)>,
) -> bool {
    &&& pairs.len() == ranges.len()
    &&& forall|i: int|
        0 <= i < ranges.len() ==> copy_is(ranges[i].0, ranges[i].1, on, #[trigger] pairs[i])
}

/// **The `(dst, src, len)` pairs of range pairs `(src, dst)`** (`copy_is`). Refused unless every
/// pair's two lengths agree, fit `usize` and are not zero, and its ranges do not overlap when they
/// are on one row. Each address carries the kind of memory that its range's row names
/// ([`raw_addr`]), and the runtime copies only inside a live allocation of that kind.
///
/// Ranges on two rows are not compared here, since a fake driver whose rows hold per-device
/// offsets would then be refused falsely. The runtime's `copy_raw` refuses overlapping
/// addresses whatever rows named them (`raw_copy_ok`), when it takes that pair. A range that
/// names the wrong row for its memory is refused by its kind (here by [`raw_addr`], then by the
/// runtime's table of live allocations).
pub fn copy_pairs(ranges: &[(DevRange, DevRange)], on: CopyDevices) -> (r: Result<
    Vec<(RawAddr, RawAddr, usize)>,
    i32,
>)
    ensures
        r matches Ok(to) ==> copies_of(ranges@, on, to@),
{
    let mut out: Vec<(RawAddr, RawAddr, usize)> = Vec::with_capacity(ranges.len());
    while out.len() < ranges.len()
        invariant
            out@.len() <= ranges@.len(),
            forall|k: int|
                0 <= k < out@.len() ==> copy_is(ranges@[k].0, ranges@[k].1, on, #[trigger] out@[k]),
        decreases ranges@.len() - out@.len(),
    {
        let i = out.len();
        let (src, dst) = (&ranges[i].0, &ranges[i].1);
        let (s0, d0, n) = (src.base_addr(), dst.base_addr(), src.length());
        if n != dst.length() || n > usize::MAX as u64 {
            return Err(at(REFUSED_COPY_LENGTH, i));
        }
        if n == 0 {
            return Err(at(REFUSED_ZERO_COPY, i));
        }
        if src.device_id() == dst.device_id() && s0 < d0.saturating_add(n) && d0
            < s0.saturating_add(n) {
            return Err(at(REFUSED_COPY_OVERLAP, i));
        }
        match (raw_addr(dst, on), raw_addr(src, on)) {
            (Some(d), Some(s)) => out.push((d, s, n as usize)),
            _ => return Err(at(REFUSED_COPY_DEVICE, i)),
        }
    }
    Ok(out)
}

/// **The address of range `r` with the kind of memory that its row names** (`address_is`); `None`
/// for a row that is neither this device's nor that of an allocation which holds `r`.
fn raw_addr(r: &DevRange, on: CopyDevices) -> (a: Option<RawAddr>)
    ensures
        a matches Some(x) ==> address_is(*r, on, x) && r.base() + r.len() <= u64::MAX,
{
    let (device, first) = (r.device_id(), r.base_addr());
    let end = first.checked_add(r.length())?;
    if device == on.dev_id {
        return Some(RawAddr::Device(first));
    }
    let mut k: usize = 0;
    while k < on.slots.len()
        invariant
            k <= on.slots@.len(),
            r.device() == DeviceId(device as nat) && device != on.dev_id,
            first == r.base() && end == r.base() + r.len(),
        decreases on.slots@.len() - k,
    {
        let (row, base, len) = on.slots[k];
        if row == device && base <= first && end <= base.saturating_add(len) {
            assert(on.slots@[k as int] == (row, base, len));
            return Some(RawAddr::MappedHost(first));
        }
        k += 1;
    }
    None
}

/// The collective of op code `op`; `None` for one that is not served.
pub fn coll_op(op: u8) -> (r: Option<CollOp>)
    ensures
        r == op_named(op),
{
    match op {
        lib_words::ALL_REDUCE => Some(CollOp::AllReduceSum),
        lib_words::ALL_GATHER => Some(CollOp::AllGather),
        lib_words::REDUCE_SCATTER => Some(CollOp::ReduceScatterSum),
        _ => None,
    }
}

/// The op code of collective `op`; `None` for one that is not served.
pub fn coll_number(op: CollOp) -> (r: Option<u8>)
    ensures
        r matches Some(code) ==> op_named(code) == Some(op),
{
    match op {
        CollOp::AllReduceSum => Some(lib_words::ALL_REDUCE),
        CollOp::AllGather => Some(lib_words::ALL_GATHER),
        CollOp::ReduceScatterSum => Some(lib_words::REDUCE_SCATTER),
        _ => None,
    }
}

/// **One rank's collective call from its words** (`lib_words::coll`), with element type `dtype`.
pub fn coll_words(op: u8, dtype: i32, w: &[ResolvedWord], dev: u64) -> (r: Result<CollCall, i32>)
    ensures
        r matches Ok(call) ==> collective_is(op, dtype, w@, dev, call),
{
    let Some(named) = coll_op(op) else {
        return Err(REFUSED_WORDS);
    };
    let c = lib_words::coll(op, w, dev)?;
    if c.count > usize::MAX as u64 {
        return Err(REFUSED_WORDS);
    }
    Ok(CollCall { op: named, send: c.send, recv: c.recv, count: c.count as usize, dtype })
}

/// **A BLASLt pick's run from its words on device `dev`** (`lib_words::product`).
pub fn pick_run(pick: u32, w: &[ResolvedWord], dev: u64) -> (r: Result<LibRun, i32>)
    ensures
        r matches Ok(run) ==> product_is(pick, w@, dev, run),
{
    let p = lib_words::product(w, dev)?;
    Ok(
        LibRun {
            pick,
            m: p.rows,
            addrs: p.operands,
            workspace: p.workspace,
            workspace_len: p.workspace_len,
        },
    )
}

} // verus!
#[cfg(test)]
mod tests;
