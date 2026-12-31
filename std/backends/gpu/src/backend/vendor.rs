//! **The SIMT backend's vendor calls, each with its record.** Verus checks all of this file. The
//! calls themselves are trusted and stand in `raw`, a private module (trust assumption
//! `simt-vendor-calls`): each `raw_*` function makes exactly the [`Gpu`] call it names, with the
//! arguments it is given, on the stream it is given, once (`Gpu` is plain Rust that nothing
//! verifies, so the assumption covers it too; what the driver then does is assumption
//! `hip-vendor`'s and `cuda-vendor`'s). A function here makes its raw call and then, only when the
//! call succeeded, the record of exactly that call (`record_op`, `record_saw`, `observe_done`), and
//! returns the token for it. So no code can call the device without recording or record without
//! calling, and a failed call gives no token. `backend.rs` calls only these.
//!
//! A staging slot's bytes are `host_bytes` of its memory ([`SlotMem`]), a function the proofs do
//! not see into. The host's write sets them (`host_write`) and the host's read returns them
//! (`host_read`). A readback hands the memory back as a value the proofs know nothing about
//! (`readback_target`), whose bytes the row says are the ones the readback stored once its ticket
//! is done. A ticket holds a slot while a copy may run on it, so no host read or write meets a
//! running copy. The memory of a slot for one copy goes back to the machine with its upload, so
//! nothing is known of its bytes after one (`behind_call`).
use crate::device::comm::{Collectives, Comm, RankOf};
use crate::device::{Gpu, GraphHandle, KernelHandle, Ticket};
use crate::files::{KernelFile, PickFile};
use crate::layout::{check_layout, copy_layout, ByValue, ByValueView, MapAt};
#[cfg(verus_keep_ghost)]
use crate::layout::{layout_ok, layout_view};
use crate::lib_words;
use crate::table::pick_parts;
#[cfg(verus_keep_ghost)]
use crate::table::library_said;
use coral_collections::parts::{FillWhole, PartRunner};
use coral_collections::ragged::RaggedRef;
use coral_collections::same::same;
#[cfg(verus_keep_ghost)]
use crate::capture::kept::edge_set;
use crate::capture::kept::{keeps, starts};
#[cfg(verus_keep_ghost)]
use crate::capture::apart;
use crate::capture::apart::first_overlap;
use crate::capture::lay::{laid, OpSize};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::device_order::before;
use coral_runtime_plugin::device_order::LaneOrder;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::kept_order::{
    call_node, keeps_order, lemma_library_calls_in_line, lemma_nothing_beside_a_collective,
    lemma_op_ends, OpCalls,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{library_calls_in_line, nothing_beside_a_collective};
use coral_driver_ffi::gpu::{VendorBlas, VendorGraph, VendorMaps};
use super::fault;
use coral_runtime_plugin::plugin::backend::{DevRange, Drained, Fault, FaultKind};
use coral_runtime_plugin::plugin::open::HeldWhy;
use coral_runtime_plugin::plugin::resolve::{ResolvedCall, ResolvedWord};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{completes, copy_sent};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::resolve::sent_of;
use coral_runtime_submission::grants::record::{record_grant, record_join};
use coral_runtime_submission::grants::{Gave, Grants};
use coral_runtime_submission::tokens::{
    observe_done, record_capture, record_op, record_replay, record_saw, Captures, Done, Log,
    ReplayShape, Submitted,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{held_in, held_known, lemma_number_after, num_after, recorded};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{known_of, waits_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{done_sets, ticket_sets, waits_in};
use coral_runtime_plugin::plugin::backend::Waits;
use coral_runtime_plugin::plugin::held::held_of;
use crate::backend::SimtCore;
use coral_spec::execution::memory::Mem;
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_num, Know, RecordedGraph, Sent, Submission};
use coral_spec::execution::run::SessionId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{CommId, RankId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

mod code;
mod raw;
pub(crate) mod checks;

/// The maps from a launch's words to a library's call. `qualify` runs the server's own session, so
/// a run on a GPU tests the map that the server uses.
pub use checks::{coll_number, coll_words, pick_run};
#[cfg(verus_keep_ghost)]
pub(crate) use code::spec_code_digest;
pub(crate) use code::code_digest;
pub use raw::mem::SlotMem;
#[cfg(verus_keep_ghost)]
pub use raw::mem::{for_one_copy, host_bytes};
#[cfg(verus_keep_ghost)]
pub use raw::run::target_of;
use checks::TakenOp;
#[cfg(verus_keep_ghost)]
use checks::{lemma_op_kinds, lemma_op_of, lemma_ops_of, op_of, ops_of};
use raw::comm::{
    raw_abort_comm, raw_coll_digest, raw_end_comm, raw_join_comm, raw_unique_id, raw_world,
};
use raw::launch::{raw_copy, raw_encode, raw_launch_op, raw_load, raw_open_maps, raw_takes_structs};
use raw::lt::{raw_admit_pick, raw_blaslt_digest};
use raw::mem::{
    raw_alloc, raw_alloc_host, raw_free_host, raw_host_make, raw_host_read, raw_host_write,
    raw_keep_host, raw_readback_target,
};
use raw::run::{
    raw_a_step_is_late, raw_abandon, raw_capture, raw_capture_lanes, raw_close, raw_destroy,
    raw_drain, raw_in_session, raw_no_abort, raw_query, raw_recycle, raw_replay, raw_serial,
    raw_session, raw_target, raw_wait,
};

verus! {

/// Everything that this backend asks of a driver. It has no method of its own, and every type that
/// has the four traits has it.
pub trait VendorDriver: VendorGraph + VendorBlas + VendorMaps {

}

impl<V: VendorGraph + VendorBlas + VendorMaps> VendorDriver for V {

}

/// **What a copy call leaves of the slot memory `was` that it was handed**: the same memory. Of
/// memory for one copy, nothing is known but how many bytes it has.
// verus-lint: allow(no-new-open-spec): raw_copy's one sentence about a slot's memory, which copy_op and the backend's copy_call pass on
pub open spec fn behind_call(was: &SlotMem, now: &SlotMem) -> bool {
    &&& for_one_copy(now) == for_one_copy(was) && host_bytes(now).len() == host_bytes(was).len()
    &&& !for_one_copy(was) ==> *now == *was
}

/// A vendor error code, and whether the call's work may be on the device (`in_flight`).
pub struct VendorFail {
    /// The vendor's code.
    pub code: i32,
    /// Part of the call was enqueued: its work may run.
    pub in_flight: bool,
}

/// One call of an op: what runs (a code-object kernel with its registered parameter sizes, an
/// admitted BLASLt pick by its index, or a collective by its op and type) and the resolved call
/// (code, words, grid, block). Made only by [`call_of`], from a table [`Entry`] whose digest and
/// block are the call's.
pub struct KernelCall {
    kernel: Option<KernelHandle>,
    sizes: Vec<usize>,
    by_value: Vec<ByValue>,
    pick: Option<u32>,
    coll: Option<(u8, i32)>,
    call: ResolvedCall,
}

impl KernelCall {
    /// The resolved call.
    pub closed spec fn call(&self) -> ResolvedCall {
        self.call
    }

    /// **This call holds what entry `e` holds**: its kernel, sizes, pick and collective are `e`'s,
    /// the code it is recorded under is `e`'s digest, and its block is `e`'s block. That `e`'s
    /// digest, sizes and block are those of what was opened, and that the raw calls run what the
    /// call holds, is trusted.
    pub closed spec fn of(&self, e: Entry) -> bool {
        &&& self.kernel == e.kernel
        &&& self.sizes@ == e.sizes@ && layout_view(self.by_value@) == layout_view(e.by_value@)
        &&& self.pick == e.pick
        &&& self.coll == e.coll
        &&& self.call.code@ == e.digest@
        &&& self.call.block@ == e.block@
    }
}

/// **Whether any of `calls` is a collective**, which runs on the joined communicator. The backend's
/// one launch entry passes the answer to its launch path, so a collective goes through the same
/// call as every other kernel.
pub fn has_coll(calls: &[KernelCall]) -> (r: bool) {
    let mut i: usize = 0;
    while i < calls.len()
        invariant
            i <= calls@.len(),
        decreases calls@.len() - i,
    {
        if calls[i].coll.is_some() {
            return true;
        }
        i += 1;
    }
    false
}

/// **One entry of the backend's table**: what was opened (a code-object kernel and its registered
/// sizes, an admitted BLASLt pick's index, or a collective's op and type), the launch digest
/// computed from it, and the block it runs with. Made only by `load_kernel`, `load_pick` and
/// `coll_entry`, so its digest is always of what it opened.
pub struct Entry {
    digest: Vec<u8>,
    kernel: Option<KernelHandle>,
    sizes: Vec<usize>,
    by_value: Vec<ByValue>,
    pick: Option<u32>,
    coll: Option<(u8, i32)>,
    block: Vec<u32>,
    rows: (u64, u64),
}

impl Entry {
    /// The launch digest.
    pub closed spec fn code(&self) -> Vec<u8> {
        self.digest
    }

    /// The sizes of its kernel's parameters, and those passed by value.
    pub closed spec fn parameters(&self) -> (Seq<usize>, Seq<ByValueView>) {
        (self.sizes@, layout_view(self.by_value@))
    }

    /// The launch digest.
    pub fn digest(&self) -> (d: &[u8])
        ensures
            d@ == self.code()@,
    {
        self.digest.as_slice()
    }

    /// Whether the entry is a collective.
    pub fn is_coll(&self) -> bool {
        self.coll.is_some()
    }

    /// **Whether this entry takes a call of `words`.** Every kernel and collective does. A pick
    /// does when the call's row word (`lib_words::rows_of`) lies in the bucket `(lo, hi]` that it
    /// was admitted for. Two picks of one product and algorithm admitted for two buckets share one
    /// launch digest (the key names the algorithm, not the bucket), so this chooses between them. A
    /// call without a row word is left to `call_of` and the vendor checks.
    pub fn takes(&self, words: &[ResolvedWord]) -> bool {
        if self.pick.is_none() {
            return true;
        }
        match lib_words::rows_of(words) {
            Some(rows) => (self.rows.0 as i128) < rows && rows <= (self.rows.1 as i128),
            None => true,
        }
    }
}

/// **The call of entry `e` for resolved call `call`.** Refused unless the call's code is the
/// entry's digest, its block the entry's block, and its grid of three dimensions. The call holds
/// the kernel, sizes, pick and collective of `e` itself (`KernelCall::of`). Several picks can share
/// one digest: the caller chooses which of them `e` is (`Entry::takes`), and the pick's own bucket
/// check refuses a wrong one.
pub fn call_of(e: &Entry, call: ResolvedCall) -> (r: Result<KernelCall, i32>)
    ensures
        r matches Ok(k) ==> k.of(*e) && k.call() == call,
        r matches Err(kind) ==> -99 <= kind <= -1,
{
    if !same(call.code.as_slice(), e.digest.as_slice()) {
        return Err(crate::backend::REFUSED_CODE);
    }
    if !same(call.block.as_slice(), e.block.as_slice()) {
        return Err(crate::backend::REFUSED_BLOCK);
    }
    if call.grid.len() != 3 {
        return Err(crate::backend::REFUSED_GRID);
    }
    let sizes = e.sizes.clone();
    proof {
        assert(sizes@ =~= e.sizes@);
    }
    let kernel = e.kernel;
    let by_value = copy_layout(e.by_value.as_slice());
    Ok(KernelCall { kernel, sizes, by_value, pick: e.pick, coll: e.coll, call })
}

/// **A device event and the `Submitted` tokens of the entry recorded right after it**, held
/// together. Only `launch_op`, `copy_op` and `replay_op` make one. `wait_done`, `query_done` and
/// `recycle` take it, and a call's waits are built from it, so an event is never paired with
/// another entry's tokens. Outside this file one cannot be built from an event and tokens of one's
/// choosing:
///
/// ```compile_fail,E0451
/// use coral_backend_gpu::backend::vendor::Issued;
/// fn forge(t: coral_backend_gpu::device::Ticket, tok: vstd::prelude::Tracked<coral_runtime_submission::tokens::Submitted>) -> Issued {
///     Issued { t, tok }
/// }
/// ```
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the tokens are ghost, read by specifications only"))]
pub struct Issued {
    t: Ticket,
    tok: Tracked<Submitted>,
}

impl Issued {
    /// The tokens.
    pub closed spec fn submitted(&self) -> Submitted {
        self.tok@
    }

    /// A borrow of the tokens.
    pub fn held(&self) -> (r: Tracked<&Submitted>)
        ensures
            *r@ == self.submitted(),
    {
        Tracked(self.tok.borrow())
    }
}

/// The tokens of an optional [`Issued`].
// verus-lint: allow(no-new-open-spec): launch_op's and copy_op's ensures name the record's ticket through it
pub open spec fn issued_tok(o: Option<Issued>) -> Option<Submitted> {
    match o {
        Some(i) => Some(i.submitted()),
        None => None,
    }
}

/// The vendor calls that an op of kernel calls makes, in order.
// verus-lint: allow(no-new-open-spec): what launch_op records; the backend's packed() is stated over it
pub open spec fn calls_sent(cs: Seq<KernelCall>) -> Seq<Sent> {
    cs.map_values(|c: KernelCall| sent_of(c.call()))
}

/// Code that a launch may name: a kernel's object, or a call of the matrix library.
pub(crate) enum CodeFile<'a> {
    /// A kernel.
    Kernel(&'a KernelFile),
    /// A pick.
    Pick(&'a PickFile),
}

/// What a file of code holds, whichever value holds it: a copy of the file holds the same.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by specifications only"))]
pub(crate) enum CodeContent {
    /// A kernel: its object's SHA-256, its symbol, its shared memory, its block, its cluster and
    /// its parameters passed by value.
    Kernel(Seq<u8>, Seq<u8>, u32, Seq<u32>, Seq<u32>, Seq<ByValueView>),
    /// A pick: its manifest.
    Pick(Seq<u8>),
}

/// What kernel `k` holds.
pub(crate) open spec fn kernel_content(k: KernelFile) -> CodeContent {
    CodeContent::Kernel(
        k.code_sha256@,
        k.symbol@,
        k.smem,
        k.block@,
        k.cluster@,
        layout_view(k.by_value@),
    )
}

impl CodeFile<'_> {
    /// What the file holds.
    pub(crate) open spec fn content(&self) -> CodeContent {
        match self {
            CodeFile::Kernel(k) => kernel_content(**k),
            CodeFile::Pick(p) => CodeContent::Pick(p.manifest@),
        }
    }
}

/// **One session over the GPUs `devs`**, in their order, with one watch, whose steps may each take
/// `step_limit_secs`. The watch is a thread, so this comes after the last step of device
/// initialization that sets an environment variable. It gives all of `devs` back, also when it
/// refuses, then with the code.
pub fn one_session<V: VendorDriver>(devs: Vec<Gpu<V>>, step_limit_secs: u32) -> (r: (
    Vec<Gpu<V>>,
    Result<(), i32>,
))
    ensures
        r.0@.len() == devs@.len(),
{
    let gpus = devs.len();
    if gpus == 0 {
        return (devs, Ok(()));
    }
    let session = match raw_session(&devs[0], gpus, step_limit_secs) {
        Ok(s) => s,
        Err(code) => return (devs, Err(code)),
    };
    let mut left = devs;
    let mut out: Vec<Gpu<V>> = Vec::new();
    let mut told: Result<(), i32> = Ok(());
    while !left.is_empty()
        invariant
            out@.len() + left@.len() == gpus,
        decreases left@.len(),
    {
        let mut dev = left.remove(0);
        if let Err(code) = raw_in_session(&mut dev, &session, out.len()) {
            told = Err(code);
        }
        out.push(dev);
    }
    (out, told)
}

// ---------------------------------------------------------------- the calls with their records
/// **Joins a communicator** at rank `at`, with the group's other ranks, recorded as number `comm`
/// in `grants`. A refused join records nothing. `Err`: the code, and whether the device was given
/// up.
pub(crate) fn join_comm<V: VendorDriver>(
    dev: &mut Gpu<V>,
    grants: &mut Grants,
    c: &Arc<Collectives<V>>,
    comm: u64,
    id: &[u8],
    at: RankOf,
) -> (r: Result<Comm<V>, (i32, bool)>)
    requires
        !old(grants).joins().contains_key(CommId(comm as nat)),
    ensures
        final(grants).sid() == old(grants).sid() && final(grants).dev() == old(grants).dev()
            && final(grants).given() == old(grants).given(),
        r is Ok ==> final(grants).joins() == old(grants).joins().insert(
            CommId(comm as nat),
            CommPlace { group: id@, rank: RankId(at.rank as nat), world: at.nranks as nat },
        ),
        r is Err ==> final(grants).joins() == old(grants).joins(),
{
    match raw_join_comm(dev, c, id, at) {
        Ok(joined) => {
            record_join(
                grants,
                Ghost(CommId(comm as nat)),
                id,
                Ghost(RankId(at.rank as nat)),
                at.nranks as u64,
            );
            Ok(joined)
        },
        Err(code) => Err(code),
    }
}

/// **One GPU that did not open.**
pub struct GpuOpenRefusal {
    /// Why, in the device's own words.
    pub why: String,
    /// Why it is held, when its runtime had opened and the GPU did not come to rest. `None`: no
    /// runtime had opened, or it was closed.
    pub held: Option<HeldWhy>,
}

/// **Closes the GPU `dev`, which has no work and no communicator.** It waits for the GPU's streams,
/// within the drain's limit, then ends them and frees what the GPU has. `Err`: the fault of a wait;
/// the GPU was given up and nothing freed.
pub fn close_gpu<V: VendorDriver>(dev: Gpu<V>) -> (r: Result<(), Fault>) {
    let mut dev = dev;
    let end = match drain(&mut dev) {
        Ok(_) => close(dev),
        Err(code) => {
            abandon(dev, None, None);
            Err(code)
        },
    };
    match end {
        Ok(()) => Ok(()),
        Err(code) => Err(fault(FaultKind::Device, code)),
    }
}

/// **A new group's unique id**, for every rank that joins it.
pub fn unique_id<V: VendorDriver>(c: &Collectives<V>) -> (r: Result<Vec<u8>, i32>) {
    raw_unique_id(c)
}

/// **The target device `dev` reports**, to compare with the deployment's device table.
pub fn target<V: VendorDriver>(dev: &Gpu<V>) -> (r: String)
    ensures
        r@ == target_of(dev),
{
    raw_target(dev)
}

/// **A handle's number over device `dev`**: the serial of its runtime, unique in this process. The
/// backend's open takes it here and consumes the device, so no caller can give two handles one
/// number.
pub fn handle_number<V: VendorDriver>(dev: &Gpu<V>) -> u64 {
    raw_serial(dev)
}

/// **Ends communicator `comm`.** On a refusal (a live captured graph used it, it is another
/// device's, or its abort failed or did not end in time) it comes back with the refusal's code.
/// Nothing is recorded.
pub fn end_comm<V: VendorDriver>(dev: &mut Gpu<V>, comm: Comm<V>) -> (r: Result<
    (),
    (i32, Comm<V>),
>) {
    raw_end_comm(dev, comm)
}

/// **Begins the abort of `comm`**, without waiting. Every handle of the group then refuses to
/// submit and to give evidence. Nothing is recorded.
pub fn abort_comm<V: VendorDriver>(dev: &mut Gpu<V>, comm: &mut Comm<V>) -> (r: Result<(), i32>) {
    raw_abort_comm(dev, comm)
}

/// **Whether a call of this process is past its limit, or a GPU was given up.** It states nothing.
pub(super) fn a_step_is_late() -> bool {
    raw_a_step_is_late()
}

/// **Closes the device**, which was drained before and is in no communicator. `Err`: the code of
/// its last wait; it was given up and nothing freed.
pub(super) fn close<V: VendorDriver>(dev: Gpu<V>) -> (r: Result<(), i32>) {
    raw_close(dev)
}

/// **Gives up the device, its communicator and the library.** Their work may still run, so nothing
/// of theirs is freed.
pub fn abandon<V: VendorDriver>(
    dev: Gpu<V>,
    c: Option<Arc<Collectives<V>>>,
    comm: Option<Comm<V>>,
) {
    raw_abandon(dev, c, comm)
}

/// **The table entry of a collective** on the opened library set. Refused unless the library was
/// opened for `world` ranks.
pub fn coll_entry<V: VendorDriver>(c: &Collectives<V>, op: u8, dtype: i32, world: u32) -> (r:
    Result<Entry, i32>) {
    if world != raw_world(c) {
        return Err(crate::backend::comms::REFUSED_OTHER_WORLD);
    }
    let Some(digest) = raw_coll_digest(c, op, dtype) else {
        return Err(crate::backend::UNFIT);
    };
    Ok(
        Entry {
            digest: slice_to_vec(digest.as_slice()),
            kernel: None,
            sizes: Vec::new(),
            by_value: Vec::new(),
            pick: None,
            coll: Some((op, dtype)),
            block: slice_to_vec([1u32, 1, 1].as_slice()),
            rows: (0, 0),
        },
    )
}

/// **The digest of the BLASLt library that `dev` opened**, if any (`Gpu::open_blaslt`, before the
/// device is handed to the backend).
pub fn blaslt_digest<V: VendorDriver>(dev: &Gpu<V>) -> (r: Option<[u8; 32]>) {
    raw_blaslt_digest(dev)
}

/// **Admits pick `p`** of the library whose digest is `lib_digest`, and gives its table entry.
/// Refused for a manifest that names another library.
pub(crate) fn load_pick<V: VendorDriver>(
    dev: &mut Gpu<V>,
    p: &PickFile,
    lib_digest: [u8; 32],
) -> (r: Result<Entry, i32>)
    ensures
        r matches Ok(e) ==> spec_code_digest(CodeContent::Pick(p.manifest@)) matches Some(d)
            && e.code()@ == d@,
        r is Ok ==> library_said(p.manifest@) == Some(lib_digest@),
{
    let parts = match pick_parts(p.manifest.as_slice()) {
        Ok(x) => x,
        Err(_) => return Err(crate::backend::UNFIT),
    };
    if !same(parts.code_sha256.as_slice(), lib_digest.as_slice()) {
        return Err(crate::backend::UNFIT);
    }
    let Some(digest) = code_digest(&CodeFile::Pick(p)) else {
        return Err(crate::backend::UNFIT);
    };
    let pick = raw_admit_pick(dev, &parts)?;
    Ok(
        Entry {
            digest: slice_to_vec(digest.as_slice()),
            kernel: None,
            sizes: Vec::new(),
            by_value: Vec::new(),
            pick: Some(pick),
            coll: None,
            block: slice_to_vec([1u32, 1, 1].as_slice()),
            rows: parts.rows,
        },
    )
}

/// Whether a parameter of `l` holds a tensor map.
fn holds_maps(l: &[ByValue]) -> (r: bool)
    ensures
        r == exists|i: int| 0 <= i < l@.len() && #[trigger] l@[i].maps@.len() > 0,
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] l@[j].maps@.len() == 0,
        decreases l@.len() - i,
    {
        if !l[i].maps.is_empty() {
            assert(l@[i as int].maps@.len() > 0);
            return true;
        }
        i += 1;
    }
    false
}

/// **Loads kernel `k`** and gives its table entry: the loaded kernel, its parameter sizes, its
/// launch digest and its block. Refused before the load when this device does not pack a parameter
/// of it, and after it when the sizes that the binary registered are not the manifest's (assumption
/// `kernel-abi-extract`), or a parameter passed by value does not fit them.
pub(crate) fn load_kernel<V: VendorDriver>(dev: &mut Gpu<V>, k: &KernelFile) -> (r: Result<
    Entry,
    i32,
>)
    ensures
        r matches Ok(e) ==> spec_code_digest(kernel_content(*k)) matches Some(d) && e.code()@ == d@,
        r matches Ok(e) ==> e.parameters() == (k.abi_sizes@, layout_view(k.by_value@)),
        r is Ok ==> layout_ok(k.by_value@, k.abi_sizes@),
{
    let Some(digest) = code_digest(&CodeFile::Kernel(k)) else {
        return Err(crate::backend::UNFIT);
    };
    if !k.by_value.is_empty() && !raw_takes_structs(dev) {
        return Err(crate::backend::REFUSED_BY_VALUE_HERE);
    }
    if holds_maps(k.by_value.as_slice()) {
        raw_open_maps(dev)?;
    }
    let (kernel, sizes) = raw_load(dev, k)?;
    if !same(sizes.as_slice(), k.abi_sizes.as_slice()) {
        return Err(crate::backend::UNFIT);
    }
    if !check_layout(k.by_value.as_slice(), sizes.as_slice()) {
        return Err(crate::backend::REFUSED_BY_VALUE);
    }
    Ok(
        Entry {
            digest: slice_to_vec(digest.as_slice()),
            kernel: Some(kernel),
            sizes,
            by_value: copy_layout(k.by_value.as_slice()),
            pick: None,
            coll: None,
            block: slice_to_vec(k.block.as_slice()),
            rows: (0, 0),
        },
    )
}

/// **One device allocation of `len` bytes**: its first address, and the evidence that the driver
/// gave it to the device of `grants`. `alike`: how many alike are still asked for, this one among
/// them, which the device may lay side by side; 0 for one by itself.
pub(crate) fn alloc<V: VendorDriver>(
    dev: &mut Gpu<V>,
    grants: &mut Grants,
    len: usize,
    alike: u64,
) -> (r: Result<(u64, Tracked<Gave>), i32>)
    ensures
        *final(grants) == *old(grants),
        r matches Ok(p) ==> p.1@.sid() == old(grants).sid() && p.1@.dev() == old(grants).dev()
            && p.1@.gave_base() == p.0 && p.1@.gave_len() == len,
{
    let base = raw_alloc(dev, len, alike)?;
    Ok((base, record_grant(grants, base, len as u64)))
}

/// **Slot memory of `len` bytes**, pinned or for one copy, and the address by which a copy names
/// it.
pub(crate) fn alloc_host<V: VendorDriver>(dev: &mut Gpu<V>, len: usize, one_copy: bool) -> (r:
    Result<(SlotMem, u64), i32>)
    ensures
        r matches Ok(p) ==> host_bytes(&p.0).len() == len && for_one_copy(&p.0) == one_copy,
{
    raw_alloc_host(dev, len, one_copy)
}

/// **Gives slot memory `m` back.** Pinned memory goes once nothing runs on `dev`, or, where that is
/// not known, when the device closes. Memory for one copy goes at once.
pub(crate) fn free_host<V: VendorDriver>(dev: &mut Gpu<V>, m: SlotMem) {
    raw_free_host(dev, m)
}

/// **The host writes `src` over all of `m`.**
pub(crate) fn host_write(m: &mut SlotMem, src: &[u8])
    requires
        src@.len() == host_bytes(old(m)).len(),
    ensures
        host_bytes(final(m)) == src@ && for_one_copy(final(m)) == for_one_copy(old(m)),
{
    raw_host_write(m, src)
}

/// **`work` writes all of `m`**, by the threads of `S`.
pub(crate) fn host_make<W: FillWhole, S: PartRunner>(m: &mut SlotMem, work: &W)
    requires
        work.takes(host_bytes(old(m)).len() as int),
    ensures
        host_bytes(final(m)).len() == host_bytes(old(m)).len() && work.made(host_bytes(final(m))),
        for_one_copy(final(m)) == for_one_copy(old(m)),
{
    raw_host_make::<W, S>(m, work)
}

/// **The host reads all of `m`.**
pub fn host_read(m: &SlotMem) -> (v: Vec<u8>)
    ensures
        v@ == host_bytes(m),
{
    raw_host_read(m)
}

/// **The memory a readback writes**: the same memory, whose bytes the proofs no longer know.
pub fn readback_target(m: SlotMem) -> (r: SlotMem)
    ensures
        host_bytes(&r).len() == host_bytes(&m).len() && for_one_copy(&r) == for_one_copy(&m),
{
    raw_readback_target(m)
}

/// Where and how one submitted call is made: its occurrence, its stream, what it waits for, whether
/// it asks for a ticket, and this device's id in the deployment (the device that every pointer word
/// must name). The device's waits, in the raw call, and the record's held tokens both come from the
/// one `Waits` of the trait, so the two cannot differ.
#[verifier::reject_recursive_types(V)]
pub struct Submit<'a, V: VendorDriver> {
    /// The occurrence.
    pub at: Ghost<EventRef>,
    /// The stream.
    pub stream: u32,
    /// What the call waits for.
    pub waits: &'a Waits<'a, SimtCore<V>>,
    /// Whether the call asks for a ticket.
    pub record: bool,
    /// This device's id: the log's device.
    pub dev_id: u64,
}

/// The rows that a copy's ranges may name: this device's, and the host row of each staging
/// allocation that the copy was handed, with its base and length.
#[derive(Clone, Copy)]
pub struct CopyDevices<'a> {
    /// This device's id.
    pub dev_id: u64,
    /// The live staging allocations that the copy may name: host row, base, length. A copy of one
    /// slot has one.
    pub slots: &'a [(u64, u64, u64)],
}

/// **A number after `log` and every token that `waits` holds**, for the entry that a call which
/// fails part way puts in quarantine. It makes no entry and no token.
pub fn number_after<V: VendorDriver>(log: &Log, waits: &Waits<SimtCore<V>>) -> (n: Ghost<nat>)
    requires
        log.wf(),
        waits_in(waits.device@, waits.host@, waits.sid@),
    ensures
        num_after(log.entries(), known_of(ticket_sets(waits.device@), done_sets(waits.host@)), n@),
{
    let held = held_of(waits.device, &waits.host, waits.sid);
    let ghost n = lemma_number_after(log, &held);
    Ghost(n)
}

/// The event `t` of a call that the device took, checked against what the call asked for: an event
/// exactly when `record`. Any other answer is a fault with the call in flight, before anything is
/// recorded.
fn as_asked(t: Option<Ticket>, record: bool) -> (r: Result<Option<Ticket>, VendorFail>)
    ensures
        r matches Ok(o) ==> (o is Some <==> record),
        r matches Err(f) ==> f.in_flight,
{
    if t.is_some() == record {
        Ok(t)
    } else {
        Err(VendorFail { code: crate::backend::REFUSED_NOT_AS_ASKED, in_flight: true })
    }
}

/// The [`Issued`] of a recorded call: its event with its tokens, or neither. Tokens never come out
/// without an event.
fn issue(t: Option<Ticket>, tok: Tracked<Option<Submitted>>) -> (r: Option<Issued>)
    requires
        tok@ is Some <==> t is Some,
    ensures
        issued_tok(r) == tok@,
{
    #[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
    match t {
        Some(t) => {
            let tracked k = tok.get().tracked_unwrap();
            Some(Issued { t, tok: Tracked(k) })
        },
        None => None,
    }
}

/// The calls of each of the groups: a capture records them, one group after the other, as its
/// nodes.
// verus-lint: allow(no-new-open-spec): capture's ensures names it; the backend shows it is the trait's list of packed
pub open spec fn ops_sent(groups: Seq<&[KernelCall]>) -> OpCalls {
    OpCalls { n: groups.len(), of: |i: int| calls_sent(groups[i]@) }
}

/// How many calls each of `groups` has.
fn call_counts(groups: &[&[KernelCall]]) -> (r: Vec<usize>)
    ensures
        r@.len() == groups@.len() && forall|i: int|
            0 <= i < r@.len() ==> #[trigger] r@[i] == ops_sent(groups@).get(i).len(),
{
    let mut r: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < groups.len()
        invariant
            i <= groups@.len() && r@.len() == i && forall|k: int|
                0 <= k < i ==> #[trigger] r@[k] == ops_sent(groups@).get(k).len(),
        decreases groups@.len() - i,
    {
        r.push(groups[i].len());
        i += 1;
    }
    r
}

/// `c` goes into a vendor's library: a product, or a collective.
pub closed spec fn calls_library(c: KernelCall) -> bool {
    c.pick is Some || c.coll is Some
}

/// Some of the calls is a library's.
pub closed spec fn has_library(calls: Seq<KernelCall>) -> bool {
    exists|i: int| 0 <= i < calls.len() && calls_library(#[trigger] calls[i])
}

/// **The nodes of `groups`' graph that call a vendor's library**: all of them, and no other. A
/// capture marks them in what it records.
pub closed spec fn library_nodes(groups: Seq<&[KernelCall]>) -> ISet<nat> {
    ISet::new(
        |a: nat|
            exists|i: int, k: int|
                #![trigger groups[i]@[k]]
                0 <= i < groups.len() && 0 <= k < groups[i]@.len() && calls_library(groups[i]@[k])
                    && a == call_node(ops_sent(groups), i, k),
    )
}

/// Some of the calls is a sum over the GPUs, or another collective.
pub closed spec fn has_collective(calls: Seq<KernelCall>) -> bool {
    exists|i: int| 0 <= i < calls.len() && (#[trigger] calls[i]).coll is Some
}

/// **What a graph never runs at one time**: `order`, the order of `groups`, puts one of two groups
/// before the other where both call a library, or where one of them is a collective.
#[verifier::opaque]
pub open spec fn ordered_where_required(groups: Seq<&[KernelCall]>, order: &LaneOrder) -> bool {
    forall|a: int, b: int|
        #![trigger before(order.view(), a, b)]
        0 <= a < b < groups.len() && (has_library(groups[a]@) && has_library(groups[b]@)
            || has_collective(groups[a]@) || has_collective(groups[b]@)) ==> before(
            order.view(),
            a,
            b,
        )
}

/// What the lanes are laid by, and what is asked of them: of each op how many calls it has, and
/// whether it is a library's.
fn op_sizes(ops: &[TakenOp], of: Ghost<(Seq<&[KernelCall]>, u64)>) -> (r: Vec<OpSize>)
    requires
        ops_of(of@.0, of@.1, ops@),
    ensures
        r@.len() == ops@.len() && forall|i: int|
            0 <= i < r@.len() ==> (#[trigger] r@[i]).library == has_library(of@.0[i]@) && r@[i].sum
                == has_collective(of@.0[i]@),
{
    proof {
        lemma_op_kinds(of@.0, of@.1, ops@);
    }
    let mut r: Vec<OpSize> = Vec::new();
    let mut i: usize = 0;
    while i < ops.len()
        invariant
            forall|k: int|
                0 <= k < ops@.len() ==> has_library(of@.0[k]@) == !((#[trigger] ops@[k]) is Kernels)
                    && has_collective(of@.0[k]@) == (ops@[k] is Coll),
            i <= ops@.len() && r@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] r@[k]).library == has_library(of@.0[k]@) && r@[k].sum
                    == has_collective(of@.0[k]@),
        decreases ops@.len() - i,
    {
        let size = match &ops[i] {
            TakenOp::Kernels(ks) => OpSize { calls: ks.len(), library: false, sum: false },
            TakenOp::Coll(_) => OpSize { calls: 1, library: true, sum: true },
            TakenOp::Pick(_) => OpSize { calls: 1, library: true, sum: false },
        };
        r.push(size);
        i += 1;
    }
    r
}

/// What `apart` found of the sizes holds of the calls.
proof fn lemma_calls_ordered(groups: Seq<&[KernelCall]>, sizes: Seq<OpSize>, order: &LaneOrder)
    requires
        apart::ordered_where_required(sizes, order) && sizes.len() == groups.len(),
        forall|i: int|
            0 <= i < sizes.len() ==> (#[trigger] sizes[i]).library == has_library(groups[i]@)
                && sizes[i].sum == has_collective(groups[i]@),
    ensures
        ordered_where_required(groups, order),
{
    reveal(ordered_where_required);
    apart::lemma_ordered_where_required(sizes, order);
    assert forall|a: int, b: int|
        #![trigger before(order.view(), a, b)]
        0 <= a < b < groups.len() && (has_library(groups[a]@) && has_library(groups[b]@)
            || has_collective(groups[a]@) || has_collective(groups[b]@)) implies before(
        order.view(),
        a,
        b,
    ) by {
        assert(apart::must_not_overlap(sizes, a, b));
    }
}

/// **Nothing runs beside a collective in a graph that keeps such an order.** A call has a
/// communicator only as a collective (`checks::op_of`).
proof fn lemma_collectives_alone(
    c: RecordedGraph,
    groups: Seq<&[KernelCall]>,
    of: (u64, Seq<TakenOp>),
    order: &LaneOrder,
)
    requires
        ops_of(groups, of.0, of.1),
        ordered_where_required(groups, order),
        keeps_order(c, ops_sent(groups), order.view()),
    ensures
        nothing_beside_a_collective(c),
{
    let ops = ops_sent(groups);
    assert forall|i: int, j: int, k: int, m: int|
        #![trigger ops.get(i)[k], ops.get(j)[m]]
        0 <= i < j < ops.n && 0 <= k < ops.get(i).len() && 0 <= m < ops.get(j).len() && (ops.get(
            i,
        )[k].comm is Some || ops.get(j)[m].comm is Some) implies before(order.view(), i, j) by {
        assert(ops.get(i)[k] == sent_of(groups[i]@[k].call()));
        assert(ops.get(j)[m] == sent_of(groups[j]@[m].call()));
        if ops.get(i)[k].comm is Some {
            checks::lemma_comm_of_a_collective(groups, of.0, of.1, i, k);
        } else {
            checks::lemma_comm_of_a_collective(groups, of.0, of.1, j, m);
        }
        reveal(ordered_where_required);
    }
    lemma_nothing_beside_a_collective(c, ops, order.view());
}

/// **No call of a vendor's library runs beside another in a graph that keeps such an order** and
/// marks its library calls.
proof fn lemma_library_in_line(c: RecordedGraph, groups: Seq<&[KernelCall]>, order: &LaneOrder)
    requires
        ordered_where_required(groups, order),
        keeps_order(c, ops_sent(groups), order.view()),
        c.library == library_nodes(groups),
    ensures
        library_calls_in_line(c),
{
    let ops = ops_sent(groups);
    assert forall|i: int, j: int, k: int, m: int|
        #![trigger call_node(ops, i, k), call_node(ops, j, m)]
        0 <= i < j < ops.n && 0 <= k < ops.get(i).len() && 0 <= m < ops.get(j).len()
            && c.library.contains(call_node(ops, i, k)) && c.library.contains(
            call_node(ops, j, m),
        ) implies before(order.view(), i, j) by {
        lemma_marked_op(groups, i, k);
        lemma_marked_op(groups, j, m);
        reveal(ordered_where_required);
    }
    lemma_library_calls_in_line(c, ops, order.view());
}

/// The op of a marked node calls a library: a node is one call of one op.
proof fn lemma_marked_op(groups: Seq<&[KernelCall]>, i: int, k: int)
    requires
        0 <= i < groups.len() && 0 <= k < groups[i]@.len(),
        library_nodes(groups).contains(call_node(ops_sent(groups), i, k)),
    ensures
        has_library(groups[i]@),
{
    let ops = ops_sent(groups);
    let (p, q) = choose|p: int, q: int|
        #![trigger groups[p]@[q]]
        0 <= p < groups.len() && 0 <= q < groups[p]@.len() && calls_library(groups[p]@[q])
            && call_node(ops, i, k) == call_node(ops, p, q);
    assert(ops.get(i).len() == groups[i]@.len() && ops.get(p).len() == groups[p]@.len());
    if p < i {
        lemma_op_ends(ops, p, i);
    } else if i < p {
        lemma_op_ends(ops, i, p);
    }
}

/// **Captures `groups`' calls as graph `id`**, in an order of the groups that puts each behind
/// those that `needs` names ([`laid`]), checks the vendor's read-back against them, and records it.
/// Its nodes are exactly the calls. Its edges are the read-back's edges between calls, and they
/// keep the order that comes back (`keeps_order`). That order lets no library call run beside
/// another, and nothing beside a collective (`ordered_where_required`), so nothing of the graph
/// runs beside a collective (`nothing_beside_a_collective`), and of the calls that it marks as a
/// library's (`library_nodes`: all of them, and no other) none beside another
/// (`library_calls_in_line`). Refused, recording nothing, when the order would let it, when the
/// read-back differs or when its edges do not keep the order.
pub fn capture<V: VendorDriver>(
    dev: &mut Gpu<V>,
    caps: &mut Captures,
    groups: &[&[KernelCall]],
    needs: RaggedRef<'_, usize>,
    coll: Option<(&Collectives<V>, &Comm<V>)>,
    on: HandleTag,
    id: u64,
) -> (r: Result<(Captured, LaneOrder), i32>)
    requires
        !old(caps).graphs().contains_key(id as nat),
    ensures
        r matches Ok(c) ==> c.0.id() == id as nat && c.0.on() == (
            on.sid@,
            DeviceId(on.dev_id as nat),
            on.number as nat,
        ),
        r matches Ok(c) ==> final(caps).graphs() == old(caps).graphs().insert(
            id as nat,
            final(caps).graphs()[id as nat],
        ) && c.1.wf() && c.1.view().len() == groups@.len() && keeps_order(
            final(caps).graphs()[id as nat],
            ops_sent(groups@),
            c.1.view(),
        ) && ordered_where_required(groups@, &c.1) && nothing_beside_a_collective(
            final(caps).graphs()[id as nat],
        ) && final(caps).graphs()[id as nat].library == library_nodes(groups@)
            && library_calls_in_line(final(caps).graphs()[id as nat]),
        r is Err ==> final(caps).graphs() == old(caps).graphs(),
        final(caps).sid() == old(caps).sid() && final(caps).dev() == old(caps).dev(),
{
    let lens = call_counts(groups);
    let Some(at) = starts(lens.as_slice(), Ghost(ops_sent(groups@))) else {
        return Err(crate::backend::REFUSED_READBACK * 1000);
    };
    let ops = taken_ops(dev, groups, on.dev_id)?;
    let sizes = op_sizes(ops.as_slice(), Ghost((groups@, on.dev_id)));
    let order = laid(needs, sizes.as_slice(), raw_capture_lanes(dev));
    if order.calls().len() != groups.len() {
        return Err(crate::backend::REFUSED_LANES * 1000);
    }
    if let Some((_, op)) = first_overlap(sizes.as_slice(), &order) {
        return Err(checks::at(crate::backend::REFUSED_BESIDE, op));
    }
    proof {
        lemma_calls_ordered(groups@, sizes@, &order);
    }
    let ghost taken = ops@;
    let (handle, edges) = raw_capture(dev, Ghost((groups@, on.dev_id)), ops, &order, coll)?;
    let ghost marks = library_nodes(groups@);
    if !keeps(edges.as_slice(), at.as_slice(), &order, Ghost(ops_sent(groups@)), Ghost(marks)) {
        // The executable exists: destroy it before the refusal, so that it is not leaked. It stops
        // counting against the communicators that it captured a collective on only when that
        // destroy succeeded (`raw_destroy`). So a failed destroy keeps `end_comm` refused, as after
        // every failed capture.
        let _destroyed = raw_destroy(dev, handle).is_ok();
        return Err(crate::backend::REFUSED_READBACK * 1000);
    }
    let ghost read = RecordedGraph {
        nodes: ops_sent(groups@).all(),
        edges: edge_set(edges@),
        library: marks,
    };
    proof {
        lemma_collectives_alone(read, groups@, (on.dev_id, taken), &order);
        lemma_library_in_line(read, groups@, &order);
    }
    record_capture(caps, Ghost(id as nat), Ghost(read));
    Ok((Captured { handle, id, dev_id: on.dev_id, number: on.number, sid: on.sid }, order))
}

/// **Replays captured graph `g` on stream 0** after the device waits that `waits` gives. It is
/// recorded as one replay entry of `shape`'s launches, node map and edges, under the graph's own
/// id. A ticket exactly when `record`. A failed launch records nothing.
pub fn replay_op<V: VendorDriver>(
    dev: &mut Gpu<V>,
    log: &mut Log,
    waits: &Waits<SimtCore<V>>,
    g: &Captured,
    shape: Ghost<ReplayShape>,
    record: bool,
) -> (r: Result<Option<Issued>, VendorFail>)
    requires
        old(log).wf(),
        waits.sid@ == old(log).sid(),
        waits_in(waits.device@, waits.host@, waits.sid@),
    ensures
        r is Ok ==> recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
            Submission::Replay {
                launches: shape@.0,
                num: entry_num(final(log).entries().last()),
                stream: 0,
                graph: g.id(),
                node_of: shape@.1,
                edges: shape@.2,
                waits: waits_of(waits.sid@, ticket_sets(waits.device@), done_sets(waits.host@)),
                known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
            },
            record,
            issued_tok(r->Ok_0),
        ),
        r matches Ok(o) ==> (o is Some <==> record),
        r is Err ==> *final(log) == *old(log),
{
    let held = held_of(waits.device, &waits.host, waits.sid);
    match raw_replay(dev, waits, g.handle, record) {
        Ok(t) => {
            let t = as_asked(t, record)?;
            let tok = record_replay(log, shape, 0, Ghost(g.id()), held, record);
            proof {
                reveal(recorded);
            }
            Ok(issue(t, tok))
        },
        Err(f) => Err(f),
    }
}

/// **Waits until nothing this device was handed runs** (both streams, with a limit).
/// Trusted (assumption simt-launch): after an Ok drain of either kind, every call handed to this
/// device before it no longer runs and touches no memory. Nothing is recorded.
pub fn drain<V: VendorDriver>(dev: &mut Gpu<V>) -> (r: Result<Drained, i32>) {
    raw_drain(dev)
}

/// **Destroys captured graph `g`.** Every communicator that it captured a collective on then stops
/// counting it. Only `destroy_graph` of the trait calls this. Its `requires` hold the evidence that
/// nothing handed to this handle still runs, a replay of `g` without a ticket included. Nothing is
/// recorded.
pub fn destroy<V: VendorDriver>(dev: &mut Gpu<V>, g: Captured) -> (r: Result<(), i32>) {
    raw_destroy(dev, g.handle)
}

/// **The handle that a call is made on**: its session, its device's id (the device that every
/// pointer word must name) and its number.
pub struct HandleTag {
    /// The session.
    pub sid: Ghost<SessionId>,
    /// The device's id.
    pub dev_id: u64,
    /// The handle's number.
    pub number: u64,
}

/// **A captured graph**: the device's own graph, and the id that its read-back has in the captures.
/// Only `capture` makes one, right after it recorded that read-back, so `replay_op` replays the
/// executable whose read-back its entry names.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the id is read by specifications only"))]
pub struct Captured {
    handle: GraphHandle,
    id: u64,
    dev_id: u64,
    number: u64,
    sid: Ghost<SessionId>,
}

impl Captured {
    /// Whether it was captured on the handle with device id `dev_id` and number `number`.
    pub fn made_on(&self, dev_id: u64, number: u64) -> (r: bool)
        ensures
            r ==> self.on().1 == DeviceId(dev_id as nat) && self.on().2 == number as nat,
    {
        self.dev_id == dev_id && self.number == number
    }

    /// The session, device and number of the handle that captured it.
    pub closed spec fn on(&self) -> (SessionId, DeviceId, nat) {
        (self.sid@, DeviceId(self.dev_id as nat), self.number as nat)
    }

    /// The id of its read-back in the captures.
    pub closed spec fn id(&self) -> nat {
        self.id as nat
    }
}

/// **Why a launch or a capture of op `calls` on device `dev_id` would be refused** before any
/// device call, if it would: the vendor code. `pack` asks it, so that such an op is refused before
/// it is sent.
pub fn op_refusal(calls: &[KernelCall], dev_id: u64) -> Option<i32> {
    // Every check but the driver's own of a tensor map: the bytes given here in its place are never
    // read.
    let none = |_m: &MapAt| -> (r: Result<[u8; 128], i32>) { Ok([0u8;128]) };
    checks::ready(calls, dev_id, 0, &none).err()
}

/// Op `calls` as device `dev`, whose id is `dev_id`, takes it (`checks::ready`), or the code of its
/// first refusal. Nothing is queued.
fn taken<V: VendorDriver>(dev: &Gpu<V>, calls: &[KernelCall], dev_id: u64) -> (r: Result<
    TakenOp,
    i32,
>)
    ensures
        r matches Ok(op) ==> op_of(calls@, dev_id, op),
{
    let encode = |m: &MapAt| -> (r: Result<[u8; 128], i32>) { raw_encode(dev, m) };
    let op = checks::ready(calls, dev_id, 0, &encode)?;
    proof {
        lemma_op_of(calls@, dev_id, op, encode);
    }
    Ok(op)
}

/// The ops of a capture, each as `taken` gives it; a refusal names its call by its place among all
/// calls.
fn taken_ops<V: VendorDriver>(dev: &Gpu<V>, groups: &[&[KernelCall]], dev_id: u64) -> (r: Result<
    Vec<TakenOp>,
    i32,
>)
    ensures
        r matches Ok(ops) ==> ops_of(groups@, dev_id, ops@),
{
    let encode = |m: &MapAt| -> (r: Result<[u8; 128], i32>) { raw_encode(dev, m) };
    let ops = checks::ready_ops(groups, dev_id, &encode)?;
    proof {
        lemma_ops_of(groups@, dev_id, ops@, encode);
    }
    Ok(ops)
}

/// **One op of kernel calls on `stream`**, after the device waits on `waits`, recorded as one entry
/// whose `sent` is exactly the calls' code, words, grid and block and whose waits are the held
/// tokens'. A failed call records nothing.
pub fn launch_op<V: VendorDriver>(
    dev: &mut Gpu<V>,
    log: &mut Log,
    c: Submit<'_, V>,
    calls: &[KernelCall],
    coll: Option<(&Collectives<V>, &Comm<V>)>,
) -> (r: Result<Option<Issued>, VendorFail>)
    requires
        old(log).wf(),
        c.waits.sid@ == old(log).sid(),
        waits_in(c.waits.device@, c.waits.host@, c.waits.sid@),
        c.dev_id as nat == old(log).dev().0,
    ensures
        r is Ok ==> recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            known_of(ticket_sets(c.waits.device@), done_sets(c.waits.host@)),
            Submission::Op {
                at: c.at@,
                num: entry_num(final(log).entries().last()),
                stream: c.stream as nat,
                sent: calls_sent(calls@),
                staged: None,
                waits: waits_of(
                    c.waits.sid@,
                    ticket_sets(c.waits.device@),
                    done_sets(c.waits.host@),
                ),
                known: known_of(ticket_sets(c.waits.device@), done_sets(c.waits.host@)),
            },
            c.record,
            issued_tok(r->Ok_0),
        ),
        r matches Ok(o) ==> (o is Some <==> c.record),
        r is Err ==> *final(log) == *old(log),
{
    let held = held_of(c.waits.device, &c.waits.host, c.waits.sid);
    let op = match taken(dev, calls, c.dev_id) {
        Ok(op) => op,
        Err(code) => return Err(VendorFail { code, in_flight: false }),
    };
    match raw_launch_op(dev, &c, Ghost(calls@), op, coll) {
        Ok(t) => {
            let t = as_asked(t, c.record)?;
            let tok = record_op(
                log,
                c.at,
                c.stream,
                Ghost(calls_sent(calls@)),
                Ghost(None),
                held,
                c.record,
            );
            proof {
                reveal(recorded);
            }
            Ok(issue(t, tok))
        },
        Err(f) => { Err(f) },
    }
}

/// **One copy call of the ranges `of.0` on `stream`** (code `code`), after the device waits on
/// `waits`. It is recorded as one entry whose `sent` is exactly the copy's (`copy_sent`) and whose
/// staged bytes are `staged`. A failed call records nothing. `of.1` and `mem` are the range and the
/// memory of the slot that the copy was handed (`behind_call`).
#[cfg_attr(not(verus_keep_ghost), allow(unused_variables, reason = "code and staged are ghost: plain cargo erases their use"))]
pub fn copy_op<V: VendorDriver>(
    dev: &mut Gpu<V>,
    log: &mut Log,
    c: Submit<'_, V>,
    code: Ghost<Seq<u8>>,
    of: (&[(DevRange, DevRange)], &DevRange),
    mem: &mut SlotMem,
    staged: Ghost<Option<Mem>>,
) -> (r: Result<Option<Issued>, VendorFail>)
    requires
        old(log).wf(),
        c.waits.sid@ == old(log).sid(),
        waits_in(c.waits.device@, c.waits.host@, c.waits.sid@),
        c.dev_id as nat == old(log).dev().0,
    ensures
        r is Ok ==> recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            known_of(ticket_sets(c.waits.device@), done_sets(c.waits.host@)),
            Submission::Op {
                at: c.at@,
                num: entry_num(final(log).entries().last()),
                stream: c.stream as nat,
                sent: seq![copy_sent(code@, of.0@)],
                staged: staged@,
                waits: waits_of(
                    c.waits.sid@,
                    ticket_sets(c.waits.device@),
                    done_sets(c.waits.host@),
                ),
                known: known_of(ticket_sets(c.waits.device@), done_sets(c.waits.host@)),
            },
            c.record,
            issued_tok(r->Ok_0),
        ),
        r matches Ok(o) ==> (o is Some <==> c.record),
        r is Err ==> *final(log) == *old(log),
        behind_call(old(mem), final(mem)),
        r matches Err(f) ==> (!f.in_flight ==> *final(mem) == *old(mem)),
{
    let (ranges, r) = of;
    let on = (r.device_id(), r.base_addr(), r.length());
    let held = held_of(c.waits.device, &c.waits.host, c.waits.sid);
    let slots = [on];
    let on = CopyDevices { dev_id: c.dev_id, slots: slots.as_slice() };
    let pairs = match checks::copy_pairs(ranges, on) {
        Ok(pairs) => pairs,
        Err(code) => return Err(VendorFail { code, in_flight: false }),
    };
    match raw_copy(dev, &c, Ghost((ranges@, on)), pairs, mem) {
        Ok(t) => {
            let t = as_asked(t, c.record)?;
            let ghost sent = seq![copy_sent(code@, ranges@)];
            let drop = false;
            let staged = if drop {
                Ghost(None)
            } else {
                staged
            };
            let tok = record_op(log, c.at, c.stream, Ghost(sent), staged, held, c.record);
            proof {
                reveal(recorded);
            }
            Ok(issue(t, tok))
        },
        Err(f) => Err(f),
    }
}

/// **The host waits for ticket `t`'s own event**, then holds the `Done` of exactly the parts that
/// `t`'s own tokens name. `log` is the log that `t` was recorded in.
pub fn wait_done<V: VendorDriver>(dev: &mut Gpu<V>, log: &Log, t: &Issued) -> (r: Result<
    Tracked<Done>,
    i32,
>)
    requires
        t.submitted().sid() == log.sid() && t.submitted().dev() == log.dev(),
    ensures
        r matches Ok(d) ==> d@.sid() == t.submitted().sid() && d@.num() == t.submitted().num()
            && d@.dev() == t.submitted().dev() && d@.refs() == t.submitted().refs(),
        r matches Ok(d) ==> forall|s: SessionId, n: nat, e: EventRef, x: DeviceId| #[trigger]
            d@.tokens().contains(Know::Done(s, n, e, x)) <==> t.submitted().tokens().contains(
                Know::Submitted(s, n, e, x),
            ),
        r matches Ok(d) ==> forall|k: Know| #[trigger] d@.tokens().contains(k) ==> k is Done,
{
    match raw_wait(dev, &t.t) {
        Ok(()) => Ok(observe_done(log, Tracked(t.tok.borrow()))),
        Err(e) => Err(e),
    }
}

/// **Whether no abort of the session has begun** at this moment. It states nothing: no log holds
/// the moment.
pub fn no_abort<V: VendorDriver>(dev: &Gpu<V>) -> (r: Result<(), i32>) {
    raw_no_abort(dev)
}

/// **Whether ticket `t`'s own event completed.** When it did, the `Done` of exactly the parts that
/// `t`'s own tokens name. `log` is the log that `t` was recorded in.
pub fn query_done<V: VendorDriver>(dev: &mut Gpu<V>, log: &Log, t: &Issued) -> (r: Result<
    Option<Tracked<Done>>,
    i32,
>)
    requires
        t.submitted().sid() == log.sid() && t.submitted().dev() == log.dev(),
    ensures
        r matches Ok(Some(d)) ==> d@.sid() == t.submitted().sid() && d@.num() == t.submitted().num()
            && d@.dev() == t.submitted().dev() && d@.refs() == t.submitted().refs(),
        r matches Ok(Some(d)) ==> forall|s: SessionId, n: nat, e: EventRef, x: DeviceId| #[trigger]
            d@.tokens().contains(Know::Done(s, n, e, x)) <==> t.submitted().tokens().contains(
                Know::Submitted(s, n, e, x),
            ),
        r matches Ok(Some(d)) ==> forall|k: Know| #[trigger] d@.tokens().contains(k) ==> k is Done,
{
    match raw_query(dev, &t.t) {
        Ok(true) => Ok(Some(observe_done(log, Tracked(t.tok.borrow())))),
        Ok(false) => Ok(None),
        Err(e) => Err(e),
    }
}

/// **Keeps slot memory `m` for the life of the process**, for memory whose owner still lists its
/// address.
pub fn keep_host(m: SlotMem) {
    raw_keep_host(m)
}

/// **Gives the event slot of `t` back** to the device, which may record it again. `c` is the
/// evidence that `t` finished.
pub fn recycle<V: VendorDriver>(dev: &mut Gpu<V>, t: Issued, c: Tracked<&Done>)
    requires
        completes(t.submitted(), *c@),
{
    raw_recycle(dev, t.t)
}

/// **Records that the host held the evidence `dones`** at this point of the log. It makes no device
/// call.
pub fn saw(log: &mut Log, dones: Tracked<Seq<&Done>>)
    requires
        old(log).wf(),
        held_in(old(log).sid(), Seq::empty(), dones@),
    ensures
        recorded(
            old(log).entries(),
            final(log),
            old(log).sid(),
            old(log).dev(),
            held_known(Seq::empty(), dones@),
            Submission::Saw {
                refs: ISet::empty(),
                num: entry_num(final(log).entries().last()),
                known: held_known(Seq::empty(), dones@),
            },
            false,
            None,
        ),
{
    record_saw(log, dones)
}

} // verus!
