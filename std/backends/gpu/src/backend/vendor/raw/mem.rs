//! **Memory**: the calls that make, free, write and read device and slot memory (trust assumption
//! `simt-memory`).
use crate::device::Gpu;
use crate::backend::VendorDriver;
use coral_driver_ffi::process_end::abort_saying;
use coral_driver_ffi::{HostPages, MappedHostAlloc};
use coral_collections::parts::{FillWhole, PartRunner};
use vstd::prelude::*;

verus! {

/// A staging slot's memory, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `simt-memory`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExSlotMem(SlotMem);

/// **The bytes of slot memory `m`**, as the host reads them while no copy runs on it. The proofs do
/// not see into it: only `host_write`, `host_make`, `host_read`, `alloc_host`, `behind_call` and
/// `readback_target` speak of it (trust assumption `simt-memory`).
// verus-lint: allow(bytes): host memory is bytes; this is the one statement of what a slot holds
// Trust assumption `simt-memory`.
pub uninterp spec fn host_bytes(m: &SlotMem) -> Seq<u8>;

/// **Whether `m` is for one copy after each fill.** It is fixed when the memory is made
/// (`alloc_host`).
// Trust assumption `simt-memory`.
pub uninterp spec fn for_one_copy(m: &SlotMem) -> bool;

/// `Gpu::alloc_alike(len, alike)`.
// Trust assumption `simt-memory`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_alloc<V: VendorDriver>(
    dev: &mut Gpu<V>,
    len: usize,
    alike: u64,
) -> (r: Result<u64, i32>) {
    dev.alloc_alike(len, alike).map_err(|e| e.code() as i32)
}

/// `len` bytes of slot memory and their address: `Gpu::alloc_host_mem(len)` with its mapped device
/// address, or, for one copy, `HostPages::new(len)`, which the driver does not know, with its own
/// address.
// Trust assumption `simt-memory`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_alloc_host<V: VendorDriver>(
    dev: &mut Gpu<V>,
    len: usize,
    one_copy: bool,
) -> (r: Result<(SlotMem, u64), i32>)
    ensures
        r matches Ok(p) ==> host_bytes(&p.0).len() == len && for_one_copy(&p.0) == one_copy,
{
    let made = if one_copy {
        HostPages::new(len).map(|p| (p.addr(), Held::OneCopy(p)))
    } else {
        dev.alloc_host_mem(len).map(|m| (m.dev_addr(), Held::Pinned(m)))
    };
    made.map(|(at, held)| (SlotMem { held }, at)).map_err(|e| e.code() as i32)
}

/// Ends slot memory `m`. Pinned memory goes to `Gpu::free_host_mem`, and is given back as soon as
/// its block has no other slot. Memory for one copy goes back at once, since no copy names it, and
/// then the ring that its bytes were sent through ends (`Gpu::end_ring`).
// Trust assumption `simt-memory`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_free_host<V: VendorDriver>(dev: &mut Gpu<V>, m: SlotMem) {
    match m.held {
        Held::Pinned(m) => dev.free_host_mem(m),
        Held::OneCopy(p) => {
            drop(p);
            dev.end_ring();
        },
    }
}

/// The host writes `src`, of the slot memory's length, over all of it.
// Trust assumption `simt-memory`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_host_write(m: &mut SlotMem, src: &[u8])
    requires
        src@.len() == host_bytes(old(m)).len(),
    ensures
        host_bytes(final(m)) == src@ && for_one_copy(final(m)) == for_one_copy(old(m)),
{
    // The lengths agree by the `requires`, since the memory's bytes are its length. If they ever
    // did not, the process would stop here by name rather than write a part (either write would
    // refuse by panicking).
    if src.len() != m.held.len() {
        abort_saying("coral-backend-simt: a host buffer has another length than its contract says");
    }
    match &mut m.held {
        Held::Pinned(m) => m.write(0, src),
        Held::OneCopy(p) => p.fill(src),
    }
}

/// `work` writes over all of the slot memory: memory for one copy is this process's own, so the
/// bytes are made there; pinned memory is never lent out, so they are made beside it and copied.
// Trust assumption `simt-memory`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_host_make<W: FillWhole, S: PartRunner>(
    m: &mut SlotMem,
    work: &W,
)
    requires
        work.takes(host_bytes(old(m)).len() as int),
    ensures
        host_bytes(final(m)).len() == host_bytes(old(m)).len() && work.made(host_bytes(final(m))),
        for_one_copy(final(m)) == for_one_copy(old(m)),
{
    match &mut m.held {
        Held::OneCopy(p) => work.make::<S>(p.bytes_mut()),
        Held::Pinned(m) => {
            let mut made = vec![0u8; m.len()];
            work.make::<S>(&mut made);
            m.write(0, &made);
        },
    }
}

/// The host reads all of the slot memory's bytes.
// Trust assumption `simt-memory`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_host_read(m: &SlotMem) -> (v: Vec<u8>)
    ensures
        v@ == host_bytes(m),
{
    // A read of the whole allocation is inside it, so it is never refused. If it ever were, the
    // process would stop here rather than give bytes it did not read (`read_whole`).
    match read_whole(
        m.held.len(),
        |v|
            match &m.held {
                Held::Pinned(m) => m.read(0, v).is_ok(),
                Held::OneCopy(p) => {
                    v.copy_from_slice(p.bytes());
                    true
                },
            },
    ) {
        Some(v) => v,
        None => abort_saying(
            "coral-backend-simt: a host buffer refused a read of its whole length",
        ),
    }
}

/// The memory that a readback writes, handed back unchanged. Its bytes are the ones the readback
/// stored once its ticket is done, which the proofs do not know.
// Trust assumption `simt-memory`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_readback_target(m: SlotMem) -> (r: SlotMem)
    ensures
        host_bytes(&r).len() == host_bytes(&m).len() && for_one_copy(&r) == for_one_copy(&m),
{
    m
}

/// Slot memory `m` is never freed (`std::mem::forget`). A line on stderr says so.
// Trust assumption `simt-memory`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_keep_host(m: SlotMem) {
    std::mem::forget(m);
    coral_driver_ffi::report(
        format_args!("coral-backend-simt: a host allocation given to another handle to free is kept, not freed"),
    );
}

} // verus!
/// **The `len` bytes that `read` fills**, or `None` when it refuses: never a buffer that it did
/// not fill.
pub(in crate::backend::vendor) fn read_whole(
    len: usize,
    read: impl FnOnce(&mut [u8]) -> bool,
) -> Option<Vec<u8>> {
    let mut v = vec![0u8; len];
    if read(&mut v) {
        Some(v)
    } else {
        None
    }
}
/// **A staging slot's memory**: pinned, or for one copy after each fill.
pub struct SlotMem {
    pub(super) held: Held,
}

/// What a slot's memory is: pinned and mapped for the device, or this process's own, for one copy
/// after each fill.
pub(super) enum Held {
    Pinned(MappedHostAlloc),
    OneCopy(HostPages),
}

impl Held {
    fn len(&self) -> usize {
        match self {
            Held::Pinned(m) => m.len(),
            Held::OneCopy(p) => p.bytes().len(),
        }
    }
}
