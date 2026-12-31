//! **Launches and copies**, and the load of a kernel (trust assumption `simt-launch`).
use super::mem::{Held, SlotMem};
use crate::backend::vendor::checks::{self, TakenKernel, TakenOp};
#[cfg(verus_keep_ghost)]
use crate::backend::vendor::checks::{copies_of, op_of};
use crate::backend::vendor::{CopyDevices, KernelCall, Submit, VendorFail};
#[cfg(coral_graph_probe)]
use crate::backend::vendor::Entry;
#[cfg(verus_keep_ghost)]
use crate::backend::vendor::behind_call;
use crate::device::comm::{Collectives, Comm};
use crate::device::{queuing_failed, CopyFailed, Gpu, KernelHandle, LaunchFailed, Ticket};
use crate::files::KernelFile;
use crate::layout::MapAt;
use crate::pack::{bind, PackedArgs};
use crate::backend::VendorDriver;
use coral_driver_ffi::{RawAddr, VendorError};
use coral_runtime_plugin::plugin::backend::DevRange;
use vstd::prelude::*;

verus! {

/// A kernel a device loaded, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `simt-vendor-calls`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExKernelHandle(KernelHandle);

/// `Gpu::encode_map(m)`: the driver's 128 bytes of tensor map `m`. It states nothing.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_encode<V: VendorDriver>(dev: &Gpu<V>, m: &MapAt) -> (r:
    Result<[u8; 128], i32>) {
    dev.encode_map(m).map_err(|e| e.code() as i32)
}

/// The device waits on the tickets of `c.waits` on `c.stream` (`Gpu::wait_device`), then runs `op`,
/// which is made of `_calls`: a collective on `coll`'s communicator (`Gpu::collective`), a BLASLt
/// pick (`Gpu::launch_blaslt`), or kernels (`Gpu::launch_op`, each with its words bound by
/// `bound`). One ticket after it when `c.record`. A collective without a communicator, or another
/// op with one, is refused. The stream and the waits are those of `c`, the one value from which the
/// entry is recorded.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_launch_op<V: VendorDriver>(
    dev: &mut Gpu<V>,
    c: &Submit<'_, V>,
    _calls: Ghost<Seq<KernelCall>>,
    op: TakenOp,
    coll: Option<(&Collectives<V>, &Comm<V>)>,
) -> (r: Result<Option<Ticket>, VendorFail>)
    requires
        op_of(_calls@, c.dev_id, op),
{
    let refused = |code: i32| VendorFail { code, in_flight: false };
    let wait = |dev: &mut Gpu<V>|
        c.waits.device.iter().try_for_each(|t| dev.wait_device(c.stream, &t.issued.t)).map_err(
            may_have_queued,
        );
    let ran = match (op, coll) {
        (TakenOp::Coll(call), Some((cl, comm))) => {
            wait(dev)?;
            dev.collective(c.stream, cl, comm, call, c.record)
        },
        (TakenOp::Pick(run), None) => {
            wait(dev)?;
            dev.launch_blaslt(c.stream, &run, c.record)
        },
        (TakenOp::Kernels(ks), None) => {
            let ks = bound(ks, 0).map_err(refused)?;
            wait(dev)?;
            let refs: Vec<(KernelHandle, &PackedArgs, [u32; 3])> = ks.iter().map(
                |(id, a, g)| (*id, a, *g),
            ).collect();
            dev.launch_op(c.stream, &refs, c.record)
        },
        _ => return Err(refused(crate::backend::REFUSED_MIXED * 1000)),
    };
    ran.map_err(launch_failed)
}

/// The device waits on the tickets of `c.waits` on `c.stream`, then `Gpu::copy` of `pairs`, each
/// `(dst, src, len)` one of the ranges `_of`, one ticket after all of them when `c.record`. Where
/// the slot memory `mem` is for one copy, it is `Gpu::copy_once` instead, which takes that memory's
/// bytes and pages; a refusal leaves both.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_copy<V: VendorDriver>(
    dev: &mut Gpu<V>,
    c: &Submit<'_, V>,
    _of: Ghost<(Seq<(DevRange, DevRange)>, CopyDevices<'_>)>,
    pairs: Vec<(RawAddr, RawAddr, usize)>,
    mem: &mut SlotMem,
) -> (r: Result<Option<Ticket>, VendorFail>)
    requires
        copies_of(_of@.0, _of@.1, pairs@) && _of@.1.dev_id == c.dev_id,
    ensures
        behind_call(old(mem), final(mem)),
        r matches Err(f) ==> (!f.in_flight ==> *final(mem) == *old(mem)),
{
    for t in c.waits.device {
        dev.wait_device(c.stream, &t.issued.t).map_err(may_have_queued)?;
    }
    let sent = match &mut mem.held {
        Held::Pinned(_) => dev.copy(c.stream, &pairs, c.record),
        Held::OneCopy(p) => dev.copy_once(c.stream, &pairs, p, c.record),
    };
    sent.map_err(copy_failed)
}

/// `Gpu::takes_structs()`: whether a kernel of this GPU may take a parameter by value. It states
/// nothing.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_takes_structs<V: VendorDriver>(dev: &Gpu<V>) -> bool {
    dev.takes_structs()
}

/// `Gpu::open_maps()`: the driver's encoder of tensor maps, open. It states nothing.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_open_maps<V: VendorDriver>(dev: &mut Gpu<V>) -> (r: Result<
    (),
    i32,
>) {
    dev.open_maps()
}

/// The load of `k`'s bytes against its pin with its symbol, block, dynamic shared memory and
/// cluster (`Gpu::load_in`), and the parameter sizes that the binary itself registered
/// (`Gpu::kernel_sizes`).
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_load<V: VendorDriver>(dev: &mut Gpu<V>, k: &KernelFile) -> (r:
    Result<(KernelHandle, Vec<usize>), i32>) {
    let name = std::ffi::CString::new(k.symbol.clone()).map_err(|_| crate::backend::UNFIT)?;
    let kernel = dev.load_in(&k.code, &k.code_sha256, &name, k.block, k.smem, k.cluster).map_err(
        |e| e.code() as i32,
    )?;
    let sizes = dev.kernel_sizes(kernel).ok_or(crate::backend::UNFIT)?;
    Ok((kernel, sizes))
}

} // verus!
/// Kernels as the device takes them: each with its words in the bindings' form ([`bind`]) and its
/// grid.
type Bound = Vec<(KernelHandle, PackedArgs, [u32; 3])>;

/// **The kernels `ks` with their words bound**; a refusal of the bindings names the kernel by its
/// place after `from`.
pub(super) fn bound(ks: Vec<TakenKernel>, from: usize) -> Result<Bound, i32> {
    let one = |(i, k): (usize, TakenKernel)| match bind(&k.words, k.sizes, &k.slots) {
        Ok(args) => Ok((k.kernel, args, k.grid)),
        Err(_) => Err(checks::at(crate::backend::REFUSED_SIZES, from + i)),
    };
    ks.into_iter().enumerate().map(one).collect()
}
/// `err`, out of a call that can queue work. Whether the work may run is decided by
/// [`queuing_failed`], the one place that tells our own refusal from the driver's error.
pub(super) fn may_have_queued(err: VendorError) -> VendorFail {
    launch_failed(queuing_failed(err))
}

/// A failed launch as the device reports it, in the form that the backend passes on.
pub(super) fn launch_failed(f: LaunchFailed) -> VendorFail {
    VendorFail {
        code: f.err.code() as i32,
        in_flight: f.in_flight,
    }
}

/// The same of a copy, which may have been sent in part. A part that went may run whatever the
/// error says: one of ours too, as when the session ends between two pieces.
pub(super) fn copy_failed(f: CopyFailed) -> VendorFail {
    launch_failed(LaunchFailed {
        err: f.err,
        in_flight: f.enqueued > 0 || queuing_failed(f.err).in_flight,
    })
}

#[cfg(coral_graph_probe)]
impl Entry {
    /// Its kernel, for a graph probe: none for a pick or a collective.
    pub(in crate::backend) fn probe_kernel(&self) -> Option<KernelHandle> {
        self.kernel
    }

    /// Whether it is what `c` runs, for a graph probe.
    pub(in crate::backend) fn probe_runs(&self, c: &crate::device::probe::ProbeCall) -> bool {
        use crate::device::probe::ProbeCall;
        match c {
            ProbeCall::Kernel(id, ..) => self.kernel == Some(*id),
            ProbeCall::Pick(run) => self.pick == Some(run.pick),
            ProbeCall::Coll(c) => self
                .coll
                .is_some_and(|(op, t)| checks::coll_op(op) == Some(c.op) && t == c.dtype),
        }
    }

    /// `slots` packed for its kernel as the launches of a plan are, for a graph probe. `encode`
    /// gives the driver's bytes of a tensor map, by the pointer as it stands in `slots`.
    pub(in crate::backend) fn probe_pack(
        &self,
        slots: &[crate::pack::Slot],
        encode: crate::pack::Encode<'_>,
    ) -> Result<crate::pack::PackedArgs, String> {
        crate::pack::launch_args(slots, &self.sizes, &self.by_value, encode)
            .map_err(|e| format!("{e:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::copy_failed;
    use crate::backend::REFUSED_GIVEN_UP;
    use crate::device::{own_refusal, CopyFailed};
    use coral_driver_ffi::VendorError;

    /// **A copy of which a part went may run, whoever refused the rest**; nothing runs only where
    /// we refused and nothing went.
    #[test]
    fn a_copy_that_went_in_part_may_run() {
        let ours = own_refusal(REFUSED_GIVEN_UP);
        for (err, enqueued, runs) in [
            (ours, 0, false),
            (ours, 1, true),
            (VendorError::INVALID_VALUE, 0, true),
            (VendorError::INVALID_VALUE, 1, true),
        ] {
            let f = copy_failed(CopyFailed { err, enqueued });
            assert_eq!((f.code, f.in_flight), (err.code().cast_signed(), runs));
        }
    }
}
