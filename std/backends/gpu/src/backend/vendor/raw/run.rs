//! **One GPU's run**: graphs captured and replayed, waits, the session's watch and the end (trust
//! assumptions `simt-capture-replay`, `simt-launch`, `simt-collectives` and `simt-vendor-calls`).
use super::launch::{bound, launch_failed, may_have_queued};
#[cfg(verus_keep_ghost)]
use crate::backend::vendor::checks::ops_of;
use crate::backend::vendor::checks::{self, TakenOp};
use crate::backend::vendor::{GpuOpenRefusal, KernelCall, VendorFail};
use crate::backend::{fault, SimtCore, REFUSED_DRAIN_UNFINISHED};
use crate::device::comm::{Collectives, Comm};
use crate::device::{DeviceOpenRefusal, Gpu, GraphHandle, SessionAbort, Ticket};
use crate::backend::VendorDriver;
use crate::capture::kept::calls_order;
use coral_runtime_plugin::device_order::LaneOrder;
use coral_driver_ffi::{FfiErr, VendorError};
use coral_runtime_plugin::plugin::backend::{Drained, FaultKind, Waits};
use coral_runtime_plugin::plugin::open::HeldWhy;
use std::sync::Arc;
use vstd::prelude::*;

verus! {

/// A graph a device captured, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `simt-vendor-calls`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExGraphHandle(GraphHandle);

/// **The target that device `dev` reports for itself** (such as `hip:gfx90a`), read when it was
/// opened. The proofs do not see into it: only `vendor::target` speaks of it.
// Trust assumption `simt-vendor-calls`.
pub uninterp spec fn target_of<V: VendorDriver>(dev: &Gpu<V>) -> Seq<char>;

/// `Gpu::capture_lanes()`: how many lanes this device records. It states nothing.
// Trust assumption `simt-capture-replay`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_capture_lanes<V: VendorDriver>(dev: &Gpu<V>) -> usize {
    dev.capture_lanes()
}

/// The capture of `groups`' calls, each on its group's lane in `order` (`Gpu::capture_in`; stream 0
/// is the first lane), each call made as `raw_launch_op` makes it: `ops` are made of them, op by
/// op. `order` is whole, as `calls_order` needs it. It gives the graph and the edges between calls,
/// after the read-back check passed.
// Trust assumption `simt-capture-replay`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_capture<V: VendorDriver>(
    dev: &mut Gpu<V>,
    _of: Ghost<(Seq<&[KernelCall]>, u64)>,
    ops: Vec<TakenOp>,
    order: &LaneOrder,
    coll: Option<(&Collectives<V>, &Comm<V>)>,
) -> (r: Result<(GraphHandle, Vec<(u64, u64)>), i32>)
    requires
        ops_of(_of@.0, _of@.1, ops@) && order.wf(),
{
    use crate::device::{CaptureCall, CaptureRefusal};
    let mut at = 0;
    let mut bound_ops = Vec::with_capacity(ops.len());
    for op in ops {
        bound_ops.push(match op {
            TakenOp::Kernels(ks) => {
                let (first, n) = (at, ks.len());
                at += n;
                Ok(bound(ks, first)?)
            }
            library => {
                at += 1;
                Err(library)
            }
        });
    }
    let mut capture: Vec<CaptureCall<'_, V>> = Vec::new();
    let lens: Vec<usize> = bound_ops.iter().map(|op| op.as_ref().map_or(1, Vec::len)).collect();
    for op in &bound_ops {
        match (op, coll) {
            (Ok(ks), _) => {
                capture.extend(ks.iter().map(|(id, args, grid)| CaptureCall::Kernel { id: *id, args, grid: *grid }))
            }
            (Err(TakenOp::Pick(run)), _) => capture.push(CaptureCall::Pick(*run)),
            (Err(TakenOp::Coll(call)), Some((cl, comm))) => capture.push(CaptureCall::Coll(cl, comm, *call)),
            (Err(_), _) => return Err(checks::at(crate::backend::REFUSED_MIXED, capture.len())),
        }
    }
    dev.capture_in(&capture, &calls_order(order, &lens)).map_err(|e| match e {
        CaptureRefusal::Vendor(v) => v.code() as i32,
        CaptureRefusal::ReadBack(_) => crate::backend::REFUSED_READBACK * 1000,
    })
}

/// The device waits on the tickets of `waits` on stream 0, then `Gpu::replay` of graph `handle`,
/// one ticket after it when `record`.
// Trust assumption `simt-capture-replay`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_replay<V: VendorDriver>(dev: &mut Gpu<V>, waits: &Waits<SimtCore<V>>, handle: GraphHandle, record: bool) -> (r: Result<Option<Ticket>, VendorFail>) {
    for t in waits.device {
        dev.wait_device(0, &t.issued.t).map_err(may_have_queued)?;
    }
    dev.replay(handle, record).map_err(launch_failed)
}

/// `Gpu::destroy_graph(handle)`: both streams are waited for (with a limit), and the runtime frees
/// the executable, which is never launched again. Then the graph no longer counts against any
/// communicator that it captured a collective on. A failed wait or free leaves it counted.
// Trust assumption `simt-capture-replay`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_destroy<V: VendorDriver>(dev: &mut Gpu<V>, handle: GraphHandle) -> (r: Result<(), i32>) {
    dev.destroy_graph(handle).map_err(|e| e.code() as i32)
}

/// `Gpu::drain()`: a wait, with a limit, for everything enqueued on both streams, then a read of
/// the session's abort flag.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_drain<V: VendorDriver>(dev: &mut Gpu<V>) -> (r: Result<Drained, i32>) {
    dev.drain().map_err(|e| e.code() as i32)
}

/// `Gpu::wait(t)`.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_wait<V: VendorDriver>(dev: &mut Gpu<V>, t: &Ticket) -> (r: Result<(), i32>) {
    dev.wait(t).map_err(|e| e.code() as i32)
}

/// `Gpu::query(t)`.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_query<V: VendorDriver>(dev: &mut Gpu<V>, t: &Ticket) -> (r: Result<bool, i32>) {
    dev.query(t).map_err(|e| e.code() as i32)
}

/// `Gpu::none_began_by_now()`: whether no abort of the session has begun, read after everything
/// that this thread did before. It states nothing.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_no_abort<V: VendorDriver>(dev: &Gpu<V>) -> (r: Result<(), i32>) {
    dev.none_began_by_now().map_err(|e| e.code() as i32)
}

/// `Gpu::recycle(t)`; a ticket of another device is dropped.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_recycle<V: VendorDriver>(dev: &mut Gpu<V>, t: Ticket) {
    let Ok(()) = dev.recycle(t) else { return };
}

/// `Gpu::close()`: a last wait for both streams, then the end of everything the device has. `Err`
/// when it was given up instead.
// Trust assumption `simt-launch`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_close<V: VendorDriver>(dev: Gpu<V>) -> (r: Result<(), i32>) {
    dev.close().map_err(|e| e.code() as i32)
}

/// `Gpu::serial()`: the serial of the device's runtime. No other runtime of this process has it.
// Trust assumption `simt-vendor-calls`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_serial<V: VendorDriver>(dev: &Gpu<V>) -> (r: u64) {
    dev.serial()
}

/// `Gpu::target()`: the device's own target, spelled as the backend ids of the device table are.
// Trust assumption `simt-vendor-calls`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_target<V: VendorDriver>(dev: &Gpu<V>) -> (r: String)
    ensures
        r@ == target_of(dev),
{
    dev.target()
}

/// One session over `gpus` GPUs (`SessionAbort::new`), with a step limit of `step_limit_secs` and
/// the other limits of `first`, and its watch started. It states nothing. `Err`: the watch did not
/// start.
// Trust assumption `simt-collectives`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_session<V: VendorDriver>(first: &Gpu<V>, gpus: usize, step_limit_secs: u32) -> (r: Result<Arc<SessionAbort>, i32>) {
    let session = SessionAbort::new(first.limits_with(step_limit_secs), gpus);
    session.start_watch().map_err(|e| e.code() as i32)?;
    Ok(session)
}

/// `Gpu::in_session(session, at)`: the GPU's calls are watched from place `at` of `session`. It
/// states nothing.
// Trust assumption `simt-collectives`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_in_session<V: VendorDriver>(dev: &mut Gpu<V>, session: &Arc<SessionAbort>, at: usize) -> (r: Result<(), i32>) {
    dev.in_session(session, at).map_err(|e| e.code() as i32)
}

/// `Gpu::abandon()`, and the communicator and its library kept for the process: nothing is waited
/// for or freed.
// Trust assumption `simt-collectives`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_abandon<V: VendorDriver>(dev: Gpu<V>, c: Option<Arc<Collectives<V>>>, comm: Option<Comm<V>>) {
    dev.abandon();
    std::mem::forget((c, comm));
}

/// `device::a_step_is_late()`: whether a call of this process is past its limit, or a GPU was given
/// up. It states nothing.
// Trust assumption `simt-collectives`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_a_step_is_late() -> bool {
    crate::device::a_step_is_late()
}

} // verus!

impl From<DeviceOpenRefusal> for GpuOpenRefusal {
    fn from(e: DeviceOpenRefusal) -> Self {
        let held = match &e {
            DeviceOpenRefusal::Ffi(FfiErr::AfterOpen { rest: Err(e), .. }) => {
                // That wait's limit is ours, so then the driver has said nothing: no wait of its
                // own answers "not ready".
                let ours = *e == VendorError::NOT_READY;
                let code = if ours {
                    REFUSED_DRAIN_UNFINISHED
                } else {
                    e.code().cast_signed()
                };
                Some(HeldWhy::Failed(Some(fault(FaultKind::Device, code))))
            }
            _ => None,
        };
        GpuOpenRefusal {
            why: format!("{e:?}"),
            held,
        }
    }
}

/// A device that says no more than its words, such as a test's.
impl From<String> for GpuOpenRefusal {
    fn from(why: String) -> Self {
        GpuOpenRefusal { why, held: None }
    }
}
