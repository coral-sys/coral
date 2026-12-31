//! **What a graph probe needs of this device** (`tests/fake-driver/tests/graph_order`): a log of
//! what the device was asked for, in order while the probe has it on, and the calls of each
//! captured graph, so that the probe can make the same calls again one at a time. Only in a build
//! with `--cfg coral_graph_probe`, which `tools/served_rustc.sh` refuses in a served build.
use super::comm::CollCall;
use super::{CaptureCall, Gpu, GraphHandle, HostSlot, KernelHandle, Ticket, VendorDriver, VendorError};
use crate::pack::Slot;
use coral_driver_ffi::{LibRun, RawAddr};
use std::collections::HashMap;

/// One call of a captured graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProbeCall {
    /// A kernel launch: the plan's arguments, from which its parameters were packed, and the grid.
    Kernel(KernelHandle, Vec<Slot>, [u32; 3]),
    /// A BLASLt product.
    Pick(LibRun),
    /// This rank's half of a collective.
    Coll(CollCall),
}

/// One thing that the device was asked for.
#[derive(Clone, Debug)]
pub enum ProbeOp {
    /// Copies, in order, on one stream.
    Copy(u32, Vec<(RawAddr, RawAddr, usize)>),
    /// A captured graph's launch.
    Replay(GraphHandle),
    /// This many launches outside a graph.
    Calls(usize),
}

/// What the probe records.
#[derive(Default)]
pub struct ProbeLog {
    /// Whether `ops` is recorded.
    pub on: bool,
    /// What the device was asked for since the probe last emptied this list.
    pub ops: Vec<ProbeOp>,
    /// The calls of each graph.
    pub graphs: HashMap<GraphHandle, Vec<ProbeCall>>,
    /// Every device allocation, address and bytes, in order.
    pub allocs: Vec<(u64, usize)>,
}

impl ProbeLog {
    pub(super) fn op(&mut self, op: ProbeOp) {
        if self.on {
            self.ops.push(op);
        }
    }
}

/// `calls` in the form that the probe keeps.
pub(super) fn kept<V: VendorDriver>(calls: &[CaptureCall<'_, V>]) -> Vec<ProbeCall> {
    let one = |c: &CaptureCall<'_, V>| match c {
        CaptureCall::Kernel { id, args, grid } => {
            ProbeCall::Kernel(*id, args.slots().to_vec(), *grid)
        }
        CaptureCall::Pick(run) => ProbeCall::Pick(*run),
        CaptureCall::Coll(_, _, call) => ProbeCall::Coll(*call),
    };
    calls.iter().map(one).collect()
}

impl<V: VendorDriver> Gpu<V> {
    /// The probe's log.
    pub fn probe(&mut self) -> &mut ProbeLog {
        &mut self.probe
    }

    /// The entry name of kernel `id`.
    pub fn probe_name(&self, id: KernelHandle) -> String {
        let of = self.kernels.iter().find(|(_, k)| **k == id);
        of.map_or("?".into(), |(k, _)| {
            String::from_utf8_lossy(&k.name).into_owned()
        })
    }

    /// An event recorded now on `stream`.
    ///
    /// # Errors
    /// The vendor's own error.
    pub fn probe_event(&mut self, stream: u32) -> Result<Ticket, VendorError> {
        self.record(stream)
    }

    /// The bytes of slot `s`. No copy into it may be running.
    ///
    /// # Errors
    /// A slot of another device.
    pub fn probe_bytes(&self, s: &HostSlot) -> Result<Vec<u8>, VendorError> {
        let mut out = vec![0; s.len()];
        self.read_host(s, 0, &mut out)?;
        Ok(out)
    }
}
