//! **The calls that a graph probe makes** (`crate::device::probe`): the calls of a captured graph
//! again, one at a time or as another graph, each the way `vendor` makes it, and the calls of an op
//! that is launched outside a graph. Only in a build with `--cfg coral_graph_probe`.
use super::vendor::checks::{self, TakenOp};
use super::{SimtCore, SimtPacked, VendorDriver};
use crate::device::probe::ProbeCall;
use crate::device::{CaptureCall, Gpu, GraphHandle};
use crate::pack::PackedArgs;

impl<V: VendorDriver> SimtCore<V> {
    /// The device itself.
    pub fn probe_dev(&mut self) -> &mut Gpu<V> {
        &mut self.dev
    }

    /// **The calls that a launch of `op` makes**, in order. They come from the same check as those
    /// of the launch itself.
    ///
    /// # Errors
    /// The code with which that check refuses `op`. The launch would be refused with it too.
    pub fn probe_packed(&self, op: &SimtPacked) -> Result<Vec<ProbeCall>, i32> {
        let taken = checks::ready(op.calls.as_slice(), self.dev_id, 0, &|m| {
            self.dev.encode_map(m)
        })?;
        Ok(match taken {
            TakenOp::Kernels(all) => all
                .into_iter()
                .map(|k| ProbeCall::Kernel(k.kernel, k.slots, k.grid))
                .collect(),
            TakenOp::Pick(run) => vec![ProbeCall::Pick(run)],
            TakenOp::Coll(call) => vec![ProbeCall::Coll(call)],
        })
    }

    /// **The launch digest of what `c` runs**, from the table that the handle packs its launches
    /// from; `None` when the table has no entry.
    pub fn probe_code(&self, c: &ProbeCall) -> Option<Vec<u8>> {
        self.kernels
            .iter()
            .find(|e| e.probe_runs(c))
            .map(|e| e.digest().to_vec())
    }

    /// The parameters of kernel launch `c`, packed from its arguments as the plan's were. A tensor
    /// map is encoded anew, from the pointer that `c` has.
    fn probe_args(&self, c: &ProbeCall) -> Result<PackedArgs, String> {
        let ProbeCall::Kernel(_, slots, _) = c else {
            return Err("no kernel".into());
        };
        let entry = self
            .kernels
            .iter()
            .find(|e| e.probe_runs(c))
            .ok_or("a kernel of no entry")?;
        entry.probe_pack(slots, &|m| self.dev.encode_map(m))
    }

    /// Makes one call on stream 0, outside a graph. Of a collective it makes this rank's part
    /// alone: the peer makes its own.
    ///
    /// # Errors
    /// The call's own error, as text.
    pub fn probe_call(&mut self, c: &ProbeCall) -> Result<(), String> {
        let done = match c {
            ProbeCall::Kernel(id, _, grid) => {
                let args = self.probe_args(c)?;
                self.dev.launch_op(0, &[(*id, &args, *grid)], false)
            }
            ProbeCall::Pick(run) => self.dev.launch_blaslt(0, run, false),
            ProbeCall::Coll(call) => {
                let (Some(cl), Some(comm)) = (&self.coll, &self.comm) else {
                    return Err("no group".into());
                };
                self.dev.collective(0, cl, comm, *call, false)
            }
        };
        done.map(|_| ()).map_err(|e| format!("{e:?}"))
    }

    /// Captures `calls` the way a plan's calls are captured.
    ///
    /// # Errors
    /// The capture's own error, as text.
    pub fn probe_capture(&mut self, calls: &[ProbeCall]) -> Result<GraphHandle, String> {
        let packed = calls.iter().map(|c| match c {
            ProbeCall::Kernel(..) => self.probe_args(c).map(Some),
            _ => Ok(None),
        });
        let packed = packed.collect::<Result<Vec<_>, String>>()?;
        let mut all = Vec::with_capacity(calls.len());
        for (c, p) in calls.iter().zip(&packed) {
            all.push(match (c, p) {
                (ProbeCall::Kernel(id, _, grid), Some(args)) => CaptureCall::Kernel {
                    id: *id,
                    args,
                    grid: *grid,
                },
                (ProbeCall::Pick(run), _) => CaptureCall::Pick(*run),
                (ProbeCall::Coll(call), _) => {
                    let (Some(cl), Some(comm)) = (&self.coll, &self.comm) else {
                        return Err("no group".into());
                    };
                    CaptureCall::Coll(cl, comm, *call)
                }
                (ProbeCall::Kernel(..), None) => return Err("a kernel without arguments".into()),
            });
        }
        self.dev
            .capture(&all)
            .map(|(g, _)| g)
            .map_err(|e| format!("{e:?}"))
    }

    /// **`c` with the kernel of launch digest `code` in place of its own**, over the same arguments
    /// and grid. It is for a kernel that is broken on purpose, which [`SimtCore::load_kernel`]
    /// added after device initialization. Its parameters are packed by its own entry, so it has to
    /// take what the right kernel takes.
    ///
    /// # Errors
    /// A call that launches no kernel, and a digest that no loaded kernel has.
    pub fn probe_instead(&self, c: &ProbeCall, code: &[u8]) -> Result<ProbeCall, String> {
        let ProbeCall::Kernel(_, slots, grid) = c else {
            return Err("a call of no kernel".into());
        };
        let id = self
            .kernels
            .iter()
            .find(|e| e.digest() == code)
            .and_then(|e| e.probe_kernel());
        Ok(ProbeCall::Kernel(
            id.ok_or("no kernel of this digest is loaded")?,
            slots.clone(),
            *grid,
        ))
    }
}
