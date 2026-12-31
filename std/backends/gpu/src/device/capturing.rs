//! **A capture on one GPU**: the calls into the open capture, its end, and the check of what the
//! vendor then reads back against those calls ([`crate::capture::check`]). A capture that fails
//! part way never lets a communicator end while a graph may still hold its collective.
use coral_driver_ffi::{VendorError, STREAMS};
use coral_runtime_plugin::device_order::LaneOrder;

use super::lanes::Lanes;
use super::{own_refusal, CaptureCall, CaptureRefusal, Gpu, GraphHandle, VendorDriver};
use crate::capture::order::{GraphCall, LaunchShape, LibWorkspace};
use crate::capture::read_back::{asks_params, expected, read_back, CallGiven, NodeSaid};

/// The edges between the calls of a capture, by their places.
type CallEdges = Vec<(u64, u64)>;

/// The communicators that `calls` run collectives on, by their numbers.
fn captured_comms<V: VendorDriver>(calls: &[CaptureCall<'_, V>]) -> Vec<u64> {
    let of = |c: &CaptureCall<'_, V>| match c {
        CaptureCall::Coll(_, comm, _) => Some(comm.number()),
        _ => None,
    };
    calls.iter().filter_map(of).collect()
}

impl<V: VendorDriver> Gpu<V> {
    /// **How many lanes a capture may have here**: both streams where the driver says of each edge
    /// what it is (CUDA), else stream 0 alone (HIP, assumption `graph-edges`).
    pub fn capture_lanes(&self) -> usize {
        if self.owned.rt.rt().branches_read_back() {
            STREAMS as usize
        } else {
            1
        }
    }

    /// [`Gpu::capture_in`] with every call on one lane, each after the one before.
    pub fn capture(
        &mut self,
        calls: &[CaptureCall<'_, V>],
    ) -> Result<(GraphHandle, CallEdges), CaptureRefusal> {
        self.capture_in(calls, &LaneOrder::one_lane(calls.len()))
    }

    /// **Captures `calls` in `order` as one graph and checks what the vendor reads back**
    /// ([`crate::capture::check`]): every kernel call is one kernel node with its function, grid,
    /// block, shared memory and parameter bytes, every library call has its own nodes, each call
    /// runs after those that the order puts before it, and no edge joins two that it leaves
    /// unordered. Gives the graph and the edges between calls.
    ///
    /// Lane 0 is stream 0. Lane 1 is stream 1, which is joined back before the graph's end
    /// (`super::lanes`). Refused: an order of more lanes than [`Gpu::capture_lanes`], and a library
    /// call on lane 1. A library runs on stream 0, and two collectives begun in another order on
    /// two GPUs would wait for each other.
    ///
    /// Every kernel call must name a kernel of this handle, with that kernel's parameter sizes;
    /// this is checked before the capture opens. The graph is live, and counted against every
    /// communicator that it captured a collective on, until [`Gpu::destroy_graph`] destroys it.
    ///
    /// A capture that fails part way is ended, and what its end gave decides (`Life`): a
    /// graph is live like any other until [`Gpu::destroy_graph`] destroyed it, here at once; after
    /// an end that failed, a half-made graph may live that nobody can name, so its communicators
    /// are held for good. `end_comm` refuses a held communicator (on MI210 such an end hangs). A
    /// capture refused before it opened holds none.
    pub fn capture_in(
        &mut self,
        calls: &[CaptureCall<'_, V>],
        order: &LaneOrder,
    ) -> Result<(GraphHandle, CallEdges), CaptureRefusal> {
        self.none_began().map_err(CaptureRefusal::Vendor)?;
        let no = |code: i32| CaptureRefusal::Vendor(own_refusal(code));
        let lanes = Lanes::of(order, calls.len(), self.capture_lanes())
            .ok_or_else(|| no(crate::backend::REFUSED_LANES * 1000))?;
        let library = |c: &CaptureCall<'_, V>| !matches!(c, CaptureCall::Kernel { .. });
        let stray = (0..)
            .zip(calls)
            .find(|(i, c)| lanes.stream(*i) != 0 && library(c));
        if let Some((i, _)) = stray {
            return Err(no(
                crate::backend::REFUSED_LIB_STREAM * 1000 - i.min(999) as i32
            ));
        }
        let given = calls.iter().map(|c| self.given(c)).collect();
        let expected = expected(given).map_err(|code| CaptureRefusal::Vendor(own_refusal(code)))?;
        self.sends_what_waits().map_err(CaptureRefusal::Vendor)?;
        let (rt, watch) = (&mut self.owned.rt, &mut self.watch);
        watch
            .under_drain_limit(|| rt.rt_mut().begin_capture())
            .map_err(CaptureRefusal::Vendor)?;
        self.life.capture_opened();
        let comms = captured_comms(calls);
        let (exec, judged) = match self.capture_body((calls, order, lanes), &expected) {
            Ok(made) => made,
            // Nobody can say whether a half-made graph lives, and a stream may still capture, so
            // nothing is waited for.
            Err(e) => {
                self.life.capture_unsettled(&comms);
                return Err(CaptureRefusal::Vendor(e));
            }
        };
        self.graphs.insert(exec, self.life.graph_made(comms));
        match judged {
            Ok(edges) => {
                #[cfg(coral_graph_probe)]
                self.probe.graphs.insert(exec, super::probe::kept(calls));
                Ok((exec, edges))
            }
            Err(why) => {
                // A wait or a destroy that fails leaves the graph to the teardown, and its
                // communicators held.
                let _gone = self.destroy_graph(exec).is_ok();
                Err(why)
            }
        }
    }

    /// What call `c` asks for, and what this GPU knows of it.
    fn given<'a>(&mut self, c: &CaptureCall<'a, V>) -> CallGiven<'a> {
        match c {
            CaptureCall::Kernel { id, args, grid } => {
                let starts = self.rt().kernel_launch(*id);
                CallGiven::Launch {
                    own: self.own_kernel(*id).is_ok(),
                    takes: self.rt().kernel_param_sizes(*id),
                    sizes: args.sizes(),
                    starts: starts.map(|(func, _, block, shared)| LaunchShape {
                        func,
                        grid: *grid,
                        block,
                        shared,
                    }),
                    params: args.args().param_bytes(),
                }
            }
            CaptureCall::Pick(run) => CallGiven::Product {
                workspace: LibWorkspace {
                    at: run.workspace,
                    bytes: run.workspace_len,
                },
            },
            // A collective that no plain call opened would void the capture, and its communicator
            // would then never end.
            CaptureCall::Coll(c, comm, call) => CallGiven::Collective {
                own: comm.is_of(self.serial()),
                opened: comm
                    .rank()
                    .is_some_and(|at| c.first().cover(call.op, call.dtype, call.count, at.nranks)),
            },
        }
    }

    /// The capture after `begin_capture`: the calls, the end, and the check of the read-back. Gives
    /// the executable with what the check said of it, or why the capture's end failed.
    fn capture_body(
        &mut self,
        (calls, order, mut lanes): (&[CaptureCall<'_, V>], &LaneOrder, Lanes<'_>),
        expected: &[GraphCall],
    ) -> Result<(GraphHandle, Result<CallEdges, CaptureRefusal>), VendorError> {
        let issued = (0..)
            .zip(calls)
            .try_for_each(|(i, c)| self.issue(c, i, &mut lanes));
        let (rt, watch) = (&mut self.owned.rt, &mut self.watch);
        let exec = watch.under_drain_limit(|| {
            rt.end_capture_without(&mut crate::capture::needless::needless_edges)
        })?;
        let judged = issued
            .and_then(|()| lanes.end(self.rt()))
            .map_err(CaptureRefusal::Vendor)
            .and_then(|()| self.judged(exec, expected, order));
        Ok((exec, judged))
    }

    /// Issues `c`, call `i`, into the open capture on its lane, behind what it waits for.
    ///
    /// Each call goes in through this GPU's watch by itself, under a step's limit, as it does
    /// outside a capture: a collective may wait here for the other ranks, and one that never comes
    /// back is the watch's to end. An abort that began meanwhile refuses the capture after that
    /// call, even if the library reported success, because its group is lost.
    fn issue(
        &mut self,
        c: &CaptureCall<'_, V>,
        i: usize,
        lanes: &mut Lanes<'_>,
    ) -> Result<(), VendorError> {
        self.watched(
            |e| e,
            |gpu| {
                lanes.before(i, gpu.rt())?;
                match c {
                    CaptureCall::Kernel { id, args, grid } => {
                        gpu.rt()
                            .launch_with_args_on(lanes.stream(i), *id, args.args(), Some(*grid))
                    }
                    CaptureCall::Pick(run) => gpu.blaslt_in_capture(run),
                    CaptureCall::Coll(cl, comm, call) => gpu.collective_in_capture(cl, comm, *call),
                }?;
                lanes.behind(i, gpu.rt())
            },
        )?;
        self.none_began()
    }

    /// The edges between the calls in graph `exec`, once the check passed what the vendor reads
    /// back of it.
    fn judged(
        &mut self,
        exec: GraphHandle,
        expected: &[GraphCall],
        order: &LaneOrder,
    ) -> Result<CallEdges, CaptureRefusal> {
        let rt = &mut self.owned.rt;
        let infos = rt.graph_nodes(exec).map_err(CaptureRefusal::Vendor)?;
        let edges = rt
            .rt_mut()
            .graph_edges(exec)
            .map_err(CaptureRefusal::Vendor)?;
        let said = (0u64..).zip(infos).map(|(j, info)| {
            // Parameters that cannot be read are none, which the check refuses in a launch of ours.
            let params = asks_params(expected, &info)
                .then(|| rt.graph_node_params(exec, j).ok())
                .flatten()
                .map(|(_, bytes)| bytes);
            NodeSaid { info, params }
        });
        let read = read_back(expected, V::READS_EVERY_NODE, said.collect(), edges);
        let judged = crate::capture::check(expected, order, &read);
        self.read_back = Some(read);
        judged.map_err(CaptureRefusal::ReadBack)
    }
}
