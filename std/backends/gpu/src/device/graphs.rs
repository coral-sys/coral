//! **The captured graphs of a device**: the replay of one and its end. `device/capturing.rs` makes
//! them.
#[cfg(coral_graph_probe)]
use super::probe;
use super::{own_refusal, Gpu, GraphHandle, LaunchFailed, Ticket, VendorDriver, VendorError};

impl<V: VendorDriver> Gpu<V> {
    /// The number of graph `g`, or `REFUSED_GRAPH` for a graph that another handle captured and for
    /// one already destroyed.
    fn own_graph(&self, g: GraphHandle) -> Result<u64, VendorError> {
        let number = self.graphs.get(&g).copied();
        number.ok_or(own_refusal(crate::backend::REFUSED_GRAPH))
    }

    /// **Destroys captured graph `exec`.** Both streams are waited for first, as [`Gpu::drain`]
    /// waits, so no launch of it can still run, and the destroy itself waits for nothing; a failed
    /// wait destroys nothing. The runtime then frees the executable
    /// (`DriverRuntime::destroy_graph`), which is never launched again. Only then is the
    /// device's life told, so that the communicators it captured a collective on may end. A
    /// failed free leaves the graph counted (the runtime frees it at its teardown), so `end_comm`
    /// keeps refusing: on an MI210 a communicator's end hangs while a graph that captured it is
    /// alive. Refused, before any vendor call, for a graph that another handle captured and for one
    /// already destroyed.
    pub fn destroy_graph(&mut self, exec: GraphHandle) -> Result<(), VendorError> {
        let number = self.own_graph(exec)?;
        self.destroy_idle(exec)?;
        self.graphs.remove(&exec);
        self.life.graph_unmade(number);
        Ok(())
    }

    /// **Launches captured graph `exec` on stream 0**, with a ticket after it exactly when
    /// `record`. Refused, before any vendor call, for a graph that another handle captured and for
    /// one already destroyed. A failure of the launch or of the record after it is reported
    /// `in_flight`.
    pub fn replay(
        &mut self,
        exec: GraphHandle,
        record: bool,
    ) -> Result<Option<Ticket>, LaunchFailed> {
        let refused = |err| LaunchFailed {
            err,
            in_flight: false,
        };
        self.none_began().map_err(refused)?;
        self.own_graph(exec).map_err(refused)?;
        #[cfg(coral_graph_probe)]
        self.probe.op(probe::ProbeOp::Replay(exec));
        // A graph is many nodes that the runtime hands over one after another, and no vendor text
        // says that a failed launch handed over none. So any error of the launch itself may leave
        // some in flight.
        let lost = |err| LaunchFailed {
            err,
            in_flight: true,
        };
        self.watched(refused, |gpu| {
            gpu.rt().graph_launch(exec).map_err(lost)?;
            gpu.record_if(record, 0).map_err(lost)
        })
    }

    /// Frees executable `exec` once both streams are idle.
    fn destroy_idle(&mut self, exec: GraphHandle) -> Result<(), VendorError> {
        let (mut idle, watch) = self.idle_watched()?;
        watch.under_drain_limit(|| idle.destroy_graph(exec))
    }
}
