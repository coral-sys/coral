//! Scheduling interface for the serving loop.
use crate::clients::Clients;
use crate::counts::SchedulerMetrics;
use coral_runtime_requests::{ReqIdWire, StepIdWire};
use std::sync::Arc;
use std::time::Duration;

/// When the serving loop should run the next scheduling iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NextIteration {
    /// At once. Also right when no request is left: the loop itself finds out whether it can sleep.
    Now,
    /// After this time, or as soon as a client asks or the server stops. For an iteration that
    /// found nothing to do though requests are served, such as when all clients have to read first.
    After(Duration),
}

/// Selects batched requests for a session and delivers completed outputs. The session
/// validates each call and can refuse a scheduling decision.
pub trait Scheduler<S> {
    /// Runs one scheduling iteration. `new` contains the root step IDs of newly
    /// submitted requests. The scheduler must retain any root for work it defers.
    /// `gone` identifies previously submitted requests that ended or lost their client.
    ///
    /// An iteration may wait for a batch or a draft pass in flight, and for
    /// nothing else. A client that asks meanwhile gets its answer after the iteration. The
    /// scheduler wakes the clients whose numbers the session gives back. `Err`: why it cannot go
    /// on; the session then stops.
    fn schedule(
        &mut self,
        session: &mut S,
        clients: &Clients,
        new: Vec<StepIdWire>,
        gone: &[ReqIdWire],
    ) -> Result<NextIteration, String>;

    /// Whether a batch is in flight. `true` also if the scheduler does not say. If none is, the
    /// loop tells the clients that were just admitted so after the next iteration and not before
    /// it, since the devices wait for its launch.
    fn may_have_in_flight_work(&self) -> bool {
        true
    }

    /// **Asks which copies between the devices and the host's memory are over**, and returns
    /// whether one is not. Once no request is left, the loop calls this until it returns `false`
    /// before it sleeps, since a copy may stay open until somebody asks for its end. No new copy
    /// starts here.
    fn has_unfinished_copies(&mut self, _session: &mut S) -> bool {
        false
    }

    /// The requests that the scheduler began to work on since the last call; asked after each
    /// iteration. The loop checks each of them in every iteration for a client that left, and
    /// usually only some of those that still wait. `None`: the scheduler does not say, and the loop
    /// checks every request in every iteration.
    fn begun(&mut self) -> Option<Vec<ReqIdWire>> {
        None
    }

    /// How many requests the scheduler has, waiting ones included. **Between two iterations every
    /// request that goes on must be counted**: nobody would run one that the scheduler no longer
    /// has, and its client would wait forever, so the loop ends it. A request that is over may be
    /// counted for some iterations more; a lost one is then found only once those are gone. `None`:
    /// the scheduler does not say.
    fn has(&self) -> Option<usize> {
        None
    }

    /// Whether the scheduler has request `q`. Asked only when [`Scheduler::has`] gives too few.
    fn has_one(&self, _q: ReqIdWire) -> bool {
        true
    }

    /// The scheduler's counters, for the server to report. `None`: it has none.
    fn counts(&self) -> Option<Arc<SchedulerMetrics>> {
        None
    }
}

/// Lets whoever starts a server choose its scheduler when it starts.
impl<S> Scheduler<S> for Box<dyn Scheduler<S> + Send> {
    fn schedule(
        &mut self,
        session: &mut S,
        clients: &Clients,
        new: Vec<StepIdWire>,
        gone: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        (**self).schedule(session, clients, new, gone)
    }

    fn may_have_in_flight_work(&self) -> bool {
        (**self).may_have_in_flight_work()
    }

    fn has_unfinished_copies(&mut self, session: &mut S) -> bool {
        (**self).has_unfinished_copies(session)
    }

    fn begun(&mut self) -> Option<Vec<ReqIdWire>> {
        (**self).begun()
    }

    fn has(&self) -> Option<usize> {
        (**self).has()
    }

    fn has_one(&self, q: ReqIdWire) -> bool {
        (**self).has_one(q)
    }

    fn counts(&self) -> Option<Arc<SchedulerMetrics>> {
        (**self).counts()
    }
}
