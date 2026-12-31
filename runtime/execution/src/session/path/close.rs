//! **The end of a path** ([`PathParts::close`]): the runner's teardown over the path's own handles,
//! graphs and tokens, on any number of GPUs. What teardown requires is in the path's groups, which
//! hold after an error too: each live graph of a handle is on the path's list once, and each
//! communicator's token belongs to its handle (`groups::lemma_may_close`). So a close asks for
//! `inv`, and that every record is collected or lost (`collected_or_lost`), since work that an
//! abort interrupts gives no evidence.
//!
//! Every handle is asked to abort before any of them is waited for, after a clean run too. That a
//! wait ends is the backend's contract (`Backend::drain`); nothing here states it.
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::lemma_may_close;
#[cfg(verus_keep_ghost)]
use crate::session::path::view::PathView;
use crate::session::path::PathParts;
use coral_runtime_runner::runner::sides::teardown::teardown;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, FaultAt, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::close;
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::StepRule;
use vstd::prelude::*;

verus! {

/// **Every submitted record is collected or lost**, which a close requires. A live path has no
/// submission in flight and no outbox left to read; a path that is over gives no more evidence
/// (`PathParts::mark_lost`). This does not say that no abort has begun: after a wait that did not
/// end, a watchdog beside the session may have started them, and from then on no wait gives
/// evidence.
// verus-lint: allow(no-new-open-spec): one implication, which each caller of the close shows
pub open spec fn collected_or_lost<B: Backend, K: HostKernel<B>>(p: PathView<B, K>) -> bool {
    p.sides.live() ==> p.in_flight.len() == 0 && p.landed.len() == 0
}

/// A live path with nothing in flight may be closed.
proof fn lemma_nothing_unread<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(p: PathParts<'a, L, R, F, B, K>)
    requires
        p.inv(),
        p.view().sides.live() && p.view().in_flight.len() == 0 && p.view().landed.len() == 0,
    ensures
        call_requires(PathParts::<'a, L, R, F, B, K>::close, (p,)),
{
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// A close hands over the view's sides, graphs and communicators.
    proof fn lemma_view_closed(&self)
        ensures
            self@.sides == self.sides && self@.graphs == self.graphs && self@.comms == self.comms@,
    {
        reveal(PathParts::view);
    }

    /// **Ends the path**, after an error too: every abort begins, every handle is waited for, then
    /// every graph on every GPU is destroyed, then every communicator. `Ok`: every device of the
    /// path is at rest, so nothing uses the memory that is freed with the handles. `Err`: the first
    /// fault, a failed wait included; every handle was given up, and nothing that a call may still
    /// touch is freed. The path's slots and tickets are dropped only when this returns. The path as
    /// it was when the close began is returned for the proofs in both cases.
    pub fn close(self) -> (r: (Result<Closed, FaultAt>, Ghost<Self>))
        requires
            self.inv(),
            collected_or_lost(self.view()),
        ensures
            r.1@ == self,
            r.0 matches Ok(c) ==> c.views().len() == self.view().sides.devices().len() && forall|
                d: int,
            |
                0 <= d < self.view().sides.devices().len() ==> close::at_rest(
                    self.view().sides.devices()[d].view(),
                    #[trigger] c.views()[d],
                ),
    {
        let ghost g = self;
        proof {
            self.lemma_view_closed();
            lemma_may_close(self@, self.startup.served().d());
        }
        let graphs = self.graphs;
        let ended = teardown(self.sides, graphs, self.comms);
        (ended, Ghost(g))
    }
}

} // verus!
