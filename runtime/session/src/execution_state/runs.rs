//! **What several calls of a running session share**: one run of it, its engine's invariant, how it
//! stops, and the token of the step that a name stands for.
#[cfg(verus_keep_ghost)]
use super::clauses::*;
use super::names::StepName;
use super::own_stop::OwnStop;
#[cfg(verus_keep_ghost)]
use super::steps::quiet::engine_and_pages_same;
use super::*;
use coral_runtime_execution::session::control::{StepSlot, StepHandle};
use coral_runtime_execution::session::path::{host_cache_slot_table::HostCacheSlotRefusal, PathFault};
use coral_runtime_runner::runner::record::InvocationRefused;
use coral_runtime_plugin::plugin::backend::FaultAt;

verus! {

/// The device fault that the path ended on, and its device. `None`: no call to a device failed.
/// Every case is written out, so a new one that carries a fault is not taken for a check of the
/// server's own.
pub(super) closed spec fn fault_in(e: PathFault) -> Option<FaultAt> {
    match e {
        PathFault::Observe { device, fault } => Some(FaultAt { device, fault }),
        PathFault::Submit { record: _, refused } => match refused {
            InvocationRefused::Faulted(at) => Some(at),
            InvocationRefused::NothingQueued(Some(at)) => Some(at),
            InvocationRefused::NothingQueued(None)
            | InvocationRefused::OutOfSlots
            | InvocationRefused::WrongSlot(_)
            | InvocationRefused::SlotLength(_) => None,
        },
        PathFault::Ended
        | PathFault::OutOfTurn
        | PathFault::Frame(_)
        | PathFault::WorkListRefused
        | PathFault::Numbers => None,
        PathFault::LooseCollective { .. }
        | PathFault::ReadLength { .. }
        | PathFault::HostCacheSlot { .. } => None,
    }
}

/// **Why a session stops whose path ended on `e`**: the device's fault, unchanged, if there is one,
/// and otherwise the check of the server's own that failed.
pub(super) fn stopped_by(e: PathFault) -> (why: SessionFault)
    ensures
        match fault_in(e) {
            Some(at) => why == SessionFault::Device(at),
            None => why is Own,
        },
{
    let own = match e {
        PathFault::Observe { device, fault } => return SessionFault::Device(
            FaultAt { device, fault },
        ),
        PathFault::Submit { record: _, refused } => match refused {
            InvocationRefused::Faulted(at) => return SessionFault::Device(at),
            InvocationRefused::NothingQueued(Some(at)) => return SessionFault::Device(at),
            InvocationRefused::NothingQueued(None) => OwnStop::NothingSent,
            InvocationRefused::OutOfSlots => OwnStop::OutOfSlots,
            InvocationRefused::WrongSlot(_) => OwnStop::WrongSlot,
            InvocationRefused::SlotLength(_) => OwnStop::SlotLength,
        },
        PathFault::Ended => OwnStop::PathEnded,
        PathFault::OutOfTurn => OwnStop::OutOfTurn,
        PathFault::Frame(_) => OwnStop::Frame,
        PathFault::WorkListRefused => OwnStop::Works,
        // The path also knows the plan. The text of an `OwnStop` is fixed, so it does not name it.
        PathFault::LooseCollective { .. } => OwnStop::UncapturedCollectiveOverlap,
        // The path also knows which slot of the list it is. The fixed text says only why.
        PathFault::HostCacheSlot { why, .. } => match why {
            HostCacheSlotRefusal::Count => OwnStop::HostCacheSlotCount,
            HostCacheSlotRefusal::Buffer => OwnStop::HostCacheSlotBuffer,
            HostCacheSlotRefusal::Slot => OwnStop::HostCacheSlot,
            HostCacheSlotRefusal::DirectionMismatch => OwnStop::HostCacheSlotDirection,
            HostCacheSlotRefusal::Busy => OwnStop::HostCacheSlotBusy,
            HostCacheSlotRefusal::From => OwnStop::HostCacheSlotSource,
            HostCacheSlotRefusal::TableLost => OwnStop::HostCacheSlotLost,
        },
        PathFault::Numbers => OwnStop::RecordNumbers,
        // The path also knows the device and the length. The fixed text names neither.
        PathFault::ReadLength { .. } => OwnStop::ReadLength,
    };
    own.why()
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// **A run of the session**, for proofs that speak of one run.
    pub(super) proof fn lemma_a_run(&self) -> (w: Served)
        requires
            self.holds(),
        ensures
            self.is_run(w) && self.run_holds(w) && self.state_holds(),
    {
        choose|w: Served| #[trigger] self.is_run(w)
    }

    /// The engine's invariant and its policy's; the engine has the session's number, and knows
    /// whether it stopped.
    pub(super) proof fn lemma_engine_inv(&self)
        requires
            self.holds(),
        ensures
            self.handle.inv() && self.policy.inv(self.handle.name()),
            self.session_num == self.handle.name().number,
            self.handle.broken() == !self.running(),
    {
        self.lemma_session_number();
        self.lemma_engine_right();
        self.lemma_watermark_right();
        reveal(engine_right);
        reveal(watermark_right);
    }

    /// What `step` says of a name is what the engine says of any token with that slot and
    /// generation.
    pub(super) proof fn lemma_step_of(&self, n: StepName, t: StepHandle)
        requires
            t.place() == (n.slot as nat, n.generation),
        ensures
            n.session == self.session_num ==> self.step(n) == self.handle.steps().fact(t),
            self.step_claimed(n) == self.handle.steps().is_claimed(t),
    {
        self.handle.steps().lemma_same_place(
            t,
            choose|u: StepHandle| #[trigger] u.place() == (n.slot as nat, n.generation),
        );
    }

    /// The session stops for good, and the engine knows it. An earlier reason stays.
    pub(super) fn stop(&mut self, why: SessionFault)
        ensures
            old(self).fault is Some ==> *final(self) == *old(self),
            old(self).fault is None ==> *final(self) == (ExecutionState {
                fault: Some(why),
                handle: final(self).handle,
                ..*old(self)
            }) && engine_and_pages_same(old(self).handle, final(self).handle)
                && final(self).handle.broken() && (old(self).handle.inv()
                ==> final(self).handle.inv()),
    {
        let first = self.fault.is_none();
        if first {
            self.fault = Some(why);
            self.handle.note_broken();
        }
    }

    /// The token of the live step that `n` names. `None`: there is no such step, or the name is
    /// another session's. A session that stopped still has its steps.
    pub(super) fn token_of(&self, n: StepName) -> (t: Option<StepHandle>)
        requires
            self.holds(),
        ensures
            match t {
                Some(t) => n.session == self.session_num && t.place() == (
                    n.slot as nat,
                    n.generation,
                ) && self.handle.holds_step(t),
                None => self.step(n) is None,
            },
    {
        proof {
            self.lemma_engine_inv();
        }
        self.handle.step_at(n.session, StepSlot(n.slot), n.generation).ok()
    }

    /// The name of a step of this session.
    pub(super) fn step_name(&self, t: &StepHandle) -> (n: StepName)
        ensures
            self.step_name_right(*t, n),
    {
        let (slot, generation) = t.parts();
        StepName { session: self.session_num, slot: slot.0, generation }
    }
}

} // verus!
