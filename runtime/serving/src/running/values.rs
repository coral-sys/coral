//! **The auxiliary inputs of requests, as the serving loop asks for them**: a record of its own
//! computes one, before the batched requests that read it are submitted.
use super::*;
use crate::names::{execution_out, req};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::go::copies_went;
use coral_runtime_session::execution_state::names::ReqName;
use coral_runtime_requests::{AuxiliaryInputKind, InvocationIdWire, ReqIdWire};

verus! {

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> RunningSession<L, R, F, T, K, P> {
    /// A record computes the next value that the pieces `next` read and that no unit holds
    /// (`CheckedExecution::values_for`). The answer is the record's number. `None`: there is no
    /// such value, or no unit is free for it before the pieces in front of it ran.
    pub fn values_for(
        &mut self,
        plan: u32,
        kind: AuxiliaryInputKind,
        units: u32,
        next: &[(ReqIdWire, u32, u32)],
    ) -> (r: Result<Option<InvocationIdWire>, CallErrWire>)
        ensures
            final(self).copies_says(old(self)),
    {
        proof {
            reveal(RunningSession::copies_says);
            reveal(copies_went);
        }
        let Some(s) = self.execution.take() else {
            return Err(CallErrWire::Stopped(FaultWire::Panicked));
        };
        let mut ps: Vec<(ReqName, u32, u32)> = Vec::with_capacity(next.len());
        let mut i: usize = 0;
        while i < next.len()
            decreases next@.len() - i,
        {
            ps.push((req(next[i].0), next[i].1, next[i].2));
            i += 1;
        }
        let (s, r) = s.values_for(plan, kind.0 as usize, units, ps.as_slice());
        self.put_back(s, Ghost(*old(self)));
        match r {
            Ok(Some(k)) => Ok(Some(execution_out(k))),
            Ok(None) => Ok(None),
            Err(e) => Err(err_out(e)),
        }
    }

    /// Every value of kind `kind` that these rows of the prompt read has a unit now
    /// (`CheckedExecution::aux_inputs_ready`). A session that is gone has none.
    pub fn aux_inputs_ready(
        &self,
        q: ReqIdWire,
        from: u32,
        to: u32,
        kind: AuxiliaryInputKind,
    ) -> (b: bool) {
        match self.execution.get() {
            Some(s) => s.aux_inputs_ready(req(q), from, to, kind.0 as usize),
            None => false,
        }
    }

    /// How far a piece of a prompt goes that reads no more than `units` values of kind `kind`
    /// (`CheckedExecution::piece_end`).
    pub fn piece_end(
        &self,
        q: ReqIdWire,
        from: u32,
        to: u32,
        kind: AuxiliaryInputKind,
        units: u32,
    ) -> (end: u32) {
        match self.execution.get() {
            Some(s) => s.piece_end(req(q), from, to, kind.0 as usize, units),
            None => to,
        }
    }
}

} // verus!
