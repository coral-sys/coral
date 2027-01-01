//! **A session of any target and any library**, as a root wraps it.
use crate::names::fault_at_out;
use crate::refused::TargetNotOpened;
use crate::opened::{open, OpenedTarget};
use crate::running::RunningSession;
use crate::start::{start, NotStarted};
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use crate::Guarded;
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{HostKernel, HostKernelIn};
use coral_runtime_plugin::plugin::StepRule;
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, OpenedWith, SessionConfig};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_spec::model::value::{TensorCodec, WordKindData};
use coral_runtime_requests::FaultWire;
use std::sync::Arc;
use vstd::prelude::*;

verus! {

/// **An open session.** One thread owns it.
pub struct ServingSession<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
> {
    held: Guarded<OpenedTarget<L, R, F, T, K>>,
}

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
> ServingSession<L, R, F, T, K> {
    /// The session can go on.
    pub closed spec fn whole(&self) -> bool {
        self.held.whole()
    }

    /// It was opened for `c` (`OpenedTarget::opened_for`), and can go on.
    pub closed spec fn opened_for(&self, c: OpenConfig) -> bool {
        self.whole() && self.held.value().opened_for(c)
    }

    /// `c` is the close of its own devices (`OpenedTarget::closed_by`).
    pub closed spec fn closed_by(&self, c: Closed) -> bool {
        self.held.value().closed_by(c)
    }

    /// `c` is the close of its own devices, whatever was done with them since they were opened
    /// (`OpenedTarget::ended_by`).
    pub closed spec fn ended_by(&self, c: Closed) -> bool {
        self.held.value().ended_by(c)
    }

    /// The target it opened.
    pub closed spec fn target(&self) -> T {
        self.held.value().target()
    }

    /// **Opens `target` for `c`, in one call.**
    pub fn open<I, J: 'static>(c: OpenConfig, target: T, kernel: K) -> (r: Result<
        Self,
        TargetNotOpened,
    >) where
        L::Decodes: DecodeAt<L::Ops, R, I>,
        F: Send + 'static,
        K: HostKernelIn<T::B, L::Ops, L::Codecs, J>,

        ensures
            r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target() == target,
    {
        Self::open_with::<I, J>(c, None, target, kernel)
    }

    /// [`open`](Self::open) for a card whose device says what a load takes of the host's memory at
    /// once: `takes` is compared with what the host has, in place of the load plan's own sum.
    pub fn open_with<I, J: 'static>(c: OpenConfig, takes: Option<u64>, target: T, kernel: K) -> (r:
        Result<Self, TargetNotOpened>) where
        L::Decodes: DecodeAt<L::Ops, R, I>,
        F: Send + 'static,
        K: HostKernelIn<T::B, L::Ops, L::Codecs, J>,

        ensures
            r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target() == target,
    {
        let opened_target = open::<L, R, F, T, K, I, J>(c, takes, target, kernel)?;
        Ok(ServingSession { held: Guarded::new(opened_target) })
    }

    /// **What it was opened with.** `None` after a fault.
    pub fn opened_with(&mut self) -> (w: Option<OpenedWith>)
        ensures
            final(self).opened_with_says(old(self), w),
    {
        proof {
            reveal(ServingSession::opened_with_says);
        }
        let opened_target = self.held.take()?;
        let w = opened_target.opened_with();
        self.held.put(opened_target);
        Some(w)
    }

    /// `OpenedTarget::checkpoint_memory`. Nothing after a fault.
    pub fn checkpoint_memory(&self) -> (r: Vec<Arc<Vec<u8>>>) {
        match self.held.get() {
            Some(opened_target) => opened_target.checkpoint_memory(),
            None => Vec::new(),
        }
    }

    /// Why the session cannot go on. `None`: it can.
    pub fn broken(&self) -> (f: Option<FaultWire>)
        ensures
            self.broken_says(f),
    {
        proof {
            reveal(ServingSession::broken_says);
        }
        if self.held.is_whole() {
            None
        } else {
            Some(FaultWire::Panicked)
        }
    }

    /// **Starts the session** over what was opened, as `c` says, with prefix policy `P`. The result
    /// goes to the serving loop's thread, and serves the model, the plan and the weights that were
    /// opened.
    ///
    /// `row`: the number format of one row of a request's input. `policy`: what the prefix cache
    /// starts from, or `None` when it takes no such sizes. `several`: what the root allows on more
    /// than one GPU. A refusal closes the devices, and says how that ended.
    #[allow(clippy::result_large_err, reason = "a refusal is built once, when the session starts, and ends it")]
    pub fn running<P: PageReusePolicy>(
        self,
        c: SessionConfig,
        row: TensorCodec,
        policy: Option<P::Config>,
        several: MultiGpuLimits,
    ) -> (r: Result<RunningSession<L, R, F, T, K, P>, NotStarted>)
        ensures
            self.running_says(c, row, several, r),
    {
        proof {
            reveal(ServingSession::running_says);
        }
        match self.held.end() {
            Some(t) => start::<L, R, F, T, K, P>(t, c, row, policy, several),
            None => Err(
                NotStarted {
                    why: OpenRefusedWire::Session {
                        why: "an earlier call did not come to its end".to_owned(),
                    },
                    closed: Err(FaultWire::Panicked),
                },
            ),
        }
    }

    /// **Starts the session of a model whose input is token IDs, on one device**:
    /// [`ServingSession::running`] where a row of a request's input is one token ID (`u32`).
    /// `policy`: what the prefix cache starts from; `()` for `coral_runtime_execution::NoReuse`.
    /// What a root may allow on more than one device is set to the least: one submission in flight
    /// at a time, and no step takes its token on the GPU. On one device that limits nothing:
    /// `c.max_submissions_in_flight` says how many are in flight.
    ///
    /// The `ensures` states openly what a caller's own proof can use: the session can go on, it
    /// runs as `c` says, it was opened for what this one was opened for, and every token that it
    /// let out is in the claim. [`RunningSession::claim_for_stream`] needs the session and a stream
    /// together. So a caller who wants it keeps the session and runs the loop itself, since a
    /// `ServedEngine` takes the session to a thread of its own.
    #[allow(clippy::result_large_err, reason = "a refusal is built once, when the session starts, and ends it")]
    pub fn running_on_one<P: PageReusePolicy>(self, c: SessionConfig, policy: P::Config) -> (r:
        Result<RunningSession<L, R, F, T, K, P>, NotStarted>)
        ensures
            self.running_says(
                c,
                TensorCodec::Int(WordKindData::U32),
                MultiGpuLimits { depth: 1, feed: false },
                r,
            ),
            r matches Ok(s) ==> s.whole() && s.runs_as(c) && s.all_claimed() && s.target()
                == self.target(),
            r matches Ok(s) ==> forall|given: OpenConfig| #[trigger]
                self.opened_for(given) ==> s.opened_for(given),
    {
        proof {
            reveal(ServingSession::running_says);
        }
        self.running::<P>(
            c,
            TensorCodec::Int(WordKindData::U32),
            Some(policy),
            MultiGpuLimits { depth: 1, feed: false },
        )
    }

    /// **Closes the devices.** `Ok`: every device was waited for and freed. `Err`: the session had
    /// a fault, or a wait or an end failed; then every device was given up, and its memory is never
    /// freed.
    pub fn close(self) -> (r: Result<Closed, FaultWire>)
        ensures
            self.close_says(r),
    {
        proof {
            reveal(ServingSession::close_says);
        }
        match self.held.end() {
            Some(opened_target) => match opened_target.close() {
                Ok(c) => Ok(c),
                Err(f) => Err(fault_at_out(f)),
            },
            None => Err(FaultWire::Panicked),
        }
    }
}

} // verus!
/// For tests: only in a build with `--cfg coral_fake_driver`, which no served build sets and no
/// Verus run has.
#[cfg(coral_fake_driver)]
impl<
        L: SessionLibrary,
        R: StepRule<L::Ops>,
        F: CheckpointFormat,
        T: ServedTarget,
        K: HostKernel<T::B>,
    > ServingSession<L, R, F, T, K>
{
    /// **Loses the state, as a call that panics does**: every later call must refuse. No root
    /// passes this on.
    pub fn lose_the_state(&mut self) {
        drop(self.held.take());
    }
}
