//! The calls of a running session on the engine alone. Each is one turn
//! (`steps::engine::engine_only`), whose join is `ExecutionState::lemma_engine_transition`.
#[cfg(verus_keep_ghost)]
use super::{
    copies_filled::call_fills_match,
    copies_held::{holds_preserved_until_seen, offload_in_flight},
    proved::{first::lemma_engine_all, learned_kept::lemma_learned_same},
};
use super::names::*;
#[cfg(verus_keep_ghost)]
use super::clauses::learned_right;
#[cfg(verus_keep_ghost)]
use super::steps::{engine::engine_only, quiet::lemma_small_holds, run::SessionTransition};
use super::*;
use coral_runtime_execution::session::control::{CallErr, CallRefusal};

verus! {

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
    /// **After a call of the engine or its policy the session holds.**
    pub(super) proof fn lemma_engine_transition(&self, old: Self)
        requires
            old.holds(),
            self.only_engine_or_read(&old),
            self.handle.inv() && self.policy.inv(self.handle.name()),
            call_fills_match(old.copied(), old.copying, old.policy, self.policy),
            holds_preserved_until_seen(
                old.copied(),
                (old.handle.pages(), offload_in_flight(old.policy.host_cache)),
                (self.handle.pages(), offload_in_flight(self.policy.host_cache)),
                old.reads.collected(),
            ),
            // No step learned a token, or each that did was read.
            self.handle.steps().same_run(old.handle.steps()) || forall|w: Served| #[trigger]
                old.is_run(w) ==> learned_right(self.handle.steps(), w, old.links()),
        ensures
            self.holds() && self.grew(&old),
    {
        let w = old.lemma_a_run();
        if self.handle.steps().same_run(old.handle.steps()) {
            lemma_learned_same(old, self.handle.steps(), w);
        }
        let t = SessionTransition { old, new: *self, w, w2: w };
        assert(engine_only(t)) by {
            reveal(engine_only);
        }
        lemma_engine_all::<P, L, R, F, B, K, W>(t);
        lemma_small_holds::<P, L, R, F, B, K, W>(t);
    }

    /// Lets a step go.
    pub(super) fn drop_step(&mut self, n: StepName) -> (r: Result<(), CallErr>)
        requires
            old(self).holds(),
        ensures
            final(self).drop_step_right(&*old(self), n, r),
    {
        let ghost old = *self;
        proof {
            old.lemma_unchanged_session();
            old.lemma_engine_inv();
        }
        let t = self.step_token(n)?;
        let r = self.handle.drop_step(t);
        proof {
            old.lemma_step_of(n, t);
            self.lemma_step_of(n, t);
            self.lemma_engine_transition(old);
        }
        match r {
            Ok(_) => Ok(()),
            // A live step is refused only while the policy holds it.
            Err(_) => Err(CallErr::Refused(CallRefusal::StepClaimed)),
        }
    }
}

} // verus!
