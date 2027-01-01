//! **One clause of `ExecutionState::state_holds` at a time.** A proof that reads one or two clauses
//! calls the lemma of each here instead of revealing the whole invariant, so its query holds only
//! the clauses it reads. Each lemma reveals `state_holds` once, inside itself, and ensures one
//! clause as `state_holds` writes it (two for the pairs that readers most often read together).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
use vstd::prelude::*;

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
    // ------------------------------------------------------------ 1. The path and startup
    /// The path's state fits the deployment (`path_state`).
    pub(in crate::execution_state) proof fn lemma_path_state(&self)
        requires
            self.state_holds(),
        ensures
            path_state(self.path.view(), self.path.startup().served().d()),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The path keeps its own invariant.
    pub(in crate::execution_state) proof fn lemma_path_inv(&self)
        requires
            self.state_holds(),
        ensures
            self.path.inv(),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The block tables were sent for lists whose numbers the request slots' issuer gave
    /// (`tables_vouched`).
    pub(in crate::execution_state) proof fn lemma_tables_vouched(&self)
        requires
            self.state_holds(),
        ensures
            tables_vouched(self.path.table(), self.handle.issuer()),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The plan verifier accepted the deployment (`verified`).
    pub(in crate::execution_state) proof fn lemma_verified(&self)
        requires
            self.state_holds(),
        ensures
            verified(self.path.startup().served().d(), self.path.startup().served().pe()),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The deployment is what its raw data denotes.
    pub(in crate::execution_state) proof fn lemma_raw_is_deployment(&self)
        requires
            self.state_holds(),
        ensures
            self.path.startup().served().raw().den() == self.path.startup().served().d(),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The plan verifier's facts about the readouts (`readout_facts`).
    pub(in crate::execution_state) proof fn lemma_readout_facts(&self)
        requires
            self.state_holds(),
        ensures
            readout_facts(self.path.startup().served().raw()),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The facts of the copies that startup checked (`copies_ok`).
    pub(in crate::execution_state) proof fn lemma_copies_ok(&self)
        requires
            self.state_holds(),
        ensures
            copies_ok(self.path.startup().served().raw()),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The step rule's links fit the deployment's graph (`leaf_ground`).
    pub(in crate::execution_state) proof fn lemma_leaf_ground(&self)
        requires
            self.state_holds(),
        ensures
            leaf_ground(self.path.startup().served().d(), self.links()),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ 2. The readouts
    /// The readouts' own invariant (`readouts_holds`).
    pub(in crate::execution_state) proof fn lemma_readouts_holds(&self)
        requires
            self.state_holds(),
        ensures
            readouts_holds(self.reads),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The readouts and the path count the same records (`numbers_right`).
    pub(in crate::execution_state) proof fn lemma_numbers_right(&self)
        requires
            self.state_holds(),
        ensures
            numbers_right(self.reads, self.path.view(), self.fault is Some),
    {
        reveal(ExecutionState::state_holds);
    }

    /// Each output owed is of the batched request that gives it (`owed_right`).
    pub(in crate::execution_state) proof fn lemma_owed_right(&self)
        requires
            self.state_holds(),
        ensures
            owed_right(
                self.reads,
                self.kinds@,
                self.path.view().lists.2,
                self.path.view().opened.0.spec_plans(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The name of an output stands for the output at its place (`places_named`).
    pub(in crate::execution_state) proof fn lemma_places_named(&self)
        requires
            self.state_holds(),
        ensures
            places_named(self.reads),
    {
        reveal(ExecutionState::state_holds);
    }

    /// A note is of a step that ran (`notes_ran`).
    pub(in crate::execution_state) proof fn lemma_notes_ran(&self)
        requires
            self.state_holds(),
        ensures
            notes_ran(self.reads, self.ran()),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ 3. The engine and the queue
    /// The session's names carry the number that its engine was opened with.
    pub(in crate::execution_state) proof fn lemma_session_number(&self)
        requires
            self.state_holds(),
        ensures
            self.session_num == self.handle.name().number,
    {
        reveal(ExecutionState::state_holds);
    }

    /// The engine is verified startup's, with never fewer steps than ran (`engine_right`).
    pub(in crate::execution_state) proof fn lemma_engine_right(&self)
        requires
            self.state_holds(),
        ensures
            engine_right(
                self.handle,
                self.policy,
                self.path.startup().step_rule(),
                self.path.startup().opened_from().row_shape,
                self.ran(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The engine's pages count no record as over that was not collected (`watermark_right`).
    pub(in crate::execution_state) proof fn lemma_watermark_right(&self)
        requires
            self.state_holds(),
        ensures
            watermark_right(self.handle, self.reads.collected(), self.fault is Some),
    {
        reveal(ExecutionState::state_holds);
    }

    /// While nothing stopped the session, every step that was linked is in a record (`caught_up`).
    pub(in crate::execution_state) proof fn lemma_caught_up(&self)
        requires
            self.state_holds(),
        ensures
            self.fault is None ==> caught_up(self.handle, self.ran(), self.path.view().next),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The clients' queue is this session's (`queue_right`).
    pub(in crate::execution_state) proof fn lemma_queue_right(&self)
        requires
            self.state_holds(),
        ensures
            queue_right(
                self.intake,
                self.delivery.emitter(),
                self.handle,
                self.path.startup().spec_rule_index(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The engine's pages are the caches' own (`stores_right`).
    pub(in crate::execution_state) proof fn lemma_stores_right(&self)
        requires
            self.state_holds(),
        ensures
            stores_right(
                self.handle,
                self.path.view().stores,
                self.path.view().opened.0.spec_plans(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ 4. The places in the queues
    /// Each live request holds a place in its client's queue for each output that it waits for
    /// (`places_right`).
    pub(in crate::execution_state) proof fn lemma_places_right(&self)
        requires
            self.state_holds(),
        ensures
            places_right(self.delivery.emitter(), self.reads.waits(), self.fault is Some),
    {
        reveal(ExecutionState::state_holds);
    }

    /// How the requests that are over and still wait for an output ended (`ends_right`).
    pub(in crate::execution_state) proof fn lemma_ends_right(&self)
        requires
            self.state_holds(),
        ensures
            ends_right(self.ends@, self.delivery.emitter(), self.reads.waits()),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ 5. Delivery without a run
    /// Every registered request was admitted, or is a noted later run of one that was
    /// (`requests_admitted`).
    pub(in crate::execution_state) proof fn lemma_requests_admitted(&self)
        requires
            self.state_holds(),
        ensures
            requests_admitted(self.delivery.emitter(), self.handle, self.later()),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The numbers of the outputs delivered last (`gave_right`).
    pub(in crate::execution_state) proof fn lemma_gave_right(&self)
        requires
            self.state_holds(),
        ensures
            gave_right(self.gave@, self.reads, self.handle),
    {
        reveal(ExecutionState::state_holds);
    }

    /// Which step gave each request its first output (`begun_right`).
    pub(in crate::execution_state) proof fn lemma_begun_right(&self)
        requires
            self.state_holds(),
        ensures
            begun_right(self.begun@, self.table@, self.delivery.emitter(), self.fault is Some),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The later runs of each preempted request (`preempt::runs_right`).
    pub(in crate::execution_state) proof fn lemma_runs_right(&self)
        requires
            self.state_holds(),
        ensures
            preempt::runs_right(
                self.runs,
                self.handle.outputs().client_by_later_run(),
                preempt::may_resume(self.links()),
                self.delivery.emitter().submitted(),
                self.delivery.emitter().next_id(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// What was delivered matches the engine's outputs (`preempt::delivered_matches_outputs`).
    pub(in crate::execution_state) proof fn lemma_delivered_matches_outputs(&self)
        requires
            self.state_holds(),
        ensures
            preempt::delivered_matches_outputs(
                self.later(),
                self.handle.steps().requests(),
                self.path.startup().served().pe().codecs,
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// What each later run was noted with begins what its client had since (`kept_noted`).
    pub(in crate::execution_state) proof fn lemma_kept_noted(&self)
        requires
            self.state_holds(),
        ensures
            kept_noted(self.later(), self.delivery.history()),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ 7. The records
    /// Every listed record is tied to the bytes it was given (`written_right`).
    pub(in crate::execution_state) proof fn lemma_written_right(&self)
        requires
            self.state_holds(),
        ensures
            written_right(self.written()),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The feed table of every record that has one was checked (`feed_tables_checked`).
    pub(in crate::execution_state) proof fn lemma_feed_tables_checked(&self)
        requires
            self.state_holds(),
        ensures
            feed_tables_checked(self.written(), self.handle.steps().schema()),
    {
        reveal(ExecutionState::state_holds);
    }

    /// What each opened plan is, of the raw deployment (`plans_right`).
    pub(in crate::execution_state) proof fn lemma_plans_right(&self)
        requires
            self.state_holds(),
        ensures
            plans_right(self.path.view().opened.1.raw, self.path.view().opened.0.spec_plans()),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ 8. and 11. Buffers and outputs
    /// The buffer parts' table is right, and each use that it lists is a record's
    /// (`request_buffers_right`).
    pub(in crate::execution_state) proof fn lemma_request_buffers_right(&self)
        requires
            self.state_holds(),
        ensures
            request_buffers_right(
                self.request_buffers,
                self.kinds@,
                self.handle.steps().requests(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// Whose output each entry of the GPU's kept outputs holds (`kept_right`).
    pub(in crate::execution_state) proof fn lemma_kept_right(&self)
        requires
            self.state_holds(),
        ensures
            kept_right(
                self.last_picks,
                self.kinds@,
                self.path.view().lists.2,
                self.path.view().opened.0.spec_plans(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ 12. The library's own stores
    /// The library's own stores have every record (`own_right`).
    pub(in crate::execution_state) proof fn lemma_own_right(&self)
        requires
            self.state_holds(),
        ensures
            own_right(
                self.own,
                self.path.view().next as nat,
                self.reads.collected() as nat,
                self.fault is Some,
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// Every listed record did in the library's own stores what its batch asks of them
    /// (`own_stores_match_records`).
    pub(in crate::execution_state) proof fn lemma_own_stores_match_records(&self)
        requires
            self.state_holds(),
        ensures
            own_stores_match_records(
                self.own,
                self.kinds@,
                self.path.view().lists.2,
                telling(self.handle.steps()),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The library's own stores are those of its list, opened for these plans (`own_opened`).
    pub(in crate::execution_state) proof fn lemma_own_opened(&self)
        requires
            self.state_holds(),
        ensures
            own_opened::<L::Kinds, K::Unit>(
                self.path.view().opened.1.raw,
                self.path.view().opened.1.keys.parts,
                self.own.drivers().units(),
                self.own.plans(),
                self.path.view().opened.0.spec_plans(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The store of the recurrent states has what it last saw (`own_followed`).
    pub(in crate::execution_state) proof fn lemma_own_followed(&self)
        requires
            self.state_holds(),
        ensures
            own_followed(
                self.own,
                self.recurrent_states,
                self.handle.states_name(),
                self.handle.steps().step_graph().steps.len(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ 13. The records that copy
    /// Each thing that a record copies is the request's (`copies_right`).
    pub(in crate::execution_state) proof fn lemma_copies_right(&self)
        requires
            self.state_holds(),
        ensures
            copies_right(self.copied()),
    {
        reveal(ExecutionState::state_holds);
    }

    /// What the session read of the copying plans matches them (`copying_right`).
    pub(in crate::execution_state) proof fn lemma_copying_right(&self)
        requires
            self.state_holds(),
        ensures
            self.copying_right(),
    {
        reveal(ExecutionState::state_holds);
    }

    /// What filled each place in the host's memory (`host_places_filled`).
    pub(in crate::execution_state) proof fn lemma_host_places_filled(&self)
        requires
            self.state_holds(),
        ensures
            host_places_filled(self.copied(), self.copying, self.policy.host_cache),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The pages of each copy not yet collected are held for it (`holds_now`).
    pub(in crate::execution_state) proof fn lemma_holds_now(&self)
        requires
            self.state_holds(),
        ensures
            holds_now(*self),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ 14. to 16. Passes and values
    /// What is kept for `proposals` is of passes alone (`passes_right`).
    pub(in crate::execution_state) proof fn lemma_passes_right(&self)
        requires
            self.state_holds(),
        ensures
            passes_right(
                self.passes@,
                self.path.view().lists.2,
                self.path.startup().served().raw(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// The units of the store of kept values are what the records left there (`values_right`).
    pub(in crate::execution_state) proof fn lemma_values_right(&self)
        requires
            self.state_holds(),
        ensures
            values_right(self.handle.steps(), self.kinds@, self.fault is Some),
    {
        reveal(ExecutionState::state_holds);
    }

    /// Each cached position that counts as a pass's was made by a pass on the list
    /// (`pass_positions_by_passes`).
    pub(in crate::execution_state) proof fn lemma_pass_positions_by_passes(&self)
        requires
            self.state_holds(),
        ensures
            pass_positions_by_passes(self.handle, self.kinds@),
    {
        reveal(ExecutionState::state_holds);
    }

    // ------------------------------------------------------------ The pairs read together
    /// `lemma_path_state` and `lemma_numbers_right` in one call.
    pub(in crate::execution_state) proof fn lemma_path_state_and_numbers(&self)
        requires
            self.state_holds(),
        ensures
            path_state(self.path.view(), self.path.startup().served().d()),
            numbers_right(self.reads, self.path.view(), self.fault is Some),
    {
        reveal(ExecutionState::state_holds);
    }

    /// `lemma_engine_right` and `lemma_leaf_ground` in one call.
    pub(in crate::execution_state) proof fn lemma_engine_and_leaf_ground(&self)
        requires
            self.state_holds(),
        ensures
            engine_right(
                self.handle,
                self.policy,
                self.path.startup().step_rule(),
                self.path.startup().opened_from().row_shape,
                self.ran(),
            ),
            leaf_ground(self.path.startup().served().d(), self.links()),
    {
        reveal(ExecutionState::state_holds);
    }
}

} // verus!
