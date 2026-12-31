//! **A later run of a request's text, as the session's owner asks for it**: a request is preempted
//! ([`CheckedExecution::preempt`]), and how many rows of its later run its client has already
//! ([`CheckedExecution::delivered_token_count`]).
use super::*;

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
    /// How many rows were delivered before that run to the client of the run that `root` names. 0:
    /// it is a first run. `None`: it is no live root.
    pub(super) fn delivered_token_count(&self, root: StepName) -> (n: Option<u64>)
        requires
            self.holds(),
        ensures
            self.delivered_token_count_ensures(root, n),
    {
        proof {
            self.lemma_engine_inv();
        }
        let t = self.token_of(root)?;
        proof {
            self.lemma_step_of(root, t);
        }
        // Only a root has the tokens of an input.
        let _ = self.handle.input_token_ids(&t)?;
        let w = self.handle.step_input_bytes();
        let Some(delivered) = self.handle.delivered_tokens(&t) else {
            return Some(0);
        };
        if w == 0 || delivered.len() % w != 0 {
            return None;
        }
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(delivered@.len() as int, w as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(
                w as int,
                delivered@.len() as int / w as int,
            );
        }
        Some((delivered.len() / w) as u64)
    }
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
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// `ExecutionState::delivered_token_count`.
    pub fn delivered_token_count(&self, root: StepName) -> (n: Option<u64>)
        ensures
            self.execution_state().delivered_token_count_ensures(root, n),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.delivered_token_count(root)
    }

    /// **Request `q` is preempted** (`ExecutionState::preempt`). `root`: that of the run that it
    /// has now, from which the later one takes its text, its seed and what it brought.
    pub fn preempt(self, q: ReqName, root: StepName) -> (o: (Self, Option<StepName>))
        ensures
            o.0.gate() == self.gate(),
            o.0.execution_state().preempt_right(&self.execution_state(), q, o.1),
            o.0.execution_state().grew(&self.execution_state())
                && o.0.execution_state().same_clients(&self.execution_state()),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let r = state.preempt(q, root);
        proof {
            reveal(ExecutionState::preempt_right);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }
}

} // verus!
