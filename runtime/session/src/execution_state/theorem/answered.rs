//! **What every client was given is its answer** (`CheckedExecution::answers`), for the session
//! that a caller has, on no condition but the two that the claim names. The caller brings nothing:
//! no stream, no configuration and no earlier call. So it holds of a session that plain code
//! drives, after any call.
//!
//! The release claim holds of what the session did, and it includes all that its gate gave each
//! client (`claim_right`). Verified startup found that the graph fits the rule
//! (`lemma_graph_opened`). From the two the core derives one client's answer, by every measure of
//! an acceptable result (`theorem_client_answered`). It speaks of the reference and the weights
//! that the session's own trace names. That these are those of a caller's files is said separately,
//! by whoever opened the session for them.
use super::super::checked_execution::CheckedExecution;
use super::super::released::*;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::session_gate::{claim_right, note_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::lemma_graph_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::lemma_prefix_may_have_been_read;
use coral_runtime_plugin::plugin::serving::gate::{Gate, ReleasedToClient};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::rule_served;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::stream::names_of;
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::response::any::{theorem_client_answered, theorem_clients_answered};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::{all_answered_by_any, answered_by_any};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::graph_fits;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ItemV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;

verus! {

/// Each client that was given anything has its answer, by every measure that fits, and all of them
/// have theirs on one common valuation. This follows from what the session claims and what its
/// startup found.
proof fn lemma_given_answered<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(g: Gate, s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        claim_right(&g, s),
        startup_facts(s, checkpoint_of(s)),
    ensures
        ({
            let t = s.trace(Gate::opened(&g).pins);
            &&& all_answered_by_any(t)
            &&& forall|q: ReqId| #[trigger]
                Gate::given(&g, q).len() > 0 ==> answered_by_any(
                    t,
                    q,
                    Gate::given(&g, q),
                )
            // The same of any prefix of what a client was given.
            &&& forall|q: ReqId, items: Seq<ItemV>|
                items.len() > 0 && #[trigger] items.is_prefix_of(Gate::given(&g, q))
                    ==> answered_by_any(t, q, items)
        }),
{
    let (pins, v, rule) = (
        Gate::opened(&g).pins,
        s.path.startup().served(),
        s.path.startup().step_rule(),
    );
    let t = s.trace(pins);
    s.lemma_trace_from(pins);
    reveal(claim_right);
    assert forall|k: int| #[trigger] t.opened.rules.contains_key(k) implies graph_fits(
        t.opened.d,
        t.opened.rules[k].links,
    ) by {
        reveal(startup_facts);
        reveal(trace_from);
        reveal(rule_served);
        lemma_graph_opened::<L::Ops, R>(v.d(), v.pe(), rule);
    }
    theorem_clients_answered(t);
    assert forall|q: ReqId| #[trigger] Gate::given(&g, q).len() > 0 implies answered_by_any(
        t,
        q,
        Gate::given(&g, q),
    ) by {
        theorem_client_answered(t, q, Gate::given(&g, q));
    }
    assert forall|q: ReqId, items: Seq<ItemV>|
        items.len() > 0 && #[trigger] items.is_prefix_of(
            Gate::given(&g, q),
        ) implies answered_by_any(t, q, items) by {
        assert(Gate::given(&g, q).len() > 0);
        lemma_prefix_may_have_been_read(t, q, items, Gate::given(&g, q));
        theorem_client_answered(t, q, items);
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
    W: Send + Sync,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **What every client was given is its answer**, by every measure of an acceptable result that
    /// fits; and in each run all clients have theirs on one common valuation
    /// (`all_answered_by_any`). Nothing is asked, so it holds of every such session at every moment
    /// between two calls. No runtime effect.
    pub fn answers(&self)
        ensures
            claim_right(&self.gate(), self.execution_state()),
            all_answered_by_any(self.execution_state().trace(Gate::opened(&self.gate()).pins)),
            forall|q: ReqId| #[trigger]
                Gate::given(&self.gate(), q).len() > 0 ==> answered_by_any(
                    self.execution_state().trace(Gate::opened(&self.gate()).pins),
                    q,
                    Gate::given(&self.gate(), q),
                ),
    {
        self.claimed();
        let state = self.state_ref();
        startup_known(state);
        proof {
            lemma_given_answered(self.gate(), *state);
        }
    }

    /// **What a client read is its answer**, for a client whose stream is not at hand: `l` is that
    /// stream's note of what it read and what it had asked. The trace has that very question and
    /// tells that client those items, on no condition; and they are the answer to it, on the two
    /// conditions that `answered` names. No runtime effect.
    pub fn answers_read(&self, Tracked(l): Tracked<&ReleasedToClient>)
        ensures
            note_right(l, &self.gate(), self.execution_state()),
            (l.gate(), l.asks()) == names_of(&self.gate()) && l.items().len() > 0
                ==> answered_by_any(
                self.execution_state().trace(Gate::opened(&self.gate()).pins),
                l.req(),
                l.items(),
            ),
    {
        self.claimed();
        let state = self.state_ref();
        startup_known(state);
        proof {
            lemma_given_answered(self.gate(), *state);
            if (l.gate(), l.asks()) == names_of(&self.gate()) {
                self.lemma_let_out(l);
            }
        }
    }
}

} // verus!
