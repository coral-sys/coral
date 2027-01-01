//! **An optional corollary of the release claim, for sessions that qualify**
//! (`CheckedExecution::answers_by_model`): what the clients of a session have, stated by the model
//! alone. The main statement of a session is `CheckedExecution::serves`, with the rewrite that it
//! runs; nothing rests on this corollary, and no start asks for it. It says of the session that a
//! caller has: some admissible rewrite of the model that the session was opened from, one for all
//! of its clients, allows every answer of which no output rests on a fault. The statement names no
//! plan, no GPU and no certificate. The rewrites that count are those that only split, copy and
//! join (`plain_splits`). Whether the session's own rewrite is one of them its caller asks
//! (`CheckedExecution::splits_plainly`).
use super::super::checked_execution::CheckedExecution;
use super::super::released::*;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::session_gate::claim_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::lemma_graph_opened;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::model_matches;
use coral_plan_ir::plain_splits::{check_plain_splits, AskedForm, OutsideCorollary};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plain_splits::lemma_plain_splits;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::served_rewrite::{lemma_reference_rewritten, library_of, model_of, rewriting_of};
use coral_runtime_plugin::plugin::serving::gate::Gate;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::rule_served;
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::by_model::{theorem_session_by_model, theorem_session_by_model_any};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{library_joins_tokens};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{fits, judged_by};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{graph_fits, reference_of};
use coral_spec::serving::by_model::{OperatorLibrary, ReferenceModel, Rewriting, SplitForm};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::by_model::{plain_splits, rewritten, session_by_model};
use vstd::prelude::*;

verus! {

/// The model that the session serves, as the claim has it: its graph and names from the model that
/// its startup was given, and the values of its weights. A caller knows that model by what `open`
/// promises of `ExecutionState::startup`.
// verus-lint: allow(no-new-open-spec): three fields put together; whoever reads what a session has by the model opens it
pub open spec fn served_model<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles) -> ReferenceModel {
    model_of(
        s.startup().served().model(),
        s.trace(pins).opened.weights,
        s.trace(pins).opened.sem.codecs,
    )
}

/// The rewrite of it that the session runs, read from the plan data that its startup accepted.
// verus-lint: allow(no-new-open-spec): one call; whoever narrows the rewrites that he accepts opens it
pub open spec fn served_rewriting<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> Rewriting {
    rewriting_of(s.startup().served().model(), s.startup().served().raw())
}

/// The statement by the model, from what the session claims and what its startup found: by the
/// linked library's own measure, and by every reader's measure that fits.
proof fn lemma_answers_by_model<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(g: Gate, s: ExecutionState<'a, P, L, R, F, B, K, W>, within: ISet<Rewriting>)
    requires
        claim_right(&g, s) && s.holds(),
        startup_facts(s, checkpoint_of(s)),
        within.contains(served_rewriting(s)),
    ensures
        ({
            let pins = Gate::opened(&g).pins;
            let (t, m, lib) = (s.trace(pins), served_model(s, pins), library_of::<L::Ops>());
            &&& reference_of(t.opened) == rewritten(m, lib, served_rewriting(s))
                && library_joins_tokens(t)
            &&& session_by_model(t, m, lib, within)
            &&& forall|strict: OperatorLibrary|
                strict.kind == lib.kind && strict.exact == lib.exact && fits(
                    t,
                    (#[trigger] rewritten(m, strict, served_rewriting(s))).sem.policy.rel,
                ) ==> session_by_model(
                    judged_by(t, rewritten(m, strict, served_rewriting(s)).sem.policy.rel),
                    m,
                    strict,
                    within,
                )
        }),
{
    let (pins, v, rule) = (
        Gate::opened(&g).pins,
        s.path.startup().served(),
        s.path.startup().step_rule(),
    );
    let (t, m, lib, x) = (
        s.trace(pins),
        served_model(s, pins),
        library_of::<L::Ops>(),
        served_rewriting(s),
    );
    reveal(claim_right);
    s.lemma_trace_from(pins);
    shown::lemma_meanings_opened(s, pins);
    assert(verified(v.d(), v.pe()) && v.raw().den() == v.d()) by {
        reveal(startup_facts);
        reveal(ExecutionState::state_holds);
    }
    assert forall|k: int| #[trigger] t.opened.rules.contains_key(k) implies graph_fits(
        t.opened.d,
        t.opened.rules[k].links,
    ) by {
        reveal(startup_facts);
        reveal(trace_from);
        reveal(rule_served);
        lemma_graph_opened::<L::Ops, R>(v.d(), v.pe(), rule);
    }
    assert(reference_of(t.opened) == rewritten(m, lib, x)
        && coral_spec::serving::by_model::operators_named(m)) by {
        reveal(startup_facts);
        lemma_reference_rewritten::<L::Ops>(
            v.model(),
            v.raw(),
            v.pe().policy,
            t.opened.weights,
            t.opened.sem.codecs,
        );
    }
    assert(library_joins_tokens(t)) by {
        seen_shown::lemma_join_right_here(s, pins);
        assert(t.opened.sem.policy == v.pe().policy) by {
            reveal(trace_from);
        }
    }
    theorem_session_by_model(t, m, lib, x, within);
    assert forall|strict: OperatorLibrary|
        strict.kind == lib.kind && strict.exact == lib.exact && fits(
            t,
            (#[trigger] rewritten(m, strict, x)).sem.policy.rel,
        ) implies session_by_model(
        judged_by(t, rewritten(m, strict, x).sem.policy.rel),
        m,
        strict,
        within,
    ) by {
        theorem_session_by_model_any(t, m, lib, strict, x, within);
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
    /// **The answers of this session, by the model that it serves** (`session_by_model`): one
    /// rewrite of the model, out of those that only split, copy and join as `form` says
    /// (`plain_splits`), allows every covered answer that its clients read, all taken together.
    /// This holds by the linked library's measure, and by each measure of a reader that fits, with
    /// the same rewrite.
    ///
    /// **It is said on one condition: that the served rewrite is of that form.** `splits_plainly`
    /// answers whether it is. A session for which it is not has the release claim like every other,
    /// but not this statement: over all rewrites it would say next to nothing of rounded numbers.
    /// No runtime effect.
    pub fn answers_by_model(&self, form: Ghost<SplitForm>)
        ensures
            ({
                let (s, pins) = (self.execution_state(), Gate::opened(&self.gate()).pins);
                let (t, m, lib) = (s.trace(pins), served_model(s, pins), library_of::<L::Ops>());
                let within = plain_splits(m, lib, form@);
                // The served reference is the model under the served rewrite, and where a token
                // goes in, the library accepts of one taken on the device what it accepts of the
                // same one from the host. With both a caller shows that a measure of its own fits
                // the session (`fits`).
                &&& reference_of(t.opened) == rewritten(m, lib, served_rewriting(s))
                    && library_joins_tokens(t)
                &&& within.contains(served_rewriting(s)) ==> {
                    &&& session_by_model(t, m, lib, within)
                    &&& forall|strict: OperatorLibrary|
                        strict.kind == lib.kind && strict.exact == lib.exact && fits(
                            t,
                            (#[trigger] rewritten(m, strict, served_rewriting(s))).sem.policy.rel,
                        ) ==> session_by_model(
                            judged_by(t, rewritten(m, strict, served_rewriting(s)).sem.policy.rel),
                            m,
                            strict,
                            within,
                        )
                }
            }),
    {
        self.claimed();
        let state = self.state_ref();
        startup_known(state);
        proof {
            let within = plain_splits(
                served_model(*state, Gate::opened(&self.gate()).pins),
                library_of::<L::Ops>(),
                form@,
            );
            lemma_answers_by_model(self.gate(), *state, ISet::full());
            if within.contains(served_rewriting(*state)) {
                lemma_answers_by_model(self.gate(), *state, within);
            }
        }
    }

    /// Whether the plans of this session only split, copy and join as `asked` says. `Ok` is the
    /// condition of `answers_by_model`. An `Err` names what is outside the corollary
    /// (`OutsideCorollary`): it is no error of the session, whose release claim holds all the same
    /// (`serves`). Each call reads the plan data once, and touches no device.
    pub fn splits_plainly(&self, asked: &AskedForm<'_>) -> (r: Result<(), OutsideCorollary>)
        ensures
            r is Ok ==> plain_splits(
                served_model(self.execution_state(), Gate::opened(&self.gate()).pins),
                library_of::<L::Ops>(),
                asked.form(),
            ).contains(served_rewriting(self.execution_state())),
    {
        let state = self.state_ref();
        startup_known(state);
        let r = check_plain_splits::<L::Ops>(state.path.startup_ref().deployment().data(), asked);
        proof {
            if r is Ok {
                let (s, pins) = (*state, Gate::opened(&self.gate()).pins);
                let v = s.path.startup().served();
                assert(model_matches(v.model(), v.raw())) by {
                    reveal(startup_facts);
                }
                lemma_plain_splits::<L::Ops>(
                    v.model(),
                    v.raw(),
                    asked.form(),
                    s.trace(pins).opened.weights,
                    s.trace(pins).opened.sem.codecs,
                );
            }
        }
        r
    }
}

} // verus!
