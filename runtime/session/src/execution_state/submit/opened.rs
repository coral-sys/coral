//! **A record that is made before its tokens are there** ([`ExecutionState::open_ahead`]), and the
//! same record with them ([`ExecutionState::close_ahead`]). While the devices work, the batch, the
//! pages and the block of the next record are made of everything that its batched requests say
//! except their tokens. After the wait the tokens are written in, and the result is what
//! [`ExecutionState::build`] would have made, with the very same promise.
//!
//! What was opened is a value ([`Half`]) that no other call of the session sees. It lives over one
//! wait, which changes nothing that it was made of ([`waited`]). It is closed once or given back,
//! and then the path has its plan's block again.
use super::aux_input_words::aux_input_words;
#[cfg(verus_keep_ghost)]
use super::batch_tokens_match_lineage::{
    lemma_batch_tokens_match_with_tokens, batch_tokens_match_lineage,
};
#[cfg(verus_keep_ghost)]
use super::super::steps::observe::waited;
#[cfg(verus_keep_ghost)]
use super::states_by_request_slot::untouched::lemma_rows_as_is;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::batch_named;
use super::super::*;
use super::block::*;
#[cfg(verus_keep_ghost)]
use super::came::{lemma_batch_came, lemma_ends_came};
use super::ahead::InvocationBeforeLinks;
use super::cells::*;
#[cfg(verus_keep_ghost)]
use super::runs::{batched_requests_placed, ruled_env, runs_from, token_ids_from};
use super::runs::{rule_runs, token_ids_of_batched_requests};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    calls::{runs_match_leaves, late_tokens_match_leaves},
    numbers::{
        lemma_came_numbered, lemma_inputs_runs, lemma_inputs_token_ids, lemma_open_numbered,
        step_runs, step_late_tokens,
    },
};
#[cfg(verus_keep_ghost)]
use super::owned::state_words_match_batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::own_units_apart;
use super::super::names::BlockOrigin;
use super::parts::*;
#[cfg(verus_keep_ghost)]
use super::places::{lemma_tied_places_match, lemma_ruled_inputs};
#[cfg(verus_keep_ghost)]
use super::ready::as_lent;
use super::ready::Looked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::link_ready;
use coral_runtime_execution::session::control::rows::{InvocationPart, BatchedRequestNumbers};
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    table_order,
    writes::{links_of, ready},
};
use coral_runtime_execution::session::control::CallRefusal;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{Lineage, StepHandle};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::apart_rows::{lemma_links_next, taken_by};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::build::{plan_rows, rows_of, StepInvocationInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::build_ahead::{
    came_of, lemma_came_link_tokens, lemma_came_rows, lemma_opened_rows, early_inputs_match,
};
use coral_runtime_execution::session::path::build_ahead::{
    EarlyInvocationInputs, OpenedInvocation, LateTokenInputs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{
    build_asks, build_gives, given::lemma_build_judged,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{opened_ok::OpenCtx, opened_plans::OpenedPlans};
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::owned_rows::OwnedStores;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::rows_most::most_of;
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{all_vouched, fed_given};
use coral_runtime_table_checks::staged_facts::record_group::{CheckedStepInvocations, CheckedStep};
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::store_driver::RequestStores;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::written::block::env_grows;
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::same_place;
use coral_spec::model::eval::Env;
use vstd::prelude::*;

verus! {

/// **A record that has all but its tokens.** No `Clone`: it is closed once, or given back.
pub(in crate::execution_state) struct Half<L: SessionLibrary> {
    /// Its plan.
    pub(in crate::execution_state) plan: usize,
    /// What the record does in the library's own stores, and the number up to which every record
    /// had ended when they said so. The block has the stores' words for the kernels.
    pub(in crate::execution_state) own: <DriverListOf<L> as StoreDrivers>::Actions,
    /// The path's part: the batch, the block, and what it does to the block tables.
    pub(in crate::execution_state) record: OpenedInvocation,
    /// What the block was made for: the batched requests as they were checked.
    #[allow(dead_code, reason = "read by the specs, which plain builds erase")]
    pub(in crate::execution_state) g: Ghost<CheckedStep<'static>>,
}

/// What the batched requests with their tokens were given, as one step: `build` is asked for such a
/// step.
spec fn as_step(g: CheckedStep<'static>) -> StepInvocationInputs<'static> {
    StepInvocationInputs {
        keys: g.keys,
        pages: g.pages,
        runs: g.leaves.runs,
        late: g.leaves.late,
        values: g.leaves.values,
        env: g.leaves.env,
        fed: g.fed,
        links: g.links,
        feed: g.feed,
        buffer_part: g.buffer_part,
        words: g.words,
        aux_inputs: g.aux_inputs,
        owned: g.owned,
        batch_limits: g.most,
    }
}

/// **The batched requests with their tokens fit the plan**, as `build` finds them for a step: `a`
/// are those that the record was opened for, `x` is what came.
proof fn lemma_as_step<U>(
    a: CheckedStep<'static>,
    x: LateTokenInputs,
    g: CheckedStep<'static>,
    opened: (OpenedPlans<U>, OpenCtx),
    q: int,
)
    requires
        plan_rows(opened, q, a) && came_of(a, x, g),
    ensures
        rows_of(as_step(g), opened, q, g) && plan_rows(opened, q, g) && g.aux_inputs@
            == a.aux_inputs@,
        g.leaves.env@ == x.env@ && g.pages@ == a.pages@ && *g.keys == *a.keys && g.buffer_part
            == a.buffer_part && g.feed == a.feed && g.words.den() == a.words.den(),
{
    lemma_came_rows(a, x, g, opened, q, as_step(g));
}

/// What the path may be asked of any step that `x` came for: its fed tokens are the links'
/// (`fed_given`).
proof fn lemma_came_fed(a: CheckedStep, x: LateTokenInputs)
    requires
        a.feed is None && fed_matches(x.fed@, x.links@, x.env@),
    ensures
        forall|g: CheckedStep| #[trigger] came_of(a, x, g) ==> fed_given(g),
{
    assert forall|g: CheckedStep| #[trigger] came_of(a, x, g) implies fed_given(g) by {
        reveal(fed_matches);
        lemma_came_link_tokens(a, x, g);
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
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// **`o` was opened for the batched requests `parts`**, whose numbers and cells are `x`, and of
    /// which `ends` says how each ends: its batch is theirs, its pages are those of their request
    /// slots, and its block was made for these two, on the path's plan and tables. The tokens are
    /// left open.
    #[verifier::opaque]
    pub(in crate::execution_state) closed spec fn half_right(
        &self,
        parts: Seq<InvocationPart<'_>>,
        x: ResolvedBatchedRequests,
        ends: Seq<BatchedRequestEnds>,
        o: Half<L>,
    ) -> bool {
        let (h, p, g) = (self.handle, self.path.view(), o.g@);
        &&& o.plan < p.opened.0.spec_plans().len()
            && p.opened.0.spec_plans()[o.plan as int].spec_plan_invocation_kind() is Tokens
            && p.opened.0.spec_plans()[o.plan as int].spec_table_places().feed is None
        &&& parts.len() > 0 && ends.len() == parts.len() && forall|i: int|
            0 <= i < parts.len() ==> stages_match_link(
                h.steps(),
                (#[trigger] parts[i]).link,
                self.links(),
                ends[i],
            )
        &&& batch_as(h.steps(), parts, x.requests@, ends, o.record.spec_opened_batch())
            && batch_tokens_match_lineage(h.steps(), parts, x.requests@, g.aux_inputs@)
        &&& request_slots_paged(h, x.request_slots.slots_and_last_steps@, g.pages@) && all_vouched(
            g.pages@,
            h.issuer(),
        )
        &&& *g.keys == InvocationKeys::Tokens(&o.record.spec_opened_batch()) && g.buffer_part == 0
            && g.feed is None && g.words.den() == <DriverListOf<L> as RequestStores>::words_of(
            o.own,
        )
        // Its numbers are what the rule gives, and no token is among them.
        &&& g.leaves.env@ == self.ruled(x.requests@, ends) && runs_match_leaves(
            p.kept_sides(),
            o.plan as int,
            g,
        )
        &&& plan_rows(p.opened, o.plan as int, g) && o.record.open_for(
            p.kept_sides(),
            o.plan as int,
            g,
        ) && (self.path.table() matches Some(t) ==> o.record.open_on(
            g,
            t,
        ))
        // What the stores said stands: they are not asked again.
        &&& self.own_stands(o.own, o.plan, x.request_slots, o.record.spec_opened_batch().den())
    }

    /// **An opened record stays right over a wait.**
    pub(in crate::execution_state) proof fn lemma_half_waits(
        &self,
        old: Self,
        parts: Seq<InvocationPart<'_>>,
        x: ResolvedBatchedRequests,
        ends: Seq<BatchedRequestEnds>,
        o: Half<L>,
    )
        requires
            old.holds() && self.holds() && old.half_right(parts, x, ends, o) && waited(old, *self),
            ready(old.handle, parts, x),
        ensures
            self.half_right(parts, x, ends, o),
    {
        reveal(ExecutionState::half_right);
        old.lemma_engine_inv();
        old.handle.lemma_request_slots_exist(parts, x);
        lemma_request_slots_paged_wait(
            old.handle,
            self.handle,
            x.request_slots.slots_and_last_steps@,
            o.g@.pages@,
        );
        self.lemma_own_waits(
            old,
            o.own,
            o.plan,
            x.request_slots,
            o.record.spec_opened_batch().den(),
        );
    }

    /// **An opened record stays right for the same batched requests with their tokens**: each has
    /// the batch index that it had.
    pub(in crate::execution_state) proof fn lemma_half_with_tokens(
        &self,
        a: Seq<InvocationPart<'_>>,
        b: Seq<InvocationPart<'_>>,
        x: ResolvedBatchedRequests,
        ends: Seq<BatchedRequestEnds>,
        o: Half<L>,
    )
        requires
            self.holds() && self.half_right(a, x, ends, o) && ready(self.handle, a, x),
            b.len() == a.len() && forall|i: int|
                0 <= i < a.len() ==> (#[trigger] b[i]).batch_index == a[i].batch_index
                    && same_place(self.handle.steps().schema(), a[i].link, b[i].link),
        ensures
            self.half_right(b, x, ends, o),
    {
        reveal(ExecutionState::half_right);
        self.lemma_engine_inv();
        self.handle.lemma_steps();
        let d = self.handle.steps();
        lemma_links_next(d, a, x.requests@);
        lemma_batch_came(d, a, b, x.requests@, ends, o.record.spec_opened_batch());
        lemma_batch_tokens_match_with_tokens(d, a, b, x.requests@, o.g@.aux_inputs@);
        assert forall|i: int| 0 <= i < b.len() implies stages_match_link(
            d,
            (#[trigger] b[i]).link,
            self.links(),
            ends[i],
        ) by {
            assert(stages_match_link(d, a[i].link, self.links(), ends[i]) && link_ready(
                d,
                a[i].link,
            ) && b[i].batch_index == a[i].batch_index);
            lemma_ends_came(d, a[i].link, b[i].link, self.links(), ends[i]);
        }
    }

    /// Nothing differs from `old` except the block of a plan, which a record has or gives back.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn only_lent(
        &self,
        old: Self,
    ) -> bool {
        &&& *self == (ExecutionState { path: self.path, ..old })
        &&& self.path.view() == old.path.view() && self.path.table() == old.path.table()
            && self.path.startup() == old.path.startup() && self.path.inv()
        &&& self.holds() && self.grew(&old) && self.unchanged(&old) && self.same_clients(&old)
    }

    /// A session that did nothing lent no block.
    pub(in crate::execution_state) proof fn lemma_lent_none(&self)
        requires
            self.holds(),
        ensures
            self.only_lent(*self),
    {
        self.lemma_lent(*self);
    }

    /// A call that only lent or gave back a block leaves a session that holds, and changes nothing
    /// that a reader sees.
    pub(in crate::execution_state) proof fn lemma_lent(&self, old: Self)
        requires
            old.holds() && *self == (ExecutionState { path: self.path, ..old }),
            self.path.view() == old.path.view() && self.path.table() == old.path.table()
                && self.path.startup() == old.path.startup(),
            *self == old || self.path.inv(),
        ensures
            self.only_lent(old),
    {
        let w = old.lemma_a_run();
        old.lemma_none_held(w);
        old.lemma_path_stands();
        self.lemma_refused(old, w);
    }

    /// How the batched requests of a record that was opened end.
    pub(in crate::execution_state) proof fn lemma_half_ends(
        &self,
        parts: Seq<InvocationPart<'_>>,
        x: ResolvedBatchedRequests,
        ends: Seq<BatchedRequestEnds>,
        o: Half<L>,
    )
        requires
            self.half_right(parts, x, ends, o),
        ensures
            ends.len() == parts.len() && forall|i: int|
                0 <= i < parts.len() ==> stages_match_link(
                    self.handle.steps(),
                    (#[trigger] parts[i]).link,
                    self.links(),
                    ends[i],
                ),
    {
        reveal(ExecutionState::half_right);
    }

    /// The checked step that the path opened `record` for: `build_open` says that there is one, and
    /// this names it.
    proof fn lemma_opened_for(
        &self,
        s: EarlyInvocationInputs<'_>,
        batch: Batch,
        plan: int,
        record: OpenedInvocation,
    ) -> (g: CheckedStep<'static>)
        requires
            step_runs(self.path.view().kept_sides(), plan, batch, s.env@, s.runs@),
            exists|g: CheckedStep<'static>| #[trigger]
                early_inputs_match(s, batch, self.path.view().opened, plan, g) && record.open_for(
                    self.path.view().kept_sides(),
                    plan,
                    g,
                ) && (self.path.table() matches Some(t) && record.open_on(g, t)),
        ensures
            record.open_for(self.path.view().kept_sides(), plan, g) && (
            self.path.table() matches Some(t) && record.open_on(g, t)),
            plan_rows(self.path.view().opened, plan, g),
            *g.keys == InvocationKeys::Tokens(&batch) && g.pages@ == s.pages@ && g.buffer_part
                == s.buffer_part && *g.words == *s.words && g.aux_inputs@ == s.aux_inputs@,
            g.leaves.env@ == s.env@ && g.feed is None && runs_match_leaves(
                self.path.view().kept_sides(),
                plan,
                g,
            ),
    {
        let g = choose|g: CheckedStep<'static>| #[trigger]
            early_inputs_match(s, batch, self.path.view().opened, plan, g) && record.open_for(
                self.path.view().kept_sides(),
                plan,
                g,
            ) && (self.path.table() matches Some(t) && record.open_on(g, t));
        lemma_opened_rows(s, batch, self.path.view().opened, plan, g);
        lemma_open_numbered(self.path.view(), plan, s, batch, g);
        g
    }

    /// **The next record is made of all but its tokens**, while the devices work: how each batched
    /// request ends, and the record. In the place of the tokens in flight `parts` have some bytes,
    /// and none of them goes into the record. `None`: the plan is not one whose tokens can come
    /// late, or something of the record is refused; then the submission makes it, and says why.
    ///
    /// The record has the block of its plan until it is given back or was sent.
    pub(in crate::execution_state) fn open_ahead(
        &mut self,
        plan: u32,
        parts: &[InvocationPart<'_>],
        x: &ResolvedBatchedRequests,
    ) -> (r: Option<(Vec<BatchedRequestEnds>, Half<L>)>)
        requires
            old(self).holds() && ready(old(self).handle, parts@, *x) && table_order(parts@)
                && parts@.len() > 0,
        ensures
            *final(self) == (ExecutionState { path: final(self).path, ..*old(self) }),
            final(self).path.view() == old(self).path.view() && final(self).path.table() == old(
                self,
            ).path.table() && final(self).path.startup() == old(self).path.startup()
                && final(self).path.inv(),
            final(self).only_lent(*old(self)),
            r matches Some(o) ==> final(self).half_right(parts@, *x, o.0@, o.1) && o.1.plan
                == plan as usize,
    {
        proof {
            self.lemma_lent_none();
            assert(self.path.inv()) by {
                reveal(ExecutionState::state_holds);
            }
            self.path.lemma_view_opened();
        }
        // A session that stopped sends nothing more.
        if self.fault.is_some() {
            return None;
        }
        let Ok(kind) = self.kind_of(plan) else { return None };
        let plan = plan as usize;
        if !matches!(kind, InvocationKind::Tokens) || self.has_table(plan)
            || !self.path.can_open_early(plan) {
            return None;
        }
        self.open_on(plan, parts, x)
    }

    /// The same as `open_ahead`, on a plan of tokens that takes no token ID on the GPU.
    fn open_on(
        &mut self,
        plan: usize,
        parts: &[InvocationPart<'_>],
        x: &ResolvedBatchedRequests,
    ) -> (r: Option<(Vec<BatchedRequestEnds>, Half<L>)>)
        requires
            old(self).holds() && old(self).fault is None && ready(old(self).handle, parts@, *x)
                && table_order(parts@) && parts@.len() > 0,
            plan < old(self).path.view().opened.0.spec_plans().len() && old(
                self,
            ).path.view().opened.0.spec_plans()[plan as int].spec_plan_invocation_kind() is Tokens,
            old(
                self,
            ).path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is None,
        ensures
            *final(self) == (ExecutionState { path: final(self).path, ..*old(self) }),
            final(self).path.view() == old(self).path.view() && final(self).path.table() == old(
                self,
            ).path.table() && final(self).path.startup() == old(self).path.startup()
                && final(self).path.inv(),
            final(self).only_lent(*old(self)),
            r matches Some(o) ==> final(self).half_right(parts@, *x, o.0@, o.1) && o.1.plan == plan,
    {
        proof {
            self.lemma_lent_none();
            assert(self.path.inv()) by {
                reveal(ExecutionState::state_holds);
            }
            self.path.lemma_view_opened();
        }
        let mut ends: Vec<BatchedRequestEnds> = Vec::with_capacity(parts.len());
        let mut i: usize = 0;
        while i < parts.len()
            invariant
                self.holds() && ready(self.handle, parts@, *x),
                i <= parts@.len() && ends@.len() == i,
                forall|j: int|
                    0 <= j < i ==> stages_match_link(
                        self.handle.steps(),
                        (#[trigger] parts@[j]).link,
                        self.links(),
                        ends@[j],
                    ),
            decreases parts@.len() - i,
        {
            ends.push(self.ends_of(&parts[i]));
            i += 1;
        }
        proof {
            self.lemma_engine_inv();
            self.lemma_numbered(parts@, *x, ends@);
            self.handle.lemma_request_slots_exist(parts@, *x);
        }
        let (batch, most) = batch_ahead(
            parts,
            x.requests.as_slice(),
            ends.as_slice(),
            Ghost(self.handle.steps()),
        );
        // The units of the request slots moved when the record before was launched, so they already
        // say what these batched requests read and write.
        let own = self.own_ahead(plan, parts, x, &batch, Ghost(ends@))?;
        let mut said = UnitWordsByStore::new();
        <DriverListOf<L> as RequestStores>::words(&own, &mut said);
        proof {
            assert(said.den() =~= <DriverListOf<L> as RequestStores>::words_of(own));
        }
        let o = self.open_with(plan, (parts, x, ends.as_slice()), (batch, most), (own, &said))?;
        Some((ends, o))
    }

    /// **What the rule gives the batched requests for the inputs of plan `plan`**, all but the
    /// tokens, whose place stays open. `None`: the plan has no such place, or the rule has no runs
    /// for them. `from`: the session's path, engine and clients, as `was` has them; `of`: the
    /// batched requests, their numbers and their ends. It borrows no more of the session, for the
    /// path builds the record while the runs are held.
    #[allow(clippy::type_complexity, reason = "three parts of the session, each borrowed by itself")]
    fn runs_opened<'s>(
        from: (
            &PathParts<'a, L, R, F, B, K>,
            &'s EngineHandle<L::Ops, R>,
            &'s Delivery<R::ReqState, W>,
        ),
        plan: usize,
        of: (&[InvocationPart<'_>], &ResolvedBatchedRequests, &[BatchedRequestEnds]),
        batch: &Batch,
        Ghost(was): Ghost<Self>,
        Ghost(w): Ghost<Served>,
    ) -> (r: Option<Vec<RequestInputWords<'s>>>)
        requires
            *from.0 == was.path && *from.1 == was.handle && *from.2 == was.delivery && was.holds()
                && was.fault is None && was.is_run(w),
            ready(was.handle, of.0@, *of.1) && table_order(of.0@) && plan
                < was.path.view().opened.0.spec_plans().len(),
            of.2@.len() == of.0@.len() && forall|i: int|
                0 <= i < of.0@.len() ==> stages_match_link(
                    was.handle.steps(),
                    (#[trigger] of.0@[i]).link,
                    was.links(),
                    of.2@[i],
                ),
            batch_as(was.handle.steps(), of.0@, of.1.requests@, of.2@, *batch),
        ensures
            r matches Some(runs) ==> step_runs(
                was.path.view().kept_sides(),
                plan as int,
                *batch,
                was.ruled(of.1.requests@, of.2@),
                runs@,
            ),
    {
        let ((path, handle, delivery), (parts, x, ends)) = (from, of);
        proof {
            was.lemma_engine_inv();
            assert(path.inv()) by {
                reveal(ExecutionState::state_holds);
            }
            path.lemma_view_opened();
        }
        let Some((inputs, Some(late))) = path.inputs(plan) else { return None };
        path.startup_ref().facts();
        let facts = path.startup_ref().step_facts();
        let ghost c = was.lemma_runs_from(w, parts@, *x, ends@, *batch);
        let requests_by_run = super::super::preempt::requests_by_run_of(
            delivery,
            handle,
            Ghost(was.later()),
        );
        let of = (handle, &requests_by_run, facts.rule_leaves());
        let Ok(runs) = rule_runs(
            of,
            parts,
            (x.requests.as_slice(), ends),
            (inputs, Some(late)),
            batch,
            Ghost(c),
        ) else { return None };
        proof {
            let env = was.ruled(x.requests@, ends@);
            let (leaves, cx) = (
                was.path.startup().spec_step_facts().spec_rule_leaves(),
                was.path.startup().served().pe().codecs,
            );
            reveal(runs_from);
            reveal(token_ids_from);
            lemma_ruled_inputs::<L::Ops, R>(c, ends@, *batch, leaves, cx, inputs@, Some(late));
            was.lemma_plan_ties(plan as int);
            lemma_tied_places_match::<L::Ops, R>(
                was.path.view().kept_sides(),
                plan as int,
                was.handle.rule(),
                *batch,
                env,
            );
            lemma_inputs_runs(
                was.path.view().kept_sides(),
                plan as int,
                *batch,
                env,
                runs@,
                (inputs@, Some(late)),
            );
        }
        Some(runs)
    }

    /// The same as `open_on`, once it is known how each batched request ends, what their batch is
    /// with its numbers, and what the library's own stores do for them, with the words that say so
    /// to the kernels.
    fn open_with(
        &mut self,
        plan: usize,
        of: (&[InvocationPart<'_>], &ResolvedBatchedRequests, &[BatchedRequestEnds]),
        made: (Batch, BatchNumbers),
        stores: (<DriverListOf<L> as StoreDrivers>::Actions, &UnitWordsByStore),
    ) -> (r: Option<Half<L>>)
        requires
            old(self).holds() && old(self).fault is None && ready(old(self).handle, of.0@, *of.1)
                && table_order(of.0@) && of.0@.len() > 0,
            plan < old(self).path.view().opened.0.spec_plans().len() && old(
                self,
            ).path.view().opened.0.spec_plans()[plan as int].spec_plan_invocation_kind() is Tokens,
            old(
                self,
            ).path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is None,
            of.2@.len() == of.0@.len() && forall|i: int|
                0 <= i < of.0@.len() ==> stages_match_link(
                    old(self).handle.steps(),
                    (#[trigger] of.0@[i]).link,
                    old(self).links(),
                    of.2@[i],
                ),
            batch_as(old(self).handle.steps(), of.0@, of.1.requests@, of.2@, made.0) && most_of(
                made.1,
                made.0,
            ),
            old(self).own_stands(stores.0, plan, of.1.request_slots, made.0.den()),
            (old(self).handle.pages().stores().units() matches Some(u)
                ==> state_words_match_batch::<DriverListOf<L>>(
                stores.0,
                old(self).own.keeps(plan as int),
                made.0,
                u.units() as int,
            )),
            old(self).handle.pages().stores().units() is None ==> own_units_apart::<
                DriverListOf<L>,
            >(stores.0, old(self).own.keeps(plan as int), made.0, old(self).own.drivers().units()),
            stores.1.den() == <DriverListOf<L> as RequestStores>::words_of(stores.0),
        ensures
            *final(self) == (ExecutionState { path: final(self).path, ..*old(self) }),
            final(self).path.view() == old(self).path.view() && final(self).path.table() == old(
                self,
            ).path.table() && final(self).path.startup() == old(self).path.startup()
                && final(self).path.inv(),
            final(self).only_lent(*old(self)),
            r matches Some(o) ==> final(self).half_right(of.0@, *of.1, of.2@, o) && o.plan == plan,
    {
        let ghost was = *self;
        let ((parts, x, ends), (batch, most), (own, said)) = (of, made, stores);
        proof {
            self.lemma_lent_none();
            assert(self.path.inv()) by {
                reveal(ExecutionState::state_holds);
            }
            self.path.lemma_view_opened();
        }
        let ghost w = self.lemma_a_run();
        proof {
            self.lemma_engine_inv();
            self.handle.lemma_request_slots_exist(parts@, *x);
        }
        let cells = self.path.startup_ref().plans().plan(plan).table_places().cells.as_slice();
        let pages = page_lists_of_each_store(
            &self.handle,
            self.handle.pages_ref(),
            x.request_slots.slots_and_last_steps.as_slice(),
            cells,
        );
        proof {
            self.lemma_tables_agree(pages@);
            assert(batch.wf()) by {
                reveal(batch_as);
            }
        }
        let ghost batch0 = batch;
        // What the rule gives the batched requests. The place of the tokens is left open, and no
        // token is looked at.
        let runs = Self::runs_opened(
            (&self.path, &self.handle, &self.delivery),
            plan,
            of,
            &batch,
            Ghost(*self),
            Ghost(w),
        )?;
        let ghost env = self.ruled(x.requests@, ends@);
        let owned = OwnedStores {
            pages: self.handle.owned_sizes(),
            units: self.promised_units(
                plan,
                x.request_slots.per_step_states.is_some(),
                false,
                Ghost(own),
                Ghost(batch),
            ),
        };
        proof {
            lemma_links_next(self.handle.steps(), parts@, x.requests@);
        }
        let aux_inputs = match aux_input_words(&self.handle, parts, x.requests.as_slice()) {
            Ok(b) => b,
            Err(_) => return None,
        };
        let s = EarlyInvocationInputs {
            pages: pages.as_slice(),
            runs: runs.as_slice(),
            env: Ghost(env),
            buffer_part: 0,
            words: said,
            aux_inputs: aux_inputs.as_slice(),
            owned,
            batch_limits: most,
        };
        proof {
            assert(batch_named::<DriverListOf<L>>(
                own,
                batch0.den(),
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            )) by {
                reveal(ExecutionState::own_stands);
            }
            lemma_rows_as_is::<DriverListOf<L>>(
                own,
                batch0.den(),
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            );
            self.lemma_step_owned(
                (parts@, *x, ends@, batch0),
                pages@,
                own,
                said.den(),
                plan,
                s.owned,
            );
            assert forall|g0: CheckedStep| #[trigger]
                early_inputs_match(
                    s,
                    batch,
                    self.path.view().opened,
                    plan as int,
                    g0,
                ) implies runs_match_leaves(self.path.view().kept_sides(), plan as int, g0) by {
                lemma_open_numbered(self.path.view(), plan as int, s, batch, g0);
            }
        }
        let r = self.path.build_open(batch, &s, plan);
        proof {
            self.lemma_lent(was);
        }
        match r {
            Ok(record) => {
                let ghost g = was.lemma_opened_for(s, batch0, plan as int, record);
                let o = Half { plan, own, record, g: Ghost(g) };
                proof {
                    assert(self.own_stands(own, plan, x.request_slots, batch0.den())) by {
                        reveal(ExecutionState::own_stands);
                    }
                    assert(self.half_right(parts@, *x, ends@, o)) by {
                        reveal(ExecutionState::half_right);
                    }
                }
                Some(o)
            },
            Err(_) => None,
        }
    }

    /// The record that was opened has the block of its plan on this path.
    pub(in crate::execution_state) proof fn lemma_half_block_on_side(
        &self,
        parts: Seq<InvocationPart<'_>>,
        x: ResolvedBatchedRequests,
        ends: Seq<BatchedRequestEnds>,
        o: Half<L>,
    )
        requires
            self.half_right(parts, x, ends, o),
        ensures
            o.record.block_belongs_to_side(self.path.view().kept_sides().0),
    {
        reveal(ExecutionState::half_right);
        o.record.lemma_goes_home(self.path.view().kept_sides(), o.plan as int, o.g@);
    }

    /// **The record that was opened is given back**, and its plan has its block again. Nobody sees
    /// a difference.
    pub(in crate::execution_state) fn discard_opened_record(&mut self, o: Half<L>)
        requires
            old(self).path.inv() && o.record.block_belongs_to_side(
                old(self).path.view().kept_sides().0,
            ),
        ensures
            *final(self) == (ExecutionState { path: final(self).path, ..*old(self) }),
            final(self).path.view() == old(self).path.view() && final(self).path.table() == old(
                self,
            ).path.table() && final(self).path.startup() == old(self).path.startup()
                && final(self).path.inv(),
            final(self).path.has_block(o.record.spec_opened_plan()),
    {
        let _batch = self.path.discard_opened_record(o.record);
    }

    /// The record as it was opened, with its tokens, or a new one where the opened one cannot be
    /// used.
    #[allow(clippy::type_complexity, reason = "as `build`")]
    pub(in crate::execution_state) fn close_or_build(
        &mut self,
        plan: usize,
        parts: &[InvocationPart<'_>],
        v: &Looked,
        o: Half<L>,
        Ghost(w): Ghost<Served>,
    ) -> (r: (
        Result<
            (
                CheckedStepInvocations,
                Option<Vec<usize>>,
                Ghost<Judged>,
                <DriverListOf<L> as StoreDrivers>::Actions,
            ),
            CallRefusal,
        >,
        BlockOrigin,
    ))
        requires
            old(self).holds() && old(self).is_run(w) && old(self).looked_right(plan, parts@, *v)
                && old(self).half_right(parts@, v.x, v.ends@, o),
        ensures
            *final(self) == (ExecutionState { path: final(self).path, ..*old(self) }),
            final(self).path.view() == old(self).path.view() && final(self).path.table() == old(
                self,
            ).path.table(),
            final(self).path.startup() == old(self).path.startup() && final(self).path.inv(),
            r.0 matches Ok(b) ==> old(self).built_right(w, plan, parts@, *v, b),
            r.0 matches Err(why) ==> !(why is Faulted),
    {
        let ghost was = *self;
        proof {
            self.lemma_path_stands();
            self.lemma_half_block_on_side(parts@, v.x, v.ends@, o);
        }
        let made = if o.plan == plan {
            match self.close_ahead(plan, parts, v, o, Ghost(w)) {
                Ok(b) => return (Ok(b), BlockOrigin::Closed),
                Err(why) => why,
            }
        } else {
            self.discard_opened_record(o);
            BlockOrigin::AnewPlan
        };
        let ghost mid = *self;
        proof {
            mid.lemma_lent(was);
            mid.lemma_looked_lent(was, w, plan, parts@, *v);
        }
        let r = self.build(plan, parts, v, Ghost(w));
        proof {
            if r is Ok {
                was.lemma_built_lent(mid, w, plan, parts@, *v, r->Ok_0);
            }
        }
        (r, made)
    }

    /// What was looked up stands whichever block the path has.
    proof fn lemma_looked_lent(
        &self,
        old: Self,
        w: Served,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
    )
        requires
            old.looked_right(plan, parts, v) && self.only_lent(old) && old.is_run(w),
        ensures
            self.looked_right(plan, parts, v) && self.is_run(w),
    {
        reveal(ExecutionState::is_run);
        reveal(ExecutionState::looked_right);
    }

    /// What was built stands whichever block the path has.
    proof fn lemma_built_lent(
        &self,
        mid: Self,
        w: Served,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        b: (
            CheckedStepInvocations,
            Option<Vec<usize>>,
            Ghost<Judged>,
            <DriverListOf<L> as StoreDrivers>::Actions,
        ),
    )
        requires
            mid.built_right(w, plan, parts, v, b) && mid.only_lent(*self),
        ensures
            self.built_right(w, plan, parts, v, b),
    {
        reveal(ExecutionState::built_right);
        reveal(ExecutionState::judged_right);
        reveal(ExecutionState::feed_right);
        reveal(ExecutionState::gpu_parent_steps_valid);
        reveal(ExecutionState::own_right_for);
    }

    /// What is known of an opened record, fact by fact, for the call that closes it.
    proof fn lemma_half_opened(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        o: Half<L>,
    )
        requires
            self.holds() && self.looked_right(plan, parts, v) && self.half_right(
                parts,
                v.x,
                v.ends@,
                o,
            ) && o.plan == plan,
        ensures
            self.path.inv() && self.path.startup().spec_opened_plans() == self.path.view().opened.0
                && plan < self.path.view().opened.0.spec_plans().len(),
            self.path.view().opened.0.spec_plans()[plan as int].spec_table_places().feed is None
                && v.one is None && v.x.requests@.len() == parts.len(),
            batch_as(
                self.handle.steps(),
                parts,
                v.x.requests@,
                v.ends@,
                o.record.spec_opened_batch(),
            ),
            *o.g@.keys == InvocationKeys::Tokens(&o.record.spec_opened_batch()) && o.g@.keys.wf()
                && o.g@.leaves.env@ == self.ruled(v.x.requests@, v.ends@) && o.g@.feed is None,
            runs_match_leaves(self.path.view().kept_sides(), plan as int, o.g@),
            plan_rows(self.path.view().opened, plan as int, o.g@) && o.record.open_for(
                self.path.view().kept_sides(),
                plan as int,
                o.g@,
            ),
            self.path.table() matches Some(t) ==> o.record.open_on(o.g@, t),
    {
        self.lemma_block_looked(plan, parts, v);
        self.lemma_rows_ready(plan, parts, v);
        reveal(ExecutionState::half_right);
        assert(o.g@.keys.wf()) by {
            reveal(batch_as);
        }
    }

    /// **A record that was closed is judged for its batched requests with their tokens**, like one
    /// that is built in one go: `x` is what came, `c` the record. The path says that there is a
    /// step `g` that it judged the record for.
    proof fn lemma_closed(
        &self,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        o: Half<L>,
        x: LateTokenInputs<'_>,
        c: CheckedStepInvocations,
        ups: Seq<Option<usize>>,
    ) -> (j: Judged)
        requires
            self.holds() && self.looked_right(o.plan, parts, v) && self.half_right(
                parts,
                v.x,
                v.ends@,
                o,
            ),
            exists|g: CheckedStep<'static>| #[trigger]
                came_of(o.g@, x, g) && build_asks(self.path.view(), g, o.plan as int)
                    && build_gives(
                    (self.path.view(), self.path.view()),
                    (self.path.table(), self.path.table()),
                    g,
                    Ok(c),
                ),
            self.gpu_parent_steps_valid(o.plan, parts, v.x.requests@, ups),
        ensures
            self.judged_right(o.plan, parts, (v.x.requests@, v.ends@), as_lent(v.one), c, j)
                && self.feed_right(o.plan, parts, v.x.requests@, j),
            j.g.leaves.env@ == x.env@ && j.kind == kind_of_keys(
                InvocationKeys::Tokens(&o.record.spec_opened_batch()),
                0,
            ) && j.taken == taken_by(self.handle, parts, v.x) && c.record().made().words
                == <DriverListOf<L> as RequestStores>::words_of(o.own),
    {
        let plan = o.plan;
        let g = choose|g: CheckedStep<'static>| #[trigger]
            came_of(o.g@, x, g) && build_asks(self.path.view(), g, o.plan as int) && build_gives(
                (self.path.view(), self.path.view()),
                (self.path.table(), self.path.table()),
                g,
                Ok(c),
            );
        self.lemma_half_opened(plan, parts, v, o);
        self.lemma_rows_ready(plan, parts, v);
        self.lemma_block_looked(plan, parts, v);
        let step = as_step(g);
        lemma_as_step(o.g@, x, g, self.path.view().opened, plan as int);
        assert(cells_taken_match_block(
            self.handle,
            parts,
            v.x.requests@,
            g.pages@,
            taken_by(self.handle, parts, v.x),
        ) && all_vouched(g.pages@, self.handle.issuer()) && g.buffer_part == 0 && g.words.den()
            == <DriverListOf<L> as RequestStores>::words_of(o.own)) by {
            reveal(ExecutionState::half_right);
            lemma_request_slots_took(self.handle, parts, v.x, o.g@.pages@);
        }
        assert(batch_tokens_match_lineage(
            self.handle.steps(),
            parts,
            v.x.requests@,
            step.aux_inputs@,
        )) by {
            reveal(ExecutionState::half_right);
        }
        self.lemma_judged(plan, parts, v, step, o.record.spec_opened_batch(), (g, c));
        lemma_build_judged(
            (self.path.view(), self.path.view()),
            (self.path.table(), self.path.table()),
            g,
            c,
        );
        lemma_words_judged(c, g);
        let j = Judged {
            g,
            kind: kind_of_keys(*step.keys, step.buffer_part),
            taken: taken_by(self.handle, parts, v.x),
        };
        self.lemma_feed_table_right(plan, parts, v.x.requests@, ups, step, j);
        j
    }

    /// **The tokens of the batched requests `parts`, for the input of plan `plan` that takes them
    /// late**, and what every leaf of the record's steps holds with them
    /// (`token_ids_of_batched_requests`). `x`: the requests' numbers, and how each ends. `Err`: the
    /// plan has no such input, or a token is missing.
    #[allow(clippy::type_complexity, reason = "the tokens, and for the proof what the leaves hold with them")]
    fn late_token_ids<'s>(
        handle: &'s EngineHandle<L::Ops, R>,
        path: &PathParts<'a, L, R, F, B, K>,
        plan: usize,
        parts: &'s [InvocationPart<'_>],
        x: (&[BatchedRequestNumbers], &[BatchedRequestEnds]),
        batch: &Batch,
        Ghost(c): Ghost<InvocationBeforeLinks<'_, R>>,
    ) -> (r: Result<(Vec<RequestInputWords<'s>>, Ghost<Env>), CallRefusal>)
        requires
            token_ids_from(*handle, path.startup().spec_step_facts().spec_rule_leaves(), c),
            c.requests == parts@ && c.xs == x.0@ && batched_requests_placed::<L::Ops, R>(
                c,
                x.1@,
                *batch,
            ),
        ensures
            r matches Ok(v) ==> {
                &&& step_late_tokens(path.view().kept_sides(), plan as int, *batch, v.1@, v.0@)
                &&& env_grows(
                    ruled_env::<L::Ops, R>(
                        c.rule,
                        c.a,
                        c.xs,
                        x.1@,
                        path.startup().spec_step_facts().spec_rule_leaves(),
                        c.w.sem.codecs,
                    ),
                    v.1@,
                )
                &&& forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
                    c.leaves(b, o) ==> v.1@ == c.env_of::<L::Ops>(b)
                &&& fed_tokens_in_env_below(
                    c.fed_at(R::links(c.rule.words())),
                    c.requests,
                    c.xs,
                    v.1@,
                    c.requests.len() as int,
                )
            },
    {
        match path.inputs(plan) {
            Some((inputs, Some(late))) if late < inputs.len() => {
                let (token_ids, env) = token_ids_of_batched_requests(
                    (handle, path.startup_ref().step_facts().rule_leaves()),
                    parts,
                    x,
                    &inputs[late],
                    batch,
                    Ghost(c),
                )?;
                proof {
                    lemma_inputs_token_ids(
                        path.view().kept_sides(),
                        plan as int,
                        *batch,
                        env@,
                        token_ids@,
                        (inputs@, Some(late)),
                    );
                }
                Ok((token_ids, env))
            },
            _ => Err(CallRefusal::BadBinding),
        }
    }

    /// **The tokens are written in**: the record `o`, opened for these batched requests without
    /// their tokens, is checked with them (`v`). It promises what [`ExecutionState::build`]
    /// promises. `Err`: something is not as it was, or a token is missing; the error says which.
    /// The plan then has its block, and the caller makes the record anew.
    #[allow(clippy::type_complexity, reason = "the record, what it leaves, and its ghost witness")]
    fn close_ahead(
        &mut self,
        plan: usize,
        parts: &[InvocationPart<'_>],
        v: &Looked,
        o: Half<L>,
        Ghost(w): Ghost<Served>,
    ) -> (r: Result<
        (
            CheckedStepInvocations,
            Option<Vec<usize>>,
            Ghost<Judged>,
            <DriverListOf<L> as StoreDrivers>::Actions,
        ),
        BlockOrigin,
    >)
        requires
            old(self).holds() && old(self).is_run(w) && old(self).looked_right(plan, parts@, *v)
                && old(self).half_right(parts@, v.x, v.ends@, o) && o.plan == plan,
        ensures
            *final(self) == (ExecutionState { path: final(self).path, ..*old(self) }),
            final(self).path.view() == old(self).path.view() && final(self).path.table() == old(
                self,
            ).path.table(),
            final(self).path.startup() == old(self).path.startup() && final(self).path.inv(),
            r matches Ok(b) ==> old(self).built_right(w, plan, parts@, *v, b),
    {
        let ghost (was, at, o0) = (*self, self.fed_at(), o);
        proof {
            self.lemma_half_opened(plan, parts@, *v, o);
            self.lemma_half_block_on_side(parts@, v.x, v.ends@, o);
            self.lemma_block_looked(plan, parts@, *v);
            self.lemma_rows_ready(plan, parts@, *v);
            self.lemma_half_ends(parts@, v.x, v.ends@, o);
            assert(self.fault is None) by {
                reveal(ExecutionState::looked_right);
            }
        }
        let Ok(ups) = self.gpu_fed_parent_steps(plan, false, parts, v.x.requests.as_slice()) else {
            self.discard_opened_record(o);
            return Err(BlockOrigin::AnewValue);
        };
        let keeps = self.path.startup_ref().plans().plan(plan).keeps();
        let ghost g0 = o.g@;
        let ghost mut c: InvocationBeforeLinks<'_, R> = arbitrary();
        self.path.startup_ref().facts();
        let _ = self.path.startup_ref().step_facts();
        proof {
            c = self.lemma_runs_from(w, parts@, v.x, v.ends@, o.record.spec_opened_batch());
            reveal(runs_from);
        }
        // Only the tokens are made here. All else stands in the block, and it is still what the
        // rule gives these batched requests.
        let said = Self::late_token_ids(
            &self.handle,
            &self.path,
            plan,
            parts,
            (v.x.requests.as_slice(), v.ends.as_slice()),
            o.record.batch(),
            Ghost(c),
        );
        let Ok((token_ids, env)) = said else {
            self.discard_opened_record(o);
            return Err(BlockOrigin::AnewValue);
        };
        let fed = fed_of(parts, Ghost(at), Ghost(v.x.requests@), env);
        let x = LateTokenInputs {
            late_tokens: token_ids.as_slice(),
            env,
            fed: fed.as_slice(),
            links: Ghost(fed_links(at, parts@, v.x.requests@, parts@.len() as int)),
        };
        proof {
            lemma_came_fed(g0, x);
            self.lemma_env_ahead(c, env@);
            assert forall|g: CheckedStep| #[trigger]
                came_of(g0, x, g) implies late_tokens_match_leaves(
                self.path.view().kept_sides(),
                plan as int,
                g,
            ) by {
                lemma_came_numbered(
                    self.path.view().kept_sides(),
                    plan as int,
                    o.record.spec_opened_batch(),
                    g0,
                    x,
                    g,
                );
            }
        }
        let (r, batch) = self.path.close_built(o.record, plan, &x, Ghost(g0));
        let own = o.own;
        let Ok(c) = r else { return Err(BlockOrigin::AnewBlock) };
        let keys = InvocationKeys::Tokens(&batch);
        let ghost mut j: Judged = arbitrary();
        proof {
            j = was.lemma_closed(parts@, *v, o0, x, c, ups@);
        }
        let left = left_for(&keys, keeps, Ghost(0));
        proof {
            assert(was.own_stands(
                own,
                plan,
                v.x.request_slots,
                o0.record.spec_opened_batch().den(),
            )) by {
                reveal(ExecutionState::half_right);
            }
            reveal(ExecutionState::own_stands);
            was.lemma_own_as_is(plan, parts@, v.x.request_slots, batch.den(), own);
            assert(was.built_right(w, plan, parts@, *v, (c, left, Ghost(j), own))) by {
                reveal(ExecutionState::built_right);
            }
        }
        Ok((c, left, Ghost(j), own))
    }
}

} // verus!
