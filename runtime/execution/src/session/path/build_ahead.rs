//! **A step's record built in two halves, with a wait between them.** [`PathParts::build_open`]
//! writes, in the plan's own block, everything that depends on the batched requests, their pages
//! and their units, before the tokens with which they continue have arrived.
//! [`PathParts::close_built`] adds the tokens and returns what [`PathParts::build`] returns.
//! [`PathParts::discard_opened_record`] returns the block of a record that is given up. Nothing is
//! submitted here.
//!
//! What a record is opened for depends only on the verified startup and the plan
//! (`PathView::kept_sides`), which no wait changes, and on the block tables, which only a
//! submission changes.
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::OpenCtx;
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use crate::session::path::build::{lemma_plan_side, plan_rows, rows_of, StepInvocationInputs};
#[cfg(verus_keep_ghost)]
use crate::session::path::calls::{
    build_asks, build_gives, runs_match_leaves, late_tokens_match_leaves,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::covered::{
    fixed_of, lemma_fixed_stays, side_right, sides_match_plans, sides_right,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::table_kept;
#[cfg(verus_keep_ghost)]
use crate::session::path::view::KeptSides;
use crate::session::path::PathParts;
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::kept_block::{kept::ColumnEnds, step::CloseBlockInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::step::{
    block_belongs_to_side, lemma_runs_came, input_runs_shown, late_tokens_given, BlockBuilderPlan,
};
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::record_aux_inputs::TokenAuxiliaryInput;
use coral_runtime_table_checks::staged_facts::record_build::{
    close_written_record, open_written_record, OpenInvocation,
};
use coral_runtime_table_checks::staged_facts::record_cells::BatchPages;
use coral_runtime_table_checks::staged_facts::record_group::{
    CheckedStepInvocations, FedTokenInput, StepInvocationsFault, CheckedStep,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{fed_given, TableState};
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_leaves::LeafInputs;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::owned_rows::OwnedStores;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::owned_rows::batch_owned;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::rows_most::most_of;
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUploads;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::written::{
    block::{env_grows, tokens_came},
    plan_laws::asks_fit,
};
use coral_runtime_table_checks::staged_facts::written::rows_give::StepFault;
use coral_runtime_session_tables::lineage::FedToken;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Outcome;
use vstd::prelude::*;

verus! {

/// What a step gives before its tokens have arrived: `StepInvocationInputs` without the batch,
/// which the record keeps, and without the fed tokens and their links. For a plan without a feed
/// table.
pub struct EarlyInvocationInputs<'g> {
    /// For each store of pages, in the order of the tables: the pages of each batched request, in
    /// order.
    pub pages: &'g [BatchPages<'g>],
    /// By batched request and client input of the plan, the values of that input
    /// (`StepInvocationInputs::runs`). The entry of the input whose tokens have not arrived may
    /// hold anything.
    pub runs: &'g [RequestInputWords<'g>],
    /// What these say, by step and leaf.
    pub env: Ghost<Env>,
    /// The buffer part of the record's request, for a plan with a parameter for it.
    pub buffer_part: u32,
    /// What each store that keeps a value for a request said of the batched requests.
    pub words: &'g UnitWordsByStore,
    /// For each batch token, the auxiliary input that it reads and its group
    /// (`StepInvocationInputs::aux_inputs`).
    pub aux_inputs: &'g [TokenAuxiliaryInput],
    /// What the owners of these pages and units promise about the batched requests
    /// (`owned_rows::batch_owned`).
    pub owned: OwnedStores<'g>,
    /// The totals and the largest and smallest numbers of the batch, from the code that made the
    /// batch (`rows_most::most_of`).
    pub batch_limits: BatchNumbers,
}

/// What the wait brought: the late tokens, the step's fed tokens, and the links with which they are
/// compared.
pub struct LateTokenInputs<'g> {
    /// The late tokens, one run for each batched request.
    pub late_tokens: &'g [RequestInputWords<'g>],
    /// What the leaves say with them, by step and leaf.
    pub env: Ghost<Env>,
    /// The fed tokens of all links of the step, in order.
    pub fed: &'g [FedToken<'g>],
    /// The fed rows of the links.
    pub links: Ghost<Seq<FedTokenInput<'g>>>,
}

/// **`g` is what a record of `batch` on plan `q` is opened for**: `rows_of` before the tokens have
/// arrived.
#[verifier::opaque]
pub open spec fn early_inputs_match<U>(
    s: EarlyInvocationInputs,
    batch: Batch,
    opened: (OpenedPlans<U>, OpenCtx),
    q: int,
    g: CheckedStep,
) -> bool {
    &&& plan_rows(opened, q, g)
    &&& *g.keys == InvocationKeys::Tokens(&batch) && g.pages@ == s.pages@ && g.buffer_part
        == s.buffer_part && *g.words == *s.words && g.aux_inputs@ == s.aux_inputs@ && g.owned
        == s.owned && g.most == s.batch_limits
    &&& g.leaves.runs@ == s.runs@ && g.leaves.env@ == s.env@ && g.fed@.len() == 0 && g.links@.len()
        == 0 && g.feed is None
}

/// **`g` is `g0` with the tokens `x` that arrived.**
#[verifier::opaque]
pub open spec fn came_of(g0: CheckedStep, x: LateTokenInputs, g: CheckedStep) -> bool {
    &&& tokens_came(g0, g) && g.leaves.late@ == x.late_tokens@ && g.leaves.env@ == x.env@ && g.fed@
        == x.fed@ && g.links@ == x.links@
    &&& g.leaves.wf() == g0.leaves.wf() && g.uploads.wf() == g0.uploads.wf()
}

/// What a record is opened for, fact by fact. A caller of `build_open` needs no more of
/// `early_inputs_match`.
pub proof fn lemma_opened_rows<U>(
    s: EarlyInvocationInputs,
    batch: Batch,
    opened: (OpenedPlans<U>, OpenCtx),
    q: int,
    g: CheckedStep,
)
    requires
        early_inputs_match(s, batch, opened, q, g),
    ensures
        plan_rows(opened, q, g),
        *g.keys == InvocationKeys::Tokens(&batch) && g.pages@ == s.pages@ && g.buffer_part
            == s.buffer_part && *g.words == *s.words && g.aux_inputs@ == s.aux_inputs@ && g.owned
            == s.owned && g.most == s.batch_limits,
        g.leaves.runs@ == s.runs@ && g.leaves.env@ == s.env@ && g.feed is None,
{
    reveal(early_inputs_match);
}

/// **With its tokens, an opened record is checked against what `build` would check for the step
/// `s`** (`rows_of`). `g0` is what the record was opened for, `x` what arrived, and `s` the step
/// that would have given all of it.
pub proof fn lemma_came_rows<U>(
    g0: CheckedStep,
    x: LateTokenInputs,
    g: CheckedStep,
    opened: (OpenedPlans<U>, OpenCtx),
    q: int,
    s: StepInvocationInputs,
)
    requires
        plan_rows(opened, q, g0) && came_of(g0, x, g),
        *s.keys == *g.keys && s.pages@ == g.pages@ && s.runs@ == g.leaves.runs@ && s.late@
            == g.leaves.late@ && s.values@ == g.leaves.values@ && s.env@ == g.leaves.env@ && s.fed@
            == g.fed@ && s.links@ == g.links@,
        s.feed == g.feed && s.buffer_part == g.buffer_part && *s.words == *g.words && s.aux_inputs@
            == g.aux_inputs@ && s.owned == g.owned && s.batch_limits == g.most,
    ensures
        rows_of(s, opened, q, g) && plan_rows(opened, q, g),
        g.leaves.late@ == x.late_tokens@ && g.leaves.env@ == x.env@ && g.pages@ == g0.pages@
            && *g.keys == *g0.keys && g.buffer_part == g0.buffer_part && g.feed == g0.feed
            && g.words.den() == g0.words.den() && g.aux_inputs@ == g0.aux_inputs@,
{
    reveal(came_of);
    reveal(tokens_came);
    reveal(rows_of);
}

/// **The fed tokens of `g` are those of its links** (`fed_given`), if that is so for `x`.
/// `close_built` requires it for every such `g`.
pub proof fn lemma_came_link_tokens(g0: CheckedStep, x: LateTokenInputs, g: CheckedStep)
    requires
        came_of(g0, x, g) && g0.feed is None,
        x.fed@.len() == x.links@.len() && forall|i: int|
            0 <= i < x.fed@.len() ==> #[trigger] x.fed@[i] == x.links@[i].token_id,
        forall|i: int|
            0 <= i < x.links@.len() ==> x.env@.contains_pair(
                (#[trigger] x.links@[i]).leaf,
                Outcome::Ok(x.links@[i].means),
            ),
    ensures
        fed_given(g),
{
    reveal(came_of);
    reveal(tokens_came);
    reveal(fed_given);
}

/// **An opened invocation that waits for its tokens.** It has no `Clone`: it is closed or given up,
/// once.
pub struct OpenedInvocation {
    /// The index of its plan, whose block it holds.
    plan: usize,
    record: OpenInvocation,
    batch: Batch,
}

impl OpenedInvocation {
    /// The batch of the record.
    pub closed spec fn spec_opened_batch(self) -> Batch {
        self.batch
    }

    /// The batch of the record.
    pub fn batch(&self) -> (b: &Batch)
        ensures
            *b == self.spec_opened_batch(),
    {
        &self.batch
    }

    /// It was opened for `g0` on plan `q`, on a path whose sides are `p`.
    pub closed spec fn open_for(self, p: KeptSides, q: int, g0: CheckedStep) -> bool {
        &&& 0 <= q < p.0.len() && q < p.1.len() && self.plan == q && *g0.keys
            == InvocationKeys::Tokens(&self.batch) && self.batch.wf()
        &&& p.0[q] matches Some(s) && p.1[q] matches Some(w) && self.record.open_for(s, w, g0)
    }

    /// Its table updates were made against the tables `t`.
    pub closed spec fn open_on(self, g0: CheckedStep, t: TableState) -> bool {
        self.record.open_on(g0, t)
    }

    /// Its block belongs to its plan's side, on a path whose sides are `sides`.
    pub closed spec fn block_belongs_to_side(self, sides: Seq<Option<BlockBuilderPlan>>) -> bool {
        self.plan < sides.len() && (sides[self.plan as int] matches Some(s) && self.record.block_of(
            s,
        ))
    }

    /// `block_belongs_to_side` holds on the path on which the record was opened.
    pub proof fn lemma_goes_home(self, p: KeptSides, q: int, g0: CheckedStep)
        requires
            self.open_for(p, q, g0),
        ensures
            self.block_belongs_to_side(p.0),
    {
        self.record.lemma_block_of(p.0[q]->0, p.1[q]->0, g0);
    }

    /// The index of its plan.
    pub closed spec fn spec_opened_plan(self) -> int {
        self.plan as int
    }
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// Whether a record of plan `plan` can be opened before its tokens have arrived. If not,
    /// `build_open` refuses a step whose tokens have not arrived, and `build` takes it once they
    /// have.
    pub fn can_open_early(&self, plan: usize) -> bool {
        plan < self.covered.sides.len() && match &self.covered.sides[plan] {
            Some(side) => side.takes_late(),
            None => false,
        }
    }

    /// **Plan `q` has its block**: no record holds it. Without this clause, a body that drops the
    /// block of a record that is not submitted would be accepted, and the plan's next record would
    /// need a new block.
    // verus-lint: allow(no-new-open-spec): one case, open to the path's own files
    pub open(super) spec fn has_block(&self, q: int) -> bool {
        0 <= q < self.covered.sides@.len() && (self.covered.sides@[q] matches Some(s)
            && s.has_block())
    }

    /// **Takes back the block `bytes`**, after the last host fill of its record, or from a record
    /// that is refused after it was built. `lent`: the plan that the block belongs to, and where
    /// its tokens end. `None`: it belongs to no plan and is the buffer for the next record of one
    /// request.
    pub(super) fn return_block(&mut self, bytes: Vec<u8>, lent: Option<(usize, ColumnEnds)>)
        requires
            old(self).inv(),
            lent matches Some(x) ==> x.0 < old(self).view().fixed.len() && (old(
                self,
            ).view().fixed[x.0 as int] matches Some(s) && s.block_of(bytes@, x.1)),
        ensures
            final(self).view() == old(self).view() && final(self).startup == old(self).startup
                && final(self).table == old(self).table && final(self).inv(),
            lent matches Some(x) ==> final(self).has_block(x.0 as int),
    {
        let ghost q = *self;
        match lent {
            Some((plan, ends)) => {
                proof {
                    self.lemma_side(plan as int);
                }
                if let Some(side) = &mut self.covered.sides[plan] {
                    side.return_block(bytes, ends);
                }
                proof {
                    q.lemma_side_back(self, plan as int);
                }
            },
            None => {
                self.scratch_block = bytes;
                proof {
                    q.lemma_lent(self);
                }
            },
        }
    }

    /// **Takes back the block of a record that was built and is not submitted**: nothing of it was
    /// sent.
    pub fn give_back(&mut self, c: CheckedStepInvocations)
        requires
            old(self).inv() && block_belongs_to_side(c.record(), old(self).view().fixed),
        ensures
            final(self).view() == old(self).view() && final(self).startup() == old(self).startup()
                && final(self).table() == old(self).table() && final(self).inv(),
            c.record().lent() matches Some(x) ==> final(self).has_block(x.0 as int),
    {
        let (bytes, lent) = c.into_block();
        self.return_block(bytes, lent);
    }

    /// Takes back the block of a record that never got its tokens.
    fn return_opened_block(&mut self, record: OpenInvocation, plan: usize)
        requires
            old(self).inv() && plan < old(self).view().fixed.len() && (old(
                self,
            ).view().fixed[plan as int] matches Some(s) && record.block_of(s)),
        ensures
            final(self).view() == old(self).view() && final(self).startup == old(self).startup
                && final(self).table == old(self).table && final(self).inv(),
            final(self).has_block(plan as int),
    {
        let ghost q = *self;
        proof {
            self.lemma_side(plan as int);
        }
        if let Some(side) = &mut self.covered.sides[plan] {
            record.return_unused_block(side);
        }
        proof {
            q.lemma_side_back(self, plan as int);
        }
    }

    /// When a side gets its block back, the path's view is unchanged and its invariant holds.
    proof fn lemma_side_back(&self, now: &Self, plan: int)
        requires
            self.inv() && *now == (PathParts { covered: now.covered, ..*self }) && now.covered.marks
                == self.covered.marks,
            0 <= plan < self.covered.sides@.len() && now.covered.sides@.len()
                == self.covered.sides@.len(),
            forall|i: int|
                0 <= i < now.covered.sides@.len() && i != plan ==> #[trigger] now.covered.sides@[i]
                    == self.covered.sides@[i],
            self.covered.sides@[plan] matches Some(s) && now.covered.sides@[plan] matches Some(t)
                && s.back_at(&t),
        ensures
            now@ == self@ && now.inv() && now.has_block(plan),
    {
        self.lemma_side(plan);
        let (ks, plans, ws) = (
            self.view().opened.1.raw.contracts@,
            self.view().opened.0.spec_plans(),
            self.view().writers,
        );
        let (s, t, p) = (self.covered.sides@[plan]->0, now.covered.sides@[plan]->0, plans[plan]);
        assert(side_right(ks, plans, ws, self.covered.sides@, plan));
        s.lemma_back(
            &t,
            ws[plan]->0,
            (
                p.spec_table_places(),
                p.spec_plan_entry_facts(),
                p.spec_params()->0.names,
                (ks, p.spec_uploads()),
            ),
        );
        assert(side_right(ks, plans, ws, now.covered.sides@, plan));
        self.lemma_side_wrote(now, plan);
        self.lemma_lent(now);
    }

    /// The side that the path keeps for plan `plan` belongs to that plan (`side_right`).
    proof fn lemma_side(&self, plan: int)
        requires
            self.inv() && 0 <= plan,
        ensures
            self.view().writers == self.writers@ && self.view().fixed == fixed_of(
                self.covered.sides@,
            ),
            plan < self.covered.sides@.len() ==> side_right(
                self.view().opened.1.raw.contracts@,
                self.view().opened.0.spec_plans(),
                self.writers@,
                self.covered.sides@,
                plan,
            ),
    {
        reveal(PathParts::view);
        reveal(sides_match_plans);
    }

    /// **What the side of plan `plan` asks fits the plan that its writer writes** (`asks_fit`), for
    /// the session, which shows what the plan's facts tie to a store.
    pub proof fn lemma_ties_fit(&self, plan: int)
        requires
            self.inv() && 0 <= plan < self.view().kept_sides().0.len()
                && self.view().kept_sides().0[plan] is Some,
        ensures
            ({
                let p = self.view().kept_sides();
                plan < p.1.len() && p.1[plan] is Some && asks_fit(
                    p.0[plan]->0.plan.asks,
                    p.1[plan]->0,
                )
            }),
    {
        self.lemma_side(plan);
        let (o, side) = (self.view().opened, self.covered.sides@[plan]->0);
        let po = o.0.spec_plans()[plan];
        side.lemma_asks_fit(
            self.writers@[plan]->0,
            (
                po.spec_table_places(),
                po.spec_plan_entry_facts(),
                po.spec_params()->0.names,
                (o.1.raw.contracts@, po.spec_uploads()),
            ),
        );
    }

    /// What the session proves about a step's values (`runs_match_leaves`,
    /// `late_tokens_match_leaves`) is what the plan's side requires.
    pub(super) proof fn lemma_numbers(&self, plan: int, g: CheckedStep)
        requires
            0 <= plan < self.covered.sides@.len() && plan < self.writers@.len(),
        ensures
            self.covered.sides@[plan] matches Some(s) ==> (self.writers@[plan] matches Some(w) ==> {
                &&& runs_match_leaves(self.view().kept_sides(), plan, g) ==> input_runs_shown(
                    s.fixed(),
                    w,
                    g,
                )
                &&& late_tokens_match_leaves(self.view().kept_sides(), plan, g)
                    ==> late_tokens_given(s.fixed(), w, g)
            }),
    {
        reveal(PathParts::view);
        reveal(runs_match_leaves);
        reveal(late_tokens_match_leaves);
    }

    /// After one side wrote half of a record, every side still belongs to its plan, and the fixed
    /// part of every side is unchanged.
    proof fn lemma_side_wrote(&self, now: &Self, plan: int)
        requires
            self.inv() && now.covered.marks.ok() && now.covered.sides@.len()
                == self.covered.sides@.len(),
            forall|i: int|
                0 <= i < now.covered.sides@.len() && i != plan ==> #[trigger] now.covered.sides@[i]
                    == self.covered.sides@[i],
            now.covered.sides@ == self.covered.sides@ || {
                &&& 0 <= plan < now.covered.sides@.len()
                &&& side_right(
                    self.view().opened.1.raw.contracts@,
                    self.view().opened.0.spec_plans(),
                    self.view().writers,
                    now.covered.sides@,
                    plan,
                )
                &&& self.covered.sides@[plan] matches Some(s)
                    && now.covered.sides@[plan] matches Some(t) && t.fixed() == s.fixed()
            },
        ensures
            sides_right(self.view().opened, self.view().writers, now.covered) && fixed_of(
                now.covered.sides@,
            ) == fixed_of(self.covered.sides@),
    {
        reveal(sides_match_plans);
        let (ks, plans, ws) = (
            self.view().opened.1.raw.contracts@,
            self.view().opened.0.spec_plans(),
            self.view().writers,
        );
        assert forall|q: int| 0 <= q < now.covered.sides@.len() implies #[trigger] side_right(
            ks,
            plans,
            ws,
            now.covered.sides@,
            q,
        ) by {
            assert(side_right(ks, plans, ws, self.covered.sides@, q));
        }
        if now.covered.sides@ != self.covered.sides@ {
            lemma_fixed_stays(self.covered.sides@, now.covered.sides@, plan);
        }
    }

    /// **Builds the first half of the record of `batch`** on plan `plan`, for which the step gives
    /// `s`: written and checked, except for the tokens that have not arrived, against the block
    /// tables as last submitted. `Err`: the step does not fit the plan, a token is missing on a
    /// plan that takes none late, or the path has ended. The error returns the batch.
    pub fn build_open(&mut self, batch: Batch, s: &EarlyInvocationInputs<'_>, plan: usize) -> (r:
        Result<OpenedInvocation, (StepInvocationsFault, Batch)>)
        requires
            old(self).inv(),
            plan < old(self).view().opened.0.spec_plans().len() && batch.wf() && batch_owned(
                batch,
                s.pages@,
                s.words.den(),
                s.owned,
            ) && most_of(s.batch_limits, batch),
            old(self).table() matches Some(t) ==> t.agrees(s.pages@),
            forall|g0: CheckedStep| #[trigger]
                early_inputs_match(*s, batch, old(self).view().opened, plan as int, g0)
                    ==> runs_match_leaves(old(self).view().kept_sides(), plan as int, g0),
        ensures
            final(self).view() == old(self).view() && final(self).startup() == old(self).startup()
                && final(self).table() == old(self).table() && final(self).inv(),
            r matches Err(e) ==> e.1 == batch && (old(self).has_block(plan as int)
                ==> final(self).has_block(plan as int)),
            r matches Ok(o) ==> o.spec_opened_batch() == batch && exists|g0: CheckedStep|
             #[trigger]
                early_inputs_match(*s, batch, old(self).view().opened, plan as int, g0)
                    && o.open_for(old(self).view().kept_sides(), plan as int, g0) && (old(
                    self,
                ).table() matches Some(t) && o.open_on(g0, t)),
    {
        let ghost (q, p0) = (*self, self.view());
        proof {
            self.lemma_view_opened();
            lemma_plan_side(p0, self.startup.served().d(), self.takes@, plan as int);
            self.lemma_side(plan as int);
            reveal(table_kept);
        }
        let table_state = match &self.table {
            Some(t) => t,
            None => return Err((StepInvocationsFault::NoTable, batch)),
        };
        let (opened, data) = (
            self.startup.plans().plan(plan),
            &self.startup.deployment().data().plans[plan],
        );
        let (w, params) = match (&self.writers[plan], opened.params()) {
            (Some(w), Some(p)) => (w, p),
            _ => return Err((StepInvocationsFault::NoTable, batch)),
        };
        if plan >= self.covered.sides.len() {
            return Err((StepInvocationsFault::Unmet(StepFault::Unopened), batch));
        }
        let leaves = LeafInputs {
            facts: data.entry.as_slice(),
            opened: opened.plan_entry_facts(),
            at: self.takes[plan].leaves.as_slice(),
            runs: s.runs,
            late: &[],
            values: &[],
            env: s.env,
            cx: Ghost(opened.spec_plan_entry_facts().cx()),
        };
        let keys = InvocationKeys::Tokens(&batch);
        let g = CheckedStep {
            places: opened.table_places(),
            params,
            ranges: data.frame.params.as_slice(),
            leaves: &leaves,
            uploads: BlockUploads {
                contracts: self.startup.deployment().data().contracts.as_slice(),
                list: opened.uploads(),
            },
            fed: &[],
            links: Ghost(Seq::empty()),
            feed: None,
            keys: &keys,
            buffer_part: s.buffer_part,
            pages: s.pages,
            words: s.words,
            aux_inputs: s.aux_inputs,
            owned: s.owned,
            most: s.batch_limits,
        };
        let ghost g0 = g;
        proof {
            assert(leaves.wf()) by {
                reveal(LeafInputs::wf);
            }
            assert(g.owned_right()) by {
                reveal(CheckedStep::owned_right);
            }
            assert(early_inputs_match(*s, batch, p0.opened, plan as int, g)) by {
                reveal(early_inputs_match);
            }
            self.lemma_numbers(plan as int, g);
        }
        let made = match &mut self.covered.sides[plan] {
            Some(side) => open_written_record(&g, w, side, &mut self.covered.marks, table_state),
            None => Err(StepInvocationsFault::Unmet(StepFault::Unopened)),
        };
        proof {
            if q.covered.sides@[plan as int] is None {
                assert(self.covered.sides@ =~= q.covered.sides@);
            } else {
                assert(side_right(
                    p0.opened.1.raw.contracts@,
                    p0.opened.0.spec_plans(),
                    p0.writers,
                    self.covered.sides@,
                    plan as int,
                ));
            }
            q.lemma_side_wrote(self, plan as int);
        }
        match made {
            Ok(record) => {
                proof {
                    q.lemma_lent(self);
                }
                Ok(OpenedInvocation { plan, record, batch })
            },
            Err(why) => {
                // A record that is refused here is built again after the wait, so nothing else
                // would count this refusal.
                self.covered.count(false);
                proof {
                    q.lemma_lent(self);
                }
                Err((why, batch))
            },
        }
    }

    /// **Builds the second half**: adds the tokens `x` that arrived to `o`. It returns what `build`
    /// returns for `g0`, for which `o` was opened, with those tokens. `Err`: a token did not arrive
    /// or is outside what the plan takes, or the path has ended meanwhile. The batch is returned in
    /// either case.
    pub fn close_built(
        &mut self,
        o: OpenedInvocation,
        plan: usize,
        x: &LateTokenInputs<'_>,
        Ghost(g0): Ghost<CheckedStep<'_>>,
    ) -> (r: (Result<CheckedStepInvocations, StepInvocationsFault>, Batch))
        requires
            old(self).inv() && plan < old(self).view().opened.0.spec_plans().len(),
            o.open_for(old(self).view().kept_sides(), plan as int, g0) && plan_rows(
                old(self).view().opened,
                plan as int,
                g0,
            ),
            old(self).table() matches Some(t) ==> o.open_on(g0, t),
            env_grows(g0.leaves.env@, x.env@) && runs_match_leaves(
                old(self).view().kept_sides(),
                plan as int,
                g0,
            ),
            forall|g: CheckedStep| #[trigger]
                came_of(g0, *x, g) ==> late_tokens_match_leaves(
                    old(self).view().kept_sides(),
                    plan as int,
                    g,
                ),
            forall|g: CheckedStep| #[trigger] came_of(g0, *x, g) ==> fed_given(g),
        ensures
            final(self).view() == old(self).view() && final(self).startup() == old(self).startup()
                && final(self).table() == old(self).table() && final(self).inv(),
            r.1 == o.spec_opened_batch(),
            r.0 is Err ==> final(self).has_block(plan as int),
            r.0 is Ok ==> exists|g: CheckedStep| #[trigger]
                came_of(g0, *x, g) && build_asks(old(self).view(), g, plan as int) && build_gives(
                    (old(self).view(), final(self).view()),
                    (old(self).table(), final(self).table()),
                    g,
                    r.0,
                ),
    {
        let ghost (q, p0) = (*self, self.view());
        let (record, batch) = (o.record, o.batch);
        proof {
            self.lemma_view_opened();
            lemma_plan_side(p0, self.startup.served().d(), self.takes@, plan as int);
            self.lemma_side(plan as int);
            reveal(table_kept);
        }
        let ghost leaves = LeafInputs { late: x.late_tokens, env: x.env, ..*g0.leaves };
        let ghost g = CheckedStep { leaves: &leaves, fed: x.fed, links: x.links, ..g0 };
        proof {
            assert(leaves.wf() == g0.leaves.wf()) by {
                reveal(LeafInputs::wf);
            }
            assert(tokens_came(g0, g)) by {
                reveal(tokens_came);
            }
            assert(came_of(g0, *x, g)) by {
                reveal(came_of);
            }
            self.lemma_numbers(plan as int, g);
            assert(runs_match_leaves(p0.kept_sides(), plan as int, g)) by {
                reveal(runs_match_leaves);
                let (sides, ws) = p0.kept_sides();
                if plan < sides.len() && plan < ws.len() && sides[plan as int] is Some
                    && ws[plan as int] is Some {
                    let (side, p) = (
                        self.covered.sides@[plan as int]->0,
                        p0.opened.0.spec_plans()[plan as int],
                    );
                    assert(sides[plan as int] == Some(side.fixed()));
                    side.lemma_asks_fit(
                        ws[plan as int]->0,
                        (
                            p.spec_table_places(),
                            p.spec_plan_entry_facts(),
                            p.spec_params()->0.names,
                            (p0.opened.1.raw.contracts@, p.spec_uploads()),
                        ),
                    );
                    lemma_runs_came(sides[plan as int]->0, ws[plan as int]->0, g0, g);
                }
            }
            assert(g.keys.wf());
        }
        proof {
            o.lemma_goes_home(p0.kept_sides(), plan as int, g0);
        }
        if self.table.is_none() || self.writers[plan].is_none()
            || self.covered.sides[plan].is_none() {
            self.return_opened_block(record, plan);
            return (Err(StepInvocationsFault::NoTable), batch);
        }
        let ghost t = self.table->0;
        let opened = self.startup.plans().plan(plan);
        let uploads = BlockUploads {
            contracts: self.startup.deployment().data().contracts.as_slice(),
            list: opened.uploads(),
        };
        let came = CloseBlockInputs {
            places: opened.table_places(),
            batch: &batch,
            token_ids: x.late_tokens,
            fed: x.fed,
            uploads,
        };
        let made = match (&self.writers[plan], &mut self.covered.sides[plan]) {
            (Some(w), Some(side)) => close_written_record(
                record,
                w,
                side,
                &came,
                plan,
                Ghost((g0, g)),
                Ghost(t),
            ),
            _ => {
                proof {
                    assert(false);
                }
                return (Err(StepInvocationsFault::NoTable), batch);
            },
        };
        self.covered.count(made.is_ok());
        proof {
            q.lemma_side_wrote(self, plan as int);
        }
        let r = made;
        proof {
            q.lemma_lent(self);
            if r is Ok {
                assert(block_belongs_to_side(r->Ok_0.record(), p0.fixed));
            }
            assert(build_gives((p0, self.view()), (q.table(), self.table()), g, r)) by {
                reveal(build_gives);
            }
        }
        (r, batch)
    }

    /// **Gives up an opened record**, because a request left the batch or the wait failed. The plan
    /// has its block again, and the batch is returned. It requires nothing of the block tables, so
    /// it may also be called after a wait that ended the path.
    pub fn discard_opened_record(&mut self, o: OpenedInvocation) -> (r: Batch)
        requires
            old(self).inv() && o.block_belongs_to_side(old(self).view().fixed),
        ensures
            final(self).view() == old(self).view() && final(self).startup() == old(self).startup()
                && final(self).table() == old(self).table() && final(self).inv(),
            r == o.spec_opened_batch() && final(self).has_block(o.spec_opened_plan()),
    {
        let (plan, record, batch) = (o.plan, o.record, o.batch);
        self.return_opened_block(record, plan);
        batch
    }
}

} // verus!
