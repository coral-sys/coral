//! **A step's checked record, built in its plan's own block** ([`PathParts::build`]). Nothing is
//! submitted.
//!
//! The caller gives what depends on the step ([`StepInvocationInputs`]). The path itself adds what
//! the plan says: where each table and each leaf lies, and what the parameters count. So no caller
//! can give another plan's (`rows_of`).
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::{lemma_opened_plan, opened_ok, plan_ok, OpenCtx};
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use crate::session::path::calls::{build_asks, build_gives};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::{lemma_state, path_state, table_kept, writers_right};
#[cfg(verus_keep_ghost)]
use crate::session::path::prepare::{lemma_plan_ready, plan_ready, ready_for};
#[cfg(verus_keep_ghost)]
use crate::session::path::take::PlanTakes;
#[cfg(verus_keep_ghost)]
use crate::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use crate::session::path::covered::{
    fixed_of, lemma_fixed_stays, side_right, sides_match_plans, sides_right,
};
use crate::session::path::PathParts;
use coral_runtime_table_checks::staged_facts::record_cells::BatchPages;
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
use coral_runtime_table_checks::staged_facts::last_record::build_one_request_record;
use coral_runtime_table_checks::staged_facts::record_build::build_written_record;
use coral_runtime_table_checks::staged_facts::record_feed::TokenFeed;
use coral_runtime_table_checks::staged_facts::record_group::{
    CheckedStepInvocations, FedTokenInput, StepInvocationsFault, CheckedStep,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::step::block_belongs_to_side;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::owned_rows::OwnedStores;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::owned_rows::batch_owned;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::rows_most::most_of;
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use coral_runtime_table_checks::staged_facts::written::rows_give::StepFault;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_leaves::leaf_reads_at;
use coral_runtime_table_checks::staged_facts::record_aux_inputs::TokenAuxiliaryInput;
use coral_runtime_table_checks::staged_facts::record_leaves::LeafInputs;
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUploads;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_uploads::{uploads_opened, uploads_ordered};
use coral_runtime_session_tables::lineage::FedToken;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::model::eval::Env;
use vstd::prelude::*;

verus! {

/// What a step gives for its record: `CheckedStep` without the plan's part.
pub struct StepInvocationInputs<'g> {
    /// The batch tokens, or the one request of the record.
    pub keys: &'g InvocationKeys<'g>,
    /// For each store of pages, in the order of the tables: the pages of each batched request, in
    /// order.
    pub pages: &'g [BatchPages<'g>],
    /// For a record of tokens: by batched request and client input of the plan
    /// (`PathParts::inputs`), the values of that input, one per step or one per output.
    pub runs: &'g [RequestInputWords<'g>],
    /// The same for the input whose tokens come late, one run per batched request. Empty for a plan
    /// without such an input.
    pub late: &'g [RequestInputWords<'g>],
    /// For a record of one request: its values, one by one.
    pub values: &'g [LeafValue],
    /// What all of these say, by step and leaf.
    pub env: Ghost<Env>,
    /// The fed tokens of all links of the step, in order.
    pub fed: &'g [FedToken<'g>],
    /// The fed rows of the links, with which `fed` and the values are compared (`fed_given`).
    pub links: Ghost<Seq<FedTokenInput<'g>>>,
    /// Which batch tokens take their token ID on the GPU, and the steps of the outputs kept there.
    /// `None` for a plan without a feed table; a plan with one refuses `None`.
    pub feed: Option<TokenFeed<'g>>,
    /// The buffer part of the record's request, for a plan with a parameter for it.
    pub buffer_part: u32,
    /// What each store that keeps a value for a request said of the batched requests.
    pub words: &'g UnitWordsByStore,
    /// For each batch token, the auxiliary input that it reads and the group with which it is
    /// computed. Empty in a session without a kind of auxiliary input.
    pub aux_inputs: &'g [TokenAuxiliaryInput],
    /// What the owners of these pages and units promise about the batched requests
    /// (`owned_rows::batch_owned`).
    pub owned: OwnedStores<'g>,
    /// The totals and the largest and smallest numbers of the batch, from the code that made the
    /// batch (`rows_most::most_of`). Not read for a record of one request.
    pub batch_limits: BatchNumbers,
}

/// **The owners' promise holds for the step's batched requests** (`owned_rows::batch_owned`), **and
/// `most` belongs to this batch** (`rows_most::most_of`), for a record of tokens. The session
/// proves the first from its request slots, and the second when it makes the batch.
#[verifier::opaque]
pub open spec fn step_owned(s: StepInvocationInputs) -> bool {
    *s.keys matches InvocationKeys::Tokens(batch) ==> batch_owned(
        *batch,
        s.pages@,
        s.words.den(),
        s.owned,
    ) && most_of(s.batch_limits, *batch)
}

/// **The part of `g` that plan `q` determines**, as `opened` has it: the opened plans, and what
/// they were opened from. The leaves are well formed, which fixes their codecs, and each listed
/// leaf place belongs to a client leaf of this plan. The uploads are those that verified startup
/// kept for this plan, and the contracts that state their facts are the deployment's.
// verus-lint: allow(no-new-open-spec): the plan's half of `rows_of`, which every use of it reads as stated
pub open spec fn plan_rows<U>(opened: (OpenedPlans<U>, OpenCtx), q: int, g: CheckedStep) -> bool {
    let (p, data) = (opened.0.spec_plans()[q], opened.1.raw.plans@[q]);
    &&& *g.places == p.spec_table_places() && p.spec_params() == Some(*g.params) && g.ranges@
        == data.frame.params@
    &&& *g.leaves.opened == p.spec_plan_entry_facts() && g.leaves.facts@ == data.entry@
        && g.leaves.wf()
    &&& g.uploads.contracts@ == opened.1.raw.contracts@ && g.uploads.list@ == p.spec_uploads()
        && g.uploads.wf()
}

/// **`g` is what a record of plan `q` is checked against**: what the step gives, `s`, and what the
/// plan says (`plan_rows`).
#[verifier::opaque]
pub open spec fn rows_of<U>(
    s: StepInvocationInputs,
    opened: (OpenedPlans<U>, OpenCtx),
    q: int,
    g: CheckedStep,
) -> bool {
    &&& plan_rows(opened, q, g)
    &&& *g.keys == *s.keys && g.pages@ == s.pages@ && g.buffer_part == s.buffer_part
    &&& g.leaves.runs@ == s.runs@ && g.leaves.late@ == s.late@ && g.leaves.values@ == s.values@
        && g.leaves.env@ == s.env@ && g.fed@ == s.fed@ && g.links@ == s.links@ && g.feed == s.feed
        && *g.words == *s.words && g.aux_inputs@ == s.aux_inputs@ && g.owned == s.owned && g.most
        == s.batch_limits
}

/// Control: the places of another plan, `other`, are refused for plan `q` if they differ, whatever
/// else is right.
proof fn lemma_other_places_refused<U>(
    s: StepInvocationInputs,
    opened: (OpenedPlans<U>, OpenCtx),
    q: int,
    other: int,
    g: CheckedStep,
)
    requires
        *g.places == opened.0.spec_plans()[other].spec_table_places()
            && opened.0.spec_plans()[other].spec_table_places()
            != opened.0.spec_plans()[q].spec_table_places(),
    ensures
        !rows_of(s, opened, q, g),
{
    reveal(rows_of);
}

/// What startup found for plan `q`, in the form in which `build` gives it to the record check.
pub(super) proof fn lemma_plan_side<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    takes: Seq<PlanTakes>,
    q: int,
)
    requires
        path_state(p, d),
        ready_for(p, takes),
        0 <= q < p.opened.0.spec_plans().len(),
    ensures
        q < p.opened.1.raw.plans@.len() && p.writers.len() == p.opened.1.raw.plans@.len() && q
            < takes.len(),
        ({
            let (po, facts) = (p.opened.0.spec_plans()[q], p.opened.1.raw.plans@[q].entry@);
            &&& po.spec_plan_entry_facts().wf() && po.spec_plan_entry_facts().facts() == facts
            &&& p.writers[q] matches Some(w) ==> w.for_plan(po.spec_table_places(), facts)
            &&& po.spec_params() is Some ==> uploads_ordered(
                p.opened.1.raw.contracts@,
                po.spec_uploads(),
            )
            &&& forall|i: int|
                0 <= i < takes[q].leaves@.len() ==> #[trigger] leaf_reads_at(
                    facts,
                    po.spec_plan_entry_facts().kinds(),
                    takes[q].leaves@[i].1 as int,
                    takes[q].leaves@[i].0,
                )
        }),
{
    lemma_state(p, d);
    reveal(opened_ok);
    lemma_opened_plan::<B, K>(p.opened.0, p.opened.1, p.host.0, q);
    reveal(plan_ok);
    reveal(uploads_opened);
    reveal(writers_right);
    lemma_plan_ready(p, takes, q);
    reveal(plan_ready);
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// **Lending the path's memory changes nothing that a proof reads**: `now` is `self` with other
    /// blocks and another scratch memory for the record check.
    pub(super) proof fn lemma_lent(&self, now: &Self)
        requires
            self.inv(),
            *now == (PathParts {
                scratch_block: now.scratch_block,
                scratch_facts: now.scratch_facts,
                covered: now.covered,
                ..*self
            }),
            sides_right(self@.opened, self@.writers, now.covered) && fixed_of(now.covered.sides@)
                == fixed_of(self.covered.sides@),
        ensures
            now@ == self@ && now.startup() == self.startup() && now.table() == self.table()
                && now.inv(),
    {
        reveal(PathParts::view);
    }

    /// **After a refusal no plan has lost its block**: each that had it still has it. `now` is the
    /// path after the call. A body that drops a block would leave the plan's next step without
    /// memory, and no other clause excludes that. It says nothing of the buffer for a record of one
    /// request, which grows again when it is needed.
    pub closed spec fn blocks_back(&self, now: &Self) -> bool {
        forall|q: int| #[trigger] self.has_block(q) ==> now.has_block(q)
    }

    /// **Writes and checks the record of the step `s`** for plan `plan`, against the block tables
    /// as last submitted. Nothing is submitted, so a refusal, or a step that is dropped, leaves the
    /// path's view as it was. `NoTable` is also the answer for a path that has ended and for a plan
    /// whose records run no step.
    ///
    /// The contract does not say `*final(self) == *old(self)`: a checked record takes the plan's
    /// block with it, and the block returns once the record was submitted.
    pub fn build(&mut self, s: &StepInvocationInputs<'_>, plan: usize) -> (r: Result<
        CheckedStepInvocations,
        StepInvocationsFault,
    >)
        requires
            old(self).inv(),
            plan < old(self).view().opened.0.spec_plans().len(),
            forall|g: CheckedStep| #[trigger]
                rows_of(*s, old(self).view().opened, plan as int, g) ==> build_asks(
                    old(self).view(),
                    g,
                    plan as int,
                ),
            step_owned(*s),
            // Pages with the number of an earlier list are that list's pages, since one issuer gave
            // both numbers.
            old(self).table() matches Some(t) ==> t.agrees(s.pages@),
        ensures
            final(self).view() == old(self).view() && final(self).startup() == old(self).startup()
                && final(self).table() == old(self).table(),
            final(self).inv(),
            r is Err ==> old(self).blocks_back(final(self)),
            r is Ok ==> exists|g: CheckedStep| #[trigger]
                rows_of(*s, old(self).view().opened, plan as int, g) && build_asks(
                    old(self).view(),
                    g,
                    plan as int,
                ) && build_gives(
                    (old(self).view(), final(self).view()),
                    (old(self).table(), final(self).table()),
                    g,
                    r,
                ),
    {
        let ghost (q, p0) = (*self, self.view());
        proof {
            self.lemma_view_opened();
            lemma_plan_side(p0, self.startup.served().d(), self.takes@, plan as int);
            reveal(table_kept);
            assert(p0.writers == self.writers@) by {
                reveal(PathParts::view);
            }
        }
        let table_state = match &self.table {
            Some(t) => t,
            None => return Err(StepInvocationsFault::NoTable),
        };
        let (opened, data) = (
            self.startup.plans().plan(plan),
            &self.startup.deployment().data().plans[plan],
        );
        let (w, params) = match (&self.writers[plan], opened.params()) {
            (Some(w), Some(p)) => (w, p),
            _ => return Err(StepInvocationsFault::NoTable),
        };
        let leaves = LeafInputs {
            facts: data.entry.as_slice(),
            opened: opened.plan_entry_facts(),
            at: self.takes[plan].leaves.as_slice(),
            runs: s.runs,
            late: s.late,
            values: s.values,
            env: s.env,
            cx: Ghost(opened.spec_plan_entry_facts().cx()),
        };
        let places = opened.table_places();
        let g = CheckedStep {
            places,
            params,
            ranges: data.frame.params.as_slice(),
            leaves: &leaves,
            uploads: BlockUploads {
                contracts: self.startup.deployment().data().contracts.as_slice(),
                list: opened.uploads(),
            },
            fed: s.fed,
            links: s.links,
            feed: s.feed,
            keys: s.keys,
            buffer_part: s.buffer_part,
            pages: s.pages,
            words: s.words,
            aux_inputs: s.aux_inputs,
            owned: s.owned,
            most: s.batch_limits,
        };
        proof {
            assert(leaves.wf()) by {
                reveal(LeafInputs::wf);
            }
            assert(rows_of(*s, p0.opened, plan as int, g)) by {
                reveal(rows_of);
            }
            assert(g.owned_right()) by {
                reveal(step_owned);
                reveal(CheckedStep::owned_right);
            }
            assert(build_asks(p0, g, plan as int));
        }
        // The batch tokens are written into the plan's own block, and no word of it is read back: a
        // step that does not fit its plan is refused by the question that it fails. A record of one
        // request, which no served plan has, is written by the plain writer and then checked.
        let r = match s.keys {
            InvocationKeys::Tokens(_) => {
                proof {
                    reveal(sides_match_plans);
                    reveal(rows_of);
                    if plan < self.covered.sides@.len() {
                        assert(side_right(
                            p0.opened.1.raw.contracts@,
                            p0.opened.0.spec_plans(),
                            p0.writers,
                            self.covered.sides@,
                            plan as int,
                        ));
                        self.lemma_numbers(plan as int, g);
                    }
                }
                let ghost sides0 = self.covered.sides@;
                let made = if plan < self.covered.sides.len() {
                    match &mut self.covered.sides[plan] {
                        Some(side) => build_written_record(
                            &g,
                            w,
                            side,
                            &mut self.covered.marks,
                            plan,
                            table_state,
                        ),
                        None => Err(StepInvocationsFault::Unmet(StepFault::Unopened)),
                    }
                } else {
                    Err(StepInvocationsFault::Unmet(StepFault::Unopened))
                };
                self.covered.count(made.is_ok());
                proof {
                    assert(sides_right(p0.opened, p0.writers, self.covered)) by {
                        assert forall|q: int|
                            0 <= q < self.covered.sides@.len() implies #[trigger] side_right(
                            p0.opened.1.raw.contracts@,
                            p0.opened.0.spec_plans(),
                            p0.writers,
                            self.covered.sides@,
                            q,
                        ) by {
                            assert(side_right(
                                p0.opened.1.raw.contracts@,
                                p0.opened.0.spec_plans(),
                                p0.writers,
                                sides0,
                                q,
                            ));
                        }
                    }
                    assert(fixed_of(self.covered.sides@) == fixed_of(sides0)) by {
                        if plan < sides0.len() && sides0[plan as int] is Some {
                            lemma_fixed_stays(sides0, self.covered.sides@, plan as int);
                        }
                    }
                    assert(p0.fixed == fixed_of(sides0)) by {
                        reveal(PathParts::view);
                    }
                    if made is Err {
                        assert forall|x: int| #[trigger] q.has_block(x) implies self.has_block(
                            x,
                        ) by {
                            assert(x != plan ==> self.covered.sides@[x] == sides0[x]);
                            assert(sides0[x] is Some && self.covered.sides@[x] is Some);
                        }
                    }
                    if made is Ok {
                        assert(p0.fixed[plan as int] == Some(sides0[plan as int]->0.fixed()));
                        assert(block_belongs_to_side(made->Ok_0.record(), p0.fixed));
                    }
                }
                made
            },
            InvocationKeys::Last(_) => {
                let mut block: Vec<u8> = Vec::new();
                core::mem::swap(&mut block, &mut self.scratch_block);
                let made = build_one_request_record(
                    &g,
                    w,
                    block,
                    table_state,
                    &mut self.scratch_facts,
                );
                assert(self.covered == q.covered);
                match made {
                    Ok(c) => Ok(c),
                    Err((why, back)) => {
                        self.scratch_block = back;
                        Err(why)
                    },
                }
            },
        };
        proof {
            q.lemma_lent(self);
            assert(build_gives((p0, self.view()), (q.table(), self.table()), g, r)) by {
                reveal(build_gives);
            }
        }
        r
    }
}

} // verus!
