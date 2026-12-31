//! **Who has the units of the library's own stores**, decided once as a session opens: the request
//! slots or the stores themselves, and what a session asks beside the second kind.
use super::*;

#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::served::serves_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::keeps_none;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::Use;
use coral_plan_units::key_plans::PlanStages;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StageId;
use super::super::submit::parts::serves_rows;

verus! {

/// **Where what a request keeps from step to step lies, and who gives it a place there**, in the
/// library's own stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StateStorage {
    /// Nowhere: no plan has such a store.
    NoStore,
    /// In units that the request slots give: every store handed its units over
    /// (`StoresWithHistories::request_slot_units`).
    RequestSlots {
        /// How many units there are, unit 0 included.
        unit_count: usize,
        /// The most units that a plan writes for one batched request.
        most_per_request: usize,
        /// How many units a record may take beside the one of each request.
        spare: usize,
    },
    /// In units that each store gives itself, for each batch (`RequestStore::actions`).
    StoreManaged,
}

impl StateStorage {
    /// The units that the request slots have, for `EngineHandle::open`.
    pub(super) fn of_request_slots(self) -> (u: Option<(usize, usize, usize)>)
        ensures
            u is Some == self is RequestSlots,
            u matches Some(u) ==> self == (StateStorage::RequestSlots {
                unit_count: u.0,
                most_per_request: u.1,
                spare: u.2,
            }),
    {
        match self {
            StateStorage::RequestSlots { unit_count, most_per_request, spare } => Some(
                (unit_count, most_per_request, spare),
            ),
            StateStorage::NoStore | StateStorage::StoreManaged => None,
        }
    }
}

/// **What a session knows of its stores `own` from `a`**, for so many request slots. Unless the
/// stores manage their units, they follow those of the request slots, which hold nothing yet.
// verus-lint: allow(no-new-open-spec): one case split that three contracts of the opening repeat
pub(super) open spec fn storage_right<S: RequestStores>(
    own: StoresWithHistories<S>,
    a: StateStorage,
    request_slots: usize,
) -> bool {
    &&& request_slots > 0
    &&& (a is NoStore) == !own.some_plan_has_a_store()
    &&& a matches StateStorage::RequestSlots { unit_count, .. } ==> unit_count > 0
    &&& !(a is StoreManaged) ==> own.follows(|c: StoreCell| None)
}

/// Which plans run steps of requests, by plan.
pub(super) fn plans_that_run<U>(plans: (&OpenedPlans<U>, usize)) -> (runs: Vec<bool>)
    requires
        plans.1 == plans.0.spec_plans().len(),
{
    let mut runs: Vec<bool> = Vec::new();
    while runs.len() < plans.1
        invariant
            runs@.len() <= plans.1 == plans.0.spec_plans().len(),
        decreases plans.1 - runs@.len(),
    {
        let run =
            matches!(plans.0.plan(runs.len()).plan_invocation_kind(), InvocationKind::Tokens | InvocationKind::TakesInput | InvocationKind::RunsStep);
        runs.push(run);
    }
    runs
}

/// **No plan only proposes tokens where the answers are blocks that rounds write.**
// verus-lint: allow(no-new-open-spec): one kind of each plan, which the opening passes on
pub(super) open spec fn no_pass_beside_rounds<U>(plans: OpenedPlans<U>, rounds: bool) -> bool {
    rounds ==> forall|q: int|
        0 <= q < plans.spec_plans().len() ==> !((
        #[trigger] plans.spec_plans()[q]).spec_plan_invocation_kind() is Proposes)
}

/// `no_pass_beside_rounds`, or the refusal that names the first such plan.
pub(super) fn check_no_pass<U>(plans: (&OpenedPlans<U>, usize), rounds: bool) -> (r: Result<
    (),
    SessionRefused,
>)
    requires
        plans.1 == plans.0.spec_plans().len(),
    ensures
        r is Ok ==> no_pass_beside_rounds(*plans.0, rounds),
        r matches Err(e) ==> e is RoundsBesidePass,
{
    let mut q: usize = 0;
    while q < plans.1
        invariant
            q <= plans.1 == plans.0.spec_plans().len(),
            rounds ==> forall|p: int|
                0 <= p < q ==> !((
                #[trigger] plans.0.spec_plans()[p]).spec_plan_invocation_kind() is Proposes),
        decreases plans.1 - q,
    {
        if rounds && matches!(plans.0.plan(q).plan_invocation_kind(), InvocationKind::Proposes) {
            return Err(SessionRefused::RoundsBesidePass { plan: q });
        }
        q += 1;
    }
    Ok(())
}

/// **Where the answers are blocks that rounds write, no plan that runs steps of a prompt leaves a
/// state.** `runs`: which plans run steps. `stages`: the stages that each plan serves. `input`: the
/// stage of a prompt's steps.
// verus-lint: allow(no-new-open-spec): what the check decides, in the words of two tables
pub(super) open spec fn prompts_leave_none<S: RequestStores>(
    own: StoresWithHistories<S>,
    runs: Seq<bool>,
    stages: Seq<PlanStages>,
    input: StageId,
) -> bool {
    forall|q: int|
        0 <= q < runs.len() && q < stages.len() && runs[q] && serves_at(
            (#[trigger] stages[q]).stages@,
            input,
            Use::BatchToken,
        ) ==> keeps_none(own.keeps(q))
}

/// `prompts_leave_none` where there are `rounds`, or the refusal that names the first plan that is
/// otherwise. A request has one state, the one of its last round. A state behind its prompt would
/// stand in that place, and the first round, which goes on from none, would be refused.
pub(super) fn check_prompts<S: RequestStores>(
    own: &StoresWithHistories<S>,
    runs: &[bool],
    (stages, input): (&[PlanStages], u64),
    rounds: bool,
) -> (r: Result<(), SessionRefused>)
    ensures
        r is Ok && rounds ==> prompts_leave_none(*own, runs@, stages@, StageId(input as nat)),
        r matches Err(e) ==> rounds && e is PromptLeavesState,
{
    if !rounds {
        return Ok(());
    }
    let mut q: usize = 0;
    while q < runs.len() && q < stages.len()
        invariant
            q <= runs@.len() && q <= stages@.len() && rounds,
            forall|p: int|
                0 <= p < q && runs@[p] && serves_at(
                    (#[trigger] stages@[p]).stages@,
                    StageId(input as nat),
                    Use::BatchToken,
                ) ==> keeps_none(own.keeps(p)),
        decreases runs@.len() - q,
    {
        if runs[q] && serves_rows(stages[q].stages.as_slice(), input) && own.states_a_request(
            q,
        ).is_some() {
            return Err(SessionRefused::PromptLeavesState { plan: q });
        }
        q += 1;
    }
    Ok(())
}

/// **The request slots get the units of the library's own stores, or the stores keep them**, before
/// the first record. `runs`: for each plan, whether it runs steps. `rounds`: the steps of an answer
/// are rounds of a block, and each goes on from the round before it and from the prompt.
///
/// A plan of prompts has no store where there are rounds (`check_prompts`): the first round reads
/// no state, and the prompt is in the pages. A plan of rounds that lacks a store is not told apart
/// here. It reads no round before its own, and a second round of a request is refused as it is
/// sent.
///
/// Only a session whose stores keep their units is not told what the stores follow: they follow no
/// request slot. The proofs ask it only where the request slots have units (`own_followed`).
///
/// Refused by name: a session without a request slot; a plan that runs steps and lacks a store that
/// another plan has (but for the plans of prompts), since a later record would be refused there,
/// and its request would end in the middle of its answer; a plan with two stores where the request
/// slots have the units; a store that offers its units and has none; and stores of both kinds,
/// since the request slots give the actions of all stores or of none
/// (`RequestStores::actions_for_request_slots`). Where there are rounds, also a store with several
/// units a request: a request has one round to go on from.
pub(super) fn assign_units_to_request_slots<S: RequestStores>(
    own: &mut StoresWithHistories<S>,
    runs: &[bool],
    rounds: bool,
    request_slots: usize,
) -> (r: Result<StateStorage, SessionRefused>)
    requires
        old(own).right() && old(own).recorded_actions().len() == 0,
    ensures
        final(own).only_places_changed(*old(own)),
        forall|n: u64| #[trigger]
            final(own).drivers().frontiers_at_most(n) == old(own).drivers().frontiers_at_most(n),
        r matches Ok(a) ==> storage_right(*final(own), a, request_slots),
        // Both directions: nobody is told that the stores manage their units if the request slots
        // could have them, or the reverse; and never of a mix.
        r matches Ok(a) ==> (a is StoreManaged <==> !old(own).hands_units_over()),
        r matches Ok(a) ==> a is StoreManaged ==> !old(own).some_offers_units(),
        r matches Err(e) ==> e is NoRequestSlots || e is StoresNotOpened || e is OfferedUnitsMissing
            || e is MixedStores || e is PlanLacksStore || e is PlanHasSeveralStores
            || e is RoundsLeaveSeveral || e is RoundsNeedRequestSlots,
        // A store that follows the chain of the pages is never told of a round.
        r matches Ok(a) ==> rounds ==> !(a is StoreManaged),
{
    if request_slots == 0 {
        return Err(SessionRefused::NoRequestSlots);
    }
    let mut several: Option<(usize, usize)> = None;
    let mut q: usize = 0;
    while q < runs.len()
        invariant
            q <= runs@.len() && *own == *old(own) && old(own).right(),
        decreases runs@.len() - q,
    {
        if runs[q] {
            let stores = own.state_stores(q);
            if stores != 0 || !rounds {
                if let Some(store) = own.store_lacking(q) {
                    return Err(SessionRefused::PlanLacksStore { plan: q, store });
                }
            }
            if stores > 1 && several.is_none() {
                several = Some((q, stores));
            }
        }
        q += 1;
    }
    let units = own.request_slot_units();
    let offered = own.does_some_offer_units();
    let kept = own.has_a_store();
    let given = own.use_request_slots();
    if given && !kept {
        return Ok(StateStorage::NoStore);
    }
    match (given, offered) {
        (false, true) => Err(SessionRefused::MixedStores),
        (false, false) => if let Some((plan, stores)) = several {
            Err(SessionRefused::PlanHasSeveralStores { plan, stores })
        } else if kept && rounds {
            Err(SessionRefused::RoundsNeedRequestSlots)
        } else if kept {
            Ok(StateStorage::StoreManaged)
        } else {
            // There is no such store: one that no plan has is `Kept::Nowhere`.
            Err(SessionRefused::StoresNotOpened)
        },
        (true, false) => Err(SessionRefused::OfferedUnitsMissing),
        (true, true) => match (units, several) {
            (None, _) => Err(SessionRefused::OfferedUnitsMissing),
            (Some(_), Some((plan, stores))) => Err(
                SessionRefused::PlanHasSeveralStores { plan, stores },
            ),
            (Some((unit_count, most_per_request, spare)), None) => if rounds && most_per_request
                > 1 {
                Err(SessionRefused::RoundsLeaveSeveral { units: most_per_request })
            } else {
                Ok(StateStorage::RequestSlots { unit_count, most_per_request, spare })
            },
        },
    }
}

/// **What a session asks beside stores that keep their own units**, so that no healthy request ends
/// or stays because of them. `places`: the kind of the store that holds the fewest requests, and
/// how many. `resumes`: a request may be preempted.
///
/// - One submission in flight. Such a store goes on from a step whose record has ended, and a
///   record sent before that would be refused.
/// - If a request may be preempted, one place more than there may be live requests. Each live
///   request has a place, also while it waits for a request slot, and a later run gets its own
///   before the run before it gives its place back (`ExecutionState::preempt`).
pub(super) fn check_own_units(
    places: Option<(&'static str, u64)>,
    (submissions, live): (usize, usize),
    resumes: bool,
) -> (r: Result<(), SessionRefused>)
    ensures
        r matches Err(e) ==> !(e is StepInputForm),
{
    if submissions > 1 {
        return Err(SessionRefused::StoreManagedInFlight { submissions });
    }
    if let Some((kind, places)) = places {
        if resumes && places <= live as u64 {
            return Err(SessionRefused::NoSparePlace { kind, live: live as u64, places });
        }
    }
    Ok(())
}

} // verus!
#[cfg(test)]
#[path = "units_tests.rs"]
mod units_tests;
