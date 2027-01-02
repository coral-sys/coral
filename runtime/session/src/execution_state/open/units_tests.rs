//! **Who has the units of the library's own stores**: none, the request slots, the stores
//! themselves, or a mix that is refused.
use super::{
    assign_units_to_request_slots, check_own_units, check_prompts, SessionRefused, StateStorage,
};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::record_states::RequestStateRead;
use coral_runtime_table_checks::store_driver::{
    Kept, RequestAndLastStep, RequestStateTransition, RequestStateWords, RequestStore,
    RequestStores, RestoreRole, StateStore, StoreCons, StoreDriver, StoresWithHistories,
};
use coral_runtime_session_tables::origins::CellContents;
use coral_plan_units::key_forms::StageUses;
use coral_plan_units::key_plans::PlanStages;
use vstd::prelude::Ghost;

/// A store that says of its units what a test wants, and serves no batch. `HANDS_OVER`: the request
/// slots may have them, though there are none.
struct Says<const HANDS_OVER: bool>;

/// A store that hands out its own units.
const OWN: Says<false> = Says;
/// A store that offers its units and has none.
const PRETENDS: Says<true> = Says;

impl<const HANDS_OVER: bool> StoreDriver for Says<HANDS_OVER> {
    type Actions = ();

    fn submit(&mut self, (): &(), _: u64) {}
    fn complete_records_below(&mut self, _: u64) {}
}

impl<const HANDS_OVER: bool> RequestStore for Says<HANDS_OVER> {
    fn has_room(&self) -> bool {
        true
    }
    fn enter(&mut self, _: u64) {}
    fn leave(&mut self, _: u64) {}
    fn actions(&self, _: &Batch, _: &[RequestAndLastStep], _: u32) -> Option<()> {
        None
    }
    fn can_use_request_slots(&self) -> bool {
        HANDS_OVER
    }
    fn unit_total(&self) -> usize {
        if HANDS_OVER {
            0
        } else {
            6
        }
    }
    fn does_offer_units(&self) -> bool {
        self.can_use_request_slots()
    }
    fn use_request_slots(&mut self) {}
    fn actions_for_request_slots(
        &self,
        _: Option<RequestStateWords>,
        _: Option<u32>,
        _: Ghost<RequestStateTransition>,
    ) -> Option<()> {
        None
    }
    fn no_actions() {}
    fn words((): &()) -> (Vec<RequestStateRead>, Vec<usize>, Vec<usize>) {
        (vec![], vec![], vec![])
    }
    fn places(&self) -> Option<u64> {
        None
    }
    fn restore_role_and_units(&self) -> (RestoreRole, usize) {
        (RestoreRole::Never, 0)
    }
    fn restore_actions(
        &self,
        _: Option<(u32, u64)>,
        _: Ghost<CellContents>,
        _: Ghost<CellContents>,
    ) {
    }
}

const ONE: Option<u32> = Some(1);

/// The stores `a` and `b`.
fn two<A: RequestStore, B: RequestStore>(a: A, b: B) -> StoreCons<A, StoreCons<B, ()>> {
    StoreCons {
        first: a,
        rest: StoreCons { first: b, rest: () },
    }
}

fn one<A: RequestStore>(a: A) -> StoreCons<A, ()> {
    StoreCons { first: a, rest: () }
}

/// Six units, of which a record may take two beside those of the requests.
fn states() -> StateStore {
    StateStore::new(6, 2)
}

fn named(why: SessionRefused) -> String {
    match why {
        SessionRefused::NoRequestSlots => "NoRequestSlots".into(),
        SessionRefused::OfferedUnitsMissing => "OfferedUnitsMissing".into(),
        SessionRefused::MixedStores => "MixedStores".into(),
        SessionRefused::PlanLacksStore { plan, store } => format!("PlanLacksStore {plan} {store}"),
        SessionRefused::PlanHasSeveralStores { plan, stores } => {
            format!("PlanHasSeveralStores {plan} {stores}")
        }
        SessionRefused::RoundsLeaveSeveral { units } => format!("RoundsLeaveSeveral {units}"),
        SessionRefused::RoundsNeedRequestSlots => "RoundsNeedRequestSlots".into(),
        SessionRefused::PromptLeavesState { plan } => format!("PromptLeavesState {plan}"),
        _ => "another".into(),
    }
}

/// What a session over `stores` is told. `plans`: whether each plan runs steps, and how many units
/// it writes for each request in each store.
fn opened<S: RequestStores>(
    stores: S,
    plans: &[(bool, &[Option<u32>])],
) -> Result<StateStorage, String> {
    opened_for(stores, plans, false)
}

/// `opened`, where the steps of an answer are rounds of a block if `rounds`.
fn opened_for<S: RequestStores>(
    stores: S,
    plans: &[(bool, &[Option<u32>])],
    rounds: bool,
) -> Result<StateStorage, String> {
    let keeps: Vec<_> = plans.iter().map(|p| p.1).collect();
    let runs: Vec<_> = plans.iter().map(|p| p.0).collect();
    let mut own = StoresWithHistories::new(stores, Ragged::from_rows(&keeps), Ghost::assume_new());
    assign_units_to_request_slots(&mut own, &runs, rounds, 3).map_err(named)
}

#[test]
fn no_store_the_request_slots_and_the_stores_themselves_are_three_cases() {
    assert_eq!(
        opened((), &[(false, &[]), (true, &[])]),
        Ok(StateStorage::NoStore)
    );
    let plans: &[(bool, &[Option<u32>])] = &[(false, &[None]), (true, &[ONE]), (true, &[ONE])];
    assert_eq!(
        opened(one(states()), plans),
        Ok(StateStorage::UnitsPerRequest {
            unit_count: 6,
            most_per_request: 1,
            spare: 2
        })
    );
    assert_eq!(opened(one(OWN), plans), Ok(StateStorage::StoreManaged));
}

#[test]
fn a_session_of_both_kinds_is_refused_in_either_order() {
    let plans: &[(bool, &[Option<u32>])] = &[(true, &[ONE, ONE])];
    let mixed = Err("MixedStores".to_owned());
    assert_eq!(opened(two(states(), OWN), plans), mixed);
    assert_eq!(opened(two(OWN, states()), plans), mixed);
    // Also where the second one has no units to offer: nobody would serve its batches.
    assert_eq!(opened(two(OWN, PRETENDS), plans), mixed);
}

/// A list has every kind of the library. One that no plan has is no store beside the other, whoever
/// gives out the units there.
#[test]
fn a_kind_that_no_plan_has_does_not_count() {
    let plans: &[(bool, &[Option<u32>])] = &[(true, &[None, ONE])];
    let nowhere = Kept::<StateStore>::Nowhere { ended: 0 };
    assert_eq!(
        opened(two(nowhere, OWN), plans),
        Ok(StateStorage::StoreManaged)
    );
    let nowhere = Kept::<Says<false>>::Nowhere { ended: 0 };
    assert!(matches!(
        opened(two(nowhere, states()), plans),
        Ok(StateStorage::UnitsPerRequest { .. })
    ));
    let nowhere = Kept::<StateStore>::Nowhere { ended: 0 };
    assert_eq!(
        opened(one(nowhere), &[(true, &[None])]),
        Ok(StateStorage::NoStore)
    );
}

/// Its units would belong to nobody.
#[test]
fn a_store_that_offers_units_and_has_none_is_refused() {
    assert_eq!(
        opened(one(PRETENDS), &[(true, &[ONE])]),
        Err("OfferedUnitsMissing".to_owned())
    );
}

/// A request goes from one plan to another, so each that runs steps leaves its last step in the
/// same stores. A count of the stores does not say it: in the last case each plan has one.
#[test]
fn a_plan_without_a_store_of_another_plan_is_refused_whoever_has_the_units() {
    let lacks = |plan, store| Err(format!("PlanLacksStore {plan} {store}"));
    let bare: &[(bool, &[Option<u32>])] = &[(true, &[ONE]), (true, &[None])];
    assert_eq!(opened(one(states()), bare), lacks(1, 0));
    assert_eq!(opened(one(OWN), bare), lacks(1, 0));
    assert_eq!(
        opened(two(OWN, OWN), &[(true, &[ONE, ONE]), (true, &[ONE, None])]),
        lacks(1, 1)
    );
    assert_eq!(
        opened(two(OWN, OWN), &[(true, &[ONE, None]), (true, &[None, ONE])]),
        lacks(0, 1)
    );
}

/// The prompt of a block lies in the pages and leaves no state, so its plan has no store. That is
/// said of rounds alone, and of a plan that has no store at all.
#[test]
fn where_there_are_rounds_the_plan_of_the_prompts_has_no_store() {
    let prompts: &[(bool, &[Option<u32>])] = &[(true, &[None]), (true, &[ONE])];
    assert_eq!(
        opened_for(one(states()), prompts, true),
        Ok(StateStorage::UnitsPerRequest {
            unit_count: 6,
            most_per_request: 1,
            spare: 2
        })
    );
    assert_eq!(
        opened_for(one(states()), prompts, false),
        Err("PlanLacksStore 0 0".to_owned())
    );
    assert_eq!(
        opened_for(
            two(OWN, OWN),
            &[(true, &[ONE, ONE]), (true, &[ONE, None])],
            true
        ),
        Err("PlanLacksStore 1 1".to_owned())
    );
}

/// A state behind a prompt would stand where the first round finds none, and the request could
/// never go on. So a plan that runs steps of a prompt and has a store is refused as the session
/// starts, and only where there are rounds. A plan that runs no steps may have both.
#[test]
fn a_plan_of_prompts_that_leaves_a_state_is_refused_where_there_are_rounds() {
    const ROUNDS: u64 = 0;
    const PROMPTS: u64 = 1;
    let serves = |stage: u64| PlanStages {
        stages: [ROUNDS, PROMPTS]
            .map(|s| StageUses {
                batch_token: s == stage,
                pick: false,
                load: false,
                kept: true,
                older: true,
                back: true,
                past: true,
                feed: false,
                value: false,
            })
            .to_vec(),
    };
    let asked = |plans: &[(bool, u64, Option<u32>)], rounds| {
        let keeps: Vec<&[Option<u32>]> = plans.iter().map(|p| std::slice::from_ref(&p.2)).collect();
        let runs: Vec<_> = plans.iter().map(|p| p.0).collect();
        let stages: Vec<_> = plans.iter().map(|p| serves(p.1)).collect();
        let own = StoresWithHistories::new(
            one(states()),
            Ragged::from_rows(&keeps),
            Ghost::assume_new(),
        );
        check_prompts(&own, &runs, (&stages, PROMPTS), rounds).map_err(named)
    };
    let wrong = [(true, ROUNDS, ONE), (true, PROMPTS, ONE)];
    assert_eq!(asked(&wrong, true), Err("PromptLeavesState 1".to_owned()));
    assert_eq!(asked(&wrong, false), Ok(()));
    let right = [
        (true, PROMPTS, None),
        (true, ROUNDS, ONE),
        (false, PROMPTS, ONE),
    ];
    assert_eq!(asked(&right, true), Ok(()));
}

/// A request has one round to go on from.
#[test]
fn rounds_that_leave_several_states_are_refused() {
    let plans: &[(bool, &[Option<u32>])] = &[(true, &[None]), (true, &[Some(2)])];
    assert_eq!(
        opened_for(one(states()), plans, true),
        Err("RoundsLeaveSeveral 2".to_owned())
    );
}

/// A store that hands out its own units follows the chain of the pages, and a round is not behind
/// the round before it there.
#[test]
fn rounds_beside_a_store_that_hands_out_its_units_are_refused() {
    let plans: &[(bool, &[Option<u32>])] = &[(true, &[None]), (true, &[ONE])];
    assert_eq!(
        opened_for(one(OWN), plans, true),
        Err("RoundsNeedRequestSlots".to_owned())
    );
    assert_eq!(
        opened_for(one(OWN), &[(true, &[ONE])], false),
        Ok(StateStorage::StoreManaged)
    );
}

/// The request slots have words for one store, and the check of a record knows one number of units.
#[test]
fn two_stores_in_a_plan_are_refused_whoever_has_the_units() {
    let plans: &[(bool, &[Option<u32>])] = &[(true, &[ONE, ONE])];
    assert_eq!(
        opened(two(states(), states()), plans),
        Err("PlanHasSeveralStores 0 2".to_owned())
    );
    assert_eq!(
        opened(two(OWN, OWN), plans),
        Err("PlanHasSeveralStores 0 2".to_owned())
    );
}

#[test]
fn stores_with_their_own_units_take_one_submission_and_need_a_place_to_spare() {
    let asked = |places, submissions, resumes| {
        check_own_units(Some(("test/own", places)), (submissions, 3), resumes)
    };
    assert!(asked(4, 1, true).is_ok());
    assert!(matches!(
        asked(4, 2, true),
        Err(SessionRefused::StoreManagedInFlight { submissions: 2 })
    ));
    assert!(matches!(
        asked(3, 1, true),
        Err(SessionRefused::NoSparePlace {
            kind: "test/own",
            live: 3,
            places: 3
        })
    ));
    assert!(asked(3, 1, false).is_ok(), "nobody is ever preempted");
    assert!(
        check_own_units(None, (1, 3), true).is_ok(),
        "a store without a limit"
    );
}
