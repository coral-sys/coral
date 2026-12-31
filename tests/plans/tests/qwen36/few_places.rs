//! **Stores of recurrent states with few places.** A store that holds fewer requests than the
//! largest record has rows is refused at the start, by its kind's name and with both numbers, as is
//! a store with one state a request under a rule of several steps a record. In a store with just
//! enough places a request waits for one. The builder gives the states room for every request, so
//! the store here is a made-up one.
use crate::cpu_session::with_session;
use crate::session::{cases, right, with_tiny, ROWS};
use crate::wide_rule::{widened, Wide, WideRule};
use coral_runtime_table_checks::staged_facts::record_states::{StoreCopy, StoreTables};
use coral_runtime_table_checks::store_driver::StateStore;
use coral_runtime_table_checks::store_served::{StorePlaced, StoreServed};
use coral_runtime_table_checks::stores::StoreSourced;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_test_plans::made_up::Kernels;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_graph_ir::list;
use coral_graph_ir::plugin::list::Named;
use coral_plan_ir::plugin::{Library, Plugins};
use coral_plan_ir::refusal::Refusal;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::std_stores::{KeptPages, KeptPicks, KeptBufferParts};
use coral_plan_dataflow::stores::StoreSpec;

/// The recurrent states, in a store of `UNITS` units, whatever room the plans have. Unit 0 is
/// nobody's.
struct Few<const UNITS: usize>;

impl<const UNITS: usize> Named for Few<UNITS> {
    fn id_exec() -> &'static str {
        "test/few"
    }
}

impl<const UNITS: usize> StoreSpec for Few<UNITS> {
    fn check_is_about(a: &AssertData, steps: &mut u64) -> bool {
        KeptStates::check_is_about(a, steps)
    }

    fn check_is_left(a: &AssertData, steps: &mut u64) -> bool {
        KeptStates::check_is_left(a, steps)
    }

    fn check(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> Result<(), Refusal> {
        KeptStates::check(d, n, steps)
    }
}

impl<const UNITS: usize> StoreSourced for Few<UNITS> {}

impl<const UNITS: usize> StorePlaced for Few<UNITS> {
    type Driver = StateStore;

    fn compute_store_tables(d: &DeploymentData, n: &KeyParts, plan: usize) -> Option<StoreTables> {
        KeptStates::compute_store_tables(d, n, plan)
    }

    fn compute_store_copies(d: &DeploymentData, n: &KeyParts, plan: usize) -> Vec<StoreCopy> {
        KeptStates::compute_store_copies(d, n, plan)
    }

    fn compute_cell_buffers(d: &DeploymentData, n: &KeyParts) -> Vec<u64> {
        KeptStates::compute_cell_buffers(d, n)
    }

    fn open(_: &DeploymentData, _: &KeyParts) -> Option<StateStore> {
        Some(StateStore::new(UNITS, 0))
    }
}

impl<const UNITS: usize> StoreServed for Few<UNITS> {}

/// The served library with that store in place of its own.
type With<const UNITS: usize> = Plugins<
    <LmLibrary as Library>::Ops,
    <LmLibrary as Library>::Laws,
    <LmLibrary as Library>::Codecs,
    <LmLibrary as Library>::Decodes,
    list![KeptPages, KeptBufferParts, KeptPicks, Few<UNITS>],
    Kernels,
>;

/// One place fewer than the largest record has rows.
#[test]
#[should_panic(expected = "the session: a store of test/few for 3 requests, and records of 4")]
fn a_store_for_fewer_requests_than_a_record_does_not_open() {
    with_tiny(|small| {
        with_session::<With<{ ROWS as usize }>, LmRule, _, _>(small, |live| live.close())
    });
}

/// As many places as that are enough.
#[test]
fn a_store_for_one_whole_record_opens() {
    with_tiny(|small| {
        with_session::<With<{ ROWS as usize + 1 }>, LmRule, _, _>(small, |live| live.close())
    });
}

/// **A request that finds every state taken waits, and nobody loses a state to it.** Four requests
/// have the four slots, and each its state; a fifth asks. It gets no request slot while they run,
/// and it does as soon as one of them has ended. All five hear the published tokens, which two
/// requests with one state would not (`session.rs`).
#[test]
fn a_request_waits_while_every_state_is_taken() {
    let all = cases();
    let went = |r: Result<_, String>| r.unwrap_or_else(|e| panic!("{e}"));
    with_tiny(|small| {
        with_session::<With<{ ROWS as usize + 1 }>, LmRule, _, _>(small, |mut live| {
            let mut cs: Vec<_> = all[..4]
                .iter()
                .map(|c| live.admit(&c.0, c.1.len() as u32))
                .collect();
            let mut fifth = live.ask(&all[4].0, all[4].1.len() as u32);
            let mut waited = 0;
            while !cs.iter().any(|c| c.over) {
                assert!(
                    live.let_in(&mut fifth).is_none(),
                    "it sits after {waited} records, and every state is taken"
                );
                went(live.record(&mut cs, 1).map(|_| ()));
                waited += 1;
            }
            // The shortest prompt has 3 tokens, and 12 tokens come after it.
            assert_eq!((waited, cs.iter().filter(|c| c.over).count()), (14, 1));
            cs.push(
                live.let_in(&mut fifth)
                    .expect("a request has ended, so its request slot and its state are free"),
            );
            went(live.whole(&mut cs, 1));
            for (c, case) in cs.iter_mut().zip(&all) {
                assert_eq!(c.heard(), right(case), "{:?}", case.0);
            }
            live.close();
        });
    });
}

/// **A rule of several steps a record does not open with a store of one state a request**, though
/// the store has room for all: a rejected draft token would leave the state after the record's last
/// step, and the request goes on from an earlier one.
#[test]
#[should_panic(expected = "the session: a store of test/few with one state a request")]
fn a_rule_for_drafts_does_not_open_with_one_state_a_request() {
    type Stores = list![
        KeptPages,
        KeptBufferParts,
        KeptPicks,
        Few<{ ROWS as usize + 1 }>
    ];
    with_tiny(|small| {
        with_session::<Wide<Stores>, WideRule, _, _>(widened(small), |live| live.close())
    });
}
