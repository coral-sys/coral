//! **The facts of the MI210's cache writes are the ones that the engine knows by their form**
//! (`read_kv_ids`, `slot_fact_matches`), read from the contracts themselves: the write of a store
//! that keeps all pages, and the one of a store whose old pages leave, whose guards count from the
//! first page that a row lists. The engine compares word for word, in their order, so a contract
//! that says the same in another order would open no session.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_table_checks::staged_facts::apart_kv::{
    read_kv_ids, slot_fact::slot_fact_matches, KvIds,
};
use coral_kernel_mi210::contracts::paged::{kv_write::kv_write, kv_write_slid::kv_write_slid};
use coral_kernel_mi210::pools::MOST_PAGES;
use coral_plan_ir::data::AssertData;
use coral_plan_units::paged_read::TableAt;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::ids::ParamIxWire;
use coral_test_plans::read::nothing;

const PAGES: ParamIxWire = ParamIxWire(0);
const ROWS: ParamIxWire = ParamIxWire(1);
const REQUESTS: ParamIxWire = ParamIxWire(2);
const SLOTS: ParamIxWire = ParamIxWire(3);

/// What a contract asks at 4 rows and 4 requests, as the engine reads a plan, and its buffers'
/// numbers by their names. Each contract has a row type of its own.
macro_rules! asked {
    ($contract:ident) => {{
        let variant =
            $contract::variant(0, ROWS, 4, REQUESTS, 4, PAGES, MOST_PAGES, SLOTS).expect("a row");
        let names: Vec<(u64, &'static str)> = variant
            .buffers()
            .expect("its buffers")
            .iter()
            .map(|b| (b.0 .0, b.1))
            .collect();
        let d = deployment_of(DeploymentWire {
            contracts: vec![variant.contract().expect("a contract")],
            ..nothing()
        });
        (d.contracts[0].events[0].int_pre.clone(), names)
    }};
}

/// The ids of the one cache fact among `facts`.
fn ids_of(facts: &[AssertData]) -> KvIds {
    let mut found: Vec<KvIds> = facts.iter().filter_map(read_kv_ids).collect();
    assert_eq!(
        (
            found.len(),
            facts
                .iter()
                .filter(|f| matches!(f, AssertData::Apart { .. }))
                .count()
        ),
        (1, 1),
        "one Apart fact, a cache fact"
    );
    found.remove(0)
}

/// How many of `facts` are the slot facts of `ids`: that a slot is at least its position's row, and
/// at most.
fn slots_of(facts: &[AssertData], ids: &KvIds) -> [usize; 2] {
    [false, true].map(|most| {
        facts
            .iter()
            .filter(|f| slot_fact_matches(f, ids, most))
            .count()
    })
}

#[test]
fn the_write_of_a_store_that_keeps_all_pages_is_known() {
    let (facts, _) = asked!(kv_write);
    let ids = ids_of(&facts);
    assert_eq!(ids.first, None);
    assert_eq!(slots_of(&facts, &ids), [1, 1]);
}

#[test]
fn the_write_of_a_store_whose_old_pages_leave_is_known() {
    let (facts, names) = asked!(kv_write_slid);
    let mut ids = ids_of(&facts);
    let first = names
        .iter()
        .find(|n| n.1 == "first")
        .expect("the first pages' buffer")
        .0;
    assert_eq!(ids.first, Some(TableAt { buf: first, at: 0 }));
    assert_eq!(slots_of(&facts, &ids), [1, 1]);
    // A session that took the store for one that keeps all pages, or read the words one place off,
    // would not know the slot facts.
    ids.first = None;
    assert_eq!(slots_of(&facts, &ids), [0, 0]);
    ids.first = Some(TableAt { buf: first, at: 1 });
    assert_eq!(slots_of(&facts, &ids), [0, 0]);
}
