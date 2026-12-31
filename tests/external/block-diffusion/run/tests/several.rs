//! Several requests of the block model in one record.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::made_up;
use external_block_run::several::{model, planned, plans, table, try_open};
use external_block_run::Library;

const PAGES: u64 = 24;

/// The plan builder makes the two plans.
#[test]
fn a_the_plan_builder_makes_a_plan_of_prompts_and_one_of_rounds() {
    let (m, nodes) = model(12, false);
    println!("SEEN nodes {nodes:?}");
    let made = plans(&m, &nodes, 12, PAGES).unwrap_or_else(|e| panic!("SEEN builder {e:?}"));
    for p in &made.plans {
        println!(
            "SEEN plan {:?} {:?} picks {} prompts {}",
            p.role, p.kernels, p.has_pick_table, p.takes_prompts
        );
    }
    println!("SEEN stores {:?} of {:?}", made.stores, made.store_of);
}

/// The plan verifier takes them.
#[test]
fn b_the_plan_verifier_takes_them() {
    let of = planned(12, false, PAGES).unwrap_or_else(|e| panic!("SEEN planned {e}"));
    let (d, m) = (deployment_of(of.model.plan), model_of(of.model.data));
    let bare = made_up::refusal_without_origins::<Library>(&m, &d);
    println!("SEEN verifier, no origins: {bare:?}");
    let refused = made_up::refusal::<Library>(&m, &d);
    println!("SEEN verifier: {refused:?}");
    assert!(matches!(refused, Ok(None)), "{refused:?}");
}

/// The start of a server takes them.
#[test]
fn c_the_start_takes_them() {
    let of = planned(12, false, PAGES).unwrap_or_else(|e| panic!("SEEN planned {e}"));
    println!(
        "SEEN stores {:?} by cache {:?}",
        of.stores, of.store_by_cache
    );
    match try_open(of, table) {
        Ok(_) => println!("SEEN it opens"),
        Err(why) => panic!("SEEN start {why:?}"),
    }
}
