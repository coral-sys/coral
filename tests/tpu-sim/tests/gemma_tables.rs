//! **A step that stores into two stores goes by each one's own page table** (`check_caches_on`, as
//! a session asks it when it opens). A whole step of the small Gemma 3 stores into the pages of
//! both kinds of layers by one launch. The right plans pass. Refused, as a write of that step: a
//! store that goes by the other store's table, and a write by the other store's slots beside the
//! right one. A write that names no slots is the plan verifier's to refuse, before a session opens
//! (`event_writes_at_slots`; planted in the plans' tests, `whole_step_reach`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_analysis::event_tiles::list_events;
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::data::{AssertWire, DeploymentWire, EventWire, OperandWire, ViewWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_verifier::from_wire::deployment_of;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::Plans;
use coral_runtime_table_checks::staged_facts::table_of::{check_caches_on, CacheFault};
use coral_runtime_table_checks::staged_facts::table_words::TableShape;
use coral_tpu_sim::gemma::{GemmaWhole, MAX_SLOTS, SLID, WHOLE};
use coral_tpu_sim::texts::plans;
use std::collections::BTreeSet;

/// The plan that is changed: a step in which every row gives a token.
const PLAN: usize = 0;

/// The page tables of the two stores, by the plans' own numbers, each with all its copies.
fn tables(p: &Plans) -> [Vec<BufferIxWire>; 2] {
    [0, 1].map(|store| {
        let home = Home::Shared(p.stores[store].table.clone());
        let homes = p.plans.iter().flat_map(|q| &q.homes);
        let all: BTreeSet<_> = homes.filter(|h| h.1 == home).map(|h| h.2).collect();
        assert!(!all.is_empty(), "no table {home:?}");
        all.into_iter().collect()
    })
}

/// The store, by the plans' own numbers, whose pages buffer `b` is. `None`: it is no pool.
fn store_of(p: &Plans, b: BufferIxWire) -> Option<usize> {
    let d = deployment_of(p.deployment.clone());
    let caches = caches_of(&d, &mut 0).expect("every paged fact has the paged form");
    let mut all = caches.iter().zip(&p.store_of);
    all.find_map(|(c, store)| (c.layout.pool.0 == b.0).then_some(*store as usize))
}

/// The store of layer 0, which has a window, and the other one.
fn window_and_whole(p: &Plans) -> [usize; 2] {
    let mut homes = p.plans[PLAN].homes.iter();
    let first = homes.find(|h| h.1 == Home::Pool(0)).expect("a pool").2;
    let window = store_of(p, first).expect("the pool of a cache");
    [window, 1 - window]
}

/// What a session's opening says of `d`, a change of the plans `p`.
fn asked(p: &Plans, d: &DeploymentWire) -> Result<(), CacheFault> {
    let d = deployment_of(d.clone());
    let caches = caches_of(&d, &mut 0).expect("every paged fact has the paged form");
    let of: Vec<usize> = p.store_of.iter().map(|s| *s as usize).collect();
    assert!(of.contains(&0) && of.contains(&1), "both stores: {of:?}");
    let shape = |of: Vec<BufferIxWire>, width: usize| TableShape {
        buffers: of.into_iter().map(|b| BufferIx(b.0)).collect(),
        rows: MAX_SLOTS,
        width,
    };
    let window = window_and_whole(p)[0];
    let mut store = 0;
    let ts = tables(p).map(|of| {
        store += 1;
        let width = if store - 1 == window {
            SLID.TABLE_ROW
        } else {
            WHOLE.TABLE_ROW
        };
        shape(of, width)
    });
    let events = list_events(&d, &Sequential, &mut 0).expect("each event of the plans has a list");
    check_caches_on(&d, &caches, &of, &ts, &events, &mut 0)
}

/// The event of the whole step in `d`.
fn step(d: &mut DeploymentWire) -> &mut EventWire {
    let units = d.plans[PLAN].units.iter().map(|u| u.contract.0 as usize);
    let goes_on = |k: &usize| {
        let mut args = d.contracts[*k].body.iter().flat_map(|b| &b.args);
        args.any(|a| matches!(a, OperandWire::Extended { .. }))
    };
    let k = units.collect::<Vec<_>>().into_iter().find(goes_on);
    &mut d.contracts[k.expect("a whole step")].events[0]
}

/// The place of the first write into a pool of `store`.
fn write_into(p: &Plans, e: &EventWire, store: usize) -> usize {
    let into = |v: &ViewWire| store_of(p, v.cells[0].buffer) == Some(store);
    e.writes.iter().position(into).expect("a store")
}

fn slots(v: &ViewWire) -> WordWire {
    v.guards[0].words[0].1.clone()
}

#[test]
fn each_store_of_a_whole_step_goes_by_its_own_table() {
    let p = plans::<GemmaWhole>();
    assert_eq!(asked(&p, &p.deployment), Ok(()), "the right plans");
    let [slid, whole] = window_and_whole(&p);
    let all = tables(&p);
    let (window_table, whole_table) = (&all[slid], &all[whole]);

    // The window's stores ask for their slots by the pages of the other store.
    let mut d = p.deployment.clone();
    let mut moved = 0;
    for a in &mut step(&mut d).int_pre {
        if let AssertWire::Apart { right, .. } = a {
            for (_, w) in right
                .value
                .words
                .iter_mut()
                .filter(|w| window_table.contains(&w.1.buffer))
            {
                w.buffer = whole_table[0];
                moved += 1;
            }
        }
    }
    assert!(moved > 0, "nothing is planted");
    let said = asked(&p, &d);
    println!("the other store's table, in {moved} facts: {said:?}");
    assert!(matches!(said, Err(CacheFault::Writes { plan: PLAN, .. })));

    // Beside the right write one more, by the slots of the other store.
    let mut d = p.deployment.clone();
    let e = step(&mut d);
    let (own, other) = (
        e.writes[write_into(&p, e, slid)].clone(),
        slots(&e.writes[write_into(&p, e, whole)]),
    );
    assert_ne!(slots(&own), other, "each store has slots of its own");
    let mut second = own;
    for (_, w) in second.guards.iter_mut().flat_map(|g| &mut g.words) {
        (w.buffer, w.index.constant) = (other.buffer, other.index.constant);
    }
    e.writes.push(second);
    let said = asked(&p, &d);
    println!("a second write by the other store's slots: {said:?}");
    assert!(matches!(said, Err(CacheFault::Writes { plan: PLAN, .. })));
}
