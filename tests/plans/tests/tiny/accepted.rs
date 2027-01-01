//! `verify_plan` on the paged plans of the two-layer model, whole: it accepts them, and refuses
//! each changed one by the rule that the change breaks. The plans have attention, a norm and matrix
//! products, and keep keys and values from one record to the next.
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_ir::each_part::Threaded;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::values_src::CAUSE_WRITER_BETWEEN;
use coral_plan_verifier::verify::{verify_plan, verify_plan_by};
use coral_test_plans::loads::{wrong_loads, LOAD_REFUSALS};
use coral_test_plans::tiny::model;
use coral_test_plans::tiny::paged::{build_paged, Linked};

/// Why `verify_plan` refuses the plans, if it does: the same whether the plans are asked one behind
/// the other or side by side.
pub(crate) fn refusal(d: &DeploymentData) -> Option<Refusal> {
    let model = model_of(model().expect("model").data);
    let in_turn = verify_plan::<Linked>(&model, d).err();
    // Threads take data that lives on, as a server's does.
    let (model, d): (&'static _, &'static _) =
        (Box::leak(Box::new(model)), Box::leak(Box::new(d.clone())));
    for most in [1, 3] {
        assert_eq!(
            verify_plan_by::<Linked, _>(model, d, &Threaded { most }).err(),
            in_turn,
            "{most} threads"
        );
    }
    in_turn
}

/// The first plan's unit that keeps the first layer's keys and values.
const STORE: usize = 14;

type Change = fn(&mut DeploymentData);

#[test]
fn verify_plan_accepts_the_paged_plans() {
    assert_eq!(refusal(&build_paged().expect("plans").deployment), None);
}

#[test]
fn a_changed_paged_plan_is_refused() {
    let changes: [(&str, Rule, Change); 6] = [
        ("another operator for a node", Rule::Model, |d| {
            d.reference_graph.nodes[30].op += 1
        }),
        ("no hints", Rule::ReachingDefs, |d| d.plans[0].hints.clear()),
        (
            "the store before the unit that turns the keys it keeps",
            Rule::ReachingDefs,
            |d| {
                d.plans[0].units.swap(STORE - 1, STORE);
            },
        ),
        ("rows kept one row further on", Rule::Bindings, |d| {
            let k = d.plans[0].units[STORE].contract.0 as usize;
            for c in &mut d.contracts[k].outputs[0].view.cells {
                c.offset.linear.constant += 32;
            }
        }),
        (
            "no fact that says whose row a slot is",
            Rule::ReachingDefs,
            |d| {
                // It is the only fact over four coordinates.
                for e in d.contracts.iter_mut().flat_map(|k| &mut k.events) {
                    e.int_post
                        .retain(|f| !matches!(f, AssertData::AllHold { rank: 4, .. }));
                }
            },
        ),
        (
            "rows of earlier records at every place, not only below the length",
            Rule::ReachingDefs,
            |d| {
                for f in &mut d.plans[0].entry {
                    if let AssertData::Stores { view, .. } = f {
                        view.guards.retain(|g| g.words.is_empty());
                    }
                }
            },
        ),
    ];
    for (what, rule, change) in changes {
        let mut d = build_paged().expect("plans").deployment;
        change(&mut d);
        let refused = refusal(&d);
        assert!(
            matches!(&refused, Some(Refusal::Failed { rule: r, .. }) if *r == rule),
            "{what}: {refused:?}"
        );
    }
}

/// Of several plans that one check refuses, the first is named, whoever asks and whichever is asked
/// first.
#[test]
fn the_first_plan_that_refuses_is_named() {
    let right = build_paged().expect("plans").deployment;
    for wrong in [[0, 1], [1, 2], [2, 0]] {
        let mut d = right.clone();
        for q in wrong {
            d.plans[q].hints.clear();
        }
        let refused = refusal(&d);
        let first = wrong.iter().min().map(|q| *q as u64);
        assert!(
            matches!(&refused, Some(Refusal::Failed { rule: Rule::ReachingDefs, site, .. }) if site.plan == first),
            "{wrong:?}: {refused:?}"
        );
    }
}

/// The load plan is refused when an upload may start before its host unit has filled the slot, when
/// two host units fill one slot, and when a host unit reads another weight than its slot is said to
/// hold.
#[test]
fn a_changed_load_plan_is_refused() {
    let plans = build_paged().expect("plans");
    let load = plans
        .plans
        .iter()
        .position(|p| matches!(p.role, PlanRole::Load))
        .expect("a load plan");
    let wrong = wrong_loads(&plans.deployment, load).expect("two weights of one size");
    for (d, (rule, cause)) in wrong.iter().zip(LOAD_REFUSALS) {
        let refused = refusal(d);
        assert!(
            matches!(&refused, Some(Refusal::Failed { rule: r, cause: c, .. }) if *r == rule && *c == cause),
            "{cause}: {refused:?}"
        );
    }
}

/// The pool and the weights have one home each across the paged plans (the session's check at
/// open).
#[test]
fn the_kept_and_weight_allocations_take_one_home_each() {
    use coral_runtime_execution::session::homes::kept::check_kept_allocation_ranges;
    use crate::names::ranges_at_open;
    use coral_test_plans::homes::{homes_named, shared_allocation_ranges};
    let d = build_paged().expect("plans").deployment;
    let of = shared_allocation_ranges(&d);
    assert_eq!(
        check_kept_allocation_ranges(&d, &of, homes_named(&of)),
        Ok(())
    );
    assert_eq!(ranges_at_open(&d).err(), None);
}

/// The pool holds the rows of every layer in each of its pages, and no page more (the session's
/// check at open).
#[test]
fn the_pool_holds_its_pages_and_no_more() {
    use coral_runtime_execution::session::homes::pools::PoolRefused;
    use coral_test_plans::homes::pools_checked;
    use coral_test_plans::tiny::paged::PAGES;
    let d = build_paged().expect("plans").deployment;
    let (caches, checked) = pools_checked(&d, PAGES as u32);
    assert!(
        caches > 1 && checked == Ok(()),
        "{caches} caches: {checked:?}"
    );
    let more = pools_checked(&d, PAGES as u32 + 1).1;
    assert!(
        matches!(
            more,
            Err(PoolRefused::Short {
                plan: 0,
                cache: 0,
                ..
            })
        ),
        "{more:?}"
    );
}

/// The last page of one layer's buffer is the first of the next layer's, in every plan: a row of
/// the one in that page is a row of the other. The buffers are not one, and `verify_plan` refuses
/// them all the same.
#[test]
fn two_layers_that_share_one_page_are_refused() {
    use coral_plan_ir::data::{BufferData, LinearData};
    use coral_planner_lm::plan::frame::Home;
    let plans = build_paged().expect("plans");
    let pool = |layer| {
        let home = plans.plans[0]
            .homes
            .iter()
            .find(|(_, h, _)| *h == Home::Pool(layer));
        home.expect("the layer's buffer").2 .0 as usize
    };
    let (first, second) = (pool(0), pool(1));
    let mut d = plans.deployment.clone();
    let page = d.plans.iter().flat_map(|p| &p.entry).find_map(|a| match a {
        AssertData::Stores { view, .. } if view.cells[0].buffer.0 as usize == first => {
            Some(view.cells[0].offset.words[0].0)
        }
        _ => None,
    });
    let page = page.expect("a fact about the layer's pages");
    for p in &mut d.plans {
        let f = &mut p.frame;
        let (x, y) = (f.buffers[first].clone(), f.buffers[second].clone());
        let mut last = f.allocs[y.alloc as usize].tiles[y.first as usize].clone();
        last.constant -= page;
        let tiles = &mut f.allocs[x.alloc as usize].tiles;
        assert_eq!(
            (x.count, y.count, tiles.len()),
            (1, 1, 1),
            "a pool has one tile, alone"
        );
        tiles[0].constant -= page;
        tiles.push(LinearData {
            constant: page,
            terms: vec![],
            stride_terms: vec![],
        });
        tiles.push(last);
        f.buffers[first] = BufferData {
            alloc: x.alloc,
            first: 0,
            count: 2,
        };
        f.buffers[second] = BufferData {
            alloc: x.alloc,
            first: 1,
            count: 2,
        };
    }
    let refused = refusal(&d);
    assert!(
        matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                cause: CAUSE_WRITER_BETWEEN,
                ..
            })
        ),
        "{refused:?}"
    );
}

/// Two layers' buffers on one region of the pool: `verify_plan` refuses it, and so does the check
/// at open of two regions in one home.
#[test]
fn two_layers_on_one_region_are_refused() {
    use coral_runtime_execution::session::homes::kept::{check_kept_allocation_ranges, Ragged};
    use coral_planner_lm::plan::frame::Home;
    use coral_test_plans::homes::{homes_named, shared_allocation_ranges};
    let plans = build_paged().expect("plans");
    let pool = |layer| {
        let home = plans.plans[0]
            .homes
            .iter()
            .find(|(_, h, _)| *h == Home::Pool(layer));
        home.expect("the layer's buffer").2 .0 as usize
    };
    let (first, second) = (pool(0), pool(1));
    let mut d = plans.deployment.clone();
    for p in &mut d.plans {
        p.frame.buffers[second] = p.frame.buffers[first].clone();
    }
    let refused = refusal(&d);
    // The second layer's write lies between the first one's rows and who reads them.
    assert!(
        matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                cause: CAUSE_WRITER_BETWEEN,
                ..
            })
        ),
        "{refused:?}"
    );
    // The plans as they are, with the second region in the first one's home.
    let d = &plans.deployment;
    let of = shared_allocation_ranges(d);
    assert_eq!(
        check_kept_allocation_ranges(d, &of, homes_named(&of)),
        Ok(())
    );
    let mut merged = Ragged::with_capacity(d.plans.len(), 0);
    for (p, homes) in d.plans.iter().zip(of.iter()) {
        let mut homes = homes.to_vec();
        homes[p.frame.buffers[second].alloc as usize] =
            homes[p.frame.buffers[first].alloc as usize];
        merged.push_row(&homes);
    }
    assert!(
        check_kept_allocation_ranges(d, &merged, homes_named(&merged)).is_err(),
        "two layers in one home"
    );
}
