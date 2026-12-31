//! **What a plan of rounds says of the pages at its end**, asked of the whole plan verifier: a
//! round reads the prompts' pages and writes none, and states at its exit the values that it found
//! there, counted by a table of the rows that each request had before. The planner's own plan is
//! taken; each plan that is wrong in one thing is refused.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::data::{AssertWire, BufferWire, DeploymentWire, ViewWire};
use coral_plan_schema::pieces::pieces;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::made_up;
use external_block_run::several::{planned, Planned};
use external_block_run::Library;

fn real() -> Planned {
    planned(12, false, 24).unwrap_or_else(|e| panic!("planned {e}"))
}

fn paged(a: &AssertWire) -> Option<(&ViewWire, usize)> {
    let AssertWire::Stores { view, .. } = a else {
        return None;
    };
    let old = view.guards.iter().position(|g| g.words.len() == 3)?;
    view.cells
        .iter()
        .any(|c| !c.offset.words.is_empty())
        .then_some((view, old))
}

/// The numbers of the plan's exit facts about pages.
fn exits(d: &DeploymentWire, q: usize) -> Vec<usize> {
    let of = |a: &AssertWire| match a {
        AssertWire::Stores { view, .. } => view.cells.iter().any(|c| !c.offset.words.is_empty()),
        _ => false,
    };
    (0..d.plans[q].exit.len())
        .filter(|x| of(&d.plans[q].exit[*x]))
        .collect()
}

fn hints(d: &mut DeploymentWire, q: usize) {
    let found = pieces(&d.plans[q], &d.contracts);
    println!(
        "SEEN hints {} before, {} now",
        d.plans[q].hints.len(),
        found.len()
    );
    d.plans[q].hints = found;
}

fn asked(name: &str, of: Planned) -> String {
    let (d, m) = (deployment_of(of.model.plan), model_of(of.model.data));
    let refused = made_up::refusal::<Library>(&m, &d);
    println!("SEEN {name}: {refused:?}");
    format!("{refused:?}")
}

#[test]
fn a_plan_that_does_not_say_what_it_leaves_in_the_pages_is_refused() {
    let mut of = real();
    let q = of.rounds as usize;
    let d = &mut of.model.plan;
    let xs = exits(d, q);
    assert!(!xs.is_empty());
    for x in xs.into_iter().rev() {
        d.plans[q].exit.remove(x);
        d.plans[q].exit_srcs.remove(x);
    }
    hints(d, q);
    assert!(asked("no exit", of).contains("does not state at its exit"));
}

#[test]
fn the_planners_plan_is_taken() {
    assert_eq!(asked("real", real()), "Ok(None)");
}

/// The integer fact, where it is left and where it is asked, lets the table say one position too
/// many.
#[test]
fn a_table_that_may_say_one_too_many_is_refused() {
    let mut of = real();
    let q = of.rounds as usize;
    let d = &mut of.model.plan;
    let mut n = 0;
    for u in 0..d.plans[q].units.len() {
        let mut k = d.contracts[d.plans[q].units[u].contract.0 as usize].clone();
        let mut hit = false;
        for a in k
            .events
            .iter_mut()
            .flat_map(|e| e.int_post.iter_mut().chain(e.int_pre.iter_mut()))
        {
            if let AssertWire::AllHold { conclusion, .. } = a {
                if conclusion.words.len() == 4 {
                    conclusion.linear.constant += 1;
                    hit = true;
                }
            }
        }
        if hit {
            d.plans[q].units[u].contract.0 = d.contracts.len() as u64;
            d.contracts.push(k);
            n += 1;
        }
    }
    println!("SEEN {n} units leave or ask the fact");
    assert!(n > 0);
    hints(d, q);
    assert_ne!(asked("one too many", of), "Ok(None)");
}

/// Each buffer into which a kernel of the round writes, laid over the pages: another argument, the
/// same bytes. At run time `each_wrong_step_shows_in_the_answers` has a kernel that does it.
#[test]
fn a_write_to_a_page_by_another_buffer_is_refused() {
    let first = real();
    let q = first.rounds as usize;
    let d = &first.model.plan;
    let pool = d.plans[q]
        .entry
        .iter()
        .find_map(paged)
        .expect("paged")
        .0
        .cells[0]
        .buffer;
    let place: BufferWire = d.plans[q].frame.buffers[pool.0 as usize].clone();
    let device = d.plans[q].frame.allocs[place.alloc as usize].device;
    let mut to: Vec<_> = d.plans[q]
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].outputs)
        .flat_map(|o| &o.view.cells)
        .map(|c| c.buffer)
        .filter(|b| {
            let at = &d.plans[q].frame.buffers[b.0 as usize];
            at.alloc != place.alloc && d.plans[q].frame.allocs[at.alloc as usize].device == device
        })
        .collect();
    to.sort_by_key(|b| b.0);
    to.dedup_by_key(|b| b.0);
    assert!(!to.is_empty());
    let mut why = std::collections::BTreeMap::new();
    for b in to {
        let mut of = real();
        let d = &mut of.model.plan;
        d.plans[q].frame.buffers[b.0 as usize] = place.clone();
        hints(d, q);
        let (d, m) = (deployment_of(of.model.plan), model_of(of.model.data));
        let said = format!("{:?}", made_up::refusal::<Library>(&m, &d));
        assert_ne!(said, "Ok(None)");
        let cause = said
            .split("cause: ")
            .nth(1)
            .and_then(|s| s.split('"').nth(1));
        *why.entry(cause.unwrap_or_default().to_string())
            .or_insert(0) += 1;
    }
    println!("SEEN aliases by cause: {why:?}");
    // Most do not fit into a page, and are refused for that before. Those that do are refused by
    // the write itself.
    let between = "a unit between the source and the reader writes a buffer the read uses";
    assert!(why.contains_key(between), "{why:?}");
}

/// The exit names the rows of request 0 for every request.
#[test]
fn a_page_stated_wrongly_at_the_exit_is_refused() {
    let mut of = real();
    let q = of.rounds as usize;
    let d = &mut of.model.plan;
    let at = exits(d, q)[0];
    let AssertWire::Stores { target, .. } = &mut d.plans[q].exit[at] else {
        panic!("a stored value")
    };
    target.group.linear.terms.clear();
    hints(d, q);
    assert_ne!(asked("another request's page", of), "Ok(None)");
}
