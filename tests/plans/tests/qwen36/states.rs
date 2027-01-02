//! The kind of recurrent states against the plans of the tiny Qwen3.6: `check_states_and_copies`
//! takes them,
//! and refuses a plan with one thing about a state wrong.
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::kept_states::{
    check_states_and_copies, CAUSE_STATE_HOST, CAUSE_STATE_LEFT, CAUSE_STATE_READ,
    CAUSE_STATE_WRITE,
};
use coral_plan_dataflow::kept_cells_check::check_kept_cells;
use coral_plan_dataflow::kept_stated::check_kept_stated;
use coral_plan_dataflow::kept_cache_writes::check_cache_writes;
use coral_test_plans::listed::lists_of;
use coral_test_plans::read::facts_by_word;
use coral_test_plans::qwen36::{build_plans, classes, model, TinyPart};

const PARTS: [TinyPart; 2] = [TinyPart::TwoLayersNoExperts, TinyPart::Whole];

fn deployment(part: TinyPart, most: u64) -> DeploymentData {
    build_plans(&model(part).expect("a model"), &classes(most))
        .unwrap_or_else(|e| panic!("the builder: {e}"))
        .deployment
}

fn cause(d: &DeploymentData) -> Option<&'static str> {
    match check_states_and_copies(d, &mut 0) {
        Ok(()) => None,
        Err(Refusal::Failed { cause, .. }) => Some(cause),
        Err(x) => panic!("another refusal: {x:?}"),
    }
}

/// The entry facts of plan 0 about a state.
fn read(d: &DeploymentData) -> Vec<usize> {
    let of = |a: &AssertData| matches!(a, AssertData::Stores { target, .. } if target.group.linear.constant == -3);
    d.plans[0]
        .entry
        .iter()
        .enumerate()
        .filter(|(_, a)| of(a))
        .map(|(x, _)| x)
        .collect()
}

/// The exit facts of plan 0 about one.
fn left(d: &DeploymentData) -> Vec<usize> {
    let of = |a: &AssertData| matches!(a, AssertData::Stores { view, target } if target.group.linear.constant == -2 && !view.cells[0].offset.words.is_empty());
    d.plans[0]
        .exit
        .iter()
        .enumerate()
        .filter(|(_, a)| of(a))
        .map(|(y, _)| y)
        .collect()
}

fn view(a: &mut AssertData) -> &mut ViewData {
    match a {
        AssertData::Stores { view, .. } => view,
        _ => panic!("no stored value"),
    }
}

#[test]
fn the_real_plans_keep_their_states() {
    for (part, recurrent_states) in PARTS.into_iter().zip([2, 4]) {
        for most in [2, 8] {
            let d = deployment(part, most);
            assert_eq!(
                (read(&d).len(), left(&d).len()),
                (recurrent_states, recurrent_states)
            );
            assert_eq!(
                check_states_and_copies(&d, &mut 0),
                Ok(()),
                "{part:?} to {most} rows"
            );
            assert_eq!(check_kept_stated(&d, &Sequential, &mut 0), Ok(()));
            assert_eq!(check_kept_cells(&d, &Sequential, &mut 0), Ok(()));
            assert_eq!(
                check_cache_writes(
                    &d,
                    &lists_of(&d),
                    &coral_plan_ir::each_part::Sequential,
                    &mut 0
                ),
                Ok(())
            );
            let found: Vec<_> = d.plans.iter().map(facts_by_word).collect();
            assert!(
                found.iter().all(|(words, pages)| *words == 2 * pages),
                "as many states as pages: {found:?}"
            );
        }
    }
}

#[test]
fn a_plan_with_one_thing_wrong_is_refused() {
    let right = deployment(TinyPart::Whole, 2);
    let (x, y) = (read(&right)[1], left(&right)[1]);
    let with = |f: &dyn Fn(&mut DeploymentData)| {
        let mut d = right.clone();
        f(&mut d);
        cause(&d)
    };
    assert_eq!(with(&|_| ()), None);
    // A first step would read a state that nobody left.
    assert_eq!(
        with(&|d| drop(view(&mut d.plans[0].entry[x]).guards.remove(0))),
        Some(CAUSE_STATE_READ)
    );
    // The state of the next batched request.
    assert_eq!(
        with(&|d| view(&mut d.plans[0].entry[x]).cells[0].offset.words[0]
            .1
            .index
            .constant += 1),
        Some(CAUSE_STATE_READ)
    );
    // The state lies in host memory, in every plan.
    let host = right
        .devices
        .iter()
        .position(|d| matches!(d.kind, DeviceKindData::Host))
        .expect("the host") as u64;
    let b = view(&mut right.clone().plans[0].entry[x]).cells[0].buffer.0 as usize;
    let on_host = with(&|d| {
        for p in &mut d.plans {
            let a = p.frame.buffers[b].alloc as usize;
            p.frame.allocs[a].device = host;
        }
    });
    assert_eq!(on_host, Some(CAUSE_STATE_HOST));
    // The plan says nothing of the new state.
    assert_eq!(
        with(&|d| drop(d.plans[0].exit.remove(y))),
        Some(CAUSE_STATE_LEFT)
    );
    // It says the state of half the numbers.
    assert_eq!(
        with(&|d| view(&mut d.plans[0].exit[y]).bounds[2].constant /= 2),
        Some(CAUSE_STATE_LEFT)
    );
    // A kernel writes the state of the next batched request's unit.
    let k = right
        .contracts
        .iter()
        .position(|k| {
            k.events.iter().any(|e| {
                e.writes
                    .iter()
                    .any(|w| !w.write_units[0].offset.words.is_empty())
            })
        })
        .expect("a kernel");
    let wrong = |d: &mut DeploymentData| {
        for w in d.contracts[k].events.iter_mut().flat_map(|e| &mut e.writes) {
            for (_, u) in &mut w.write_units[0].offset.words {
                u.index.constant += 1;
            }
        }
    };
    let refused = with(&wrong);
    assert_eq!(refused, Some(CAUSE_STATE_WRITE));
    // A page's writer reaches into the state's store.
    let store = view(&mut right.clone().plans[0].entry[x]).cells[0].buffer;
    let page = right.plans[0].entry.iter().find_map(|a| match a {
        AssertData::Stores { view, target }
            if target.group.linear.constant != -3 && !view.cells[0].offset.words.is_empty() =>
        {
            Some(view.cells[0].buffer)
        }
        _ => None,
    });
    let page = page.expect("a page's fact");
    let mut moved = 0;
    let mut d = right.clone();
    for c in d
        .contracts
        .iter_mut()
        .flat_map(|k| &mut k.events)
        .flat_map(|e| &mut e.writes)
        .flat_map(|w| &mut w.write_units)
    {
        if c.buffer == page {
            c.buffer = store;
            moved += 1;
        }
    }
    assert!(moved > 0);
    assert_eq!(cause(&d), Some(CAUSE_STATE_WRITE));
}
