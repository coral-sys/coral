//! The check at open that a buffer a record puts in a staging slot or an outbox is alone in its
//! allocation and starts at its first tile
//! (`coral_runtime_execution::session::homes::slots::check_staged`), over every plan there is:
//! Llama 3.1 8B on one GPU and on two, the tiny plans and the block-diffusion plans; and its
//! refusals of a changed frame.
use crate::plans;
use coral_runtime_runner::host_units::{PlanRead, HostReadContent};
use coral_runtime_runner::runner::plan_events::{events_of, Doing, PlanEvents, UploadFrom};
use coral_runtime_execution::session::homes::slots::check_staged;
use coral_plan_ir::data::{AssertData, BufferData, DeploymentData};
use coral_plan_devices::host_reads::read_unit_of;
use coral_test_plans::block;
use coral_test_plans::tiny::paged::build_paged;

/// The host units of plan `q` that read an exit fact, as the host read check finds them:
/// `(unit, fact)`.
pub(crate) fn host_reads(d: &DeploymentData, q: usize) -> Vec<PlanRead> {
    let mut out = Vec::new();
    for (x, a) in d.plans[q].exit.iter().enumerate() {
        if let AssertData::Stores { view, .. } = a {
            if let Some((u, _)) = read_unit_of(d, q, view, &mut 0) {
                out.push((u, HostReadContent::Fact(x)));
            }
        }
    }
    out
}

pub(crate) fn events(d: &DeploymentData, q: usize) -> PlanEvents {
    events_of(d, q, &host_reads(d, q)).unwrap_or_else(|e| panic!("plan {q}: {e:?}"))
}

/// The buffers the events put in a slot or an outbox.
fn staged(pe: &PlanEvents) -> Vec<u64> {
    let take = |doing: &Doing| match *doing {
        Doing::Upload {
            buffer,
            from: UploadFrom::Unit { .. },
        }
        | Doing::Read { buffer } => Some(buffer),
        _ => None,
    };
    pe.events.iter().filter_map(|ev| take(&ev.doing)).collect()
}

pub(crate) fn deployments() -> Vec<(&'static str, DeploymentData)> {
    let blocks = block::plans(block::config(6)).expect("block plans").data;
    vec![
        ("8B one GPU", plans(1).expect("plans").deployment.clone()),
        ("8B two GPUs", plans(2).expect("plans").deployment.clone()),
        ("tiny paged", build_paged().expect("plans").deployment),
        (
            "tiny",
            coral_test_plans::tiny::embed::deployment()
                .expect("plans")
                .data,
        ),
        ("block", blocks),
    ]
}

#[test]
fn every_staged_buffer_of_every_plan_is_alone_in_its_allocation() {
    let mut buffers = 0;
    for (name, d) in deployments() {
        for q in 0..d.plans.len() {
            let pe = events(&d, q);
            assert_eq!(
                check_staged(&d.plans[q], &pe.events),
                Ok(()),
                "{name} plan {q}"
            );
            buffers += staged(&pe).len();
        }
    }
    // The two-GPU load plan alone stages 586: each weight or part that a GPU reads, and a table
    // block a GPU. Every serving plan reads its emissions back.
    assert!(buffers > 586, "{buffers}");
}

#[test]
fn a_staged_buffer_that_shares_its_allocation_starts_later_or_is_stated_is_refused() {
    let d = plans(2).expect("plans").deployment.clone();
    let stated = |q: usize| {
        d.plans[q]
            .entry
            .iter()
            .any(|a| matches!(a, AssertData::Stores { view, .. } if !view.cells.is_empty()))
    };
    let (q, pe) = (0..d.plans.len())
        .map(|q| (q, events(&d, q)))
        .find(|(q, pe)| !staged(pe).is_empty() && stated(*q))
        .expect("a plan with a slot and an entry fact");
    let b = staged(&pe)[0];
    let x = d.plans[q].frame.buffers[b as usize].clone();
    assert_eq!(check_staged(&d.plans[q], &pe.events), Ok(()));
    // Another buffer on the same allocation.
    let mut shared = d.plans[q].clone();
    shared.frame.buffers.push(BufferData {
        alloc: x.alloc,
        first: x.first,
        count: x.count,
    });
    assert_eq!(check_staged(&shared, &pe.events), Err(b));
    // The buffer after a first tile of its allocation.
    let mut later = d.plans[q].clone();
    let first = later.frame.allocs[x.alloc as usize].tiles[0].clone();
    later.frame.allocs[x.alloc as usize].tiles.insert(0, first);
    later.frame.buffers[b as usize].first += 1;
    assert_eq!(check_staged(&later, &pe.events), Err(b));
    // An entry fact that states a value in it.
    let mut kept = d.plans[q].clone();
    let fact = kept.entry.iter_mut().find_map(|a| match a {
        AssertData::Stores { view, .. } if !view.cells.is_empty() => Some(view),
        _ => None,
    });
    fact.expect("an entry fact").cells[0].buffer.0 = b;
    assert_eq!(check_staged(&kept, &pe.events), Err(b));
}

#[test]
fn a_staged_buffer_an_integer_entry_fact_reads_is_refused() {
    let d = plans(2).expect("plans").deployment.clone();
    let with_word = |q: usize| {
        d.plans[q].entry.iter().position(|a| match a {
            AssertData::AllHold { conclusion, .. } => !conclusion.words.is_empty(),
            AssertData::Distinct { value, .. } => !value.words.is_empty(),
            _ => false,
        })
    };
    let (q, pe, x) = (0..d.plans.len())
        .filter_map(|q| with_word(q).map(|x| (q, events(&d, q), x)))
        .find(|(_, pe, _)| !staged(pe).is_empty())
        .expect("a plan with a slot and an integer fact that reads a word");
    let b = staged(&pe)[0];
    assert_eq!(check_staged(&d.plans[q], &pe.events), Ok(()));
    let mut read = d.plans[q].clone();
    match &mut read.entry[x] {
        AssertData::AllHold { conclusion: a, .. } | AssertData::Distinct { value: a, .. } => {
            a.words[0].1.buffer.0 = b
        }
        _ => unreachable!("the fact found above"),
    }
    assert_eq!(check_staged(&read, &pe.events), Err(b));
}
