//! **Every pointer that a kernel is given is named by its event**, in every contract that launches
//! a kernel in the plans of the real Llama 3.1 8B, on one and on two MI210s. A kernel may load and
//! store through any pointer it has, so a buffer that no read and no write of the event names would
//! be memory that the plan knows nothing of.
use crate::plans;
use coral_test_plans::contracts::runs_kernel;
use coral_plan_ir::data::{ArgData, ContractData, EventData};
use coral_plan_ir::ids::BufferIx;

/// The buffers that the launches of `ev` point to.
fn given(ev: &EventData) -> impl Iterator<Item = BufferIx> + '_ {
    ev.launches
        .iter()
        .flat_map(|l| &l.args)
        .filter_map(|a| match a {
            ArgData::Ptr { buffer, .. } => Some(*buffer),
            _ => None,
        })
}

/// The buffers that a launch of `c` points to and no read or write of its event names, by event.
fn unnamed(c: &ContractData) -> Vec<(usize, u64)> {
    let of = |(e, ev): (usize, &EventData)| {
        let named = |b: &BufferIx| {
            ev.reads
                .iter()
                .chain(&ev.writes)
                .flat_map(|v| &v.cells)
                .any(|c| c.buffer == *b)
        };
        given(ev)
            .filter(|b| !named(b))
            .map(|b| (e, b.0))
            .collect::<Vec<_>>()
    };
    c.events.iter().enumerate().flat_map(of).collect()
}

#[test]
fn every_pointer_of_a_served_kernel_is_named_by_its_event() -> Result<(), String> {
    // Events with a planted mistake: the first of a contract, and later ones.
    let mut planted = [0, 0];
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        for (k, c) in d
            .contracts
            .iter()
            .enumerate()
            .filter(|(_, c)| runs_kernel(d, c))
        {
            assert_eq!(unnamed(c), [], "{gpus} GPUs, contract {k}");
            // The control, in each event that is given a buffer: one that says nothing of what it
            // reads and writes. All its pointers are found, and no other event's.
            for (e, ev) in c
                .events
                .iter()
                .enumerate()
                .filter(|(_, ev)| given(ev).next().is_some())
            {
                let mut silent = c.clone();
                (silent.events[e].reads, silent.events[e].writes) = (vec![], vec![]);
                let all: Vec<_> = given(ev).map(|b| (e, b.0)).collect();
                assert_eq!(
                    unnamed(&silent),
                    all,
                    "{gpus} GPUs, contract {k}: the silent event {e}"
                );
                planted[e.min(1)] += 1;
            }
        }
    }
    assert!(
        planted.iter().all(|n| *n > 0),
        "events with a planted mistake, the first and later ones: {planted:?}"
    );
    Ok(())
}
