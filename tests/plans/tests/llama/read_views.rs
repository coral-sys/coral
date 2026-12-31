//! **No view that an event only reads has write units**, in every contract that launches a kernel
//! in the plans of the real Llama 3.1 8B, on one and on two MI210s. A contract's sorted form
//! (`coral_plan_schema::normal`) keeps each view as it is written, so a write unit left on a read
//! view is one more spelling of the same contract, which compares as another one.
use crate::plans;
use coral_test_plans::contracts::runs_kernel;
use coral_plan_ir::data::{ContractData, EventData};

/// The events' read views of `c` that have a write unit, by event and place.
fn written_reads(c: &ContractData) -> Vec<(usize, usize)> {
    let views = |(e, ev): (usize, &EventData)| {
        let written = ev
            .reads
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.write_units.is_empty());
        written.map(|(i, _)| (e, i)).collect::<Vec<_>>()
    };
    c.events.iter().enumerate().flat_map(views).collect()
}

#[test]
fn no_read_view_of_a_served_kernel_has_write_units() -> Result<(), String> {
    let mut seen = 0;
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        for (k, c) in d
            .contracts
            .iter()
            .enumerate()
            .filter(|(_, c)| runs_kernel(d, c))
        {
            assert_eq!(written_reads(c), [], "{gpus} GPUs, contract {k}");
            seen += 1;
            // The control: a view the event writes, put among its reads, is found there.
            let mut planted = c.clone();
            let e = &mut planted.events[0];
            let written = e
                .writes
                .first()
                .ok_or(format!("contract {k} writes nothing"))?
                .clone();
            e.reads.push(written);
            assert_eq!(
                written_reads(&planted),
                [(0, c.events[0].reads.len())],
                "{gpus} GPUs, contract {k}: the planted view"
            );
        }
    }
    assert!(seen > 0, "no contract launches a kernel");
    Ok(())
}
