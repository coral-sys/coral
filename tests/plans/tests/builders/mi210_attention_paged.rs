//! Every served attention contract's key and value ports pass the plan verifier's paged-read check:
//! the unified kernel, the split-KV pair and the prefix prefill of both Llama 3.1 8B plans, at
//! every class.
use crate::served::{served, Served, ATTENTION};
use coral_plan_ir::data::*;
use coral_plan_units::paged_read::READ_STARTS;
use coral_plan_units::read_check::{find_read, READ_LONGEST};

/// The verdicts of the key port and the value port of `k`, by the facts of its first event.
fn check(of: &Served, k: &ContractData) -> Vec<Result<(), &'static str>> {
    let one = |p: &PortData| {
        find_read(p, &k.items, &k.events[0].int_pre, &of.params(), &mut 0).map(|_| ())
    };
    k.inputs.iter().skip(1).map(one).collect()
}

#[test]
fn every_served_read_passes() {
    for of in served(&ATTENTION) {
        assert_eq!(
            check(&of, &of.contract),
            vec![Ok(()), Ok(())],
            "{}",
            of.name
        );
    }
}

/// Without a fact that the read's coverage needs, though the kernel does not, the same contract is
/// refused, for its keys and its values alike: one fact bounds a request's length, others say where
/// its rows start.
#[test]
fn a_served_read_without_its_facts_is_refused() {
    for of in served(&ATTENTION) {
        let without = |gone: usize| {
            let mut k = of.contract.clone();
            k.events[0].int_pre.remove(gone);
            check(&of, &k)
        };
        let found: Vec<_> = (0..of.contract.events[0].int_pre.len())
            .map(without)
            .collect();
        for why in [READ_LONGEST, READ_STARTS] {
            assert!(
                found.contains(&vec![Err(why); 2]),
                "{}: no fact is needed for: {why}",
                of.name
            );
        }
    }
}
