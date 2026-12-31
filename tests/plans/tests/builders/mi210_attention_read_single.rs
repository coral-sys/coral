//! Every served attention contract's keys and values pass the plan verifier's points rule: a row, a
//! position and an element are read from one place, and none is missing. Both Llama 3.1 8B plans,
//! every served class of unified attention, split-KV decode and prefix prefill.
use crate::served::{served, Served, ATTENTION};
use coral_plan_units::kept_points::PointsKept;
use coral_plan_units::port_points::loads_of;
use coral_plan_units::wanted_points::PointsWantedData;

/// The verdict on each paged port of the contract, with up to `requests` requests.
fn check(of: &Served, requests: i64) -> Vec<bool> {
    let mut ranges = of.params();
    ranges[2] = (0, requests);
    let k = &of.contract;
    let paged = k.inputs.iter().filter(|p| p.view.rank == 6);
    paged
        .map(|p| {
            let wanted = PointsWantedData {
                view: &p.view,
                items: &k.items,
                members: &p.members,
                live: &vec![],
                pin: &p.pin,
                loads: &loads_of(&p.view.cells),
                len: p.view.bounds[2].constant as u64,
            };
            let mut kept = PointsKept::new();
            let given = kept.given(&ranges, &k.events[0].int_pre);
            kept.ask(&given, &wanted, &mut 0)
        })
        .collect()
}

#[test]
fn every_served_read_passes() {
    for of in served(&ATTENTION) {
        assert_eq!(
            check(&of, of.requests as i64),
            vec![true, true],
            "{}",
            of.name
        );
    }
}

#[test]
fn more_requests_than_the_fact_covers_are_refused() {
    for of in served(&ATTENTION) {
        // More than any class has: no fact of the contract speaks of so many.
        assert_eq!(check(&of, 1 << 20), vec![false, false], "{}", of.name);
    }
}
