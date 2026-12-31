//! **The MI210's startup on four fake GPUs**: startup of the root coral-shared-mi210 on the small
//! Gemma of `support/two_gpus/four.rs`, whole. The right plans open, on four GPUs in one group, and
//! close. A wrong part, a wrong gather and a wrong GPU in a plan are each refused before a GPU
//! opens.
//!
//! It shows our own checks and calls. No kernel runs; the two joins over four are made up, and so
//! is the group's tuning: a real MI210 refuses a group of four.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_fake_driver::stand_in::copy_of;
use coral_fake_driver::startup::{open_as_root, pinned_collectives};
use coral_backend_gpu_init::Pins;
use coral_ffi_fakes::recorder::take_calls;
use coral_plan_schema::data::ContractWire;
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire};
use startup::{alone, joined, target};
use std::cell::RefCell;
use std::sync::LazyLock;
use two_gpus::four::{open_config, FOUR};

#[path = "support/open_two_gpus.rs"]
mod startup;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

static FOURFOLD: LazyLock<Result<(OpenConfig, Pins), String>> = LazyLock::new(open_config);

/// Opens the right config as `change` leaves it, and closes it: why it was refused, and the GPUs
/// that opened.
fn open(change: impl FnOnce(&mut OpenConfig)) -> (Option<OpenRefusedWire>, Vec<i32>) {
    let (c, by) = FOURFOLD
        .as_ref()
        .unwrap_or_else(|e| panic!("the small model for four: {e}"));
    let (mut c, by) = (c.clone(), copy_of(by));
    change(&mut c);
    let gpus = RefCell::new(vec![]);
    let why = match open_as_root(c, target(&gpus, by, (None, None, None), pinned_collectives))
        .map(|s| s.close())
    {
        Ok(Ok(_closed)) => None,
        Ok(Err(why)) => panic!("the close: {why:?}"),
        Err(n) => Some(n.into_parts().0),
    };
    (why, gpus.into_inner())
}

/// The plans open on four GPUs, which are the ranks of one group, rank `i` on the `i`-th.
#[test]
fn four_gpus_open_as_one_group() {
    alone("four_gpus_open_as_one_group", || {
        let _before = take_calls();
        let (why, gpus) = open(|_| ());
        assert_eq!((why, gpus), (None, vec![0, 1, 2, 3]));
        let ranks = joined();
        let of: Vec<_> = ranks.iter().map(|c| (c.rank, c.nranks, c.device)).collect();
        assert_eq!(of, [(0, 4, 0), (1, 4, 1), (2, 4, 2), (3, 4, 3)]);
        assert!(ranks.iter().all(|c| c.group == ranks[0].group), "one group");
    });
}

/// The first contract with a launch on every GPU that `of` takes.
fn join(c: &mut OpenConfig, of: impl Fn(&ContractWire) -> bool) -> &mut ContractWire {
    let over_all = |k: &&mut ContractWire| {
        k.events
            .first()
            .is_some_and(|e| e.launches.len() == FOUR.len())
            && of(k)
    };
    c.plan
        .contracts
        .iter_mut()
        .find(over_all)
        .expect("a join of four")
}

/// What each of the faults below is refused for, in their order.
const REASONS: [&str; 5] = [
    "parts table has a use whose parts are not one ascending interval each that cover the extent",
    "a body node is not a computed node of the derived graph with the contract's op and inputs",
    "no entry fact or earlier output stores the read verbatim",
    "an event's view touches a buffer on no device of its launches",
    "Some(Table)",
];

/// Each planted fault is refused for its own reason, and no GPU opens for it.
#[test]
fn a_wrong_part_a_wrong_gather_and_a_wrong_gpu_are_refused() {
    alone(
        "a_wrong_part_a_wrong_gather_and_a_wrong_gpu_are_refused",
        || {
            type Plant = fn(&mut OpenConfig);
            let faults: [(&str, Plant); 5] = [
                ("the third part of a node is the second once more", |c| {
                    let p = &mut c.plan.reference_graph.parts[0];
                    p.parts[2] = p.parts[1].clone();
                }),
                ("a gather whose third and fourth shard are exchanged", |c| {
                    join(c, |k| k.events.len() > 1).body[0].args.swap(2, 3);
                }),
                (
                    "a sum that takes the second part twice and the third never",
                    |c| {
                        let k = join(c, |k| k.events.len() == 1);
                        k.inputs[2] = k.inputs[1].clone();
                    },
                ),
                ("the third GPU's launch of a join on the fourth", |c| {
                    join(c, |_| true).events[0].launches[2].device = FOUR[3];
                }),
                ("three GPUs", |c| c.devices.truncate(3)),
            ];
            // Every fault is asked before any is judged, so a red run shows all of them.
            let said = faults.map(|(what, plant)| {
                let (why, gpus) = open(plant);
                assert!(gpus.is_empty(), "{what}: {gpus:?} opened");
                format!("{what}: {why:?}")
            });
            let other = said
                .iter()
                .zip(REASONS)
                .filter(|(said, reason)| !said.contains(reason));
            assert_eq!(other.collect::<Vec<_>>(), []);
        },
    );
}
