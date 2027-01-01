//! **Several ranks on one device** (`Placement::devices` names it more than once): the device table
//! has one row for each device and the reading host's behind them, and what lies on a device once
//! is there once. On the plans of Llama 3.1 8B, cut in two for the MI210: both halves on device 1,
//! and beside it one half on each of two devices. No kernel of the MI210 joins two halves on one
//! device, so only the plans are looked at here and nothing runs them.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_model_llama31::{tp2::HALVES, Llama31};
use coral_plan_schema::data::DeviceKindWire;
use coral_plan_schema::planned::{BufferContent, Placement};
use coral_plan_schema::token_step::TokenFamily;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::Plans;
use coral_test_plans::config;
use coral_test_plans::llama::{catalog, pages, placement, EIGHT_B};
use coral_test_plans::start::check_placement;
use std::collections::BTreeSet;

/// The plans of two ranks on these devices.
fn on(devices: &[u64]) -> Result<Plans, String> {
    by(devices, Parallelism::of(&[2], &HALVES))
}

fn by(devices: &[u64], ranks: Parallelism<'_>) -> Result<Plans, String> {
    let m = Llama31
        .read(config(EIGHT_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let at = Placement {
        devices: devices.to_vec(),
        ..placement(2)
    };
    plans_on_gpus(&m, &ranks, &catalog(), &at).map_err(|e| format!("{e:?}"))
}

/// The row of the reading host: that of the buffers that the outputs are read from.
fn read_on(p: &Plans) -> BTreeSet<u64> {
    let plans = p.deployment.plans.iter().zip(&p.plans);
    plans
        .flat_map(|(plan, out)| {
            let outboxes = out
                .homes
                .iter()
                .filter(|(_, h, _)| matches!(h, Home::Outbox(_)));
            outboxes.map(|(_, _, b)| {
                let b = &plan.frame.buffers[b.0 as usize];
                plan.frame.allocs[b.alloc as usize].device
            })
        })
        .collect()
}

/// Every row that memory lies on, a launch runs on or a copy names.
fn named(p: &Plans) -> BTreeSet<u64> {
    let d = &p.deployment;
    let memory = d
        .plans
        .iter()
        .flat_map(|p| &p.frame.allocs)
        .map(|a| a.device);
    let launches = d
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches);
    memory
        .chain(launches.flat_map(|l| [Some(l.device), l.peer]).flatten())
        .collect()
}

#[test]
fn a_device_has_one_row_whatever_number_of_ranks_is_on_it() {
    for (devices, count) in [(&[1, 1], 1), (&[1, 2], 2)] {
        let p = on(devices).expect("plans");
        let rows: Vec<(bool, u64)> = (p.deployment.devices.iter())
            .map(|d| (matches!(d.kind, DeviceKindWire::Host), d.ordinal))
            .collect();
        let mut right = vec![(true, 0)];
        right.extend((0..count).map(|ordinal| (false, ordinal)));
        right.push((true, 1));
        assert_eq!(rows, right, "ranks on {devices:?}");
        assert_eq!(
            read_on(&p),
            BTreeSet::from([count + 1]),
            "ranks on {devices:?}"
        );
        assert_eq!(named(&p), (0..=count + 1).collect(), "ranks on {devices:?}");
    }
}

/// What a server's start asks of what the builder says: the pages of a store on a device are those
/// of all ranks there, each device has one table of pages, and one name on a device is one piece of
/// memory.
#[test]
fn a_start_takes_what_is_said_of_a_shared_device() {
    let sizing = [pages(2).into(), 0, 0, 0, 32];
    let ranks = Parallelism::of(&[2], &HALVES);
    let cases = [
        (&[1, 1], ranks),
        (&[1, 2], ranks),
        (&[1, 1], ranks.on_whole_arrays()),
    ];
    for (devices, ranks) in cases {
        let p = by(devices, ranks).expect("plans");
        let uses = p.uses().expect("their uses");
        assert_eq!(
            coral_server_startup::check_uses(&p.deployment, &uses),
            Ok(()),
            "ranks on {devices:?}"
        );
        let on_devices: BTreeSet<u64> = devices.iter().copied().collect();
        for (plan, u) in p.deployment.plans.iter().zip(&uses.plans) {
            let of =
                |b: &u64| plan.frame.allocs[plan.frame.buffers[*b as usize].alloc as usize].device;
            let on_device = u
                .buffers
                .iter()
                .filter(|b| on_devices.contains(&of(&b.buffer.0)));
            let mut seen = BTreeSet::new();
            for b in on_device.clone() {
                let key = (of(&b.buffer.0), &b.name);
                assert!(
                    seen.insert(key),
                    "ranks on {devices:?}: two buffers are {key:?}"
                );
            }
            let tables = on_device.filter(|b| matches!(b.holds, BufferContent::BlockTable(_)));
            assert!(
                tables.count() <= on_devices.len(),
                "ranks on {devices:?}: tables"
            );
        }
        for dev in on_devices {
            let held = check_placement(&p, &sizing, dev, u64::MAX).expect("its memory");
            println!("ranks on {devices:?}, device {dev}: {} bytes", held.bytes);
        }
    }
}

/// Each device is a row of the table, so a number that is left out has no device and is refused by
/// name.
#[test]
fn devices_with_a_gap_are_refused() {
    for devices in [[1, 3], [2, 2], [0, 1]] {
        let why = on(&devices).err().expect("a refusal");
        assert!(why.contains("DeviceRows"), "{devices:?}: {why}");
    }
}
