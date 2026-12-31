//! **The memory of a session on the paged plans, from the engine's placement to the check at
//! open**: the arena gives each device home (`allocate_device_range`) that
//! `place_allocation_ranges` asks for, one of them the storage that every serving plan shares, and
//! the session takes the list. One byte less for that home is refused by name, and so are two
//! allocations of one plan in one home.
use crate::names::device_table::open_table;
use coral_simulated_backend::backend::{CpuOpener, CpuRanges};
use coral_simulated_driver::device::KernelTable;
use coral_cpu_kernels::TARGET;
use coral_runtime_execution::session::homes::kept::Ragged;
use coral_runtime_execution::session::homes::opened::{AllocationRangesRefusal, SessionAllocations};
use coral_runtime_execution::session::homes::{FrameFault, AllocationRange};
use coral_runtime_execution::session::made_homes::allocate_device_range;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::arena::StartupArena;
use coral_runtime_plugin::plugin::open::AtDevice;
use coral_test_plans::homes::{allocation_range_list, shared_allocation_ranges, storage};
use coral_test_plans::tiny::paged::build_paged;
use vstd::prelude::Ghost;

/// What the session's check says of the plans of `d` with the table `of` of their homes: the device
/// homes from the arena of one CPU handle on row 1, home `short.0` with `short.1` bytes less than
/// asked for, and the host homes below them.
fn opened(
    d: &DeploymentData,
    of: Ragged<usize>,
    short: (usize, u64),
) -> Result<Option<AllocationRangesRefusal>, String> {
    let asks = place_allocation_ranges(d).map_err(|e| format!("{e:?}"))?.0;
    let sized = allocation_range_list(d, &shared_allocation_ranges(d));
    let above = sized
        .iter()
        .map(|h| h.first + h.size)
        .max()
        .unwrap_or(4096)
        .next_multiple_of(256);
    let ranges = CpuRanges {
        host_first: 0,
        host_size: 0,
        dev_first: above,
        dev_size: 1 << 30,
    };
    let opener = CpuOpener {
        number: 0,
        table: KernelTable::new(vec![]).map_err(|e| format!("{e:?}"))?,
        ranges,
    };
    let rows: Vec<Option<&str>> = (0..d.devices.len())
        .map(|r| (r == 1).then_some(TARGET))
        .collect();
    let parts = open_table(
        &rows,
        vec![AtDevice {
            device_id: 1,
            home: 0,
            opener,
        }],
    )
    .map_err(|e| format!("{e:?}"))?;
    let mut arena = StartupArena::new(
        parts.session,
        (parts.devs, parts.comms),
        parts.hosts,
        1 << 30,
        Ghost::assume_new(),
    )
    .map_err(|e| format!("{e:?}"))?;
    let mut list: Vec<AllocationRange> = vec![];
    for (h, ask) in asks.iter().enumerate() {
        assert_eq!(ask.device, 1, "one device");
        let size = ask.size - if h == short.0 { short.1 } else { 0 };
        arena = allocate_device_range(Ghost::assume_new(), arena, 0, (size, 0), &mut list)
            .map_err(|e| format!("{e:?}"))?;
    }
    list.extend(&sized[asks.len()..]);
    let names = arena.freeze(false).map_err(|e| format!("{e:?}"))?.names;
    Ok(SessionAllocations::open(d, list, of, &names, 1).err())
}

#[test]
fn the_arena_gives_one_storage_for_every_plan() -> Result<(), String> {
    let d = build_paged()?.deployment;
    let of = shared_allocation_ranges(&d);
    assert_eq!(opened(&d, of.clone(), (0, 0))?, None);
    // One byte less: the first plan that needs all of the storage's home does not fit.
    let shared = of.row(0)[storage(&d.plans[0], 1).ok_or("no storage")?];
    let bytes = |q: usize, a: usize| {
        d.plans[q].frame.allocs[a]
            .tiles
            .iter()
            .map(|t| t.constant)
            .sum::<i64>()
    };
    let there =
        (0..d.plans.len()).filter_map(|q| Some((q, of.row(q).iter().position(|h| *h == shared)?)));
    let there: Vec<(usize, usize)> = there.collect();
    assert!(there.len() > 1, "several plans share it");
    let most = there.iter().map(|(q, a)| bytes(*q, *a)).max();
    let (plan, a) = *there
        .iter()
        .find(|(q, a)| Some(bytes(*q, *a)) == most)
        .ok_or("no plan")?;
    assert_eq!(
        opened(&d, of, (shared, 1))?,
        Some(AllocationRangesRefusal::Plan {
            plan,
            why: FrameFault::Outgrown(a)
        })
    );
    Ok(())
}

/// Control: plan 0's storage and another allocation that its records use at the same time, in one
/// home.
#[test]
fn two_allocations_of_one_plan_in_one_home_are_refused() -> Result<(), String> {
    let d = build_paged()?.deployment;
    let of = shared_allocation_ranges(&d);
    let a = storage(&d.plans[0], 1).ok_or("no storage")?;
    let homes = of.row(0);
    // The homes for a record's own allocations follow the kept ones, and the storage, the largest,
    // has the first of them.
    let own =
        |b: &usize| *b != a && homes[*b] > homes[a] && d.plans[0].frame.allocs[*b].device == 1;
    let b = (0..homes.len())
        .find(own)
        .ok_or("no second allocation of a record's own")?;
    let mut rows: Vec<Vec<usize>> = of.iter().map(<[usize]>::to_vec).collect();
    rows[0][b] = rows[0][a];
    let why = AllocationRangesRefusal::Plan {
        plan: 0,
        why: FrameFault::SharedRange(a.min(b), a.max(b)),
    };
    assert_eq!(opened(&d, rows.into_iter().collect(), (0, 0))?, Some(why));
    Ok(())
}
