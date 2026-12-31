//! The names of a session for tests, from a real arena, and the check at open of a deployment's
//! homes with them. Test code: it calls verified functions whose conditions only proofs check.
#![allow(dead_code, reason = "each test target uses part of the support")]
use coral_simulated_backend::backend::{CpuOpener, CpuRanges};
use coral_simulated_driver::device::KernelTable;
use coral_cpu_kernels::TARGET;
use coral_runtime_execution::session::homes::opened::{AllocationRangesRefusal, SessionAllocations};
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::arena::StartupArena;
use coral_runtime_plugin::plugin::host::HostSide;
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::open::AtDevice;
use coral_test_plans::homes::{allocation_range_list, shared_allocation_ranges};
use device_table::open_table;
use vstd::prelude::Ghost;

#[path = "device_table.rs"]
pub mod device_table;

/// The names of a new session above address `end`, and the side of its host row 1: from an arena of
/// one CPU handle on row 0 whose one buffer ends there. `None`: no number is above `end`.
pub fn names_above(end: u64) -> Option<(HostSide, HostAddresses)> {
    let first = end.saturating_sub(1) / 256 * 256;
    let ranges = CpuRanges {
        host_first: 0,
        host_size: 0,
        dev_first: first,
        dev_size: (u64::MAX - first).min(256),
    };
    let opener = CpuOpener {
        number: 0,
        table: KernelTable::new(vec![]).ok()?,
        ranges,
    };
    let p = open_table(
        &[Some(TARGET), None],
        vec![AtDevice {
            device_id: 0,
            home: 1,
            opener,
        }],
    )
    .ok()?;
    let arena = StartupArena::new(
        p.session,
        (p.devs, p.comms),
        p.hosts,
        0,
        Ghost::assume_new(),
    )
    .ok()?;
    let (arena, _) = arena.buffer(0, end - first, 0).ok()?;
    let mut x = arena.freeze(false).ok()?;
    Some((x.hosts.pop()?, x.names))
}

/// The check at open of `shared_allocation_ranges` at `allocation_range_list`, with the names of a
/// new session above them all.
pub fn ranges_at_open(d: &DeploymentData) -> Result<SessionAllocations, AllocationRangesRefusal> {
    let of = shared_allocation_ranges(d);
    let list = allocation_range_list(d, &of);
    let end = list
        .iter()
        .map(|h| h.first.saturating_add(h.size))
        .max()
        .unwrap_or(0);
    let (_, names) = names_above(end).ok_or(AllocationRangesRefusal::NoNames)?;
    SessionAllocations::open(d, list, of, &names, 1)
}
