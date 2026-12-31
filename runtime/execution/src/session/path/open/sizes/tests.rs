//! The homes that a caller proposes, checked against two plans on a host (0) and two GPUs (1
//! and 2). The check needs no device, so a refusal costs no driver call.
use super::{check_device_ranges, check_slot_hosts, load_only_slots, SlotNeed};
use crate::session::homes::kept::Ragged;
use crate::session::path::open::memory::pinned_lens;
use crate::session::path::open::PathRefused;
use crate::session::path::place::tests::{deployment, plan};
use crate::session::path::place::AllocationRangeRequest;
use crate::session::path::take::{PlanTakes, SlotTake};
use coral_runtime_runner::runner::plan_events::sources::PlanSources;
use vstd::prelude::Ghost;

/// The answer for `homes`, given as (device, bytes). Plan 0's allocations are at homes 0 and 1,
/// plan 1's at home 0.
fn checked(homes: &[(u64, u64)]) -> Result<(), PathRefused> {
    let d = deployment(vec![
        plan(vec![], &[(1, 8), (2, 8)]),
        plan(vec![], &[(1, 8)]),
    ]);
    let homes: Vec<AllocationRangeRequest> = homes
        .iter()
        .map(|&(device, size)| AllocationRangeRequest {
            device,
            size,
            copied: false,
        })
        .collect();
    check_device_ranges(&d, &Ragged::from_rows(&[&[0, 1], &[0]]), &homes)
}

/// No plan uses the last home. On a GPU that is memory that nobody reads; elsewhere no opened
/// device could provide it.
#[test]
fn a_home_that_no_plan_uses_is_on_a_gpu_or_refused_by_name() {
    let used = [(1, 8), (2, 8)];
    assert!(checked(&used).is_ok());
    assert!(checked(&[used[0], used[1], (2, 8)]).is_ok());
    // The host, the first device past the table, and the largest number.
    for off in [0, 3, u64::MAX] {
        let got = checked(&[used[0], used[1], (off, 8)]);
        assert!(
            matches!(got, Err(PathRefused::RangeOnNoGpu { home: 2, row }) if row == off),
            "row {off}: {got:?}"
        );
    }
}

/// The answer names the first wrong home, and an empty home is refused.
#[test]
fn a_used_home_off_its_gpu_and_an_empty_one_are_refused() {
    assert!(matches!(
        checked(&[(0, 8), (2, 8)]),
        Err(PathRefused::RangeOnNoGpu { home: 0, row: 0 })
    ));
    assert!(matches!(
        checked(&[(2, 8), (2, 8)]),
        Err(PathRefused::Home { plan: 0, alloc: 0 })
    ));
    assert!(matches!(
        checked(&[(1, 8), (2, 8), (2, 0)]),
        Err(PathRefused::EmptyRange { home: 2 })
    ));
}

/// A plan that takes one slot of `len` bytes for GPU 1 on host `host`: an outbox if `read`.
fn takes(host: u64, len: u64, read: bool) -> PlanTakes {
    let from = PlanSources {
        of: vec![],
        slots: vec![],
        outboxes: vec![],
        inputs: vec![],
    };
    PlanTakes {
        read_sources: from,
        host: 0,
        takes: vec![SlotTake {
            gpu: 1,
            host,
            buffer: 0,
            len,
            is_outbox: read,
        }],
        leaves: vec![],
    }
}

/// Slots are counted without their host, so two plans may not want one length on two hosts.
/// A plan that copies takes none of these slots, since its data stays in the host cache
/// buffers.
#[test]
fn one_length_on_two_host_rows_is_refused_but_of_a_plan_that_copies() {
    for read in [false, true] {
        let plans = [takes(0, 64, read), takes(3, 64, read)];
        let got = check_slot_hosts(&plans, &[false, false]);
        assert!(
            matches!(got, Err(PathRefused::TwoRows { gpu: 1, len: 64 })),
            "read {read}: {got:?}"
        );
        assert!(
            check_slot_hosts(&plans, &[false, true]).is_ok()
                && check_slot_hosts(&plans, &[true, false]).is_ok(),
            "read {read}"
        );
    }
    // Another length, or the other direction, is another kind of slot.
    assert!(check_slot_hosts(
        &[takes(0, 64, false), takes(3, 65, false), takes(3, 64, true)],
        &[false; 3]
    )
    .is_ok());
    // A copying plan between them does not hide the conflict.
    let three = [
        takes(0, 64, false),
        takes(5, 64, false),
        takes(3, 64, false),
    ];
    assert!(matches!(
        check_slot_hosts(&three, &[false, true, false]),
        Err(PathRefused::TwoRows { gpu: 1, len: 64 })
    ));
}

/// For each length in `lens`, whether the load's slot of that length is for one copy only. Plan 0
/// is the load, and the block table has 8 rows of 4 words.
fn of_the_load(lens: &[u64], read: bool, others: &[PlanTakes]) -> Vec<bool> {
    let slots = |len: u64| SlotTake {
        gpu: 1,
        host: 0,
        buffer: 0,
        len,
        is_outbox: read,
    };
    let needs: Vec<SlotNeed> = lens
        .iter()
        .map(|&len| SlotNeed {
            slot: slots(len),
            count: 1,
        })
        .collect();
    let load = PlanTakes {
        takes: lens.iter().map(|&len| slots(len)).collect(),
        ..takes(0, 0, read)
    };
    let plans: Vec<PlanTakes> = std::iter::once(load)
        .chain(others.iter().map(|p| PlanTakes {
            takes: p.takes.clone(),
            ..takes(0, 0, read)
        }))
        .collect();
    load_only_slots(&needs, &plans, 0, &[(8, 4)], Ghost::assume_new())
}

/// A slot of the load is for one copy if nothing after the load takes a slot of that length. Each
/// length is judged by itself.
#[test]
fn a_slot_that_the_load_alone_takes_is_for_one_copy() {
    assert_eq!(of_the_load(&[1024, 2048], false, &[]), [true, true]);
    // Another plan stages the same number of bytes, on whichever GPU: that slot is used again and
    // again.
    assert_eq!(
        of_the_load(
            &[1024, 2048],
            false,
            &[takes(0, 512, false), takes(0, 2048, false)]
        ),
        [true, false]
    );
    // An outbox of that length takes no staging slot.
    assert_eq!(of_the_load(&[1024], false, &[takes(0, 1024, true)]), [true]);
    // A table update may take a run as long as the whole table, 128 bytes, but none longer.
    assert_eq!(
        of_the_load(&[64, 128, 132], false, &[]),
        [false, false, true]
    );
}

/// **The pinned lengths requested from the arena are those of the reusable slots**, each as often
/// as it is needed. A slot for one copy is left out.
#[test]
fn the_lengths_to_be_pinned_leave_out_the_slots_for_one_copy() {
    let need = |len, count| SlotNeed {
        slot: SlotTake {
            gpu: 1,
            host: 0,
            buffer: 0,
            len,
            is_outbox: false,
        },
        count,
    };
    let needs = [need(1024, 1), need(64, 3), need(2048, 1)];
    assert_eq!(pinned_lens(&needs, &[true, false, true]), [64, 64, 64]);
    assert_eq!(pinned_lens(&needs, &[false; 3]), [1024, 64, 64, 64, 2048]);
}

/// A readback goes into an outbox, and an outbox is never for one copy only.
#[test]
fn an_outbox_is_never_for_one_copy() {
    assert_eq!(of_the_load(&[1024, 2048], true, &[]), [false, false]);
}
