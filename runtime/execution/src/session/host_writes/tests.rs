//! The startup checks of where buffers lie, over one plan of one unit whose event writes buffer 0
//! and reads buffer 1.
//!
//! The check of the written buffers passes if buffer 0 has a home that is no source. It refuses by
//! name a home in an inbox or a weight, a home that is not in the list of kinds, and a plan without
//! a list of allocation homes.
//!
//! The check of the unwritten buffers looks at buffer 1. It passes in an inbox, and in a weight
//! only if the plan is the load plan. If the event is a copy from the host to a GPU, buffer 1
//! passes in a slot, where an earlier copy left its bytes, and is refused in an inbox.
use super::placed::{check_sources_placed, SourceUnplaced};
use super::{check_sources_unwritten, SourceWritten};
use crate::session::homes::{AllocationRangeKind, AllocationRange};
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::data::{
    AffineData, AllocData, BindingData, BufferData, CellData, ContractData, DeploymentData,
    DeviceData, DeviceKindData, EventData, FrameData, LaunchData, LinearData, PlanData, PolicyData,
    UnitData, ViewData, WordData,
};
use coral_collections::ragged::Ragged;
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx};
use coral_spec::model::value::WordKindData;

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff(c: i64) -> AffineData {
    AffineData {
        linear: lin(c),
        words: vec![],
    }
}

/// Eight bytes of buffer `b`. `write`: the view writes them too.
fn view(b: u64, write: bool) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: aff(0),
        width: 1,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(8)],
        guards: vec![],
        cells: vec![cell()],
        write_units: if write { vec![cell()] } else { vec![] },
        codec: 0,
        lane: lin(0),
    }
}

/// One plan, one unit: its event reads buffer 1 (allocation 1) and writes buffer 0 (allocation 0),
/// both on the host.
fn deployment() -> DeploymentData {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![view(1, false)],
        writes: vec![view(0, true)],
        int_pre: vec![],
        int_post: vec![],
    };
    let contract = ContractData {
        events: vec![event],
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let unit = UnitData {
        contract: ContractIx(0),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0),
            item_index: aff(0),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let alloc = || AllocData {
        device: 0,
        tiles: vec![lin(8)],
    };
    let plan = PlanData {
        units: vec![unit],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        captured: None,
        hints: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![alloc(), alloc()],
            buffers: vec![
                BufferData {
                    alloc: 0,
                    first: 0,
                    count: 1,
                },
                BufferData {
                    alloc: 1,
                    first: 0,
                    count: 1,
                },
            ],
        },
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![DeviceData {
            node: 0,
            kind: DeviceKindData::Host,
            ordinal: 0,
        }],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![contract],
        plans: vec![plan],
    }
}

/// Homes 0, 1, ... of these kinds, 256 bytes each, one after another on device 0.
fn marked(kinds: &[AllocationRangeKind]) -> Vec<AllocationRange> {
    kinds
        .iter()
        .enumerate()
        .map(|(i, k)| AllocationRange {
            device: 0,
            first: 256 * i as u64,
            size: 256,
            kind: *k,
        })
        .collect()
}

/// Allocation 0 has home 0, allocation 1 has home 1.
fn homes() -> Ragged<usize> {
    Ragged::from_rows(&[&[0, 1]])
}

#[test]
fn a_written_slot_and_a_read_inbox_pass() {
    assert_eq!(
        check_sources_unwritten(
            &deployment(),
            &homes(),
            &marked(&[AllocationRangeKind::Slot, AllocationRangeKind::Inbox])
        ),
        Ok(())
    );
}

#[test]
fn a_written_buffer_homed_in_a_weight_is_refused() {
    let refused = Err(SourceWritten {
        plan: 0,
        unit: 0,
        buffer: 0,
    });
    assert_eq!(
        check_sources_unwritten(
            &deployment(),
            &homes(),
            &marked(&[AllocationRangeKind::Weight, AllocationRangeKind::Memory])
        ),
        refused
    );
}

#[test]
fn a_written_buffer_whose_home_has_no_kind_is_refused() {
    let refused = Err(SourceWritten {
        plan: 0,
        unit: 0,
        buffer: 0,
    });
    assert_eq!(
        check_sources_unwritten(
            &deployment(),
            &Ragged::from_rows(&[&[2, 1]]),
            &marked(&[AllocationRangeKind::Slot, AllocationRangeKind::Inbox])
        ),
        refused
    );
}

#[test]
fn a_plan_without_allocation_homes_is_refused() {
    let refused = Err(SourceWritten {
        plan: 0,
        unit: usize::MAX,
        buffer: u64::MAX,
    });
    assert_eq!(
        check_sources_unwritten(
            &deployment(),
            &Ragged::new(),
            &marked(&[AllocationRangeKind::Slot, AllocationRangeKind::Inbox])
        ),
        refused
    );
}

/// The check of the unwritten buffers, with buffer 1 in a home of kind `kind`. `load`: the index of
/// the load plan, if any.
fn unwritten_in(kind: AllocationRangeKind, load: Option<usize>) -> Result<(), SourceUnplaced> {
    check_sources_placed(
        &deployment(),
        &homes(),
        &marked(&[AllocationRangeKind::Slot, kind]),
        load,
    )
}

#[test]
fn an_unwritten_buffer_passes_in_an_inbox_and_in_a_weight_of_the_load_plan() {
    assert_eq!(unwritten_in(AllocationRangeKind::Inbox, None), Ok(()));
    assert_eq!(unwritten_in(AllocationRangeKind::Weight, Some(0)), Ok(()));
}

#[test]
fn an_unwritten_buffer_of_another_plan_in_a_weight_is_refused() {
    assert_eq!(
        unwritten_in(AllocationRangeKind::Weight, Some(1)),
        Err(SourceUnplaced { plan: 0, buffer: 1 })
    );
    assert_eq!(
        unwritten_in(AllocationRangeKind::Weight, None),
        Err(SourceUnplaced { plan: 0, buffer: 1 })
    );
}

#[test]
fn an_unwritten_buffer_whose_home_is_no_source_is_refused() {
    for kind in [
        AllocationRangeKind::Memory,
        AllocationRangeKind::Slot,
        AllocationRangeKind::Outbox,
    ] {
        assert_eq!(
            unwritten_in(kind, Some(0)),
            Err(SourceUnplaced { plan: 0, buffer: 1 }),
            "{kind:?}"
        );
    }
}

#[test]
fn a_host_buffer_that_no_event_names_is_refused_too() {
    let mut d = deployment();
    d.plans[0].frame.allocs.push(AllocData {
        device: 0,
        tiles: vec![lin(8)],
    });
    d.plans[0].frame.buffers.push(BufferData {
        alloc: 2,
        first: 0,
        count: 1,
    });
    let of = Ragged::from_rows(&[&[0, 1, 2]]);
    let list = marked(&[
        AllocationRangeKind::Slot,
        AllocationRangeKind::Inbox,
        AllocationRangeKind::Memory,
    ]);
    assert_eq!(
        check_sources_placed(&d, &of, &list, None),
        Err(SourceUnplaced { plan: 0, buffer: 2 })
    );
}

#[test]
fn a_buffer_on_a_device_outside_the_table_is_refused() {
    let mut d = deployment();
    d.plans[0].frame.allocs[1].device = 7;
    let list = marked(&[AllocationRangeKind::Slot, AllocationRangeKind::Inbox]);
    assert_eq!(
        check_sources_placed(&d, &homes(), &list, None),
        Err(SourceUnplaced { plan: 0, buffer: 1 })
    );
}

/// `deployment` with its event run by one launch on `device`, whose peer is `peer`. Device 1 is a
/// GPU, and buffer 0 lies there.
fn launched(device: u64, peer: Option<u64>) -> DeploymentData {
    let mut d = deployment();
    d.devices.push(DeviceData {
        node: 0,
        kind: DeviceKindData::Device {
            backend: String::new(),
        },
        ordinal: 0,
    });
    d.plans[0].frame.allocs[0].device = 1;
    d.contracts[0].events[0].launches = vec![LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    }];
    d
}

/// The check of the unwritten buffers of `d`, with buffer 0 on the GPU and buffer 1 in a home of
/// kind `kind`.
fn launched_source_in(d: &DeploymentData, kind: AllocationRangeKind) -> Result<(), SourceUnplaced> {
    check_sources_placed(
        d,
        &homes(),
        &marked(&[AllocationRangeKind::Memory, kind]),
        None,
    )
}

const FAR: SourceUnplaced = SourceUnplaced { plan: 0, buffer: 1 };

#[test]
fn a_slot_that_a_copy_to_the_card_reads_passes_unwritten() {
    assert_eq!(
        launched_source_in(&launched(1, Some(0)), AllocationRangeKind::Slot),
        Ok(())
    );
}

#[test]
fn a_slot_that_nobody_reads_is_refused() {
    let mut d = launched(1, Some(0));
    d.contracts[0].events[0].reads.clear();
    assert_eq!(launched_source_in(&d, AllocationRangeKind::Slot), Err(FAR));
}

#[test]
fn a_slot_that_only_host_code_reads_is_refused() {
    assert_eq!(
        launched_source_in(&launched(0, None), AllocationRangeKind::Slot),
        Err(FAR)
    );
}

#[test]
fn a_slot_that_only_a_launch_on_a_card_or_a_copy_between_cards_reads_is_refused() {
    assert_eq!(
        launched_source_in(&launched(1, None), AllocationRangeKind::Slot),
        Err(FAR)
    );
    assert_eq!(
        launched_source_in(&launched(1, Some(1)), AllocationRangeKind::Slot),
        Err(FAR)
    );
}

#[test]
fn a_slot_that_a_copy_of_another_plan_reads_is_refused() {
    let mut d = launched(1, Some(0));
    d.plans.push(PlanData {
        units: vec![],
        ..deployment().plans.remove(0)
    });
    d.plans[1].frame.allocs.remove(0);
    d.plans[1].frame.buffers = vec![BufferData {
        alloc: 0,
        first: 0,
        count: 1,
    }];
    let of = Ragged::from_rows(&[&[0, 1], &[1]]);
    let list = marked(&[AllocationRangeKind::Memory, AllocationRangeKind::Slot]);
    assert_eq!(
        check_sources_placed(&d, &of, &list, None),
        Err(SourceUnplaced { plan: 1, buffer: 0 })
    );
}

#[test]
fn a_copy_that_reads_an_inbox_or_a_weight_is_refused() {
    for kind in [AllocationRangeKind::Inbox, AllocationRangeKind::Weight] {
        assert_eq!(
            launched_source_in(&launched(1, Some(0)), kind),
            Err(FAR),
            "{kind:?}"
        );
    }
}

#[test]
fn a_copy_whose_guard_loads_a_word_of_an_inbox_is_refused() {
    let mut d = launched(1, Some(0));
    let v = &mut d.contracts[0].events[0].reads[0];
    v.cells.clear();
    v.guards = vec![AffineData {
        linear: lin(0),
        words: vec![(
            1,
            WordData {
                buffer: BufferIx(1),
                index: lin(0),
                kind: WordKindData::I32,
            },
        )],
    }];
    assert_eq!(launched_source_in(&d, AllocationRangeKind::Inbox), Err(FAR));
}
