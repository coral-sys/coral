//! Two plans over one memory. Allocation 0 holds a kept value (buffer 0, which an entry fact of
//! plan 0 stores), and allocation 1 is scratch whose size is a parameter. Each control changes one
//! thing and is refused by its name.
use super::check_kept_allocation_ranges;
use crate::session::homes::FrameFault;
use coral_collections::ragged::Ragged;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_spec::model::value::WordKindData;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(c: i64) -> AffineData {
    AffineData {
        linear: lin(c, vec![]),
        words: vec![],
    }
}

/// A tile of 64 bytes per row, with parameter 0 as the number of rows.
fn rows() -> LinearData {
    lin(0, vec![(64, VarData::Param(ParamIx(0)))])
}

/// Allocation 0 has the tiles `kept`, and buffer 0 is its tile `first`. Allocation 1 is the scratch
/// tile.
fn frame(kept: Vec<LinearData>, first: u64) -> FrameData {
    FrameData {
        params: vec![(1, 8)],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: kept,
            },
            AllocData {
                device: 0,
                tiles: vec![rows()],
            },
        ],
        buffers: vec![
            BufferData {
                alloc: 0,
                first,
                count: 1,
            },
            BufferData {
                alloc: 1,
                first: 0,
                count: 1,
            },
        ],
    }
}

/// The frame that is accepted: the kept tile is the first, with 256 bytes.
fn served() -> FrameData {
    frame(vec![lin(256, vec![])], 0)
}

/// A frame like that of a KV pool: a constant tile, then the pages, whose count is parameter 0,
/// from `lo` to `hi`. The kept buffer extends to the end.
fn pool(lo: i64, hi: i64) -> FrameData {
    FrameData {
        params: vec![(lo, hi)],
        buffers: vec![
            BufferData {
                alloc: 0,
                first: 0,
                count: 2,
            },
            BufferData {
                alloc: 1,
                first: 0,
                count: 1,
            },
        ],
        ..frame(vec![lin(64, vec![]), rows()], 0)
    }
}

/// An entry fact that stores a value in buffer 0.
fn kept_fact() -> AssertData {
    let cell = CellData {
        buffer: BufferIx(0),
        offset: aff(0),
        width: 4,
    };
    let view = ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: aff(0),
        index: aff(0),
        element: aff(0),
        pin: None,
    };
    AssertData::Stores { view, target }
}

fn plan(frame: FrameData, entry: Vec<AssertData>) -> PlanData {
    PlanData {
        units: vec![],
        streams: 1,
        entry,
        exit: vec![],
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    }
}

/// Plan 0 has the frame `first` and keeps buffer 0. Plan 1 has the frame `other`.
fn deployment(first: FrameData, other: FrameData) -> DeploymentData {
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
            kind: DeviceKindData::Device {
                backend: "cpu:test".into(),
            },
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
        contracts: vec![],
        plans: vec![plan(first, vec![kept_fact()]), plan(other, vec![])],
    }
}

/// The number of homes.
const HOMES: usize = 4;

/// Homes 0 (the kept one), 1 to 3 (scratch); `ats[p][a]` is the home of allocation `a` of plan `p`.
fn check(d: &DeploymentData, ats: [[usize; 2]; 2]) -> Result<(), FrameFault> {
    check_kept_allocation_ranges(d, &Ragged::from_rows(&[&ats[0], &ats[1]]), HOMES)
}

#[test]
fn one_kept_home_passes_with_scratch_homes_apart_or_shared() {
    let d = deployment(served(), served());
    assert_eq!(check(&d, [[0, 1], [0, 2]]), Ok(()));
    assert_eq!(check(&d, [[0, 1], [0, 1]]), Ok(()));
}

#[test]
fn a_kept_buffer_after_a_tile_a_parameter_sizes_is_refused() {
    let moved = frame(vec![rows(), lin(256, vec![])], 1);
    assert_eq!(
        check(&deployment(moved.clone(), moved), [[0, 1], [0, 2]]),
        Err(FrameFault::KeptMoves(0, 0))
    );
}

#[test]
fn a_kept_buffer_whose_own_size_is_a_parameter_is_refused_with_a_tile_after_it() {
    // The size of the kept tile is set by parameter 0, so the tile after it moves.
    let sized = frame(vec![rows(), lin(256, vec![])], 0);
    assert_eq!(
        check(&deployment(sized.clone(), sized), [[0, 1], [0, 2]]),
        Err(FrameFault::KeptMoves(0, 0))
    );
}

#[test]
fn a_paged_pool_that_runs_to_its_allocations_end_passes() {
    assert_eq!(
        check(&deployment(pool(8, 8), pool(8, 8)), [[0, 1], [0, 2]]),
        Ok(())
    );
}

#[test]
fn a_pool_of_two_sizes_is_refused() {
    // The other plan has 7 pages, or a record of it chooses 1 to 8, or a record of the plan that
    // keeps the pool chooses.
    for (one, two, at) in [
        (pool(8, 8), pool(7, 7), 1),
        (pool(8, 8), pool(1, 8), 1),
        (pool(1, 8), pool(1, 8), 0),
    ] {
        assert_eq!(
            check(&deployment(one, two), [[0, 1], [0, 2]]),
            Err(FrameFault::KeptSize(at, 0))
        );
    }
}

#[test]
fn a_plan_with_the_kept_buffer_in_another_home_is_refused() {
    let d = deployment(served(), served());
    assert_eq!(
        check(&d, [[0, 1], [2, 1]]),
        Err(FrameFault::KeptElsewhere(1, 0))
    );
}

/// The deployment of two `served` frames, with allocation 0 on a host and buffer 0 a
/// weight's file there.
fn file_deployment() -> DeploymentData {
    let mut d = deployment(served(), served());
    d.devices[0].kind = DeviceKindData::Host;
    d.reference_graph.kinds = vec![OpKindData::Weight];
    d.reference_graph.nodes = vec![NodeData {
        op: 0,
        inputs: vec![],
    }];
    d
}

#[test]
fn another_plan_may_use_the_number_of_a_weights_file() {
    // Buffer 0 of plan 1 has the file's number, device and tiles, but is a different buffer: it has
    // a home of its own.
    let d = file_deployment();
    assert_eq!(check(&d, [[0, 1], [2, 1]]), Ok(()));
    // In the file's home it is refused, and so is other scratch.
    assert_eq!(
        check(&d, [[0, 1], [0, 1]]),
        Err(FrameFault::KeptRangeShared(1, 0))
    );
    assert_eq!(
        check(&d, [[0, 1], [2, 0]]),
        Err(FrameFault::KeptRangeShared(1, 1))
    );
}

#[test]
fn a_weights_file_that_a_parameter_moves_is_refused() {
    let mut d = file_deployment();
    d.plans[0].frame = frame(vec![rows(), lin(256, vec![])], 1);
    assert_eq!(
        check(&d, [[0, 1], [2, 1]]),
        Err(FrameFault::KeptMoves(0, 0))
    );
}

#[test]
fn scratch_under_the_kept_number_in_its_home_is_refused() {
    // Allocation 0 of plan 1 has 128 bytes. It is another buffer with the kept number, so plan 1
    // does not have the kept buffer.
    let d = deployment(served(), frame(vec![lin(128, vec![])], 0));
    assert_eq!(
        check(&d, [[0, 1], [0, 2]]),
        Err(FrameFault::KeptRangeShared(1, 0))
    );
}

#[test]
fn another_plans_scratch_in_the_kept_home_is_refused() {
    let d = deployment(served(), frame(vec![lin(128, vec![])], 0));
    assert_eq!(
        check(&d, [[0, 1], [2, 0]]),
        Err(FrameFault::KeptRangeShared(1, 1))
    );
}

/// An integer entry fact of plan 0 that reads a word of buffer 1 (the scratch allocation), like the
/// page table that a record carries.
fn word_fact() -> AssertData {
    let word = WordData {
        buffer: BufferIx(1),
        index: lin(0, vec![]),
        kind: WordKindData::U32,
    };
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word)],
        },
    }
}

#[test]
fn a_buffer_an_integer_entry_fact_reads_needs_one_home_too() {
    // Plan 0 also states an integer fact over a word of buffer 1. If plan 1 puts that allocation in
    // another home, it is refused, as for a kept buffer. With one home for both it passes. The
    // scratch allocation has a fixed size of 128 bytes here, so only its home matters.
    let fixed = FrameData {
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![lin(256, vec![])],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(128, vec![])],
            },
        ],
        ..served()
    };
    let mut d = deployment(fixed.clone(), fixed);
    d.plans[0].entry.push(word_fact());
    assert_eq!(
        check(&d, [[0, 1], [0, 2]]),
        Err(FrameFault::KeptElsewhere(1, 1))
    );
    assert_eq!(check(&d, [[0, 1], [0, 1]]), Ok(()));
}

/// Plan 1 keeps a buffer 0 of its own, of 128 bytes. That plan 0's buffer 0 has one home says
/// nothing of it: it is asked for itself, and refused where plan 0's scratch lies in its home.
#[test]
fn an_answer_is_not_taken_for_another_buffer_of_the_same_number() {
    let mut d = deployment(served(), frame(vec![lin(128, vec![])], 0));
    d.plans[1].entry.push(kept_fact());
    assert_eq!(check(&d, [[0, 3], [2, 1]]), Ok(()));
    assert_eq!(
        check(&d, [[0, 2], [2, 1]]),
        Err(FrameFault::KeptRangeShared(0, 1))
    );
}

/// An allocation without a home yet has a number past all of them (`place::NO_RANGE` is the largest
/// there is). As scratch it is nobody's neighbour, and costs no list; as the kept buffer's it is
/// refused.
#[test]
fn an_allocation_without_a_home_is_left_out_and_a_kept_one_refused() {
    let d = deployment(served(), served());
    assert_eq!(check(&d, [[0, usize::MAX], [0, HOMES]]), Ok(()));
    for none in [HOMES, usize::MAX] {
        assert_eq!(
            check(&d, [[none, 1], [none, 2]]),
            Err(FrameFault::KeptMoves(0, 0))
        );
    }
}
