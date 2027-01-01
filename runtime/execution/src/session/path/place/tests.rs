//! Tests with plans on a host (0) and two GPUs (1 and 2). Every buffer is a whole allocation
//! and has its allocation's number.
use super::{place_allocation_ranges, NO_RANGE};
use crate::session::homes::kept::{check_kept_allocation_ranges, Ragged};
use crate::session::homes::opened::AllocationRangesRefusal;
use crate::session::homes::FrameFault;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_spec::model::value::WordKindData;

fn lin(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// A term that reads a word of each of `buffers`.
fn aff(buffers: &[u64]) -> AffineData {
    let word = |b: &u64| {
        (
            1,
            WordData {
                buffer: BufferIx(*b),
                index: lin(0),
                kind: WordKindData::U32,
            },
        )
    };
    AffineData {
        linear: lin(0),
        words: buffers.iter().map(word).collect(),
    }
}

/// A fact that stores a value in buffer `cell`, at an offset that a word of each of `words` gives.
fn stores(cell: u64, words: &[u64]) -> AssertData {
    let cells = vec![CellData {
        buffer: BufferIx(cell),
        offset: aff(words),
        width: 4,
    }];
    let view = ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells,
        write_units: vec![],
        codec: 0,
        lane: lin(0),
    };
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    AssertData::Stores {
        view,
        target: TargetData {
            node,
            group: aff(&[]),
            index: aff(&[]),
            element: aff(&[]),
            pin: None,
        },
    }
}

/// An integer fact that reads a word of `buffer`.
fn reads(buffer: u64) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(&[buffer]),
    }
}

/// A plan with the entry facts `entry` and with allocations on these devices, of these many bytes.
pub(in crate::session::path) fn plan(entry: Vec<AssertData>, allocs: &[(u64, i64)]) -> PlanData {
    let buffers = (0..allocs.len() as u64)
        .map(|alloc| BufferData {
            alloc,
            first: 0,
            count: 1,
        })
        .collect();
    let allocs = allocs
        .iter()
        .map(|(device, c)| AllocData {
            device: *device,
            tiles: vec![lin(*c)],
        })
        .collect();
    PlanData {
        units: vec![],
        streams: 1,
        entry,
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs,
            buffers,
        },
        captured: None,
        hints: vec![],
    }
}

pub(in crate::session::path) fn deployment(plans: Vec<PlanData>) -> DeploymentData {
    let gpu = |ordinal| DeviceData {
        node: 0,
        kind: DeviceKindData::Device {
            backend: "cpu:test".into(),
        },
        ordinal,
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
                ordinal: 0,
            },
            gpu(0),
            gpu(1),
        ],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: hist,
        },
        cert: vec![],
        contracts: vec![],
        plans,
    }
}

/// The homes, each with its device and bytes, and the home of each allocation.
type Placed = (Vec<(u64, u64)>, Vec<Vec<usize>>);

/// The placement of these plans, which must pass the check of the kept homes.
fn placed(plans: Vec<PlanData>) -> Placed {
    let d = deployment(plans);
    let Ok((homes, of)) = place_allocation_ranges(&d) else {
        panic!("a plan's sizes")
    };
    assert_eq!(check_kept_allocation_ranges(&d, &of, homes.len()), Ok(()));
    (
        homes.iter().map(|h| (h.device, h.size)).collect(),
        of.iter().map(<[usize]>::to_vec).collect(),
    )
}

/// Plan 0 keeps buffer 0. On GPU 1, its own allocations have 30 and 50 bytes, and plan 1's has 60.
/// The largest of each plan share a home. The two of plan 0 are in use in one record, so they have
/// two homes.
#[test]
fn the_largest_of_each_plan_share_a_home_and_two_of_one_plan_do_not() {
    let one = plan(
        vec![stores(0, &[])],
        &[(1, 100), (1, 30), (1, 50), (2, 70), (0, 64)],
    );
    let two = plan(vec![], &[(1, 100), (1, 60), (2, 90), (2, 0)]);
    let (homes, of) = placed(vec![one, two]);
    // The kept one, then plan 0's by size: GPU 2's, and GPU 1's first and second. The last is GPU
    // 2's second, for an allocation of plan 1 without a byte.
    assert_eq!(homes, [(1, 100), (2, 90), (1, 60), (1, 30), (2, 1)]);
    assert_eq!(of, [vec![0, 3, 2, 1, NO_RANGE], vec![0, 2, 1, 4]]);
}

/// A fact of a later plan names buffer 0, which the first plan has too, so both use one home. A
/// plan with a different allocation under that number does not have the buffer, and its allocation
/// is its own.
#[test]
fn every_plan_with_the_kept_buffer_shares_its_home_and_no_other() {
    let keeps = plan(vec![stores(0, &[])], &[(1, 100)]);
    let (homes, of) = placed(vec![
        plan(vec![], &[(1, 100)]),
        plan(vec![], &[(1, 101)]),
        keeps,
    ]);
    assert_eq!(
        (homes, of),
        (vec![(1, 100), (1, 101)], vec![vec![0], vec![1], vec![0]])
    );
}

/// A word that a fact reads must last like a value, whether an integer fact reads it or a stored
/// value's place depends on it.
#[test]
fn a_buffer_whose_words_an_entry_fact_reads_is_kept() {
    // Plan 1's own allocation is larger than the kept one, and still has another home.
    for fact in [reads(1), stores(0, &[1])] {
        let keeps = plan(vec![stores(0, &[]), fact], &[(1, 100), (1, 8), (1, 8)]);
        let (homes, of) = placed(vec![keeps, plan(vec![], &[(1, 100), (1, 8), (1, 900)])]);
        assert_eq!(
            (homes, of),
            (
                vec![(1, 100), (1, 8), (1, 900)],
                vec![vec![0, 1, 2], vec![0, 1, 2]]
            )
        );
    }
}

/// **What every plan has under one number lasts, also where no fact names it.** Buffer 1 is such a
/// one: a place that a program takes for good and gives back, and of which nothing is said. If it
/// were a record's own, plan 1's larger allocation would come to lie where plan 0 has it.
#[test]
fn a_buffer_that_every_plan_has_lasts_without_a_fact() {
    let (homes, of) = placed(vec![
        plan(vec![stores(0, &[])], &[(1, 100), (1, 8)]),
        plan(vec![], &[(1, 100), (1, 8), (1, 900)]),
    ]);
    assert_eq!(
        (homes, of),
        (
            vec![(1, 100), (1, 8), (1, 900)],
            vec![vec![0, 1], vec![0, 1, 2]]
        )
    );
    // A plan without it says that it is a record's own.
    let (homes, of) = placed(vec![
        plan(vec![stores(0, &[])], &[(1, 100), (1, 8)]),
        plan(vec![], &[(1, 100), (1, 900)]),
    ]);
    assert_eq!(
        (homes, of),
        (vec![(1, 100), (1, 900)], vec![vec![0, 1], vec![0, 1]])
    );
}

/// Control: the check refuses a placement that puts together what must be apart.
#[test]
fn another_plans_own_allocation_in_a_kept_home_is_refused() {
    let d = deployment(vec![
        plan(vec![stores(0, &[])], &[(1, 100), (1, 8)]),
        plan(vec![], &[(1, 100), (1, 8)]),
    ]);
    let together = Ragged::from_rows(&[&[0, 1], &[0, 0]]);
    assert!(check_kept_allocation_ranges(&d, &together, 2).is_err());
}

#[test]
fn a_size_below_zero_or_past_the_last_address_is_refused_by_name() {
    let refused = |allocs| {
        place_allocation_ranges(&deployment(vec![
            plan(vec![], &[(1, 8)]),
            plan(vec![], allocs),
        ]))
        .err()
    };
    assert_eq!(
        refused(&[(1, 8), (1, -8)]),
        Some(AllocationRangesRefusal::Plan {
            plan: 1,
            why: FrameFault::Tile(1)
        })
    );
    let mut d = deployment(vec![plan(vec![], &[(1, i64::MAX)])]);
    d.plans[0].frame.allocs[0].tiles = vec![lin(i64::MAX), lin(i64::MAX), lin(2)];
    assert_eq!(
        place_allocation_ranges(&d).err(),
        Some(AllocationRangesRefusal::Plan {
            plan: 0,
            why: FrameFault::Outgrown(0)
        })
    );
}
