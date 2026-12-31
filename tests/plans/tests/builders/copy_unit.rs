//! The copy unit every plan builder shares (`coral_plan_schema::copy`) passes the plan verifier's
//! copy check.
use coral_plan_devices::copy::check_copies;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire};
use coral_plan_schema::copy::{copy, Copier, CopySpan, CopyUnit};
use coral_test_plans::read::checked;

fn lin(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(constant: i64) -> AffineWire {
    AffineWire {
        linear: lin(constant, vec![]),
        words: vec![],
    }
}

/// Four rows of 8 two-byte numbers in buffer 1, from byte `start` on.
fn rows(start: i64) -> AssertWire {
    let offset = AffineWire {
        linear: lin(start, vec![(16, VarWire::Dim(0)), (2, VarWire::Dim(2))]),
        words: vec![],
    };
    let cells = vec![CellWire {
        buffer: BufferIxWire(1),
        offset,
        width: 2,
    }];
    let view = ViewWire {
        rank: 3,
        bounds: vec![lin(4, vec![]), lin(1, vec![]), lin(8, vec![])],
        guards: vec![],
        cells: cells.clone(),
        write_units: cells,
        codec: 0,
        lane: lin(0, vec![]),
    };
    let node = NodeIdWire {
        base: NodeIxWire(7),
        sub: 0,
    };
    AssertWire::Stores {
        view,
        target: TargetWire {
            node,
            group: aff(-1),
            index: aff(0),
            element: aff(0),
            pin: None,
        },
    }
}

/// The unit that copies them from the host (buffer 0) to a GPU, alone in a plan.
fn upload(goal_at: i64) -> DeploymentWire {
    let mut span = CopySpan::whole(BufferIxWire(0), 64);
    span.destination_offset = lin(goal_at, vec![]);
    let by = Copier {
        device: 1,
        peer: Some(0),
        digest: &[9; 32],
    };
    let CopyUnit { unit, contract, .. } = copy(|| rows(goal_at), &span, by).expect("a copy");
    let frame = FrameWire {
        params: vec![],
        allocs: (0..2)
            .map(|device| AllocWire {
                device,
                tiles: vec![],
            })
            .collect(),
        buffers: (0..2)
            .map(|alloc| BufferWire {
                alloc,
                first: 0,
                count: 1,
            })
            .collect(),
    };
    let device = |kind| DeviceWire {
        node: 0,
        kind,
        ordinal: 0,
    };
    let hist = HistoryWire {
        pad: None,
        padded: vec![],
    };
    DeploymentWire {
        policy: PolicyWire {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindWire::Host),
            device(DeviceKindWire::Device {
                backend: "hip:gfx90a".into(),
            }),
        ],
        reference_graph: GraphWire {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            hist,
        },
        cert: vec![],
        contracts: vec![contract],
        plans: vec![PlanWire {
            units: vec![unit],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame,
            captured: None,
            hints: vec![],
        }],
    }
}

#[test]
fn the_shared_copy_unit_passes() {
    assert_eq!(check_copies(&checked(&upload(0)), &mut 0), Ok(()));
    assert_eq!(check_copies(&checked(&upload(128)), &mut 0), Ok(()));
    // The check runs on this plan: a copy that says it moves fewer bytes than its views do is
    // refused.
    let mut short = upload(0);
    short.contracts[0].events[0].launches[0].args[2] = ArgWire::Scalar {
        value: aff(63),
        width: 8,
    };
    assert!(check_copies(&checked(&short), &mut 0).is_err());
}
