//! A deployment of three plans: plan 0 uploads a block, plan 1 copies a page to the GPU, plan 2
//! reads a value back to the host. Each control changes one thing and must be refused by name.
use super::check_copied_allocation_ranges;
use crate::session::homes::FrameFault;
use coral_collections::ragged::Ragged;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// `bytes` bytes of buffer `b`, from the page that parameter `near` names; `None`: from the start.
fn block(b: u64, bytes: i64, near: Option<u64>) -> ViewData {
    let mut terms = vec![(1, VarData::Dim(0))];
    terms.extend(near.map(|p| (bytes, VarData::Param(ParamIx(p)))));
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: aff(lin(0, terms.clone())),
        width: 1,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(bytes, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// One copy between host 0 and GPU 1, which writes `to`.
fn copy(from: ViewData, to: ViewData) -> ContractData {
    let launch = LaunchData {
        device: 1,
        digest: vec![],
        kernel: 0,
        rank: 0,
        grid: vec![],
        block: vec![],
        args: vec![],
        peer: Some(0),
        comm: None,
    };
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![from],
        writes: vec![to],
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: vec![event],
        items: aff(lin(0, vec![])),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// Allocation 0 is a slot on the host, allocation 1 is `bytes` bytes on the GPU. Each has one
/// buffer, and there is one parameter from 0 to 3.
fn frame(bytes: i64) -> FrameData {
    FrameData {
        params: vec![(0, 3)],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![lin(64, vec![])],
            },
            AllocData {
                device: 1,
                tiles: vec![lin(bytes, vec![])],
            },
        ],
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
    }
}

/// An exit fact about a request's value: its group is a parameter, so a plan with this fact that
/// computes nothing is a copy.
fn of_a_row() -> AssertData {
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: aff(lin(0, vec![(1, VarData::Param(ParamIx(0)))])),
        index: aff(lin(0, vec![])),
        element: aff(lin(0, vec![])),
        pin: None,
    };
    AssertData::Stores {
        view: block(1, 64, Some(0)),
        target,
    }
}

fn plan(contract: u64, frame: FrameData, exit: Vec<AssertData>) -> PlanData {
    let none = || aff(lin(0, vec![]));
    let binding = BindingData {
        body_nodes: vec![],
        item_group: none(),
        item_index: none(),
        inputs: vec![],
        outputs: vec![],
    };
    let unit = UnitData {
        contract: ContractIx(contract),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    PlanData {
        units: vec![unit],
        streams: 1,
        entry: vec![],
        exit,
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    }
}

fn deployment() -> DeploymentData {
    let gpu = DeviceKindData::Device {
        backend: "cpu:test".into(),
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
            DeviceData {
                node: 0,
                kind: gpu,
                ordinal: 0,
            },
        ],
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
        contracts: vec![
            copy(block(0, 64, None), block(1, 64, None)),
            copy(block(0, 64, None), block(1, 64, Some(0))),
            copy(block(1, 64, None), block(0, 64, None)),
        ],
        plans: vec![
            plan(0, frame(64), vec![]),
            plan(1, frame(256), vec![of_a_row()]),
            plan(2, frame(256), vec![]),
        ],
    }
}

/// Checks the deployment with three homes: 0 (slots), 1 (the block) and 2 (the pages).
fn check(d: &DeploymentData, ats: [[usize; 2]; 3]) -> Result<(), FrameFault> {
    check_copied_allocation_ranges(d, &Ragged::from_rows(&[&ats[0], &ats[1], &ats[2]]), 3)
}

#[test]
fn an_upload_beside_the_pages_passes_and_a_readback_out_of_them() {
    assert_eq!(check(&deployment(), [[0, 1], [0, 2], [0, 2]]), Ok(()));
}

#[test]
fn an_upload_into_the_pages_is_refused() {
    assert_eq!(
        check(&deployment(), [[0, 2], [0, 2], [0, 2]]),
        Err(FrameFault::CopiedRange(0, 1))
    );
}

#[test]
fn a_copy_past_the_last_page_is_refused() {
    let mut d = deployment();
    d.plans[1].frame = frame(192);
    assert_eq!(
        check(&d, [[0, 1], [0, 2], [0, 2]]),
        Err(FrameFault::CopyPast(1, 1))
    );
}

#[test]
fn two_plans_that_copy_may_write_one_home() {
    let mut d = deployment();
    d.plans[0].exit = vec![of_a_row()];
    assert_eq!(check(&d, [[0, 2], [0, 2], [0, 2]]), Ok(()));
}
