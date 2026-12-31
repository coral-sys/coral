//! Controls of `check_host_copies_meet`: two copies on two GPUs that share a host allocation one of
//! them writes are refused; copies of two allocations, two copies on one GPU, and a kernel beside a
//! copy pass.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_devices::host_static::meet::{check_host_copies_meet, CAUSE_HOST_COPIES_SHARE};
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn dim(k: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Dim(k))],
        stride_terms: vec![],
    }
}

fn cell(b: u64) -> CellData {
    CellData {
        buffer: BufferIx(b),
        offset: AffineData {
            linear: dim(0),
            words: vec![],
        },
        width: 1,
    }
}

/// 16 bytes of buffer `b`, read (`write` false) or written.
fn view(b: u64, write: bool) -> ViewData {
    ViewData {
        rank: 1,
        bounds: vec![lin(16)],
        guards: vec![],
        cells: vec![cell(b)],
        write_units: if write { vec![cell(b)] } else { vec![] },
        codec: 0,
        lane: lin(0),
    }
}

/// One launch on `device`; a copy names the host, device 0, as its peer.
fn launch(device: u64, copy: bool) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: device,
        device,
        digest: vec![0; 32],
        grid: vec![],
        block: vec![],
        peer: if copy { Some(0) } else { None },
        args: vec![],
        comm: None,
    }
}

/// A contract of one event: one launch, which reads or writes buffer `b`.
fn contract(l: LaunchData, b: u64, write: bool) -> ContractData {
    let v = view(b, write);
    let (reads, writes) = if write {
        (vec![], vec![v])
    } else {
        (vec![v], vec![])
    };
    contract_of(EventData {
        launches: vec![l],
        preds: vec![],
        reads,
        writes,
        int_pre: vec![],
        int_post: vec![],
    })
}

/// A contract of one event: one launch, which reads buffer 2 (the other allocation) and states
/// before it a fact about buffer `b`: `b[i] <= 7` for `i < 4`.
fn stating(l: LaunchData, b: u64) -> ContractData {
    let fact = AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(4)],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(7),
            words: vec![(
                -1,
                WordData {
                    buffer: BufferIx(b),
                    index: dim(0),
                    kind: WordKindData::U32,
                },
            )],
        },
    };
    let e = EventData {
        launches: vec![l],
        preds: vec![],
        reads: vec![view(2, false)],
        writes: vec![],
        int_pre: vec![fact],
        int_post: vec![],
    };
    contract_of(e)
}

fn contract_of(e: EventData) -> ContractData {
    ContractData {
        events: vec![e],
        items: AffineData {
            linear: lin(1),
            words: vec![],
        },
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(k: u64) -> UnitData {
    UnitData {
        contract: ContractIx(k),
        binding: BindingData {
            body_nodes: vec![],
            item_group: AffineData {
                linear: lin(0),
                words: vec![],
            },
            item_index: AffineData {
                linear: lin(0),
                words: vec![],
            },
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![EventFactSourcesData { srcs: vec![] }],
    }
}

/// Host allocation 0 holds buffers 0 and 1; host allocation 1 holds buffer 2.
fn frame() -> FrameData {
    FrameData {
        params: vec![],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![lin(64), lin(64)],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(64)],
            },
        ],
        buffers: vec![
            BufferData {
                alloc: 0,
                first: 0,
                count: 1,
            },
            BufferData {
                alloc: 0,
                first: 1,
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

/// Unit 0 runs `first`, unit 1 runs `second`.
fn deployment(first: ContractData, second: ContractData) -> DeploymentData {
    let plan = PlanData {
        units: vec![unit(0), unit(1)],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: frame(),
        captured: None,
        hints: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![RegisteredSpec {
                id: String::new(),
                attributes: vec![],
            }],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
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
        contracts: vec![first, second],
        plans: vec![plan],
    }
}

fn run(d: &DeploymentData) -> Result<(), Refusal> {
    check_host_copies_meet(d, &mut 0)
}

#[test]
fn readback_and_upload_on_two_gpus_sharing_an_allocation_refused() {
    // A readback on GPU 1 writes buffer 0; an upload on GPU 2 reads buffer 1 of the same host
    // allocation.
    let d = deployment(
        contract(launch(1, true), 0, true),
        contract(launch(2, true), 1, false),
    );
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(1)),
        ..Site::none()
    };
    assert_eq!(
        run(&d),
        Err(Refusal::Failed {
            rule: Rule::Devices,
            cause: CAUSE_HOST_COPIES_SHARE,
            site,
            values: vec![0]
        })
    );
}

#[test]
fn copies_of_two_allocations_pass() {
    let d = deployment(
        contract(launch(1, true), 0, true),
        contract(launch(2, true), 2, false),
    );
    assert_eq!(run(&d), Ok(()));
}

#[test]
fn copies_on_one_gpu_pass() {
    let d = deployment(
        contract(launch(1, true), 0, true),
        contract(launch(1, true), 1, false),
    );
    assert_eq!(run(&d), Ok(()));
}

#[test]
fn a_kernel_beside_a_copy_passes() {
    // Host code (no peer) reading the allocation is no copy: the rule asks nothing of it.
    let d = deployment(
        contract(launch(1, true), 0, true),
        contract(launch(0, false), 1, false),
    );
    assert_eq!(run(&d), Ok(()));
}

#[test]
fn a_copy_stating_a_fact_on_an_allocation_another_gpu_writes_refused() {
    // The upload on GPU 2 moves buffer 2 only, but states a fact about buffer 1, which shares the
    // readback's allocation.
    let d = deployment(
        contract(launch(1, true), 0, true),
        stating(launch(2, true), 1),
    );
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(1)),
        ..Site::none()
    };
    assert_eq!(
        run(&d),
        Err(Refusal::Failed {
            rule: Rule::Devices,
            cause: CAUSE_HOST_COPIES_SHARE,
            site,
            values: vec![0]
        })
    );
}

#[test]
fn two_gpus_writing_one_allocation_refused() {
    // Readbacks on GPUs 1 and 2 write buffers 0 and 1 of one host allocation: copies on two devices
    // write it.
    let d = deployment(
        contract(launch(1, true), 0, true),
        contract(launch(2, true), 1, true),
    );
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(0)),
        ..Site::none()
    };
    assert_eq!(
        run(&d),
        Err(Refusal::Failed {
            rule: Rule::Devices,
            cause: CAUSE_HOST_COPIES_SHARE,
            site,
            values: vec![0]
        })
    );
}
