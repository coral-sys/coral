//! Every writer of a host buffer writes the same bytes at every memory (`check_host_writes_fixed`),
//! on the small plan of `host_static.rs` (an upload, a kernel, a readback and the host's read):
//! what passes, and each refusal.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_devices::host_static::writes_fixed::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

/// The device rows: the host, two GPUs.
const HOST: u64 = 0;
const GPU: u64 = 1;
/// The buffers: a host slot, and a table and a value on the GPU.
const SLOT: u64 = 0;
const TABLE: u64 = 1;
const VALUE: u64 = 2;

fn lin(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff(constant: i64) -> AffineData {
    AffineData {
        linear: lin(constant),
        words: vec![],
    }
}

/// A term that is word 0 of `buffer`.
fn word(buffer: u64) -> AffineData {
    let w = WordData {
        buffer: BufferIx(buffer),
        index: lin(0),
        kind: WordKindData::U32,
    };
    AffineData {
        linear: lin(0),
        words: vec![(1, w)],
    }
}

/// Eight bytes at the start of `buffer`.
fn view(buffer: u64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(buffer),
        offset: aff(0),
        width: 8,
    };
    ViewData {
        rank: 3,
        bounds: vec![lin(1), lin(1), lin(1)],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0),
    }
}

/// `conclusion >= 0` wherever `guards` hold.
fn fact(guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(1)],
        guards,
        conclusion,
    }
}

fn event(device: u64, peer: Option<u64>, reads: &[u64], writes: &[u64]) -> EventData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    };
    EventData {
        launches: vec![launch],
        preds: vec![],
        reads: reads.iter().map(|b| view(*b)).collect(),
        writes: writes.iter().map(|b| view(*b)).collect(),
        int_pre: vec![],
        int_post: vec![],
    }
}

fn contract(e: EventData) -> ContractData {
    ContractData {
        events: vec![e],
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(contract: u64) -> UnitData {
    let binding = BindingData {
        body_nodes: vec![],
        item_group: aff(0),
        item_index: aff(0),
        inputs: vec![],
        outputs: vec![],
    };
    UnitData {
        contract: ContractIx(contract),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// An upload from the slot into the table, with a fact about the table after it; a kernel that
/// reads its value's place in the table, with that fact before it; a readback into the slot; the
/// host's read of it.
fn deployment() -> DeploymentData {
    let device = |kind, ordinal| DeviceData {
        node: 0,
        kind,
        ordinal,
    };
    let gpu = || DeviceKindData::Device {
        backend: "hip:gfx90a".into(),
    };
    let mut upload = event(GPU, Some(HOST), &[SLOT], &[TABLE]);
    upload.int_post.push(fact(vec![], word(TABLE)));
    let mut kernel = event(GPU, None, &[TABLE], &[VALUE]);
    kernel.int_pre.push(fact(vec![], word(TABLE)));
    kernel.writes[0].write_units[0].offset = word(TABLE);
    let plan = PlanData {
        units: (0..4).map(unit).collect(),
        streams: 1,
        entry: vec![
            AssertData::Stores {
                view: view(VALUE),
                target: target(),
            },
            fact(vec![word(TABLE)], aff(1)),
        ],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![
                AllocData {
                    device: HOST,
                    tiles: vec![lin(64)],
                },
                AllocData {
                    device: GPU,
                    tiles: vec![lin(64), lin(64)],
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
                BufferData {
                    alloc: 1,
                    first: 1,
                    count: 1,
                },
            ],
        },
        captured: None,
        hints: vec![],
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
            device(DeviceKindData::Host, 0),
            device(gpu(), 0),
            device(gpu(), 1),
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
            contract(upload),
            contract(kernel),
            contract(event(GPU, Some(HOST), &[VALUE], &[SLOT])),
            contract(event(HOST, None, &[SLOT], &[])),
        ],
        plans: vec![plan],
    }
}

fn target() -> TargetData {
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    TargetData {
        node,
        group: aff(0),
        index: aff(0),
        element: aff(0),
        pin: None,
    }
}

/// The check after `edit` of unit `u`'s event.
fn with(u: usize, edit: impl FnOnce(&mut EventData)) -> Result<(), Refusal> {
    let mut d = deployment();
    edit(&mut d.contracts[u].events[0]);
    check_host_writes_fixed(&d, &mut 0)
}

/// A refusal at unit `u`, for its write view `w`.
fn refused(u: u64, w: i64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(u)),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Devices,
        cause: HOST_WRITE_WORD,
        site,
        values: vec![0, w],
    })
}

#[test]
fn copies_and_kernels_pass() {
    // The kernel finds its place in the value by a table word, but writes no host buffer.
    assert_eq!(with(0, |_| {}), Ok(()));
    // A guard that loads a word on a view that writes only the GPU.
    assert_eq!(with(1, |e| e.writes[0].guards.push(word(TABLE))), Ok(()));
}

#[test]
fn a_host_writer_whose_write_view_loads_a_word_is_refused() {
    // The readback's write view into the slot: a guard that loads a GPU word, then a host word.
    assert_eq!(
        with(2, |e| e.writes[0].guards.push(word(TABLE))),
        refused(2, 0)
    );
    assert_eq!(
        with(2, |e| e.writes[0].guards.push(word(SLOT))),
        refused(2, 0)
    );
    // Its cell's offset finds its place by a word.
    assert_eq!(
        with(2, |e| e.writes[0].cells[0].offset = word(TABLE)),
        refused(2, 0)
    );
    // A kernel that writes the slot beside a view that finds its place by a word: its write bytes
    // depend on memory.
    assert_eq!(with(1, |e| e.writes.push(view(SLOT))), refused(1, 0));
}
