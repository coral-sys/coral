//! The staging bytes of a plan (`staging_bytes`): what its copies to one device read on the host.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_devices::staging::staging_bytes;

/// The device rows: the host, two GPUs.
const HOST: u64 = 0;
const GPU: u64 = 1;
const GPU2: u64 = 2;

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

/// A copy to `device` out of buffer `b`.
fn upload(device: u64, b: u64) -> ContractData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: Some(HOST),
        args: vec![ArgData::Ptr {
            buffer: BufferIx(b),
            offset: aff(0),
        }],
        comm: None,
    };
    let e = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: vec![e],
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// A plan whose units copy to a GPU out of one host allocation each: `slots` has the GPU and the
/// allocation's size, in units of the plan's one parameter. A last allocation on the host is read
/// by no copy.
fn plan(d: &mut DeploymentData, slots: &[(u64, i64)]) -> usize {
    let binding = || BindingData {
        body_nodes: vec![],
        item_group: aff(0),
        item_index: aff(0),
        inputs: vec![],
        outputs: vec![],
    };
    let first = d.contracts.len() as u64;
    d.contracts
        .extend(slots.iter().enumerate().map(|(b, s)| upload(s.0, b as u64)));
    let size = |n: i64| LinearData {
        constant: 0,
        terms: vec![(n, VarData::Param(ParamIx(0)))],
        stride_terms: vec![],
    };
    let sizes = slots.iter().map(|s| s.1).chain([1000]);
    d.plans.push(PlanData {
        units: (first..first + slots.len() as u64)
            .map(|c| UnitData {
                contract: ContractIx(c),
                binding: binding(),
                stream: StreamIx(0),
                waits: vec![],
                int_srcs: vec![],
            })
            .collect(),
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(1, 8)],
            allocs: sizes
                .map(|n| AllocData {
                    device: HOST,
                    tiles: vec![size(n)],
                })
                .collect(),
            buffers: (0..=slots.len() as u64)
                .map(|alloc| BufferData {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    });
    d.plans.len() - 1
}

fn deployment(plans: &[&[(u64, i64)]]) -> DeploymentData {
    let gpu = |ordinal| DeviceData {
        node: 0,
        kind: DeviceKindData::Device {
            backend: "hip:gfx90a".into(),
        },
        ordinal,
    };
    let mut d = DeploymentData {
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
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    };
    for slots in plans {
        plan(&mut d, slots);
    }
    d
}

#[test]
fn a_plan_stages_what_its_copies_to_a_device_read() {
    let d = deployment(&[&[(GPU, 32), (GPU, 32), (GPU, 5), (GPU2, 7)]]);
    for (x, bytes) in [(HOST, 0), (GPU, 69), (GPU2, 7)] {
        assert_eq!(staging_bytes(&d, 0, &[1], x), Some(bytes), "device {x}");
        assert_eq!(staging_bytes(&d, 0, &[3], x), Some(3 * bytes), "device {x}");
    }
}

#[test]
fn what_has_no_sum_gives_none() {
    let d = deployment(&[
        &[(GPU, 4)],
        &[(GPU, i64::MAX), (GPU, i64::MAX), (GPU, i64::MAX)],
    ]);
    assert_eq!(staging_bytes(&d, 0, &[], GPU), None, "no parameter");
    assert_eq!(staging_bytes(&d, 1, &[1], GPU), None, "past 2^64 bytes");
}
