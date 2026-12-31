//! A value stored in blocks, codes with one scale a block, and read back (`check_value_sources`). A
//! view in blocks of another size is a right view of the same codes, and its scales lie in the same
//! buffer, so no check of the reading unit alone can refuse it. This rule does: a read's view must
//! be the one that stored the value, word for word.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
use coral_plan_ir::each_part::Sequential;
use std::sync::Arc;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_rewrites::derived::NodesData;
use coral_plan_dataflow::values_src::*;

/// Rows, and the elements of a row.
const ROWS: i64 = 8;
const K: i64 = 256;

fn dim(d: u64) -> VarData {
    VarData::Dim(d)
}

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn c(constant: i64) -> LinearData {
    lin(constant, vec![])
}

fn aff(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// Codes of one byte in buffer 0, and in buffer 1 one 4-byte scale for each `size` of them, block
/// after block.
fn coded(size: i64) -> ViewData {
    let split = |s: i64| aff(lin(0, vec![(s, dim(2)), (-s * size, dim(3)), (-s, dim(4))]));
    let code = CellData {
        buffer: BufferIx(0),
        offset: aff(lin(0, vec![(K, dim(0)), (1, dim(2))])),
        width: 1,
    };
    let scale = CellData {
        buffer: BufferIx(1),
        offset: aff(lin(0, vec![(4, dim(0)), (4 * ROWS, dim(3))])),
        width: 4,
    };
    ViewData {
        rank: 5,
        bounds: vec![c(ROWS), c(1), c(K), c(K / size), c(size)],
        guards: vec![split(1), split(-1)],
        cells: vec![code, scale],
        write_units: vec![],
        codec: 0,
        lane: c(0),
    }
}

/// The view as its writer names it: an element owns its code.
fn stored(size: i64) -> ViewData {
    let v = coded(size);
    ViewData {
        write_units: vec![v.cells[0].clone()],
        ..v
    }
}

fn target() -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        group: aff(c(0)),
        index: aff(lin(0, vec![(1, dim(0))])),
        element: aff(lin(0, vec![(1, dim(2))])),
        pin: None,
    }
}

/// Unit 0 stores node 7 in blocks of 16; unit 1 reads it through `read`. The scales' buffer has
/// room for `spare` blocks more.
fn plan(read: ViewData, spare: i64) -> DeploymentData {
    let contract = |inputs, writes, outputs| ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes,
            int_pre: vec![],
            int_post: vec![],
        }],
        items: aff(c(ROWS)),
        inputs,
        body: vec![],
        outputs,
    };
    let port = PortData {
        view: read,
        members: aff(c(1)),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = OutputData {
        view: stored(16),
        source: OperandData::Input(0),
        live: vec![],
        pin: None,
    };
    let unit = |contract, inputs, outputs| UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(c(0)),
            item_index: aff(c(0)),
            inputs,
            outputs,
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let tiles = vec![c(ROWS * K), c(4 * ROWS * (K / 16 + spare))];
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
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
        contracts: vec![
            contract(vec![], vec![stored(16)], vec![output]),
            contract(vec![port], vec![], vec![]),
        ],
        plans: vec![PlanData {
            units: vec![
                unit(0, vec![], vec![target()]),
                unit(1, vec![target()], vec![]),
            ],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![AllocData { device: 0, tiles }],
                buffers: (0..2)
                    .map(|b| BufferData {
                        alloc: 0,
                        first: b,
                        count: 1,
                    })
                    .collect(),
            },
            captured: None,
            hints: vec![],
        }],
    }
}

fn check(read: ViewData, spare: i64) -> Result<(), Refusal> {
    check_value_sources(
        &plan(read, spare),
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut 0,
    )
}

#[test]
fn blocks_are_read_as_they_were_stored() {
    let refused = |cause| {
        let site = Site {
            plan: Some(0),
            unit: Some(UnitIx(1)),
            port: Some(0),
            ..Site::none()
        };
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            site,
            values: vec![],
        })
    };
    assert_eq!(check(coded(16), 0), Ok(()));
    assert_eq!(check(coded(32), 0), refused(CAUSE_NO_SOURCE));
    // The scale of the block beside: past the buffer in the last block, or another place in a wider
    // one.
    let beside = || {
        let mut v = coded(16);
        v.cells[1].offset.linear.constant = 4 * ROWS;
        v
    };
    assert_eq!(check(beside(), 0), refused(CAUSE_READ_OUTSIDE));
    assert_eq!(check(beside(), 1), refused(CAUSE_NO_SOURCE));
    // The scales as rows of blocks.
    let mut turned = coded(16);
    turned.cells[1].offset.linear = lin(0, vec![(4 * (K / 16), dim(0)), (4, dim(3))]);
    assert_eq!(check(turned, 0), refused(CAUSE_NO_SOURCE));
}
