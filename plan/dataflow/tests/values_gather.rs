//! Rule::ReachingDefs, a gather read in one piece through the pieces check
//! (`values_pieces::check_piece` calling `reindex_gather_x::check_gather_reindex`). The shape is
//! `reindex_gather.rs`'s, a served plan's gather scaled down: the slice is `(p, j)` over `[4, 2]`,
//! guarded by `0 <= W[p] <= N - 1`, cell `2 j + 4 W[p]` on the rows, name `(-2, W[p], j)`; its
//! source is the row write `(t, j)` over `[N, 2]`, cell `4 t + 2 j`, name `(-2, t, j)`. The
//! certificate is `t := W[p]`, `j := j`; the carried fact `W[x] >= 0` for `x < 4` holds the guard
//! word.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
use coral_plan_ir::each_part::Sequential;
use std::sync::Arc;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::NodesData;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::reindex_words_x::CAUSE_WORDS_UNMATCHED;
use coral_plan_dataflow::values_src::*;

use VarData::Dim as D;
use coral_spec::model::value::WordKindData;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(c: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: lin(c, terms),
        words: vec![],
    }
}

#[allow(non_snake_case)]
fn P(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

/// The device block holding `W`, and the rows.
const TABLE: u64 = 0;
const ROWS: u64 = 1;
/// `-2^31`: an i32 atom's coordinate is its value plus `2^31`.
const SHIFT: i64 = -2147483648;

/// Parameter 0 is the live row count N (1 to 8); two buffers, each its own allocation.
fn frame() -> FrameData {
    FrameData {
        params: vec![(1, 8)],
        allocs: (0..2)
            .map(|_| AllocData {
                device: 0,
                tiles: vec![lin(4096, vec![])],
            })
            .collect(),
        buffers: (0..2)
            .map(|a| BufferData {
                alloc: a,
                first: 0,
                count: 1,
            })
            .collect(),
    }
}

/// `W[d0]`, an i32 word.
fn w() -> WordData {
    WordData {
        buffer: BufferIx(TABLE),
        index: lin(0, vec![(1, D(0))]),
        kind: WordKindData::I32,
    }
}

fn view(
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    offset: AffineData,
    writes: bool,
) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(ROWS),
        offset: offset.clone(),
        width: 2,
    };
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![cell()],
        write_units: if writes { vec![cell()] } else { vec![] },
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn name(index: AffineData) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(779),
            sub: 0,
        },
        group: aff(-2, vec![]),
        index,
        element: aff(0, vec![(1, D(1))]),
        pin: None,
    }
}

/// The gather's port.
fn slice() -> (ViewData, TargetData) {
    let guards = vec![
        AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, w())],
        },
        AffineData {
            linear: lin(-1, vec![(1, P(0))]),
            words: vec![(-1, w())],
        },
    ];
    (
        view(
            vec![lin(4, vec![]), lin(2, vec![])],
            guards,
            AffineData {
                linear: lin(0, vec![(2, D(1))]),
                words: vec![(4, w())],
            },
            false,
        ),
        name(AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, w())],
        }),
    )
}

/// The row write.
fn source() -> (ViewData, TargetData) {
    (
        view(
            vec![lin(0, vec![(1, P(0))]), lin(2, vec![])],
            vec![],
            aff(0, vec![(4, D(0)), (2, D(1))]),
            true,
        ),
        name(aff(0, vec![(1, D(0))])),
    )
}

/// `t := W[p] - 2^31 + shift`, `j := j`; the source's box goals from the two guards on the atom
/// (slice facts 6 and 7).
fn certificate(shift: i64) -> ReindexData {
    ReindexData {
        sig: vec![lin(SHIFT + shift, vec![(1, D(2))]), lin(0, vec![(1, D(1))])],
        hints: [vec![(1, 6)], vec![(1, 7)], vec![(1, 2)], vec![(1, 3)]]
            .into_iter()
            .map(|pairs| MultipliersData { pairs })
            .collect(),
    }
}

/// Entry fact 0: `W[x] >= 0` for `x < 4`, which holds the slice's guard word at `x = p`.
fn table_fact() -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(4, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, w())],
        },
    }
}

/// The fact's point is the slice's `p` (D0): goal 0 is box fact 0 (`p >= 0`), goal 1 box fact 1
/// (`3 - p >= 0`).
fn live() -> FactInstanceData {
    FactInstanceData {
        fact: 0,
        map: ReindexData {
            sig: vec![lin(0, vec![(1, D(0))])],
            hints: vec![
                MultipliersData {
                    pairs: vec![(1, 0)],
                },
                MultipliersData {
                    pairs: vec![(1, 1)],
                },
            ],
        },
    }
}

fn contract(inputs: Vec<ViewData>, writes: Vec<ViewData>, outputs: Vec<ViewData>) -> ContractData {
    ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes,
            int_pre: vec![],
            int_post: vec![],
        }],
        items: aff(1, vec![]),
        inputs: inputs
            .into_iter()
            .map(|v| PortData {
                view: v,
                members: aff(1, vec![]),
                zero: vec![],
                mirror: None,
                pin: None,
            })
            .collect(),
        body: vec![],
        outputs: outputs
            .into_iter()
            .map(|v| OutputData {
                view: v,
                source: OperandData::Input(0),
                live: vec![],
                pin: None,
            })
            .collect(),
    }
}

fn unit(contract: u64, inputs: Vec<TargetData>, outputs: Vec<TargetData>) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0, vec![]),
            item_index: aff(0, vec![]),
            inputs,
            outputs,
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// Unit 0 writes the rows; unit 1 gathers them, in one piece from unit 0's output with certificate
/// `rx`.
fn plan(rx: ReindexData) -> DeploymentData {
    let ((va, ta), (vb, tb)) = (slice(), source());
    let piece = PieceData {
        src: ValSrcData::Out {
            unit: UnitIx(0),
            output: 0,
        },
        reindex: rx,
        facts: vec![SrcData::Entry(0)],
        live: vec![live()],
        alias: vec![],
    };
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
            contract(vec![], vec![vb.clone()], vec![vb]),
            contract(vec![va], vec![], vec![]),
        ],
        plans: vec![PlanData {
            units: vec![unit(0, vec![], vec![tb]), unit(1, vec![ta], vec![])],
            streams: 1,
            entry: vec![table_fact()],
            exit: vec![],
            exit_srcs: vec![],
            frame: frame(),
            captured: None,
            hints: vec![ProofHint::Pieces {
                unit: Some(UnitIx(1)),
                port: 0,
                guards: vec![],
                pieces: vec![piece],
            }],
        }],
    }
}

fn check(d: &DeploymentData) -> Result<(), Refusal> {
    check_value_sources(
        d,
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut 0,
    )
}

#[test]
fn the_gather_in_one_piece_passes() {
    assert_eq!(check(&plan(certificate(0))), Ok(()));
}

#[test]
fn a_gather_whose_row_is_one_off_is_refused() {
    // The gather's certificate fails its reindex; the word reindex's refusal is the one reported.
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(1)),
        contract: None,
        buffer: None,
        port: Some(0),
        node: None,
    };
    assert_eq!(
        check(&plan(certificate(1))),
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause: CAUSE_WORDS_UNMATCHED,
            site,
            values: vec![0]
        })
    );
}
