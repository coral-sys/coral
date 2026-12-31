//! A piece whose proof is split by a fact about the record's numbers (`values_case_split`): GPU 1
//! reads the rows from row 4 on, as many as its own count says, from sums that somebody made for
//! the record's rows. Which rows those are only the fact says. The honest plan passes; each liar
//! differs from it by one thing, and is refused by the phrase of a certificate that does not hold.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
#![allow(clippy::panic, reason = "test code: a wrong refusal fails the test")]
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_graph_rewrites::derived::NodesData;
use coral_plan_ir::data::*;
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::reach_reindex::*;
use coral_plan_dataflow::values_src::*;
use std::sync::Arc;
use VarData::Dim as D;

/// The record's rows, 1 to 8, and the second GPU's own count of them, 0 to 4.
const ROWS: VarData = VarData::Param(ParamIx(0));
const OWN: VarData = VarData::Param(ParamIx(1));

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: lin(constant, terms),
        words: vec![],
    }
}

/// `rows` rows of eight elements of four bytes, the first of them row `from` of the one buffer.
fn rows(from: i64, count: VarData) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(0),
        offset: aff(32 * from, vec![(32, D(0)), (4, D(2))]),
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![lin(0, vec![(1, count)]), lin(1, vec![]), lin(8, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn named(from: i64) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(5),
            sub: 0,
        },
        group: aff(-2, vec![]),
        index: aff(from, vec![(1, D(0))]),
        element: aff(0, vec![(1, D(2))]),
        pin: None,
    }
}

/// `where n >= 1: rows - start - n >= 0`, with `slack` added to what it says.
fn live(slack: i64) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![aff(-1, vec![(1, OWN)])],
        conclusion: aff(slack - 4, vec![(1, ROWS), (-1, OWN)]),
    }
}

fn hints() -> Vec<MultipliersData> {
    // The conditions of a cut read: 2 k and 2 k + 1 are the coordinate k from below and from above,
    // 6 is the cut, and behind it stand the parameters' ranges.
    let holds = [
        vec![(1, 0)],
        vec![(1, 6), (1, 1)],
        vec![],
        vec![],
        vec![(1, 4)],
        vec![(1, 5)],
    ];
    // Where the fact's guard does not hold the read has no row: `-n >= 0` and `n - 1 - t >= 0`.
    let fails = [
        vec![(1, 0)],
        vec![(4, 6), (4, 1), (3, 0), (1, 7)],
        vec![],
        vec![],
        vec![(1, 4)],
        vec![(1, 5)],
    ];
    holds
        .into_iter()
        .chain(fails)
        .map(|pairs| MultipliersData { pairs })
        .collect()
}

/// The reader takes the rows from row 4 on from an entry fact that states all rows of the record.
fn plan(fact: AssertData) -> DeploymentData {
    let event = |int_post| EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post,
    };
    let contract = |inputs, event| ContractData {
        events: vec![event],
        items: aff(0, vec![(1, OWN)]),
        inputs,
        body: vec![],
        outputs: vec![],
    };
    let port = PortData {
        view: rows(4, OWN),
        members: aff(1, vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let unit = |contract, inputs| UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(-2, vec![]),
            item_index: aff(4, vec![(1, D(0))]),
            inputs,
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let sig = vec![
        lin(4, vec![(1, D(0))]),
        lin(0, vec![]),
        lin(0, vec![(1, D(2))]),
    ];
    let piece = PieceData {
        src: ValSrcData::Entry(0),
        reindex: ReindexData {
            sig,
            hints: hints(),
        },
        facts: vec![SrcData::Post {
            unit: 0,
            event: 0,
            index: 0,
        }],
        live: vec![],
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
            contract(vec![], event(vec![fact])),
            contract(vec![port], event(vec![])),
        ],
        plans: vec![PlanData {
            units: vec![unit(0, vec![]), unit(1, vec![named(4)])],
            streams: 1,
            entry: vec![AssertData::Stores {
                view: rows(0, ROWS),
                target: named(0),
            }],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![(1, 8), (0, 4)],
                allocs: vec![AllocData {
                    device: 0,
                    tiles: vec![lin(256, vec![])],
                }],
                buffers: vec![BufferData {
                    alloc: 0,
                    first: 0,
                    count: 1,
                }],
            },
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

/// The refusal of the piece, whose certificate does not hold.
fn not_shown(cause: &'static str, d: &DeploymentData) {
    match check(d) {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause: c,
            site,
            ..
        }) => {
            assert_eq!((c, site.unit), (cause, Some(UnitIx(1))))
        }
        other => panic!("{other:?}"),
    }
}

fn pieces(d: &mut DeploymentData) -> &mut Vec<PieceData> {
    match &mut d.plans[0].hints[0] {
        ProofHint::Pieces { pieces, .. } => pieces,
    }
}

#[test]
fn a_gpu_reads_its_own_rows_by_the_fact_that_they_are_live() {
    assert_eq!(check(&plan(live(0))), Ok(()));
}

#[test]
fn without_the_fact_no_row_is_known_to_be_live() {
    let mut d = plan(live(0));
    pieces(&mut d)[0].facts.clear();
    not_shown(CAUSE_REINDEX_NEEDS, &d);
}

#[test]
fn a_fact_that_allows_one_row_too_many_is_refused() {
    not_shown(CAUSE_REINDEX_NEEDS, &plan(live(1)));
}

/// A fact over an empty box has no point: it says nothing, whatever stands in it.
#[test]
fn a_fact_with_a_bound_is_refused() {
    let mut fact = live(0);
    if let AssertData::AllHold { rank, bounds, .. } = &mut fact {
        (*rank, *bounds) = (1, vec![lin(0, vec![])]);
    }
    not_shown(CAUSE_REINDEX_NEEDS, &plan(fact));
}

/// A term that names a coordinate has no value at a fact without one.
#[test]
fn a_fact_that_names_a_coordinate_is_refused() {
    for guard in [true, false] {
        let mut fact = live(0);
        if let AssertData::AllHold {
            guards, conclusion, ..
        } = &mut fact
        {
            let a = if guard { &mut guards[0] } else { conclusion };
            a.linear.terms.push((0, D(0)));
        }
        not_shown(CAUSE_REINDEX_NEEDS, &plan(fact));
    }
}

/// Two facts, or a second guard: the case split takes one fact with one guard.
#[test]
fn more_than_one_fact_or_guard_is_refused() {
    let mut d = plan(live(0));
    pieces(&mut d)[0].facts.push(SrcData::Post {
        unit: 0,
        event: 0,
        index: 0,
    });
    not_shown(CAUSE_REINDEX_NEEDS, &d);
    let mut fact = live(0);
    if let AssertData::AllHold { guards, .. } = &mut fact {
        guards.push(aff(-3, vec![(1, OWN)]));
    }
    not_shown(CAUSE_REINDEX_NEEDS, &plan(fact));
}

/// Each half of the certificate is asked: the one where the fact holds, and the one where its guard
/// does not.
#[test]
fn half_a_certificate_is_refused() {
    for half in [0, 6] {
        let mut d = plan(live(0));
        pieces(&mut d)[0].reindex.hints[half + 1].pairs.clear();
        not_shown(CAUSE_REINDEX_NEEDS, &d);
    }
}

/// The neighbour's rows under this GPU's names.
#[test]
fn another_gpus_rows_are_refused() {
    let mut d = plan(live(0));
    d.contracts[1].inputs[0].view = rows(3, OWN);
    not_shown(CAUSE_REINDEX_CELLS, &d);
    let mut d = plan(live(0));
    d.plans[0].units[1].binding.inputs[0] = named(3);
    not_shown(CAUSE_REINDEX_TARGET, &d);
}
