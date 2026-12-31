//! How long each carried fact stays as it was (`fact_spans`): a plan whose entry says a fact of a
//! table (buffer 0), and whose units ask it at their start and read through a window.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use std::sync::Arc;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_dataflow::fact_spans::{build_fact_spans, shown};
use coral_plan_dataflow::values_index::build_index;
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

fn aff(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// A plain write of 16 bytes of buffer `b`.
fn writes(b: u64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: aff(dim(0)),
        width: 1,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(16)],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0),
    }
}

/// A contract of one event that writes buffer `b`.
fn contract(b: u64) -> ContractData {
    ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes: vec![writes(b)],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: aff(lin(1)),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// Each of the table's 16 words is at least 0.
fn fact() -> AssertData {
    let word = WordData {
        buffer: BufferIx(0),
        index: dim(0),
        kind: WordKindData::I32,
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(16)],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0),
            words: vec![(1, word)],
        },
    }
}

/// Unit `k` runs contract `k`; a reader asks entry fact 0 at its start.
fn unit(k: u64, reads: bool) -> UnitData {
    UnitData {
        contract: ContractIx(k),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(lin(0)),
            item_index: aff(lin(0)),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: if reads {
            vec![EventFactSourcesData {
                srcs: vec![SrcData::Entry(0)],
            }]
        } else {
            vec![]
        },
    }
}

/// One plan over one allocation of three 64-byte tiles: buffer `t` is tile `t`, and buffer 0 holds
/// the table that the entry's one fact reads. Unit `u` writes buffer `written[u]`; those of
/// `readers` ask the fact and read through a window. The rows of `more` stand before theirs.
fn dep(written: &[u64], readers: &[u64], more: Vec<ProofHint>) -> DeploymentData {
    let hints = more
        .into_iter()
        .chain(readers.iter().map(|u| by_window(*u)))
        .collect();
    let contracts = written.iter().map(|b| contract(*b)).collect();
    let units = (0..written.len() as u64)
        .map(|u| unit(u, readers.contains(&u)))
        .collect();
    let buffers = (0..3)
        .map(|t| BufferData {
            alloc: 0,
            first: t,
            count: 1,
        })
        .collect();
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
        contracts,
        plans: vec![PlanData {
            units,
            streams: 1,
            entry: vec![fact()],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![AllocData {
                    device: 1,
                    tiles: (0..3).map(|_| lin(64)).collect(),
                }],
                buffers,
            },
            captured: None,
            hints,
        }],
    }
}

/// A piece without a certificate that carries `facts`.
fn piece(facts: Vec<SrcData>) -> PieceData {
    let reindex = ReindexData {
        sig: vec![],
        hints: vec![],
    };
    PieceData {
        src: ValSrcData::Entry(0),
        reindex,
        facts,
        live: vec![],
        alias: vec![],
    }
}

/// The row of unit `u`'s read through a window: cut in two, and it carries no fact.
fn by_window(u: u64) -> ProofHint {
    let pieces = vec![piece(vec![]), piece(vec![])];
    ProofHint::Pieces {
        unit: Some(UnitIx(u)),
        port: 0,
        guards: vec![aff(lin(0))],
        pieces,
    }
}

/// The end's own read, whose piece carries the fact.
fn at_the_end() -> Vec<ProofHint> {
    vec![ProofHint::Pieces {
        unit: None,
        port: 0,
        guards: vec![],
        pieces: vec![piece(vec![SrcData::Entry(0)])],
    }]
}

/// The units before which a read is shown that the fact still holds: by the index of writers, and
/// the same unit by unit.
fn shown_before(d: &DeploymentData) -> Vec<usize> {
    let index = build_index(d, 0, &Arc::new(SharedAnswers::new()), &mut 0);
    assert!(index.is_some(), "the frame's tiles can be numbered");
    let [by_index, by_unit] = [&index, &None].map(|ix| {
        let spans = build_fact_spans(d, 0, ix, &mut 0);
        (0..=d.plans[0].units.len())
            .filter(|c| shown(d, 0, &spans, (0, *c), 0, &fact(), &mut 0))
            .collect::<Vec<_>>()
    });
    assert_eq!(by_index, by_unit);
    by_index
}

#[test]
fn a_fact_asked_at_a_units_start_is_shown_up_to_its_last_reader() {
    assert_eq!(
        shown_before(&dep(&[1, 2, 1, 2], &[1, 3], vec![])),
        [0, 1, 2, 3]
    );
    assert_eq!(shown_before(&dep(&[1, 2, 1, 2], &[2], vec![])), [0, 1, 2]);
    // Nobody asks it, so nobody walked.
    assert_eq!(shown_before(&dep(&[1, 2, 1, 2], &[], vec![])), [0; 0]);
}

/// A unit on several GPUs has an event for each, and the second GPU's event asks the facts of that
/// GPU's tables.
#[test]
fn a_fact_that_a_later_event_asks_is_shown_up_to_its_last_reader() {
    let mut d = dep(&[1, 2, 1, 2], &[1, 3], vec![]);
    for u in [1, 3] {
        d.plans[0].units[u]
            .int_srcs
            .insert(0, EventFactSourcesData { srcs: vec![] });
    }
    assert_eq!(shown_before(&d), [0, 1, 2, 3]);
}

#[test]
fn a_unit_that_reads_through_no_window_has_its_facts_not_walked() {
    let mut d = dep(&[1, 2, 1, 2], &[1, 3], vec![]);
    d.plans[0].hints.pop();
    assert_eq!(shown_before(&d), [0, 1]);
    let ProofHint::Pieces { guards, .. } = &mut d.plans[0].hints[0];
    guards.clear();
    assert_eq!(shown_before(&d), [0; 0]);
}

#[test]
fn it_is_not_shown_behind_a_unit_that_writes_its_table() {
    assert_eq!(
        shown_before(&dep(&[1, 0, 1, 2], &[1, 2, 3], vec![])),
        [0, 1]
    );
    assert_eq!(shown_before(&dep(&[0, 1, 1, 2], &[3], vec![])), [0]);
}

#[test]
fn a_piece_that_reads_it_later_takes_the_span_on() {
    assert_eq!(
        shown_before(&dep(&[1, 2, 1, 2], &[2], at_the_end())),
        [0, 1, 2, 3, 4]
    );
    // Unit 3 writes the table behind the last start that asks it.
    assert_eq!(
        shown_before(&dep(&[1, 2, 1, 0], &[2], at_the_end())),
        [0, 1, 2, 3]
    );
}

#[test]
fn each_unit_is_walked_once_however_many_ask() {
    let steps = |n: u64| {
        let (written, readers) = (vec![1; n as usize], (0..n).collect::<Vec<_>>());
        let mut steps = 0;
        build_fact_spans(&dep(&written, &readers, vec![]), 0, &None, &mut steps);
        steps
    };
    assert_eq!(steps(3000) - steps(2000), steps(2000) - steps(1000));
}
