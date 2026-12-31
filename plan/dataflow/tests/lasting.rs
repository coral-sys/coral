//! What lasts to a plan's end (`lasting`): a plan whose unit 0 fills a table (buffer 0), whose unit
//! 1 reads it and whose unit 2 writes another buffer. Each refusal is a one-place change.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::lasting::{buffer_lasts_x, term_lasts_x};
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_dataflow::values_index::build_index;
use std::sync::Arc;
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

/// A contract of one event per entry of `bs`, each writing its buffers.
fn contract(bs: Vec<Vec<u64>>) -> ContractData {
    ContractData {
        events: bs
            .into_iter()
            .map(|w| EventData {
                launches: vec![],
                preds: vec![],
                reads: vec![],
                writes: w.into_iter().map(writes).collect(),
                int_pre: vec![],
                int_post: vec![],
            })
            .collect(),
        items: aff(lin(1)),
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
            item_group: aff(lin(0)),
            item_index: aff(lin(0)),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// One plan, unit `u` running contract `u`, over one allocation of five 64-byte tiles: buffer `t`
/// is tile `t` for `t < 4`, and buffer 4 is tile 0 again (it shares the table's bytes).
fn dep(contracts: Vec<ContractData>) -> DeploymentData {
    let units = (0..contracts.len() as u64).map(unit).collect();
    let mut buffers: Vec<BufferData> = (0..4)
        .map(|t| BufferData {
            alloc: 0,
            first: t,
            count: 1,
        })
        .collect();
    buffers.push(BufferData {
        alloc: 0,
        first: 0,
        count: 1,
    });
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
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![AllocData {
                    device: 1,
                    tiles: (0..5).map(|_| lin(64)).collect(),
                }],
                buffers,
            },
            captured: None,
            hints: vec![],
        }],
    }
}

fn base() -> Vec<ContractData> {
    vec![
        contract(vec![vec![0]]),
        contract(vec![vec![1]]),
        contract(vec![vec![2]]),
    ]
}

/// Buffer `b` lasts from unit `c`: the walk over the units and the index of writers say the same.
fn lasts(ks: Vec<ContractData>, c: usize, b: usize) -> bool {
    let d = dep(ks);
    let index = build_index(&d, 0, &Arc::new(SharedAnswers::new()), &mut 0);
    assert!(index.is_some(), "the plan has an index");
    let walked = buffer_lasts_x(&d, 0, &None, c, b, &mut 0);
    assert_eq!(
        buffer_lasts_x(&d, 0, &index, c, b, &mut 0),
        walked,
        "the index and the walk disagree"
    );
    walked
}

#[test]
fn a_buffer_lasts_after_its_last_writer() {
    assert!(lasts(base(), 1, 0));
    assert!(lasts(base(), 2, 1));
    // Unit 0 writes the table, so its bytes before unit 0 are not the ones at the end.
    assert!(!lasts(base(), 0, 0));
    assert!(!lasts(base(), 2, 2));
}

#[test]
fn a_later_writer_ends_it() {
    // In the last unit, in a second event of it, and through another buffer on the same tile.
    for later in [vec![vec![0]], vec![vec![2], vec![0]], vec![vec![4]]] {
        let mut ks = base();
        ks[2] = contract(later);
        assert!(!lasts(ks, 1, 0));
    }
    // A unit before the one from which the buffer is to last may write it.
    let mut ks = base();
    ks[1] = contract(vec![vec![0]]);
    assert!(!lasts(ks, 1, 0));
    let mut ks = base();
    ks[1] = contract(vec![vec![0]]);
    assert!(lasts(ks, 2, 0));
}

#[test]
fn an_unlisted_buffer_does_not_last() {
    assert!(!lasts(base(), 1, 9));
}

/// Word `d0 + more` of buffer `b`, over a box of `n`.
fn term(b: u64, more: i64, n: i64, c: usize) -> bool {
    let index = LinearData {
        constant: more,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: vec![],
    };
    let word = WordData {
        buffer: BufferIx(b),
        index,
        kind: WordKindData::I32,
    };
    let a = AffineData {
        linear: dim(0),
        words: vec![(1, word)],
    };
    term_lasts_x(&dep(base()), 0, &None, c, &vec![lin(n)], &a, &mut 0)
}

#[test]
fn a_term_lasts_when_its_words_stay_in_buffers_that_do() {
    // The table holds 16 words.
    assert!(term(0, 0, 16, 1));
    assert!(term(0, 1, 15, 1));
    assert!(!term(0, 1, 16, 1), "one word past the table");
    assert!(!term(2, 0, 16, 1), "unit 2 writes the words");
    assert!(!term(0, 0, 16, 0), "unit 0 writes the words");
}

#[test]
fn with_the_index_the_units_that_follow_cost_nothing() {
    let steps = |n: usize| {
        let mut ks = base();
        ks.extend((0..n).map(|_| contract(vec![vec![1]])));
        let d = dep(ks);
        let index = build_index(&d, 0, &Arc::new(SharedAnswers::new()), &mut 0);
        let mut steps = 0;
        assert!(buffer_lasts_x(&d, 0, &index, 1, 0, &mut steps));
        steps
    };
    assert_eq!(steps(3000), steps(1000));
}

#[test]
fn the_cost_is_linear_in_the_units_that_follow() {
    let steps = |n: usize| {
        let mut ks = base();
        ks.extend((0..n).map(|_| contract(vec![vec![1]])));
        let mut steps = 0;
        assert!(buffer_lasts_x(&dep(ks), 0, &None, 1, 0, &mut steps));
        steps
    };
    assert_eq!(steps(3000) - steps(2000), steps(2000) - steps(1000));
}
