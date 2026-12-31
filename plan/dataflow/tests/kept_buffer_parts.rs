//! What a request keeps in its own part of a buffer (`check_kept_buffer_parts`), on two small
//! plans. Plan 0 takes a request's input in: up to 8 rows, in the input's buffer. Plan 1 runs a
//! step after it: it reads the input and the row of the step before, and leaves its own row in that
//! one's place. The block plans' own test is in `coral-test-plans`.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_units::key_forms::{EdgeCount, KeyParts};
use coral_plan_dataflow::kept_buffer_parts::*;

/// The bytes of one request's part.
const SIZE: i64 = 64;
/// Parameters: the input's rows, the steps before, the buffer part.
const ROWS: u64 = 0;
const BACK: u64 = 1;
const BUFFER_PART: u64 = 2;
/// Buffers: the inputs, and the rows of the last steps.
const INPUT: u64 = 0;
const STEP: u64 = 1;

const PARTS: KeyParts = KeyParts {
    token_count_param: 9,
    picks: 9,
    load: 0,
    chain: 0,
    back: EdgeCount {
        edge: 1,
        count: BACK,
    },
    past: EdgeCount {
        edge: 2,
        count: ROWS,
    },
    feed: 0,
    prev: 0,
    value: 0,
    per_gpu_counts: (0, 0),
};

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn plain(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

fn param(p: u64) -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(p)))])
}

/// `count` rows of 8 bytes in the request's part of buffer `b`, under the key
/// `(group, coordinate index)`.
fn rows(b: u64, count: LinearData, group: i64, index: u64) -> AssertData {
    let place = || {
        plain(lin(
            0,
            vec![
                (8, VarData::Dim(1)),
                (SIZE, VarData::Param(ParamIx(BUFFER_PART))),
            ],
        ))
    };
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: place(),
        width: 8,
    };
    let view = ViewData {
        rank: 3,
        bounds: vec![lin(1, vec![]), count, lin(1, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    };
    let coordinate = |d| plain(lin(0, vec![(1, VarData::Dim(d))]));
    let node = NodeIdData {
        base: NodeIx(b),
        sub: 0,
    };
    let (group, index, element) = (plain(lin(group, vec![])), coordinate(index), coordinate(2));
    AssertData::Stores {
        view,
        target: TargetData {
            node,
            group,
            index,
            element,
            pin: None,
        },
    }
}

fn writes(a: &AssertData) -> ContractData {
    let writes = match a.clone() {
        AssertData::Stores { view, .. } => vec![view],
        _ => vec![],
    };
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes,
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: vec![event],
        items: plain(lin(1, vec![])),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// A plan of one unit that runs contract `k` and computes `nodes`.
fn plan(k: u64, nodes: Vec<NodeIdData>, entry: Vec<AssertData>, exit: Vec<AssertData>) -> PlanData {
    let none = || plain(lin(0, vec![]));
    let binding = BindingData {
        body_nodes: nodes,
        item_group: none(),
        item_index: none(),
        inputs: vec![],
        outputs: vec![],
    };
    PlanData {
        units: vec![UnitData {
            contract: ContractIx(k),
            binding,
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        }],
        streams: 1,
        entry,
        exit_srcs: exit.iter().map(|_| SrcData::Entry(0)).collect(),
        exit,
        frame: FrameData {
            params: vec![(1, 8), (0, 1), (0, 3)],
            allocs: (0..2)
                .map(|_| AllocData {
                    device: 0,
                    tiles: vec![lin(4 * SIZE, vec![])],
                })
                .collect(),
            buffers: (0..2)
                .map(|alloc| BufferData {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    }
}

fn input() -> AssertData {
    rows(INPUT, param(ROWS), 0, 1)
}

/// The row of the step before, which the step's plan reads, and its own, which it leaves.
fn before() -> AssertData {
    rows(STEP, param(BACK), -3, 0)
}
fn own() -> AssertData {
    rows(STEP, lin(1, vec![]), -2, 0)
}

/// Plan 0 leaves `taken`; plan 1 reads `read` and leaves `left`. Each writes what its own buffer
/// holds.
fn check(
    taken: Vec<AssertData>,
    read: Vec<AssertData>,
    left: Vec<AssertData>,
) -> Result<(), Refusal> {
    let node = NodeIdData {
        base: NodeIx(STEP),
        sub: 0,
    };
    let d = DeploymentData {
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
        contracts: vec![writes(&input()), writes(&own())],
        plans: vec![
            plan(0, vec![], vec![], taken),
            plan(1, vec![node], read, left),
        ],
    };
    check_kept_buffer_parts(&d, &PARTS, &mut 0)
}

/// Plan 1's entry fact is refused.
fn refused(cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(1),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

#[test]
fn both_plans_pass_on_what_a_later_record_reads() {
    assert_eq!(
        check(vec![input()], vec![input(), before()], vec![own()]),
        Ok(())
    );
}

/// No exit fact, one of fewer rows, one under the key of the step before.
#[test]
fn a_value_that_a_plan_does_not_pass_on_is_refused() {
    let facts = || vec![input(), before()];
    assert_eq!(
        check(vec![], facts(), vec![own()]),
        refused(CAUSE_BUFFER_PART_LOST, vec![0, 0])
    );
    assert_eq!(
        check(vec![input()], facts(), vec![]),
        refused(CAUSE_BUFFER_PART_LOST, vec![1, 1])
    );
    let fewer = rows(INPUT, lin(7, vec![]), 0, 1);
    assert_eq!(
        check(vec![fewer], facts(), vec![own()]),
        refused(CAUSE_BUFFER_PART_LOST, vec![0, 0])
    );
    assert_eq!(
        check(vec![input()], facts(), vec![before()]),
        refused(CAUSE_BUFFER_PART_LOST, vec![1, 1])
    );
}

/// A guard: its value may differ between the two records.
#[test]
fn an_entry_fact_of_another_form_is_refused() {
    let mut guarded = input();
    if let AssertData::Stores { view, .. } = &mut guarded {
        view.guards.push(plain(lin(0, vec![])));
    }
    assert_eq!(
        check(vec![input()], vec![guarded, before()], vec![own()]),
        refused(CAUSE_BUFFER_PART_FORM, vec![0])
    );
}

/// The step before, said to be there always: a request's first step has none.
#[test]
fn an_entry_fact_whose_count_is_not_its_names_is_refused() {
    let always = rows(STEP, lin(1, vec![]), -3, 0);
    assert_eq!(
        check(vec![input()], vec![input(), always], vec![own()]),
        refused(CAUSE_BUFFER_PART_NAME, vec![1])
    );
}
