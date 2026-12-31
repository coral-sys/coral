//! Kept values in parts of a buffer (`check_param_parts`): each record keeps its rows in the part
//! that its parameter 1 names, 64 bytes a part, and every plan writes that buffer in its own part
//! only. Plan 0 reads and writes the rows; plan 1 writes them too.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::param_parts::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

/// The bytes of one record's part.
const SIZE: i64 = 64;
/// Buffers: the parts, a second buffer in the same allocation, and one elsewhere.
const PARTS: u64 = 0;
const BESIDE: u64 = 1;
const OTHER: u64 = 2;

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

/// `P0` rows (at most 8) of 8 bytes in buffer `b`, from byte `at` on of the part that parameter
/// `part` names.
fn rows(b: u64, at: i64, part: u64) -> ViewData {
    let place = || {
        plain(lin(
            at,
            vec![(8, VarData::Dim(0)), (SIZE, VarData::Param(ParamIx(part)))],
        ))
    };
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: place(),
        width: 8,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(0, vec![(1, VarData::Param(ParamIx(0)))])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn stored(view: ViewData) -> AssertData {
    let none = || plain(lin(0, vec![]));
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    AssertData::Stores {
        view,
        target: TargetData {
            node,
            group: none(),
            index: none(),
            element: none(),
            pin: None,
        },
    }
}

/// A plan of one unit that runs contract `k`. Parameters: the rows, 1 to 8, and two part numbers, 0
/// to 3.
fn plan(k: u64, entry: Vec<AssertData>) -> PlanData {
    let none = || plain(lin(0, vec![]));
    let binding = BindingData {
        body_nodes: vec![],
        item_group: none(),
        item_index: none(),
        inputs: vec![],
        outputs: vec![],
    };
    let buffer = |alloc, first| BufferData {
        alloc,
        first,
        count: 1,
    };
    let alloc = || AllocData {
        device: 0,
        tiles: vec![lin(4 * SIZE, vec![]), lin(4 * SIZE, vec![])],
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
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(1, 8), (0, 3), (0, 3)],
            allocs: vec![alloc(), alloc()],
            buffers: vec![buffer(0, 0), buffer(0, 1), buffer(1, 0)],
        },
        captured: None,
        hints: vec![],
    }
}

fn writes(view: ViewData) -> ContractData {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![view],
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

/// Plan 0 enters with the rows `kept` and writes its own part; plan 1 writes `other`.
fn check(kept: ViewData, other: ViewData) -> Result<(), Refusal> {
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
        contracts: vec![writes(rows(PARTS, 0, 1)), writes(other)],
        plans: vec![plan(0, vec![stored(kept)]), plan(1, vec![])],
    };
    check_param_parts(&d, &mut 0)
}

fn refused(cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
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
fn both_plans_write_their_own_part() {
    assert_eq!(check(rows(PARTS, 0, 1), rows(PARTS, 0, 1)), Ok(()));
    assert_eq!(check(rows(PARTS, 0, 1), rows(OTHER, 8, 2)), Ok(()));
}

/// A store one part further on, one part before, one row past the end, and one that starts before
/// the part.
#[test]
fn a_store_outside_its_part_is_refused() {
    for at in [SIZE, -SIZE, 8, -8] {
        assert_eq!(
            check(rows(PARTS, 0, 1), rows(PARTS, at, 1)),
            refused(CAUSE_PART_WRITE, vec![0, 1, 0])
        );
    }
}

/// A store in the part that another parameter names: two numbers of one record need not agree.
#[test]
fn a_store_in_another_parameters_part_is_refused() {
    assert_eq!(
        check(rows(PARTS, 0, 1), rows(PARTS, 0, 2)),
        refused(CAUSE_PART_WRITE, vec![0, 1, 0])
    );
}

/// A store to another buffer of the allocation, and one whose place loads a word: where it lies is
/// not known here.
#[test]
fn a_store_that_cannot_be_placed_is_refused() {
    assert_eq!(
        check(rows(PARTS, 0, 1), rows(BESIDE, 0, 1)),
        refused(CAUSE_PART_WRITE, vec![0, 1, 0])
    );
    let mut by_word = rows(PARTS, 0, 1);
    let index = lin(0, vec![]);
    by_word.write_units[0].offset.words = vec![(
        8,
        WordData {
            buffer: BufferIx(OTHER),
            index,
            kind: WordKindData::U32,
        },
    )];
    assert_eq!(
        check(rows(PARTS, 0, 1), by_word),
        refused(CAUSE_PART_WRITE, vec![0, 1, 0])
    );
}

/// The cached positions themselves reach into the next part.
#[test]
fn a_kept_value_past_its_part_is_refused() {
    assert_eq!(
        check(rows(PARTS, 8, 1), rows(PARTS, 0, 1)),
        refused(CAUSE_PART_LEFT, vec![0])
    );
}

/// A kept value whose place has no parameter is not this check's: `kept_stated` speaks of it.
#[test]
fn a_value_in_no_part_is_not_judged() {
    let mut whole = rows(PARTS, 0, 1);
    whole.cells[0].offset.linear.terms.pop();
    assert_eq!(check(whole, rows(PARTS, SIZE, 1)), Ok(()));
}
