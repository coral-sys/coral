//! The check that the units between are disjoint from the read, with the piece's carried facts
//! (`values_index::check_units_disjoint_given`) against a read that loads a page word: a unit
//! writing another buffer passes; a unit writing the read's pool is refused as a writer between,
//! naming the unit and event; a page-bound fact whose source is the span's first unit is not
//! assumed, so the read does not fit and is refused as leaving its buffers.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::values_given::CarriedFactsData;
use coral_plan_dataflow::values_index::check_units_disjoint_given;
use coral_plan_dataflow::values_src::{CAUSE_READ_OUTSIDE, CAUSE_WRITER_BETWEEN};
use vstd::prelude::Ghost;
use coral_spec::model::value::WordKindData;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(c: i64) -> AffineData {
    AffineData {
        linear: lin(c, vec![]),
        words: vec![],
    }
}

const POOL: u64 = 0;
const TABLE: u64 = 1;
const OTHER: u64 = 2;
const NAMES: u64 = 4;

/// Allocation 0 has three 64-byte tiles: the pool, its page table, and another buffer; allocation 1
/// has two more, the second the table the name's word comes from.
fn frame() -> FrameData {
    FrameData {
        params: vec![],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![lin(64, vec![]), lin(64, vec![]), lin(64, vec![])],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(64, vec![]), lin(64, vec![])],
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
                alloc: 0,
                first: 2,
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
    }
}

fn table_word() -> WordData {
    WordData {
        buffer: BufferIx(TABLE),
        index: lin(0, vec![]),
        kind: WordKindData::U32,
    }
}

/// Sixteen four-byte cells of buffer `b`, written.
fn write_view(b: u64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: AffineData {
            linear: lin(0, vec![(4, VarData::Dim(0))]),
            words: vec![],
        },
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(16, vec![])],
        guards: vec![],
        cells: vec![],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The read: four cells of the pool, in the page (of 16 bytes) the table's word names.
fn paged_read() -> ViewData {
    let cell = CellData {
        buffer: BufferIx(POOL),
        offset: AffineData {
            linear: lin(0, vec![(4, VarData::Dim(0))]),
            words: vec![(16, table_word())],
        },
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(4, vec![])],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The read's name, whose index loads a word of `NAMES`.
fn target() -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: aff(0),
        index: AffineData {
            linear: lin(0, vec![]),
            words: vec![(
                1,
                WordData {
                    buffer: BufferIx(NAMES),
                    index: lin(0, vec![]),
                    kind: WordKindData::U32,
                },
            )],
        },
        element: aff(0),
        pin: None,
    }
}

/// The page bound: `2 - page >= 0` over the read's box.
fn page_bound() -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(4, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(2, vec![]),
            words: vec![(-1, table_word())],
        },
    }
}

/// Contract 0 writes `OTHER`; contract 1 writes the pool.
fn contracts() -> Vec<ContractData> {
    let writer = |b| ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes: vec![write_view(b)],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    vec![writer(OTHER), writer(POOL)]
}

/// One plan whose one unit runs contract `c`.
fn deployment(c: u64) -> DeploymentData {
    let unit = UnitData {
        contract: ContractIx(c),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0),
            item_index: aff(0),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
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
        contracts: contracts(),
        plans: vec![PlanData {
            units: vec![unit],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: frame(),
            captured: None,
            hints: Vec::new(),
        }],
    }
}

/// Check the one unit between, with the page bound carried from unit `live_from` on (-1: an entry
/// fact).
fn check(c: u64, live_from: i64) -> Result<(), Refusal> {
    let d = deployment(c);
    let (facts, live) = (vec![page_bound()], vec![live_from]);
    let cf = CarriedFactsData {
        facts: &facts,
        live_from: &live,
    };
    let (v, t) = (paged_read(), target());
    check_units_disjoint_given(
        &d,
        0,
        &None,
        (0, 1),
        (&v, &t),
        (&cf, Ghost::assume_new()),
        ((Some(1), 0), &mut 0),
    )
}

/// Refused by rule ReachingDefs at the reader (unit 1, port 0).
fn failed(cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(1)),
        contract: None,
        buffer: None,
        port: Some(0),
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
fn a_unit_writing_another_buffer_passes() {
    assert_eq!(check(0, -1), Ok(()));
}

#[test]
fn a_unit_writing_the_pool_is_a_writer_between() {
    assert_eq!(check(1, -1), failed(CAUSE_WRITER_BETWEEN, vec![0, 0]));
}

#[test]
fn a_page_bound_from_the_span_s_first_unit_is_not_assumed() {
    assert_eq!(check(0, 0), failed(CAUSE_READ_OUTSIDE, vec![]));
}
