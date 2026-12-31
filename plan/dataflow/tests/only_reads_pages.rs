//! Which plans only read the pages (`only_reads_pages`): those that write into no allocation in
//! which any plan finds a paged value.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_dataflow::only_reads_pages::decide_only_reads_pages;
use coral_spec::model::value::WordKindData;

const POOL: u64 = 0;
const TABLE: u64 = 1;
/// Another buffer in the allocation of the pool.
const BESIDE: u64 = 2;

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

/// A row of page `D(1)` of request `D(0)`, whose number the table has, in buffer `pool`.
fn page_view(pool: u64) -> ViewData {
    let page = WordData {
        buffer: BufferIx(TABLE),
        index: lin(0, vec![(8, VarData::Dim(0)), (1, VarData::Dim(1))]),
        kind: WordKindData::I32,
    };
    ViewData {
        rank: 2,
        bounds: vec![lin(4, vec![]), lin(8, vec![])],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(pool),
            offset: AffineData {
                linear: lin(0, vec![]),
                words: vec![(4096, page)],
            },
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The value in that page.
fn paged_in(pool: u64) -> AssertData {
    let zero = || plain(lin(0, vec![]));
    AssertData::Stores {
        view: page_view(pool),
        target: TargetData {
            node: NodeIdData {
                base: NodeIx(7),
                sub: 0,
            },
            group: zero(),
            index: zero(),
            element: zero(),
            pin: None,
        },
    }
}

/// A plan whose units run the contracts `ks`: 0 writes into the pool, 1 beside it in its
/// allocation, 2 elsewhere.
fn launches(ks: Vec<u64>, entry: Vec<AssertData>) -> PlanData {
    let unit = |k| UnitData {
        contract: ContractIx(k),
        binding: BindingData {
            body_nodes: vec![],
            item_group: plain(lin(0, vec![])),
            item_index: plain(lin(0, vec![])),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    PlanData {
        units: ks.into_iter().map(unit).collect(),
        streams: 1,
        entry,
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: [64, 64]
                .map(|n| AllocData {
                    device: 1,
                    tiles: vec![lin(n, vec![]), lin(n, vec![])],
                })
                .into(),
            buffers: [(0, 0), (1, 0), (0, 1), (1, 1)]
                .map(|(alloc, first)| BufferData {
                    alloc,
                    first,
                    count: 1,
                })
                .into(),
        },
        captured: None,
        hints: vec![],
    }
}

/// A contract that writes into buffer `b`.
fn writes(b: u64) -> ContractData {
    let mut view = page_view(POOL);
    view.write_units = vec![CellData {
        buffer: BufferIx(b),
        offset: plain(lin(0, vec![])),
        width: 2,
    }];
    ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes: vec![view],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: plain(lin(1, vec![])),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// The plans, with what they launch.
fn deployment(plans: Vec<PlanData>) -> DeploymentData {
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
        contracts: [POOL, BESIDE, TABLE].map(writes).into(),
        plans,
    }
}

/// The deployment with the round that runs the contracts `ks` as its plan 0, which reads the pages
/// of the pool; `other` is what another plan finds.
fn with_round(ks: Vec<u64>, other: Vec<AssertData>) -> DeploymentData {
    // The check asks nothing of a fact that is not about a page.
    let read = paged_in(POOL);
    assert!(paged_x(&read) && other.iter().all(paged_x));
    deployment(vec![launches(ks, vec![read]), launches(vec![0], other)])
}

/// Whether that round only reads the pages.
fn round_only_reads(ks: Vec<u64>, other: Vec<AssertData>) -> Option<bool> {
    decide_only_reads_pages(&with_round(ks, other), 0)
}

#[test]
fn a_plan_that_writes_elsewhere_only_reads_the_pages() {
    for ks in [vec![], vec![2], vec![2, 2]] {
        assert_eq!(round_only_reads(ks, vec![paged_in(POOL)]), Some(true));
    }
}

#[test]
fn one_write_in_the_allocation_of_the_pages_is_enough() {
    // Through the pool, through another buffer beside it, and wherever the unit stands.
    for ks in [vec![0], vec![1], vec![2, 0], vec![0, 2]] {
        assert_eq!(round_only_reads(ks, vec![paged_in(POOL)]), Some(false));
    }
}

#[test]
fn the_pages_of_another_plan_count_too() {
    let other = vec![paged_in(POOL), paged_in(TABLE)];
    assert_eq!(round_only_reads(vec![2], other), Some(false));
}

#[test]
fn a_later_event_and_a_later_cell_of_a_later_unit_count() {
    // The round's second unit gets a second event, which writes elsewhere.
    let mut d = with_round(vec![2, 3], vec![paged_in(POOL)]);
    d.contracts.push(writes(TABLE));
    d.contracts[3].events.push(writes(TABLE).events.remove(0));
    assert_eq!(decide_only_reads_pages(&d, 0), Some(true));
    // One cell more there, through each buffer of the pages' allocation.
    for b in [POOL, BESIDE] {
        let cell = writes(b).events.remove(0).writes.remove(0).write_units;
        let mut d = d.clone();
        d.contracts[3].events[1].writes[0].write_units.extend(cell);
        assert_eq!(decide_only_reads_pages(&d, 0), Some(false));
    }
}

#[test]
fn a_write_to_a_buffer_that_the_plan_lacks_is_no_answer() {
    let mut d = with_round(vec![2], vec![paged_in(POOL)]);
    d.contracts[2].events[0].writes[0].write_units[0].buffer = BufferIx(99);
    assert_eq!(decide_only_reads_pages(&d, 0), None);
}

#[test]
fn a_unit_without_a_contract_writes_nothing() {
    // The start refuses such a plan for that; nothing is said of its pages.
    assert_eq!(round_only_reads(vec![99], vec![paged_in(POOL)]), Some(true));
}
