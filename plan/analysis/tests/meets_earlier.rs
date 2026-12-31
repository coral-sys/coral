//! `meets_earlier`: of a run of events, the earlier ones that each meets. A tile that one writes, a
//! fact that one leaves and the other asks, two collectives; and nothing else on one card: not one
//! allocation, not two loads of one tile, not a fact that both leave.
use coral_plan_analysis::meets_earlier::meets_earlier;
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx};
use coral_spec::model::value::WordKindData;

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

/// One element of four bytes, `at` bytes into buffer `b`.
fn view(b: u64, at: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: aff(at),
        width: 4,
    };
    ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0),
    }
}

/// The first word of buffer `b` is `least` or more.
fn fact(b: u64, least: i64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(b),
        index: lin(0),
        kind: WordKindData::I32,
    };
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(-least),
            words: vec![(1, word)],
        },
    }
}

/// An event of one launch that does nothing.
fn idle() -> EventData {
    EventData {
        launches: vec![launch()],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    }
}

fn launch() -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    }
}

fn reads(b: u64) -> EventData {
    EventData {
        reads: vec![view(b, 0)],
        ..idle()
    }
}

fn writes(b: u64) -> EventData {
    EventData {
        writes: vec![view(b, 0)],
        ..idle()
    }
}

fn leaves(f: AssertData) -> EventData {
    EventData {
        int_post: vec![f],
        ..idle()
    }
}

fn asks(f: AssertData) -> EventData {
    EventData {
        int_pre: vec![f],
        ..idle()
    }
}

/// An event with a launch on two cards.
fn joint() -> EventData {
    EventData {
        launches: vec![launch(), launch()],
        ..idle()
    }
}

/// One allocation of four tiles of 64 bytes. Buffers 0 to 3 are a tile each, buffer 4 is the first
/// two.
fn frame() -> FrameData {
    let run = |first, count| BufferData {
        alloc: 0,
        first,
        count,
    };
    FrameData {
        params: vec![],
        allocs: vec![AllocData {
            device: 0,
            tiles: (0..4).map(|_| lin(64)).collect(),
        }],
        buffers: vec![run(0, 1), run(1, 1), run(2, 1), run(3, 1), run(0, 2)],
    }
}

/// A deployment of one plan of one unit, whose kernel has these events.
fn deployment(events: Vec<EventData>) -> DeploymentData {
    let unit = UnitData {
        contract: ContractIx(0),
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
    let plan = PlanData {
        units: vec![unit],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: frame(),
        captured: None,
        hints: vec![],
    };
    let contract = ContractData {
        events,
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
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
        contracts: vec![contract],
        plans: vec![plan],
    }
}

/// The lists of all the events, one behind the other.
fn met(events: Vec<EventData>) -> Vec<Vec<usize>> {
    let run: Vec<(usize, usize)> = (0..events.len()).map(|j| (0, j)).collect();
    of_run(events, &run)
}

fn of_run(events: Vec<EventData>, run: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let r = meets_earlier(&deployment(events), 0, run);
    (0..r.rows()).map(|b| r.row(b).to_vec()).collect()
}

/// A load behind a store, a store behind a load and a store behind a store meet by one tile, in two
/// buffers as in one. The lists rise.
#[test]
fn a_tile_that_one_writes() {
    let e = vec![writes(0), reads(0), reads(4), writes(4), writes(1)];
    assert_eq!(
        met(e),
        [vec![], vec![0], vec![0], vec![0, 1, 2], vec![2, 3]]
    );
}

/// One allocation, two tiles: they do not meet, and neither do two loads of one tile.
#[test]
fn no_tile_that_one_writes() {
    let none: [Vec<usize>; 4] = [vec![], vec![], vec![], vec![]];
    assert_eq!(met(vec![writes(0), writes(1), reads(2), writes(3)]), none);
    assert_eq!(met(vec![reads(0), reads(4), reads(1), reads(0)]), none);
}

/// Neither writes a word of the fact, and still the one that asks it stands behind the one that
/// leaves it, and the other way round.
#[test]
fn a_fact_that_one_leaves() {
    let e = vec![
        asks(fact(3, 0)),
        leaves(fact(3, 0)),
        asks(fact(3, 0)),
        asks(fact(3, 1)),
    ];
    assert_eq!(met(e), [vec![], vec![0], vec![1], vec![]]);
}

/// Two that leave one fact do not meet, nor two that ask it, nor facts that differ in a number or
/// in the buffer.
#[test]
fn facts_that_are_not_handed_on() {
    let none: [Vec<usize>; 3] = [vec![], vec![], vec![]];
    let f = || fact(3, 0);
    assert_eq!(met(vec![leaves(f()), leaves(f()), leaves(f())]), none);
    assert_eq!(met(vec![asks(f()), asks(f()), asks(f())]), none);
    assert_eq!(
        met(vec![leaves(f()), asks(fact(3, 1)), asks(fact(2, 0))]),
        none
    );
}

/// The word of a fact is read: who writes it meets who states it.
#[test]
fn a_store_into_the_word_of_a_fact() {
    assert_eq!(
        met(vec![leaves(fact(3, 0)), writes(3), asks(fact(3, 0))]),
        [vec![], vec![0], vec![0, 1]]
    );
}

/// Two collectives meet without a tile, and so do two launches on one communicator, as in a group
/// of one card; a collective and a lone launch do not.
#[test]
fn two_collectives() {
    let call = || EventData {
        launches: vec![LaunchData {
            comm: Some(7),
            ..launch()
        }],
        ..idle()
    };
    assert_eq!(
        met(vec![call(), reads(0), call()]),
        [vec![], vec![], vec![0]]
    );
    assert_eq!(
        met(vec![joint(), reads(0), joint()]),
        [vec![], vec![], vec![0]]
    );
}

/// The numbers are places in the run, not in the plan, and a run may leave events out.
#[test]
fn a_part_of_the_plan() {
    let e = vec![writes(0), reads(1), reads(0), writes(1)];
    assert_eq!(
        of_run(e, &[(0, 1), (0, 0), (0, 3), (0, 2)]),
        [vec![], vec![], vec![0], vec![1]]
    );
}

/// **PLANTED: an event that the plan does not have, and one whose view leaves its buffer**: each
/// event is given every earlier one.
#[test]
fn what_cannot_be_read_meets_all() {
    let all = [vec![], vec![0], vec![0, 1]];
    assert_eq!(of_run(vec![idle(), idle()], &[(0, 0), (0, 2), (0, 1)]), all);
    assert_eq!(of_run(vec![idle()], &[(0, 0), (1, 0), (0, 0)]), all);
    let outside = EventData {
        reads: vec![view(0, 64)],
        ..idle()
    };
    assert_eq!(met(vec![idle(), outside, idle()]), all);
}
