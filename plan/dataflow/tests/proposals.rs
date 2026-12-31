//! Plans whose calls only propose (`check_proposals`): such a plan writes into no allocation where
//! a plan finds a value or an index word at its start. Plan 0 finds rows in one allocation and
//! reads a table in another; plan 1 runs one kernel that says only which bytes it touches.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::kept_stated::CAUSE_KEPT_INDEX;
use coral_plan_dataflow::proposals::*;
use coral_spec::model::value::WordKindData;

/// The rows that plan 0 finds.
const KEPT: u64 = 0;
/// A second part of their allocation.
const BESIDE: u64 = 1;
/// The table whose words plan 0's integer fact reads.
const TABLE: u64 = 2;
/// An allocation that no entry fact speaks of.
const OWN: u64 = 3;
/// A buffer in host memory.
const HOST: u64 = 4;

/// The device row of the GPU; row 0 is the host.
const GPU: u64 = 1;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn plain(c: i64) -> AffineData {
    AffineData {
        linear: lin(c, vec![]),
        words: vec![],
    }
}

/// Four rows of buffer `b`.
fn view(b: u64) -> ViewData {
    let offset = || AffineData {
        linear: lin(0, vec![(2, VarData::Dim(0))]),
        words: vec![],
    };
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: offset(),
        width: 2,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(4, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// Four rows of buffer `b` hold node `node`.
fn stored(b: u64, node: u64) -> AssertData {
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(node),
            sub: 0,
        },
        group: plain(0),
        index: plain(0),
        element: plain(0),
        pin: None,
    };
    AssertData::Stores {
        view: view(b),
        target,
    }
}

/// The first word of buffer `b` is no less than 0.
fn word_fact(b: u64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(b),
        index: lin(0, vec![]),
        kind: WordKindData::I32,
    };
    let conclusion = AffineData {
        linear: lin(0, vec![]),
        words: vec![(1, word)],
    };
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    }
}

/// A launch on row `device`, a copy with `peer` if there is one.
fn launch(device: u64, peer: Option<u64>) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    }
}

/// A contract of one launch that writes buffer `b` and says no value.
fn writes(l: LaunchData, b: u64) -> ContractData {
    let event = EventData {
        launches: vec![l],
        preds: vec![],
        reads: vec![view(KEPT)],
        writes: vec![view(b)],
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: vec![event],
        items: plain(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// A plan of one unit that runs contract `k`.
fn plan(k: u64, entry: Vec<AssertData>) -> PlanData {
    let binding = BindingData {
        body_nodes: vec![],
        item_group: plain(0),
        item_index: plain(0),
        inputs: vec![],
        outputs: vec![],
    };
    let alloc = |device| AllocData {
        device,
        tiles: vec![lin(64, vec![]), lin(64, vec![])],
    };
    let buffer = |alloc, first| BufferData {
        alloc,
        first,
        count: 1,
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
            params: vec![],
            allocs: vec![alloc(GPU), alloc(GPU), alloc(GPU), alloc(0)],
            buffers: vec![
                buffer(0, 0),
                buffer(0, 1),
                buffer(1, 0),
                buffer(2, 0),
                buffer(3, 0),
            ],
        },
        captured: None,
        hints: vec![],
    }
}

/// Plan 0 finds `entry` and copies from the host; plan 1's kernel writes buffer `b`.
fn deployment(entry: Vec<AssertData>, b: u64) -> DeploymentData {
    let device = |kind| DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindData::Host),
            device(DeviceKindData::Device {
                backend: "cpu".into(),
            }),
        ],
        reference_graph: GraphData {
            nodes: vec![
                NodeData {
                    op: 0,
                    inputs: vec![],
                },
                NodeData {
                    op: 1,
                    inputs: vec![],
                },
            ],
            kinds: vec![OpKindData::ClientInput, OpKindData::Weight],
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
            writes(launch(GPU, Some(0)), OWN),
            writes(launch(GPU, None), b),
        ],
        plans: vec![plan(0, entry), plan(1, vec![])],
    }
}

fn check(d: &DeploymentData) -> Result<(), Refusal> {
    check_proposals(d, &mut 0)
}

fn proposing(d: &DeploymentData, q: usize) -> bool {
    proposes_x(d, q, &mut 0)
}

/// Refused at plan 0's entry fact `x`, by plan 1.
fn written(x: i64) -> Result<(), Refusal> {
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
        cause: CAUSE_PROPOSAL_WRITES,
        site,
        values: vec![x, 1],
    })
}

/// It may read what plan 0 finds, and write what no plan finds.
#[test]
fn a_plan_that_writes_its_own_buffer_passes() {
    let d = deployment(vec![stored(KEPT, 7), word_fact(TABLE)], OWN);
    assert!(
        proposing(&d, 1) && !proposing(&d, 0),
        "plan 0 has a copy alone, and states a value"
    );
    assert_eq!(check(&d), Ok(()));
}

/// What a plan's facts name is listed once, however many plans only propose: five of them ask no
/// more than some thousands of steps of 1,000 facts, and a fact at the very end is still refused by
/// its place.
#[test]
fn the_facts_are_walked_once_for_all_plans_that_propose() {
    let mut d = deployment(vec![word_fact(TABLE); 1_000], OWN);
    for _ in 0..4 {
        let more = d.plans[1].clone();
        d.plans.push(more);
    }
    let mut steps = 0;
    assert_eq!(check_proposals(&d, &mut steps), Ok(()));
    assert!(steps < 3_000, "{steps} steps");
    d.plans[0].entry.push(stored(KEPT, 7));
    d.contracts[1] = writes(launch(GPU, None), KEPT);
    assert_eq!(check(&d), written(1_000));
}

#[test]
fn a_write_over_a_value_or_beside_it_is_refused() {
    for b in [KEPT, BESIDE] {
        assert_eq!(
            check(&deployment(vec![word_fact(TABLE), stored(KEPT, 7)], b)),
            written(1),
            "buffer {b}"
        );
    }
}

/// The page table: `kept_stated` asks nothing of who writes an integer fact's words.
#[test]
fn a_write_over_an_index_word_is_refused() {
    assert_eq!(
        check(&deployment(vec![stored(KEPT, 7), word_fact(TABLE)], TABLE)),
        written(1)
    );
}

/// A stored value that is found by a word of the table: the table counts, though no integer fact
/// names it.
#[test]
fn a_write_over_the_word_that_finds_a_value_is_refused() {
    let word = || {
        (
            1,
            WordData {
                buffer: BufferIx(TABLE),
                index: lin(0, vec![]),
                kind: WordKindData::I32,
            },
        )
    };
    type Put = fn(&mut ViewData, &mut TargetData, (i64, WordData));
    let places: [(&str, Put); 6] = [
        ("a cell", |v, _, w| v.cells[0].offset.words.push(w)),
        ("a guard", |v, _, w| {
            v.guards.push(AffineData {
                linear: lin(0, vec![]),
                words: vec![w],
            })
        }),
        ("the group", |_, t, w| t.group.words.push(w)),
        ("the index", |_, t, w| t.index.words.push(w)),
        ("the element", |_, t, w| t.element.words.push(w)),
        ("the pin", |_, t, w| {
            let guard = AffineData {
                linear: lin(0, vec![]),
                words: vec![w],
            };
            t.pin = Some(PinData {
                count: lin(1, vec![]),
                guards: vec![guard],
            });
        }),
    ];
    for (what, put) in places {
        let mut fact = stored(KEPT, 7);
        if let AssertData::Stores { view, target } = &mut fact {
            put(view, target, word());
        }
        assert_eq!(
            check(&deployment(vec![fact.clone()], OWN)),
            Ok(()),
            "{what}"
        );
        assert_eq!(check(&deployment(vec![fact], TABLE)), written(0), "{what}");
    }
}

/// A guard's word counts like the conclusion's.
#[test]
fn a_write_over_a_guards_word_is_refused() {
    let mut fact = word_fact(HOST);
    if let (AssertData::AllHold { guards, .. }, AssertData::AllHold { conclusion, .. }) =
        (&mut fact, word_fact(TABLE))
    {
        guards.push(conclusion);
    }
    assert_eq!(check(&deployment(vec![fact], TABLE)), written(0));
}

/// What arrives in host memory with each record is nobody's to keep: a request's words (node 0),
/// and an index word there.
#[test]
fn words_that_arrive_with_a_record_are_not_kept() {
    assert_eq!(
        check(&deployment(vec![stored(HOST, 0), word_fact(HOST)], HOST)),
        Ok(())
    );
    assert_eq!(
        check(&deployment(vec![stored(HOST, 7)], HOST)),
        written(0),
        "another value in host memory is kept"
    );
}

/// What a plan finds itself counts too.
#[test]
fn a_plan_may_not_write_over_its_own_table() {
    let mut d = deployment(vec![], TABLE);
    d.plans[1].entry.push(word_fact(TABLE));
    let site = Site {
        plan: Some(1),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    let want = Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_PROPOSAL_WRITES,
        site,
        values: vec![0, 1],
    };
    assert_eq!(check(&d), Err(want));
}

/// A buffer that the plan does not have is refused, not passed over.
#[test]
fn a_missing_buffer_is_refused() {
    let mut d = deployment(vec![stored(KEPT, 7)], OWN);
    d.contracts[1].events[0].writes = vec![view(9)];
    let site = Site {
        plan: Some(1),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    let want = Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_KEPT_INDEX,
        site,
        values: vec![0, 1],
    };
    assert_eq!(check(&d), Err(want));
}

/// One thing changed at a time, each makes it another kind of plan.
#[test]
fn a_plan_that_says_a_value_or_runs_no_kernel_is_no_such_plan() {
    type Change = fn(&mut DeploymentData);
    let changes: [(&str, Change); 6] = [
        ("a value at its start", |d| {
            d.plans[1].entry.push(stored(OWN, 7))
        }),
        ("a value at its end", |d| {
            d.plans[1].exit.push(stored(OWN, 7))
        }),
        ("two items", |d| d.contracts[1].items = plain(2)),
        ("a computed value", |d| {
            d.contracts[1].body.push(BodyNodeData {
                op: 0,
                args: vec![],
                len: plain(1),
            })
        }),
        ("a copy alone", |d| {
            d.contracts[1].events[0].launches = vec![launch(GPU, Some(0))]
        }),
        ("the host's own work alone", |d| {
            d.contracts[1].events[0].launches = vec![launch(0, None)]
        }),
    ];
    for (what, change) in changes {
        let mut d = deployment(vec![], OWN);
        assert!(proposing(&d, 1));
        change(&mut d);
        assert!(!proposing(&d, 1), "{what}");
    }
    let mut d = deployment(vec![], OWN);
    d.contracts[1].items = plain(0);
    assert!(proposing(&d, 1), "no item is no value either");
}
