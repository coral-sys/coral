//! Outputs kept in place from one record to the next (`check_kept_picks`), on two small plans that
//! both sample. Each reads the last record's picks in one buffer and leaves its own there. The
//! served models' plans are `coral-test-plans`'s (`tests/feed.rs`).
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
use coral_plan_dataflow::kept_picks::*;
use coral_spec::model::value::WordKindData;

/// The node of the output, and another one.
const SAMPLE: u64 = 7;
const LOGITS: u64 = 6;
/// Parameters: a record's rows, each of which gives an output where no table names picks, and the
/// entries the last record left.
const ROWS: u64 = 0;
const PREV: u64 = 1;
/// One more parameter, 0 in every record.
const NONE: u64 = 2;
/// The picks that a table names.
const PICKS: u64 = 3;
/// What the keys of the plans count with.
const PARTS: KeyParts = KeyParts {
    token_count_param: ROWS,
    picks: PICKS,
    load: 0,
    chain: 0,
    back: EdgeCount {
        edge: 0,
        count: u64::MAX,
    },
    past: EdgeCount {
        edge: 0,
        count: u64::MAX,
    },
    feed: 0,
    prev: PREV,
    value: 0,
    per_gpu_counts: (0, 0),
};
/// The groups of the two names: the record's own steps, and the kept picks.
const OWN: i64 = -2;
const KEPT: i64 = -4;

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

fn node(base: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub: 0,
    }
}

/// As many entries of buffer `b` as parameter `count` says hold node `of`, named in `group`.
fn picks(b: u64, count: u64, group: i64, of: u64) -> AssertData {
    let place = || plain(lin(0, vec![(8, VarData::Dim(0))]));
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: place(),
        width: 8,
    };
    let one = || lin(1, vec![]);
    let view = ViewData {
        rank: 3,
        bounds: vec![
            lin(0, vec![(1, VarData::Param(ParamIx(count)))]),
            one(),
            one(),
        ],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    };
    let coordinate = |d| plain(lin(0, vec![(1, VarData::Dim(d))]));
    let (group, index, element) = (plain(lin(group, vec![])), coordinate(0), coordinate(2));
    AssertData::Stores {
        view,
        target: TargetData {
            node: node(of),
            group,
            index,
            element,
            pin: None,
        },
    }
}

/// The contracts: one that writes nothing, and one that writes buffer 0.
const QUIET: u64 = 0;
const WRITES: u64 = 1;

/// A plan with one unit that computes `body`, and says nothing of what it writes.
fn plan(body: u64, entry: Vec<AssertData>, exit: Vec<AssertData>) -> PlanData {
    let key = || plain(lin(0, vec![]));
    let binding = BindingData {
        body_nodes: vec![node(body)],
        item_group: key(),
        item_index: key(),
        inputs: vec![],
        outputs: vec![],
    };
    let unit = UnitData {
        contract: ContractIx(QUIET),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    PlanData {
        units: vec![unit],
        streams: 1,
        entry,
        exit_srcs: vec![],
        exit,
        frame: FrameData {
            params: vec![(0, 4), (0, 4), (0, 0), (0, 4)],
            allocs: vec![alloc(), alloc()],
            buffers: vec![buffer(0), buffer(1)],
        },
        captured: None,
        hints: vec![],
    }
}

fn alloc() -> AllocData {
    AllocData {
        device: 1,
        tiles: vec![lin(32, vec![])],
    }
}

fn buffer(alloc: u64) -> BufferData {
    BufferData {
        alloc,
        first: 0,
        count: 1,
    }
}

fn contract(writes: Vec<ViewData>) -> ContractData {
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
        items: plain(lin(0, vec![])),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn deployment(plans: Vec<PlanData>) -> DeploymentData {
    let writes = match left() {
        AssertData::Stores { view, .. } => vec![view],
        _ => vec![],
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        // Row 0 is the host.
        devices: vec![
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
                ordinal: 0,
            },
            DeviceData {
                node: 0,
                kind: DeviceKindData::Device {
                    backend: "cpu".into(),
                },
                ordinal: 0,
            },
        ],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: hist,
        },
        cert: vec![],
        contracts: vec![contract(vec![]), contract(writes)],
        plans,
    }
}

fn check(plans: Vec<PlanData>) -> Result<(), Refusal> {
    check_kept_picks(&deployment(plans), &PARTS, &mut 0)
}

fn found() -> AssertData {
    picks(0, PREV, KEPT, SAMPLE)
}

fn left() -> AssertData {
    picks(0, ROWS, OWN, SAMPLE)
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
fn plans_that_leave_their_picks_pass() {
    let one = || plan(SAMPLE, vec![found()], vec![left()]);
    assert_eq!(check(vec![one(), one()]), Ok(()));
    // A plan that computes no output, as the load plan, may leave the buffer alone.
    assert_eq!(check(vec![one(), plan(LOGITS, vec![], vec![])]), Ok(()));
    // No plan reads a kept output: nothing is asked.
    assert_eq!(check(vec![plan(SAMPLE, vec![], vec![])]), Ok(()));
}

/// Control: a second plan that samples and says nothing of its picks, or leaves them in another
/// buffer (the first GPU's, when the reader is on the second).
#[test]
fn a_plan_that_leaves_its_picks_elsewhere_is_refused() {
    let one = || plan(SAMPLE, vec![found()], vec![left()]);
    for exit in [vec![], vec![picks(1, ROWS, OWN, SAMPLE)]] {
        assert_eq!(
            check(vec![one(), plan(SAMPLE, vec![], exit)]),
            refused(CAUSE_PICKS_LEFT, vec![0, 1])
        );
    }
}

/// `a` with another view or name.
fn edit(mut a: AssertData, f: fn(&mut ViewData, &mut TargetData)) -> AssertData {
    if let AssertData::Stores { view, target } = &mut a {
        f(view, target);
    }
    a
}

/// Controls: an exit fact in the same cells that does not say what the entry fact reads.
#[test]
fn an_exit_fact_that_says_something_else_is_refused() {
    let exits = [
        // Another record's picks, and another value.
        picks(0, ROWS, KEPT, SAMPLE),
        picks(0, ROWS, OWN, LOGITS),
        edit(left(), |v, _| {
            v.guards.push(plain(lin(0, vec![(1, VarData::Dim(0))])))
        }),
        edit(left(), |v, _| v.bounds[2] = lin(2, vec![])),
        edit(left(), |v, _| v.cells[0].offset.linear.constant = 8),
        edit(left(), |v, _| v.codec = 1),
        // As many as the last record left, and as many as a parameter says that is always 0: the
        // fact is about no pick of this record.
        picks(0, PREV, OWN, SAMPLE),
        picks(0, NONE, OWN, SAMPLE),
        // As many as a table names, and the fact names the rows themselves.
        picks(0, PICKS, OWN, SAMPLE),
        // No pick, twice as many as there are, one more, and as many as a parameter the plan does
        // not have.
        edit(left(), |v, _| {
            v.bounds[0].terms[0].1 = VarData::Param(ParamIx(4))
        }),
        edit(left(), |v, _| v.bounds[0] = lin(0, vec![])),
        edit(left(), |v, _| v.bounds[0].terms[0].0 = 2),
        edit(left(), |v, _| v.bounds[0].constant = 1),
        // Every entry under the name of one row, and each under the next one's.
        edit(left(), |_, t| t.index = plain(lin(0, vec![]))),
        edit(left(), |_, t| t.index.linear.constant = 1),
        edit(left(), |_, t| {
            t.pin = Some(PinData {
                guards: vec![],
                count: lin(1, vec![]),
            })
        }),
    ];
    for exit in exits {
        assert_eq!(
            check(vec![plan(SAMPLE, vec![found()], vec![exit])]),
            refused(CAUSE_PICKS_LEFT, vec![0, 0])
        );
    }
}

/// A writer whose rows are named through a table of the emitting ones leaves its picks as well.
/// Control: as many as the record has rows.
#[test]
fn a_name_through_a_table_counts_the_picks() {
    let word = || WordData {
        buffer: BufferIx(1),
        index: lin(3, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    for (count, want) in [
        (PICKS, Ok(())),
        (ROWS, refused(CAUSE_PICKS_LEFT, vec![0, 0])),
    ] {
        let mut exit = picks(0, count, OWN, SAMPLE);
        if let AssertData::Stores { target, .. } = &mut exit {
            target.index = AffineData {
                linear: lin(0, vec![]),
                words: vec![(1, word())],
            };
        }
        assert_eq!(check(vec![plan(SAMPLE, vec![found()], vec![exit])]), want);
    }
}

/// Controls: an entry fact that does not read entry `i` of one place on a device. Parameter `ROWS`
/// has more than one value.
#[test]
fn an_entry_fact_of_another_form_is_refused() {
    let facts = [
        edit(found(), |_, t| t.index = plain(lin(0, vec![]))),
        edit(found(), |v, _| {
            v.guards.push(plain(lin(0, vec![(1, VarData::Dim(0))])))
        }),
        edit(found(), |v, _| v.bounds[0] = lin(4, vec![])),
        // As many as this record's rows, as its picks, as another parameter of the plan, and as one
        // that it does not have.
        picks(0, ROWS, KEPT, SAMPLE),
        picks(0, PICKS, KEPT, SAMPLE),
        picks(0, NONE, KEPT, SAMPLE),
        edit(found(), |v, _| {
            v.bounds[0].terms[0].1 = VarData::Param(ParamIx(4))
        }),
        edit(found(), |v, _| {
            v.bounds[1] = lin(0, vec![(1, VarData::Param(ParamIx(ROWS)))])
        }),
        edit(found(), |v, _| v.rank = 2),
        edit(found(), |v, _| {
            v.cells[0]
                .offset
                .linear
                .terms
                .push((8, VarData::Param(ParamIx(ROWS))))
        }),
        edit(found(), |_, t| {
            t.element = plain(lin(0, vec![(1, VarData::Param(ParamIx(ROWS)))]))
        }),
    ];
    for fact in facts {
        assert_eq!(
            check(vec![plan(SAMPLE, vec![fact], vec![left()])]),
            refused(CAUSE_PICKS_FORM, vec![0])
        );
    }
    // The same fact about host memory.
    let mut host = plan(SAMPLE, vec![found()], vec![left()]);
    host.frame.allocs[0].device = 0;
    assert_eq!(check(vec![host]), refused(CAUSE_PICKS_FORM, vec![0]));
}

/// Control: a buffer that is one entry short of the most that the last record may have left. What
/// lies after it is another allocation's.
#[test]
fn an_entry_fact_that_reaches_past_its_buffer_is_refused() {
    let mut short = plan(SAMPLE, vec![found()], vec![left()]);
    short.frame.allocs[0].tiles[0].constant -= 8;
    assert_eq!(
        check(vec![short.clone()]),
        refused(CAUSE_PICKS_FIT, vec![0])
    );
    // Twin: the last record leaves at most as many as there is room for.
    short.frame.params[1].1 = 3;
    assert_eq!(check(vec![short]), Ok(()));
}

/// Control: a plan that computes another value writes where the picks are kept, and one that has no
/// such buffer.
#[test]
fn a_plan_that_writes_over_the_picks_is_refused() {
    let one = || plan(SAMPLE, vec![found()], vec![left()]);
    let mut over = plan(LOGITS, vec![], vec![left()]);
    over.units[0].contract = ContractIx(WRITES);
    let mut without = plan(LOGITS, vec![], vec![]);
    without.frame.buffers.clear();
    for other in [over, without] {
        assert_eq!(
            check(vec![one(), other]),
            refused(CAUSE_PICKS_OVER, vec![0, 1])
        );
    }
}

/// Control: an entry fact about an output that no plan computes. Its value never comes from
/// anywhere.
#[test]
fn an_output_that_no_plan_computes_is_refused() {
    assert_eq!(
        check(vec![plan(LOGITS, vec![found()], vec![left()])]),
        refused(CAUSE_NO_PICKS, vec![0])
    );
}

/// Two outputs are kept, in two buffers. A plan that computes both leaves both, and one that
/// computes neither leaves both alone.
///
/// Control: a plan that computes the one and leaves the other as an earlier record left it. Each
/// fact alone passes, but the entries of the two buffers would be two records'.
#[test]
fn a_plan_that_computes_one_of_two_kept_outputs_is_refused() {
    let entry = || vec![found(), picks(1, PREV, KEPT, LOGITS)];
    let both = || {
        let mut p = plan(SAMPLE, entry(), vec![left(), picks(1, ROWS, OWN, LOGITS)]);
        p.units[0].binding.body_nodes.push(node(LOGITS));
        p
    };
    let neither = plan(LOGITS - 1, vec![], vec![]);
    assert_eq!(check(vec![both(), neither.clone(), both()]), Ok(()));
    let split = Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_PICKS_SPLIT,
        site: Site {
            plan: Some(1),
            unit: None,
            contract: None,
            buffer: None,
            port: None,
            node: None,
        },
        values: vec![0, 1],
    });
    assert_eq!(
        check(vec![both(), plan(SAMPLE, vec![], vec![left()])]),
        split
    );
}

/// The flag that a session reads of each plan: its record gives the kept entries new names.
#[test]
fn a_plan_that_computes_a_kept_output_is_flagged() {
    let one = plan(SAMPLE, vec![found()], vec![left()]);
    let flags = |plans: Vec<PlanData>| {
        let d = deployment(plans);
        (0..d.plans.len())
            .map(|p| plan_keeps_outputs(&d, p, &mut 0))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        flags(vec![
            one.clone(),
            plan(LOGITS, vec![], vec![]),
            plan(SAMPLE, vec![], vec![left()])
        ]),
        [true, false, true]
    );
    // No record reads an output in place, so none is kept.
    assert_eq!(flags(vec![plan(SAMPLE, vec![], vec![left()])]), [false]);
}
