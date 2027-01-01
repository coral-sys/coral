//! The static check on units that span two GPUs: the all-reduce, the head's gather followed by a
//! permute on each GPU, and a kernel that computes one value on both.
#![allow(
    clippy::panic,
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_units::mirror::NOT_READ;
use coral_plan_ir::refusal::*;
use coral_plan_units::unit::*;
use coral_plan_units::one_output::*;
use coral_plan_units::one_output::NOT_SHOWN;

/// Elements in a part, tokens a batch may have, and the parameter that holds the batch's tokens.
const E: i64 = 4;
const TOKENS: i64 = 8;
const N: ParamIx = ParamIx(0);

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

/// The batch's tokens, `len` elements of 4 bytes each, packed in `buffer`.
fn token_values(buffer: u64, len: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(buffer),
        offset: aff(0, vec![(4 * len, VarData::Dim(0)), (4, VarData::Dim(2))]),
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![
            lin(0, vec![(1, VarData::Param(N))]),
            lin(1, vec![]),
            lin(len, vec![]),
        ],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn target(node: &NodeIdData) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: node.base,
            sub: node.sub,
        },
        group: aff(-2, vec![]),
        index: aff(0, vec![(1, VarData::Dim(0))]),
        element: aff(0, vec![(1, VarData::Dim(2))]),
        pin: None,
    }
}

fn port(view: ViewData, mirror: Option<u64>) -> PortData {
    PortData {
        view,
        members: aff(1, vec![]),
        zero: vec![],
        mirror,
        pin: None,
    }
}

/// An event with a launch on each of `ranks`, GPU `r` for rank `r`.
fn event(ranks: &[u64], preds: Vec<u64>) -> EventData {
    let launch = |r: &u64| LaunchData {
        kernel: 0,
        rank: *r,
        device: *r,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    EventData {
        launches: ranks.iter().map(launch).collect(),
        preds,
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    }
}

/// A unit whose one body node reads `args`, over ports `(node, buffer, mirror)` of `E` elements,
/// and writes `len` elements to buffers 2 and 3. Buffer `b` is on GPU `b % 2`.
struct Joint {
    nodes: NodesData,
    kinds: Vec<OpKindData>,
    lens: LensData,
    frame: FrameData,
    k: ContractData,
    b: BindingData,
}

/// Node 0 has parts 1 and 2, client inputs here; node 1 reads `reads`.
fn joint(
    events: Vec<EventData>,
    ports: Vec<(NodeIdData, u64, Option<u64>)>,
    reads: Vec<NodeIdData>,
    len: i64,
) -> Joint {
    let input = |source| InputData {
        source,
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    let leaf = || {
        Some(NodeData {
            op: 0,
            inputs: vec![],
        })
    };
    let args = (0..reads.len() as u64).map(OperandData::Input).collect();
    let sum = NodeData {
        op: 1,
        inputs: reads.into_iter().map(input).collect(),
    };
    let out = |b| OutputData {
        view: token_values(b, len),
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    };
    let body = || NodeIdData {
        base: NodeIx(1),
        sub: 0,
    };
    let size = 4 * 2 * E * TOKENS;
    Joint {
        nodes: NodesData {
            expansions: vec![
                ExpansionNodes {
                    subs: Places::of(vec![leaf(), leaf(), leaf()], None),
                },
                ExpansionNodes {
                    subs: Places::of(vec![Some(sum)], None),
                },
            ],
        },
        kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
        lens: LensData {
            expansion_lens: vec![
                ExpansionLens {
                    subs: Places::of(vec![E as u64; 3], 0),
                },
                ExpansionLens {
                    subs: Places::of(vec![len as u64], 0),
                },
            ],
        },
        frame: FrameData {
            params: vec![(1, TOKENS)],
            allocs: (0..2)
                .map(|device| AllocData {
                    device,
                    tiles: vec![lin(size, vec![]), lin(size, vec![])],
                })
                .collect(),
            buffers: (0..4)
                .map(|b| BufferData {
                    alloc: b % 2,
                    first: b / 2,
                    count: 1,
                })
                .collect(),
        },
        k: ContractData {
            events,
            items: aff(0, vec![(1, VarData::Param(N))]),
            inputs: ports
                .iter()
                .map(|(_, b, m)| port(token_values(*b, E), *m))
                .collect(),
            body: vec![BodyNodeData {
                op: 1,
                args,
                len: aff(len, vec![]),
            }],
            outputs: vec![out(2), out(3)],
        },
        b: BindingData {
            body_nodes: vec![body()],
            item_group: aff(-2, vec![]),
            item_index: aff(0, vec![(1, VarData::Dim(0))]),
            inputs: ports.iter().map(|(n, _, _)| target(n)).collect(),
            outputs: vec![target(&body()), target(&body())],
        },
    }
}

fn run(j: &Joint) -> Result<(), Refusal> {
    let t = UnitTables {
        nodes: &j.nodes,
        kinds: &j.kinds,
        lens: &j.lens,
        frame: &j.frame,
    };
    check_unit(
        &t,
        &j.k,
        &j.b,
        Site::none(),
        &mut StartAnswers::new(),
        &mut 0,
    )
}

/// Part `sub` of node 0, or the whole node for 0.
fn part(sub: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(0),
        sub,
    }
}

/// The all-reduce: one event on both GPUs reads each GPU's part, and each GPU's buffer gets the
/// sum.
fn all_reduce() -> Joint {
    joint(
        vec![event(&[0, 1], vec![])],
        vec![(part(1), 0, None), (part(2), 1, None)],
        vec![part(1), part(2)],
        E,
    )
}

/// One value computed on both GPUs from each one's copy of the input: the second port mirrors the
/// first.
fn replicated() -> Joint {
    let ports = vec![(part(0), 0, None), (part(0), 1, Some(0))];
    joint(
        vec![event(&[0], vec![]), event(&[1], vec![])],
        ports,
        vec![part(0)],
        E,
    )
}

#[test]
fn an_all_reduce_passes_also_in_place() {
    assert_eq!(run(&all_reduce()), Ok(()));
    let mut j = all_reduce();
    for (o, b) in j.k.outputs.iter_mut().zip([0, 1]) {
        o.view = token_values(b, E);
    }
    assert_eq!(run(&j), Ok(()));
}

#[test]
fn a_gather_with_a_permute_on_each_gpu_passes() {
    let events = vec![
        event(&[0, 1], vec![]),
        event(&[0], vec![0]),
        event(&[1], vec![0]),
    ];
    let ports = vec![(part(1), 0, None), (part(2), 1, None)];
    assert_eq!(
        run(&joint(events, ports, vec![part(1), part(2)], 2 * E)),
        Ok(())
    );
}

#[test]
fn a_kernel_that_computes_one_value_on_both_gpus_passes_with_a_mirror() {
    assert_eq!(run(&replicated()), Ok(()));
    // Without the mirror mark the second port feeds nothing: the check cannot know it is a copy.
    let mut j = replicated();
    j.k.inputs[1].mirror = None;
    let failed = |cause, port| {
        let site = Site {
            port,
            ..Site::none()
        };
        Err(Refusal::Failed {
            rule: Rule::Bindings,
            cause,
            site,
            values: if cause == NOT_READ { vec![0] } else { vec![] },
        })
    };
    assert_eq!(run(&j), failed(SHAPE, None));
    // The body node reads the mirror, not the port it copies. What a client sent is never a fault,
    // so both copies of it agree; a computed value may be one.
    let mut j = replicated();
    j.k.body[0].args = vec![OperandData::Input(1)];
    j.k.outputs[0].source = OperandData::Input(0);
    j.b.outputs[0] = target(&part(0));
    assert_eq!(run(&j), Ok(()));
    j.kinds[0] = OpKindData::Continuous;
    assert_eq!(run(&j), failed(NOT_READ, Some(1)));
}

#[test]
fn a_joint_event_launches_once_on_each_gpu() {
    let mut j = all_reduce();
    j.k.events[0].launches[1].device = 0;
    let site = Site::none();
    assert_eq!(
        run(&j),
        Err(Refusal::Failed {
            rule: Rule::Bindings,
            cause: EVENTS,
            site,
            values: vec![]
        })
    );
}

/// The sum of all rows, which each GPU stores for its own rows alone: GPU `q` those from `4 q` to
/// `4 q + 3`, at their own places in a buffer that has room for all.
fn each_its_rows() -> Joint {
    let mut j = all_reduce();
    for (q, o) in j.k.outputs.iter_mut().enumerate() {
        let from = 4 * q as i64;
        let own = || {
            vec![
                aff(-from, vec![(1, VarData::Dim(0))]),
                aff(from + 3, vec![(-1, VarData::Dim(0))]),
            ]
        };
        (o.view.guards, o.live) = (own(), own());
    }
    j
}

/// Why the unit is refused.
fn cause_of(j: &Joint) -> &'static str {
    match run(j) {
        Err(Refusal::Failed {
            rule: Rule::Bindings,
            cause,
            ..
        }) => cause,
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_output_may_be_stored_for_some_rows_alone() {
    assert_eq!(run(&each_its_rows()), Ok(()));
}

#[test]
fn an_output_for_some_rows_says_which_by_terms_of_the_row() {
    let refused = |change: fn(&mut OutputData)| {
        let mut j = each_its_rows();
        change(&mut j.k.outputs[1]);
        cause_of(&j)
    };
    // Its guards and what it says differ, or read an element: it is none of the forms, and the last
    // one that is tried says so. It says that it stores one row more than its view has, or one row
    // less.
    assert_eq!(refused(|o| o.live[0].linear.constant += 1), LIVE_NOT_FIRST);
    assert_eq!(
        refused(|o| o.view.guards[0].linear.constant += 1),
        LIVE_NOT_FIRST
    );
    // A guard that reads the element: then a row would be stored in part.
    assert_eq!(
        refused(|o| {
            for a in [&mut o.live[0], &mut o.view.guards[0]] {
                a.linear.terms[0].1 = VarData::Dim(2);
            }
        }),
        LIVE_NOT_FIRST
    );
    // The guards keep the points in the buffer, the plain view does not: the check asks that one.
    assert_eq!(
        refused(|o| {
            for c in o.view.cells.iter_mut().chain(&mut o.view.write_units) {
                c.offset.linear.constant = 32 * TOKENS;
            }
        }),
        OUT_OFFSET
    );
    // Its box has a row more than the unit has items: a point that nobody asked for.
    assert_eq!(refused(|o| o.view.bounds[0].constant += 1), NOT_SHOWN);
    // Two rows in one place.
    assert_eq!(
        refused(|o| {
            for c in o.view.cells.iter_mut().chain(&mut o.view.write_units) {
                c.offset.linear.terms.remove(0);
            }
        }),
        ELEMENTS_MEET
    );
}
