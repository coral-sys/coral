//! `more_asked`: a unit on two GPUs whose second event states the facts of its own GPU. The unit
//! check takes it by those facts, and refuses it without them, or if one is missing, or if an event
//! before may have touched the same GPU.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::*;
use coral_plan_ir::data::*;
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_units::port_points::PORT_POINTS;
use coral_plan_units::static_bindings::*;
use coral_plan_verifier::more_asked::AskedOfUnits;
use coral_spec::model::value::WordKindData;
use std::sync::Arc;

/// Elements in a value, tokens a batch may have, and values that buffer 0 holds.
const E: i64 = 4;
const TOKENS: i64 = 8;
const POOL: i64 = 32;
/// Parameters: the batch's tokens, and how many entries of buffer 0 hold a value.
const N: u64 = 0;
const KEPT: u64 = 1;
/// The buffer with the tables: `HAS[t]` says whether token `t` has the member, `ENTRY[t]` which
/// entry of buffer 0 it is.
const TABLES: u64 = 2;
const HAS: i64 = 0;
const ENTRY: i64 = 8;

fn dim(d: u64) -> VarData {
    VarData::Dim(d)
}

fn par(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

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

/// `linear + k * table[t]`.
fn at_token(linear: LinearData, k: i64, table: i64) -> AffineData {
    let word = WordData {
        buffer: BufferIx(TABLES),
        index: lin(table, vec![(1, dim(0))]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear,
        words: vec![(k, word)],
    }
}

fn has(c: i64, k: i64) -> AffineData {
    at_token(lin(c, vec![]), k, HAS)
}

fn entry() -> AffineData {
    at_token(lin(0, vec![]), 1, ENTRY)
}

/// `KEPT - 1 - ENTRY[t]`.
fn below_kept() -> AffineData {
    at_token(lin(-1, vec![(1, par(KEPT))]), -1, ENTRY)
}

/// `conclusion >= 0` for each of the tables' tokens where the guards hold.
fn each(guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(TOKENS, vec![])],
        guards,
        conclusion,
    }
}

/// What the tables of the second GPU say: `HAS` is 0 or 1, and where it is 1 the entry is one that
/// is kept.
fn facts() -> Vec<AssertData> {
    vec![
        each(vec![], has(0, 1)),
        each(vec![], has(1, -1)),
        each(vec![has(-1, 1)], entry()),
        each(vec![has(-1, 1)], below_kept()),
    ]
}

/// A value of `E` elements a token in `buffer`, at `offset`.
fn view(buffer: u64, offset: AffineData, guards: Vec<AffineData>) -> ViewData {
    ViewData {
        rank: 3,
        bounds: vec![lin(0, vec![(1, par(N))]), lin(1, vec![]), lin(E, vec![])],
        guards,
        cells: vec![CellData {
            buffer: BufferIx(buffer),
            offset,
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn id(base: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub: 0,
    }
}

fn target(base: u64, group: i64, index: AffineData) -> TargetData {
    TargetData {
        node: id(base),
        group: aff(group, vec![]),
        index,
        element: aff(0, vec![(1, dim(2))]),
        pin: None,
    }
}

/// An event on card `device` that asks `int_pre`.
fn event(device: u64, int_pre: Vec<AssertData>) -> EventData {
    EventData {
        launches: vec![LaunchData {
            kernel: 0,
            rank: device,
            device,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer: None,
            args: vec![],
            comm: None,
        }],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre,
        int_post: vec![],
    }
}

/// Token `t` of the unit reads entry `ENTRY[t]` of buffer 0 when `HAS[t]` is 1, computes node 1 and
/// stores it in buffer 1.
fn contract(events: Vec<EventData>) -> ContractData {
    let by_entry = AffineData {
        linear: lin(0, vec![(4, dim(2))]),
        words: at_token(lin(0, vec![]), 4 * E, ENTRY).words,
    };
    let mut stored = view(1, aff(0, vec![(4 * E, dim(0)), (4, dim(2))]), vec![]);
    stored.write_units = stored.cells.clone();
    ContractData {
        events,
        items: aff(0, vec![(1, par(N))]),
        inputs: vec![PortData {
            view: view(0, by_entry, vec![has(-1, 1), entry(), below_kept()]),
            members: has(0, 1),
            zero: vec![],
            mirror: None,
            pin: None,
        }],
        body: vec![BodyNodeData {
            op: 1,
            args: vec![OperandData::Input(0)],
            len: aff(E, vec![]),
        }],
        outputs: vec![OutputData {
            view: stored,
            source: OperandData::Body(0),
            live: vec![],
            pin: None,
        }],
    }
}

/// One plan of one unit with these events. Node 0 is a client input, and node 1 reads it.
fn deployment(events: Vec<EventData>) -> (DeploymentData, Arc<NodesData>, Arc<LensData>) {
    let token = || aff(0, vec![(1, dim(0))]);
    let unit = UnitData {
        contract: ContractIx(0),
        binding: BindingData {
            body_nodes: vec![id(1)],
            item_group: aff(-2, vec![]),
            item_index: token(),
            inputs: vec![target(0, -4, entry())],
            outputs: vec![target(1, -2, token())],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let alloc = |device, tiles: Vec<i64>| AllocData {
        device,
        tiles: tiles.into_iter().map(|b| lin(b, vec![])).collect(),
    };
    let buffer = |first| BufferData {
        alloc: 0,
        first,
        count: 1,
    };
    let plan = PlanData {
        units: vec![unit],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(1, TOKENS), (0, POOL)],
            allocs: vec![alloc(1, vec![4 * E * POOL, 4 * E * POOL, 256])],
            buffers: (0..3).map(buffer).collect(),
        },
        captured: None,
        hints: vec![],
    };
    let node = |op, inputs| ExpansionNodes {
        subs: Places::of(vec![Some(NodeData { op, inputs })], None),
    };
    let reads = InputData {
        source: id(0),
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    let length = || ExpansionLens {
        subs: Places::of(vec![E as u64], 0),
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
            kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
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
        contracts: vec![contract(events)],
        plans: vec![plan],
    };
    let nodes = NodesData {
        expansions: vec![node(0, vec![]), node(1, vec![reads])],
    };
    let lens = LensData {
        expansion_lens: vec![length(), length()],
    };
    (d, Arc::new(nodes), Arc::new(lens))
}

/// The unit check, by the first event's facts alone.
fn by_the_first(events: Vec<EventData>) -> Result<(), Refusal> {
    let (d, ns, t) = deployment(events);
    check_static_bindings(&d, (&ns, &t), NoMore { d: &d }, &Sequential, &mut 0)
}

/// The unit check, by the later events' facts too.
fn by_all(events: Vec<EventData>) -> Result<(), Refusal> {
    let (d, ns, t) = deployment(events);
    let more = AskedOfUnits::of_deployment(&d, &Sequential, &mut 0)?;
    check_static_bindings(&d, (&ns, &t), more, &Sequential, &mut 0)
}

/// The port's points are not those that its count names. `asked`: how many facts the unit was asked
/// by, if it was asked twice.
fn refused(asked: Option<i64>) -> Result<(), Refusal> {
    Err(Refusal::Failed {
        rule: Rule::Bindings,
        cause: PORT_POINTS,
        site: Site {
            plan: Some(0),
            unit: Some(UnitIx(0)),
            contract: Some(ContractIx(0)),
            port: Some(0),
            ..Site::none()
        },
        values: asked.into_iter().collect(),
    })
}

#[test]
fn a_unit_on_one_gpu_passes_by_its_first_event() {
    let one = || vec![event(0, facts())];
    assert_eq!(by_the_first(one()), Ok(()));
    assert_eq!(by_all(one()), Ok(()));
}

#[test]
fn the_second_gpus_facts_carry_its_port() {
    let two = || vec![event(0, vec![]), event(1, facts())];
    assert_eq!(by_the_first(two()), refused(None));
    assert_eq!(by_all(two()), Ok(()));
    // A fact of the first GPU stands in front of them.
    let both = || {
        vec![
            event(0, facts()[..2].to_vec()),
            event(1, facts()[2..].to_vec()),
        ]
    };
    assert_eq!(by_the_first(both()), refused(None));
    assert_eq!(by_all(both()), Ok(()));
}

#[test]
fn a_missing_fact_is_refused_with_the_number_that_was_asked() {
    for gone in 0..4 {
        let mut few = facts();
        few.remove(gone);
        let two = vec![event(0, vec![]), event(1, few)];
        assert_eq!(by_all(two), refused(Some(3)), "without fact {gone}");
    }
}

#[test]
fn facts_behind_an_event_on_the_same_gpu_do_not_count() {
    // The event before may have made them true.
    let same = vec![event(1, vec![]), event(1, facts())];
    assert_eq!(by_all(same), refused(None));
    let third = vec![event(0, vec![]), event(1, vec![]), event(1, facts())];
    assert_eq!(by_all(third), refused(None));
}
