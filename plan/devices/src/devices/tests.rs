//! Tests of the device placement check: every refusal asserted whole.
use super::*;
use coral_plan_ir::ids::*;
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

/// A term that loads one word of buffer `b`.
fn word_term(b: u64) -> AffineData {
    AffineData {
        linear: lin(0, vec![]),
        words: vec![(
            1,
            WordData {
                buffer: BufferIx(b),
                index: lin(0, vec![]),
                kind: WordKindData::I32,
            },
        )],
    }
}

/// Eight floats of buffer `b`, whose offset loads a word of buffer `table` when there is one.
fn view(b: u64, table: Option<u64>) -> ViewData {
    let words = || {
        table
            .iter()
            .map(|t| {
                (
                    4,
                    WordData {
                        buffer: BufferIx(*t),
                        index: lin(0, vec![(1, VarData::Dim(0))]),
                        kind: WordKindData::I32,
                    },
                )
            })
            .collect()
    };
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: AffineData {
            linear: lin(0, vec![]),
            words: words(),
        },
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(8, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn launch(rank: u64, device: u64) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    }
}

fn gpu(ordinal: u64) -> DeviceData {
    DeviceData {
        node: 0,
        kind: DeviceKindData::Device {
            backend: "hip:gfx90a".to_string(),
        },
        ordinal,
    }
}

fn unit() -> UnitData {
    UnitData {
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
    }
}

/// Every buffer view `v` names: its cells, its write units, and the tables their offsets and its
/// guards load.
fn view_buffers(v: &ViewData, out: &mut Vec<u64>) {
    for c in v.cells.iter().chain(v.write_units.iter()) {
        out.push(c.buffer.0);
        out.extend(c.offset.words.iter().map(|(_, w)| w.buffer.0));
    }
    for g in &v.guards {
        out.extend(g.words.iter().map(|(_, w)| w.buffer.0));
    }
}

/// The launch arguments a builder emits: each launch gets a pointer to every buffer of its event on
/// its device or its peer (buffer `b` is on device `b / 2`), and the launches of a collective share
/// communicator 0. The placement check runs first, so a view off its launches' devices is still
/// refused by it.
fn with_slots(mut k: ContractData) -> ContractData {
    for e in k.events.iter_mut() {
        let mut bs = Vec::new();
        for v in e.reads.iter().chain(e.writes.iter()) {
            view_buffers(v, &mut bs);
        }
        bs.sort_unstable();
        bs.dedup();
        let spans = e.launches.iter().any(|l| l.device != e.launches[0].device);
        for l in e.launches.iter_mut() {
            let (dev, peer) = (l.device, l.peer);
            l.args = bs
                .iter()
                .filter(|b| **b / 2 == dev || Some(**b / 2) == peer)
                .map(|b| ArgData::Ptr {
                    buffer: BufferIx(*b),
                    offset: aff(0),
                })
                .collect();
            if spans {
                l.comm = Some(0);
            }
        }
    }
    k
}

/// One plan of one unit running contract `k` (with the launch arguments a builder emits). Buffers 0
/// and 1 are on device 0, buffers 2 and 3 on device 1.
fn deployment(k: ContractData) -> DeploymentData {
    let k = with_slots(k);
    let alloc = |device| AllocData {
        device,
        tiles: vec![lin(32, vec![]), lin(32, vec![])],
    };
    let p = PlanData {
        units: vec![unit()],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        captured: None,
        hints: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![alloc(0), alloc(1)],
            buffers: (0..4)
                .map(|b| BufferData {
                    alloc: b / 2,
                    first: b % 2,
                    count: 1,
                })
                .collect(),
        },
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
            gpu(0),
            gpu(1),
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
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
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![k],
        plans: vec![p],
    }
}

fn contract(
    launches: Vec<LaunchData>,
    reads: Vec<ViewData>,
    writes: Vec<ViewData>,
    inputs: Vec<PortData>,
) -> ContractData {
    ContractData {
        events: vec![EventData {
            launches,
            preds: vec![],
            reads,
            writes,
            int_pre: vec![],
            int_post: vec![],
        }],
        items: aff(1),
        inputs,
        body: vec![],
        outputs: vec![],
    }
}

fn launches(devices: &[u64]) -> Vec<LaunchData> {
    devices
        .iter()
        .enumerate()
        .map(|(i, d)| launch(i as u64, *d))
        .collect()
}

/// `None` if the deployment passes; otherwise the whole refusal.
fn verdict(d: &DeploymentData) -> Option<Refusal> {
    check_devices(d, &mut 0).err()
}

/// One event with a launch on each of `devices`, reading `read` and writing `write`.
fn run(devices: &[u64], read: ViewData, write: ViewData) -> Option<Refusal> {
    verdict(&deployment(contract(
        launches(devices),
        vec![read],
        vec![write],
        vec![],
    )))
}

/// One event on device 0 reading `read`, with one input port on `port` and zero guards `zero`.
fn run_port(port: ViewData, zero: Vec<AffineData>, read: ViewData) -> Option<Refusal> {
    let p = PortData {
        view: port,
        members: aff(1),
        zero,
        mirror: None,
        pin: None,
    };
    verdict(&deployment(contract(
        vec![launch(0, 0)],
        vec![read],
        vec![],
        vec![p],
    )))
}

/// The refusal of plan 0, unit 0, for `cause` at `buffer`, with the event in `values` when the
/// clause is an event's.
fn refused(cause: &'static str, buffer: Option<u64>, event: Option<i64>) -> Option<Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(0)),
        buffer: buffer.map(BufferIx),
        ..Site::none()
    };
    Some(Refusal::Failed {
        rule: Rule::Devices,
        cause,
        site,
        values: event.into_iter().collect(),
    })
}

/// A fact `0 <= word of buffer b` (an `AllHold` with no guards).
fn fact_on(b: u64) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: word_term(b),
    }
}

#[test]
fn a_contract_cites_only_what_its_events_read() {
    // The port names the buffer the event reads: accepted.
    assert_eq!(run_port(view(0, None), vec![], view(0, None)), None);
    // Negative control: the port names buffer 1 (right device) that no event reads.
    assert_eq!(
        run_port(view(1, None), vec![], view(0, None)),
        refused(cites_unread(), Some(1), None)
    );
    // The port's index word is in buffer 1, which no event reads.
    assert_eq!(
        run_port(view(0, Some(1)), vec![], view(0, None)),
        refused(cites_unread(), Some(1), None)
    );
    // A zero guard loads a word of buffer 1, which no event reads; of buffer 0, which the event
    // reads.
    assert_eq!(
        run_port(view(0, None), vec![word_term(1)], view(0, None)),
        refused(cites_unread(), Some(1), None)
    );
    assert_eq!(
        run_port(view(0, None), vec![word_term(0)], view(0, None)),
        None
    );
}

/// A fact about words of all the buffers `bs`, as `list[0] - table[0] - .. >= 0` is.
fn fact_of(bs: &[u64]) -> AssertData {
    let words = bs.iter().flat_map(|b| word_term(*b).words).collect();
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words,
        },
    }
}

/// **A port may find its cells by a table that the unit does not read, if a fact that the unit asks
/// for ties the table to what it does read.** Here the table is buffer 1, and the unit's launch is
/// given buffer 0 alone, a list that an earlier launch made from the table.
#[test]
fn a_table_is_cited_by_the_fact_that_ties_it_to_what_is_read() {
    let with = |port: ViewData, pre: Vec<AssertData>, post: Vec<AssertData>| {
        let p = PortData {
            view: port,
            members: aff(1),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        let mut k = contract(vec![launch(0, 0)], vec![view(0, None)], vec![], vec![p]);
        k.events[0].int_pre = pre;
        k.events[0].int_post = post;
        verdict(&deployment(k))
    };
    let by_table = || view(0, Some(1));
    let unread = refused(cites_unread(), Some(1), None);
    assert_eq!(
        with(by_table(), vec![fact_on(0), fact_of(&[0, 1])], vec![]),
        None
    );
    // By a guard of the fact, and by the other side of one that sets two lists apart.
    let AssertData::AllHold { conclusion, .. } = fact_of(&[0, 1]) else {
        unreachable!()
    };
    let guarded = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![conclusion.clone()],
        conclusion: aff(0),
    };
    assert_eq!(with(by_table(), vec![guarded], vec![]), None);
    let side = |value| FamilyData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        value,
    };
    let apart = AssertData::Apart {
        left: side(word_term(1)),
        right: side(word_term(0)),
    };
    assert_eq!(with(by_table(), vec![apart], vec![]), None);
    // That the table's words are in range ties it to nothing, beside a fact about the list alone
    // too.
    assert_eq!(with(by_table(), vec![fact_on(1)], vec![]), unread);
    assert_eq!(
        with(by_table(), vec![fact_on(1), fact_on(0)], vec![]),
        unread
    );
    // What the unit leaves behind says nothing of what it found.
    assert_eq!(with(by_table(), vec![], vec![fact_of(&[0, 1])]), unread);
    // The port's values lie in buffer 1: these the unit's own launch must read, and no fact stands
    // in for that.
    assert_eq!(with(view(1, None), vec![fact_of(&[0, 1])], vec![]), unread);
    // The list was made on the other card, from the table there.
    assert_eq!(with(by_table(), vec![fact_of(&[0, 3])], vec![]), unread);
    assert_eq!(
        with(view(0, Some(3)), vec![fact_of(&[0, 3])], vec![]),
        refused(fact_off_device(), Some(3), Some(0))
    );
}

#[test]
fn counts_lengths_and_outputs_are_cited() {
    let base = || {
        contract(
            vec![launch(0, 0)],
            vec![view(0, None)],
            vec![view(1, None)],
            vec![],
        )
    };
    assert_eq!(verdict(&deployment(base())), None);
    // The item count loads a word of buffer 2... on device 1, which no event reads.
    let mut k = base();
    k.items = word_term(2);
    assert_eq!(
        verdict(&deployment(k)),
        refused(cites_unread(), Some(2), None)
    );
    // A body length loads an unread buffer.
    let mut k = base();
    k.body = vec![BodyNodeData {
        op: 0,
        args: vec![],
        len: word_term(3),
    }];
    assert_eq!(
        verdict(&deployment(k)),
        refused(cites_unread(), Some(3), None)
    );
    // The term of an operand that reads the item before it, or the count or the last item of one
    // that reads several, loads an unread buffer.
    let carry = OperandData::Carry {
        init: 0,
        body: 0,
        cont: word_term(2),
    };
    let extended = |count, last| OperandData::Extended {
        init: 0,
        body: 0,
        count,
        own: OwnItemsData { last, every: 1 },
    };
    let counts = extended(word_term(2), aff(1));
    let ends = extended(aff(1), word_term(2));
    for of in [carry, counts, ends] {
        let mut k = base();
        k.body = vec![BodyNodeData {
            op: 0,
            args: vec![of],
            len: aff(1),
        }];
        assert_eq!(
            verdict(&deployment(k)),
            refused(cites_unread(), Some(2), None)
        );
    }
    // An output's live guard loads an unread buffer.
    let mut k = base();
    k.outputs = vec![OutputData {
        view: view(1, None),
        source: OperandData::Body(0),
        live: vec![word_term(2)],
        pin: None,
    }];
    assert_eq!(
        verdict(&deployment(k)),
        refused(cites_unread(), Some(2), None)
    );
    // An output stores to buffer 0, which the event reads but no event writes.
    let mut k = base();
    k.outputs = vec![OutputData {
        view: view(0, None),
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    }];
    assert_eq!(
        verdict(&deployment(k)),
        refused(stores_unwritten(), Some(0), None)
    );
    // The same output on buffer 1, which the event writes: accepted.
    let mut k = base();
    k.outputs = vec![OutputData {
        view: view(1, None),
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    }];
    assert_eq!(verdict(&deployment(k)), None);
}

#[test]
fn facts_of_one_launch_stay_on_its_device() {
    let with_fact = |devices: &[u64], b: u64| {
        let mut k = contract(launches(devices), vec![view(0, None)], vec![], vec![]);
        k.events[0].int_pre = vec![fact_on(b)];
        verdict(&deployment(k))
    };
    // A fact on the launch's own device: accepted. On the other device: refused for that reason.
    assert_eq!(with_fact(&[0], 1), None);
    assert_eq!(
        with_fact(&[0], 2),
        refused(fact_off_device(), Some(2), Some(0))
    );
    // So is an `int_post` fact.
    let mut k = contract(launches(&[0]), vec![view(0, None)], vec![], vec![]);
    k.events[0].int_post = vec![fact_on(3)];
    assert_eq!(
        verdict(&deployment(k)),
        refused(fact_off_device(), Some(3), Some(0))
    );
    // A joint event of two launches, reading and writing on each device, may state facts about
    // either device.
    let mut k = contract(
        launches(&[0, 1]),
        vec![view(0, None), view(2, None)],
        vec![view(1, None), view(3, None)],
        vec![],
    );
    k.events[0].int_pre = vec![fact_on(2)];
    assert_eq!(verdict(&deployment(k)), None);
}

#[test]
fn events_on_their_own_device() {
    assert_eq!(run(&[0], view(0, None), view(1, None)), None);
    assert_eq!(run(&[1], view(2, Some(3)), view(3, None)), None);
    // A collective names a launch on each device and reads and writes on each.
    let k = contract(
        launches(&[0, 1]),
        vec![view(0, None), view(2, None)],
        vec![view(1, None), view(3, None)],
        vec![],
    );
    assert_eq!(verdict(&deployment(k)), None);
}

#[test]
fn events_that_reach_across() {
    // Rank 1 reads rank 0's data, then only its indices; a write to the other device; a buffer that
    // does not exist.
    assert_eq!(
        run(&[1], view(0, None), view(2, None)),
        refused(view_off_device(), Some(0), Some(0))
    );
    assert_eq!(
        run(&[1], view(2, Some(0)), view(3, None)),
        refused(view_off_device(), Some(0), Some(0))
    );
    assert_eq!(
        run(&[0], view(0, None), view(2, None)),
        refused(view_off_device(), Some(2), Some(0))
    );
    assert_eq!(
        run(&[0], view(0, None), view(9, None)),
        refused(not_in_frame(), Some(9), Some(0))
    );
}

#[test]
fn a_copy_touches_its_peer_and_nothing_else() {
    let copy = |body: usize, extra: bool| {
        let mut up = launch(0, 0);
        up.peer = Some(1);
        let mut ls = vec![up];
        if extra {
            ls.push(launch(1, 0));
        }
        let mut k = contract(ls, vec![view(0, None)], vec![view(2, None)], vec![]);
        k.body = (0..body)
            .map(|_| BodyNodeData {
                op: 0,
                args: vec![],
                len: aff(1),
            })
            .collect();
        verdict(&deployment(k))
    };
    // A copy from device 0 to device 1: its one launch touches its peer's buffer 2.
    assert_eq!(copy(0, false), None);
    // A contract with a body may not name a peer.
    assert_eq!(copy(1, false), refused(peer_in_kernel(), None, Some(0)));
    // The peer counts only for an event of one launch.
    assert_eq!(copy(0, true), refused(view_off_device(), Some(2), Some(0)));
}

#[test]
fn every_allocation_is_on_a_listed_device() {
    let mut d = deployment(contract(
        launches(&[0]),
        vec![view(0, None)],
        vec![],
        vec![],
    ));
    d.plans[0].frame.allocs[1].device = 5;
    let site = Site {
        plan: Some(0),
        ..Site::none()
    };
    assert_eq!(
        check_devices(&d, &mut 0),
        Err(Refusal::Failed {
            rule: Rule::Devices,
            cause: unlisted_alloc_device(),
            site,
            values: vec![1, 5]
        })
    );
}

#[test]
fn steps_grow_linearly_with_units() {
    // Twice the units, twice the steps (within one unit's worth).
    let steps_for = |n: usize| {
        let mut d = deployment(contract(
            vec![launch(0, 0)],
            vec![view(0, Some(1))],
            vec![view(1, None)],
            vec![],
        ));
        d.plans[0].units = (0..n).map(|_| unit()).collect();
        let mut steps = 0u64;
        assert!(check_devices(&d, &mut steps).is_ok());
        steps
    };
    let (a, b) = (steps_for(100), steps_for(200));
    assert!(
        b <= 2 * a + a / 100 + 8 && b >= 2 * a - a / 100 - 8,
        "steps {a} for 100 units, {b} for 200"
    );
}
