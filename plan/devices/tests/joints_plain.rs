//! Rule::Contract, what the contract of a collective states (`check_joints_plain`): each refusal,
//! by the fact or the view it names, and beside it the same event that passes. At the end, how
//! often a collective is called (`check_comms_whole`).
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_devices::comms_whole::*;
use coral_plan_devices::joints_plain::*;
use coral_spec::model::value::WordKindData;

/// The most rows of a call.
const ROWS: i64 = 16;
/// The buffers: each GPU's own part, and a table of picks that only names read.
const PARTS: [u64; 2] = [0, 1];
const PICKS: u64 = 2;
/// Another buffer of the table's allocation, and a table in an allocation of its own.
const SHARED: u64 = 3;
const OTHER: u64 = 4;
/// The allocation of each buffer.
const ALLOCS: [u64; 5] = [0, 1, 2, 2, 3];
/// A parameter that the event reads nowhere.
const SPARE: u64 = 1;

fn linear(constant: i64, rows: i64) -> LinearData {
    let terms = if rows == 0 {
        vec![]
    } else {
        vec![(rows, VarData::Param(ParamIx(0)))]
    };
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// The spare parameter, as a term and as a stride.
fn spare() -> [LinearData; 2] {
    let term = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(SPARE)))],
        stride_terms: vec![],
    };
    [
        term,
        LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![(0, SPARE)],
        },
    ]
}

fn aff(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// `constant + rows * Param(0)`.
fn plain(constant: i64, rows: i64) -> AffineData {
    AffineData {
        linear: linear(constant, rows),
        words: vec![],
    }
}

/// The first word of buffer `b`.
fn word(b: u64) -> AffineData {
    let w = WordData {
        buffer: BufferIx(b),
        index: linear(0, 0),
        kind: WordKindData::U32,
    };
    AffineData {
        linear: linear(0, 0),
        words: vec![(1, w)],
    }
}

/// `conclusion >= 0`.
fn fact(conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    }
}

/// One cell of buffer `b` at `offset`.
fn view(b: u64, offset: AffineData) -> ViewData {
    let cells = vec![CellData {
        buffer: BufferIx(b),
        offset,
        width: 2,
    }];
    let write_units = cells.clone();
    ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells,
        write_units,
        codec: 0,
        lane: linear(0, 0),
    }
}

/// GPU `g`'s call: it is handed its own part.
fn launch(g: u64) -> LaunchData {
    let args = vec![
        ArgData::Ptr {
            buffer: BufferIx(PARTS[g as usize]),
            offset: plain(0, 0),
        },
        ArgData::Scalar {
            value: plain(0, 1),
            width: 8,
        },
        ArgData::Null,
    ];
    LaunchData {
        kernel: 0,
        rank: g,
        device: g,
        digest: vec![0; 32],
        grid: vec![],
        block: vec![],
        peer: None,
        args,
        comm: Some(0),
    }
}

/// The all-reduce of both parts. Its facts: `0 <= rows`, `rows <= 16`, and, for names only, that
/// the first pick is a number.
fn all_reduce() -> EventData {
    let views: Vec<ViewData> = PARTS.iter().map(|b| view(*b, plain(0, 2))).collect();
    EventData {
        launches: vec![launch(0), launch(1)],
        preds: vec![],
        reads: views.clone(),
        writes: views,
        int_pre: vec![fact(plain(0, 1)), fact(plain(ROWS, -1)), fact(word(PICKS))],
        int_post: vec![],
    }
}

/// A deployment whose plans, one for each entry of `most`, run contract 1 as unit 1, with at most
/// so many rows. `e` is event 1 of the contract; event 0 and contract 0 are one launch each, with
/// facts and views that a collective may not have.
fn deployment(e: EventData, most: &[i64]) -> DeploymentData {
    let alone = EventData {
        launches: vec![launch(0)],
        reads: vec![view(0, word(PICKS))],
        writes: vec![view(0, word(PICKS))],
        int_pre: vec![fact(word(0)), fact(plain(-1, -1))],
        ..all_reduce()
    };
    let contract = |events: Vec<EventData>| ContractData {
        events,
        items: plain(0, 0),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let unit = |c: u64| UnitData {
        contract: ContractIx(c),
        binding: BindingData {
            body_nodes: vec![],
            item_group: plain(0, 0),
            item_index: plain(0, 0),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let plan = |most: &i64| PlanData {
        units: vec![unit(0), unit(1)],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(0, *most), (0, ROWS)],
            allocs: vec![],
            buffers: ALLOCS
                .iter()
                .map(|a| BufferData {
                    alloc: *a,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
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
        devices: vec![],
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
        contracts: vec![contract(vec![alone.clone()]), contract(vec![alone, e])],
        plans: most.iter().map(plan).collect(),
    }
}

fn verdict(e: EventData) -> Result<(), Refusal> {
    check_joints_plain(&deployment(e, &[ROWS]), &mut 0)
}

/// Plan `plan`, its unit 1, contract 1, event 1: the entry fact or the view `at`.
fn refused(plan: u64, cause: &'static str, at: i64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(plan),
        unit: Some(UnitIx(1)),
        contract: Some(ContractIx(1)),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Contract,
        cause,
        site,
        values: vec![1, at],
    })
}

#[test]
fn a_plain_collective_passes() {
    assert_eq!(verdict(all_reduce()), Ok(()));
}

#[test]
fn a_false_fact_over_parameters_is_refused() {
    let mut e = all_reduce();
    e.int_pre.push(fact(plain(-1, -1)));
    assert_eq!(
        verdict(e),
        refused(0, CAUSE_JOINT_FACT, 3),
        "-1 - rows >= 0 is false of every call, and reads no word"
    );
}

#[test]
fn the_plan_whose_range_breaks_the_fact_is_named() {
    let d = deployment(all_reduce(), &[ROWS, ROWS + 1]);
    assert_eq!(
        check_joints_plain(&d, &mut 0),
        refused(1, CAUSE_JOINT_FACT, 1),
        "rows may be 17 in plan 1"
    );
}

/// A change of the event at one place.
type Change = Box<dyn Fn(&mut EventData)>;

/// Every place where a launch or a view can read a term, one change each. The views' places are in
/// both lists of views.
fn places(a: &AffineData) -> Vec<(&'static str, Change)> {
    let launch = |f: fn(&mut LaunchData, AffineData)| {
        let a = a.clone();
        Box::new(move |e: &mut EventData| f(&mut e.launches[1], a.clone())) as Change
    };
    let view = |write: bool, f: fn(&mut ViewData, AffineData)| {
        let a = a.clone();
        Box::new(move |e: &mut EventData| {
            f(
                if write {
                    &mut e.writes[1]
                } else {
                    &mut e.reads[1]
                },
                a.clone(),
            )
        }) as Change
    };
    let ptr = |l: &mut LaunchData, a: AffineData| {
        l.args.push(ArgData::Ptr {
            buffer: BufferIx(PARTS[1]),
            offset: a,
        })
    };
    let mut all = vec![
        ("the offset of a pointer", launch(ptr)),
        (
            "a scalar",
            launch(|l, a| l.args.push(ArgData::Scalar { value: a, width: 4 })),
        ),
        ("the grid", launch(|l, a| l.grid.push(a))),
        ("the block", launch(|l, a| l.block.push(a))),
    ];
    for write in [false, true] {
        all.push(("a guard", view(write, |v, a| v.guards.push(a))));
        all.push((
            "the offset of a cell",
            view(write, |v, a| v.cells[0].offset = a),
        ));
        all.push((
            "the offset of a write unit",
            view(write, |v, a| v.write_units[0].offset = a),
        ));
    }
    all
}

/// Every place where a view names a buffer and a launch gets one, one change each.
fn uses(b: u64) -> Vec<(&'static str, Change)> {
    let mut all = places(&word(b));
    all.push((
        "a pointer",
        Box::new(move |e| {
            e.launches[1].args.push(ArgData::Ptr {
                buffer: BufferIx(b),
                offset: plain(0, 0),
            })
        }),
    ));
    all.push((
        "a cell of a read",
        Box::new(move |e| e.reads[1].cells[0].buffer = BufferIx(b)),
    ));
    all.push((
        "a write unit of a read",
        Box::new(move |e| e.reads[1].write_units[0].buffer = BufferIx(b)),
    ));
    all.push((
        "a cell of a write",
        Box::new(move |e| e.writes[1].cells[0].buffer = BufferIx(b)),
    ));
    all.push((
        "a write unit of a write",
        Box::new(move |e| e.writes[1].write_units[0].buffer = BufferIx(b)),
    ));
    all
}

/// The all-reduce with fact 2 replaced, and one change.
fn changed(f: AssertData, change: &Change) -> EventData {
    let mut e = all_reduce();
    e.int_pre[2] = f;
    change(&mut e);
    e
}

/// A call that uses the table which a memory fact reads, at each place alone; and one that uses
/// another buffer of the table's allocation, whose bytes may be the same.
#[test]
fn a_fact_about_an_allocation_that_the_event_uses_is_refused() {
    for b in [PICKS, SHARED] {
        for (place, change) in uses(b) {
            assert_eq!(
                verdict(changed(fact(word(PICKS)), &change)),
                refused(0, CAUSE_JOINT_FACT, 2),
                "buffer {b}: {place}"
            );
        }
    }
    // A pointer or a scalar of another allocation is no use of the table: only a view that a word
    // decides is refused then.
    for (place, change) in uses(OTHER) {
        let got = verdict(changed(fact(word(PICKS)), &change));
        assert_ne!(got, refused(0, CAUSE_JOINT_FACT, 2), "{place}");
    }
}

/// A fact that reads a word of no use to the call may still bound a parameter: refused when the
/// call reads that parameter, at each place alone.
#[test]
fn a_fact_that_bounds_a_parameter_of_the_call_is_refused() {
    for p in spare() {
        // `ROWS - p >= 0` where the first pick is not negative.
        let bound = AssertData::AllHold {
            rank: 0,
            bounds: vec![],
            guards: vec![word(PICKS)],
            conclusion: aff(p.clone()),
        };
        assert_eq!(
            verdict(changed(
                bound.clone(),
                &(Box::new(|_: &mut EventData| {}) as Change)
            )),
            Ok(()),
            "the call does not read it"
        );
        let mut all = places(&aff(p.clone()));
        for write in [false, true] {
            let (b, l) = (p.clone(), p.clone());
            let of = move |e: &mut EventData, f: &dyn Fn(&mut ViewData)| {
                f(if write {
                    &mut e.writes[1]
                } else {
                    &mut e.reads[1]
                })
            };
            all.push((
                "a bound",
                Box::new(move |e| of(e, &|v| v.bounds.push(b.clone()))),
            ));
            all.push((
                "the lane",
                Box::new(move |e| of(e, &|v| v.lane = l.clone())),
            ));
        }
        for (place, change) in all {
            assert_eq!(
                verdict(changed(bound.clone(), &change)),
                refused(0, CAUSE_JOINT_FACT, 2),
                "{place}"
            );
        }
    }
}

/// The parameter counts wherever the fact reads it: here the call's own rows.
#[test]
fn a_parameter_counts_at_each_place_of_a_fact() {
    let all_hold = |bounds, guards, conclusion| AssertData::AllHold {
        rank: 1,
        bounds,
        guards,
        conclusion,
    };
    let indexed = |index: LinearData| {
        let mut a = word(PICKS);
        a.words[0].1.index = index;
        a
    };
    // A word times 0, and a guard that always holds, beside `16 - rows >= 0`.
    let mut times_0 = plain(ROWS, -1);
    times_0.words = vec![(0, word(PICKS).words[0].1.clone())];
    let none = || Box::new(|_: &mut EventData| {}) as Change;
    for f in [
        all_hold(vec![linear(0, 1)], vec![], word(PICKS)),
        all_hold(vec![], vec![word(PICKS)], plain(ROWS, -1)),
        all_hold(vec![], vec![plain(ROWS, -1)], word(PICKS)),
        all_hold(vec![], vec![], times_0),
        all_hold(vec![], vec![], indexed(linear(0, 1))),
        AssertData::Distinct {
            rank: 1,
            bounds: vec![linear(0, 1)],
            guards: vec![],
            value: word(PICKS),
        },
    ] {
        assert_eq!(
            verdict(changed(f, &none())),
            refused(0, CAUSE_JOINT_FACT, 2)
        );
    }
}

/// Each kind of fact, with the table at one place of it: `OTHER` is of no use to the call, a part
/// is.
#[test]
fn each_kind_of_fact_is_looked_through() {
    let zero = || plain(0, 0);
    let family = |guard: AffineData, value: AffineData| FamilyData {
        rank: 0,
        bounds: vec![],
        guards: vec![guard],
        value,
    };
    let kinds: [fn(AffineData, AffineData) -> AssertData; 2] = [
        |g, v| AssertData::AllHold {
            rank: 0,
            bounds: vec![],
            guards: vec![g],
            conclusion: v,
        },
        |g, v| AssertData::Distinct {
            rank: 0,
            bounds: vec![],
            guards: vec![g],
            value: v,
        },
    ];
    let mut at: Vec<Box<dyn Fn(u64) -> AssertData>> = vec![];
    for k in kinds {
        at.push(Box::new(move |b| k(word(b), zero())));
        at.push(Box::new(move |b| k(zero(), word(b))));
    }
    at.push(Box::new(move |b| AssertData::Apart {
        left: family(word(b), zero()),
        right: family(zero(), zero()),
    }));
    at.push(Box::new(move |b| AssertData::Apart {
        left: family(zero(), word(b)),
        right: family(zero(), zero()),
    }));
    at.push(Box::new(move |b| AssertData::Apart {
        left: family(zero(), zero()),
        right: family(word(b), zero()),
    }));
    at.push(Box::new(move |b| AssertData::Apart {
        left: family(zero(), zero()),
        right: family(zero(), word(b)),
    }));
    let with = |f: AssertData| {
        let mut e = all_reduce();
        e.int_pre[2] = f;
        verdict(e)
    };
    for (i, f) in at.iter().enumerate() {
        assert_eq!(with(f(OTHER)), Ok(()), "kind {i}");
        assert_eq!(
            with(f(PARTS[1])),
            refused(0, CAUSE_JOINT_FACT, 2),
            "kind {i}"
        );
        // A buffer that the frame does not have.
        assert_eq!(with(f(9)), refused(0, CAUSE_JOINT_FACT, 2), "kind {i}");
    }
    // A fact that reads no word is not for names only.
    let wordless = AssertData::Distinct {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        value: zero(),
    };
    assert_eq!(with(wordless), refused(0, CAUSE_JOINT_FACT, 2));
}

#[test]
fn a_fact_about_a_stored_value_is_refused() {
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    let target = TargetData {
        node,
        group: plain(0, 0),
        index: plain(0, 0),
        element: plain(0, 0),
        pin: None,
    };
    let mut e = all_reduce();
    e.int_pre[2] = AssertData::Stores {
        view: view(PICKS, plain(0, 0)),
        target,
    };
    assert_eq!(verdict(e), refused(0, CAUSE_JOINT_FACT, 2));
}

/// A word that decides where a view lies, at each place of a read and of a write alone.
#[test]
fn a_view_that_reads_a_word_is_refused() {
    let places: [fn(&mut ViewData); 3] = [
        |v| v.guards.push(word(OTHER)),
        |v| v.cells[0].offset = word(OTHER),
        |v| v.write_units[0].offset = word(OTHER),
    ];
    for (i, place) in places.iter().enumerate() {
        let mut e = all_reduce();
        place(&mut e.reads[1]);
        assert_eq!(verdict(e), refused(0, CAUSE_JOINT_READ, 1), "place {i}");
        let mut e = all_reduce();
        place(&mut e.writes[1]);
        assert_eq!(verdict(e), refused(0, CAUSE_JOINT_WRITE, 1), "place {i}");
    }
}

#[test]
fn a_fact_at_the_end_is_refused() {
    let mut e = all_reduce();
    e.int_post.push(fact(plain(0, 0)));
    assert_eq!(verdict(e), refused(0, CAUSE_JOINT_POST, 0));
}

// How often a collective is called: each event on a communicator has one launch on each device that
// the communicator's first event runs on.
/// An event with a launch for each pair of a device and a communicator.
fn event(on: &[(u64, Option<u64>)]) -> EventData {
    let launch = |(rank, &(device, comm)): (usize, &(u64, Option<u64>))| LaunchData {
        rank: rank as u64,
        device,
        comm,
        ..launch(0)
    };
    EventData {
        launches: on.iter().enumerate().map(launch).collect(),
        ..all_reduce()
    }
}

/// A collective on communicator `comm`, with one launch on each of these devices.
fn joint(comm: u64, devices: &[u64]) -> EventData {
    event(&devices.iter().map(|d| (*d, Some(comm))).collect::<Vec<_>>())
}

/// The check of these contracts, each a list of events. No plan runs them: the check reads the
/// contracts alone.
fn calls(contracts: Vec<Vec<EventData>>) -> Result<(), Refusal> {
    let mut d = deployment(all_reduce(), &[]);
    let like = d.contracts[0].clone();
    d.contracts = contracts
        .into_iter()
        .map(|events| ContractData {
            events,
            ..like.clone()
        })
        .collect();
    check_comms_whole(&d, &mut 0)
}

fn call_refused(contract: u64, cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        contract: Some(ContractIx(contract)),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Contract,
        cause,
        site,
        values,
    })
}

#[test]
fn collectives_on_the_same_devices_pass_in_any_order_of_their_launches() {
    assert_eq!(
        calls(vec![
            vec![joint(0, &[1, 2])],
            vec![event(&[(1, None)]), joint(0, &[2, 1])]
        ]),
        Ok(())
    );
}

#[test]
fn two_launches_of_a_collective_on_one_device_are_refused() {
    let twice = vec![vec![event(&[(1, None)]), joint(0, &[1, 2, 1])]];
    assert_eq!(
        calls(twice),
        call_refused(0, CAUSE_COMM_TWICE, vec![1, 2]),
        "event 1, launch 2: device 1 has launch 0 already"
    );
}

#[test]
fn two_launches_on_one_device_pass_without_a_communicator_and_not_when_one_of_them_names_one() {
    assert_eq!(calls(vec![vec![event(&[(1, None), (1, None)])]]), Ok(()));
    assert_eq!(
        calls(vec![vec![event(&[(1, None), (1, Some(0))])]]),
        call_refused(0, CAUSE_COMM_TWICE, vec![0, 1]),
        "the later one names it"
    );
    assert_eq!(
        calls(vec![vec![event(&[(1, Some(0)), (1, None)])]]),
        call_refused(0, CAUSE_COMM_TWICE, vec![0, 1]),
        "the earlier one names it"
    );
}

#[test]
fn a_collective_that_leaves_a_device_out_or_takes_one_more_is_refused() {
    let first = || vec![joint(0, &[1, 2, 3])];
    let why = call_refused(1, CAUSE_COMM_OTHERS, vec![1, 0, 0]);
    assert_eq!(
        calls(vec![first(), vec![joint(0, &[1, 2, 3]), joint(0, &[1, 2])]]),
        why,
        "device 3 is left out"
    );
    assert_eq!(
        calls(vec![
            first(),
            vec![joint(0, &[1, 2, 3]), joint(0, &[1, 2, 3, 4])]
        ]),
        why,
        "device 4 is one more"
    );
    assert_eq!(
        calls(vec![
            first(),
            vec![joint(0, &[1, 2, 3]), joint(0, &[1, 2, 4])]
        ]),
        why,
        "device 4 stands for device 3"
    );
}

#[test]
fn two_communicators_may_have_devices_of_their_own() {
    let both = |last: EventData| {
        vec![
            vec![joint(0, &[1, 2, 3])],
            vec![joint(1, &[1, 2])],
            vec![joint(0, &[3, 2, 1]), last],
        ]
    };
    assert_eq!(calls(both(joint(1, &[2, 1]))), Ok(()));
    assert_eq!(
        calls(both(joint(1, &[2, 3]))),
        call_refused(2, CAUSE_COMM_OTHERS, vec![1, 1, 0]),
        "compared with communicator 1's first event"
    );
}
