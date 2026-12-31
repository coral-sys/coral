//! **A decision that several devices make is compared, or the plan is refused by name**
//! (`check_plan_compared`). One plan passes: unit 0 decides on four devices, each of which stores
//! its list; unit 1 has the four lists as inputs, copies them side by side to device 0 and ends
//! with a count. Each fault is that plan with one thing changed.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::count_reaches_host::*;
use coral_plan_dataflow::lists_compared::*;
use coral_spec::model::value::WordKindData;

const CARDS: u64 = 4;
const ROWS: i64 = 3;
const TOP_K: i64 = 6;
/// The bytes of a list.
const LIST: i64 = 4 * ROWS * TOP_K;
/// Buffer 4 has the four lists side by side, buffer 5 the step's words and the count behind them,
/// buffer 6 is another such block of device 0, and buffer 7 the host's.
const TOGETHER: u64 = CARDS;
const COUNT: u64 = CARDS + 1;
const OTHER: u64 = CARDS + 2;
const HOME: u64 = CARDS + 3;
/// The 32-bit words of the block that goes home, and the count's place in it.
const WORDS: i64 = 9;
const AT: i64 = 8;
/// Whether all bytes are numbers in each format: whole numbers, floats and another format of whole
/// numbers.
const FORMATS: [bool; 3] = [true, false, true];
/// The host among the devices.
const HOST: u64 = CARDS;

/// The libraries' word: no operator here has one answer.
fn library() -> LibrarySaid {
    LibrarySaid {
        whole: FORMATS.to_vec(),
        sure: vec![false; 2],
    }
}

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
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

/// One allocation a buffer: a list on each device, and on device 0 what the comparison needs.
fn frame() -> FrameData {
    let alloc = |device, bytes| AllocData {
        device,
        tiles: vec![lin(bytes, vec![])],
    };
    let mut allocs: Vec<_> = (0..CARDS).map(|q| alloc(q, LIST)).collect();
    let block = 4 * WORDS;
    allocs.extend([
        alloc(0, CARDS as i64 * LIST),
        alloc(0, block),
        alloc(0, block),
        alloc(HOST, block),
    ]);
    let buffers = (0..allocs.len() as u64)
        .map(|a| BufferData {
            alloc: a,
            first: 0,
            count: 1,
        })
        .collect();
    FrameData {
        params: vec![],
        allocs,
        buffers,
    }
}

/// `rows` rows of six numbers of buffer `b` from number `from` on: item, member, element.
fn list(b: u64, from: i64, rows: i64) -> ViewData {
    let at = lin(
        4 * from,
        vec![(4 * TOP_K, VarData::Dim(0)), (4, VarData::Dim(2))],
    );
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: AffineData {
            linear: at.clone(),
            words: vec![],
        },
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![lin(rows, vec![]), lin(1, vec![]), lin(TOP_K, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The view as a reader names it: without the bytes that a writer owns.
fn read(v: ViewData) -> ViewData {
    ViewData {
        write_units: vec![],
        ..v
    }
}

/// Card `q`'s list, and its place among the four.
fn own(q: u64) -> ViewData {
    list(q, 0, ROWS)
}

fn gathered(q: u64) -> ViewData {
    list(TOGETHER, q as i64 * ROWS * TOP_K, ROWS)
}

fn target(node: u64) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(node),
            sub: 0,
        },
        group: aff(0),
        index: AffineData {
            linear: lin(0, vec![(1, VarData::Dim(0))]),
            words: vec![],
        },
        element: AffineData {
            linear: lin(0, vec![(1, VarData::Dim(2))]),
            words: vec![],
        },
        pin: None,
    }
}

fn number_at(b: u64, index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index,
        kind: WordKindData::I32,
    }
}

/// The number of `gathered(q)` at a place.
fn number(q: u64) -> WordData {
    number_at(
        TOGETHER,
        lin(
            q as i64 * ROWS * TOP_K,
            vec![(TOP_K, VarData::Dim(0)), (1, VarData::Dim(2))],
        ),
    )
}

/// Where word `count` is not above 0, `x` is at least `y` at each place of a list.
fn at_least(x: WordData, y: WordData, count: u64) -> AssertData {
    let none = AffineData {
        linear: lin(0, vec![]),
        words: vec![(-1, number_at(count, lin(AT, vec![])))],
    };
    AssertData::AllHold {
        rank: 3,
        bounds: own(0).bounds,
        guards: vec![none],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, x), (-1, y)],
        },
    }
}

/// What the count says: each card's copy is card 0's.
fn alike() -> Vec<AssertData> {
    (1..CARDS)
        .flat_map(|q| {
            [
                at_least(number(q), number(0), COUNT),
                at_least(number(0), number(q), COUNT),
            ]
        })
        .collect()
}

fn launch(device: u64) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: device,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    }
}

fn event(device: u64, writes: Vec<ViewData>, int_post: Vec<AssertData>) -> EventData {
    EventData {
        launches: vec![launch(device)],
        preds: vec![],
        reads: vec![],
        writes,
        int_pre: vec![],
        int_post,
    }
}

fn output(view: ViewData, source: OperandData) -> OutputData {
    OutputData {
        view,
        source,
        live: vec![],
        pin: None,
    }
}

/// Unit 0's contract: one decision, body value 0, stored by each device that runs it.
fn decides() -> ContractData {
    ContractData {
        events: (0..CARDS).map(|q| event(q, vec![own(q)], vec![])).collect(),
        items: aff(ROWS),
        inputs: vec![],
        body: vec![BodyNodeData {
            op: 0,
            args: vec![],
            len: aff(TOP_K),
        }],
        outputs: (0..CARDS)
            .map(|q| output(own(q), OperandData::Body(0)))
            .collect(),
    }
}

/// That each of the first `n` numbers of buffer `b` is there and at least 0, as the unit that
/// chooses leaves it.
fn there(b: u64, n: i64) -> AssertData {
    let each = number_at(b, lin(0, vec![(1, VarData::Dim(0))]));
    let conclusion = AffineData {
        linear: lin(0, vec![]),
        words: vec![(1, each)],
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(n, vec![])],
        guards: vec![],
        conclusion,
    }
}

/// Unit 1's contract: the four lists come in, are copied side by side, and are counted.
fn compares() -> ContractData {
    let port = |q| PortData {
        view: read(own(q)),
        members: aff(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let mut gather = event(0, (0..CARDS).map(gathered).collect(), vec![]);
    gather.int_pre = (0..CARDS).map(|q| there(q, ROWS * TOP_K)).collect();
    ContractData {
        events: vec![gather, event(0, vec![one(COUNT, AT)], alike())],
        items: aff(ROWS),
        inputs: (0..CARDS).map(port).collect(),
        body: vec![],
        outputs: (0..CARDS)
            .map(|q| output(gathered(q), OperandData::Input(q)))
            .collect(),
    }
}

/// Number `at` of buffer `b` alone.
fn one(b: u64, at: i64) -> ViewData {
    ViewData {
        bounds: vec![lin(1, vec![]), lin(1, vec![]), lin(1, vec![])],
        ..list(b, at, 1)
    }
}

/// The contract that brings the step's words home: a copy from device 0 to the host. Its start fact
/// says that word `at` of buffer `from` is there, and the first `how` of its two end facts say that
/// the word arrives as it is.
fn home(from: u64, at: i64, how: usize) -> ContractData {
    let word = |b| number_at(b, lin(at, vec![]));
    let flat = |words| AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words,
        },
    };
    let pair = |x, y| flat(vec![(1, word(x)), (-1, word(y))]);
    let mut k = writes(one(HOME, 0));
    k.events[0].launches[0].peer = Some(HOST);
    k.events[0].int_pre = vec![flat(vec![(1, word(from))])];
    k.events[0].int_post = [pair(HOME, from), pair(from, HOME)]
        .into_iter()
        .take(how)
        .collect();
    k
}

/// A contract that writes `v` and says nothing of it.
fn writes(v: ViewData) -> ContractData {
    ContractData {
        events: vec![event(0, vec![v], vec![])],
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(contract: u64, body: usize, inputs: usize, outputs: usize) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![
                NodeIdData {
                    base: NodeIx(7),
                    sub: 0
                };
                body
            ],
            item_group: aff(0),
            item_index: aff(0),
            inputs: (0..inputs).map(|_| target(7)).collect(),
            outputs: (0..outputs).map(|_| target(7)).collect(),
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// A plan of these contracts, a unit each, in their order; the operator decides, or `kind` says
/// what it does.
fn plan(contracts: Vec<ContractData>, kind: OpKindData) -> DeploymentData {
    let units = (0..)
        .zip(&contracts)
        .map(|(i, k)| unit(i, k.body.len(), k.inputs.len(), k.outputs.len()))
        .collect();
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
            kinds: vec![kind],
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
        contracts,
        plans: vec![PlanData {
            units,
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

/// The unit, event and buffer of each count, or the cause, unit and numbers of the refusal.
type Said = Result<Vec<(u64, u64, u64)>, (&'static str, Option<u64>, Vec<i64>)>;

/// What the check says: the unit, event and buffer of each count, or the cause, unit and numbers of
/// the refusal.
fn said(d: &DeploymentData) -> Said {
    match check_plan_compared(d, 0, &library(), &mut 0) {
        Ok(cs) => Ok(cs
            .iter()
            .map(|c| (c.unit, c.event, c.word.buffer.0))
            .collect()),
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            site,
            values,
        }) => Err((cause, site.unit.map(|u| u.0), values)),
        Err(other) => panic!("another refusal: {other:?}"),
    }
}

fn of(first: ContractData, second: ContractData) -> DeploymentData {
    plan(vec![first, second], OpKindData::Discrete)
}

/// The refusal of the honest pair with the second contract changed.
fn changed(change: fn(&mut ContractData)) -> Said {
    let mut k = compares();
    change(&mut k);
    said(&of(decides(), k))
}

#[test]
fn four_devices_that_decide_and_are_compared_pass() {
    assert_eq!(said(&of(decides(), compares())), Ok(vec![(1, 1, COUNT)]));
    // The two words of a fact in the other order say the same.
    assert_eq!(
        changed(|k| {
            for a in &mut k.events[1].int_post {
                if let AssertData::AllHold { conclusion, .. } = a {
                    conclusion.words.reverse();
                }
            }
        }),
        Ok(vec![(1, 1, COUNT)])
    );
}

/// Of a plan that makes no decision on two devices nothing is asked: one device decides, or what
/// several store is no decision.
#[test]
fn a_plan_without_such_a_decision_is_asked_nothing() {
    let mut alone = decides();
    alone.outputs.truncate(1);
    alone.events.truncate(1);
    assert_eq!(said(&plan(vec![alone], OpKindData::Discrete)), Ok(vec![]));
    assert_eq!(
        said(&plan(vec![decides()], OpKindData::Continuous)),
        Ok(vec![])
    );
}

/// **A gather that brings the first device's list in every place.** Its launches write as before
/// and its count says what it said: only whose list each copy is tells it.
#[test]
fn the_first_devices_list_four_times_is_refused_by_name() {
    let said = changed(|k| {
        k.outputs
            .iter_mut()
            .for_each(|o| o.source = OperandData::Input(0))
    });
    assert_eq!(said, Err((ANOTHERS, Some(0), vec![0])));
}

/// The same by a port of its own: the comparing unit is given card 1's list where card 2's belongs.
#[test]
fn a_neighbours_list_in_a_devices_place_is_refused_by_name() {
    let said = changed(|k| k.inputs[2].view = k.inputs[1].view.clone());
    assert_eq!(said, Err((ANOTHERS, Some(0), vec![0])));
}

/// A copy is of the list itself, and of rows that are counted: not of a port that reads 0 where its
/// own guard says so, nor of one whose members a pin counts.
#[test]
fn a_copy_of_something_else_than_the_list_is_none() {
    let nowhere = Err((NOWHERE, Some(0), vec![0]));
    assert_eq!(changed(|k| k.inputs[2].zero = vec![aff(-1)]), nowhere);
    assert_eq!(
        changed(|k| k.inputs[2].pin = Some(PinData {
            guards: vec![],
            count: lin(1, vec![])
        })),
        nowhere
    );
}

/// A format says what a cell means in lane 0 alone. So no lane is taken that is another, or that a
/// coordinate moves, whether or not all copies have it.
#[test]
fn a_list_in_another_lane_is_refused() {
    let in_lane = |lane: LinearData| {
        let put = |mut k: ContractData| {
            k.inputs.iter_mut().for_each(|p| p.view.lane = lane.clone());
            k.outputs
                .iter_mut()
                .for_each(|o| o.view.lane = lane.clone());
            k
        };
        said(&of(put(decides()), put(compares())))
    };
    assert_eq!(in_lane(lin(0, vec![])), Ok(vec![(1, 1, COUNT)]));
    assert_eq!(
        in_lane(lin(1, vec![])),
        Err((NOT_PLAIN, Some(0), vec![0, 0]))
    );
    assert_eq!(
        in_lane(lin(0, vec![(1, VarData::Dim(2))])),
        Err((NOT_PLAIN, Some(0), vec![0, 0]))
    );
}

/// A buffer that the frame does not list has no device, so nobody can say that two of them are one.
#[test]
fn an_output_in_an_unlisted_buffer_is_refused() {
    let mut k = decides();
    k.outputs[0].view.cells[0].buffer = BufferIx(99);
    assert_eq!(said(&of(k, compares())), Err((UNLISTED, Some(0), vec![0])));
    // Also where nobody decides anything.
    let mut k = compares();
    k.outputs[0].view.cells[0].buffer = BufferIx(99);
    assert_eq!(
        said(&plan(vec![k], OpKindData::Discrete)),
        Err((UNLISTED, Some(0), vec![0]))
    );
}

#[test]
fn a_decision_that_nothing_compares_is_refused() {
    let nowhere = Err((NOWHERE, Some(0), vec![0]));
    assert_eq!(said(&plan(vec![decides()], OpKindData::Discrete)), nowhere);
    // A device left out: its list is neither brought nor counted.
    assert_eq!(changed(|k| drop(k.outputs.pop())), nowhere);
    // The comparison in front of the decision: it looks at what the lists were before.
    assert_eq!(
        said(&of(compares(), decides())),
        Err((NOWHERE, Some(1), vec![0]))
    );
}

/// A copy of fewer rows than the list has is no copy of the list, nor is one that is stored for
/// some rows alone, or whose unit counts fewer items than it stores.
#[test]
fn a_copy_that_is_not_whole_is_none() {
    let nowhere = Err((NOWHERE, Some(0), vec![0]));
    assert_eq!(
        changed(|k| k.outputs[2].view.bounds[0].constant = ROWS - 1),
        nowhere
    );
    assert_eq!(changed(|k| k.outputs[2].live = vec![aff(0)]), nowhere);
    assert_eq!(changed(|k| k.items = aff(ROWS - 1)), nowhere);
    assert_eq!(changed(|k| k.inputs[2].members = aff(0)), nowhere);
}

/// Unit 1 writes into device 0's list, or into another word, before unit 2 compares.
#[test]
fn a_list_written_again_before_its_comparison_is_refused() {
    let with = |v| plan(vec![decides(), writes(v), compares()], OpKindData::Discrete);
    assert_eq!(said(&with(own(0))), Err((WRITTEN_AGAIN, Some(0), vec![0])));
    assert_eq!(said(&with(one(OTHER, 0))), Ok(vec![(2, 1, COUNT)]));
}

/// The count says it of three lists and not of the last, one way round alone, one way by another
/// word than the other way, or whether the word is 0 or not.
#[test]
fn a_count_that_says_nothing_of_a_copy_is_refused() {
    let nothing = Err((SAYS_NOTHING, Some(0), vec![0]));
    assert_eq!(changed(|k| k.events[1].int_post.truncate(4)), nothing);
    assert_eq!(changed(|k| drop(k.events[1].int_post.pop())), nothing);
    assert_eq!(
        changed(|k| k.events[1].int_post[5] = at_least(number(0), number(3), OTHER)),
        nothing
    );
    assert_eq!(
        changed(|k| k.events[1].int_post[5] = at_least(number(0), number(2), COUNT)),
        nothing
    );
    let upside_down = changed(|k| {
        for a in &mut k.events[1].int_post {
            if let AssertData::AllHold { guards, .. } = a {
                guards[0].words[0].0 = 1;
            }
        }
    });
    assert_eq!(upside_down, nothing);
}

/// The decision's own copies: device 2 has a row less, and device 3 runs its launch and stores no
/// list.
#[test]
fn a_devices_copy_that_is_short_or_hidden_is_refused() {
    let mut short = decides();
    short.outputs[2].view.bounds[0].constant = ROWS - 1;
    assert_eq!(
        said(&of(short, compares())),
        Err((PLACES, Some(0), vec![0, 2]))
    );
    let mut hidden = decides();
    hidden.outputs.truncate(3);
    assert_eq!(
        said(&of(hidden, compares())),
        Err((HIDDEN, Some(0), vec![0]))
    );
}

/// Where the first count is seen, of a plan that decides, compares and goes on with `more`: the
/// copy, the host's buffer and the count's place; or the cause.
fn seen(more: Vec<ContractData>) -> Result<(u64, u64, u64), &'static str> {
    let d = plan(
        [vec![decides(), compares()], more].concat(),
        OpKindData::Discrete,
    );
    let counts = check_plan_compared(&d, 0, &library(), &mut 0).expect("it is compared");
    match check_count_reaches_host(&d, 0, &counts[0], &mut 0) {
        Ok(s) => Ok((s.copy, s.host, s.at)),
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            ..
        }) => Err(cause),
        Err(other) => panic!("another refusal: {other:?}"),
    }
}

/// **The count comes home behind the step's words, in their block.** Refused: no copy at all; one
/// of another block of the same shape; one that says it of the word in front; one that says it one
/// way round alone.
#[test]
fn a_count_that_does_not_come_home_is_refused() {
    assert_eq!(seen(vec![home(COUNT, AT, 2)]), Ok((2, HOME, AT as u64)));
    assert_eq!(seen(vec![]), Err(STAYS));
    assert_eq!(seen(vec![home(OTHER, AT, 2)]), Err(STAYS));
    assert_eq!(seen(vec![home(COUNT, AT - 1, 2)]), Err(STAYS));
    assert_eq!(seen(vec![home(COUNT, AT, 1)]), Err(STAYS));
}

/// A unit writes the count's word before it is copied. One that writes the words in front of it
/// does not.
#[test]
fn a_count_written_again_before_its_copy_is_refused() {
    let with = |at| seen(vec![writes(one(COUNT, at)), home(COUNT, AT, 2)]);
    assert_eq!(with(AT), Err(COUNT_WRITTEN_AGAIN));
    assert_eq!(with(AT - 1), Ok((3, HOME, AT as u64)));
    // The copy itself, which would then bring home what it wrote.
    let itself = |at| {
        let mut k = home(COUNT, AT, 2);
        k.events[0].writes.push(one(COUNT, at));
        seen(vec![k])
    };
    assert_eq!(itself(AT), Err(COUNT_WRITTEN_AGAIN));
    assert_eq!(itself(AT - 1), Ok((2, HOME, AT as u64)));
}

/// **The count of another step is no count of this one.** The plan starts with the fact that the
/// count's word is there, and brings it home, but no unit of it counts: the 0 that the step before
/// left would say nothing of what the devices chose in this one. It is refused because no unit
/// compares, and not for its copy.
#[test]
fn the_count_that_the_step_before_left_is_refused() {
    let mut d = plan(vec![decides(), home(COUNT, AT, 2)], OpKindData::Discrete);
    let known = d.contracts[1].events[0].int_pre[0].clone();
    d.plans[0].entry.push(known);
    assert_eq!(said(&d), Err((NOWHERE, Some(0), vec![0])));
}

/// A count is of an event that its unit has.
#[test]
fn a_count_of_no_event_is_refused() {
    let d = plan(
        vec![decides(), compares(), home(COUNT, AT, 2)],
        OpKindData::Discrete,
    );
    let mut count = check_plan_compared(&d, 0, &library(), &mut 0)
        .expect("it is compared")
        .remove(0);
    assert!(check_count_reaches_host(&d, 0, &count, &mut 0).is_ok());
    count.event = 2;
    let said = check_count_reaches_host(&d, 0, &count, &mut 0).err();
    assert!(
        matches!(
            said,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                cause: UNLISTED,
                ..
            })
        ),
        "{said:?}"
    );
}

/// A list whose numbers lie on another device than the one that writes it, or at places that a
/// guard chooses, is not taken for that device's.
#[test]
fn a_copy_that_is_no_plain_list_is_refused() {
    let mut elsewhere = decides();
    elsewhere.outputs[2].view.cells[0].buffer = BufferIx(0);
    assert_eq!(
        said(&of(elsewhere, compares())),
        Err((NOT_PLAIN, Some(0), vec![0, 2]))
    );
    // Card 0 writes both lists, and the numbers of one lie on card 1: by its cells the decision is
    // on two devices all the same.
    let mut read_there = decides();
    read_there.outputs.truncate(2);
    read_there.events.truncate(2);
    read_there.outputs[1].view.write_units[0].buffer = BufferIx(0);
    assert_eq!(
        said(&of(read_there, compares())),
        Err((NOT_PLAIN, Some(0), vec![0, 1]))
    );
    let mut guarded = decides();
    guarded.outputs[1].view.guards = vec![aff(0)];
    assert_eq!(
        said(&of(guarded, compares())),
        Err((NOT_PLAIN, Some(0), vec![0, 1]))
    );
}

/// A kernel that wrote its list in part broke nothing, and its copy is exact where there is
/// something to copy. So the comparison asks of each list that all of it is there: refused without
/// that, with a number too few, or of another list.
#[test]
fn a_comparison_that_does_not_ask_for_the_whole_list_is_refused() {
    let lacks = Err((MAY_LACK, Some(0), vec![0]));
    assert_eq!(changed(|k| drop(k.events[0].int_pre.pop())), lacks);
    assert_eq!(
        changed(|k| k.events[0].int_pre[2] = there(2, ROWS * TOP_K - 1)),
        lacks
    );
    assert_eq!(
        changed(|k| k.events[0].int_pre[2] = there(1, ROWS * TOP_K)),
        lacks
    );
    assert_eq!(
        changed(|k| k.events[0].int_pre[2] = there(2, ROWS * TOP_K + 5)),
        Ok(vec![(1, 1, COUNT)])
    );
}

/// The comparing unit copies a list that is there in part, writes it full, and asks only then that
/// every number is there.
#[test]
fn a_comparison_that_fills_a_list_itself_is_refused() {
    let filled = changed(|k| {
        let asked = k.events[0].int_pre.split_off(2);
        k.events[1].int_pre = asked;
        k.events[0].writes.push(own(2));
    });
    assert_eq!(filled, Err((WRITTEN_AGAIN, Some(0), vec![0])));
}

/// The count is not the last event, for each card has its own: one behind it that writes a copy
/// takes back what the count said, one that writes elsewhere does not.
#[test]
fn a_copy_written_behind_the_count_is_refused() {
    let behind = |v| {
        let mut k = compares();
        k.events.push(event(0, vec![v], vec![]));
        said(&of(decides(), k))
    };
    assert_eq!(behind(gathered(2)), Err((WRITTEN_AGAIN, Some(0), vec![0])));
    assert_eq!(behind(one(OTHER, 0)), Ok(vec![(1, 1, COUNT)]));
}

/// **A card that hides its list.** Two cards choose, each stores the weights of its choice, and one
/// of them its list: that list has no second one to be held against, so nothing would be compared.
#[test]
fn a_list_hidden_on_one_of_two_cards_is_refused() {
    let mut k = decides();
    k.events.truncate(2);
    k.outputs.truncate(1);
    k.body.push(BodyNodeData {
        op: 1,
        args: vec![OperandData::Body(0)],
        len: aff(TOP_K),
    });
    k.outputs
        .push(output(list(OTHER, 0, ROWS), OperandData::Body(1)));
    k.outputs.push(output(own(1), OperandData::Body(1)));
    let with = |k: ContractData| {
        let mut d = plan(vec![k], OpKindData::Discrete);
        d.reference_graph.kinds.push(OpKindData::Continuous);
        said(&d)
    };
    assert_eq!(with(k.clone()), Err((HIDDEN, Some(0), vec![0])));
    // Only by where it runs, and only by what it stores.
    let mut runs = k.clone();
    runs.outputs.truncate(1);
    assert_eq!(with(runs), Err((HIDDEN, Some(0), vec![0])));
    let mut stores = k.clone();
    stores.events.truncate(1);
    assert_eq!(with(stores), Err((HIDDEN, Some(0), vec![0])));
}

/// Equal bytes are one number in one format alone, and of bytes that are no number no copy is
/// promised.
#[test]
fn lists_in_other_formats_are_refused() {
    let mut other = decides();
    other.outputs[2].view.codec = 2;
    assert_eq!(
        said(&of(other, compares())),
        Err((PLACES, Some(0), vec![0, 2]))
    );
    let mut lane = decides();
    lane.outputs[2].view.lane.constant = 1;
    assert_eq!(
        said(&of(lane, compares())),
        Err((NOT_PLAIN, Some(0), vec![0, 2]))
    );
    assert_eq!(
        changed(|k| k.outputs[2].view.codec = 2),
        Err((NOWHERE, Some(0), vec![0]))
    );
    let mut floats = decides();
    floats.outputs.iter_mut().for_each(|o| o.view.codec = 1);
    assert_eq!(
        said(&of(floats, compares())),
        Err((NO_NUMBER, Some(0), vec![0, 0]))
    );
}
