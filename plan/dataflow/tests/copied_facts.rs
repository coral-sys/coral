//! **A list of whole numbers that a call over several devices copies keeps the range that its maker
//! left, or the plan is refused by name** (`check_copied_lists`). One plan passes: unit 0 makes a
//! list on device 0 and says that each number is from 0 to 255; unit 1 is one call on three
//! devices, which copies the list to each. Each fault is that plan with one thing changed.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
#![allow(
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::plugin::library::FormatData;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::copied_facts::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::Ghost;

const CARDS: u64 = 3;
/// The rows that a step can have; how many it has is parameter 0.
const ROWS: i64 = 5;
const TOP_K: i64 = 6;
const EXPERTS: i64 = 256;
/// Buffer `q` is what device `q` sends and buffer `CARDS + q` what comes to it.
const HERE: u64 = CARDS;

fn formats() -> Vec<FormatData> {
    let of = |word| FormatData {
        word,
        cells: vec![4],
    };
    vec![
        of(Some(WordKindData::I32)),
        of(None),
        of(Some(WordKindData::U32)),
    ]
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

/// How many rows are live.
fn live() -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(0)))])
}

fn frame() -> FrameData {
    let alloc = |device| AllocData {
        device,
        tiles: vec![lin(4 * ROWS * TOP_K, vec![])],
    };
    FrameData {
        params: vec![(1, ROWS)],
        allocs: (0..2 * CARDS).map(|b| alloc(b % CARDS)).collect(),
        buffers: (0..2 * CARDS)
            .map(|a| BufferData {
                alloc: a,
                first: 0,
                count: 1,
            })
            .collect(),
    }
}

/// The live rows of buffer `b`: item, member, element.
fn list(b: u64) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(b),
        offset: AffineData {
            linear: lin(0, vec![(4 * TOP_K, VarData::Dim(0)), (4, VarData::Dim(2))]),
            words: vec![],
        },
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![live(), lin(1, vec![]), lin(TOP_K, vec![])],
        guards: vec![],
        cells: vec![cell.clone()],
        write_units: vec![cell],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn target() -> TargetData {
    let coordinate = |d| AffineData {
        linear: lin(0, vec![(1, VarData::Dim(d))]),
        words: vec![],
    };
    TargetData {
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        group: aff(0),
        index: coordinate(0),
        element: coordinate(2),
        pin: None,
    }
}

/// Of each of the first `n` numbers of buffer `b`: `constant + by * number >= 0`.
fn each(b: u64, n: i64, by: i64, constant: i64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(b),
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(n, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(constant, vec![]),
            words: vec![(by, word)],
        },
    }
}

/// Each number of the whole of buffer `b` is one of the experts.
fn experts(b: u64) -> Vec<AssertData> {
    let all = ROWS * TOP_K;
    vec![each(b, all, 1, 0), each(b, all, -1, EXPERTS - 1)]
}

fn event(devices: u64, writes: Vec<ViewData>, int_post: Vec<AssertData>) -> EventData {
    let launch = |device| LaunchData {
        kernel: 0,
        rank: device,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: (devices > 1).then_some(0),
    };
    EventData {
        launches: (0..devices).map(launch).collect(),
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

fn contract(
    events: Vec<EventData>,
    inputs: Vec<PortData>,
    outputs: Vec<OutputData>,
) -> ContractData {
    ContractData {
        events,
        items: AffineData {
            linear: live(),
            words: vec![],
        },
        inputs,
        body: vec![],
        outputs,
    }
}

fn port(b: u64) -> PortData {
    PortData {
        view: ViewData {
            write_units: vec![],
            ..list(b)
        },
        members: aff(1),
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

/// Unit 0: device 0 makes the list and says what its numbers are.
fn chooses() -> ContractData {
    contract(
        vec![event(1, vec![list(0)], experts(0))],
        vec![],
        vec![output(list(0), OperandData::Body(0))],
    )
}

/// Unit 1: one call on every device, which brings device 0's list to each.
fn sends() -> ContractData {
    let comes = |q| list(HERE + q);
    contract(
        vec![event(CARDS, (0..CARDS).map(comes).collect(), vec![])],
        vec![port(0)],
        (0..CARDS)
            .map(|q| output(comes(q), OperandData::Input(0)))
            .collect(),
    )
}

/// A launch on device 0 that writes into buffer `b`.
fn writes(b: u64) -> ContractData {
    contract(vec![event(1, vec![list(b)], vec![])], vec![], vec![])
}

/// A plan of these contracts, a unit each, in their order.
fn plan(contracts: Vec<ContractData>) -> DeploymentData {
    let unit = |(i, k): (u64, &ContractData)| UnitData {
        contract: ContractIx(i),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0),
            item_index: aff(0),
            inputs: k.inputs.iter().map(|_| target()).collect(),
            outputs: k.outputs.iter().map(|_| target()).collect(),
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
        plans: vec![PlanData {
            units: (0..).zip(&contracts).map(unit).collect(),
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: frame(),
            captured: None,
            hints: vec![],
        }],
        contracts,
    }
}

/// The unit, output and range of each list that was copied, or the cause, unit and output of the
/// refusal.
type Said = Result<Vec<(usize, usize, i64, i64)>, (&'static str, Option<u64>, Vec<i64>)>;

fn said(contracts: Vec<ContractData>) -> Said {
    match check_copied_lists(&plan(contracts), &formats(), Ghost::assume_new(), &mut 0) {
        Ok(rs) => Ok(rs
            .iter()
            .map(|r| (r.unit, r.output, r.low, r.high))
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

/// The refusal of output `g` of unit `u`.
fn refused(u: u64, g: i64) -> Said {
    Err((NO_RANGE, Some(u), vec![g]))
}

fn made(change: impl Fn(&mut ContractData)) -> Said {
    let mut k = chooses();
    change(&mut k);
    said(vec![k, sends()])
}

fn sent(change: impl Fn(&mut ContractData)) -> Said {
    let mut k = sends();
    change(&mut k);
    said(vec![chooses(), k])
}

#[test]
fn each_device_has_the_range_that_the_maker_left() {
    let all: Vec<_> = (0..CARDS as usize)
        .map(|g| (1, g, 0, EXPERTS - 1))
        .collect();
    assert_eq!(said(vec![chooses(), sends()]), Ok(all.clone()));
    // A unit in between that writes elsewhere, and a maker whose later events do, change nothing.
    let later: Vec<_> = all.iter().map(|(_, g, a, b)| (2, *g, *a, *b)).collect();
    assert_eq!(said(vec![chooses(), writes(1), sends()]), Ok(later));
    let then = made(|k| k.events.push(event(1, vec![list(1)], vec![])));
    assert_eq!(then, Ok(all));
}

#[test]
fn a_part_of_another_device_has_no_range_of_this_ones() {
    // Output 0 brings what device 1 sent, of which nobody said anything.
    assert_eq!(sent(|k| k.inputs[0] = port(1)), refused(1, 0));
    // The same behind an honest output.
    let mixed = sent(|k| {
        k.inputs.push(port(1));
        k.outputs[2].source = OperandData::Input(1);
    });
    assert_eq!(mixed, refused(1, 2));
    // And the maker's fact of another buffer than the one that it stores.
    assert_eq!(made(|k| k.events[0].int_post = experts(1)), refused(1, 0));
}

#[test]
fn a_sum_is_no_copy() {
    // What a call computes is said to have no range, and is not refused: the check speaks of copies
    // alone.
    let sum = sent(|k| {
        for o in &mut k.outputs {
            o.source = OperandData::Body(0);
        }
    });
    assert_eq!(sum, Ok(vec![]));
}

#[test]
fn a_fact_of_fewer_numbers_than_were_copied_is_none() {
    let short = |n: i64| {
        made(move |k| k.events[0].int_post = vec![each(0, n, 1, 0), each(0, n, -1, EXPERTS - 1)])
    };
    assert_eq!(short(ROWS * TOP_K - 1), refused(1, 0));
    assert!(short(ROWS * TOP_K).is_ok());
}

#[test]
fn both_ends_are_asked_and_each_of_the_number_itself() {
    assert_eq!(made(|k| drop(k.events[0].int_post.pop())), refused(1, 0));
    assert_eq!(
        made(|k| drop(k.events[0].int_post.remove(0))),
        refused(1, 0)
    );
    let twice = made(|k| k.events[0].int_post[1] = each(0, ROWS * TOP_K, -2, EXPERTS - 1));
    assert_eq!(twice, refused(1, 0));
}

#[test]
fn a_list_written_again_keeps_no_range() {
    assert_eq!(said(vec![chooses(), writes(0), sends()]), refused(2, 0));
    let again = made(|k| k.events.push(event(1, vec![list(0)], vec![])));
    assert_eq!(again, refused(1, 0));
}

#[test]
fn a_place_that_is_left_out_or_read_as_0_is_no_copy() {
    assert_eq!(sent(|k| k.inputs[0].zero = vec![aff(0)]), refused(1, 0));
    assert_eq!(sent(|k| k.outputs[1].live = vec![aff(0)]), refused(1, 1));
    // Fewer numbers a row than the list has.
    let moved = sent(|k| k.outputs[0].view.bounds[2] = lin(TOP_K - 1, vec![]));
    assert_eq!(moved, refused(1, 0));
}

#[test]
fn only_signed_words_are_asked() {
    // Floats, and unsigned words: a fact of signed ones says nothing of them.
    for codec in [1, 2] {
        let other = sent(|k| {
            k.inputs[0].view.codec = codec;
            for o in &mut k.outputs {
                o.view.codec = codec;
            }
        });
        assert_eq!(other, Ok(vec![]));
    }
}

#[test]
fn a_copy_by_one_device_is_not_asked() {
    // A copy to the host has a check of its own (`copies_ok`).
    let alone = sent(|k| k.events[0].launches.truncate(1));
    assert_eq!(alone, Ok(vec![]));
}
