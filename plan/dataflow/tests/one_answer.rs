//! **A decision with one right answer, made on each device from exact copies, needs no comparison**
//! (`check_answer_is_one`). One contract passes: two devices have a part each, one gather brings
//! both parts to both, and on each device one launch chooses among them, over 8 rows of which some
//! are live. Each liar is that contract with one thing changed.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::one_answer::check_answer_is_one;
use coral_spec::model::value::WordKindData;

const CARDS: u64 = 2;
const EVERY: i64 = 8;
const WIDE: i64 = 4;
/// Buffer `q` is the part of card `q`, `2 + q` its gathered parts, `4 + q` its list, `6 + q`
/// something else on it.
const GATHERED: u64 = 2;
const LIST: u64 = 4;
const OTHER: u64 = 6;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn live() -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(0)))])
}

fn aff(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// `rows` rows of `WIDE` numbers of buffer `b` from row `from` on.
fn rows(b: u64, from: i64, rows: LinearData) -> ViewData {
    let at = lin(
        4 * WIDE * from,
        vec![(4 * WIDE, VarData::Dim(0)), (4, VarData::Dim(2))],
    );
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: aff(at.clone()),
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![rows, lin(1, vec![]), lin(WIDE, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// Part `p` as card `q` has it.
fn copy(q: u64, p: u64, n: LinearData) -> ViewData {
    rows(GATHERED + q, p as i64 * EVERY, n)
}

fn frame() -> FrameData {
    let alloc = |b| AllocData {
        device: b % CARDS,
        tiles: vec![lin(8 * EVERY * WIDE, vec![])],
    };
    FrameData {
        params: vec![(0, EVERY)],
        allocs: (0..8).map(alloc).collect(),
        buffers: (0..8)
            .map(|b| BufferData {
                alloc: b,
                first: 0,
                count: 1,
            })
            .collect(),
    }
}

fn event(preds: Vec<u64>, reads: Vec<ViewData>, writes: Vec<ViewData>) -> EventData {
    EventData {
        launches: vec![],
        preds,
        reads,
        writes,
        int_pre: vec![],
        int_post: vec![],
    }
}

fn cards() -> impl Iterator<Item = u64> + Clone {
    0..CARDS
}

fn each() -> impl Iterator<Item = (u64, u64)> {
    cards().flat_map(|q| cards().map(move |p| (q, p)))
}

fn honest() -> ContractData {
    let full = || lin(EVERY, vec![]);
    let gather = event(
        vec![],
        cards().map(|p| rows(p, 0, full())).collect(),
        each().map(|(q, p)| copy(q, p, full())).collect(),
    );
    let last = |q| {
        event(
            vec![0],
            cards().map(|p| copy(q, p, full())).collect(),
            vec![rows(LIST + q, 0, full())],
        )
    };
    let output = |view, source| OutputData {
        view,
        source,
        live: vec![],
        pin: None,
    };
    let port = |p| PortData {
        view: ViewData {
            write_units: vec![],
            ..rows(p, 0, live())
        },
        members: aff(lin(1, vec![])),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let copies = each().map(|(q, p)| output(copy(q, p, live()), OperandData::Input(p)));
    let lists = cards().map(|q| output(rows(LIST + q, 0, live()), OperandData::Body(0)));
    ContractData {
        events: std::iter::once(gather).chain(cards().map(last)).collect(),
        items: aff(live()),
        inputs: cards().map(port).collect(),
        body: vec![BodyNodeData {
            op: 0,
            args: cards().map(OperandData::Input).collect(),
            len: aff(lin(WIDE, vec![])),
        }],
        outputs: copies.chain(lists).collect(),
    }
}

fn passes(k: &ContractData, sure: bool) -> bool {
    check_answer_is_one(&frame(), k, 0, &vec![sure], &mut 0)
}

/// Whether the honest contract passes with this one change.
fn with(change: impl FnOnce(&mut ContractData)) -> bool {
    let mut k = honest();
    change(&mut k);
    passes(&k, true)
}

#[test]
fn a_choice_with_one_answer_over_exact_copies_passes() {
    assert!(passes(&honest(), true));
}

/// **The router**: its operator lets either of two near scores be taken, so the same contract has
/// more than one right answer.
#[test]
fn an_operator_that_leaves_several_never_passes() {
    assert!(!passes(&honest(), false));
    assert!(
        !check_answer_is_one(&frame(), &honest(), 0, &vec![], &mut 0),
        "nothing is said of the operator"
    );
}

/// **The split router**: an exact choice over each card's own sum, which is a result of the body
/// and no input.
#[test]
fn an_operand_that_is_no_input_is_refused() {
    let sum = |k: &mut ContractData| {
        let own = BodyNodeData {
            op: 0,
            args: vec![OperandData::Input(0)],
            len: aff(lin(WIDE, vec![])),
        };
        k.body.push(own);
        k.body[0].args[1] = OperandData::Body(1);
    };
    assert!(!with(sum));
}

/// The copies: hidden, short, stored for some rows alone, behind a guard, or of a port that is
/// another's copy.
#[test]
fn an_input_without_its_whole_copy_on_each_device_is_refused() {
    assert!(!with(|k| drop(k.outputs.remove(3))));
    assert!(!with(|k| k.outputs[3].view.bounds[0] = lin(1, vec![])));
    assert!(!with(|k| k.outputs[3].live = vec![aff(live())]));
    assert!(!with(|k| k.outputs[3].view.guards = vec![aff(live())]));
    assert!(!with(|k| k.inputs[1].mirror = Some(0)));
}

/// What the launch reads: another buffer, the other card's copy, a number behind the row; and rows
/// that no step has, which it may.
#[test]
fn a_launch_that_reads_more_than_its_copies_is_refused() {
    assert!(!with(|k| k.events[2].reads.push(rows(
        OTHER + 1,
        0,
        lin(1, vec![])
    ))));
    assert!(!with(
        |k| k.events[2].reads[1].bounds[2] = lin(WIDE + 1, vec![])
    ));
    assert!(!with(|k| k.events[2].reads[1].cells[0]
        .offset
        .linear
        .constant += 4));
    assert!(
        with(|k| k.events[2].reads[1].bounds[0] = lin(EVERY + 5, vec![])),
        "rows of no item"
    );
    let count = |k: &mut ContractData| k.items = aff(lin(EVERY - 1, vec![]));
    assert!(!with(count), "the copies' rows are not the items");
}

/// The gather behind the launch, beside it, or once more.
#[test]
fn a_copy_written_behind_the_launch_is_refused() {
    assert!(!with(|k| k.events[2].preds = vec![]));
    assert!(!with(|k| {
        let again = k.events[0].clone();
        k.events.push(again);
    }));
}

/// **A copy that is not plain counts too**: whoever writes any copy of an operand on the card does
/// it before the launch.
#[test]
fn a_second_copy_in_two_cells_written_late_is_refused() {
    let twice = |k: &mut ContractData, preds: Vec<u64>| {
        let mut two = rows(OTHER + 1, 0, live());
        two.cells.push(two.cells[0].clone());
        k.outputs.push(OutputData {
            view: two,
            source: OperandData::Input(0),
            live: vec![],
            pin: None,
        });
        k.events.push(event(
            vec![],
            vec![],
            vec![rows(OTHER + 1, 0, lin(EVERY, vec![]))],
        ));
        assert_eq!(k.events.len(), 4);
        k.events[2].preds = preds.into_iter().chain([0]).collect();
    };
    assert!(with(|k| twice(k, vec![3])), "the launch waits for it");
    assert!(!with(|k| twice(k, vec![])));
}

/// How many rows are live is a number of the plan's parameters: with one that the frame does not
/// list nobody knows it.
#[test]
fn a_count_of_rows_that_no_parameter_gives_is_refused() {
    let all = |k: &mut ContractData, p: u64| {
        let n = || lin(0, vec![(1, VarData::Param(ParamIx(p)))]);
        k.items = aff(n());
        let events = k
            .events
            .iter_mut()
            .flat_map(|e| e.reads.iter_mut().chain(&mut e.writes));
        let ports = k.inputs.iter_mut().map(|p| &mut p.view);
        events
            .chain(ports)
            .chain(k.outputs.iter_mut().map(|o| &mut o.view))
            .for_each(|v| v.bounds[0] = n());
    };
    assert!(with(|k| all(k, 0)));
    assert!(!with(|k| all(k, 9)));
}

/// The list: written by nobody, in part, or read where another card writes it.
#[test]
fn a_list_that_no_launch_makes_whole_is_refused() {
    assert!(!with(|k| k.events[2].writes = vec![]));
    assert!(!with(
        |k| k.events[2].writes[0].bounds[0] = lin(EVERY - 1, vec![])
    ));
    assert!(!with(
        |k| k.outputs[5].view.write_units[0].buffer = BufferIx(LIST)
    ));
}

/// A word in memory that says where the launch writes, or reads: it could be another on each card.
#[test]
fn a_launch_whose_places_a_word_moves_is_refused() {
    let word = || {
        (
            1,
            WordData {
                buffer: BufferIx(OTHER),
                index: lin(0, vec![]),
                kind: WordKindData::I32,
            },
        )
    };
    let mut more = rows(OTHER + 1, 0, lin(1, vec![]));
    assert!(
        with(|k| k.events[2].writes.push(more.clone())),
        "it writes elsewhere too, at a fixed place"
    );
    more.write_units[0].offset.words.push(word());
    assert!(!with(|k| k.events[2].writes.push(more)));
    assert!(!with(|k| k.events[2].reads[1].write_units[0]
        .offset
        .words
        .push(word())));
}
