//! The state of a whole piece (`out_exact`, `check_port`). A made-up unit passes: it runs several
//! batch tokens of each request, reads the state that each request had before them, and its last
//! token of each request stores the new one. Each planted fault is refused at its own rule, by
//! name.
//!
//! The second half is a convolution over the pieces (`convolution`): each token after a request's
//! first takes the state that the token ahead of it computed (`carry_forms`). STAND-IN: the
//! contract is written here by hand, in the form of the kernel library's `conv_runs`.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::*;
use coral_plan_units::owned_cells::STORED_ELSEWHERE;
use coral_plan_units::one_output::*;
use coral_plan_units::port_points::{PORT_NAME, PORT_POINTS, PORT_SHAPE, PORT_WRITTEN, UnitAsked};
use coral_plan_units::static_bindings::{
    check_static_bindings, MoreAsked, MoreFacts, CAUSE_PIN_UNKNOWN,
};
use coral_plan_units::unit::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::Ghost;

/// The batch tokens and requests a batch may have, the elements of a state, and the places of the
/// store.
const TOKENS: i64 = 8;
const REQS: i64 = 3;
const LEN: i64 = 64;
const STORE: i64 = 7;
/// Bytes of a state.
const WIDE: i64 = 4 * LEN;
/// Parameters: the batch's tokens and its requests.
const N: u64 = 0;
const S: u64 = 1;
/// Buffers: the tokens that the unit reads, the store, and the tables: where each request's tokens
/// start, the store's place it reads, the one it writes, and whether it has a state. The last is a
/// table that no fact speaks of but in the tests that say so.
const INPUT: u64 = 0;
const STATES: u64 = 1;
const STARTS: u64 = 2;
const FROM: u64 = 3;
const TO: u64 = 4;
const HAS: u64 = 5;
const OTHER: u64 = 6;

fn dim(d: u64) -> VarData {
    VarData::Dim(d)
}

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn c(constant: i64) -> LinearData {
    lin(constant, vec![])
}

fn aff(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

fn count(k: i64, p: u64) -> LinearData {
    lin(0, vec![(k, VarData::Param(ParamIx(p)))])
}

/// Entry `d + more` of a table, for coordinate `d`.
fn entry(table: u64, more: i64, d: u64) -> WordData {
    WordData {
        buffer: BufferIx(table),
        index: lin(more, vec![(1, dim(d))]),
        kind: WordKindData::I32,
    }
}

/// `linear + k * table[d + more]`.
fn with(linear: LinearData, k: i64, table: u64, more: i64, d: u64) -> AffineData {
    AffineData {
        linear,
        words: vec![(k, entry(table, more, d))],
    }
}

/// `conclusion >= 0` for every entry below `bound`.
fn fact(bound: LinearData, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion,
    }
}

/// `0 <= table[r] <= last` for every request the launch may have: two facts.
fn range(table: u64, last: i64) -> Vec<AssertData> {
    vec![
        fact(c(REQS), with(c(0), 1, table, 0, 0)),
        fact(c(REQS), with(c(last), -1, table, 0, 0)),
    ]
}

/// The entries of `table` of two live requests differ.
fn distinct(table: u64) -> AssertData {
    AssertData::Distinct {
        rank: 1,
        bounds: vec![count(1, S)],
        guards: vec![],
        value: with(c(0), 1, table, 0, 0),
    }
}

/// `table[r + 1] - table[r] >= more` for every request below `bound`.
fn grows(bound: LinearData, table: u64, more: i64) -> AssertData {
    let words = vec![(1, entry(table, 1, 0)), (-1, entry(table, 0, 0))];
    fact(
        bound,
        AffineData {
            linear: c(-more),
            words,
        },
    )
}

/// The facts on the first tokens: they begin at 0, never fall, and end at the token count; each
/// live request has a token, and no request ends after the last.
fn starts(table: u64) -> Vec<AssertData> {
    let one = |conclusion| AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    };
    let first = WordData {
        buffer: BufferIx(table),
        index: c(0),
        kind: WordKindData::I32,
    };
    let end = WordData {
        buffer: BufferIx(table),
        index: count(1, S),
        kind: WordKindData::I32,
    };
    vec![
        fact(c(REQS), with(c(0), 1, table, 0, 0)),
        grows(c(REQS), table, 0),
        fact(c(REQS), with(count(1, N), -1, table, 1, 0)),
        grows(count(1, S), table, 1),
        one(AffineData {
            linear: c(0),
            words: vec![(-1, first)],
        }),
        one(AffineData {
            linear: count(-1, N),
            words: vec![(1, end)],
        }),
    ]
}

/// `t - table[r]` and `table[r + 1] - 1 - t`: the token is one of request `r`.
fn own(table: u64) -> Vec<AffineData> {
    vec![
        with(lin(0, vec![(1, dim(0))]), -1, table, 0, 3),
        with(lin(-1, vec![(-1, dim(0))]), 1, table, 1, 3),
    ]
}

/// `t + 1 - table[r + 1]`: the token is the last of its request, or after it.
fn last(table: u64) -> AffineData {
    with(lin(1, vec![(1, dim(0))]), -1, table, 1, 3)
}

fn pin(table: u64) -> Option<PinData> {
    Some(PinData {
        guards: own(table),
        count: count(1, S),
    })
}

/// A state at the store's place that a table names for the request; stored if `write`.
fn state(table: u64, guards: Vec<AffineData>, write: bool) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(STATES),
        offset: with(lin(0, vec![(4, dim(2))]), WIDE, table, 0, 3),
        width: 4,
    };
    ViewData {
        rank: 4,
        bounds: vec![count(1, N), c(1), c(LEN), count(1, S)],
        guards,
        write_units: if write { vec![cell.clone()] } else { vec![] },
        cells: vec![cell],
        codec: 0,
        lane: c(0),
    }
}

/// A view that covers entries `0..n` of a table.
fn table_view(table: u64, n: i64) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(table),
        offset: aff(lin(0, vec![(4, dim(0))])),
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![c(n), c(1), c(1)],
        guards: vec![],
        write_units: vec![],
        cells: vec![cell],
        codec: 0,
        lane: c(0),
    }
}

fn target(base: u64, group: i64, index: AffineData, pin: Option<PinData>) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(base),
            sub: 0,
        },
        group: aff(c(group)),
        index,
        element: aff(lin(0, vec![(1, dim(2))])),
        pin,
    }
}

fn item() -> AffineData {
    aff(lin(0, vec![(1, dim(0))]))
}

struct Case {
    nodes: NodesData,
    kinds: Vec<OpKindData>,
    lens: LensData,
    frame: FrameData,
    k: ContractData,
    b: BindingData,
}

/// Node 1 is a state: computed for each token from the state of the step before and from node 0.
fn case() -> Case {
    let source = |base| NodeIdData {
        base: NodeIx(base),
        sub: 0,
    };
    let before = InputData {
        source: source(1),
        edge: 1,
        lo: 1,
        hi: Some(2),
        pick: PickData::Each,
    };
    let input = InputData {
        source: source(0),
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    let node = |op, inputs| ExpansionNodes {
        subs: Places::of(vec![Some(NodeData { op, inputs })], None),
    };
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    let int_pre = [
        starts(STARTS),
        range(FROM, STORE - 1),
        range(TO, STORE - 1),
        range(HAS, 1),
        vec![distinct(TO)],
    ]
    .concat();
    let reads = vec![table_view(STARTS, REQS + 1)];
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads,
        writes: vec![],
        int_pre,
        int_post: vec![],
    };
    let tables = [4 * (REQS + 1), 4 * REQS, 4 * REQS, 4 * REQS, 4 * (REQS + 1)].map(c);
    let tiles = [vec![c(TOKENS * WIDE), c(STORE * WIDE)], tables.to_vec()].concat();
    let has = with(c(-1), 1, HAS, 0, 3);
    let from = vec![
        with(c(0), 1, FROM, 0, 3),
        with(c(STORE - 1), -1, FROM, 0, 3),
    ];
    let old = PortData {
        view: state(FROM, [own(STARTS), vec![has], from].concat(), false),
        members: with(c(0), 1, HAS, 0, 3),
        zero: vec![],
        mirror: None,
        pin: pin(STARTS),
    };
    let tokens = PortData {
        view: ViewData {
            rank: 3,
            bounds: vec![count(1, N), c(1), c(LEN)],
            guards: vec![],
            write_units: vec![],
            cells: vec![CellData {
                buffer: BufferIx(INPUT),
                offset: aff(lin(0, vec![(WIDE, dim(0)), (4, dim(2))])),
                width: 4,
            }],
            codec: 0,
            lane: c(0),
        },
        members: aff(c(1)),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let new = OutputData {
        view: state(TO, [vec![last(STARTS)], own(STARTS)].concat(), true),
        source: OperandData::Body(0),
        live: vec![last(STARTS)],
        pin: pin(STARTS),
    };
    let args = vec![OperandData::Input(0), OperandData::Input(1)];
    Case {
        nodes: NodesData {
            expansions: vec![node(0, vec![]), node(1, vec![before, input])],
        },
        kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
        lens: LensData {
            expansion_lens: (0..2)
                .map(|_| ExpansionLens {
                    subs: Places::of(vec![LEN as u64], 0),
                })
                .collect(),
        },
        frame: FrameData {
            params: vec![(1, TOKENS), (1, REQS)],
            allocs: vec![AllocData { device: 0, tiles }],
            buffers: (0..7)
                .map(|b| BufferData {
                    alloc: 0,
                    first: b,
                    count: 1,
                })
                .collect(),
        },
        k: ContractData {
            events: vec![event],
            items: aff(count(1, N)),
            inputs: vec![old, tokens],
            body: vec![BodyNodeData {
                op: 1,
                args,
                len: aff(c(LEN)),
            }],
            outputs: vec![new],
        },
        b: BindingData {
            body_nodes: vec![source(1)],
            item_group: aff(c(-2)),
            item_index: item(),
            inputs: vec![
                target(1, -3, with(c(0), 1, STARTS, 0, 3), pin(STARTS)),
                target(0, -2, item(), None),
            ],
            outputs: vec![target(1, -2, item(), pin(STARTS))],
        },
    }
}

/// One change of the unit.
type Edit = fn(&mut Case);

/// The unit after `edit`.
fn run(edit: impl FnOnce(&mut Case)) -> Result<(), Refusal> {
    let mut x = case();
    edit(&mut x);
    let t = UnitTables {
        nodes: &x.nodes,
        kinds: &x.kinds,
        lens: &x.lens,
        frame: &x.frame,
    };
    check_unit(
        &t,
        &x.k,
        &x.b,
        Site::none(),
        &mut StartAnswers::new(),
        &mut 0,
    )
}

fn failed(cause: &'static str, port: Option<u64>, values: Vec<i64>) -> Result<(), Refusal> {
    Err(Refusal::Failed {
        rule: Rule::Bindings,
        cause,
        site: Site {
            port,
            ..Site::none()
        },
        values,
    })
}

/// Each edit is refused for its cause at port 0, the state before the piece.
fn at_port(table: &[(&str, Edit, &'static str)]) {
    for (what, edit, cause) in table {
        assert_eq!(run(edit), failed(cause, Some(0), vec![]), "{what}");
    }
}

/// Each edit is refused for its cause at output 0, the state after it.
fn at_output(table: &[(&str, Edit, &'static str)]) {
    for (what, edit, cause) in table {
        assert_eq!(run(edit), failed(cause, None, vec![0]), "{what}");
    }
}

/// The facts of the first event: 0 to 5 on the first tokens, 6 and 7 on the places read, 8 and 9 on
/// those written, 10 and 11 on the flags, 12 that the places written differ.
fn pre(x: &mut Case) -> &mut Vec<AssertData> {
    &mut x.k.events[0].int_pre
}

#[test]
fn a_unit_over_a_piece_of_each_request_passes() {
    assert_eq!(run(|_| {}), Ok(()));
    // The store's places as 64-bit words.
    let wide = |x: &mut Case| {
        let i64s = |a: &mut AffineData| {
            a.words
                .iter_mut()
                .filter(|(_, w)| w.buffer.0 != STARTS)
                .for_each(|(_, w)| w.kind = WordKindData::I64);
        };
        x.frame.allocs[0].tiles[FROM as usize..=HAS as usize].fill(c(8 * REQS));
        for a in &mut x.k.events[0].int_pre {
            match a {
                AssertData::AllHold { conclusion, .. } => i64s(conclusion),
                AssertData::Distinct { value, .. } => i64s(value),
                _ => {}
            }
        }
        let (old, new) = (&mut x.k.inputs[0], &mut x.k.outputs[0]);
        i64s(&mut old.members);
        old.view.guards.iter_mut().for_each(i64s);
        for v in [&mut old.view, &mut new.view] {
            v.cells
                .iter_mut()
                .chain(&mut v.write_units)
                .for_each(|c| i64s(&mut c.offset));
        }
    };
    assert_eq!(run(wide), Ok(()));
}

/// The state before the piece is one value for the whole piece, and its name says so by the pin's
/// own table.
#[test]
fn a_state_named_by_another_token_is_refused() {
    at_port(&[
        (
            "the first token of the next request",
            |x| x.b.inputs[0].index = with(c(0), 1, STARTS, 1, 3),
            PORT_NAME,
        ),
        (
            "the token itself",
            |x| x.b.inputs[0].index = item(),
            PORT_NAME,
        ),
        (
            "the token before the piece's first",
            |x| x.b.inputs[0].index = with(c(-1), 1, STARTS, 0, 3),
            PORT_NAME,
        ),
        (
            "the starts of another table",
            |x| x.b.inputs[0].index = with(c(0), 1, OTHER, 0, 3),
            PORT_NAME,
        ),
        (
            "the start by the token's number",
            |x| x.b.inputs[0].index = with(c(0), 1, STARTS, 0, 0),
            PORT_NAME,
        ),
        (
            "a name without the pin",
            |x| x.b.inputs[0].pin = None,
            PORT_SHAPE,
        ),
        (
            "a name pinned by another table",
            |x| x.b.inputs[0].pin = pin(OTHER),
            PORT_SHAPE,
        ),
    ]);
}

#[test]
fn a_state_whose_member_no_flag_says_is_refused() {
    at_port(&[
        (
            "always one member",
            |x| x.k.inputs[0].members = aff(c(1)),
            PORT_POINTS,
        ),
        (
            "a word that may be 2",
            |x| pre(x)[11] = range(HAS, 2).remove(1),
            PORT_POINTS,
        ),
        (
            "the flag by the token's number",
            |x| x.k.inputs[0].members = with(c(0), 1, HAS, 0, 0),
            PORT_POINTS,
        ),
        (
            "no guard on the flag",
            |x| drop(x.k.inputs[0].view.guards.remove(2)),
            PORT_POINTS,
        ),
        (
            "a guard on another flag",
            |x| x.k.inputs[0].view.guards[2] = with(c(-1), 1, FROM, 0, 3),
            PORT_POINTS,
        ),
        // The count says one member, and the guard drops its elements where the store's place is 0.
        (
            "a guard that no fact gives",
            |x| x.k.inputs[0].view.guards.push(with(c(-1), 1, FROM, 0, 3)),
            PORT_POINTS,
        ),
    ]);
}

/// Without the facts on the first tokens a token may be of two requests, or of none.
#[test]
fn a_piece_without_its_token_starts_is_refused() {
    for lost in [4, 5] {
        assert_eq!(
            run(|x| drop(pre(x).remove(lost))),
            failed(PORT_POINTS, Some(0), vec![]),
            "fact {lost}"
        );
    }
    // That each request of the step has a token says that the starts never fall there, and neither
    // side asks for more.
    assert_eq!(run(|x| drop(pre(x).remove(1))), Ok(()));
    let fewer = |x: &mut Case| pre(x)[1] = grows(c(REQS - 1), STARTS, 0);
    assert_eq!(run(fewer), Ok(()));
    at_port(&[
        (
            "a pin that lets the next request's first token in",
            |x| x.k.inputs[0].view.guards[1].linear.constant = 0,
            PORT_POINTS,
        ),
        (
            "two members",
            |x| x.k.inputs[0].view.bounds[1] = c(2),
            PORT_POINTS,
        ),
        (
            "another length",
            |x| x.k.inputs[0].view.bounds[2] = c(LEN - 1),
            PORT_SHAPE,
        ),
        (
            "a fixed number of requests",
            |x| x.k.inputs[0].view.bounds[3] = c(REQS),
            PORT_POINTS,
        ),
    ]);
}

#[test]
fn a_state_that_another_token_stores_is_refused() {
    at_output(&[
        (
            "every token",
            |x| x.k.outputs[0].live.clear(),
            PIN_NOT_THE_VIEWS,
        ),
        (
            "the last token but one too",
            |x| {
                x.k.outputs[0].live[0].linear.constant = 2;
                x.k.outputs[0].view.guards[0].linear.constant = 2;
            },
            ELEMENTS_MEET,
        ),
        (
            "another live term than the guard",
            |x| x.k.outputs[0].live[0] = last(OTHER),
            LIVE_NOT_FIRST,
        ),
        (
            "one more guard",
            |x| x.k.outputs[0].view.guards.push(with(c(-1), 1, HAS, 0, 3)),
            NOT_SHOWN,
        ),
        (
            "the pin in front of the live term",
            |x| x.k.outputs[0].view.guards.rotate_left(1),
            LIVE_NOT_FIRST,
        ),
        (
            "a name without the pin",
            |x| x.b.outputs[0].pin = None,
            PIN_NOT_THE_VIEWS,
        ),
    ]);
}

/// The state after a request's first token, under that token's name and in the request's own place.
#[test]
fn the_state_after_the_first_token_passes() {
    let first = |x: &mut Case| {
        let first = with(lin(0, vec![(-1, dim(0))]), 1, STARTS, 0, 3);
        x.k.outputs[0].live[0] = first.clone();
        x.k.outputs[0].view.guards[0] = first;
    };
    assert_eq!(run(first), Ok(()));
}

/// A live request without a batch token stores no state. The unit is asked for none, and passes:
/// the plan is refused at its end, where the state of every request has to have its source
/// (`a_request_that_may_have_no_token_is_refused_at_its_states_end`, coral-test-plans).
#[test]
fn a_unit_is_not_asked_that_each_request_has_a_token() {
    assert_eq!(run(|x| drop(pre(x).remove(3))), Ok(()));
    assert_eq!(run(|x| pre(x)[3] = grows(c(1), STARTS, 1)), Ok(()));
}

/// The pieces cover the tokens and nothing else.
#[test]
fn a_piece_beside_the_tokens_is_not_asked_for() {
    assert_eq!(
        run(|x| drop(pre(x).remove(2))),
        Ok(()),
        "an end behind the last token"
    );
    assert_eq!(
        run(|x| drop(pre(x).remove(0))),
        Ok(()),
        "a start before the first token"
    );
}

#[test]
fn two_requests_that_may_store_in_one_place_are_refused() {
    at_output(&[
        (
            "no fact says that the places differ",
            |x| drop(pre(x).pop()),
            ELEMENTS_MEET,
        ),
        (
            "the places that are read differ",
            |x| pre(x)[12] = distinct(FROM),
            ELEMENTS_MEET,
        ),
        (
            "a store place one element short",
            |x| x.k.outputs[0].view.write_units[0].offset.words[0].0 = WIDE - 4,
            STORED_ELSEWHERE,
        ),
        (
            "a place past the store",
            |x| pre(x)[9] = range(TO, STORE).remove(1),
            OUT_OFFSET,
        ),
        (
            "the token's own number as the place",
            |x| {
                x.k.outputs[0].view.write_units[0].offset =
                    aff(lin(0, vec![(WIDE, dim(0)), (4, dim(2))]));
            },
            STORED_ELSEWHERE,
        ),
        (
            "the request's number in the offset",
            |x| {
                x.k.outputs[0].view.write_units[0]
                    .offset
                    .linear
                    .terms
                    .push((4, dim(3)));
            },
            STORED_ELSEWHERE,
        ),
    ]);
}

/// The unit's check refuses such a name before this one, by the items' key; the output's own check
/// does too.
#[test]
fn a_name_of_the_state_after_a_piece_loads_no_word() {
    let check = |edit: Edit| {
        let mut x = case();
        edit(&mut x);
        let (one, mut before) = (aff(c(1)), StartAnswers::new());
        let h = before.points.given(&x.frame.params, &x.k.events[0].int_pre);
        let of = (0, &one, LEN as u64);
        check_out_exact(
            &x.frame,
            &x.k,
            &x.b,
            of,
            &mut UnitAsked::new(h),
            &mut before,
            &mut 0,
        )
    };
    assert_eq!(check(|_| {}), Ok(()));
    let word = |x: &mut Case| x.b.outputs[0].index = with(c(0), 1, OTHER, 0, 0);
    assert_eq!(check(word), Err(OUT_WORD_WRITTEN));
}

/// The state before a piece is stored where it is: an output that copies it out has no form.
#[test]
fn a_copy_of_the_state_before_a_piece_is_refused() {
    let copy = |x: &mut Case| {
        let guards = x.k.inputs[0].view.guards.clone();
        let view = state(TO, guards, true);
        x.k.outputs[0] = OutputData {
            view,
            source: OperandData::Input(0),
            live: vec![],
            pin: pin(STARTS),
        };
        x.b.outputs[0] = x.b.inputs[0].clone();
    };
    assert_eq!(run(copy), Err(Refusal::Unsupported(FEATURE_PIN)));
}

/// The tables are read at the unit's entry, so the unit may write none of them.
#[test]
fn a_unit_that_writes_a_table_of_the_piece_is_refused() {
    let writes = |table: u64| {
        run(|x| {
            let mut v = table_view(table, REQS);
            v.write_units = std::mem::take(&mut v.cells);
            x.k.events[0].writes.push(v);
        })
    };
    for table in [STARTS, FROM, HAS] {
        assert_eq!(
            writes(table),
            failed(PORT_WRITTEN, Some(0), vec![]),
            "table {table}"
        );
    }
    assert_eq!(writes(TO), failed(OUT_WORD_WRITTEN, None, vec![0]));
    assert_eq!(writes(OTHER), Ok(()));
}

// ---------------------------------------------------------------- Tokens that go on from the token
// ahead
/// The buffer of the results.
const OUT: u64 = 7;

/// `t - table[r + more] + by`.
fn after(table: u64, more: i64, by: i64) -> AffineData {
    with(lin(by, vec![(1, dim(0))]), -1, table, more, 3)
}

/// The state that body node `body` computed at the token ahead, or that of port 0 at the first
/// token of a request's piece.
fn goes_on(body: u64) -> OperandData {
    OperandData::Carry {
        init: 0,
        body,
        cont: after(STARTS, 0, -1),
    }
}

/// The convolution: body node 0 shifts the token into the state, body node 1 computes the token's
/// result. Both take the state that body node 0 left at the token ahead. The tokens of all requests
/// stand in one call, and each request starts from its own state.
fn convolution(x: &mut Case) {
    let source = |base| NodeIdData {
        base: NodeIx(base),
        sub: 0,
    };
    let before = InputData {
        source: source(1),
        edge: 1,
        lo: 1,
        hi: Some(2),
        pick: PickData::Each,
    };
    let input = InputData {
        source: source(0),
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    x.nodes.expansions.push(ExpansionNodes {
        subs: Places::of(
            vec![Some(NodeData {
                op: 1,
                inputs: vec![before, input],
            })],
            None,
        ),
    });
    x.lens.expansion_lens.push(ExpansionLens {
        subs: Places::of(vec![LEN as u64], 0),
    });
    x.frame.allocs[0].tiles.push(c(TOKENS * WIDE));
    x.frame.buffers.push(BufferData {
        alloc: 0,
        first: OUT,
        count: 1,
    });
    let step = BodyNodeData {
        op: 1,
        args: vec![goes_on(0), OperandData::Input(1)],
        len: aff(c(LEN)),
    };
    x.k.body = vec![step.clone(), step];
    x.b.body_nodes.push(source(2));
    let mut view = x.k.inputs[1].view.clone();
    view.cells[0].buffer = BufferIx(OUT);
    view.write_units = view.cells.clone();
    x.k.outputs.push(OutputData {
        view,
        source: OperandData::Body(1),
        live: vec![],
        pin: None,
    });
    x.b.outputs.push(target(2, -2, item(), None));
}

/// The convolution after `edit`.
fn chain(edit: impl FnOnce(&mut Case)) -> Result<(), Refusal> {
    run(|x| {
        convolution(x);
        edit(x);
    })
}

/// The term of the operand that goes on, of both body nodes.
fn cont(x: &mut Case, new: AffineData) {
    for node in &mut x.k.body {
        if let OperandData::Carry { cont, .. } = &mut node.args[0] {
            *cont = new.clone();
        }
    }
}

#[test]
fn a_convolution_over_the_pieces_of_several_requests_passes() {
    assert_eq!(chain(|_| {}), Ok(()));
}

/// Where a token goes on is where it is not the first of its request, by the starts of the port's
/// own pin.
#[test]
fn a_token_that_goes_on_from_another_request_is_refused() {
    let table: [(&str, AffineData); 7] = [
        // The second request's first token would take the state that the first request's last token
        // left.
        (
            "every token but the first of the call",
            aff(lin(-1, vec![(1, dim(0))])),
        ),
        ("a request's first token too", after(STARTS, 0, 0)),
        ("not the second token", after(STARTS, 0, -2)),
        (
            "from the next request's first token on",
            after(STARTS, 1, -1),
        ),
        ("by a table that is not the pin's", after(OTHER, 0, -1)),
        (
            "by the start that the token's own number names",
            with(lin(-1, vec![(1, dim(0))]), -1, STARTS, 0, 0),
        ),
        ("no token", aff(c(-1))),
    ];
    for (what, term) in table {
        assert_eq!(
            chain(|x| cont(x, term)),
            failed(CARRY, None, vec![]),
            "{what}"
        );
    }
    // The port has no pin, or there is no such port.
    assert_eq!(
        chain(|x| x.k.inputs[0].pin = None),
        failed(CARRY, None, vec![])
    );
    let init = |port: u64| {
        move |x: &mut Case| {
            x.k.body[1].args[0] = OperandData::Carry {
                init: port,
                body: 0,
                cont: after(STARTS, 0, -1),
            }
        }
    };
    assert_eq!(chain(init(1)), failed(CARRY, None, vec![]));
    assert_eq!(chain(init(2)), failed(CARRY, None, vec![]));
}

/// What a token goes on with is the graph's own node, one step back, and the port has the same one.
#[test]
fn a_token_that_goes_on_with_another_value_is_refused() {
    let table: [(&str, Edit); 6] = [
        ("the result in place of the state", |x| {
            x.k.body[1].args[0] = goes_on(1)
        }),
        ("a body node that is not there", |x| {
            x.k.body[1].args[0] = goes_on(2)
        }),
        ("another node at the port", |x| {
            x.b.inputs[0].node = x.b.body_nodes[1].clone()
        }),
        ("the graph reads the step itself", |x| {
            graph_window(x, 0, Some(1))
        }),
        ("the graph reads two steps back", |x| {
            graph_window(x, 2, Some(3))
        }),
        ("the graph reads every step before", |x| {
            graph_window(x, 1, None)
        }),
    ];
    for (what, edit) in table {
        assert_eq!(chain(edit), failed(GRAPH, None, vec![]), "{what}");
    }
}

/// The graph reads the state of the convolution's result over these steps back.
fn graph_window(x: &mut Case, lo: u64, hi: Option<u64>) {
    change(&mut x.nodes.expansions[2], |n| {
        (n.inputs[0].lo, n.inputs[0].hi) = (lo, hi);
    });
}

/// The value of the token ahead is that token's to store.
#[test]
fn an_output_of_the_token_ahead_is_refused() {
    assert_eq!(
        chain(|x| x.k.outputs[0].source = goes_on(0)),
        failed(SHAPE, None, vec![])
    );
    assert_eq!(
        chain(|x| x.k.outputs[1].source = goes_on(0)),
        failed(SHAPE, None, vec![])
    );
}

/// Stands in for the plan verifier: the unit may be asked by the facts of the case, and `known` are
/// those that an event of the unit itself asks.
struct Told {
    asks: ContractData,
    known: Vec<AssertData>,
    /// The unit of which nothing more is known, and the one whose own events ask for nothing of it.
    silent: Option<usize>,
    unknown: Option<usize>,
    /// How often it was asked.
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl MoreFacts for Told {
    fn more(&self, _q: usize, u: usize, _steps: &mut u64) -> Result<Option<MoreAsked>, Refusal> {
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let known = if self.unknown == Some(u) {
            vec![]
        } else {
            self.known.clone()
        };
        Ok((self.silent != Some(u)).then(|| MoreAsked {
            k: self.asks.clone(),
            more: Ghost::assume_new(),
            known,
        }))
    }
}

/// The unit whose events ask nothing, asked by the facts of the case, of which its own events are
/// said to ask the first `known`.
fn asked_by_more(known: usize) -> Result<(), Refusal> {
    asked_in_turn(1, known, None, None).0
}

/// `units` such units one behind the other. `own`: this one's events ask for the facts of the case,
/// and nothing more is known of it. `unknown`: this one's ask for none of the pin's. What is said,
/// how often the further facts were asked for, and the steps.
fn asked_in_turn(
    units: usize,
    known: usize,
    own: Option<usize>,
    unknown: Option<usize>,
) -> (Result<(), Refusal>, usize, u64) {
    let x = case();
    let calls = std::sync::Arc::default();
    let facts = x.k.events[0].int_pre.clone();
    let told = Told {
        asks: x.k.clone(),
        known: facts[..known].to_vec(),
        silent: own,
        unknown,
        calls: std::sync::Arc::clone(&calls),
    };
    let asks_all = x.k.clone();
    let mut k = x.k;
    k.events[0].int_pre.clear();
    let unit = |u: usize| UnitData {
        contract: ContractIx(u64::from(own == Some(u))),
        binding: x.b.clone(),
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let plan = PlanData {
        units: (0..units).map(unit).collect(),
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: x.frame,
        captured: None,
        hints: vec![],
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
            kinds: x.kinds,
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
        contracts: vec![k, asks_all],
        plans: vec![plan],
    };
    let rows = (std::sync::Arc::new(x.nodes), std::sync::Arc::new(x.lens));
    let mut steps = 0;
    let said = check_static_bindings(
        &d,
        (&rows.0, &rows.1),
        told,
        &coral_plan_ir::each_part::Sequential,
        &mut steps,
    );
    (
        said,
        calls.load(std::sync::atomic::Ordering::Relaxed),
        steps,
    )
}

/// A pin finds its coordinate by words that an event of the unit itself knows. That they hold by
/// what another unit left is not enough: the core asks who of this unit reads them.
#[test]
fn a_pins_words_are_known_to_the_unit_itself() {
    assert_eq!(asked_by_more(13), Ok(()));
    // The facts on the first tokens, where the pin's words are, are nobody's of this unit.
    assert_eq!(
        asked_by_more(0),
        Err(Refusal::Failed {
            rule: Rule::Bindings,
            cause: CAUSE_PIN_UNKNOWN,
            site: Site {
                plan: Some(0),
                unit: Some(UnitIx(0)),
                contract: Some(ContractIx(0)),
                ..Site::none()
            },
            values: vec![],
        })
    );
}

/// **A plan's units of a kind that further facts were needed for are asked with them first.** The
/// first of them alone is asked in vain by its own.
#[test]
fn a_kind_that_needs_further_facts_is_asked_with_them_first() {
    let [one, two, three] = [1, 2, 3].map(|units| asked_in_turn(units, 13, None, None));
    assert_eq!([&one.0, &two.0, &three.0], [&Ok(()); 3]);
    assert_eq!([one.1, two.1, three.1], [1, 2, 3]);
    assert_eq!(three.2 - two.2, two.2 - one.2);
    assert!(
        two.2 - one.2 < one.2,
        "{} steps, then {}",
        one.2,
        two.2 - one.2
    );
}

/// That is a hint and no verdict: a unit of that kind of which nothing more is known is taken by
/// its own facts, and one that neither carries is refused for its cause, as if it stood alone.
#[test]
fn a_unit_behind_such_a_kind_is_judged_as_before() {
    assert_eq!(asked_in_turn(3, 13, Some(2), None).0, Ok(()));
    let refused = |units: usize| {
        let last = units - 1;
        match asked_in_turn(units, 13, None, Some(last)).0 {
            Err(Refusal::Failed {
                rule, cause, site, ..
            }) => (rule, cause, site.unit),
            other => panic!("{other:?}"),
        }
    };
    let unknown = |u| (Rule::Bindings, CAUSE_PIN_UNKNOWN, Some(UnitIx(u)));
    assert_eq!(refused(1), unknown(0));
    assert_eq!(refused(3), unknown(2));
}

/// Changes the one node of a base.
fn change(base: &mut ExpansionNodes, edit: impl FnOnce(&mut NodeData)) {
    if let Some(Some(node)) = base.subs.get(0) {
        let mut node = node.clone();
        edit(&mut node);
        base.subs = Places::of(vec![Some(node)], None);
    }
}
