//! The state after EACH token of a request's piece (`out_exact`): a step over proposed tokens, 8
//! requests of 1 to 4 tokens each, whose states after tokens `T[r] + j` go to the places
//! `to[4 r + j]` of one store. The old state stands at `from[r]`. Each planted fault is refused at
//! its own rule.
//!
//! STAND-IN: the contract is written here by hand, with the sizes and the facts of the kernel
//! library's gated delta over proposed tokens.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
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
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::*;
use coral_plan_units::owned_cells::STORED_ELSEWHERE;
use coral_plan_units::one_output::*;
use coral_plan_units::port_points::{PORT_POINTS, PORT_WRITTEN};
use coral_plan_units::unit::*;
use coral_plan_units::one_output::NOT_SHOWN;
use coral_spec::model::value::WordKindData;

/// Requests, the tokens of one, the tokens of all, and the places of the store: one that is
/// nobody's, and five a request.
const REQS: i64 = 8;
const STEP: i64 = 4;
const TOKENS: i64 = REQS * STEP;
const STORE: i64 = 1 + 5 * REQS;
/// The elements of a state, 32 heads of 128 by 128, of a token that comes in and of one that goes
/// out; the bytes of a state.
const LEN: i64 = 32 * 128 * 128;
const IN: i64 = 8_192;
const OUT: i64 = 4_096;
const WIDE: i64 = 4 * LEN;
/// Parameters: the tokens and the requests of the batch.
const N: u64 = 0;
const S: u64 = 1;
/// Buffers: the tokens that come in, the store, the tables, and the tokens that go out.
const INPUT: u64 = 0;
const STATES: u64 = 1;
const STARTS: u64 = 2;
const FROM: u64 = 3;
const TO: u64 = 4;
const HAS: u64 = 5;
const RESULT: u64 = 6;

fn lin(constant: i64, terms: Vec<(i64, u64)>) -> LinearData {
    LinearData {
        constant,
        terms: terms
            .into_iter()
            .map(|(k, d)| (k, VarData::Dim(d)))
            .collect(),
        stride_terms: vec![],
    }
}

fn c(constant: i64) -> LinearData {
    lin(constant, vec![])
}

fn count(k: i64, p: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(k, VarData::Param(ParamIx(p)))],
        stride_terms: vec![],
    }
}

fn word(table: u64, index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(table),
        index,
        kind: WordKindData::I32,
    }
}

/// Entry `d + more` of a table, for coordinate `d`.
fn entry(table: u64, more: i64, d: u64) -> WordData {
    word(table, lin(more, vec![(1, d)]))
}

/// Word `4 r + j` of the new places, for the pinned request.
fn place(j: i64) -> WordData {
    word(TO, lin(j, vec![(STEP, 3)]))
}

/// The same by a fact's two coordinates, the request and the token.
fn each() -> WordData {
    word(TO, lin(0, vec![(STEP, 0), (1, 1)]))
}

fn aff(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

fn one(constant: i64, k: i64, w: WordData) -> AffineData {
    aff(c(constant), vec![(k, w)])
}

fn all(bounds: Vec<LinearData>, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

/// `0 <= table[x] <= last` for the first `n` entries.
fn range(table: u64, n: i64, last: i64) -> Vec<AssertData> {
    let fact = |conclusion| all(vec![c(n)], vec![], conclusion);
    vec![
        fact(one(0, 1, entry(table, 0, 0))),
        fact(one(last, -1, entry(table, 0, 0))),
    ]
}

/// `T[r + 1] - T[r]` in the order that `T[r] < T[r + 1]` has it.
fn grown(linear: LinearData) -> AffineData {
    aff(
        linear,
        vec![(1, entry(STARTS, 1, 0)), (-1, entry(STARTS, 0, 0))],
    )
}

/// A request has at most `most` tokens.
fn at_most(most: i64) -> AssertData {
    all(
        vec![c(REQS)],
        vec![],
        aff(
            c(most),
            vec![(-1, entry(STARTS, 1, 0)), (1, entry(STARTS, 0, 0))],
        ),
    )
}

/// The facts on the tokens: each live request has one to four, and together they are the batch's.
fn starts() -> Vec<AssertData> {
    let at = |index| word(STARTS, index);
    vec![
        all(vec![c(REQS)], vec![], one(0, 1, entry(STARTS, 0, 0))),
        all(vec![c(REQS)], vec![], grown(c(0))),
        all(
            vec![c(REQS)],
            vec![],
            aff(count(1, N), vec![(-1, entry(STARTS, 1, 0))]),
        ),
        all(vec![count(1, S)], vec![], grown(c(-1))),
        all(vec![], vec![], one(0, -1, at(c(0)))),
        all(
            vec![],
            vec![],
            aff(count(-1, N), vec![(1, at(count(1, S)))]),
        ),
        at_most(STEP),
    ]
}

/// The box of a fact over the live requests and their four tokens.
fn tokens() -> Vec<LinearData> {
    vec![count(1, S), c(STEP)]
}

/// The place of a token that is there is 1 or more.
fn given() -> AssertData {
    all(
        tokens(),
        vec![grown(lin(-1, vec![(-1, 1)]))],
        one(-1, 1, each()),
    )
}

/// The places that are not 0 are all different: the one fact over all of them.
fn differ() -> AssertData {
    AssertData::Distinct {
        rank: 2,
        bounds: tokens(),
        guards: vec![one(-1, 1, each())],
        value: one(0, 1, each()),
    }
}

/// `t >= T[r]` and `t < T[r + 1]`.
fn own() -> Vec<AffineData> {
    vec![
        aff(lin(0, vec![(1, 0)]), vec![(-1, entry(STARTS, 0, 3))]),
        aff(lin(-1, vec![(-1, 0)]), vec![(1, entry(STARTS, 1, 3))]),
    ]
}

/// `t == T[r] + j`.
fn token_is(j: i64) -> Vec<AffineData> {
    vec![
        aff(lin(-j, vec![(1, 0)]), vec![(-1, entry(STARTS, 0, 3))]),
        aff(lin(j, vec![(-1, 0)]), vec![(1, entry(STARTS, 0, 3))]),
    ]
}

/// `t >= T[r + 1] - 1`.
fn last() -> AffineData {
    aff(lin(1, vec![(1, 0)]), vec![(-1, entry(STARTS, 1, 3))])
}

fn pin() -> Option<PinData> {
    Some(PinData {
        guards: own(),
        count: count(1, S),
    })
}

fn view(bounds: Vec<LinearData>, guards: Vec<AffineData>, cell: CellData, write: bool) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        write_units: if write { vec![cell.clone()] } else { vec![] },
        cells: vec![cell],
        codec: 0,
        lane: c(0),
    }
}

/// Element `e`, coordinate 2, of the state at the place that `w` names.
fn state_cell(w: WordData) -> CellData {
    CellData {
        buffer: BufferIx(STATES),
        offset: aff(lin(0, vec![(4, 2)]), vec![(WIDE, w)]),
        width: 4,
    }
}

/// The state at the place that `w` names, for each token and its request.
fn state(w: WordData, guards: Vec<AffineData>, write: bool) -> ViewData {
    view(
        vec![count(1, N), c(1), c(LEN), count(1, S)],
        guards,
        state_cell(w),
        write,
    )
}

/// What a launch writes of token `j`: for each request that has it.
fn write(j: i64) -> ViewData {
    let cell = state_cell(word(TO, lin(j, vec![(STEP, 0)])));
    view(
        vec![count(1, S), c(1), c(LEN)],
        vec![grown(c(-j - 1))],
        cell,
        true,
    )
}

/// `len` elements for each token.
fn plain(buffer: u64, len: i64, write: bool) -> ViewData {
    let offset = aff(lin(0, vec![(4 * len, 0), (4, 2)]), vec![]);
    view(
        vec![count(1, N), c(1), c(len)],
        vec![],
        CellData {
            buffer: BufferIx(buffer),
            offset,
            width: 4,
        },
        write,
    )
}

fn table(buffer: u64, n: i64) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(buffer),
        offset: aff(lin(0, vec![(4, 0)]), vec![]),
        width: 4,
    };
    view(vec![c(n), c(1), c(1)], vec![], cell, false)
}

fn target(base: u64, group: i64, index: AffineData, pin: Option<PinData>) -> TargetData {
    let element = aff(lin(0, vec![(1, 2)]), vec![]);
    TargetData {
        node: NodeIdData {
            base: NodeIx(base),
            sub: 0,
        },
        group: aff(c(group), vec![]),
        index,
        element,
        pin,
    }
}

/// The batch token, `more` after.
fn token(more: i64) -> AffineData {
    aff(lin(more, vec![(1, 0)]), vec![])
}

/// Output `j`: the state after token `T[r] + j`.
fn after(j: i64) -> OutputData {
    let live = token_is(j);
    let guards = [live.clone(), own()].concat();
    OutputData {
        view: state(place(j), guards, true),
        source: OperandData::Body(0),
        live,
        pin: pin(),
    }
}

struct Case {
    nodes: NodesData,
    kinds: Vec<OpKindData>,
    lens: LensData,
    frame: FrameData,
    k: ContractData,
    b: BindingData,
}

/// Node 1 is the state, computed at each token from the one of the step before and from node 0;
/// node 2 is what the token reads from it.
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
        starts(),
        range(FROM, REQS, STORE - 1),
        range(TO, TOKENS, STORE - 1),
        range(HAS, REQS, 1),
        vec![given(), differ()],
    ]
    .concat();
    let writes = (0..STEP)
        .map(write)
        .chain([plain(RESULT, OUT, true)])
        .collect();
    let reads = vec![
        table(STARTS, REQS + 1),
        table(FROM, REQS),
        table(TO, TOKENS),
        table(HAS, REQS),
    ];
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads,
        writes,
        int_pre,
        int_post: vec![],
    };
    let sizes = [
        4 * TOKENS * IN,
        STORE * WIDE,
        4 * (REQS + 1),
        4 * REQS,
        4 * TOKENS,
        4 * REQS,
        4 * TOKENS * OUT,
    ]
    .map(c)
    .to_vec();
    let has = one(-1, 1, entry(HAS, 0, 3));
    let from = vec![
        one(0, 1, entry(FROM, 0, 3)),
        one(STORE - 1, -1, entry(FROM, 0, 3)),
    ];
    let old = PortData {
        view: state(entry(FROM, 0, 3), [own(), vec![has], from].concat(), false),
        members: one(0, 1, entry(HAS, 0, 3)),
        zero: vec![],
        mirror: None,
        pin: pin(),
    };
    let tokens = PortData {
        view: plain(INPUT, IN, false),
        members: aff(c(1), vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let cont = aff(lin(-1, vec![(1, 0)]), vec![(-1, entry(STARTS, 0, 3))]);
    let args = vec![
        OperandData::Carry {
            init: 0,
            body: 0,
            cont,
        },
        OperandData::Input(1),
    ];
    let step = |len| BodyNodeData {
        op: 1,
        args: args.clone(),
        len: aff(c(len), vec![]),
    };
    let read = OutputData {
        view: plain(RESULT, OUT, true),
        source: OperandData::Body(1),
        live: vec![],
        pin: None,
    };
    let new = |_| target(1, -2, token(0), pin());
    Case {
        nodes: NodesData {
            expansions: vec![
                node(0, vec![]),
                node(1, vec![before.clone(), input.clone()]),
                node(1, vec![before, input]),
            ],
        },
        kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
        lens: LensData {
            expansion_lens: [IN, LEN, OUT]
                .map(|n| ExpansionLens {
                    subs: Places::of(vec![n as u64], 0),
                })
                .into(),
        },
        frame: FrameData {
            params: vec![(1, TOKENS), (1, REQS)],
            allocs: vec![AllocData {
                device: 0,
                tiles: sizes,
            }],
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
            items: aff(count(1, N), vec![]),
            inputs: vec![old, tokens],
            body: vec![step(LEN), step(OUT)],
            outputs: (0..STEP).map(after).chain([read]).collect(),
        },
        b: BindingData {
            body_nodes: vec![source(1), source(2)],
            item_group: aff(c(-2), vec![]),
            item_index: token(0),
            inputs: vec![
                target(1, -3, one(0, 1, entry(STARTS, 0, 3)), pin()),
                target(0, -2, token(0), None),
            ],
            outputs: (0..STEP)
                .map(new)
                .chain([target(2, -2, token(0), None)])
                .collect(),
        },
    }
}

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

fn failed(cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    Err(Refusal::Failed {
        rule: Rule::Bindings,
        cause,
        site: Site::none(),
        values,
    })
}

/// Each edit is refused for its cause at the output it names.
fn at_output(table: &[(&str, Edit, &'static str, i64)]) {
    for (what, edit, cause, o) in table {
        assert_eq!(run(edit), failed(cause, vec![*o]), "{what}");
    }
}

fn pre(x: &mut Case) -> &mut Vec<AssertData> {
    &mut x.k.events[0].int_pre
}

/// The live terms of output `o`, in both places where they stand.
fn live(x: &mut Case, o: usize, new: Vec<AffineData>) {
    let y = &mut x.k.outputs[o];
    y.view.guards = [new.clone(), own()].concat();
    y.live = new;
}

/// The word that names the place of output `o`.
fn named(x: &mut Case, o: usize) -> &mut WordData {
    &mut x.k.outputs[o].view.write_units[0].offset.words[0].1
}

#[test]
fn a_unit_that_keeps_the_state_after_each_token_passes() {
    assert_eq!(run(|_| {}), Ok(()));
}

/// Output `j` stores where the request has a token `j`: its token is `T[r] + j`, and the pin holds
/// that one below `T[r + 1]`.
#[test]
fn a_state_of_a_token_that_a_request_may_not_have_is_refused() {
    at_output(&[
        (
            "no guard that the request has the token",
            |x| drop(x.k.outputs[2].view.guards.remove(3)),
            PIN_NOT_THE_VIEWS,
            2,
        ),
        (
            "the guard of the token behind",
            |x| x.k.outputs[2].view.guards[3].linear.constant = -2,
            PIN_NOT_THE_VIEWS,
            2,
        ),
        (
            "one more guard",
            |x| {
                x.k.outputs[2]
                    .view
                    .guards
                    .push(one(-1, 1, entry(HAS, 0, 3)))
            },
            NOT_SHOWN,
            2,
        ),
        (
            "the token and all behind it",
            |x| live(x, 2, token_is(2)[..1].to_vec()),
            ELEMENTS_MEET,
            2,
        ),
        (
            "the token and all before it",
            |x| live(x, 2, token_is(2)[1..].to_vec()),
            ELEMENTS_MEET,
            2,
        ),
        (
            "no token",
            |x| x.k.outputs[2].live.clear(),
            PIN_NOT_THE_VIEWS,
            2,
        ),
    ]);
}

/// Token `j` and word `j` go together, in one table with four words a request.
#[test]
fn a_state_at_the_place_of_another_token_is_refused() {
    at_output(&[
        // The fifth word of a request is the next one's first, and that of the last request lies
        // after the table.
        (
            "a fifth token and word",
            |x| x.k.outputs[3] = after(4),
            OUT_OFFSET,
            3,
        ),
        (
            "three words a request",
            |x| (0..4).for_each(|o| named(x, o).index.terms[0].0 = 3),
            STORED_ELSEWHERE,
            0,
        ),
    ]);
    // Each of the two passes by itself.
    let twice = |x: &mut Case| x.k.outputs[1] = x.k.outputs[0].clone();
    assert_eq!(
        run(twice),
        failed(OUTPUTS_TOUCH, vec![0, 1]),
        "two outputs of one token"
    );
}

/// The check asks where a state goes and whose it is by its name, not which tokens a unit ought to
/// keep: an output that stores fewer states, none, or the state of another token under that token's
/// own name keeps its places apart, and passes.
#[test]
fn an_output_that_keeps_other_states_passes() {
    let cases: &[(&str, Edit)] = &[
        ("the token behind, at this one's place", |x| {
            live(x, 1, token_is(2))
        }),
        ("a fifth token, which no request has", |x| {
            live(x, 3, token_is(4))
        }),
        ("the last token beside each token", |x| {
            live(x, 0, vec![last()])
        }),
        (
            "requests of five tokens, and the state after the fifth unclaimed",
            |x| pre(x)[6] = at_most(5),
        ),
        ("requests of any number of tokens", |x| {
            drop(pre(x).remove(6))
        }),
        ("a state before three tokens alone", |x| {
            parted(x);
            live(x, 1, [token_is(1), vec![short(3, 3)]].concat())
        }),
        ("the fourth token of a short request", |x| {
            parted(x);
            live(x, 3, [token_is(3), vec![short(STEP, 3)]].concat())
        }),
        (
            "the kept token may be the last one: one state in two places",
            |x| {
                without(x, 2);
                pre(x).push(all(
                    vec![count(1, S)],
                    vec![],
                    aff(c(0), vec![(1, entry(STARTS, 1, 0)), (-1, entry(CUT, 1, 0))]),
                ));
            },
        ),
    ];
    for (what, edit) in cases {
        assert_eq!(run(edit), Ok(()), "{what}");
    }
}

/// The contract says too that a word of 1 or more is of a token that is there. The check does not
/// lean on it: with that fact and without it the unit passes, since the one fact that the places
/// differ speaks of every word of 1 or more.
#[test]
fn the_word_of_a_missing_token_is_not_asked_for() {
    let none = all(
        tokens(),
        vec![one(-1, 1, each())],
        grown(lin(-1, vec![(-1, 1)])),
    );
    assert_eq!(run(|x| pre(x).push(none)), Ok(()));
}

/// The state after token `T[r] + j` has the name of that batch token.
#[test]
fn a_state_named_by_the_token_behind_is_refused() {
    assert_eq!(
        run(|x| x.b.outputs[1].index = token(1)),
        failed(SHAPE, vec![])
    );
    let by_start = |x: &mut Case| x.b.outputs[1].index = one(2, 1, entry(STARTS, 0, 3));
    assert_eq!(run(by_start), failed(SHAPE, vec![]));
}

/// The facts are the first event's: 6 is that a request has four tokens at most, the last two are
/// `given` and `differ`.
#[test]
fn places_that_no_fact_keeps_apart_are_refused() {
    at_output(&[
        (
            "no fact that the places differ",
            |x| drop(pre(x).pop()),
            ELEMENTS_MEET,
            0,
        ),
        (
            "a token that is there may have no place",
            |x| {
                let n = pre(x).len();
                pre(x).remove(n - 2);
            },
            ELEMENTS_MEET,
            0,
        ),
        (
            "a place past the store",
            |x| {
                // Without the launch's writes, which would leave the store too and be refused
                // before.
                x.k.events[0].writes.clear();
                pre(x)[10] = range(TO, TOKENS, STORE).remove(1);
            },
            OUT_OFFSET,
            0,
        ),
    ]);
    // Each output keeps its own places apart, and the two are not.
    let apart: Edit = |x| {
        pre(x).pop();
        pre(x).extend((0..STEP).map(|j| {
            let w = word(TO, lin(j, vec![(STEP, 0)]));
            AssertData::Distinct {
                rank: 1,
                bounds: vec![count(1, S)],
                guards: vec![],
                value: one(0, 1, w),
            }
        }));
    };
    assert_eq!(
        run(apart),
        failed(OUTPUTS_TOUCH, vec![0, 1]),
        "a fact for each token by itself"
    );
    // A launch that may write after the store may write the tables too, by which the old state is
    // found.
    let site = Site {
        port: Some(0),
        ..Site::none()
    };
    let behind = run(|x| pre(x)[10] = range(TO, TOKENS, STORE).remove(1));
    assert_eq!(
        behind,
        Err(Refusal::Failed {
            rule: Rule::Bindings,
            cause: PORT_WRITTEN,
            site,
            values: vec![]
        })
    );
}

/// A port may ask for the old state of every request, one that begins with this piece too: its
/// points are then one for each element. That the count is the number of earlier states that the
/// graph has is the premise on names (`invocation_names_ok`). A count of one beside a guard that
/// drops the element of a request without a flag is refused here.
#[test]
fn a_count_that_the_guard_does_not_keep_is_refused() {
    let always = |x: &mut Case| x.k.inputs[0].members = aff(c(1), vec![]);
    let site = Site {
        port: Some(0),
        ..Site::none()
    };
    assert_eq!(
        run(always),
        Err(Refusal::Failed {
            rule: Rule::Bindings,
            cause: PORT_POINTS,
            site,
            values: vec![]
        })
    );
    let both = |x: &mut Case| {
        always(x);
        x.k.inputs[0].view.guards.remove(2);
    };
    assert_eq!(run(both), Ok(()));
}

/// The same unit with two tokens a request at most, one told word and one proposed token: two words
/// a request, two outputs, two writes.
fn two_words(x: &mut Case) {
    let halved = |w: &mut WordData| {
        if w.buffer.0 == TO {
            w.index
                .terms
                .iter_mut()
                .filter(|(k, _)| *k == STEP)
                .for_each(|(k, _)| *k = 2);
        }
    };
    let event = &mut x.k.events[0];
    event.writes.drain(2..STEP as usize);
    event
        .writes
        .iter_mut()
        .flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units))
        .for_each(|c| {
            c.offset.words.iter_mut().for_each(|(_, w)| halved(w));
        });
    event.reads[2] = table(TO, 2 * REQS);
    let n = event.int_pre.len();
    for a in &mut event.int_pre[n - 2..] {
        if let AssertData::AllHold {
            bounds,
            guards,
            conclusion: t,
            ..
        }
        | AssertData::Distinct {
            bounds,
            guards,
            value: t,
            ..
        } = a
        {
            bounds[1] = c(2);
            guards
                .iter_mut()
                .chain([t])
                .flat_map(|a| &mut a.words)
                .for_each(|(_, w)| halved(w));
        }
    }
    event.int_pre[6] = at_most(2);
    event.int_pre.splice(9..11, range(TO, 2 * REQS, STORE - 1));
    x.k.outputs.drain(2..STEP as usize);
    x.b.outputs.drain(2..STEP as usize);
    for v in x.k.outputs.iter_mut().map(|o| &mut o.view) {
        v.cells
            .iter_mut()
            .chain(&mut v.write_units)
            .flat_map(|c| &mut c.offset.words)
            .for_each(|(_, w)| halved(w));
    }
}

/// How many states a unit keeps of a request is a number of the contract: two words a request pass
/// by the same rule.
#[test]
fn a_unit_with_two_words_a_request_passes() {
    assert_eq!(run(two_words), Ok(()));
    let third = |x: &mut Case| {
        two_words(x);
        pre(x)[6] = at_most(3);
    };
    // The state after the third is claimed by nobody, and the two that are have their places.
    assert_eq!(run(third), Ok(()));
}

// ---------------------------------------------------------------- Prompts beside proposed tokens
/// `T[r] + keeps * has[r] - T[r + 1]`, for the request by coordinate `d`: it has a state before it
/// and at most `keeps` tokens.
fn short(keeps: i64, d: u64) -> AffineData {
    aff(
        c(0),
        vec![
            (1, entry(STARTS, 0, d)),
            (keeps, entry(HAS, 0, d)),
            (-1, entry(STARTS, 1, d)),
        ],
    )
}

/// `short` by a word that a launch reads and no fact calls 0 or more: where the request behind
/// starts.
fn short_by_a_start() -> AffineData {
    let mut term = short(STEP, 3);
    term.words[1].1 = entry(STARTS, 1, 3);
    term
}

/// `T[r + 1] - T[r] - (keeps - 1) * has[r] - 1`: it leaves the state after its last token by its
/// last word.
fn ends(keeps: i64, d: u64) -> AffineData {
    aff(
        c(-1),
        vec![
            (1, entry(STARTS, 1, d)),
            (-1, entry(STARTS, 0, d)),
            (1 - keeps, entry(HAS, 0, d)),
        ],
    )
}

/// The live terms of output `j`: token `j` of a short request, or the last token of any that has
/// more than three behind a state, or none before it.
fn parted_live(j: i64) -> Vec<AffineData> {
    if j < STEP - 1 {
        [token_is(j), vec![short(STEP, 3)]].concat()
    } else {
        vec![last(), ends(STEP, 3)]
    }
}

/// The step takes a piece of a prompt, of any number of tokens, beside requests of at most four
/// tokens with a state before them.
fn parted(x: &mut Case) {
    (0..STEP).for_each(|j| live(x, j as usize, parted_live(j)));
    for (j, w) in (0..).zip(&mut x.k.events[0].writes[..STEP as usize]) {
        w.guards = if j < STEP - 1 {
            vec![grown(c(-j - 1)), short(STEP, 0)]
        } else {
            vec![ends(STEP, 0)]
        };
    }
    let facts = pre(x);
    let differ = facts.pop().expect("the places differ");
    // The place of every token, and how many tokens a request has.
    facts.pop();
    facts.remove(6);
    let there = grown(lin(-1, vec![(-1, 1)]));
    facts.push(all(
        vec![count(1, S), c(STEP - 1)],
        vec![there, short(STEP, 0)],
        one(-1, 1, each()),
    ));
    let last_word = word(TO, lin(STEP - 1, vec![(STEP, 0)]));
    facts.push(all(
        vec![count(1, S)],
        vec![ends(STEP, 0)],
        one(-1, 1, last_word),
    ));
    facts.push(differ);
}

/// The facts of `parted` on the places, from the end: they differ, the last one is named, and the
/// others are.
fn from_end(x: &mut Case, behind: usize) -> &mut AssertData {
    let n = pre(x).len();
    &mut pre(x)[n - 1 - behind]
}

#[test]
fn a_unit_that_keeps_the_state_after_each_token_of_some_requests_and_after_the_last_of_others_passes(
) {
    assert_eq!(run(parted), Ok(()));
}

/// An output for some requests says for which by the request's own words, and its fact covers just
/// those.
#[test]
fn a_state_of_some_requests_is_refused_where_its_condition_or_its_fact_is_another() {
    let cases: &[(&str, Edit, &'static str, i64)] = &[
        (
            "token 0 of every request",
            |x| live(x, 0, token_is(0)),
            ELEMENTS_MEET,
            0,
        ),
        (
            "the last token of every request",
            |x| live(x, 3, vec![last()]),
            ELEMENTS_MEET,
            3,
        ),
        (
            "the last token of requests of more than two",
            |x| live(x, 3, vec![last(), ends(3, 3)]),
            ELEMENTS_MEET,
            3,
        ),
        (
            "requests of one token more",
            |x| x.k.outputs[2].live[2].linear.constant = 1,
            LIVE_NOT_FIRST,
            2,
        ),
        (
            "the request behind",
            |x| x.k.outputs[2].live[2].words[1].1 = entry(HAS, 1, 3),
            LIVE_NOT_FIRST,
            2,
        ),
        (
            "token 1 at the place of token 0",
            |x| *named(x, 1) = place(0),
            STORED_ELSEWHERE,
            1,
        ),
        (
            "the last token at the place of token 0",
            |x| *named(x, 3) = place(0),
            STORED_ELSEWHERE,
            3,
        ),
        (
            "no fact that the places differ",
            |x| drop(pre(x).pop()),
            ELEMENTS_MEET,
            0,
        ),
        (
            "a word that no fact calls 0 or more",
            |x| live(x, 0, [token_is(0), vec![short_by_a_start()]].concat()),
            ELEMENTS_MEET,
            0,
        ),
        (
            "no fact on the last place",
            |x| *from_end(x, 1) = at_most(STEP),
            ELEMENTS_MEET,
            3,
        ),
        (
            "no fact on the places before it",
            |x| *from_end(x, 2) = at_most(STEP),
            ELEMENTS_MEET,
            0,
        ),
    ];
    for (what, edit, cause, o) in cases {
        let both = |x: &mut Case| {
            parted(x);
            edit(x);
        };
        assert_eq!(run(both), failed(cause, vec![*o]), "{what}");
    }
}

/// The places before the last are said for the tokens of short requests alone. A fact with fewer of
/// them, or one that says less, does not do.
#[test]
fn a_fact_on_the_places_covers_every_token_that_is_not_the_last() {
    for (what, edit) in [
        (
            "two places",
            (|x| bounds(from_end(x, 2))[1] = c(STEP - 2)) as Edit,
        ),
        ("a fact for one request", |x| {
            bounds(from_end(x, 1))[0] = c(1)
        }),
    ] {
        let both = |x: &mut Case| {
            parted(x);
            edit(x);
        };
        assert!(
            matches!(
                run(both),
                Err(Refusal::Failed {
                    rule: Rule::Bindings,
                    cause: ELEMENTS_MEET,
                    ..
                })
            ),
            "{what}"
        );
    }
}

fn bounds(a: &mut AssertData) -> &mut Vec<LinearData> {
    match a {
        AssertData::AllHold { bounds, .. } | AssertData::Distinct { bounds, .. } => bounds,
        _ => panic!("a fact over a box"),
    }
}

/// The table that names the token in front of which a state is kept, one entry after the requests.
const CUT: u64 = 7;

/// Word `r` of a table of places with two parts, the kept states' in front: by a fact's
/// coordinates, the request and the part.
fn parts() -> WordData {
    word(TO, lin(0, vec![(1, 0), (REQS, 1)]))
}

/// `t + 1 == C[r + 1]`.
fn in_front() -> Vec<AffineData> {
    vec![
        aff(lin(1, vec![(1, 0)]), vec![(-1, entry(CUT, 1, 3))]),
        aff(lin(-1, vec![(-1, 0)]), vec![(1, entry(CUT, 1, 3))]),
    ]
}

/// `T[r] < C[r + 1]`: a token of the piece lies in front of the table's.
fn some_front() -> AffineData {
    aff(
        c(-1),
        vec![(1, entry(CUT, 1, 0)), (-1, entry(STARTS, 0, 0))],
    )
}

/// The facts on the kept states: 0 is that the word of one names a place, 1 that of every last
/// state, 2 that a token stands behind, 3 that all places differ.
fn keeping() -> Vec<AssertData> {
    let live = || vec![count(1, S)];
    let differ = AssertData::Distinct {
        rank: 2,
        bounds: vec![count(1, S), c(2)],
        guards: vec![one(-1, 1, parts())],
        value: one(0, 1, parts()),
    };
    vec![
        all(live(), vec![some_front()], one(-1, 1, entry(TO, 0, 0))),
        all(live(), vec![], one(-1, 1, entry(TO, REQS, 0))),
        all(
            live(),
            vec![],
            aff(
                c(-1),
                vec![(1, entry(STARTS, 1, 0)), (-1, entry(CUT, 1, 0))],
            ),
        ),
        differ,
    ]
}

/// The state that `live` tells, at the place that word `more` of the pinned request names.
fn left(live: Vec<AffineData>, more: i64) -> OutputData {
    let guards = [live.clone(), own()].concat();
    OutputData {
        view: state(entry(TO, more, 3), guards, true),
        source: OperandData::Body(0),
        live,
        pin: pin(),
    }
}

/// The unit that keeps two states of a request, the one in front of the table's token (output 0)
/// and the last (output 1).
fn keeps(x: &mut Case) {
    x.frame.allocs[0].tiles.push(c(4 * (REQS + 1)));
    x.frame.buffers.push(BufferData {
        alloc: 0,
        first: CUT,
        count: 1,
    });
    let write = |more, guard| {
        let cell = state_cell(entry(TO, more, 0));
        view(vec![count(1, S), c(1), c(LEN)], vec![guard], cell, true)
    };
    let event = &mut x.k.events[0];
    event.writes.splice(
        ..STEP as usize,
        [write(0, some_front()), write(REQS, grown(c(-1)))],
    );
    event.reads[2] = table(TO, 2 * REQS);
    event.reads.push(table(CUT, REQS + 1));
    let n = event.int_pre.len();
    event.int_pre.splice(n - 2.., keeping());
    event.int_pre.splice(9..11, range(TO, 2 * REQS, STORE - 1));
    x.k.outputs.splice(
        ..STEP as usize,
        [left(in_front(), 0), left(vec![last()], REQS)],
    );
    x.b.outputs.drain(2..STEP as usize);
}

/// Fact `i` of [`keeping`] goes.
fn without(x: &mut Case, i: usize) {
    keeps(x);
    let n = pre(x).len();
    pre(x).remove(n - 4 + i);
}

#[test]
fn a_unit_that_keeps_a_state_on_the_way_passes() {
    assert_eq!(run(keeps), Ok(()));
    let other_way = |x: &mut Case| {
        keeps(x);
        x.k.outputs.swap(0, 1);
    };
    assert_eq!(run(other_way), Ok(()), "the last state first");
}

/// The four facts, each at the output that needs it, a weaker one on the token, and one for each
/// part in the place of the one for both.
#[test]
fn a_kept_state_that_no_fact_keeps_apart_is_refused() {
    at_output(&[
        (
            "a kept state may have no place",
            |x| without(x, 0),
            ELEMENTS_MEET,
            0,
        ),
        (
            "a last state may have no place",
            |x| without(x, 1),
            ELEMENTS_MEET,
            1,
        ),
        (
            "no fact on the table that names the token",
            |x| without(x, 2),
            OUT_OFFSET,
            0,
        ),
        (
            "no fact that the places differ",
            |x| without(x, 3),
            ELEMENTS_MEET,
            0,
        ),
    ]);
    // Each output keeps its own places apart, and the two are not.
    let apart: Edit = |x| {
        without(x, 3);
        pre(x).extend([0, REQS].map(|at| AssertData::Distinct {
            rank: 1,
            bounds: vec![count(1, S)],
            guards: vec![],
            value: one(0, 1, entry(TO, at, 0)),
        }));
    };
    assert_eq!(
        run(apart),
        failed(OUTPUTS_TOUCH, vec![0, 1]),
        "a fact for each part by itself"
    );
}

/// The token is the one in front of the table's, and its word the request's first.
#[test]
fn a_kept_state_of_another_token_or_place_is_refused() {
    at_output(&[
        (
            "the token of the table itself",
            |x| {
                keeps(x);
                let mut term = in_front();
                term[0].linear.constant = 0;
                term[1].linear.constant = 0;
                live(x, 0, term);
            },
            ELEMENTS_MEET,
            0,
        ),
        (
            "the token and all behind it, by another table than the first tokens",
            |x| {
                keeps(x);
                live(x, 0, in_front()[..1].to_vec());
            },
            ELEMENTS_MEET,
            0,
        ),
        (
            "the two places exchanged",
            |x| {
                keeps(x);
                named(x, 0).index.constant = REQS;
                named(x, 1).index.constant = 0;
            },
            STORED_ELSEWHERE,
            0,
        ),
        (
            "both at the last state's place",
            |x| {
                keeps(x);
                named(x, 0).index.constant = REQS;
            },
            STORED_ELSEWHERE,
            0,
        ),
    ]);
    let twice = |x: &mut Case| {
        keeps(x);
        x.k.outputs[1] = x.k.outputs[0].clone();
    };
    assert_eq!(
        run(twice),
        failed(OUTPUTS_TOUCH, vec![0, 1]),
        "one state kept twice in one place"
    );
}

/// `1 <= to[more + r]`, of the pinned request: the word that names a place, as a guard.
fn named_place(more: i64) -> AffineData {
    aff(c(-1), vec![(1, entry(TO, more, 3))])
}

/// The kept state's view may have its own place's word as a guard after all others: a write's
/// condition stands there too. A guard that no fact gives is refused.
#[test]
fn the_kept_states_own_place_may_be_a_guard() {
    let guarded = |x: &mut Case| {
        keeps(x);
        x.k.outputs[0].view.guards.push(named_place(0));
    };
    assert_eq!(run(guarded), Ok(()));
    // A guard that a fact gives for every request takes no point away: the last state's word, at
    // either output, and the own word twice.
    let given: [(&str, Edit); 3] = [
        ("the last state's word at the kept one", |x| {
            keeps(x);
            x.k.outputs[0].view.guards.push(named_place(REQS));
        }),
        ("the last state by its own word", |x| {
            keeps(x);
            x.k.outputs[1].view.guards.push(named_place(REQS));
        }),
        ("the guard twice", |x| {
            keeps(x);
            let more = [named_place(0), named_place(0)];
            x.k.outputs[0].view.guards.extend(more);
        }),
    ];
    for (what, edit) in given {
        assert_eq!(run(edit), Ok(()), "{what}");
    }
    at_output(&[
        (
            "a place from the third on",
            |x| {
                keeps(x);
                x.k.outputs[0]
                    .view
                    .guards
                    .push(aff(c(-2), vec![(1, entry(TO, 0, 3))]));
            },
            NOT_SHOWN,
            0,
        ),
        (
            "the guard, and no fact that the word names a place",
            |x| {
                without(x, 0);
                x.k.outputs[0].view.guards.push(named_place(0));
            },
            NOT_SHOWN,
            0,
        ),
    ]);
}
