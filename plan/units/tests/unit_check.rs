//! The static check of one unit on small plain units: what passes, each refusal with its cause, and
//! the cost.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_units::one_output::*;
use coral_plan_units::owned_cells::STORED_ELSEWHERE;
use coral_plan_units::unit::*;
use coral_plan_units::port_points::*;
use coral_plan_units::one_output::NOT_SHOWN;
use coral_spec::model::value::WordKindData;

/// Elements in a value, tokens a batch may have, and tokens a buffer holds.
const E: i64 = 4;
const TOKENS: i64 = 8;
const POOL: i64 = 32;
/// Parameters: the batch's tokens (1 to `TOKENS`), and the first token a key/value write fills (0
/// to `POOL - TOKENS`).
const N: u64 = 0;
const START: u64 = 1;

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

fn tokens() -> Vec<(i64, VarData)> {
    vec![(1, par(N))]
}

/// Values of `len` 4-byte elements, one member a token, tokens of `stride` bytes from byte `at` of
/// `buffer`.
fn view(buffer: u64, len: i64, stride: i64, at: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(buffer),
        offset: aff(at, vec![(stride, dim(0)), (4, dim(2))]),
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![lin(0, tokens()), lin(1, vec![]), lin(len, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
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

/// Node `base` at the token's key (-2, token).
fn target(base: u64) -> TargetData {
    TargetData {
        node: id(base),
        group: aff(-2, vec![]),
        index: aff(0, vec![(1, dim(0))]),
        element: aff(0, vec![(1, dim(2))]),
        pin: None,
    }
}

fn port(base: u64) -> PortData {
    PortData {
        view: view(base, E, 4 * E, 0),
        members: aff(1, vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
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

/// A unit and what it is checked against.
struct Case {
    nodes: NodesData,
    kinds: Vec<OpKindData>,
    lens: LensData,
    frame: FrameData,
    k: ContractData,
    b: BindingData,
}

impl Case {
    fn run(&self, steps: &mut u64) -> Result<(), Refusal> {
        let t = UnitTables {
            nodes: &self.nodes,
            kinds: &self.kinds,
            lens: &self.lens,
            frame: &self.frame,
        };
        check_unit(
            &t,
            &self.k,
            &self.b,
            Site::none(),
            &mut StartAnswers::new(),
            steps,
        )
    }
}

/// Node 0 is a client input; nodes 1 to `m` each read it, are computed by one kernel, and go to
/// buffers 1 to `m`.
fn fan(m: u64) -> Case {
    let input = || InputData {
        source: id(0),
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    let node = |op, inputs| ExpansionNodes {
        subs: Places::of(vec![Some(NodeData { op, inputs })], None),
    };
    let mut nodes = vec![node(0, vec![])];
    nodes.extend((0..m).map(|_| node(1, vec![input()])));
    let event = EventData {
        launches: vec![launch(0)],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let body = |_| BodyNodeData {
        op: 1,
        args: vec![OperandData::Input(0)],
        len: aff(E, vec![]),
    };
    Case {
        nodes: NodesData { expansions: nodes },
        kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
        lens: LensData {
            expansion_lens: (0..=m)
                .map(|_| ExpansionLens {
                    subs: Places::of(vec![E as u64], 0),
                })
                .collect(),
        },
        frame: FrameData {
            params: vec![(1, TOKENS), (0, POOL - TOKENS)],
            allocs: vec![AllocData {
                device: 0,
                tiles: (0..=m).map(|_| lin(4 * E * POOL, vec![])).collect(),
            }],
            buffers: (0..=m)
                .map(|b| BufferData {
                    alloc: 0,
                    first: b,
                    count: 1,
                })
                .collect(),
        },
        k: ContractData {
            events: vec![event],
            items: aff(0, tokens()),
            inputs: vec![port(0)],
            body: (0..m).map(body).collect(),
            outputs: (0..m)
                .map(|o| output(view(o + 1, E, 4 * E, 0), OperandData::Body(o)))
                .collect(),
        },
        b: BindingData {
            body_nodes: (1..=m).map(id).collect(),
            item_group: aff(-2, vec![]),
            item_index: aff(0, vec![(1, dim(0))]),
            inputs: vec![target(0)],
            outputs: (1..=m).map(target).collect(),
        },
    }
}

/// The one-output unit after `edit`.
fn with(edit: impl FnOnce(&mut Case)) -> Result<(), Refusal> {
    let mut c = fan(1);
    edit(&mut c);
    c.run(&mut 0)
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

fn unsupported(feature: &'static str) -> Result<(), Refusal> {
    Err(Refusal::Unsupported(feature))
}

/// Two outputs of `widths` elements in one buffer, the second from byte `at` of each token of
/// `stride` bytes.
fn columns(stride: i64, at: i64) -> Result<(), Refusal> {
    let mut c = fan(2);
    c.k.outputs[0].view = view(1, E, stride, 0);
    c.k.outputs[1].view = view(1, E, stride, at);
    c.run(&mut 0)
}

/// Two outputs of one buffer, one behind the other: tokens of `stride` bytes from byte 0 and from
/// byte `at` on, and as many tokens as the frame says, `most` of them at the most.
fn blocks(most: i64, stride: i64, at: i64) -> Result<(), Refusal> {
    let mut c = fan(2);
    c.frame.params[N as usize].1 = most;
    c.k.outputs[0].view = view(1, E, stride, 0);
    c.k.outputs[1].view = view(1, E, stride, at);
    c.run(&mut 0)
}

/// **Two outputs may lie one behind the other in one buffer, as the copies that a gather leaves
/// do.** They are held apart at the most tokens that the frame allows, and by what a token holds,
/// not by its stride alone.
#[test]
fn outputs_one_behind_the_other_are_apart() {
    let stride = 4 * E;
    let touch = || failed(OUTPUTS_TOUCH, None, vec![0, 1]);
    assert_eq!(blocks(TOKENS, stride, TOKENS * stride), Ok(()));
    // Tokens between the two that nobody writes, and the second in front of the first.
    assert_eq!(blocks(TOKENS, stride, (TOKENS + 3) * stride), Ok(()));
    let mut c = fan(2);
    c.k.outputs[0].view = view(1, E, stride, TOKENS * stride);
    c.k.outputs[1].view = view(1, E, stride, 0);
    assert_eq!(c.run(&mut 0), Ok(()));
    // They meet in one token, and only in the largest step of the frame: a step of one token fewer
    // writes nothing twice.
    assert_eq!(blocks(TOKENS, stride, (TOKENS - 1) * stride), touch());
    assert_eq!(blocks(TOKENS - 1, stride, (TOKENS - 1) * stride), Ok(()));
    // The same two blocks in a frame that allows a token more.
    assert_eq!(blocks(TOKENS + 1, stride, TOKENS * stride), touch());
    // The last token's own bytes count: the second begins inside them, one element early, though
    // its token is another by the stride.
    assert_eq!(blocks(TOKENS, stride, TOKENS * stride - 4), touch());
    // Tokens further apart than they are long: the second's fit into the first's gaps, and that is
    // the column rule's to say.
    assert_eq!(blocks(TOKENS, 2 * stride, stride), Ok(()));
    assert_eq!(blocks(TOKENS, 2 * stride, stride - 4), touch());
}

/// A second block that begins where the first ends, by the same parameter, is apart from it in
/// every step; one that begins a token earlier meets it in every step.
#[test]
fn a_block_may_begin_where_a_parameter_says() {
    let from = |back: i64| {
        let mut c = fan(2);
        c.k.outputs[0].view = view(1, E, 4 * E, 0);
        c.k.outputs[1].view = view(1, E, 4 * E, -back * 4 * E);
        c.k.outputs[1].view.write_units[0]
            .offset
            .linear
            .terms
            .push((4 * E, par(N)));
        c.k.outputs[1].view.cells[0]
            .offset
            .linear
            .terms
            .push((4 * E, par(N)));
        c.run(&mut 0)
    };
    assert_eq!(from(0), Ok(()));
    assert_eq!(from(1), failed(OUTPUTS_TOUCH, None, vec![0, 1]));
}

/// **Two parameters of their own**: how many tokens there are, and where the second block begins.
/// With both at their largest the blocks are apart; with many tokens and an early beginning they
/// meet, and the frame allows it.
#[test]
fn blocks_by_two_parameters_are_judged_at_every_pair() {
    let begins = |least: i64| {
        let mut c = fan(2);
        c.frame.params[START as usize].0 = least;
        c.k.outputs[0].view = view(1, E, 4 * E, 0);
        c.k.outputs[1].view = view(1, E, 4 * E, 0);
        c.k.outputs[1].view.write_units[0]
            .offset
            .linear
            .terms
            .push((4 * E, par(START)));
        c.k.outputs[1].view.cells[0]
            .offset
            .linear
            .terms
            .push((4 * E, par(START)));
        c.run(&mut 0)
    };
    assert_eq!(begins(TOKENS), Ok(()));
    assert_eq!(begins(TOKENS - 1), failed(OUTPUTS_TOUCH, None, vec![0, 1]));
    assert_eq!(begins(0), failed(OUTPUTS_TOUCH, None, vec![0, 1]));
}

fn word() -> (i64, WordData) {
    (
        1,
        WordData {
            buffer: BufferIx(0),
            index: lin(0, vec![]),
            kind: WordKindData::U32,
        },
    )
}

/// The output's values from token `START` on.
fn from_start(c: &mut Case) {
    let v = &mut c.k.outputs[0].view;
    for x in v.cells.iter_mut().chain(&mut v.write_units) {
        x.offset.linear.terms.push((4 * E, par(START)));
    }
}

#[test]
fn plain_units_pass() {
    assert_eq!(with(|_| {}), Ok(()));
    // The head of a step that may emit nothing: its items, the picks, may number 0.
    assert_eq!(with(|c| c.frame.params[N as usize].0 = 0), Ok(()));
    // The key/value write of a prefill step: tokens from the runtime START.
    assert_eq!(with(from_start), Ok(()));
    // A key/value read: every token so far of a request, members 0 to START + token.
    let read = |c: &mut Case| {
        let p = &mut c.k.inputs[0];
        p.members = aff(1, vec![(1, par(START)), (1, dim(0))]);
        p.view.bounds[1] = lin(1, vec![(1, par(START)), (1, dim(0))]);
        p.view.cells[0].offset = aff(0, vec![(4 * E, dim(1)), (4, dim(2))]);
    };
    assert_eq!(with(read), Ok(()));
    // A copy output next to the computed one, and three column ranges of one buffer's rows.
    let copy = |c: &mut Case| {
        c.k.outputs[0].source = OperandData::Input(0);
        c.b.outputs[0] = target(0);
    };
    assert_eq!(with(copy), Ok(()));
    assert_eq!(columns(8 * E, 4 * E), Ok(()));
}

#[test]
fn a_unit_that_breaks_a_rule_is_refused_with_its_cause() {
    assert_eq!(
        with(|c| c.b.outputs[0].node = id(0)),
        failed(SHAPE, None, vec![])
    );
    // Two body nodes that are one node, a port nothing reads, a missing name, and an item key that
    // reads a member.
    let twice = |c: &mut Case| {
        *c = fan(2);
        c.b.body_nodes[1] = id(1);
        c.b.outputs[1] = target(1);
    };
    assert_eq!(with(twice), failed(SHAPE, None, vec![]));
    let spare = |c: &mut Case| {
        c.k.inputs.push(port(0));
        c.b.inputs.push(target(0));
    };
    assert_eq!(with(spare), failed(SHAPE, None, vec![]));
    assert_eq!(with(|c| c.b.inputs.clear()), failed(SHAPE, None, vec![]));
    assert_eq!(
        with(|c| c.b.item_index = aff(0, vec![(1, dim(1))])),
        failed(SHAPE, None, vec![])
    );
    assert_eq!(
        with(|c| c.k.events[0].launches.push(launch(0))),
        failed(EVENTS, None, vec![])
    );
    assert_eq!(with(|c| c.k.events.clear()), failed(EVENTS, None, vec![]));
    assert_eq!(
        with(|c| c.kinds[1] = OpKindData::Weight),
        failed(GRAPH, None, vec![])
    );
    // A second body node that reads the first: at the current step it passes, at the step before it
    // does not.
    let chain = |lo: u64, pick: PickData| {
        let mut c = fan(2);
        c.k.body[1].args = vec![OperandData::Body(0)];
        c.nodes.expansions[2].subs = Places::of(
            vec![Some(NodeData {
                op: 1,
                inputs: vec![InputData {
                    source: id(1),
                    edge: 0,
                    lo,
                    hi: Some(lo + 1),
                    pick,
                }],
            })],
            None,
        );
        c.run(&mut 0)
    };
    assert_eq!(chain(0, PickData::Each), Ok(()));
    assert_eq!(chain(1, PickData::Each), failed(GRAPH, None, vec![]));
    // Where the current step ends no block the window has no step, and a group has more than one.
    assert_eq!(chain(0, PickData::Ends(4)), failed(GRAPH, None, vec![]));
    assert_eq!(chain(0, PickData::Group), failed(GRAPH, None, vec![]));
    assert_eq!(
        with(|c| c.k.inputs[0].view.bounds[1] = lin(2, vec![])),
        failed(PORT_POINTS, Some(0), vec![])
    );
    assert_eq!(
        with(|c| c.k.inputs[0].view.cells[0].buffer = BufferIx(9)),
        failed(PORT_CELLS, Some(0), vec![])
    );
    assert_eq!(
        with(|c| c.k.outputs[0].view.bounds[1] = lin(2, vec![])),
        failed(NOT_SHOWN, None, vec![0])
    );
    assert_eq!(
        with(|c| c.k.outputs[0].view.write_units[0]
            .offset
            .linear
            .terms
            .push((4, par(9)))),
        failed(STORED_ELSEWHERE, None, vec![0])
    );
    assert_eq!(
        with(|c| c.lens.expansion_lens.truncate(1)),
        failed(NO_LENGTH, None, vec![])
    );
}

/// **A choice is an output of its contract, or the contract is refused by name**: one that alone is
/// stored passes, one that only feeds a stored result does not, and passes with an output of its
/// own beside that. Where the contract itself reads the choice, an output that not every item
/// stores is none.
#[test]
fn a_choice_that_no_output_stores_is_refused() {
    // Node 1 chooses, node 2 computes from the choice.
    let chosen = |edit: &dyn Fn(&mut Case)| {
        let mut c = fan(2);
        c.kinds.push(OpKindData::Discrete);
        c.k.body[0].op = 2;
        change(&mut c.nodes.expansions[1], |n| n.op = 2);
        c.k.body[1].args = vec![OperandData::Body(0)];
        c.nodes.expansions[2].subs = Places::of(
            vec![Some(NodeData {
                op: 1,
                inputs: vec![InputData {
                    source: id(1),
                    edge: 0,
                    lo: 0,
                    hi: Some(1),
                    pick: PickData::Each,
                }],
            })],
            None,
        );
        edit(&mut c);
        c.run(&mut 0)
    };
    let hidden = |c: &mut Case| {
        c.k.outputs.remove(0);
        c.b.outputs.remove(0);
    };
    assert_eq!(chosen(&|_| {}), Ok(()));
    assert_eq!(chosen(&hidden), failed(HIDDEN_CHOICE, None, vec![]));
    // Some items leave their choice out, while node 2 of every item is computed from it.
    let some = |c: &mut Case| c.k.outputs[0].live.push(aff(0, vec![]));
    assert_eq!(chosen(&some), failed(HIDDEN_CHOICE, None, vec![]));
    // The control: nobody inside reads the choice, so that rule lets it pass, and what refuses it
    // is the form of an output that some items leave out.
    let unread = |c: &mut Case| {
        some(c);
        c.k.body[1].args = vec![OperandData::Input(0)];
        let first = c.nodes.expansions[1].subs.get(0).expect("node 1").clone();
        c.nodes.expansions[2].subs = Places::of(vec![first], None);
        change(&mut c.nodes.expansions[2], |n| n.op = 1);
    };
    assert_eq!(chosen(&unread), failed(LIVE_NOT_FIRST, None, vec![0]));
    // The control: a computed value may stay inside.
    let computed = |c: &mut Case| {
        hidden(c);
        c.kinds[2] = OpKindData::Continuous;
    };
    assert_eq!(chosen(&computed), Ok(()));
}

/// A copy's leaf: in a contract with no body, an output that copies a port and names no write unit
/// of its own (the copy's one write carries them) passes. In a kernel (a contract with a body)
/// every output needs its write unit, so a pass-through output cannot claim bytes another output
/// writes; a computed output with none is refused too.
#[test]
fn a_copy_leaf_needs_no_write_unit_of_its_own() {
    let leaf = |c: &mut Case| {
        c.k.outputs[0].source = OperandData::Input(0);
        c.b.outputs[0] = target(0);
        c.k.outputs[0].view.write_units.clear();
    };
    let copy = |c: &mut Case| {
        c.k.body.clear();
        c.b.body_nodes.clear();
        leaf(c);
    };
    assert_eq!(with(copy), Ok(()));
    assert_eq!(with(leaf), failed(STORES_NOTHING, None, vec![0]));
    assert_eq!(
        with(|c| c.k.outputs[0].view.write_units.clear()),
        failed(STORES_NOTHING, None, vec![0])
    );
}

#[test]
fn a_length_that_is_not_the_graphs_is_refused() {
    // An item count that may be negative, and one that is never above zero.
    assert_eq!(
        with(|c| c.frame.params[N as usize].0 = -1),
        failed(LENGTHS, None, vec![])
    );
    assert_eq!(
        with(|c| c.frame.params[N as usize] = (0, 0)),
        failed(LENGTHS, None, vec![])
    );
    // A port that reads one element short, a body node one long, an empty value, and an output one
    // short.
    assert_eq!(
        with(|c| c.k.inputs[0].view.bounds[2] = lin(E - 1, vec![])),
        failed(PORT_SHAPE, Some(0), vec![])
    );
    assert_eq!(
        with(|c| c.k.body[0].len = aff(E + 1, vec![])),
        failed(LENGTHS, None, vec![])
    );
    let empty = |c: &mut Case| {
        c.k.inputs[0].view.bounds[2] = lin(0, vec![]);
        c.lens.expansion_lens[0].subs = Places::of(vec![0], 0);
    };
    assert_eq!(with(empty), failed(EMPTY_PORT, Some(0), vec![]));
    assert_eq!(
        with(|c| c.k.outputs[0].view.bounds[2] = lin(E - 1, vec![])),
        failed(OUT_LENGTH, None, vec![0])
    );
}

/// The store of the next token's place, which lies in the buffer and meets no other: nobody would
/// find the value where the cells say it is.
#[test]
fn an_output_that_stores_beside_its_value_is_refused() {
    let beside = |c: &mut Case| {
        c.k.outputs[0].view.write_units[0].offset.linear.constant = 4 * E;
    };
    assert_eq!(with(beside), failed(STORED_ELSEWHERE, None, vec![0]));
}

#[test]
fn an_output_that_overlaps_or_leaves_its_buffer_is_refused() {
    assert_eq!(
        with(|c| c.k.outputs[0].view = view(1, E, 4 * E - 4, 0)),
        failed(ELEMENTS_MEET, None, vec![0])
    );
    assert_eq!(
        with(|c| c.k.outputs[0].view.write_units[0]
            .offset
            .linear
            .terms
            .truncate(1)),
        failed(STORED_ELSEWHERE, None, vec![0])
    );
    // The last token ends one byte past the buffer; so does a write that may start one token too
    // late.
    let past = 4 * E * (POOL - TOKENS);
    assert_eq!(
        with(|c| c.k.outputs[0].view = view(1, E, 4 * E, past)),
        Ok(())
    );
    assert_eq!(
        with(|c| c.k.outputs[0].view = view(1, E, 4 * E, past + 1)),
        failed(OUT_OFFSET, None, vec![0])
    );
    let late = |c: &mut Case| {
        c.frame.params[START as usize].1 += 1;
        from_start(c);
    };
    assert_eq!(with(late), failed(OUT_OFFSET, None, vec![0]));
    // Column ranges that share one element, and that share all.
    assert_eq!(
        columns(8 * E, 4 * E - 4),
        failed(OUTPUTS_TOUCH, None, vec![0, 1])
    );
    assert_eq!(columns(8 * E, 0), failed(OUTPUTS_TOUCH, None, vec![0, 1]));
}

/// The word at the start of buffer `b`.
fn first_word(b: u64) -> (i64, WordData) {
    (
        1,
        WordData {
            buffer: BufferIx(b),
            ..word().1
        },
    )
}

#[test]
fn names_may_load_words_that_the_unit_does_not_write() {
    // Buffer 0 holds the input, buffer 1 the output, which the launch writes.
    let with = |edit: &dyn Fn(&mut Case)| {
        with(|c| {
            c.k.events[0].writes.push(view(1, E, 4 * E, 0));
            edit(c);
        })
    };
    assert_eq!(
        with(&|c| c.b.inputs[0].index.words.push(first_word(0))),
        Ok(())
    );
    assert_eq!(
        with(&|c| c.b.inputs[0].index.words.push(first_word(1))),
        failed(PORT_WRITTEN, Some(0), vec![])
    );
    let key = |b: u64| {
        move |c: &mut Case| {
            c.b.item_index.words.push(first_word(b));
            c.b.outputs[0].index.words.push(first_word(b));
        }
    };
    assert_eq!(with(&key(0)), Ok(()));
    assert_eq!(with(&key(1)), failed(KEY, None, vec![]));
    let copy = |c: &mut Case| {
        c.k.outputs[0].source = OperandData::Input(0);
        c.b.outputs[0] = target(0);
        c.b.outputs[0].pin = Some(PinData {
            guards: vec![],
            count: lin(1, vec![]),
        });
    };
    assert_eq!(with(&copy), failed(PIN_NOT_THE_VIEWS, None, vec![0]));
}

/// Attention over a window names member `j` by the member's own coordinate. A name that reads the
/// element is refused: it would name another value for each element.
#[test]
fn a_name_may_read_the_member() {
    let named = |d: u64| {
        with(|c| {
            let p = &mut c.k.inputs[0];
            p.members = aff(1, vec![(1, dim(0))]);
            p.view.bounds[1] = lin(1, vec![(1, dim(0))]);
            p.view.cells[0].offset = aff(0, vec![(4 * E, dim(1)), (4, dim(2))]);
            c.b.inputs[0].group = aff(0, vec![]);
            c.b.inputs[0].index = aff(0, vec![(1, dim(d))]);
        })
    };
    assert_eq!(named(1), Ok(()));
    assert_eq!(named(2), failed(PORT_NAME, Some(0), vec![]));
}

/// The guard asks for the tokens from the second on, so the first one's elements have no point. A
/// fact that says there is no first one would make it true, and a guard that every token meets by
/// its number needs no fact.
#[test]
fn a_guard_passes_when_a_fact_gives_it_for_every_item() {
    let guard = || aff(-1, vec![(1, dim(0))]);
    assert_eq!(
        with(|c| c.k.inputs[0].view.guards.push(aff(0, vec![(1, dim(0))]))),
        Ok(())
    );
    assert_eq!(
        with(|c| c.k.inputs[0].view.guards.push(guard())),
        failed(PORT_POINTS, Some(0), vec![])
    );
    let given = |c: &mut Case| {
        c.k.inputs[0].view.guards.push(guard());
        let bounds = vec![lin(0, tokens())];
        c.k.events[0].int_pre.push(AssertData::AllHold {
            rank: 1,
            bounds,
            guards: vec![],
            conclusion: guard(),
        });
    };
    assert_eq!(with(given), Ok(()));
    assert_eq!(
        with(|c| c.k.inputs[0].view.cells[0].offset.words.push(word())),
        failed(PORT_POINTS, Some(0), vec![])
    );
}

/// A pinned port of no known form is refused as a paged read with other bounds, and no bound may
/// read a later coordinate.
#[test]
fn a_pinned_port_in_another_form_is_refused() {
    let pinned = |c: &mut Case| {
        c.k.inputs[0].pin = Some(PinData {
            guards: vec![],
            count: lin(1, vec![]),
        });
        c.b.inputs[0].pin = Some(PinData {
            guards: vec![],
            count: lin(1, vec![]),
        });
        c.k.inputs[0].view.rank = 5;
        c.k.inputs[0]
            .view
            .bounds
            .extend([lin(1, vec![]), lin(1, vec![])]);
    };
    assert_eq!(with(pinned), failed(PORT_POINTS, Some(0), vec![]));
    let later = |c: &mut Case| {
        pinned(c);
        c.k.inputs[0].view.bounds[3] = lin(0, vec![(1, dim(4))]);
    };
    assert_eq!(with(later), failed(SHAPE, None, vec![]));
}

#[test]
fn later_features_are_refused_by_name() {
    // A word in the write offset alone, and in the cell alone: the output stores where its value
    // does not lie. In both, no fact says that the word is there.
    assert_eq!(
        with(|c| c.k.outputs[0].view.write_units[0].offset.words.push(word())),
        failed(STORED_ELSEWHERE, None, vec![0])
    );
    assert_eq!(
        with(|c| c.k.outputs[0].view.cells[0].offset.words.push(word())),
        failed(STORED_ELSEWHERE, None, vec![0])
    );
    let both = |c: &mut Case| {
        let v = &mut c.k.outputs[0].view;
        for x in v.cells.iter_mut().chain(&mut v.write_units) {
            x.offset.words.push(word());
        }
    };
    assert_eq!(with(both), failed(OUT_OFFSET, None, vec![0]));
    // A guard that holds at every point takes none away.
    assert_eq!(
        with(|c| c.k.outputs[0].view.guards.push(aff(0, vec![]))),
        Ok(())
    );
    assert_eq!(
        with(|c| c.k.items.words.push(word())),
        unsupported(FEATURE_WORDS)
    );
    let pin = || {
        Some(PinData {
            guards: vec![],
            count: lin(1, vec![]),
        })
    };
    assert_eq!(
        with(|c| c.k.outputs[0].pin = pin()),
        failed(PIN_NOT_THE_VIEWS, None, vec![0])
    );
    assert_eq!(
        with(|c| c.k.inputs[0].zero.push(aff(0, vec![]))),
        unsupported(FEATURE_ZERO)
    );
    // The token before in the same launch, from a port with no pin: nothing says where a request's
    // piece begins.
    let before = |c: &mut Case| {
        c.k.body[0].args[0] = OperandData::Carry {
            init: 0,
            body: 0,
            cont: aff(-1, vec![(1, dim(0))]),
        }
    };
    assert_eq!(with(before), failed(CARRY, None, vec![]));
    // The items up to this one after the members of a port with no pin: nothing says what its
    // request had before, whatever the count is.
    for count in [0, 1, 2] {
        let extended = |c: &mut Case| {
            c.k.body[0].args[0] = OperandData::Extended {
                init: 0,
                body: 0,
                count: aff(count, vec![(1, dim(0))]),
                own: OwnItemsData::up_to_reader(),
            }
        };
        assert_eq!(with(extended), failed(EXTENDED, None, vec![]));
    }
    // Which items store an output is a guard of its view too.
    assert_eq!(
        with(|c| c.k.outputs[0].live.push(aff(0, vec![]))),
        failed(LIVE_NOT_FIRST, None, vec![0])
    );
}

/// A kernel of two launches that hands values on in a scratch buffer: event 0 writes buffer 2,
/// event 1 reads it and writes the output. The scratch is no port and no output, so this check asks
/// nothing of it; `check_storage`, which runs on every contract, keeps it apart from the unit's
/// other buffers.
#[test]
fn a_unit_of_two_launches_with_a_scratch_passes() {
    let mut c = fan(2);
    c.k.body.pop();
    c.k.outputs.pop();
    c.b.body_nodes.pop();
    c.b.outputs.pop();
    let first = &mut c.k.events[0];
    first.reads.push(view(0, E, 4 * E, 0));
    first.writes.push(view(2, E, 4 * E, 0));
    c.k.events.push(EventData {
        launches: vec![launch(0)],
        preds: vec![0],
        reads: vec![view(2, E, 4 * E, 0)],
        writes: vec![view(1, E, 4 * E, 0)],
        int_pre: vec![],
        int_post: vec![],
    });
    assert_eq!(c.run(&mut 0), Ok(()));
}

/// A copy of an engine's own table binds no value of the graph: it has no port, output or body, and
/// it may have no item.
#[test]
fn a_unit_that_names_no_value_passes() {
    let bare = |items: AffineData| {
        with(|c| {
            c.k.items = items;
            c.k.inputs.clear();
            c.k.body.clear();
            c.k.outputs.clear();
            c.b.inputs.clear();
            c.b.body_nodes.clear();
            c.b.outputs.clear();
        })
    };
    assert_eq!(bare(aff(0, vec![])), Ok(()));
    assert_eq!(bare(aff(0, tokens())), Ok(()));
    assert_eq!(bare(aff(-1, vec![])), failed(LENGTHS, None, vec![]));
}

/// A plan's cost is its units': the same unit costs the same whatever the model's size. Inside one
/// kernel, pairs of its outputs and of its body nodes are compared, so only a kernel's own size is
/// squared.
#[test]
fn the_cost_of_a_unit_does_not_grow_with_the_model() {
    let mut costs = vec![];
    for extra in [0, 1_000, 100_000] {
        let mut c = fan(1);
        for _ in 0..extra {
            c.nodes.expansions.push(ExpansionNodes {
                subs: Places::of(vec![], None),
            });
            c.lens.expansion_lens.push(ExpansionLens {
                subs: Places::of(vec![], 0),
            });
        }
        let mut steps = 0;
        assert_eq!(c.run(&mut steps), Ok(()));
        costs.push(steps);
    }
    assert!(costs.iter().all(|c| *c == costs[0]), "{costs:?}");
    assert!(costs[0] < 200, "{costs:?}");
}

// ---------------------------------------------------------------- A member that an item has or has
// not
/// The buffer with the tables: `HAS[t]` says whether token `t` has the member, `ENTRY[t]` which
/// entry of buffer 0 it is.
const TABLES: u64 = 2;
/// The first words of the two tables, `TOKENS` words each.
const HAS: i64 = 0;
const ENTRY: i64 = 8;
/// The entries of buffer 0 that hold a value: 0 to `KEPT`.
const KEPT: u64 = 2;

/// `c + k * table[t]`.
fn at_token(c: i64, k: i64, table: i64) -> AffineData {
    let word = WordData {
        buffer: BufferIx(TABLES),
        index: lin(table, vec![(1, dim(0))]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear: lin(c, vec![]),
        words: vec![(k, word)],
    }
}

/// `conclusion >= 0` for each token below `bound` where the guards hold.
fn each(bound: LinearData, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards,
        conclusion,
    }
}

/// The entry is below the kept ones: `KEPT - 1 - ENTRY[t]`.
fn below_kept() -> AffineData {
    AffineData {
        linear: lin(-1, vec![(1, par(KEPT))]),
        ..at_token(0, -1, ENTRY)
    }
}

/// The one-output unit whose token `t` reads entry `ENTRY[t]` of buffer 0 when `HAS[t]` is 1. The
/// facts speak of all `TOKENS` entries of the tables, live or not.
fn optional() -> Case {
    let mut c = fan(1);
    c.frame.params.push((0, POOL));
    c.frame.allocs[0].tiles.push(lin(256, vec![]));
    c.frame.buffers.push(BufferData {
        alloc: 0,
        first: 2,
        count: 1,
    });
    let there = || at_token(-1, 1, HAS);
    let all = || lin(TOKENS, vec![]);
    let p = &mut c.k.inputs[0];
    p.members = at_token(0, 1, HAS);
    p.view.guards = vec![there(), at_token(0, 1, ENTRY), below_kept()];
    p.view.cells[0].offset = AffineData {
        linear: lin(0, vec![(4, dim(2))]),
        ..at_token(0, 4 * E, ENTRY)
    };
    p.view.write_units.clear();
    c.b.inputs[0].group = aff(-4, vec![]);
    c.b.inputs[0].index = at_token(0, 1, ENTRY);
    c.k.events[0].int_pre = vec![
        each(all(), vec![], at_token(0, 1, HAS)),
        each(all(), vec![], at_token(1, -1, HAS)),
        each(all(), vec![there()], at_token(0, 1, ENTRY)),
        each(all(), vec![there()], below_kept()),
        each(all(), vec![], at_token(1 << 31, 1, ENTRY)),
    ];
    c
}

/// That unit after `edit`.
fn maybe(edit: impl FnOnce(&mut Case)) -> Result<(), Refusal> {
    let mut c = optional();
    edit(&mut c);
    c.run(&mut 0)
}

/// An event of the unit also writes the `TOKENS` words of `table`.
fn writes(c: &mut Case, table: i64) {
    let cell = || CellData {
        buffer: BufferIx(TABLES),
        offset: aff(4 * table, vec![(4, dim(0))]),
        width: 4,
    };
    let v = ViewData {
        rank: 1,
        bounds: vec![lin(TOKENS, vec![])],
        cells: vec![cell()],
        write_units: vec![cell()],
        ..view(1, E, 4 * E, 0)
    };
    c.k.events[0].writes.push(v);
}

/// It passes with the facts over the class's tokens, over the items, and with a further guard that
/// holds for every item.
#[test]
fn an_optional_member_passes() {
    assert_eq!(maybe(|_| {}), Ok(()));
    let items = |c: &mut Case| {
        for f in &mut c.k.events[0].int_pre {
            let AssertData::AllHold { bounds, .. } = f else {
                continue;
            };
            bounds[0] = lin(0, tokens());
        }
    };
    assert_eq!(maybe(items), Ok(()));
    let always = |c: &mut Case| {
        c.k.events[0].int_pre[2] = each(lin(TOKENS, vec![]), vec![], at_token(0, 1, ENTRY))
    };
    assert_eq!(maybe(always), Ok(()));
    // One guard alone: the member's place is then for the value check to bound.
    assert_eq!(maybe(|c| c.k.inputs[0].view.guards.truncate(1)), Ok(()));
}

/// Control: the count and the first guard are one word, and the facts keep that word at 0 or 1.
#[test]
fn an_optional_member_with_another_count_is_refused() {
    let refused = |cause| failed(cause, Some(0), vec![]);
    // The count reads the other table, or one token on; the guard too.
    assert_eq!(
        maybe(|c| c.k.inputs[0].members = at_token(0, 1, ENTRY)),
        refused(PORT_POINTS)
    );
    assert_eq!(
        maybe(|c| c.k.inputs[0].members = at_token(0, 1, HAS + 1)),
        refused(PORT_POINTS)
    );
    assert_eq!(
        maybe(|c| c.k.inputs[0].view.guards[0] = at_token(-1, 1, ENTRY)),
        refused(PORT_POINTS)
    );
    assert_eq!(
        maybe(|c| c.k.inputs[0].view.guards[0] = at_token(-1, 1, HAS + 1)),
        refused(PORT_POINTS)
    );
    assert_eq!(
        maybe(|c| c.k.inputs[0].view.guards.clear()),
        refused(PORT_POINTS)
    );
    // The count may be 2, or below 0; or it is twice the word, or one more than it.
    assert_eq!(
        maybe(
            |c| c.k.events[0].int_pre[1] = each(lin(TOKENS, vec![]), vec![], at_token(2, -1, HAS))
        ),
        refused(PORT_POINTS)
    );
    assert_eq!(
        maybe(|c| drop(c.k.events[0].int_pre.remove(0))),
        refused(PORT_POINTS)
    );
    assert_eq!(
        maybe(|c| c.k.inputs[0].members = at_token(0, 2, HAS)),
        refused(PORT_POINTS)
    );
    assert_eq!(
        maybe(|c| c.k.inputs[0].members = at_token(1, 1, HAS)),
        refused(PORT_POINTS)
    );
    assert_eq!(
        maybe(|c| c.k.inputs[0].view.bounds[1] = lin(2, vec![])),
        refused(PORT_POINTS)
    );
    // The facts speak of fewer tokens than the unit may have.
    let short = |c: &mut Case| {
        c.k.events[0].int_pre[1] = each(lin(TOKENS - 1, vec![]), vec![], at_token(1, -1, HAS))
    };
    assert_eq!(maybe(short), refused(PORT_POINTS));
}

/// Control: a further guard is a fact wherever the item has the member, and no event writes a word
/// the port loads.
#[test]
fn an_optional_member_whose_guards_or_tables_are_not_kept_is_refused() {
    let refused = |cause| failed(cause, Some(0), vec![]);
    // No fact bounds the entry where the member is there, from below or from above; or only under
    // another guard.
    assert_eq!(
        maybe(|c| drop(c.k.events[0].int_pre.remove(2))),
        refused(PORT_POINTS)
    );
    assert_eq!(
        maybe(|c| drop(c.k.events[0].int_pre.remove(3))),
        refused(PORT_POINTS)
    );
    let other = |c: &mut Case| {
        c.k.events[0].int_pre[3] = each(
            lin(TOKENS, vec![]),
            vec![at_token(0, -1, HAS)],
            below_kept(),
        )
    };
    assert_eq!(maybe(other), refused(PORT_POINTS));
    // A guard that drops elements of the member.
    assert_eq!(
        maybe(|c| c.k.inputs[0].view.guards.push(aff(0, vec![(-1, dim(2))]))),
        refused(PORT_POINTS)
    );
    // Where the token has no member there is no point, so the port asks nothing of the entry's word
    // there. (That a launch loads only words that are written is the pass over the facts' to say.)
    assert_eq!(maybe(|c| drop(c.k.events[0].int_pre.remove(4))), Ok(()));
    // The unit writes one of its tables.
    assert_eq!(maybe(|c| writes(c, HAS)), refused(PORT_WRITTEN));
    assert_eq!(maybe(|c| writes(c, ENTRY)), refused(PORT_WRITTEN));
}

/// Cached positions of `E` elements in pages of 128 bytes: the first one's first byte, the bytes
/// from one to the next, how many.
#[derive(Clone, Copy)]
struct InPage {
    base: i64,
    stride: i64,
    positions: i64,
}

/// Token `t` of the unit stored at the slot that buffer 2 names, in one of the four pages of
/// buffer 1.
fn paged(p: InPage) -> OutputData {
    let slot = |k| {
        (
            k,
            WordData {
                buffer: BufferIx(2),
                index: lin(0, vec![(1, dim(0))]),
                kind: WordKindData::I64,
            },
        )
    };
    let stored = || AffineData {
        linear: lin(0, vec![]),
        words: vec![slot(1)],
    };
    let split = |s: i64| AffineData {
        linear: lin(0, vec![(-s * p.positions, dim(3)), (-s, dim(4))]),
        words: vec![slot(s)],
    };
    let offset = || aff(p.base, vec![(128, dim(3)), (p.stride, dim(4)), (4, dim(2))]);
    let cell = || CellData {
        buffer: BufferIx(1),
        offset: offset(),
        width: 4,
    };
    let v = ViewData {
        rank: 5,
        bounds: vec![
            lin(0, tokens()),
            lin(1, vec![]),
            lin(E, vec![]),
            lin(4, vec![]),
            lin(p.positions, vec![]),
        ],
        guards: vec![stored(), split(-1), split(1)],
        cells: vec![cell()],
        write_units: vec![cell()],
        ..view(1, E, 4 * E, 0)
    };
    OutputData {
        live: vec![stored()],
        ..output(v, OperandData::Body(0))
    }
}

/// A unit that stores two values of each cached position in one page.
fn two_in_a_page(a: InPage, b: InPage) -> Result<(), Refusal> {
    let mut c = fan(2);
    // Room after the four pages, so that a cached position past its page is refused as that and not
    // as a write past the buffer.
    c.frame.allocs[0].tiles[1] = lin(1024, vec![]);
    c.k.outputs = vec![
        paged(a),
        OutputData {
            source: OperandData::Body(1),
            ..paged(b)
        },
    ];
    let stored = || c.k.outputs[0].live.clone();
    let below = AffineData {
        linear: lin(4 * a.positions - 1, vec![]),
        words: vec![(-1, stored()[0].words[0].1.clone())],
    };
    let facts = vec![
        each(lin(0, tokens()), stored(), below),
        AssertData::Distinct {
            rank: 1,
            bounds: vec![lin(0, tokens())],
            guards: stored(),
            value: stored().remove(0),
        },
    ];
    c.k.events[0].writes = c.k.outputs.iter().map(|o| o.view.clone()).collect();
    c.k.events[0].int_pre = facts;
    c.run(&mut 0)
}

/// Two values may lie one after the other in a page, or side by side in each cached position, up to
/// the page's last byte. Each fault is refused by name.
#[test]
fn two_values_of_a_page_share_no_byte() {
    let four = |base, stride| InPage {
        base,
        stride,
        positions: 4,
    };
    let touch = || failed(OUTPUTS_TOUCH, None, vec![0, 1]);
    assert_eq!(two_in_a_page(four(0, 16), four(64, 16)), Ok(()));
    assert_eq!(two_in_a_page(four(0, 32), four(16, 32)), Ok(()));
    assert_eq!(two_in_a_page(four(16, 32), four(0, 32)), Ok(()));
    // The second starts one element early, in the first's cached position.
    assert_eq!(two_in_a_page(four(0, 32), four(12, 32)), touch());
    // One cached position more than the page holds.
    let five = |base| InPage {
        base,
        stride: 32,
        positions: 5,
    };
    assert_eq!(
        two_in_a_page(five(0), five(16)),
        failed(ELEMENTS_MEET, None, vec![0])
    );
    assert_eq!(two_in_a_page(four(0, 32), four(20, 32)), touch());
    // Cached positions one element too close for both values.
    assert_eq!(two_in_a_page(four(0, 28), four(16, 28)), touch());
    // The second's first cached position lies partly in the first's last.
    assert_eq!(two_in_a_page(four(0, 16), four(60, 16)), touch());
    // Side by side in cached position 0, with two strides.
    assert_eq!(two_in_a_page(four(0, 32), four(16, 28)), touch());
}

/// Changes the one node of a base.
fn change(base: &mut ExpansionNodes, edit: impl FnOnce(&mut NodeData)) {
    if let Some(Some(node)) = base.subs.get(0) {
        let mut node = node.clone();
        edit(&mut node);
        base.subs = Places::of(vec![Some(node)], None);
    }
}
