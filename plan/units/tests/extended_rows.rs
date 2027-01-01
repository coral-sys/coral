//! A unit that runs several tokens of each request and attends to them itself
//! (`Operand::Extended`): each token reads the rows that its request had before the batch from a
//! paged pool, and then the rows that the batch's own tokens up to it computed. Beside it a layer
//! keeps a state and goes on from the token ahead (`carry_forms`), so one contract has both kinds.
//! The unit passes; each planted fault differs from it in one thing and is refused by name.
//!
//! STAND-IN: the contract is written here by hand, in the form of the merged step of Llama and Qwen
//! 3.6.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
#![allow(
    clippy::panic,
    reason = "a test: a contract of another form is a fault of the test itself"
)]
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_units::before_record::STEP_PAST_WINDOW;
use coral_plan_units::operands_within::*;
use coral_plan_units::unit::*;
use coral_spec::model::value::WordKindData;

/// The batch tokens and requests a batch may have, and the elements of a row, of a state and of a
/// result.
const TOKENS: i64 = 12;
const REQS: i64 = 3;
const LEN: i64 = 8;
/// Bytes of a row.
const WIDE: i64 = 4 * LEN;
/// The pool: rows a page, pages a request, pages.
const ROWS: i64 = 4;
const PAGES: i64 = 4;
const POOL_PAGES: i64 = 16;
/// Parameters: the batch's tokens and its requests.
const N: u64 = 0;
const S: u64 = 1;
/// Buffers: the tokens that the unit reads, the pool, the first tokens, the lengths after the
/// batch, the pages of each request, the states, the results, and a table that no fact speaks of.
const INPUT: u64 = 0;
const POOL: u64 = 1;
const STARTS: u64 = 2;
const LENS: u64 = 3;
const BLOCKS: u64 = 4;
const STATES: u64 = 5;
const OUT: u64 = 6;
const OTHER: u64 = 7;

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

fn count(k: i64, p: u64) -> LinearData {
    lin(0, vec![(k, VarData::Param(ParamIx(p)))])
}

fn aff(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

fn at(table: u64, index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(table),
        index,
        kind: WordKindData::I32,
    }
}

/// Entry `d + more` of a table, for coordinate `d`.
fn entry(table: u64, more: i64, d: u64) -> WordData {
    at(table, lin(more, vec![(1, dim(d))]))
}

/// `t - table[r + more] + by`.
fn after(table: u64, more: i64, by: i64) -> AffineData {
    aff(
        lin(by, vec![(1, dim(0))]),
        vec![(-1, entry(table, more, 3))],
    )
}

/// `T[r] <= t < T[r + 1]`: the token is one of request `r`.
fn own(table: u64) -> Vec<AffineData> {
    let ends = lin(-1, vec![(-1, dim(0))]);
    vec![after(table, 0, 0), aff(ends, vec![(1, entry(table, 1, 3))])]
}

fn pin(table: u64) -> Option<PinData> {
    Some(PinData {
        guards: own(table),
        count: count(1, S),
    })
}

/// What request `d` had before the batch: `L[d] - T[d + 1] + T[d]`, the pin's word last.
fn had(linear: LinearData, d: u64) -> AffineData {
    let words = vec![
        (1, entry(LENS, 0, d)),
        (-1, entry(STARTS, 1, d)),
        (1, entry(STARTS, 0, d)),
    ];
    aff(linear, words)
}

/// The token's position plus one: `t + 1 + L[r] - T[r + 1]`.
fn position_plus_one() -> AffineData {
    let words = vec![(1, entry(LENS, 0, 3)), (-1, entry(STARTS, 1, 3))];
    aff(lin(1, vec![(1, dim(0))]), words)
}

fn view(bounds: Vec<LinearData>, guards: Vec<AffineData>, cell: CellData) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: c(0),
    }
}

/// A row a token of `buffer`.
fn rows(buffer: u64) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(buffer),
        offset: aff(lin(0, vec![(WIDE, dim(0)), (4, dim(2))]), vec![]),
        width: 4,
    };
    view(vec![count(1, N), c(1), c(LEN)], vec![], cell)
}

/// Entries `0..n` of a table.
fn table_view(table: u64, n: i64) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(table),
        offset: aff(lin(0, vec![(4, dim(0))]), vec![]),
        width: 4,
    };
    view(vec![c(n), c(1), c(1)], vec![], cell)
}

fn port(view: ViewData, members: AffineData, pin: Option<PinData>) -> PortData {
    PortData {
        view,
        members,
        zero: vec![],
        mirror: None,
        pin,
    }
}

/// The rows that a token's request had before the batch, by the pages of the request.
fn old_rows() -> PortData {
    let split = |k: i64| {
        let terms = vec![(k, dim(1)), (-k * ROWS, dim(4)), (-k, dim(5))];
        aff(lin(0, terms), vec![])
    };
    let mut guards = own(STARTS);
    guards.push(had(lin(-1, vec![(-1, dim(1))]), 3));
    guards.extend([split(1), split(-1)]);
    let page = at(BLOCKS, lin(0, vec![(PAGES, dim(3)), (1, dim(4))]));
    let cell = CellData {
        buffer: BufferIx(POOL),
        offset: aff(
            lin(0, vec![(WIDE, dim(5)), (4, dim(2))]),
            vec![(ROWS * WIDE, page)],
        ),
        width: 4,
    };
    let bounds = vec![
        count(1, N),
        c(ROWS * PAGES),
        c(LEN),
        count(1, S),
        c(PAGES),
        c(ROWS),
    ];
    port(view(bounds, guards, cell), had(c(0), 3), pin(STARTS))
}

/// The state that a request had before the batch, at the request's own place.
fn old_state() -> PortData {
    let cell = CellData {
        buffer: BufferIx(STATES),
        offset: aff(lin(0, vec![(WIDE, dim(3)), (4, dim(2))]), vec![]),
        width: 4,
    };
    let bounds = vec![count(1, N), c(1), c(LEN), count(1, S)];
    let one = aff(c(1), vec![]);
    port(view(bounds, own(STARTS), cell), one, pin(STARTS))
}

fn all(bounds: Vec<LinearData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards: vec![],
        conclusion,
    }
}

/// `0 <= table[x] <= last` for `x < n`.
fn range(table: u64, n: i64, last: i64) -> Vec<AssertData> {
    vec![
        all(vec![c(n)], aff(c(0), vec![(1, entry(table, 0, 0))])),
        all(vec![c(n)], aff(c(last), vec![(-1, entry(table, 0, 0))])),
    ]
}

/// The facts that a step's tables come with.
fn facts() -> Vec<AssertData> {
    let ends =
        |k: i64, index: LinearData| all(vec![], aff(count(-k, N), vec![(k, at(STARTS, index))]));
    let first = |k: i64| all(vec![], aff(c(0), vec![(k, at(STARTS, c(0)))]));
    let grows = vec![(1, entry(STARTS, 1, 0)), (-1, entry(STARTS, 0, 0))];
    let mut to = range(BLOCKS, REQS * PAGES, POOL_PAGES - 1);
    to.extend(range(LENS, REQS, ROWS * PAGES));
    to.extend([first(1), first(-1)]);
    to.extend([ends(1, count(1, S)), ends(-1, count(1, S))]);
    to.extend([ends(1, c(REQS)), ends(-1, c(REQS))]);
    to.push(all(vec![c(REQS)], aff(c(0), grows)));
    to.push(all(
        vec![c(REQS)],
        aff(c(0), vec![(1, entry(STARTS, 0, 0))]),
    ));
    to.push(all(vec![count(1, S)], had(c(0), 0)));
    to
}

fn node(base: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub: 0,
    }
}

fn target(base: u64, group: i64, index: AffineData, pin: Option<PinData>) -> TargetData {
    TargetData {
        node: node(base),
        group: aff(c(group), vec![]),
        index,
        element: aff(lin(0, vec![(1, dim(2))]), vec![]),
        pin,
    }
}

fn item() -> AffineData {
    aff(lin(0, vec![(1, dim(0))]), vec![])
}

struct Case {
    nodes: NodesData,
    kinds: Vec<OpKindData>,
    lens: LensData,
    frame: FrameData,
    k: ContractData,
    b: BindingData,
}

/// Node 0 is the input, node 1 a row of it, node 2 the attention over every row up to the token's,
/// node 3 a state from the one before it. Body node 0 computes the row, 1 the attention and 2 the
/// state.
fn case() -> Case {
    let reads = |base, edge, lo, hi| InputData {
        source: node(base),
        edge,
        lo,
        hi,
        pick: PickData::Each,
    };
    let sub = |op, inputs| ExpansionNodes {
        subs: Places::of(vec![Some(NodeData { op, inputs })], None),
    };
    let step = |args| BodyNodeData {
        op: 1,
        args,
        len: aff(c(LEN), vec![]),
    };
    let stored = |body| {
        let mut view = rows(OUT);
        view.cells[0].offset.linear.constant = (body as i64 - 1) * TOKENS * WIDE;
        view.write_units = view.cells.clone();
        OutputData {
            view,
            source: OperandData::Body(body),
            live: vec![],
            pin: None,
        }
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
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![table_view(STARTS, REQS + 1), table_view(LENS, REQS)],
        writes: vec![],
        int_pre: facts(),
        int_post: vec![],
    };
    let sizes = [
        TOKENS * WIDE,
        POOL_PAGES * ROWS * WIDE,
        4 * (REQS + 1),
        4 * REQS,
        4 * REQS * PAGES,
        REQS * WIDE,
        2 * TOKENS * WIDE,
        4 * (REQS + 1),
    ];
    let extended = OperandData::Extended {
        init: 0,
        body: 0,
        count: position_plus_one(),
        own: OwnItemsData {
            last: item(),
            every: 1,
        },
    };
    let goes_on = OperandData::Carry {
        init: 2,
        body: 2,
        cont: after(STARTS, 0, -1),
    };
    let position = aff(lin(0, vec![(1, dim(1))]), vec![]);
    let mut old = target(1, 0, position, pin(STARTS));
    old.group = aff(lin(0, vec![(1, dim(3))]), vec![]);
    let from = aff(c(0), vec![(1, entry(STARTS, 0, 3))]);
    Case {
        nodes: NodesData {
            expansions: vec![
                sub(0, vec![]),
                sub(1, vec![reads(0, 0, 0, Some(1))]),
                sub(1, vec![reads(1, 1, 0, None)]),
                sub(1, vec![reads(3, 1, 1, Some(2)), reads(0, 0, 0, Some(1))]),
            ],
        },
        kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
        lens: LensData {
            expansion_lens: (0..4)
                .map(|_| ExpansionLens {
                    subs: Places::of(vec![LEN as u64], 0),
                })
                .collect(),
        },
        frame: FrameData {
            params: vec![(1, TOKENS), (1, REQS)],
            allocs: vec![AllocData {
                device: 0,
                tiles: sizes.map(c).to_vec(),
            }],
            buffers: (0..8)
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
            inputs: vec![
                old_rows(),
                port(rows(INPUT), aff(c(1), vec![]), None),
                old_state(),
            ],
            body: vec![
                step(vec![OperandData::Input(1)]),
                step(vec![extended]),
                step(vec![goes_on, OperandData::Input(1)]),
            ],
            outputs: vec![stored(1), stored(2)],
        },
        b: BindingData {
            body_nodes: vec![node(1), node(2), node(3)],
            item_group: aff(c(-2), vec![]),
            item_index: item(),
            inputs: vec![
                old,
                target(0, -2, item(), None),
                target(3, -3, from, pin(STARTS)),
            ],
            outputs: vec![target(2, -2, item(), None), target(3, -2, item(), None)],
        },
    }
}

/// One change of the unit.
type Edit = fn(&mut Case);

/// The unit after `edit`.
fn run(edit: Edit) -> Result<(), Refusal> {
    let mut x = case();
    edit(&mut x);
    checked(&x)
}

fn checked(x: &Case) -> Result<(), Refusal> {
    let t = UnitTables {
        nodes: &x.nodes,
        kinds: &x.kinds,
        lens: &x.lens,
        frame: &x.frame,
    };
    let mut asked = StartAnswers::new();
    check_unit(&t, &x.k, &x.b, Site::none(), &mut asked, &mut 0)
}

/// Every edit is refused for its cause: all that are not are told at once.
fn refused(table: &[(&str, Edit, &'static str)]) {
    let wrong: Vec<_> = table
        .iter()
        .filter_map(|(what, edit, cause)| {
            let want = Err(Refusal::Failed {
                rule: Rule::Bindings,
                cause,
                site: Site::none(),
                values: vec![],
            });
            let got = run(*edit);
            (got != want).then(|| format!("{what}: {got:?}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The extended operand's own fields: its port, its body node and its count.
fn extended(x: &mut Case) -> (&mut u64, &mut u64, &mut AffineData) {
    match &mut x.k.body[1].args[0] {
        OperandData::Extended {
            init, body, count, ..
        } => (init, body, count),
        _ => panic!("body node 1 reads the rows"),
    }
}

#[test]
fn a_unit_that_attends_to_its_own_tokens_passes() {
    assert_eq!(run(|_| {}), Ok(()));
}

#[test]
fn a_count_that_is_not_the_items_own_is_refused() {
    refused(&[
        (
            "one member more",
            |x| extended(x).2.linear.constant += 1,
            EXTENDED,
        ),
        (
            "one member less",
            |x| extended(x).2.linear.constant -= 1,
            EXTENDED,
        ),
        (
            "every token of the request, not those up to the item",
            |x| *extended(x).2 = aff(c(0), vec![(1, entry(LENS, 0, 3))]),
            EXTENDED,
        ),
        (
            "the length of the next request",
            |x| extended(x).2.words[0].1.index.constant = 1,
            EXTENDED,
        ),
        ("a word twice", |x| extended(x).2.words[0].0 = 2, EXTENDED),
        (
            "a word more",
            |x| extended(x).2.words.push((1, entry(OTHER, 0, 3))),
            EXTENDED,
        ),
    ]);
}

#[test]
fn a_port_that_does_not_say_where_the_piece_begins_is_refused() {
    refused(&[
        ("no pin", |x| x.k.inputs[0].pin = None, EXTENDED),
        (
            "a pin of another table",
            |x| x.k.inputs[0].pin = pin(OTHER),
            EXTENDED,
        ),
        (
            "a pin whose guards stand the other way round",
            |x| {
                if let Some(p) = &mut x.k.inputs[0].pin {
                    p.guards.reverse();
                }
            },
            EXTENDED,
        ),
        (
            "a port that has the item's own row already",
            |x| x.k.inputs[0].members = position_plus_one(),
            EXTENDED,
        ),
        ("another port", |x| *extended(x).0 = 1, EXTENDED),
        ("no such port", |x| *extended(x).0 = 3, EXTENDED),
    ]);
}

#[test]
fn rows_that_are_not_the_graphs_are_refused() {
    refused(&[
        (
            "the reader itself, not a node before it",
            |x| *extended(x).1 = 1,
            GRAPH,
        ),
        ("a node after the reader", |x| *extended(x).1 = 2, GRAPH),
        ("no such body node", |x| *extended(x).1 = 3, GRAPH),
        (
            "another node at the port",
            |x| x.b.inputs[0].node = node(2),
            GRAPH,
        ),
        (
            "the graph reads another node",
            |x| {
                change(&mut x.nodes.expansions[2], |n| n.inputs[0].source = node(0));
            },
            GRAPH,
        ),
        (
            "an output stores it",
            |x| x.k.outputs[0].source = x.k.body[1].args[0].clone(),
            SHAPE,
        ),
    ]);
}

/// Each kind is asked for its own form, whichever stands first.
#[test]
fn both_kinds_are_checked_in_one_contract() {
    refused(&[
        (
            "the state goes on at a request's first token too",
            |x| {
                if let OperandData::Carry { cont, .. } = &mut x.k.body[2].args[0] {
                    *cont = after(STARTS, 0, 0);
                }
            },
            CARRY,
        ),
        (
            "the count is a carry's term",
            |x| *extended(x).2 = after(STARTS, 0, -1),
            EXTENDED,
        ),
    ]);
}

/// A word more in both counts: the first position that the token reads, taken away.
fn from_low(x: &mut Case) {
    let low = || (-1, entry(OTHER, 0, 0));
    extended(x).2.words.push(low());
    x.k.inputs[0].members.words.push(low());
    x.k.inputs[0].view.guards[2].words.push(low());
}

/// The window is the bound of the port's members, and all rows of the step count.
#[test]
fn a_step_of_more_rows_than_the_window_is_refused_by_name() {
    let run_in = |window: i64| {
        let mut x = case();
        from_low(&mut x);
        x.k.inputs[0].view.bounds[1] = c(window);
        checked(&x)
    };
    let named = |window: i64| {
        matches!(
            run_in(window),
            Err(Refusal::Failed { rule: Rule::Bindings, cause: STEP_PAST_WINDOW, site: Site { port: Some(0), .. }, ref values })
                if *values == vec![TOKENS]
        )
    };
    assert_eq!(
        [1, TOKENS - 1, TOKENS, TOKENS + 1].map(named),
        [true, true, false, false]
    );
    // Without the word there is no window to be longer than.
    assert_eq!(run(|_| {}), Ok(()));
}

#[test]
fn a_window_whose_first_position_is_not_taken_away_once_is_refused() {
    refused(&[
        (
            "added to the port's members",
            |x| {
                from_low(x);
                x.k.inputs[0].members.words[3].0 = 1;
            },
            EXTENDED,
        ),
        (
            "left out of the operand's count",
            |x| {
                from_low(x);
                extended(x).2.words.pop();
            },
            EXTENDED,
        ),
        (
            "left out of the port's members",
            |x| {
                from_low(x);
                x.k.inputs[0].members.words.pop();
            },
            EXTENDED,
        ),
        (
            "that of the token before, in the operand's count",
            |x| {
                from_low(x);
                extended(x).2.words[2].1.index.constant = -1;
            },
            EXTENDED,
        ),
        (
            "a port that counts the whole window itself",
            |x| {
                from_low(x);
                let all = extended(x).2.clone();
                x.k.inputs[0].members = all;
            },
            EXTENDED,
        ),
        (
            "the first token of the request counted twice",
            |x| {
                from_low(x);
                x.k.inputs[0].members.words[2].0 = 2;
            },
            EXTENDED,
        ),
    ]);
}

/// The items that the extended operand names.
fn own_items(x: &mut Case) -> &mut OwnItemsData {
    match &mut x.k.body[1].args[0] {
        OperandData::Extended { own, .. } => own,
        _ => panic!("body node 1 reads the rows"),
    }
}

/// The start's check that an operand names items of its call, on one plan of the unit alone.
fn within(edit: Edit) -> Result<(), Refusal> {
    within_of(edit)
}

fn within_of(edit: impl FnOnce(&mut Case)) -> Result<(), Refusal> {
    let mut x = case();
    edit(&mut x);
    let unit = UnitData {
        contract: ContractIx(0),
        binding: x.b,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let plan = PlanData {
        units: vec![unit],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: x.frame,
        captured: None,
        hints: vec![],
    };
    let decode = RegisteredSpec {
        id: String::new(),
        attributes: vec![],
    };
    let d = DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![decode],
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
        contracts: vec![x.k],
        plans: vec![plan],
    };
    check_operands_within(&d, &mut 0)
}

/// Places in `facts` of: the first request begins at 0 or before it, no request begins before 0,
/// and a request has the rows of its tokens.
const FIRST_AT_ZERO: usize = 5;
const NONE_BELOW_ZERO: usize = 11;
const HAS_ITS_ROWS: usize = 12;

/// Takes fact `i` out of what the step's tables come with.
fn without(x: &mut Case, i: usize) {
    x.k.events[0].int_pre.remove(i);
}

/// The window's first position with the fact that it is not below 0.
fn from_low_said(x: &mut Case) {
    from_low(x);
    let said = all(vec![count(1, N)], aff(c(0), vec![(1, entry(OTHER, 0, 0))]));
    x.k.events[0].int_pre.push(said);
}

#[test]
fn operands_that_name_items_of_their_call_pass() {
    assert_eq!(within(|_| {}), Ok(()));
    assert_eq!(within(from_low_said), Ok(()));
    // No operand that takes another item's value: nothing to bound.
    let none = within(|x| {
        x.k.events[0].int_pre.clear();
        for step in &mut x.k.body {
            step.args = vec![OperandData::Input(1)];
        }
    });
    assert_eq!(none, Ok(()));
}

/// Each change lets an operand name an item behind the reader or before the call's first, or takes
/// away the fact that forbids it.
#[test]
fn an_operand_that_may_name_no_item_of_its_call_is_refused() {
    let cases: &[(&str, Edit, u64)] = &[
        (
            "the last item is the one before the reader",
            |x| own_items(x).last.linear.constant = -1,
            0,
        ),
        (
            "the last item is the one behind the reader",
            |x| own_items(x).last.linear.constant = 1,
            0,
        ),
        (
            "every 4th item, not every one",
            |x| own_items(x).every = 4,
            0,
        ),
        (
            "one item more than the request has",
            |x| extended(x).2.linear.constant += 1,
            0,
        ),
        (
            "a request's first token goes on from the token before it",
            |x| {
                if let OperandData::Carry { cont, .. } = &mut x.k.body[2].args[0] {
                    *cont = after(STARTS, 0, 0);
                }
            },
            2,
        ),
        ("the rows' port has no pin", |x| x.k.inputs[0].pin = None, 0),
        (
            "the state's port is pinned by another table",
            |x| x.k.inputs[2].pin = pin(OTHER),
            2,
        ),
        (
            "no fact that a request begins at token 0 or behind it",
            |x| without(x, NONE_BELOW_ZERO),
            0,
        ),
        (
            "no fact that the first request begins at token 0",
            |x| without(x, FIRST_AT_ZERO),
            0,
        ),
        (
            "no fact that a request has the rows of its tokens",
            |x| without(x, HAS_ITS_ROWS),
            0,
        ),
        (
            "no fact that the first position read is not below 0",
            from_low,
            0,
        ),
    ];
    let wrong: Vec<_> = cases
        .iter()
        .filter_map(|(what, edit, port)| {
            let got = within(*edit);
            let named = matches!(
                &got,
                Err(Refusal::Failed { rule: Rule::Bindings, cause: ITEMS_UNBOUNDED, site, .. })
                    if site.port == Some(*port) && site.contract == Some(ContractIx(0))
            );
            (!named).then(|| format!("{what}: {got:?}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Tables that the host lays for a unit whose old rows it counts itself: how many a port has of
/// them, and how many blocks are closed at each token.
const HAD: u64 = 8;
const CLOSED: u64 = 9;
/// The positions of a block.
const BLOCK: i64 = 4;

/// The two conditions that token `x0` is one of request `d`.
fn own_of(d: u64) -> Vec<AffineData> {
    vec![
        aff(lin(0, vec![(1, dim(0))]), vec![(-1, entry(STARTS, 0, d))]),
        aff(lin(-1, vec![(-1, dim(0))]), vec![(1, entry(STARTS, 1, d))]),
    ]
}

/// `sign` times what request `d` had before the batch.
fn old_words(sign: i64, d: u64) -> Vec<(i64, WordData)> {
    let words = had(c(0), d).words;
    words.into_iter().map(|(k, w)| (sign * k, w)).collect()
}

fn under(bounds: Vec<LinearData>, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

/// Behind a window that begins at `OTHER[t]`, the host says how many old rows token `t` reads:
/// `HAD[t]`. The two facts say so: none is left out, and there are no more.
fn window_by_word(x: &mut Case) {
    let low = |k| (k, entry(OTHER, 0, 0));
    let old = &mut x.k.inputs[0];
    old.view.guards[2].words.push(low(-1));
    old.members = aff(c(0), vec![(1, entry(HAD, 0, 0))]);
    extended(x).2.words.push(low(-1));
    let both = || vec![count(1, N), count(1, S)];
    let at_least = [vec![(1, entry(HAD, 0, 0))], old_words(-1, 1), vec![low(1)]];
    let at_most = [old_words(1, 1), vec![low(-1), (-1, entry(HAD, 0, 0))]];
    let mut some = own_of(1);
    some.push(aff(c(-1), vec![(1, entry(HAD, 0, 0))]));
    let pre = &mut x.k.events[0].int_pre;
    pre.push(under(both(), own_of(1), aff(c(0), at_least.concat())));
    pre.push(under(both(), some, aff(c(0), at_most.concat())));
}

/// The rows stand for whole blocks: the port has `HAD[r]` of them, and token `t` goes on with the
/// tokens that each end one, up to the last block that is closed at it, `CLOSED[t]` in all.
fn blocks_by_word(x: &mut Case) {
    let old = &mut x.k.inputs[0];
    old.view.guards[2].linear = lin(-BLOCK, vec![(-BLOCK, dim(1))]);
    old.members = aff(c(0), vec![(1, entry(HAD, 0, 3))]);
    *extended(x).2 = aff(c(0), vec![(1, entry(CLOSED, 0, 0))]);
    let ends = |k: i64, d| vec![(k, entry(STARTS, 1, d)), (-k, entry(LENS, 0, d))];
    let closed = |k: i64| vec![(k * BLOCK, entry(CLOSED, 0, 0))];
    *own_items(x) = OwnItemsData {
        last: aff(c(-1), [ends(1, 3), closed(1)].concat()),
        every: BLOCK as u64,
    };
    let requests = || vec![count(1, S)];
    let both = || vec![count(1, N), count(1, S)];
    let at_least = [vec![(BLOCK, entry(HAD, 0, 0))], old_words(-1, 0)];
    let at_most = [old_words(1, 0), vec![(-BLOCK, entry(HAD, 0, 0))]];
    let mut whole = ends(-1, 1);
    whole.reverse();
    let mut all = ends(1, 1);
    all.reverse();
    let by = |constant, k| lin(constant, vec![(k, dim(0))]);
    let pre = &mut x.k.events[0].int_pre;
    pre.push(under(
        requests(),
        vec![],
        aff(c(BLOCK - 1), at_least.concat()),
    ));
    pre.push(under(requests(), vec![], aff(c(0), at_most.concat())));
    let whole = aff(by(1, 1), [whole, closed(-1)].concat());
    pre.push(under(both(), own_of(1), whole));
    let all = aff(by(BLOCK - 2, -1), [all, closed(1)].concat());
    pre.push(under(both(), own_of(1), all));
}

/// Where the host's facts begin.
const OF_THE_HOST: usize = HAS_ITS_ROWS + 1;

#[test]
fn operands_behind_a_port_that_the_host_counts_pass() {
    assert_eq!(within(window_by_word), Ok(()));
    assert_eq!(within(blocks_by_word), Ok(()));
}

/// Each change lets the operand name an item that is not of its request's in the call, or one that
/// is not there yet: the end of a block that is still open.
#[test]
fn an_operand_by_the_hosts_word_is_refused_where_a_fact_or_a_term_is_another() {
    let conclusion = |x: &mut Case, i: usize, by: i64| match &mut x.k.events[0].int_pre[i] {
        AssertData::AllHold { conclusion, .. } => conclusion.linear.constant += by,
        _ => panic!("a fact of the host"),
    };
    type Change<'a> = &'a dyn Fn(&mut Case);
    let cases: &[(&str, Edit, Change<'_>)] = &[
        (
            "no fact that no old row is left out",
            window_by_word,
            &|x| without(x, OF_THE_HOST),
        ),
        ("one old row may be left out", window_by_word, &|x| {
            conclusion(x, OF_THE_HOST, 1)
        }),
        ("the word of another table", window_by_word, &|x| {
            x.k.inputs[0].members = aff(c(0), vec![(1, entry(CLOSED, 0, 0))])
        }),
        (
            "the last item is one before the reader",
            window_by_word,
            &|x| own_items(x).last.linear.constant = -1,
        ),
        (
            "no fact that no old block is left out",
            blocks_by_word,
            &|x| without(x, OF_THE_HOST),
        ),
        (
            "the last block counts before it is closed",
            blocks_by_word,
            &|x| conclusion(x, OF_THE_HOST + 2, BLOCK),
        ),
        (
            "no fact that the last block is closed",
            blocks_by_word,
            &|x| without(x, OF_THE_HOST + 2),
        ),
        ("every item and not every 4th", blocks_by_word, &|x| {
            own_items(x).every = 1
        }),
        ("the last item is one further back", blocks_by_word, &|x| {
            own_items(x).last.linear.constant -= 1
        }),
        ("a block more than are closed", blocks_by_word, &|x| {
            extended(x).2.linear.constant = 1
        }),
    ];
    let wrong: Vec<_> = cases
        .iter()
        .filter_map(|(what, form, change)| {
            let got = within_of(|x| {
                form(x);
                change(x);
            });
            let named = matches!(
                &got,
                Err(Refusal::Failed { rule: Rule::Bindings, cause: ITEMS_UNBOUNDED, site, .. }) if site.port == Some(0)
            );
            (!named).then(|| format!("{what}: {got:?}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Another table of first tokens, as a unit that runs for two ranks has one for each.
const STARTS_2: u64 = 10;

/// Every word of the first table of first tokens reads the second one instead.
fn by_second(a: &mut AffineData) {
    for (_, w) in &mut a.words {
        if w.buffer == BufferIx(STARTS) {
            w.buffer = BufferIx(STARTS_2);
        }
    }
}

/// A second attention, over a port of its own that goes by the second table, whose facts are said.
fn two_tables(x: &mut Case) {
    let mut port = x.k.inputs[0].clone();
    port.view.guards.iter_mut().for_each(by_second);
    by_second(&mut port.members);
    if let Some(pin) = &mut port.pin {
        pin.guards.iter_mut().for_each(by_second);
    }
    let init = x.k.inputs.len() as u64;
    x.k.inputs.push(port);
    let mut node = x.k.body[1].clone();
    if let OperandData::Extended {
        init: from, count, ..
    } = &mut node.args[0]
    {
        *from = init;
        by_second(count);
    }
    x.k.body.push(node);
    for mut fact in facts() {
        if let AssertData::AllHold { conclusion, .. } = &mut fact {
            by_second(conclusion);
        }
        x.k.events[0].int_pre.push(fact);
    }
}

#[test]
fn each_operand_goes_by_the_table_of_its_own_port() {
    assert_eq!(within(two_tables), Ok(()));
    // Without one of its facts the second table bounds nothing, whatever is said of the first.
    let facts = facts().len();
    for of_second in [FIRST_AT_ZERO, NONE_BELOW_ZERO, HAS_ITS_ROWS] {
        let got = within_of(|x| {
            two_tables(x);
            without(x, facts + of_second);
        });
        let named = matches!(
            &got,
            Err(Refusal::Failed { rule: Rule::Bindings, cause: ITEMS_UNBOUNDED, site, .. }) if site.port == Some(3)
        );
        assert!(named, "{of_second}: {got:?}");
    }
}

/// An operand of one rank is not held against the table of another: its port's pin is by the second
/// table, and its count, its port's count or its port's pin alone by the first.
#[test]
fn an_operand_with_the_table_of_another_rank_is_refused() {
    let second = |x: &mut Case| {
        two_tables(x);
        x.k.body.len() - 1
    };
    let of_count = |x: &mut Case| {
        let at = second(x);
        let first = extended(x).2.clone();
        if let OperandData::Extended { count, .. } = &mut x.k.body[at].args[0] {
            *count = first;
        }
    };
    let of_port = |x: &mut Case| {
        second(x);
        x.k.inputs[3].members = x.k.inputs[0].members.clone();
    };
    let of_pin = |x: &mut Case| {
        second(x);
        x.k.inputs[3].pin = pin(STARTS);
    };
    type Fault<'a> = (&'a str, &'a dyn Fn(&mut Case));
    let faults: [Fault<'_>; 3] = [("count", &of_count), ("port", &of_port), ("pin", &of_pin)];
    for (what, fault) in faults {
        let got = within_of(fault);
        let named = matches!(
            &got,
            Err(Refusal::Failed { rule: Rule::Bindings, cause: ITEMS_UNBOUNDED, site, .. }) if site.port == Some(3)
        );
        assert!(named, "{what}: {got:?}");
    }
}

/// Changes the one node of a base.
fn change(base: &mut ExpansionNodes, edit: impl FnOnce(&mut NodeData)) {
    if let Some(Some(node)) = base.subs.get(0) {
        let mut node = node.clone();
        edit(&mut node);
        base.subs = Places::of(vec![Some(node)], None);
    }
}
