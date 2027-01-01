//! **A store of rows and an attention over the same pool as one unit** (`declared::is_joined`), on
//! contracts written by hand in the words of the mesh's own (`keeps` and `attends`): the attention
//! reads the rows from before the step in the pool, and the step's own as values of the unit. Each
//! fault is planted in that pair and refused by its cause.
//!
//! The sizes are small: pages of 4 rows, 2 pages a request, 3 requests, 2 numbers a key or value.
use coral_plan_devices::declared::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::model::value::WordKindData;

#[path = "goes_on/blocks.rs"]
mod blocks;
#[path = "goes_on/pieces.rs"]
mod pieces;
#[path = "goes_on/window.rs"]
mod window;

type Term = (i64, VarData);

/// Rows of a page, pages of a request, requests, numbers of a key or a value.
const PAGE: i64 = 4;
const ROW: i64 = 2;
const REQS: i64 = 3;
const WIDE: i64 = 2;
/// Bytes of a number, of a row's keys, of a row, of a page.
const W: i64 = 2;
const KEYS: i64 = W * WIDE;
const RB: i64 = 2 * KEYS;
const PB: i64 = PAGE * RB;
/// The most rows of a step.
const ROWS: i64 = 8;
/// Where the step's words lie in their one array: the slots, 8 bytes each, then the lengths and the
/// first rows, 4 bytes each.
const LENS: i64 = 2 * ROWS;
const STARTS: i64 = LENS + REQS;

/// The parameters: pages, live rows, live requests, and another count of requests.
const PAGES: u64 = 0;
const LIVE: u64 = 1;
const LIVE_REQS: u64 = 2;
const OTHER: u64 = 3;
/// The requests that the table has room for.
const HELD: u64 = 4;

/// The buffers: the step's words, the table, another table, and for each rank the pool, the keys,
/// the values, the queries and the results.
const WORDS: u64 = 0;
const TABLE: u64 = 1;
const OTHER_TABLE: u64 = 2;
const OF_RANK: u64 = 5;
const POOL: u64 = 3;
/// How many buffers the plan has: those of eight ranks.
const PLAN: u64 = POOL + 8 * OF_RANK;

const ROTATE: u64 = 1;
const PRODUCT: u64 = 2;
const ATTEND: u64 = 3;

fn d(k: u64) -> VarData {
    VarData::Dim(k)
}

fn p(k: u64) -> VarData {
    VarData::Param(ParamIx(k))
}

fn lin(constant: i64, terms: Vec<Term>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn sum(constant: i64, terms: Vec<Term>, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData {
        linear: lin(constant, terms),
        words,
    }
}

fn word(buffer: u64, kind: WordKindData, at: i64, terms: Vec<Term>) -> WordData {
    WordData {
        buffer: BufferIx(buffer),
        index: lin(at, terms),
        kind,
    }
}

/// `slots[t]`, `lens[r]`, the first row of request `r`, that of the next, and entry `p` of its row
/// of the table, where `t`, `r` and `p` are these coordinates.
fn slot(t: u64) -> WordData {
    word(WORDS, WordKindData::I64, 0, vec![(1, d(t))])
}

fn len(r: u64) -> WordData {
    word(WORDS, WordKindData::I32, LENS, vec![(1, d(r))])
}

fn first(r: u64) -> WordData {
    word(WORDS, WordKindData::I32, STARTS, vec![(1, d(r))])
}

fn end(r: u64) -> WordData {
    word(WORDS, WordKindData::I32, STARTS + 1, vec![(1, d(r))])
}

fn page(r: u64, p: u64) -> WordData {
    word(TABLE, WordKindData::I32, 0, vec![(ROW, d(r)), (1, d(p))])
}

/// `t` is a row of request `r`.
fn own(t: u64, r: u64) -> Vec<AffineData> {
    vec![
        sum(0, vec![(1, d(t))], vec![(-1, first(r))]),
        sum(-1, vec![(-1, d(t))], vec![(1, end(r))]),
    ]
}

fn cell(buffer: u64, offset: AffineData) -> CellData {
    CellData {
        buffer: BufferIx(buffer),
        offset,
        width: W as u64,
    }
}

fn view(bounds: Vec<LinearData>, guards: Vec<AffineData>, cells: Vec<CellData>) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells,
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// A value a row in buffer `b`.
fn rows(b: u64, n: LinearData) -> ViewData {
    let at = sum(0, vec![(KEYS, d(0)), (W, d(2))], vec![]);
    view(
        vec![n, lin(1, vec![]), lin(WIDE, vec![])],
        vec![],
        vec![cell(b, at)],
    )
}

fn live(param: u64) -> LinearData {
    lin(0, vec![(1, p(param))])
}

/// The key (`half` 0) or the value (1) of row `t` where `slots[t]` says, in `pool`.
fn stored(pool: u64, half: i64) -> ViewData {
    let place = || {
        cell(
            pool,
            sum(half * KEYS, vec![(PB, d(3)), (RB, d(4)), (W, d(2))], vec![]),
        )
    };
    let bounds = vec![
        live(LIVE),
        lin(1, vec![]),
        lin(WIDE, vec![]),
        live(PAGES),
        lin(PAGE, vec![]),
    ];
    let guards = vec![
        sum(0, vec![], vec![(1, slot(0))]),
        sum(0, vec![(PAGE, d(3)), (1, d(4))], vec![(-1, slot(0))]),
        sum(0, vec![(-PAGE, d(3)), (-1, d(4))], vec![(1, slot(0))]),
    ];
    let mut v = view(bounds, guards, vec![place()]);
    v.write_units = vec![place()];
    v
}

/// The bounds and the cell of a read of the pool by the table: every position of a request.
fn by_table(
    pool: u64,
    half: i64,
    guards: Vec<AffineData>,
    n: LinearData,
    s: LinearData,
) -> ViewData {
    let at = sum(
        half * KEYS,
        vec![(RB, d(5)), (W, d(2))],
        vec![(PB, page(3, 4))],
    );
    let bounds = vec![
        n,
        lin(PAGE * ROW, vec![]),
        lin(WIDE, vec![]),
        s,
        lin(ROW, vec![]),
        lin(PAGE, vec![]),
    ];
    let mut all = guards;
    all.push(sum(0, vec![(1, d(1)), (-PAGE, d(4)), (-1, d(5))], vec![]));
    all.push(sum(0, vec![(-1, d(1)), (PAGE, d(4)), (1, d(5))], vec![]));
    view(bounds, all, vec![cell(pool, at)])
}

/// The rows of the request up to `t`'s own, itself among them.
fn up_to_own(pool: u64, half: i64) -> PortData {
    let mut guards = own(0, 3);
    guards.push(sum(
        0,
        vec![(1, d(0)), (-1, d(1))],
        vec![(1, len(3)), (-1, end(3))],
    ));
    PortData {
        view: by_table(pool, half, guards, live(LIVE), live(LIVE_REQS)),
        members: sum(1, vec![(1, d(0))], vec![(1, len(3)), (-1, end(3))]),
        zero: vec![],
        mirror: None,
        pin: Some(PinData {
            guards: own(0, 3),
            count: live(LIVE_REQS),
        }),
    }
}

/// The rows of the request from before the step.
fn before(pool: u64, half: i64) -> PortData {
    let of = |r| vec![(1, len(r)), (-1, end(r)), (1, first(r))];
    let mut port = up_to_own(pool, half);
    port.view.guards[2] = sum(-1, vec![(-1, d(1))], of(3));
    port.members = sum(0, vec![], of(3));
    port
}

fn all(bounds: Vec<LinearData>, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

/// What the store asks of the slots, `s` being the parameter of the requests that it goes over.
fn slot_facts(s: u64) -> Vec<AssertData> {
    let taken = || vec![sum(0, vec![], vec![(1, slot(0))])];
    // Row `t` of request `r` at position `PAGE * p + i`.
    let here = || {
        let mut g = own(0, 1);
        let own_place = |c: i64| {
            sum(
                0,
                match c {
                    1 => vec![(PAGE, d(2)), (1, d(3)), (-1, d(0))],
                    _ => vec![(1, d(0)), (-PAGE, d(2)), (-1, d(3))],
                },
                vec![(-c, len(1)), (c, end(1))],
            )
        };
        g.extend([own_place(1), own_place(-1)]);
        g
    };
    let points = || vec![live(LIVE), live(s), lin(ROW, vec![]), lin(PAGE, vec![])];
    vec![
        all(
            vec![live(LIVE)],
            taken(),
            sum(-1, vec![(PAGE, p(PAGES))], vec![(-1, slot(0))]),
        ),
        all(
            points(),
            here(),
            sum(0, vec![(-1, d(3))], vec![(1, slot(0)), (-PAGE, page(1, 2))]),
        ),
        all(
            points(),
            here(),
            sum(0, vec![(1, d(3))], vec![(PAGE, page(1, 2)), (-1, slot(0))]),
        ),
        AssertData::Distinct {
            rank: 1,
            bounds: vec![live(LIVE)],
            guards: taken(),
            value: sum(0, vec![], vec![(1, slot(0))]),
        },
        AssertData::Apart {
            left: FamilyData {
                rank: 1,
                bounds: vec![live(LIVE)],
                guards: taken(),
                value: sum(0, vec![], vec![(1, slot(0))]),
            },
            right: FamilyData {
                rank: 3,
                bounds: vec![live(s), lin(ROW, vec![]), lin(PAGE, vec![])],
                guards: vec![sum(
                    -1,
                    vec![(-PAGE, d(1)), (-1, d(2))],
                    vec![(1, len(0)), (-1, end(0)), (1, first(0))],
                )],
                value: sum(0, vec![(1, d(2))], vec![(PAGE, page(0, 1))]),
            },
        },
    ]
}

/// Where the facts of [`slot_facts`] stand.
const BELOW: usize = 0;
const AT_LEAST: usize = 1;
const AT_MOST: usize = 2;
const DISTINCT: usize = 3;
const APART: usize = 4;

/// What the attention asks of the tables.
fn table_facts() -> Vec<AssertData> {
    let entries = || vec![lin(0, vec![(ROW, p(HELD))])];
    let entry = |c| vec![(c, word(TABLE, WordKindData::I32, 0, vec![(1, d(0))]))];
    let each = || vec![lin(REQS, vec![])];
    vec![
        all(vec![], vec![], sum(-REQS, vec![(1, p(HELD))], vec![])),
        all(vec![], vec![], sum(REQS, vec![(-1, p(LIVE_REQS))], vec![])),
        all(
            vec![live(LIVE_REQS)],
            vec![],
            sum(0, vec![], vec![(1, len(0)), (-1, end(0)), (1, first(0))]),
        ),
        all(entries(), vec![], sum(-1, vec![(1, p(PAGES))], entry(-1))),
        all(entries(), vec![], sum(0, vec![], entry(1))),
        all(each(), vec![], sum(0, vec![], vec![(1, first(0))])),
        all(
            each(),
            vec![],
            sum(0, vec![], vec![(1, end(0)), (-1, first(0))]),
        ),
        all(each(), vec![], sum(PAGE * ROW, vec![], vec![(-1, len(0))])),
    ]
}

/// Where some facts of [`table_facts`] stand.
const ROOM: usize = 0;
const REQUESTS: usize = 1;
const SOME_BEFORE: usize = 2;
const ENTRIES: usize = 4;
const FIRSTS: usize = 5;
const IN_ORDER: usize = 6;
const LENGTHS: usize = 7;

fn part(args: &[u64]) -> ContractData {
    let ptr = |b: &u64| ArgData::Ptr {
        buffer: BufferIx(*b),
        offset: sum(0, vec![], vec![]),
    };
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 1,
        digest: vec![7; 32],
        grid: vec![sum(1, vec![], vec![])],
        block: vec![],
        peer: None,
        args: args.iter().map(ptr).collect(),
        comm: None,
    };
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: vec![event],
        items: sum(0, vec![(1, p(LIVE))], vec![]),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn node(op: u64, args: Vec<OperandData>) -> BodyNodeData {
    BodyNodeData {
        op,
        args,
        len: sum(WIDE, vec![], vec![]),
    }
}

fn value(b: u64) -> PortData {
    PortData {
        view: rows(b, live(LIVE)),
        members: sum(1, vec![], vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

fn output(view: ViewData, source: OperandData) -> OutputData {
    let live = if view.rank == 5 {
        vec![view.guards[0].clone()]
    } else {
        vec![]
    };
    OutputData {
        view,
        source,
        live,
        pin: None,
    }
}

/// Buffer `n` of rank `rank`: 0 the pool, 1 the keys, 2 the values, 3 the queries, 4 the results.
fn of(rank: u64, n: u64) -> u64 {
    POOL + OF_RANK * rank + n
}

/// The store of `ranks` ranks, each in its own pool.
fn store(ranks: u64) -> ContractData {
    let args: Vec<u64> = (0..ranks)
        .flat_map(|r| [of(r, 1), of(r, 2), of(r, 0)])
        .chain([WORDS])
        .collect();
    let mut k = part(&args);
    for r in 0..ranks {
        let (event, at) = (&mut k.events[0], 2 * r);
        for (half, op, from) in [(0, ROTATE, of(r, 1)), (1, PRODUCT, of(r, 2))] {
            event.reads.push(rows(from, lin(ROWS, vec![])));
            event.writes.push(stored(of(r, 0), half));
            k.inputs.push(value(from));
            let n = at + half as u64;
            k.body.push(node(op, vec![OperandData::Input(n)]));
            let view = stored(of(r, 0), half);
            k.outputs.push(output(view, OperandData::Body(n)));
        }
    }
    k.events[0].int_pre = slot_facts(LIVE_REQS);
    k
}

/// The reads of the whole of each request.
fn pool_reads(pool: u64) -> [ViewData; 2] {
    [0, 1].map(|half| {
        let whole = sum(-1, vec![(-1, d(1))], vec![(1, len(3))]);
        by_table(
            pool,
            half,
            vec![whole],
            lin(ROWS, vec![]),
            lin(REQS, vec![]),
        )
    })
}

/// The attention of `ranks` ranks, each over its own pool.
fn attention(ranks: u64) -> ContractData {
    let args: Vec<u64> = (0..ranks)
        .flat_map(|r| [of(r, 3), of(r, 0), of(r, 4)])
        .chain([TABLE, WORDS])
        .collect();
    let mut k = part(&args);
    for r in 0..ranks {
        let event = &mut k.events[0];
        event.reads.push(rows(of(r, 3), lin(ROWS, vec![])));
        event.reads.extend(pool_reads(of(r, 0)));
        event.writes.push(rows(of(r, 4), lin(ROWS, vec![])));
        k.inputs.push(value(of(r, 3)));
        k.inputs
            .extend([0, 1].map(|half| up_to_own(of(r, 0), half)));
        let args = (3 * r..3 * r + 3).map(OperandData::Input).collect();
        k.body.push(node(ATTEND, args));
        let view = rows(of(r, 4), live(LIVE));
        k.outputs.push(output(view, OperandData::Body(r)));
    }
    k.events[0].int_pre = table_facts();
    k
}

/// Both as one unit.
fn unit(ranks: u64) -> ContractData {
    let (a, k) = (store(ranks), attention(ranks));
    let (first, then) = (&a.events[0], &k.events[0]);
    // The pointers of both, each buffer once.
    let of_store = (0..ranks).flat_map(|r| [of(r, 1), of(r, 2), of(r, 0)]);
    let of_attention = (0..ranks).flat_map(|r| [of(r, 3), of(r, 4)]);
    let args: Vec<u64> = of_store
        .chain([WORDS])
        .chain(of_attention)
        .chain([TABLE])
        .collect();
    let mut one = part(&args);
    let event = &mut one.events[0];
    event.reads = [&first.reads[..], &then.reads].concat();
    event.writes = [&first.writes[..], &then.writes].concat();
    event.int_pre = [&first.int_pre[..], &then.int_pre].concat();
    let (ports, nodes) = (a.inputs.len() as u64, a.body.len() as u64);
    one.inputs = a.inputs;
    one.body = a.body;
    one.outputs = a.outputs;
    for r in 0..ranks {
        let goes_on = |half: u64| OperandData::Extended {
            init: ports + 3 * r + 1 + half,
            body: 2 * r + half,
            count: up_to_own(of(r, 0), half as i64).members,
            own: OwnItemsData::up_to_reader(),
        };
        one.inputs.push(value(of(r, 3)));
        one.inputs.extend([0, 1].map(|half| before(of(r, 0), half)));
        let args = vec![OperandData::Input(ports + 3 * r), goes_on(0), goes_on(1)];
        one.body.push(node(ATTEND, args));
        let view = rows(of(r, 4), live(LIVE));
        one.outputs.push(output(view, OperandData::Body(nodes + r)));
    }
    one
}

type Said = Result<(), (usize, &'static str)>;

fn says(a: &ContractData, k: &ContractData, one: &ContractData) -> Said {
    is_joined(&vec![a, k], PLAN, one)
}

/// The pair has no joined contract: what the attention reads is neither handed on nor goes on.
fn no_rule(a: &ContractData, k: &ContractData, fault: &str) {
    assert_eq!(says(a, k, &unit(1)), Err((1, reads_written())), "{fault}");
}

/// The attention, with one of its ports changed.
fn other_port(change: impl Fn(&mut PortData)) -> ContractData {
    let mut k = attention(1);
    change(&mut k.inputs[1]);
    k
}

/// The store, with its facts changed.
fn other_facts(change: impl Fn(&mut Vec<AssertData>)) -> ContractData {
    let mut a = store(1);
    change(&mut a.events[0].int_pre);
    a
}

/// Every word of `f` that `is` names, moved to another place.
fn moved(f: &mut AssertData, is: impl Fn(&WordData) -> bool, to: impl Fn(&mut WordData)) {
    let at = |a: &mut AffineData| {
        for (_, w) in a.words.iter_mut().filter(|(_, w)| is(w)) {
            to(w);
        }
    };
    match f {
        AssertData::AllHold {
            guards, conclusion, ..
        } => {
            guards.iter_mut().for_each(at);
            at(conclusion);
        }
        AssertData::Distinct { guards, value, .. } => {
            guards.iter_mut().for_each(at);
            at(value);
        }
        AssertData::Apart { left, right } => {
            for f in [left, right] {
                f.guards.iter_mut().for_each(at);
                at(&mut f.value);
            }
        }
        AssertData::Stores { .. } => unreachable!("the pair asks nothing of a value"),
    }
}

#[test]
fn an_attention_goes_on_from_the_rows_that_a_store_left() {
    for ranks in [1, 8] {
        let one = unit(ranks);
        assert_eq!(says(&store(ranks), &attention(ranks), &one), Ok(()));
    }
}

/// **Whoever makes a plan says which of its parameters stands for each one of a kernel**, so a
/// store may be told another count of live requests than the attention behind it. Then its facts
/// hold and say too little: they name neither the rows of the requests past that count nor where
/// the step's own go.
#[test]
fn a_store_that_goes_over_other_requests_than_the_attention_is_refused() {
    let other = other_facts(|f| *f = slot_facts(OTHER));
    no_rule(&other, &attention(1), "both facts");
    for at in [AT_LEAST, AT_MOST, APART] {
        let one = other_facts(|f| f[at] = slot_facts(OTHER).swap_remove(at));
        no_rule(&one, &attention(1), &format!("fact {at}"));
    }
}

#[test]
fn a_store_that_does_not_ask_a_fact_is_refused() {
    for at in [BELOW, AT_LEAST, AT_MOST, DISTINCT, APART] {
        let without = other_facts(|f| {
            f.remove(at);
        });
        no_rule(&without, &attention(1), &format!("fact {at}"));
    }
}

#[test]
fn an_attention_that_does_not_ask_a_fact_is_refused() {
    for at in [
        ROOM,
        REQUESTS,
        SOME_BEFORE,
        ENTRIES,
        FIRSTS,
        IN_ORDER,
        LENGTHS,
    ] {
        let mut k = attention(1);
        k.events[0].int_pre.remove(at);
        no_rule(&store(1), &k, &format!("fact {at}"));
    }
}

/// A fact that an earlier part leaves is asked of the plan no more, so the unit would say nothing
/// of what its rows rest on: the port goes on only by facts that are still asked.
#[test]
fn a_fact_that_the_store_leaves_is_refused() {
    for at in [
        ROOM,
        REQUESTS,
        SOME_BEFORE,
        ENTRIES,
        FIRSTS,
        IN_ORDER,
        LENGTHS,
    ] {
        let mut a = store(1);
        a.events[0].int_post = vec![table_facts().swap_remove(at)];
        no_rule(&a, &attention(1), &format!("fact {at}"));
    }
}

/// The store goes over as many rows as the attention: with another count some of the step's rows
/// may be stored nowhere.
#[test]
fn a_store_of_another_count_of_rows_is_refused() {
    let mut a = store(1);
    for v in &mut a.events[0].writes {
        v.bounds[0] = live(OTHER);
    }
    for o in &mut a.outputs {
        o.view.bounds[0] = live(OTHER);
    }
    no_rule(&a, &attention(1), "the views alone");
    let count = |f: &mut AssertData| match f {
        AssertData::AllHold { bounds, .. } | AssertData::Distinct { bounds, .. } => {
            bounds[0] = live(OTHER);
        }
        AssertData::Apart { left, .. } => left.bounds[0] = live(OTHER),
        AssertData::Stores { .. } => unreachable!("the pair asks nothing of a value"),
    };
    let mut facts = store(1);
    facts.events[0].int_pre.iter_mut().for_each(count);
    no_rule(&facts, &attention(1), "the facts alone");
    a.events[0].int_pre.iter_mut().for_each(count);
    no_rule(&a, &attention(1), "both");
}

/// The facts are of the very words by which the attention reads.
#[test]
fn facts_of_other_tables_are_refused() {
    let table = |w: &WordData| w.buffer == BufferIx(TABLE);
    let at =
        |w: &WordData, all: &[i64]| w.buffer == BufferIx(WORDS) && all.contains(&w.index.constant);
    let lens = |w: &WordData| at(w, &[LENS]);
    let starts = |w: &WordData| at(w, &[STARTS, STARTS + 1]);
    let next = |w: &mut WordData| w.index.constant += 1;
    for at in [AT_LEAST, AT_MOST, APART] {
        let other = |w: &mut WordData| w.buffer = BufferIx(OTHER_TABLE);
        let a = other_facts(|f| moved(&mut f[at], table, other));
        no_rule(&a, &attention(1), &format!("another table, fact {at}"));
        let a = other_facts(|f| moved(&mut f[at], table, next));
        no_rule(
            &a,
            &attention(1),
            &format!("the table a word further on, fact {at}"),
        );
        let a = other_facts(|f| moved(&mut f[at], lens, next));
        no_rule(&a, &attention(1), &format!("other lengths, fact {at}"));
        let a = other_facts(|f| moved(&mut f[at], starts, next));
        no_rule(&a, &attention(1), &format!("other first rows, fact {at}"));
    }
}

/// Every word of contract `k`, in its views, counts, pins, facts and operands.
fn each_word(k: &mut ContractData, to: &dyn Fn(&mut WordData)) {
    let sum = |a: &mut AffineData| a.words.iter_mut().for_each(|(_, w)| to(w));
    let view = |v: &mut ViewData| {
        v.guards.iter_mut().for_each(sum);
        let cells = v.cells.iter_mut().chain(&mut v.write_units);
        cells.for_each(|c| sum(&mut c.offset));
    };
    for e in &mut k.events {
        e.reads.iter_mut().chain(&mut e.writes).for_each(view);
        let facts = e.int_pre.iter_mut().chain(&mut e.int_post);
        facts.for_each(|f| moved(f, |_| true, to));
    }
    for q in &mut k.inputs {
        view(&mut q.view);
        sum(&mut q.members);
        q.pin.iter_mut().flat_map(|p| &mut p.guards).for_each(sum);
    }
    for a in k.body.iter_mut().flat_map(|n| &mut n.args) {
        if let OperandData::Extended { count, .. } = a {
            sum(count);
        }
    }
    for o in &mut k.outputs {
        view(&mut o.view);
        o.live.iter_mut().for_each(sum);
    }
}

/// **Each part is right by itself, and the two do not speak of one table**: the store's facts, all
/// of them, go by a table that begins at another word of the same buffer than the attention's. They
/// say nothing then of what the attention reads. With one base for both the pair is the join.
#[test]
fn two_parts_with_tables_at_two_words_of_one_buffer_are_refused() {
    type Is = fn(&WordData) -> bool;
    let tables: [(&str, Is); 3] = [
        ("the first rows", |w| {
            w.buffer == BufferIx(WORDS) && [STARTS, STARTS + 1].contains(&w.index.constant)
        }),
        ("the lengths", |w| {
            w.buffer == BufferIx(WORDS) && w.index.constant == LENS
        }),
        ("the pages", |w| w.buffer == BufferIx(TABLE)),
    ];
    for (table, is) in tables {
        // Behind all that lies there: no word of the one table is one of the other.
        let further = |k: &mut ContractData| {
            each_word(k, &|w| {
                if is(w) {
                    w.index.constant += 64;
                }
            });
        };
        let (mut a, mut k, mut one) = (store(1), attention(1), unit(1));
        further(&mut a);
        no_rule(
            &a,
            &attention(1),
            &format!("{table}: the store's further on"),
        );
        further(&mut k);
        no_rule(
            &store(1),
            &k,
            &format!("{table}: the attention's further on"),
        );
        further(&mut one);
        assert_eq!(says(&a, &k, &one), Ok(()), "{table}: both further on");
    }
}

/// Only a port that ends with the row itself goes on: with other ends the last value of the unit
/// would stand for another row.
#[test]
fn a_port_with_another_end_is_refused() {
    let shorter = other_port(|q| {
        q.members.linear.constant = 0;
        q.view.guards[2].linear.constant = -1;
    });
    no_rule(&store(1), &shorter, "it ends before the row itself");
    let whole = other_port(|q| {
        q.members = sum(0, vec![], vec![(1, len(3))]);
        q.view.guards[2] = sum(-1, vec![(-1, d(1))], vec![(1, len(3))]);
    });
    no_rule(&store(1), &whole, "it reads the whole request");
    let next = other_port(|q| {
        let to = |a: &mut AffineData| {
            a.words.iter_mut().for_each(|(_, w)| w.index.constant += 1);
        };
        to(&mut q.members);
        q.view.guards[..3].iter_mut().for_each(to);
        q.pin
            .as_mut()
            .expect("a pin")
            .guards
            .iter_mut()
            .for_each(to);
    });
    no_rule(&store(1), &next, "the rows of the next request");
}

/// The words by which a row finds its request are those by which the positions are counted.
#[test]
fn a_pin_over_another_table_than_the_count_is_refused() {
    let other = |a: &mut AffineData| {
        for (_, w) in &mut a.words {
            w.buffer = BufferIx(OTHER_TABLE);
        }
    };
    let pin = other_port(|q| {
        q.pin
            .as_mut()
            .expect("a pin")
            .guards
            .iter_mut()
            .for_each(other);
        q.view.guards[..2].iter_mut().for_each(other);
    });
    no_rule(&store(1), &pin, "the pin and its guards");
    let count = other_port(|q| {
        let end = |a: &mut AffineData| a.words[1].1.buffer = BufferIx(OTHER_TABLE);
        end(&mut q.members);
        end(&mut q.view.guards[2]);
    });
    no_rule(&store(1), &count, "the end in the count");
}

/// A window leaves out rows of the step itself, where a request has more of them than it is wide.
#[test]
fn a_port_that_leaves_rows_out_is_refused() {
    let window = other_port(|q| {
        let near = sum(
            1,
            vec![(1, d(1)), (-1, d(0))],
            vec![(-1, len(3)), (1, end(3))],
        );
        q.view.guards.push(near);
    });
    no_rule(&store(1), &window, "a window");
}

/// What the store writes for the other half of a row, and rows at other bytes or of another width.
#[test]
fn a_port_over_another_place_is_refused() {
    type Fault = (&'static str, fn(&mut PortData));
    let faults: [Fault; 5] = [
        ("a table with shorter rows", |q| {
            q.view.cells[0].offset.words[0].1.index.terms[0].0 = 1;
        }),
        ("half a row further on", |q| {
            q.view.cells[0].offset.linear.constant += W;
        }),
        ("rows that lie closer", |q| {
            q.view.cells[0].offset.linear.terms[0].0 = KEYS;
        }),
        ("another format", |q| q.view.codec = 1),
        ("a number less", |q| q.view.bounds[2] = lin(1, vec![])),
    ];
    for (fault, change) in faults {
        no_rule(&store(1), &other_port(change), fault);
    }
}

/// The keys go on from the keys: the unit that takes the values for them is not the join.
#[test]
fn the_values_for_the_keys_are_refused() {
    let mut one = unit(1);
    let OperandData::Extended { body, .. } = &mut one.body[2].args[1] else {
        unreachable!()
    };
    *body = 1;
    let said = says(&store(1), &attention(1), &one);
    assert_eq!(said, Err((2, other_ports())));
}

/// The port of the joined contract ends before the step's own rows, neither later nor earlier.
#[test]
fn a_cut_port_with_another_end_is_refused() {
    for by in [1, -1] {
        let mut one = unit(1);
        one.inputs[3].members.linear.constant += by;
        one.inputs[3].view.guards[2].linear.constant += by;
        let said = says(&store(1), &attention(1), &one);
        assert_eq!(said, Err((2, other_ports())), "{by}");
    }
    let mut one = unit(1);
    one.inputs[3] = up_to_own(of(0, 0), 0);
    let said = says(&store(1), &attention(1), &one);
    assert_eq!(said, Err((2, other_ports())), "not cut at all");
}

/// A merged contract that no longer asks what the store asks.
#[test]
fn a_unit_that_lost_a_fact_is_refused() {
    for at in [BELOW, AT_LEAST, AT_MOST, DISTINCT, APART] {
        let mut one = unit(1);
        one.events[0].int_pre.remove(at);
        let said = says(&store(1), &attention(1), &one);
        assert_eq!(said, Err((2, other_ports())), "fact {at}");
    }
}

/// All that the store writes into the pool goes to the same rows, and no part of a row on another.
#[test]
fn a_store_with_another_write_in_the_pool_is_refused() {
    let with = |change: fn(&mut ViewData)| {
        let mut a = store(1);
        change(&mut a.events[0].writes[1]);
        change(&mut a.outputs[1].view);
        a
    };
    let onto = with(|v| {
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            c.offset.linear.constant = W;
        }
    });
    no_rule(&onto, &attention(1), "the values on the keys");
    let elsewhere = with(|v| {
        v.guards.truncate(1);
    });
    no_rule(&elsewhere, &attention(1), "values in every row");
    let mut twice = store(1);
    let (w, o) = (twice.events[0].writes[0].clone(), twice.outputs[0].clone());
    twice.events[0].writes.push(w);
    twice.outputs.push(o);
    no_rule(&twice, &attention(1), "the keys twice");
}

/// A page has to hold its rows, and a row's numbers must not lie on each other: else a row that
/// nobody stored is overwritten all the same.
#[test]
fn rows_that_overlap_are_refused() {
    let thinner = |a: &mut AffineData, was: i64, now: i64| {
        let terms = a.linear.terms.iter_mut().map(|t| &mut t.0);
        let words = a.words.iter_mut().map(|w| &mut w.0);
        for c in terms.chain(words).filter(|c| **c == was) {
            *c = now;
        }
    };
    for (fault, was, now) in [
        ("a page shorter than its rows", PB, PB - RB),
        ("numbers closer than they are wide", W, 1),
    ] {
        let (mut a, mut k) = (store(1), attention(1));
        for v in a.events[0].writes.iter_mut() {
            thinner(&mut v.cells[0].offset, was, now);
            thinner(&mut v.write_units[0].offset, was, now);
        }
        for o in &mut a.outputs {
            thinner(&mut o.view.cells[0].offset, was, now);
            thinner(&mut o.view.write_units[0].offset, was, now);
        }
        for q in &mut k.inputs[1..] {
            thinner(&mut q.view.cells[0].offset, was, now);
        }
        for v in &mut k.events[0].reads[1..] {
            thinner(&mut v.cells[0].offset, was, now);
        }
        no_rule(&a, &k, fault);
    }
}

/// Rank 4's rows are not those of rank 0's pool: a unit that names them so is not the join.
#[test]
fn another_ranks_rows_are_refused() {
    let nodes = 16;
    let taken = |one: &mut ContractData, half: usize, of: u64| {
        let OperandData::Extended { body, .. } = &mut one.body[nodes].args[1 + half] else {
            unreachable!()
        };
        assert_eq!(*body, half as u64);
        *body = of;
    };
    for half in [0, 1] {
        let mut one = unit(8);
        taken(&mut one, half, 8 + half as u64);
        let said = says(&store(8), &attention(8), &one);
        assert_eq!(said, Err((2, other_ports())), "half {half}");
    }
    // The store puts rank 4's keys into rank 0's pool and the other way round. Then these are what
    // rank 0 reads, and the unit that has its own keys there is not the join.
    let mut crossed = store(8);
    crossed.outputs[0].source = OperandData::Body(8);
    crossed.outputs[8].source = OperandData::Body(0);
    let mut one = unit(8);
    one.outputs[0].source = OperandData::Body(8);
    one.outputs[8].source = OperandData::Body(0);
    let said = says(&crossed, &attention(8), &one);
    assert_eq!(said, Err((2, other_ports())), "its own keys");
    taken(&mut one, 0, 8);
    let OperandData::Extended { body, .. } = &mut one.body[nodes + 4].args[1] else {
        unreachable!()
    };
    *body = 0;
    assert_eq!(says(&crossed, &attention(8), &one), Ok(()));
}

/// The attention reads where a rank stores that is no part of this store.
#[test]
fn a_pool_that_no_rank_stores_into_is_read_from_memory() {
    let mut one = unit(1);
    let mut k = attention(1);
    let pool = of(4, 0);
    for v in &mut k.events[0].reads[1..] {
        v.cells[0].buffer = BufferIx(pool);
    }
    for q in &mut k.inputs[1..] {
        q.view.cells[0].buffer = BufferIx(pool);
    }
    // The rows of the step lie there from before it, or not at all: nothing goes on.
    let said = says(&store(1), &k, &one);
    assert_eq!(said, Err((2, other_ports())));
    for half in [0, 1] {
        one.events[0].reads[3 + half].cells[0].buffer = BufferIx(pool);
        one.inputs[3 + half] = up_to_own(pool, half as i64);
        one.body[2].args[1 + half] = OperandData::Input(3 + half as u64);
    }
    assert_eq!(says(&store(1), &k, &one), Ok(()));
}

/// **A port that says it is a copy of the one that goes on is refused**, and so is one of those
/// that go on that says it of itself: behind the rows from before the step stand values of the
/// unit, and no port is left to compare them with.
#[test]
fn a_copy_of_a_port_that_goes_on_is_refused() {
    let mut beside = attention(1);
    beside.inputs.push(PortData {
        mirror: Some(1),
        ..value(0)
    });
    let mut itself = attention(1);
    itself.inputs[2].mirror = Some(1);
    for (fault, k) in [("of the keys", beside), ("the values", itself)] {
        let said = says(&store(1), &k, &unit(1));
        assert_eq!(said, Err((1, copy_not_kept())), "{fault}");
    }
}

/// A port that goes on is what a node takes, and nothing else: it is no value that an output could
/// store, and no state that a run of rows starts from.
#[test]
fn such_a_port_elsewhere_than_at_a_node_is_refused() {
    let mut copies = attention(1);
    copies.outputs[0].source = OperandData::Input(1);
    let mut starts = attention(1);
    starts.body[0].args[1] = OperandData::Carry {
        init: 1,
        body: 0,
        cont: sum(-1, vec![(1, d(0))], vec![]),
    };
    let mut extends = attention(1);
    extends.body[0].args[1] = OperandData::Extended {
        init: 1,
        body: 0,
        count: sum(1, vec![(1, d(0))], vec![]),
        own: OwnItemsData::up_to_reader(),
    };
    for (fault, k) in [
        ("copied", copies),
        ("a state", starts),
        ("extended", extends),
    ] {
        let said = says(&store(1), &k, &unit(1));
        assert_eq!(said, Err((1, no_operand())), "{fault}");
    }
}

/// The store of a value that comes from memory: no node of the unit made it.
#[test]
fn a_store_of_what_it_was_given_is_refused() {
    let mut a = store(1);
    a.outputs[0].source = OperandData::Input(0);
    no_rule(&a, &attention(1), "the keys are a port's");
}
