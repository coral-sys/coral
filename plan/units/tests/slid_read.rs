//! The paged read through a window, and the read of a whole group of positions, as plan data: what
//! their points mean on small tables, that the check takes them, and each planted fault with its
//! cause. Pages that have left stand at the front of no table line: entry `p` of a request holds
//! page `p + FIRST[request]`.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_units::group_read::*;
use coral_plan_units::paged_read::*;
use coral_plan_units::read_check::*;
use coral_plan_units::window_read_check::*;
use coral_plan_units::unit_packed_out::{check_unit_packed_out, PACKED_DECLARED};
use coral_plan_units::kept_points::*;
use coral_plan_units::port_points::*;
use coral_plan_units::unit_port::*;
use coral_spec::model::value::WordKindData;

const KV: BufferIx = BufferIx(0);
const PAGES: BufferIx = BufferIx(1);
const LENGTHS: BufferIx = BufferIx(2);
const STARTS: BufferIx = BufferIx(3);
const FIRST: BufferIx = BufferIx(4);
const LOW: BufferIx = BufferIx(5);
/// How many positions the kernel counts on the pages that a request still lists.
const LISTED: BufferIx = BufferIx(6);
/// The position after the last one of each token's group.
const HIGH: BufferIx = BufferIx(7);
/// A pool of values that are kept once a block, and the place that each batch token has there, or
/// -1.
const KEPT: BufferIx = BufferIx(8);
const SLOTS: BufferIx = BufferIx(9);
/// Tokens and requests that are not padding: launch parameters.
const TOKENS: u64 = 0;
const REQUESTS: u64 = 1;
/// The pages of that pool.
const KEPT_PAGES: u64 = 2;
/// The most batch tokens of a record.
const MOST_TOKENS: i64 = 4096;

/// The numbers of a plan's read: positions a page, the window, table entries a request, the longest
/// request, and the requests that the tables have room for.
#[derive(Clone, Copy)]
struct Class {
    page: i64,
    window: i64,
    entries: i64,
    longest: i64,
    requests: i64,
}

const ELEMS: i64 = 2;
const SMALL: Class = Class {
    page: 4,
    window: 6,
    entries: 3,
    longest: 64,
    requests: 4,
};
/// Gemma 3's local layers at 128K positions: 65 pages of 16 hold a window of 1,024 that starts
/// inside a page; the kernels load the entries in pairs, so a token has 66.
const SERVED: Class = Class {
    page: 16,
    window: 1024,
    entries: 66,
    longest: 131_072,
    requests: 32,
};

fn dims(constant: i64, terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect(),
        stride_terms: vec![],
    }
}

fn count_of(p: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(p)))],
        stride_terms: vec![],
    }
}

/// Entry `coordinate d + more` of an i32 table.
fn at(buffer: BufferIx, more: i64, d: u64) -> WordData {
    WordData {
        buffer,
        index: dims(more, &[(1, d)]),
        kind: WordKindData::I32,
    }
}

fn sum(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

/// Token `t` is one of request `d`'s.
fn request_holds_token(d: u64) -> Vec<AffineData> {
    vec![
        sum(dims(0, &[(1, 0)]), vec![(-1, at(STARTS, 0, d))]),
        sum(dims(-1, &[(-1, 0)]), vec![(1, at(STARTS, 1, d))]),
    ]
}

fn pin() -> PinData {
    PinData {
        guards: request_holds_token(3),
        count: count_of(REQUESTS),
    }
}

/// `k` times (the token's own position plus one, less its first position), plus what `linear` adds
/// to the token's place `t + 1`.
fn kept(linear: LinearData, k: i64, d: u64) -> AffineData {
    sum(
        linear,
        vec![
            (k, at(LENGTHS, 0, d)),
            (-k, at(STARTS, 1, d)),
            (-k, at(LOW, 0, 0)),
        ],
    )
}

fn port(c: Class) -> PortData {
    let split = |k: i64| {
        let words = vec![(k, at(LOW, 0, 0)), (-k * c.page, at(FIRST, 0, 3))];
        sum(dims(0, &[(k, 1), (-k * c.page, 4), (-k, 5)]), words)
    };
    let mut guards = request_holds_token(3);
    let place = sum(
        dims(-1, &[(-c.page, 4), (-1, 5)]),
        vec![(1, at(LISTED, 0, 3))],
    );
    guards.extend([
        kept(dims(0, &[(1, 0), (-1, 1)]), 1, 3),
        split(1),
        split(-1),
        place,
    ]);
    let entry = WordData {
        buffer: PAGES,
        index: dims(0, &[(c.entries, 3), (1, 4)]),
        kind: WordKindData::I32,
    };
    // Elements of 2 bytes, so a cached position has 4 and a page 4 for each position.
    let offset = sum(dims(0, &[(4, 5), (2, 2)]), vec![(4 * c.page, entry)]);
    let bounds = vec![
        count_of(TOKENS),
        dims(c.window, &[]),
        dims(ELEMS, &[]),
        count_of(REQUESTS),
        dims(c.entries, &[]),
        dims(c.page, &[]),
    ];
    let cells = vec![CellData {
        buffer: KV,
        offset,
        width: 2,
    }];
    let view = ViewData {
        rank: 6,
        bounds,
        guards,
        cells,
        write_units: vec![],
        codec: 0,
        lane: dims(0, &[]),
    };
    PortData {
        view,
        members: kept(dims(1, &[(1, 0)]), 1, 3),
        zero: vec![],
        mirror: None,
        pin: Some(pin()),
    }
}

/// Member `j` of token `t`: position `LOW[t] + j` of the token's request.
fn name() -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: sum(dims(0, &[(1, 3)]), vec![]),
        index: sum(dims(0, &[(1, 1)]), vec![(1, at(LOW, 0, 0))]),
        element: sum(dims(0, &[(1, 2)]), vec![]),
        pin: Some(pin()),
    }
}

fn fact(bounds: Vec<LinearData>, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

/// The facts of the read, and the cause when each is gone.
fn facts(c: Class) -> Vec<(AssertData, &'static str)> {
    let whole = || vec![dims(c.requests, &[])];
    let (requests, tokens) = (|| vec![count_of(REQUESTS)], || vec![count_of(TOKENS)]);
    let both = || vec![count_of(TOKENS), count_of(REQUESTS)];
    let none = || dims(0, &[]);
    let head = WordData {
        buffer: STARTS,
        index: dims(0, &[]),
        kind: WordKindData::I32,
    };
    let end = WordData {
        buffer: STARTS,
        index: count_of(REQUESTS),
        kind: WordKindData::I32,
    };
    let less_tokens = LinearData {
        terms: vec![(-1, VarData::Param(ParamIx(TOKENS)))],
        ..none()
    };
    let mut moved = request_holds_token(1);
    moved.push(sum(dims(-1, &[]), vec![(1, at(LOW, 0, 0))]));
    let grows = sum(none(), vec![(1, at(STARTS, 1, 0)), (-1, at(STARTS, 0, 0))]);
    let own = sum(
        none(),
        vec![
            (1, at(LENGTHS, 0, 0)),
            (-1, at(STARTS, 1, 0)),
            (1, at(STARTS, 0, 0)),
        ],
    );
    let room = sum(
        dims(c.entries * c.page, &[]),
        vec![(-1, at(LENGTHS, 0, 0)), (c.page, at(FIRST, 0, 0))],
    );
    let lists = sum(
        none(),
        vec![
            (1, at(LISTED, 0, 0)),
            (-1, at(LENGTHS, 0, 0)),
            (c.page, at(FIRST, 0, 0)),
        ],
    );
    vec![
        (fact(whole(), vec![], grows), READ_STARTS),
        (
            fact(vec![], vec![], sum(none(), vec![(-1, head)])),
            READ_FIRST,
        ),
        (
            fact(vec![], vec![], sum(less_tokens, vec![(1, end)])),
            READ_LAST,
        ),
        (
            fact(
                whole(),
                vec![],
                sum(dims(c.longest, &[]), vec![(-1, at(LENGTHS, 0, 0))]),
            ),
            WINDOW_READ_LONGEST,
        ),
        (fact(requests(), vec![], own), READ_TOKENS),
        (
            fact(requests(), vec![], sum(none(), vec![(1, at(FIRST, 0, 0))])),
            WINDOW_READ_FIRST,
        ),
        (
            fact(tokens(), vec![], sum(none(), vec![(1, at(LOW, 0, 0))])),
            WINDOW_READ_LOW,
        ),
        (fact(requests(), vec![], room), WINDOW_READ_FITS),
        (fact(requests(), vec![], lists), WINDOW_READ_COUNTED),
        (
            fact(
                both(),
                request_holds_token(1),
                sum(none(), vec![(1, at(LOW, 0, 0)), (-c.page, at(FIRST, 0, 1))]),
            ),
            WINDOW_READ_LEFT,
        ),
        (
            fact(
                both(),
                request_holds_token(1),
                kept(dims(c.window - 1, &[(-1, 0)]), -1, 1),
            ),
            WINDOW_READ_MOST,
        ),
        (
            fact(both(), moved, kept(dims(1 - c.window, &[(1, 0)]), 1, 1)),
            WINDOW_READ_LEAST,
        ),
    ]
}

// ---------------------------------------------------------------- What it means
/// The tables of one step, by buffer, and the live tokens and requests.
struct Run {
    tables: [Vec<i64>; 8],
    params: [i64; 2],
}

impl Run {
    fn linear(&self, l: &LinearData, pt: &[i64]) -> i64 {
        let var = |v: &VarData| match v {
            VarData::Dim(d) => pt[*d as usize],
            VarData::Param(p) => self.params[p.0 as usize],
            VarData::ItemDiv(_) | VarData::ItemMod(_) => {
                unreachable!("no item digit in these views")
            }
        };
        l.constant + l.terms.iter().map(|(k, v)| k * var(v)).sum::<i64>()
    }

    fn sum(&self, a: &AffineData, pt: &[i64]) -> i64 {
        let word =
            |w: &WordData| self.tables[w.buffer.0 as usize][self.linear(&w.index, pt) as usize];
        self.linear(&a.linear, pt) + a.words.iter().map(|(k, w)| k * word(w)).sum::<i64>()
    }

    /// The points of a box where the guards hold.
    fn points(&self, bounds: &[LinearData], guards: &[AffineData]) -> Vec<Vec<i64>> {
        let mut all = vec![vec![]];
        for b in bounds {
            let n = self.linear(b, &[]);
            all = all
                .iter()
                .flat_map(|p: &Vec<i64>| (0..n).map(move |x| [&p[..], &[x]].concat()))
                .collect();
        }
        all.retain(|p| guards.iter().all(|g| self.sum(g, p) >= 0));
        all
    }

    fn holds(&self, a: &AssertData) -> bool {
        let AssertData::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = a
        else {
            unreachable!("only such facts here")
        };
        self.points(bounds, guards)
            .iter()
            .all(|p| self.sum(conclusion, p) >= 0)
    }

    /// The causes of the facts that fail.
    fn broken(&self, c: Class) -> Vec<&'static str> {
        facts(c)
            .iter()
            .filter(|(a, _)| !self.holds(a))
            .map(|(_, cause)| *cause)
            .collect()
    }
}

/// Request 0 decodes 3 tokens up to length 30 and has given its first 5 pages back; request 1 takes
/// a prompt of 7 in, the last 3 of it here, so its tokens go past the window's length inside the
/// step; request 2 has no token; request 3 is padding.
fn run() -> Run {
    let pages = vec![
        8, 3, 5, /* */ 1, 7, 0, /* */ 2, 0, 0, /* */ 0, 0, 0,
    ];
    let low = vec![22, 23, 24, 0, 0, 1];
    Run {
        tables: [
            vec![],
            pages,
            vec![30, 7, 4, 0],
            vec![0, 3, 6, 6, 6],
            vec![5, 0, 0, 0],
            low,
            vec![10, 7, 4, 0],
            vec![],
        ],
        params: [6, 3],
    }
}

/// Each live token's request and own position.
const OWN: [(i64, i64); 6] = [(0, 27), (0, 28), (0, 29), (1, 4), (1, 5), (1, 6)];

#[test]
fn a_token_reads_the_last_positions_of_its_request_once() {
    let (run, port, name) = (run(), port(SMALL), name());
    assert_eq!(run.broken(SMALL), [""; 0]);
    let points = run.points(&port.view.bounds, &port.view.guards);
    let mut seen = 0;
    for (t, (request, own)) in OWN.iter().enumerate() {
        let from = (own + 1 - SMALL.window).max(0);
        let members = run.sum(&port.members, &[t as i64, 0, 0, *request]);
        assert_eq!(members, own + 1 - from, "token {t}");
        for j in 0..members {
            let position = from + j;
            let key = |a: &AffineData| run.sum(a, &[t as i64, j, 0, *request]);
            assert_eq!((key(&name.group), key(&name.index)), (*request, position));
            // The page's place in the table counts from the first page that the request still
            // lists.
            let entry = position / SMALL.page - run.tables[4][*request as usize];
            let page = run.tables[1][(request * SMALL.entries + entry) as usize];
            for e in 0..ELEMS {
                let here: Vec<_> = points
                    .iter()
                    .filter(|p| p[..3] == [t as i64, j, e])
                    .collect();
                assert_eq!(here.len(), 1, "token {t} member {j}");
                assert_eq!(
                    run.sum(&port.view.cells[0].offset, here[0]),
                    16 * page + 4 * (position % SMALL.page) + 2 * e
                );
                seen += 1;
            }
        }
    }
    assert_eq!(points.len(), seen, "no point beside the members'");
}

/// Each wrong word breaks the fact it is for, and no other says so first.
#[test]
fn a_wrong_word_breaks_its_fact() {
    let broken = |table: BufferIx, entry: usize, value: i64| {
        let mut r = run();
        r.tables[table.0 as usize][entry] = value;
        r.broken(SMALL)
    };
    // The first page is one too late, so a token's first positions are on a page that has left, or
    // lies before page 0.
    assert_eq!(broken(FIRST, 0, 6), [WINDOW_READ_LEFT]);
    assert_eq!(
        broken(FIRST, 2, -1),
        [WINDOW_READ_FIRST, WINDOW_READ_COUNTED]
    );
    // It is later than the request is long.
    assert_eq!(broken(FIRST, 0, 8), [WINDOW_READ_LEFT]);
    // Pages stay listed that have no table entry.
    assert_eq!(broken(FIRST, 0, 4), [WINDOW_READ_FITS, WINDOW_READ_COUNTED]);
    // The kernel is told of one position too few, or of one request's by another's number.
    assert_eq!(broken(LISTED, 0, 9), [WINDOW_READ_COUNTED]);
    assert_eq!(broken(LISTED, 1, 4), [WINDOW_READ_COUNTED]);
    // The first position is one too late, so a position is left out, or one too early; or before
    // position 0.
    assert_eq!(broken(LOW, 1, 24), [WINDOW_READ_LEAST]);
    assert_eq!(broken(LOW, 1, 22), [WINDOW_READ_MOST]);
    assert_eq!(broken(LOW, 4, 1), [WINDOW_READ_LEAST]);
    assert_eq!(broken(LOW, 3, -1), [WINDOW_READ_LOW, WINDOW_READ_LEFT]);
}

/// Two steps of one token in the served class. At own position 2,000 a first page of 100 has
/// positions 977 to 1,599 on pages that have left; at own position 0 a first page of -1 reads page
/// 0's positions through table entry 1.
#[test]
fn the_two_planted_steps_break_their_fact() {
    let step = |own: i64, first: i64, low: i64| {
        let pages = vec![0; (SERVED.requests * SERVED.entries) as usize];
        let wide = |x: i64| [vec![x], vec![0; SERVED.requests as usize - 1]].concat();
        let starts = [vec![0], vec![1; SERVED.requests as usize]].concat();
        Run {
            tables: [
                vec![],
                pages,
                wide(own + 1),
                starts,
                wide(first),
                vec![low],
                wide(own + 1 - SERVED.page * first),
                vec![],
            ],
            params: [1, 1],
        }
        .broken(SERVED)
    };
    assert_eq!(step(2000, 61, 977), [""; 0]);
    assert_eq!(step(2000, 100, 977), [WINDOW_READ_LEFT]);
    assert_eq!(step(0, 0, 0), [""; 0]);
    assert_eq!(step(0, -1, 0), [WINDOW_READ_FIRST]);
}

// ---------------------------------------------------------------- The check of a port
/// `n` words of an i32 table, read whole.
fn whole_table(buffer: BufferIx, n: i64) -> ViewData {
    let offset = sum(dims(0, &[(4, 0)]), vec![]);
    let bounds = vec![dims(n, &[]), dims(1, &[]), dims(1, &[])];
    let cells = vec![CellData {
        buffer,
        offset,
        width: 4,
    }];
    ViewData {
        rank: 3,
        bounds,
        guards: vec![],
        cells,
        write_units: vec![],
        codec: 0,
        lane: dims(0, &[]),
    }
}

/// A unit whose port 0 is the read.
fn unit_of(c: Class) -> (FrameData, ContractData, BindingData) {
    unit_as(c, port(c), facts(c))
}

/// A unit whose port 0 is `p`, with the facts `said`.
fn unit_as(
    c: Class,
    p: PortData,
    said: Vec<(AssertData, &'static str)>,
) -> (FrameData, ContractData, BindingData) {
    let none = || sum(dims(0, &[]), vec![]);
    let mut int_pre: Vec<AssertData> = said.into_iter().map(|(a, _)| a).collect();
    // The page table is written, whatever the read looks like.
    let page = WordData {
        buffer: PAGES,
        index: dims(0, &[(1, 0)]),
        kind: WordKindData::I32,
    };
    int_pre.push(fact(
        vec![dims(c.requests * c.entries, &[])],
        vec![],
        sum(dims(0, &[]), vec![(1, page)]),
    ));
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![whole_table(STARTS, c.requests + 1)],
        writes: vec![],
        int_pre,
        int_post: vec![],
    };
    let items = sum(count_of(TOKENS), vec![]);
    let k = ContractData {
        events: vec![event],
        items,
        inputs: vec![p],
        body: vec![],
        outputs: vec![],
    };
    let b = BindingData {
        body_nodes: vec![],
        item_group: none(),
        item_index: none(),
        inputs: vec![name()],
        outputs: vec![],
    };
    let words = 4 * c.requests;
    let sizes = [
        1 << 20,
        words * c.entries,
        words,
        words + 4,
        words,
        4 * MOST_TOKENS,
        words,
        4 * MOST_TOKENS,
    ];
    let frame = FrameData {
        params: vec![(1, MOST_TOKENS), (1, c.requests)],
        allocs: sizes
            .iter()
            .map(|n| AllocData {
                device: 0,
                tiles: vec![dims(*n, &[])],
            })
            .collect(),
        buffers: (0..8)
            .map(|alloc| BufferData {
                alloc,
                first: 0,
                count: 1,
            })
            .collect(),
    };
    (frame, k, b)
}

/// The check of port 0 alone, for values of [`ELEMS`] elements, with nothing asked before.
fn checked_port(f: &FrameData, k: &ContractData, b: &BindingData) -> Result<(), &'static str> {
    let mut kept = PointsKept::new();
    let given = kept.given(&f.params, &k.events[0].int_pre);
    check_port(
        f,
        k,
        b,
        (0, ELEMS as u64),
        &mut UnitAsked::new(given),
        &mut kept,
        &mut 0,
    )
}

/// The check of the read, for values of [`ELEMS`] elements: what the value rules read off it
/// (`find_window_read`, `find_group`), whose cause names what is wrong, and then its points and
/// words. A lie that leaves one point for each element, such as a name without the first position,
/// is the value rules' alone to refuse.
fn read_checked(f: &FrameData, k: &ContractData, b: &BindingData) -> Result<(), &'static str> {
    let (q, t, pre) = (&k.inputs[0], &b.inputs[0], &k.events[0].int_pre);
    let points = checked_port(f, k, b);
    let group = q.view.guards.get(2).is_some_and(|g| g.words.len() == 2);
    let read = if group {
        find_group(q, t, &k.items, pre, &f.params, &mut 0).err()
    } else {
        find_window_read(q, t, &k.items, pre, &f.params, &mut 0).err()
    };
    match read {
        Some(cause) => Err(cause),
        None => points,
    }
}

/// The same after `edit`.
fn checked(
    c: Class,
    edit: impl FnOnce(&mut ContractData, &mut BindingData),
) -> Result<(), &'static str> {
    checked_as(c, port(c), facts(c), edit)
}

/// The check of `p` with the facts `said`, after `edit`.
fn checked_as(
    c: Class,
    p: PortData,
    said: Vec<(AssertData, &'static str)>,
    edit: impl FnOnce(&mut ContractData, &mut BindingData),
) -> Result<(), &'static str> {
    let (f, mut k, mut b) = unit_as(c, p, said);
    edit(&mut k, &mut b);
    read_checked(&f, &k, &b)
}

fn changed(edit: impl FnOnce(&mut PortData)) -> Result<(), &'static str> {
    checked(SMALL, |k, _| edit(&mut k.inputs[0]))
}

#[test]
fn the_read_behind_a_window_passes_as_a_port() {
    assert_eq!(checked(SMALL, |_, _| {}), Ok(()));
    assert_eq!(checked(SERVED, |_, _| {}), Ok(()));
}

/// The same read with the positions from before the step alone: the count has the first token of
/// the request's in the step more and the token's own place not, so it is one for all its tokens
/// but for the first position that each reads.
fn before_the_step(c: Class) -> PortData {
    let mut p = port(c);
    let mut words = p.members.words.clone();
    words.insert(2, (1, at(STARTS, 0, 3)));
    p.view.guards[2] = sum(dims(-1, &[(-1, 1)]), words.clone());
    p.members = sum(dims(0, &[]), words);
    p
}

/// The check of [`before_the_step`] in steps of `rows` tokens at the most, after `edit`.
fn cut_checked(
    c: Class,
    rows: i64,
    edit: impl FnOnce(&mut ContractData, &mut BindingData),
) -> Result<(), &'static str> {
    let (mut f, mut k, mut b) = unit_as(c, before_the_step(c), facts(c));
    f.params[0] = (1, rows);
    // The first token of each request is one of the step's: without it the count could be negative.
    k.events[0].int_pre.push(fact(
        vec![dims(c.requests, &[])],
        vec![],
        sum(dims(0, &[]), vec![(1, at(STARTS, 0, 0))]),
    ));
    edit(&mut k, &mut b);
    checked_port(&f, &k, &b)
}

/// It has fewer members than the window, and what goes on from it has the last ones.
#[test]
fn the_positions_before_the_step_behind_a_window_pass_as_a_port() {
    for c in [SMALL, SERVED] {
        assert_eq!(cut_checked(c, c.window, |_, _| {}), Ok(()));
        assert_eq!(cut_checked(c, 1, |_, _| {}), Ok(()));
        // A step of more tokens could ask it for fewer members than none.
        assert_eq!(cut_checked(c, c.window + 1, |_, _| {}), Err(PORT_POINTS));
    }
}

/// The view ends before the step, and the count is that of the whole window up to the token, or the
/// window's length: the members of the step's own tokens have no point.
#[test]
fn the_positions_before_the_step_with_the_count_of_the_whole_window_are_refused() {
    for whole in [port(SMALL).members, sum(dims(SMALL.window, &[]), vec![])] {
        let got = cut_checked(SMALL, 1, |k, _| k.inputs[0].members = whole);
        assert_eq!(got, Err(PORT_POINTS));
    }
}

/// The read needs both facts of the window, that a token has no more members than it and all of it
/// where its first position is not 0. Without the one a member can lie past the view's bound, and
/// without the other the count can be negative, so the points refuse it before its last members are
/// looked at.
#[test]
fn the_positions_before_the_step_without_a_fact_of_the_window_are_refused() {
    for cause in [WINDOW_READ_MOST, WINDOW_READ_LEAST] {
        let gone = facts(SMALL).iter().position(|(_, x)| *x == cause);
        let gone = gone.expect("the fact is one of the read's");
        let got = cut_checked(SMALL, 1, |k, _| {
            k.events[0].int_pre.remove(gone);
        });
        assert_eq!(got, Err(PORT_POINTS), "{cause}");
    }
}

/// Its points are right, and what goes on from it does not have the last members by its name.
#[test]
fn the_positions_before_the_step_under_another_window_are_refused() {
    // The name's first position is another token's, of which no fact speaks at this item; and the
    // port's window is longer than the facts'.
    assert_eq!(
        cut_checked(SMALL, 1, |_, b| b.inputs[0].index.words[0]
            .1
            .index
            .constant = 1),
        Err(PORT_LAST)
    );
    assert_eq!(
        cut_checked(SMALL, 1, |k, _| k.inputs[0].view.bounds[1].constant += 1),
        Err(PORT_LAST)
    );
}

#[test]
fn a_read_without_one_of_its_facts_is_refused() {
    for (gone, (_, cause)) in facts(SMALL).into_iter().enumerate() {
        let removed = |k: &mut ContractData, _: &mut BindingData| {
            k.events[0].int_pre.remove(gone);
        };
        assert_eq!(checked(SMALL, removed), Err(cause), "fact {gone}");
    }
}

/// The facts speak of a window that is one position shorter or longer than the port's.
#[test]
fn facts_of_another_window_are_refused() {
    for (window, cause) in [
        (SMALL.window - 1, WINDOW_READ_MOST),
        (SMALL.window + 1, WINDOW_READ_MOST),
    ] {
        let other = facts(Class { window, ..SMALL });
        let swap = |k: &mut ContractData, _: &mut BindingData| {
            let pages = k.events[0].int_pre.pop();
            k.events[0].int_pre = other.into_iter().map(|(a, _)| a).chain(pages).collect()
        };
        assert_eq!(checked(SMALL, swap), Err(cause), "window {window}");
    }
    assert_eq!(
        changed(|p| p.view.bounds[1].constant -= 1),
        Err(WINDOW_READ_MOST)
    );
}

#[test]
fn a_read_in_another_form_is_refused_with_its_cause() {
    // One position too many or too few, or a count off by one.
    assert_eq!(
        changed(|p| p.view.guards[2].linear.constant = 1),
        Err(WINDOW_END_GUARD)
    );
    assert_eq!(
        changed(|p| p.view.guards[2].linear.constant = -1),
        Err(WINDOW_END_GUARD)
    );
    assert_eq!(
        changed(|p| p.members.linear.constant = 0),
        Err(WINDOW_READ_COUNT)
    );
    // The first position of the next token, of the token with the request's number, or of a token
    // twice as far on: in the guard, the count or the split.
    for wrong in [
        at(LOW, 1, 0),
        at(LOW, 0, 3),
        WordData {
            index: dims(0, &[(2, 0)]),
            ..at(LOW, 0, 0)
        },
    ] {
        assert_eq!(
            changed(|p| p.members.words[2].1 = wrong.clone()),
            Err(WINDOW_READ_COUNT)
        );
        assert_eq!(
            changed(|p| p.view.guards[3].words[0].1 = wrong.clone()),
            Err(WINDOW_READ_SPLIT)
        );
        assert_eq!(
            checked(SMALL, |_, b| b.inputs[0].index.words[0].1 = wrong),
            Err(WINDOW_READ_NAME)
        );
    }
    // The first page of the next request, or by the token's number; and a page of another size, or
    // no first page at all.
    for wrong in [at(FIRST, 1, 3), at(FIRST, 0, 0)] {
        assert_eq!(
            changed(|p| p.view.guards[4].words[1].1 = wrong),
            Err(WINDOW_READ_SPLIT)
        );
    }
    assert_eq!(
        changed(|p| p.view.guards[3].words[1].0 = -(SMALL.page - 1)),
        Err(WINDOW_READ_SPLIT)
    );
    assert_eq!(
        changed(|p| p.view.guards[3].words.truncate(1)),
        Err(WINDOW_READ_SPLIT)
    );
    // Both halves count from the next request's first page: the form fits, and the facts speak of
    // another table.
    let next = |p: &mut PortData| {
        p.view.guards[3..5]
            .iter_mut()
            .for_each(|g| g.words[1].1 = at(FIRST, 1, 3))
    };
    assert_eq!(changed(next), Err(WINDOW_READ_FIRST));
    // No word on what the request lists; one place too many, or too few; the entry or the token
    // left out; and the word of the token's number.
    assert_eq!(
        changed(|p| drop(p.view.guards.pop())),
        Err(WINDOW_READ_LISTED)
    );
    assert_eq!(
        changed(|p| p.view.guards[5].linear.constant = 0),
        Err(WINDOW_READ_LISTED)
    );
    assert_eq!(
        changed(|p| p.view.guards[5].linear.constant = -2),
        Err(WINDOW_READ_LISTED)
    );
    for gone in [0, 1] {
        let without = |p: &mut PortData| {
            p.view.guards[5].linear.terms.remove(gone);
        };
        assert_eq!(changed(without), Err(WINDOW_READ_LISTED), "term {gone}");
    }
    assert_eq!(
        changed(|p| p.view.guards[5].words[0].1 = at(LISTED, 0, 0)),
        Err(WINDOW_READ_LISTED)
    );
    assert_eq!(
        changed(|p| p.view.guards[5].words.clear()),
        Err(WINDOW_READ_LISTED)
    );
    // The next request's word, or the length: the form fits, and no fact speaks of that table.
    for wrong in [at(LISTED, 1, 3), at(LENGTHS, 0, 3)] {
        assert_eq!(
            changed(|p| p.view.guards[5].words[0].1 = wrong),
            Err(WINDOW_READ_COUNTED)
        );
    }
    // The box.
    assert_eq!(
        changed(|p| p.view.bounds[1] = count_of(TOKENS)),
        Err(WINDOW_READ_SIZE)
    );
    assert_eq!(
        changed(|p| p.view.bounds[1].constant = 0),
        Err(WINDOW_READ_SIZE)
    );
    assert_eq!(
        changed(|p| p.view.bounds[4].constant += 1),
        Err(WINDOW_READ_FITS)
    );
    assert_eq!(
        changed(|p| p.view.bounds[4].constant = i64::MAX),
        Err(WINDOW_READ_FITS)
    );
    assert_eq!(
        changed(|p| p.view.bounds[0] = dims(6, &[])),
        Err(READ_ITEMS)
    );
    assert_eq!(changed(|p| p.view.bounds[5].constant = 0), Err(READ_BOUNDS));
    assert_eq!(changed(|p| p.view.bounds[2].constant += 1), Err(PORT_SHAPE));
    assert_eq!(
        changed(|p| p.pin = Some(PinData {
            count: dims(1, &[]),
            ..pin()
        })),
        Err(READ_PIN)
    );
}

#[test]
fn a_name_that_leaves_the_first_position_out_is_refused() {
    let named = |edit: fn(&mut TargetData)| checked(SMALL, |_, b| edit(&mut b.inputs[0]));
    assert_eq!(named(|t| t.index.words.clear()), Err(WINDOW_READ_NAME));
    assert_eq!(
        named(|t| t.index.linear.constant = 1),
        Err(WINDOW_READ_NAME)
    );
    assert_eq!(named(|t| t.pin = None), Err(READ_NAME));
    assert_eq!(
        named(|t| t.group.words = vec![(1, at(LOW, 0, 0))]),
        Err(READ_NAME)
    );
}

/// The port's own check, without what the value rules read off it.
fn port_alone(said: Vec<AssertData>) -> Result<(), &'static str> {
    let (f, mut k, b) = unit_as(SMALL, port(SMALL), facts(SMALL));
    let pages = k.events[0].int_pre.pop();
    k.events[0].int_pre = said.into_iter().chain(pages).collect();
    checked_port(&f, &k, &b)
}

/// A name that counts from the token's first position speaks of the last ones up to the token: the
/// members reach the window's end once it has moved.
#[test]
fn a_window_that_moved_and_is_not_full_is_refused() {
    let said = |short: i64| {
        let mut all = Vec::new();
        for (mut a, cause) in facts(SMALL) {
            if let AssertData::AllHold { conclusion, .. } = &mut a {
                if cause == WINDOW_READ_LEAST {
                    conclusion.linear.constant += short;
                }
            }
            all.push(a);
        }
        all
    };
    assert_eq!(port_alone(said(0)), Ok(()));
    assert_eq!(port_alone(said(1)), Err(PORT_LAST));
}

/// A fact that speaks of the starts only where a guard holds is no fact by which the first event
/// knows them all, though the guard holds everywhere.
#[test]
fn a_pin_whose_words_no_plain_fact_loads_is_refused() {
    let always = || sum(dims(0, &[]), vec![]);
    let said = facts(SMALL)
        .into_iter()
        .map(|(mut a, _)| {
            if let AssertData::AllHold { guards, .. } = &mut a {
                guards.push(always());
            }
            a
        })
        .collect();
    assert_eq!(port_alone(said), Err(PORT_PIN));
}

/// A unit that writes a word that decides what the port reads is refused.
#[test]
fn a_unit_that_writes_a_word_of_its_read_is_refused() {
    for table in [FIRST, LOW, LISTED, LENGTHS, STARTS, PAGES] {
        let writes = |k: &mut ContractData, _: &mut BindingData| {
            let mut w = whole_table(table, 1);
            w.write_units = whole_table(table, 1).cells;
            k.events[0].writes.push(w);
        };
        assert_eq!(
            checked(SMALL, writes),
            Err(PORT_WRITTEN),
            "table {}",
            table.0
        );
    }
    // The starts are known by the fact that the event asks for, whether or not it reads them
    // itself.
    assert_eq!(checked(SMALL, |k, _| k.events[0].reads.clear()), Ok(()));
}

/// A few passes over the facts for each fact the check looks for.
#[test]
fn the_cost_of_the_check_is_linear_in_the_facts() {
    let cost = |n: usize| {
        let other = || fact(vec![], vec![], sum(dims(7, &[]), vec![]));
        let pre: Vec<_> = (0..n)
            .map(|_| other())
            .chain(facts(SMALL).into_iter().map(|(a, _)| a))
            .collect();
        let (mut steps, items) = (0, sum(count_of(TOKENS), vec![]));
        assert!(find_window_read(
            &port(SMALL),
            &name(),
            &items,
            &pre,
            &vec![(1, 12), (1, 4)],
            &mut steps
        )
        .is_ok());
        steps
    };
    assert_eq!(cost(1000) - cost(0), 13 * 1000);
}

// ---------------------------------------------------------------- A whole group
/// A window of 6 positions and groups of 3 at most: a token reads 8 at most.
const GROUPED: Class = Class {
    page: 4,
    window: 8,
    entries: 3,
    longest: 64,
    requests: 4,
};

/// `high[t] - low[t]`, plus a linear part.
fn span(linear: LinearData) -> AffineData {
    sum(linear, vec![(1, at(HIGH, 0, 0)), (-1, at(LOW, 0, 0))])
}

/// The read through a window with another end: the last position of the token's group.
fn group_port(c: Class) -> PortData {
    let mut p = port(c);
    p.view.guards[2] = span(dims(-1, &[(-1, 1)]));
    p.members = span(dims(0, &[]));
    p
}

/// The facts of the read of a group, and the cause when each is gone: those of a read through a
/// window but for the two on the token's own position, and four on the group's end.
fn group_facts(c: Class) -> Vec<(AssertData, &'static str)> {
    let both = || vec![count_of(TOKENS), count_of(REQUESTS)];
    let mut all = facts(c);
    all.retain(|(_, cause)| ![WINDOW_READ_MOST, WINDOW_READ_LEAST].contains(cause));
    let own = vec![
        (1, at(HIGH, 0, 0)),
        (-1, at(LENGTHS, 0, 1)),
        (1, at(STARTS, 1, 1)),
    ];
    let within = vec![(1, at(LENGTHS, 0, 1)), (-1, at(HIGH, 0, 0))];
    let most = vec![(-1, at(HIGH, 0, 0)), (1, at(LOW, 0, 0))];
    all.push((
        fact(
            both(),
            request_holds_token(1),
            sum(dims(-1, &[(-1, 0)]), own),
        ),
        GROUP_OWN,
    ));
    all.push((
        fact(both(), request_holds_token(1), sum(dims(0, &[]), within)),
        GROUP_WITHIN,
    ));
    all.push((
        fact(
            vec![count_of(TOKENS)],
            vec![],
            sum(dims(c.window, &[]), most),
        ),
        GROUP_MOST,
    ));
    all.push((
        fact(vec![count_of(TOKENS)], vec![], span(dims(-1, &[]))),
        GROUP_LEAST,
    ));
    all
}

/// Request 0 runs its positions 14 to 19, of which 15 to 17 are one picture, and has given its
/// first 2 pages back; request 1 runs positions 0 and 1; request 2 has no token; request 3 is
/// padding.
fn group_run() -> Run {
    let pages = vec![
        8, 3, 5, /* */ 1, 7, 0, /* */ 2, 0, 0, /* */ 0, 0, 0,
    ];
    let low = vec![9, 10, 11, 12, 13, 14, 0, 0];
    let high = vec![15, 18, 18, 18, 19, 20, 1, 2];
    Run {
        tables: [
            vec![],
            pages,
            vec![20, 2, 4, 0],
            vec![0, 6, 8, 8, 8],
            vec![2, 0, 0, 0],
            low,
            vec![12, 2, 4, 0],
            high,
        ],
        params: [8, 3],
    }
}

/// Each live token's request, and the first and last position that it reads: every place of the
/// picture up to its end.
const READS: [(i64, i64, i64); 8] = [
    (0, 9, 14),
    (0, 10, 17),
    (0, 11, 17),
    (0, 12, 17),
    (0, 13, 18),
    (0, 14, 19),
    (1, 0, 0),
    (1, 0, 1),
];

#[test]
fn a_place_of_a_group_reads_up_to_the_groups_end_once() {
    let (run, port, name) = (group_run(), group_port(GROUPED), name());
    let broken: Vec<_> = group_facts(GROUPED)
        .iter()
        .filter(|(a, _)| !run.holds(a))
        .map(|(_, c)| *c)
        .collect();
    assert_eq!(broken, [""; 0]);
    let points = run.points(&port.view.bounds, &port.view.guards);
    let mut seen = 0;
    for (t, (request, first, last)) in READS.iter().enumerate() {
        assert_eq!(
            run.sum(&port.members, &[t as i64, 0, 0, *request]),
            last + 1 - first,
            "token {t}"
        );
        for position in *first..=*last {
            let j = position - first;
            assert_eq!(run.sum(&name.index, &[t as i64, j, 0, *request]), position);
            let entry = position / GROUPED.page - run.tables[4][*request as usize];
            let page = run.tables[1][(request * GROUPED.entries + entry) as usize];
            for e in 0..ELEMS {
                let here: Vec<_> = points
                    .iter()
                    .filter(|p| p[..3] == [t as i64, j, e])
                    .collect();
                assert_eq!(here.len(), 1, "token {t} member {j}");
                assert_eq!(
                    run.sum(&port.view.cells[0].offset, here[0]),
                    16 * page + 4 * (position % GROUPED.page) + 2 * e
                );
                seen += 1;
            }
        }
    }
    assert_eq!(points.len(), seen, "no point beside the members'");
}

/// A first position after the end of the token's group, or at it, keeps every other fact: the
/// token's count would be below 1.
#[test]
fn a_token_that_reads_no_position_breaks_its_fact() {
    let mut r = group_run();
    for low in [15, 17] {
        r.tables[LOW.0 as usize][0] = low;
        let broken: Vec<_> = group_facts(GROUPED)
            .into_iter()
            .filter(|(a, _)| !r.holds(a))
            .map(|(_, c)| c)
            .collect();
        assert_eq!(broken, [GROUP_LEAST], "{low}");
    }
}

/// What the facts refuse of the word on the group's end, and what they leave to the run's rule:
/// that the end is the group's.
#[test]
fn a_wrong_end_of_a_group_breaks_its_fact() {
    let broken = |token: usize, value: i64| -> Vec<&'static str> {
        let mut r = group_run();
        r.tables[HIGH.0 as usize][token] = value;
        group_facts(GROUPED)
            .iter()
            .filter(|(a, _)| !r.holds(a))
            .map(|(_, cause)| *cause)
            .collect()
    };
    // After the request's length; before the token's own position; and more positions than the read
    // has members.
    assert_eq!(broken(5, 21), [GROUP_WITHIN]);
    assert_eq!(broken(3, 17), [GROUP_OWN]);
    assert_eq!(broken(1, 19), [GROUP_MOST]);
    // A token of text that reads one place too far, and a place that leaves its picture's last one
    // out: no fact of the plan says where a group ends. `members_exact` does.
    assert_eq!(broken(4, 20), [""; 0]);
    assert_eq!(broken(1, 17), [""; 0]);
}

fn grouped(edit: impl FnOnce(&mut ContractData, &mut BindingData)) -> Result<(), &'static str> {
    checked_as(GROUPED, group_port(GROUPED), group_facts(GROUPED), edit)
}

#[test]
fn the_read_of_a_group_passes_as_a_port() {
    assert_eq!(grouped(|_, _| {}), Ok(()));
    let served = Class {
        window: 1024 + 255,
        entries: 82,
        ..SERVED
    };
    assert_eq!(
        checked_as(served, group_port(served), group_facts(served), |_, _| {}),
        Ok(())
    );
}

/// The unit with the group's ends in the buffer of the lengths, behind them, as the served plans
/// have all their tables in one buffer.
fn in_one_buffer(k: &mut ContractData) {
    const BEHIND: i64 = 1_000;
    let moved = |a: &mut AffineData| {
        for (_, w) in a.words.iter_mut().filter(|(_, w)| w.buffer == HIGH) {
            w.buffer = LENGTHS;
            w.index.constant += BEHIND;
        }
    };
    let port = &mut k.inputs[0];
    port.view.guards.iter_mut().for_each(moved);
    moved(&mut port.members);
    for f in &mut k.events[0].int_pre {
        if let AssertData::AllHold {
            guards, conclusion, ..
        } = f
        {
            guards.iter_mut().for_each(moved);
            moved(conclusion);
        }
    }
}

/// **What is said of a group's rows beside the read's own facts does not hide them**: that a row
/// which sees past itself has the end of the next one, as the attention over pictures asks it. It
/// may stand in front of all others, and one half of it has the form in which the lengths are said.
/// And that the group ends within the lengths of another store, which a unit that reads two says
/// with the same ends. With a buffer for each table, and with the two tables in one.
#[test]
fn facts_on_two_rows_ends_do_not_hide_the_lengths() {
    let past_itself = || {
        let own = vec![
            (1, at(HIGH, 0, 0)),
            (-1, at(LENGTHS, 0, 1)),
            (1, at(STARTS, 1, 1)),
        ];
        [request_holds_token(1), vec![sum(dims(-2, &[(-1, 0)]), own)]].concat()
    };
    let half = |next: i64| {
        let ends = vec![(next, at(HIGH, 1, 0)), (-next, at(HIGH, 0, 0))];
        let both = vec![count_of(TOKENS), count_of(REQUESTS)];
        fact(both, past_itself(), sum(dims(0, &[]), ends))
    };
    // The lengths and the first tokens of another store, behind this one's in their buffers.
    let other_store = || {
        let both = vec![count_of(TOKENS), count_of(REQUESTS)];
        let guards = vec![
            sum(dims(0, &[(1, 0)]), vec![(-1, at(STARTS, 100, 1))]),
            sum(dims(-1, &[(-1, 0)]), vec![(1, at(STARTS, 101, 1))]),
        ];
        let within = vec![(1, at(LENGTHS, 100, 1)), (-1, at(HIGH, 0, 0))];
        fact(both, guards, sum(dims(0, &[]), within))
    };
    let (c, name) = (GROUPED, name());
    for (one_buffer, in_front) in [(false, false), (false, true), (true, false), (true, true)] {
        let (f, mut k, _) = unit_as(c, group_port(c), group_facts(c));
        if in_front {
            let said = std::mem::take(&mut k.events[0].int_pre);
            let front = [half(1), half(-1), other_store()];
            k.events[0].int_pre = front.into_iter().chain(said).collect();
        }
        if one_buffer {
            in_one_buffer(&mut k);
        }
        let (q, pre) = (&k.inputs[0], &k.events[0].int_pre);
        let why = find_group(q, &name, &k.items, pre, &f.params, &mut 0).err();
        assert_eq!(why, None, "one buffer {one_buffer}, in front {in_front}");
    }
}

#[test]
fn a_groups_read_without_one_of_its_facts_is_refused() {
    for (gone, (_, cause)) in group_facts(GROUPED).into_iter().enumerate() {
        // The lengths' table is read off the fact that the group ends within them.
        let cause = if cause == GROUP_WITHIN {
            GROUP_LENGTHS
        } else {
            cause
        };
        let removed = |k: &mut ContractData, _: &mut BindingData| {
            k.events[0].int_pre.remove(gone);
        };
        assert_eq!(grouped(removed), Err(cause), "fact {gone}");
    }
}

#[test]
fn a_groups_read_in_another_form_is_refused_with_its_cause() {
    let port = |edit: fn(&mut PortData)| grouped(|k, _| edit(&mut k.inputs[0]));
    // One position too many or too few, and a count off by one.
    assert_eq!(
        port(|p| p.view.guards[2].linear.constant = 0),
        Err(GROUP_END_GUARD)
    );
    assert_eq!(
        port(|p| p.view.guards[2].linear.constant = -2),
        Err(GROUP_END_GUARD)
    );
    assert_eq!(port(|p| p.members.linear.constant = 1), Err(GROUP_COUNT));
    // The end of the next token's group: in the count alone, and in the guard, of which no fact
    // speaks.
    assert_eq!(
        port(|p| p.members.words[0].1 = at(HIGH, 1, 0)),
        Err(GROUP_COUNT)
    );
    assert_eq!(
        port(|p| p.view.guards[2].words[0].1 = at(HIGH, 1, 0)),
        Err(GROUP_LENGTHS)
    );
    // More members than the fact on them says, a listed place too many, and a name without the
    // first position.
    assert_eq!(port(|p| p.view.bounds[1].constant += 1), Err(GROUP_MOST));
    assert_eq!(
        port(|p| p.view.guards[5].linear.constant = 0),
        Err(WINDOW_READ_LISTED)
    );
    assert_eq!(
        grouped(|_, b| b.inputs[0].index.words.clear()),
        Err(WINDOW_READ_NAME)
    );
}

#[test]
fn a_unit_that_writes_the_end_of_a_group_is_refused() {
    let writes = |k: &mut ContractData, _: &mut BindingData| {
        let mut w = whole_table(HIGH, 1);
        w.write_units = whole_table(HIGH, 1).cells;
        k.events[0].writes.push(w);
    };
    assert_eq!(grouped(writes), Err(PORT_WRITTEN));
}

// ---------------------------------------------------------------- Beside a value kept once a block
/// Tokens of which the last 8 are read, 128 a page: what blocks of 4 places are computed from.
const EIGHT: Class = Class {
    page: 128,
    window: 8,
    entries: 3,
    longest: 256,
    requests: 4,
};
/// The places of a block, and the kept positions of a page.
const BLOCK: i64 = 4;
const KEPT_POSITIONS: i64 = 32;

/// The unit computes a value of [`ELEMS`] elements too, and keeps it where a token's place ends a
/// block, in a pool of 64 pages.
fn with_kept(
    mut f: FrameData,
    mut k: ContractData,
    mut b: BindingData,
) -> (FrameData, ContractData, BindingData) {
    let pages = |constant, k| LinearData {
        constant,
        terms: vec![(k, VarData::Param(ParamIx(KEPT_PAGES)))],
        stride_terms: vec![],
    };
    let slot = |linear, k| sum(linear, vec![(k, at(SLOTS, 0, 0))]);
    let stored = || slot(dims(0, &[]), 1);
    let cell = || CellData {
        buffer: KEPT,
        offset: sum(dims(0, &[(4 * KEPT_POSITIONS, 4), (4, 5), (2, 2)]), vec![]),
        width: 2,
    };
    let guards = vec![
        stored(),
        slot(dims(1, &[(-BLOCK, 3)]), 1),
        slot(dims(BLOCK, &[(-BLOCK, 3)]), 1),
        slot(dims(-1, &[(BLOCK, 3)]), -1),
        sum(dims(1, &[(KEPT_POSITIONS, 4), (1, 5), (-1, 3)]), vec![]),
        sum(dims(-1, &[(1, 3), (-KEPT_POSITIONS, 4), (-1, 5)]), vec![]),
    ];
    let bounds = vec![
        count_of(TOKENS),
        dims(1, &[]),
        dims(ELEMS, &[]),
        pages(1, KEPT_POSITIONS),
        pages(0, 1),
        dims(KEPT_POSITIONS, &[]),
    ];
    let (live, pin) = (guards[..2].to_vec(), || {
        Some(PinData {
            guards: guards[2..4].to_vec(),
            count: pages(1, KEPT_POSITIONS),
        })
    });
    let name = TargetData {
        node: NodeIdData {
            base: NodeIx(1),
            sub: 0,
        },
        group: sum(dims(-2, &[]), vec![]),
        index: sum(dims(0, &[(1, 0)]), vec![]),
        element: sum(dims(0, &[(1, 2)]), vec![]),
        pin: pin(),
    };
    let view = ViewData {
        rank: 6,
        bounds,
        guards: guards.clone(),
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: dims(0, &[]),
    };
    let tokens = || vec![count_of(TOKENS)];
    let e = &mut k.events[0];
    e.reads.push(ViewData {
        bounds: vec![count_of(TOKENS), dims(1, &[]), dims(1, &[])],
        ..whole_table(SLOTS, 1)
    });
    e.writes.push(view.clone());
    e.int_pre.extend([
        fact(
            tokens(),
            vec![stored()],
            slot(pages(-1, BLOCK * KEPT_POSITIONS), -1),
        ),
        fact(tokens(), vec![], slot(dims(1, &[]), 1)),
        AssertData::Distinct {
            rank: 1,
            bounds: tokens(),
            guards: vec![stored()],
            value: stored(),
        },
    ]);
    k.outputs.push(OutputData {
        view,
        source: OperandData::Body(0),
        live,
        pin: pin(),
    });
    b.outputs.push(name);
    f.params.push((64, 64));
    for (alloc, bytes) in [(8, 64 * 4 * KEPT_POSITIONS), (9, 4 * MOST_TOKENS)] {
        f.allocs.push(AllocData {
            device: 0,
            tiles: vec![dims(bytes, &[])],
        });
        f.buffers.push(BufferData {
            alloc,
            first: 0,
            count: 1,
        });
    }
    (f, k, b)
}

/// **One unit may read its tokens through a window and keep what it computes once a block**: the
/// two forms ask nothing of each other, and each asks for its own table.
#[test]
fn a_read_behind_a_window_and_a_value_kept_once_a_block_pass_in_one_unit() {
    let both = |edit: fn(&mut EventData)| {
        let (f, k, b) = unit_of(EIGHT);
        let (f, mut k, b) = with_kept(f, k, b);
        edit(&mut k.events[0]);
        (
            read_checked(&f, &k, &b),
            check_unit_packed_out(&f, &k, &b, 0, ELEMS as u64, &k.events[0].int_pre, &mut 0),
        )
    };
    assert_eq!(both(|_| {}), (Ok(()), Ok(())));
    // The slots are read and the event does not say so. The query starts it need not read: it asks
    // for a fact about each.
    assert_eq!(
        both(|e| e.reads.truncate(1)),
        (Ok(()), Err(PACKED_DECLARED))
    );
    assert_eq!(both(|e| drop(e.reads.remove(0))), (Ok(()), Ok(())));
}

// ---------------------------------------------------------------- One of several cards
/// How many batch tokens the whole step has, of which a card has some.
const STEP_TOKENS: ParamIx = ParamIx(3);

/// `a` with `t + c` for the token `t`, outside the table words.
fn later(a: &mut AffineData, c: i64) {
    let of_token = |t: &&(i64, VarData)| matches!(t.1, VarData::Dim(0));
    let by: i64 = a.linear.terms.iter().filter(of_token).map(|t| t.0).sum();
    a.linear.constant += c * by;
}

/// The unit as that of a card whose first token is token `c` of the step: the starts, the lengths
/// and all that is said of requests are the step's, the token's own tables are the card's.
fn as_card(k: &mut ContractData, b: &mut BindingData, c: i64, some: bool) {
    let q = &mut k.inputs[0];
    let pins = [q.pin.as_mut(), b.inputs[0].pin.as_mut()];
    let terms = q.view.guards.iter_mut().chain([&mut q.members]);
    terms
        .chain(pins.into_iter().flatten().flat_map(|p| &mut p.guards))
        .for_each(|a| later(a, c));
    for f in &mut k.events[0].int_pre {
        let AssertData::AllHold {
            rank,
            guards,
            conclusion,
            ..
        } = f
        else {
            continue;
        };
        match rank {
            2 => guards
                .iter_mut()
                .chain([conclusion])
                .for_each(|a| later(a, c)),
            0 => conclusion
                .linear
                .terms
                .iter_mut()
                .for_each(|t| t.1 = VarData::Param(STEP_TOKENS)),
            _ => {}
        }
    }
    k.events[0].int_pre.push(rows_fact(c, some));
}

/// The card's tokens are tokens of the step: `step - c - own >= 0`, and with `some` only where the
/// card has a token, as an upload says it.
fn rows_fact(c: i64, some: bool) -> AssertData {
    let own = || VarData::Param(ParamIx(0));
    let has_one = AffineData {
        linear: LinearData {
            constant: -1,
            terms: vec![(1, own())],
            stride_terms: vec![],
        },
        words: vec![],
    };
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: if some { vec![has_one] } else { vec![] },
        conclusion: AffineData {
            linear: LinearData {
                constant: -c,
                terms: vec![(1, VarData::Param(STEP_TOKENS)), (-1, own())],
                stride_terms: vec![],
            },
            words: vec![],
        },
    }
}

/// A card reads the last positions of its own tokens, from its own first position of each.
#[test]
fn a_card_reads_its_own_tokens_through_the_window() {
    for class in [SMALL, SERVED] {
        for (c, some) in [(0, false), (0, true), (4, false), (4, true)] {
            let (mut f, mut k, mut b) = unit_of(class);
            f.params.extend([(0, 64), (1, 4 * MOST_TOKENS)]);
            as_card(&mut k, &mut b, c, some);
            assert_eq!(checked_port(&f, &k, &b), Ok(()), "{c}");
            // Nothing says that its tokens are tokens of the step.
            k.events[0].int_pre.pop();
            assert_eq!(checked_port(&f, &k, &b), Err(PORT_POINTS), "{c}");
        }
    }
}
