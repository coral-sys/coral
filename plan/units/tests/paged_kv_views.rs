//! The two paged views of the KV pool as plan data, and what they mean on small tables: attention
//! reads each token's window through the block table, and the KV write stores each token's values
//! at its slot. The builders are the form the lowering emits and the bindings check accepts; the
//! test evaluates every point of them.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_units::paged_read::*;
use coral_plan_units::read_check::*;
use coral_plan_units::read_points::ClosedAt;
use coral_plan_units::kept_points::*;
use coral_plan_units::port_points::*;
use coral_plan_units::unit_port::*;
use coral_spec::model::value::WordKindData;

/// The pool: positions a page, elements a cached position, and the bytes of one element, one cached
/// position and one page; `base` is the first byte of the layer's keys (or values) in a page.
#[derive(Clone, Copy)]
struct Pool {
    per_page: i64,
    elems: i64,
    width: i64,
    position_bytes: i64,
    page: i64,
    base: i64,
    /// Pages in the pool.
    pages: i64,
}

/// The class: the longest length (a multiple of a page) and the requests its tables have room for.
#[derive(Clone, Copy)]
struct Class {
    longest: i64,
    requests: i64,
}

const KV: BufferIx = BufferIx(0);
const BLOCK_TABLE: BufferIx = BufferIx(1);
const LENGTHS: BufferIx = BufferIx(2);
const STARTS: BufferIx = BufferIx(3);
const SLOTS: BufferIx = BufferIx(4);
/// Tokens and requests that are not padding: launch parameters.
const LIVE_TOKENS: ParamIx = ParamIx(0);
const LIVE_REQUESTS: ParamIx = ParamIx(1);

// Coordinates of the read view.
const TOKEN: VarData = VarData::Dim(0);
const POSITION: VarData = VarData::Dim(1);
const ELEMENT: VarData = VarData::Dim(2);
const REQUEST: VarData = VarData::Dim(3);
const PAGE: VarData = VarData::Dim(4);
const IN_PAGE: VarData = VarData::Dim(5);

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn affine(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

fn word(buffer: BufferIx, index: LinearData, kind: WordKindData) -> WordData {
    WordData {
        buffer,
        index,
        kind,
    }
}

/// Entry `request + more` of an i32 table.
fn of_request(table: BufferIx, more: i64) -> WordData {
    word(table, linear(more, vec![(1, REQUEST)]), WordKindData::I32)
}

// ---------------------------------------------------------------- The read
/// The token's request: the one whose query starts hold it.
fn request_pin() -> PinData {
    PinData {
        guards: vec![
            affine(
                linear(0, vec![(1, TOKEN)]),
                vec![(-1, of_request(STARTS, 0))],
            ),
            affine(
                linear(-1, vec![(-1, TOKEN)]),
                vec![(1, of_request(STARTS, 1))],
            ),
        ],
        count: linear(0, vec![(1, VarData::Param(LIVE_REQUESTS))]),
    }
}

/// `length - (end of the request's tokens) + token + more`: with `more = 1`, the token's own
/// position plus one.
fn up_to_token(more: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    let mut all = vec![(1, TOKEN)];
    all.extend(terms);
    affine(
        linear(more, all),
        vec![(1, of_request(LENGTHS, 0)), (-1, of_request(STARTS, 1))],
    )
}

/// The port of attention's keys (or values): one member a position, up to the token's own.
fn read_port(p: Pool, c: Class) -> PortData {
    let row_len = c.longest / p.per_page;
    let mut guards = request_pin().guards;
    guards.push(up_to_token(0, vec![(-1, POSITION)]));
    guards.push(affine(
        linear(0, vec![(1, POSITION), (-p.per_page, PAGE), (-1, IN_PAGE)]),
        vec![],
    ));
    guards.push(affine(
        linear(0, vec![(-1, POSITION), (p.per_page, PAGE), (1, IN_PAGE)]),
        vec![],
    ));
    let entry = word(
        BLOCK_TABLE,
        linear(0, vec![(row_len, REQUEST), (1, PAGE)]),
        WordKindData::I32,
    );
    let offset = affine(
        linear(
            p.base,
            vec![(p.position_bytes, IN_PAGE), (p.width, ELEMENT)],
        ),
        vec![(p.page, entry)],
    );
    let view = ViewData {
        rank: 6,
        bounds: vec![
            linear(0, vec![(1, VarData::Param(LIVE_TOKENS))]),
            linear(c.longest, vec![]),
            linear(p.elems, vec![]),
            linear(0, vec![(1, VarData::Param(LIVE_REQUESTS))]),
            linear(row_len, vec![]),
            linear(p.per_page, vec![]),
        ],
        guards,
        cells: vec![CellData {
            buffer: KV,
            offset,
            width: p.width as u64,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0, vec![]),
    };
    PortData {
        view,
        members: up_to_token(1, vec![]),
        zero: vec![],
        mirror: None,
        pin: Some(request_pin()),
    }
}

/// A member's name: position `POSITION` of request `REQUEST`.
fn read_target(node: NodeIdData) -> TargetData {
    TargetData {
        node,
        group: affine(linear(0, vec![(1, REQUEST)]), vec![]),
        index: affine(linear(0, vec![(1, POSITION)]), vec![]),
        element: affine(linear(0, vec![(1, ELEMENT)]), vec![]),
        pin: Some(request_pin()),
    }
}

/// `conclusion >= 0` for every value of coordinate 0 below `bound`.
fn each(bound: LinearData, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion,
    }
}

/// `conclusion >= 0`, a fact without coordinates.
fn once(conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    }
}

/// The facts at the unit's entry. All but the last speak of the whole tables, padded requests
/// included: the kernels look a token's request up over every request the class has room for, so a
/// padded one must be empty. Its query starts are, because the starts never decrease and both the
/// last live and the last padded one are the token count.
fn read_facts(p: Pool, c: Class) -> Vec<AssertData> {
    let at = |table, more| {
        word(
            table,
            linear(more, vec![(1, VarData::Dim(0))]),
            WordKindData::I32,
        )
    };
    let requests = || linear(c.requests, vec![]);
    let live = || linear(0, vec![(1, VarData::Param(LIVE_REQUESTS))]);
    let entries = || linear(c.requests * (c.longest / p.per_page), vec![]);
    let first = || word(STARTS, linear(0, vec![]), WordKindData::I32);
    let end = || {
        word(
            STARTS,
            linear(0, vec![(1, VarData::Param(LIVE_REQUESTS))]),
            WordKindData::I32,
        )
    };
    let last = || word(STARTS, linear(c.requests, vec![]), WordKindData::I32);
    let tokens = |sign| linear(0, vec![(sign, VarData::Param(LIVE_TOKENS))]);
    vec![
        each(
            entries(),
            affine(linear(0, vec![]), vec![(1, at(BLOCK_TABLE, 0))]),
        ),
        each(
            entries(),
            affine(linear(p.pages - 1, vec![]), vec![(-1, at(BLOCK_TABLE, 0))]),
        ),
        each(
            requests(),
            affine(linear(0, vec![]), vec![(1, at(LENGTHS, 0))]),
        ),
        each(
            requests(),
            affine(linear(c.longest, vec![]), vec![(-1, at(LENGTHS, 0))]),
        ),
        once(affine(linear(0, vec![]), vec![(1, first())])),
        once(affine(linear(0, vec![]), vec![(-1, first())])),
        once(affine(tokens(-1), vec![(1, end())])),
        once(affine(tokens(1), vec![(-1, end())])),
        once(affine(tokens(-1), vec![(1, last())])),
        once(affine(tokens(1), vec![(-1, last())])),
        each(
            requests(),
            affine(
                linear(0, vec![]),
                vec![(1, at(STARTS, 1)), (-1, at(STARTS, 0))],
            ),
        ),
        // It follows from two facts above, that the first start is not negative and that the starts
        // never decrease, by an induction the check does not do.
        each(
            requests(),
            affine(linear(0, vec![]), vec![(1, at(STARTS, 0))]),
        ),
        each(
            live(),
            affine(
                linear(0, vec![]),
                vec![(1, at(LENGTHS, 0)), (-1, at(STARTS, 1)), (1, at(STARTS, 0))],
            ),
        ),
    ]
}

// ---------------------------------------------------------------- The write
// Coordinates of the written view, besides the token, the member and the element.
const SLOT_PAGE: VarData = VarData::Dim(3);
const SLOT_POSITION: VarData = VarData::Dim(4);

/// The slot of the token in coordinate 0.
fn slot() -> WordData {
    word(
        SLOTS,
        linear(0, vec![(1, VarData::Dim(0))]),
        WordKindData::I64,
    )
}

fn stored() -> AffineData {
    affine(linear(0, vec![]), vec![(1, slot())])
}

/// The KV write's output: coordinates token, member, element, page, cached position in the page.
fn write_output(p: Pool, source: OperandData) -> OutputData {
    let cell = || CellData {
        buffer: KV,
        offset: affine(
            linear(
                p.base,
                vec![
                    (p.page, SLOT_PAGE),
                    (p.position_bytes, SLOT_POSITION),
                    (p.width, ELEMENT),
                ],
            ),
            vec![],
        ),
        width: p.width as u64,
    };
    let view = ViewData {
        rank: 5,
        bounds: vec![
            linear(0, vec![(1, VarData::Param(LIVE_TOKENS))]),
            linear(1, vec![]),
            linear(p.elems, vec![]),
            linear(p.pages, vec![]),
            linear(p.per_page, vec![]),
        ],
        guards: vec![
            stored(),
            affine(
                linear(0, vec![(p.per_page, SLOT_PAGE), (1, SLOT_POSITION)]),
                vec![(-1, slot())],
            ),
            affine(
                linear(0, vec![(-p.per_page, SLOT_PAGE), (-1, SLOT_POSITION)]),
                vec![(1, slot())],
            ),
        ],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: linear(0, vec![]),
    };
    OutputData {
        view,
        source,
        live: vec![stored()],
        pin: None,
    }
}

fn write_facts(p: Pool) -> Vec<AssertData> {
    let tokens = || vec![linear(0, vec![(1, VarData::Param(LIVE_TOKENS))])];
    let below = affine(linear(p.pages * p.per_page - 1, vec![]), vec![(-1, slot())]);
    vec![
        AssertData::AllHold {
            rank: 1,
            bounds: tokens(),
            guards: vec![stored()],
            conclusion: below,
        },
        AssertData::Distinct {
            rank: 1,
            bounds: tokens(),
            guards: vec![stored()],
            value: stored(),
        },
    ]
}

// ---------------------------------------------------------------- What they mean
struct Run {
    tables: [Vec<i64>; 5],
    params: [i64; 2],
    /// The closed blocks of each token, where a cached position of a page is kept once for a block.
    closed: Vec<i64>,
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

    fn affine(&self, a: &AffineData, pt: &[i64]) -> i64 {
        let table = |b: BufferIx| {
            if b == CLOSED {
                &self.closed
            } else {
                &self.tables[b.0 as usize]
            }
        };
        let word = |w: &WordData| table(w.buffer)[self.linear(&w.index, pt) as usize];
        self.linear(&a.linear, pt) + a.words.iter().map(|(k, w)| k * word(w)).sum::<i64>()
    }

    fn holds(&self, guards: &[AffineData], pt: &[i64]) -> bool {
        guards.iter().all(|g| self.affine(g, pt) >= 0)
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
        all.retain(|p| self.holds(guards, p));
        all
    }

    fn fact(&self, a: &AssertData) -> bool {
        match a {
            AssertData::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => self
                .points(bounds, guards)
                .iter()
                .all(|p| self.affine(conclusion, p) >= 0),
            AssertData::Distinct {
                bounds,
                guards,
                value,
                ..
            } => {
                let mut v: Vec<i64> = self
                    .points(bounds, guards)
                    .iter()
                    .map(|p| self.affine(value, p))
                    .collect();
                let n = v.len();
                v.sort_unstable();
                v.dedup();
                v.len() == n
            }
            AssertData::Apart { left, right } => {
                let side = |f: &FamilyData| -> Vec<i64> {
                    self.points(&f.bounds, &f.guards)
                        .iter()
                        .map(|p| self.affine(&f.value, p))
                        .collect()
                };
                let (l, r) = (side(left), side(right));
                !l.iter().any(|x| r.contains(x))
            }
            AssertData::Stores { .. } => unreachable!("no stored value among these facts"),
        }
    }
}

const POOL: Pool = Pool {
    per_page: 4,
    elems: 2,
    width: 2,
    position_bytes: 4,
    page: 64,
    base: 32,
    pages: 9,
};
const CLASS: Class = Class {
    longest: 12,
    requests: 4,
};

/// Three requests and one padded: a prompt chunk of 3 tokens that ends at length 6, a request
/// without tokens, and a decode token at length 10. The first and the last share the page of
/// positions 0 to 3.
fn run() -> Run {
    let block_table = vec![
        5, 2, 0, /* */ 0, 0, 0, /* */ 5, 7, 1, /* */ 5, 2, 0,
    ];
    let slots = vec![23, 8, 9, 5, -1];
    Run {
        tables: [
            vec![],
            block_table,
            vec![6, 4, 10, 1],
            vec![0, 3, 3, 4, 4],
            slots,
        ],
        params: [4, 3],
        closed: vec![],
    }
}

/// Each live token's request and position.
const TOKENS: [(i64, i64); 4] = [(0, 3), (0, 4), (0, 5), (2, 9)];

#[test]
fn a_token_reads_its_own_window_once() {
    let (run, port) = (run(), read_port(POOL, CLASS));
    let points = run.points(&port.view.bounds, &port.view.guards);
    for (t, (request, position)) in TOKENS.iter().enumerate() {
        assert_eq!(
            run.affine(&port.members, &[t as i64, 0, 0, *request]),
            position + 1
        );
        for j in 0..CLASS.longest {
            for e in 0..POOL.elems {
                let here: Vec<_> = points
                    .iter()
                    .filter(|p| p[..3] == [t as i64, j, e])
                    .collect();
                assert_eq!(
                    here.len(),
                    usize::from(j <= *position),
                    "token {t} position {j}"
                );
                for p in here {
                    let page = run.tables[1][(request * 3 + j / 4) as usize];
                    assert_eq!(p[3], *request);
                    assert_eq!(
                        run.affine(&port.view.cells[0].offset, p),
                        32 + 64 * page + 4 * (j % 4) + 2 * e
                    );
                }
            }
        }
    }
}

#[test]
fn a_member_is_named_by_its_request_and_position() {
    let (run, t) = (
        run(),
        read_target(NodeIdData {
            base: NodeIx(0),
            sub: 0,
        }),
    );
    let key = |pt: &[i64]| (run.affine(&t.group, pt), run.affine(&t.index, pt));
    assert_eq!(key(&[3, 7, 0, 2]), (2, 7));
}

#[test]
fn a_token_is_written_where_it_is_read() {
    let (run, port) = (run(), read_port(POOL, CLASS));
    let view = write_output(POOL, OperandData::Body(0)).view;
    let written = run.points(&view.bounds, &view.guards);
    assert_eq!(written.len(), TOKENS.len() * POOL.elems as usize);
    for (t, (request, position)) in TOKENS.iter().enumerate() {
        for e in 0..POOL.elems {
            let w: Vec<_> = written
                .iter()
                .filter(|p| p[..3] == [t as i64, 0, e])
                .collect();
            assert_eq!(w.len(), 1);
            let read = [t as i64, *position, e, *request, position / 4, position % 4];
            assert!(run.holds(&port.view.guards, &read));
            assert_eq!(
                run.affine(&view.cells[0].offset, w[0]),
                run.affine(&port.view.cells[0].offset, &read)
            );
        }
    }
}

#[test]
fn the_facts_hold_and_each_can_fail() {
    let facts = || {
        read_facts(POOL, CLASS)
            .into_iter()
            .chain(write_facts(POOL))
            .collect::<Vec<_>>()
    };
    assert!(facts().iter().all(|f| run().fact(f)));
    // One change of a table each, and the first fact it breaks. Fact 11 follows from facts 4 and
    // 10, so none breaks it first.
    for (table, entry, value, broken) in [
        (1, 11, -1, 0),
        (1, 11, 9, 1),
        (2, 3, -1, 2),
        (2, 1, 13, 3),
        (3, 0, 1, 5),
        (3, 3, 3, 6),
        (3, 3, 5, 7),
        (3, 4, 3, 8),
        (3, 4, 5, 9),
        (3, 1, 4, 10),
        (2, 0, 2, 12),
        (4, 0, 36, 13),
        (4, 1, 9, 14),
    ] {
        let mut bad = run();
        bad.tables[table][entry] = value;
        assert_eq!(
            facts().iter().position(|f| !bad.fact(f)),
            Some(broken),
            "table {table} entry {entry}"
        );
    }
}

// ---------------------------------------------------------------- The check of the read
/// The check of the read after `edit`: up to 12 tokens of up to 4 requests. It gives the table of
/// the query starts and how many requests the facts cover.
fn checked(
    edit: impl FnOnce(&mut PortData, &mut Vec<AssertData>),
) -> Result<(TableAt, i64), &'static str> {
    let (mut port, mut facts) = (read_port(POOL, CLASS), read_facts(POOL, CLASS));
    edit(&mut port, &mut facts);
    let items = affine(linear(0, vec![(1, VarData::Param(LIVE_TOKENS))]), vec![]);
    find_read(
        &port,
        &items,
        &facts,
        &vec![(1, 12), (1, CLASS.requests)],
        &mut 0,
    )
    .map(|x| (x.b, x.n))
}

#[test]
fn the_read_passes_its_check() {
    assert_eq!(
        checked(|_, _| {}),
        Ok((
            TableAt {
                buf: STARTS.0,
                at: 0
            },
            CLASS.requests
        ))
    );
    // The served class: 131,072 positions, 16 a page, 1,024 elements a cached position.
    let pool = Pool {
        per_page: 16,
        elems: 1024,
        width: 2,
        position_bytes: 2048,
        page: 2_097_152,
        base: 0,
        pages: 8193,
    };
    let class = Class {
        longest: 131_072,
        requests: 32,
    };
    let items = affine(linear(0, vec![(1, VarData::Param(LIVE_TOKENS))]), vec![]);
    let ranges = vec![(1, 8192), (1, 32)];
    let served = find_read(
        &read_port(pool, class),
        &items,
        &read_facts(pool, class),
        &ranges,
        &mut 0,
    )
    .map(|x| (x.b, x.n));
    assert_eq!(
        served,
        Ok((
            TableAt {
                buf: STARTS.0,
                at: 0
            },
            class.requests
        ))
    );
}

/// The words of `a` that load the query starts or the lengths load them from one buffer, from words
/// `starts` and `lens` on.
fn in_one_block(a: &mut AffineData, starts: i64, lens: i64) {
    for (_, w) in &mut a.words {
        let by = match w.buffer {
            STARTS => starts,
            LENGTHS => lens,
            _ => continue,
        };
        w.index.constant += by;
        w.buffer = BLOCK;
    }
}

/// The upload block of a step, which holds both tables.
const BLOCK: BufferIx = BufferIx(9);

#[test]
fn a_read_whose_tables_share_an_upload_block_passes() {
    let moved = |port: (i64, i64), fact: (i64, i64)| {
        checked(|p, facts| {
            let pin = p.pin.iter_mut().flat_map(|x| &mut x.guards);
            for a in p.view.guards.iter_mut().chain(pin).chain([&mut p.members]) {
                in_one_block(a, port.0, port.1);
            }
            for f in facts {
                if let AssertData::AllHold { conclusion, .. } = f {
                    in_one_block(conclusion, fact.0, fact.1);
                }
            }
        })
    };
    let starts = |at| Ok((TableAt { buf: BLOCK.0, at }, CLASS.requests));
    assert_eq!(moved((64, 128), (64, 128)), starts(64));
    // The lengths may come first, and at the block's first word.
    assert_eq!(moved((64, 0), (64, 0)), starts(64));
    // The facts speak of starts, or of lengths, one word further on.
    assert_eq!(moved((64, 128), (65, 128)), Err(READ_STARTS));
    assert_eq!(moved((64, 128), (64, 129)), Err(READ_LONGEST));
}

#[test]
fn a_read_in_another_form_is_refused_with_its_cause() {
    // One position too many or too few for the token, and a count that is off by one.
    assert_eq!(
        checked(|p, _| p.view.guards[2].linear.constant = 1),
        Err(READ_END_GUARD)
    );
    assert_eq!(
        checked(|p, _| p.view.guards[2].linear.constant = -1),
        Err(READ_END_GUARD)
    );
    assert_eq!(
        checked(|p, _| p.members.linear.constant = 0),
        Err(READ_COUNT)
    );
    assert_eq!(
        checked(|p, _| p.members.words[0].1.buffer = STARTS),
        Err(READ_COUNT)
    );
    // A block table one page short, tokens that are not the items, and a missing or other pin.
    assert_eq!(
        checked(|p, _| p.view.bounds[4].constant -= 1),
        Err(READ_PAGES)
    );
    assert_eq!(
        checked(|p, _| p.view.bounds[0] = linear(12, vec![])),
        Err(READ_ITEMS)
    );
    assert_eq!(checked(|p, _| p.pin = None), Err(READ_PIN));
    assert_eq!(
        checked(|p, _| p.pin.as_mut().unwrap().guards.truncate(1)),
        Err(READ_PIN)
    );
    assert_eq!(
        checked(|p, _| p.pin.as_mut().unwrap().count.constant = 1),
        Err(READ_PIN)
    );
}

#[test]
fn a_read_without_one_of_its_facts_is_refused() {
    // The facts in `read_facts`' order: the ones the read's coverage rests on, and the cause when
    // each is gone.
    for (gone, cause) in [
        (3, READ_LONGEST),
        (5, READ_FIRST),
        (6, READ_LAST),
        (10, READ_STARTS),
        (12, READ_TOKENS),
    ] {
        let removed = |_: &mut PortData, facts: &mut Vec<AssertData>| {
            facts.remove(gone);
        };
        assert_eq!(checked(removed), Err(cause), "fact {gone}");
    }
    // The block table's range, and the ends that only the kernel's own reads need, are other
    // checks'.
    for spare in [0, 1, 2, 4, 7, 8, 9, 11] {
        let removed = |_: &mut PortData, facts: &mut Vec<AssertData>| {
            facts.remove(spare);
        };
        assert!(checked(removed).is_ok(), "fact {spare}");
    }
}

/// One pass over the facts for each fact it looks for.
#[test]
fn the_cost_of_the_check_is_linear_in_the_facts() {
    let cost = |n: usize| {
        let (port, mut facts) = (read_port(POOL, CLASS), read_facts(POOL, CLASS));
        let other = || once(affine(linear(7, vec![]), vec![]));
        facts.splice(0..0, (0..n).map(|_| other()));
        let items = affine(linear(0, vec![(1, VarData::Param(LIVE_TOKENS))]), vec![]);
        let mut steps = 0;
        assert!(find_read(
            &port,
            &items,
            &facts,
            &vec![(1, 12), (1, CLASS.requests)],
            &mut steps
        )
        .map(|x| (x.b, x.n))
        .is_ok());
        steps
    };
    assert_eq!(cost(1000) - cost(0), 5 * 1000);
}

// ---------------------------------------------------------------- The read as a unit's port
/// `n` words of an i32 table, read whole.
fn whole_table(table: BufferIx, n: i64) -> ViewData {
    let offset = affine(linear(0, vec![(4, VarData::Dim(0))]), vec![]);
    ViewData {
        rank: 3,
        bounds: vec![linear(n, vec![]), linear(1, vec![]), linear(1, vec![])],
        guards: vec![],
        cells: vec![CellData {
            buffer: table,
            offset,
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0, vec![]),
    }
}

// ---------------------------------------------------------------- A cached position kept once for
// a block of positions
/// How many blocks are closed up to a batch token's own position, entry `t` for token `t`.
const CLOSED: BufferIx = BufferIx(5);
/// Positions a block, and the cached positions of a page of blocks: the page holds the positions of
/// `POOL`'s times two.
const BLOCK_LEN: i64 = 4;
const PACKED: Pool = Pool {
    per_page: 2,
    ..POOL
};

/// `k` times the closed blocks of the token in coordinate 0.
fn closed(k: i64) -> (i64, WordData) {
    (
        k,
        word(CLOSED, linear(0, vec![(1, TOKEN)]), WordKindData::I32),
    )
}

/// The port that reads one cached position a closed block, up to the last one that the token's own
/// position closes or has before it: at most `longest / BLOCK_LEN` of them.
fn packed_port() -> PortData {
    let mut p = read_port(
        PACKED,
        Class {
            longest: CLASS.longest / BLOCK_LEN * 2,
            ..CLASS
        },
    );
    p.view.guards[2] = affine(linear(-1, vec![(-1, POSITION)]), vec![closed(1)]);
    p.members = affine(linear(0, vec![]), vec![closed(1)]);
    p
}

/// The facts of the packed read, for blocks of `block` positions: those of `read_facts` for
/// requests of up to twice the class's longest length, and the three on the closed blocks.
fn packed_facts(block: i64) -> Vec<AssertData> {
    let live = |p| linear(0, vec![(1, VarData::Param(p))]);
    let of = |table, more| {
        word(
            table,
            linear(more, vec![(1, VarData::Dim(1))]),
            WordKindData::I32,
        )
    };
    let own_token = || {
        vec![
            affine(linear(0, vec![(1, TOKEN)]), vec![(-1, of(STARTS, 0))]),
            affine(linear(-1, vec![(-1, TOKEN)]), vec![(1, of(STARTS, 1))]),
        ]
    };
    let tokens = |conclusion| AssertData::AllHold {
        rank: 2,
        bounds: vec![live(LIVE_TOKENS), live(LIVE_REQUESTS)],
        guards: own_token(),
        conclusion,
    };
    let own = |sign: i64| vec![(sign, of(LENGTHS, 0)), (-sign, of(STARTS, 1))];
    let with = |mut words: Vec<(i64, WordData)>, k| {
        words.push(closed(k));
        words
    };
    let mut facts = read_facts(
        PACKED,
        Class {
            longest: 2 * CLASS.longest,
            ..CLASS
        },
    );
    facts.extend([
        each(
            live(LIVE_TOKENS),
            affine(linear(0, vec![]), vec![closed(1)]),
        ),
        tokens(affine(linear(1, vec![(1, TOKEN)]), with(own(1), -block))),
        tokens(affine(
            linear(block - 2, vec![(-1, TOKEN)]),
            with(own(-1), block),
        )),
    ]);
    facts
}

/// How many blocks of the request in coordinate `d` were closed before the step, `k` times. The
/// word stands a request in the table that has one a token in `packed_port`.
fn before(k: i64, d: VarData) -> (i64, WordData) {
    (k, word(CLOSED, linear(0, vec![(1, d)]), WordKindData::I32))
}

/// `length - (end of the request's tokens) + (their first)`, `k` times, for the request in
/// coordinate `d`: how many positions it had before the step.
fn old_length(k: i64, d: VarData) -> Vec<(i64, WordData)> {
    let at = |table, more| word(table, linear(more, vec![(1, d.clone())]), WordKindData::I32);
    vec![(k, at(LENGTHS, 0)), (-k, at(STARTS, 1)), (k, at(STARTS, 0))]
}

/// The port of a unit that computes the whole step: one cached position for each block that was
/// closed before the step.
fn cut_packed_port() -> PortData {
    let mut p = packed_port();
    let ends = linear(-BLOCK_LEN, vec![(-BLOCK_LEN, POSITION)]);
    p.view.guards[2] = affine(ends, old_length(1, REQUEST));
    p.members = affine(linear(0, vec![]), vec![before(1, REQUEST)]);
    p
}

/// The facts of that port: those of `read_facts` for the longer requests, and the three on the
/// blocks from before the step, of `block` positions.
fn cut_packed_facts(block: i64) -> Vec<AssertData> {
    let live = || linear(0, vec![(1, VarData::Param(LIVE_REQUESTS))]);
    let first = VarData::Dim(0);
    let class = Class {
        longest: 2 * CLASS.longest,
        ..CLASS
    };
    let mut below = vec![before(block, first.clone())];
    below.extend(old_length(-1, first.clone()));
    let mut above = old_length(1, first.clone());
    above.push(before(-block, first.clone()));
    let mut facts = read_facts(PACKED, class);
    facts.extend([
        each(live(), affine(linear(0, vec![]), vec![before(1, first)])),
        each(live(), affine(linear(block - 1, vec![]), below)),
        each(live(), affine(linear(0, vec![]), above)),
    ]);
    facts
}

/// `run()` with the closed blocks of its tokens: tokens at positions 3, 4 and 5 of one request, and
/// 9 of another.
fn packed_run(closed: [i64; 4]) -> Run {
    Run {
        closed: closed.to_vec(),
        ..run()
    }
}

/// The three facts fix the number of closed blocks: every other number of any token breaks one of
/// them.
#[test]
fn the_word_of_a_token_is_the_number_of_its_closed_blocks() {
    let facts = packed_facts(BLOCK_LEN);
    let own = |r: &Run| facts[facts.len() - 3..].iter().position(|f| !r.fact(f));
    // The token at position 3 closes its block and reads it at once; those at 4 and 5 read the same
    // one.
    let honest = [1, 1, 1, 2];
    assert_eq!(own(&packed_run(honest)), None);
    for token in 0..4 {
        for lie in -2..6 {
            let mut c = honest;
            c[token] = lie;
            // Below 0; an open block or one more; a closed block left out.
            let broken = match lie {
                _ if lie == honest[token] => None,
                _ if lie < 0 => Some(0),
                _ if lie > honest[token] => Some(1),
                _ => Some(2),
            };
            assert_eq!(own(&packed_run(c)), broken, "token {token}, {lie} blocks");
        }
    }
}

/// The points of the packed read are one a closed block: block `j` lies at cached position `j % 2`
/// of page `j / 2`, which is where the page of its positions has it.
#[test]
fn a_token_reads_each_closed_block_once() {
    let (run, port) = (packed_run([1, 1, 1, 2]), packed_port());
    let points = run.points(&port.view.bounds, &port.view.guards);
    for (t, (request, position)) in TOKENS.iter().enumerate() {
        for j in 0..CLASS.longest / BLOCK_LEN * 2 {
            for e in 0..POOL.elems {
                let here: Vec<_> = points
                    .iter()
                    .filter(|p| p[..3] == [t as i64, j, e])
                    .collect();
                let end = BLOCK_LEN * j + BLOCK_LEN - 1;
                assert_eq!(
                    here.len(),
                    usize::from(end <= *position),
                    "token {t} block {j}"
                );
                for p in here {
                    assert_eq!((p[3], p[4], p[5]), (*request, j / 2, j % 2));
                    assert_eq!(
                        (p[4], p[5]),
                        (end / (2 * BLOCK_LEN), end % (2 * BLOCK_LEN) / BLOCK_LEN)
                    );
                }
            }
        }
    }
}

/// The check of the packed read after `edit`.
fn packed(
    edit: impl FnOnce(&mut PortData, &mut Vec<AssertData>),
) -> Result<Option<ClosedAt>, &'static str> {
    let (mut port, mut facts) = (packed_port(), packed_facts(BLOCK_LEN));
    edit(&mut port, &mut facts);
    let items = affine(linear(0, vec![(1, VarData::Param(LIVE_TOKENS))]), vec![]);
    find_read(
        &port,
        &items,
        &facts,
        &vec![(1, 12), (1, CLASS.requests)],
        &mut 0,
    )
    .map(|x| x.ends)
}

#[test]
fn a_read_of_closed_blocks_passes_its_check() {
    let ends = |block| {
        Ok(Some(ClosedAt {
            block,
            closed: TableAt {
                buf: CLOSED.0,
                at: 0,
            },
        }))
    };
    assert_eq!(packed(|_, _| {}), ends(BLOCK_LEN));
    // Blocks of one position are no blocks.
    assert_eq!(packed(|_, facts| *facts = packed_facts(1)), Err(READ_ONE));
    // A read with a cached position for every text position has no such word.
    let items = affine(linear(0, vec![(1, VarData::Param(LIVE_TOKENS))]), vec![]);
    let plain = find_read(
        &read_port(POOL, CLASS),
        &items,
        &read_facts(POOL, CLASS),
        &vec![(1, 12), (1, 4)],
        &mut 0,
    )
    .unwrap();
    assert_eq!(plain.ends, None);
}

/// Two pieces of three tokens, each over the place that closes a block, the last one before it and
/// the first after it: `k-2, k-1, k` and `2k-2, 2k-1, 2k`. Both start inside a block, so the first
/// token of all reads nothing. Two padded tokens come last.
fn two_pieces(k: i64) -> (Run, [(i64, i64); 6]) {
    let block_table = vec![
        5, 2, 0, /* */ 0, 0, 0, /* */ 3, 7, 1, /* */ 0, 0, 0,
    ];
    let tables = [
        vec![],
        block_table,
        vec![k + 1, 4, 2 * k + 1, 1],
        vec![0, 3, 3, 6, 6],
        vec![],
    ];
    let tokens = [
        (0, k - 2),
        (0, k - 1),
        (0, k),
        (2, 2 * k - 2),
        (2, 2 * k - 1),
        (2, 2 * k),
    ];
    (
        Run {
            tables,
            params: [6, 3],
            closed: vec![0, 1, 1, 1, 2, 2, 99, -7],
        },
        tokens,
    )
}

/// At the edges of blocks of 4 and of 128 the three facts leave one number for each token, and the
/// read has the blocks up to it, each at one cell and under a place that the token has before it.
/// What stands in the words of padded tokens is asked by nothing.
#[test]
fn a_piece_that_starts_inside_a_block_reads_the_blocks_behind_each_token() {
    for k in [BLOCK_LEN, 128] {
        let (honest, tokens) = two_pieces(k);
        let facts = packed_facts(k);
        let whole = |r: &Run| facts[facts.len() - 3..].iter().all(|f| r.fact(f));
        for (t, (_, position)) in tokens.iter().enumerate() {
            for count in -1..5 {
                let mut run = two_pieces(k).0;
                run.closed[t] = count;
                assert_eq!(
                    whole(&run),
                    count == (position + 1) / k,
                    "k {k}, token {t}, {count} blocks"
                );
            }
        }
        let port = packed_port();
        let points = honest.points(&port.view.bounds, &port.view.guards);
        for (t, (request, position)) in tokens.iter().enumerate() {
            assert_eq!(
                honest.affine(&port.members, &[t as i64]),
                (position + 1) / k
            );
            for j in 0..6 {
                let here: Vec<_> = points
                    .iter()
                    .filter(|p| p[..3] == [t as i64, j, 0])
                    .collect();
                assert_eq!(
                    here.len(),
                    usize::from(k * j + k - 1 <= *position),
                    "k {k}, token {t}, block {j}"
                );
                assert!(here.iter().all(|p| p[3..] == [*request, j / 2, j % 2]));
            }
        }
        assert!(
            points.iter().all(|p| p[0] < 6),
            "a padded token reads nothing"
        );
    }
}

/// The count is a word of 32 bits with a sign, as the facts speak of it: one of another kind is
/// another count.
#[test]
fn a_count_of_another_width_is_refused() {
    let wide = |a: &mut AffineData| a.words[0].1.kind = WordKindData::I64;
    assert_eq!(packed(|p, _| wide(&mut p.members)), Err(READ_COUNT));
    assert_eq!(
        packed(|p, _| wide(&mut p.view.guards[2])),
        Err(READ_END_GUARD)
    );
}

#[test]
fn a_read_of_another_number_of_blocks_is_refused_with_its_cause() {
    // One block more or fewer than the word says, in the guard and in the count.
    assert_eq!(
        packed(|p, _| p.view.guards[2].linear.constant = 0),
        Err(READ_END_GUARD)
    );
    assert_eq!(
        packed(|p, _| p.view.guards[2].linear.constant = -2),
        Err(READ_END_GUARD)
    );
    assert_eq!(
        packed(|p, _| p.members.linear.constant = 1),
        Err(READ_COUNT)
    );
    assert_eq!(
        packed(|p, _| p.members.linear.constant = -1),
        Err(READ_COUNT)
    );
    // The token's own position is counted, and not its blocks.
    assert_eq!(
        packed(|p, _| p.members = up_to_token(1, vec![])),
        Err(READ_COUNT)
    );
    // The facts let an open block in: by one position, by all but one, or without a word on it.
    let last = |f: &mut Vec<AssertData>, back: usize, by: i64| {
        let n = f.len();
        if let AssertData::AllHold { conclusion, .. } = &mut f[n - back] {
            conclusion.linear.constant += by;
        }
    };
    assert_eq!(packed(|_, f| last(f, 2, 1)), Err(READ_WHOLE));
    assert_eq!(packed(|_, f| last(f, 2, BLOCK_LEN - 1)), Err(READ_WHOLE));
    assert_eq!(packed(|_, f| drop(f.remove(f.len() - 2))), Err(READ_WHOLE));
    // They let a closed block be left out.
    assert_eq!(packed(|_, f| last(f, 1, 1)), Err(READ_NONE_LEFT));
    assert_eq!(packed(|_, f| drop(f.pop())), Err(READ_NONE_LEFT));
    assert_eq!(
        packed(|_, f| drop(f.remove(f.len() - 3))),
        Err(READ_CLOSED_LOW)
    );
    // One of the two speaks of another layer's blocks.
    assert_eq!(
        packed(|_, f| *f.last_mut().unwrap() = packed_facts(128).pop().unwrap()),
        Err(READ_NONE_LEFT)
    );
    // The lengths may pass the pages of the blocks.
    assert_eq!(
        packed(|_, f| f[3] = read_facts(
            PACKED,
            Class {
                longest: 25,
                ..CLASS
            }
        )[3]
        .clone()),
        Err(READ_LONGEST)
    );
}

/// The check of the read as port 0 of a unit, for values of `len` elements, after `edit`.
fn as_port(
    len: i64,
    edit: impl FnOnce(&mut ContractData, &mut BindingData),
) -> Result<(), &'static str> {
    let one = || affine(linear(0, vec![]), vec![]);
    let node = || NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    let mut k = ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![
                whole_table(LENGTHS, CLASS.requests),
                whole_table(STARTS, CLASS.requests + 1),
            ],
            writes: vec![],
            int_pre: read_facts(POOL, CLASS),
            int_post: vec![],
        }],
        items: affine(linear(0, vec![(1, VarData::Param(LIVE_TOKENS))]), vec![]),
        inputs: vec![read_port(POOL, CLASS)],
        body: vec![],
        outputs: vec![],
    };
    let mut b = BindingData {
        body_nodes: vec![],
        item_group: one(),
        item_index: one(),
        inputs: vec![read_target(node())],
        outputs: vec![],
    };
    edit(&mut k, &mut b);
    let tables = [
        CLASS.requests * (CLASS.longest / POOL.per_page),
        CLASS.requests,
        CLASS.requests + 1,
    ];
    // The slots and the closed blocks of 12 tokens come last.
    let sizes = [POOL.pages * POOL.page]
        .into_iter()
        .chain(tables.map(|n| 4 * n))
        .chain([8 * 12, 4 * 12]);
    let frame = FrameData {
        params: vec![(0, 12), (1, CLASS.requests), (1, 48)],
        allocs: sizes
            .map(|n| AllocData {
                device: 0,
                tiles: vec![linear(n, vec![])],
            })
            .collect(),
        buffers: (0..6)
            .map(|alloc| BufferData {
                alloc,
                first: 0,
                count: 1,
            })
            .collect(),
    };
    let mut kept = PointsKept::new();
    let given = kept.given(&frame.params, &k.events[0].int_pre);
    check_port(
        &frame,
        &k,
        &b,
        (0, len as u64),
        &mut UnitAsked::new(given),
        &mut kept,
        &mut 0,
    )
}

#[test]
fn the_read_passes_as_a_port() {
    assert_eq!(as_port(POOL.elems, |_, _| {}), Ok(()));
    // The table may be read by a later event of the unit.
    let later = |k: &mut ContractData, _: &mut BindingData| {
        let starts = k.events[0].reads.pop().unwrap();
        let (launches, preds) = (vec![], vec![0]);
        k.events.push(EventData {
            launches,
            preds,
            reads: vec![starts],
            writes: vec![],
            int_pre: vec![],
            int_post: vec![],
        });
    };
    assert_eq!(as_port(POOL.elems, later), Ok(()));
}

/// The read of the positions before the record, as a port of a unit: it has one point for each
/// position, where its request has one token in the record.
#[test]
fn the_read_that_leaves_the_own_position_out_passes_as_a_port() {
    let start = |more, d| {
        let at = linear(more, vec![(1, VarData::Dim(d))]);
        word(STARTS, at, WordKindData::I32)
    };
    let earlier = |k: &mut ContractData, most: Option<i64>| {
        let port = &mut k.inputs[0];
        let guard = &mut port.view.guards[2];
        guard.linear = linear(-1, vec![(-1, VarData::Dim(1))]);
        guard.words.push((1, start(0, 3)));
        port.members.linear.constant = 0;
        if let Some(most) = most {
            let live = linear(0, vec![(1, VarData::Param(LIVE_REQUESTS))]);
            let one = vec![(-1, start(1, 0)), (1, start(0, 0))];
            let fact = each(live, affine(linear(most, vec![]), one));
            k.events[0].int_pre.push(fact);
        }
    };
    assert_eq!(as_port(POOL.elems, |k, _| earlier(k, Some(1))), Ok(()));
    assert_eq!(
        as_port(POOL.elems, |k, _| earlier(k, None)),
        Err(PORT_POINTS)
    );
}

/// A fact may be stated for a unit that has a token, `1 <= N`: a unit may have none, and at a token
/// `0 <= t < N` says that there is one.
#[test]
fn a_fact_for_units_with_a_token_serves_each_token() {
    let with = |least: i64| {
        as_port(POOL.elems, |k, _| {
            let of_last = |a: &&mut AssertData| match a {
                AssertData::AllHold {
                    rank: 0,
                    conclusion,
                    ..
                } => matches!(
                    conclusion.linear.terms.first(),
                    Some((-1, VarData::Param(LIVE_TOKENS)))
                ),
                _ => false,
            };
            let mut found = 0;
            for f in k.events[0].int_pre.iter_mut().filter(of_last) {
                let AssertData::AllHold { guards, .. } = f else {
                    unreachable!("only such facts are asked for")
                };
                let some = linear(-least, vec![(1, VarData::Param(LIVE_TOKENS))]);
                guards.push(affine(some, vec![]));
                found += 1;
            }
            assert_eq!(
                found, 2,
                "the last start, live and padded, is past the tokens"
            );
        })
    };
    assert_eq!(with(1), Ok(()));
    // Stated for units with two tokens or more it says nothing of the token of a unit that has one.
    assert_eq!(with(2), Err(PORT_POINTS));
}

#[test]
fn a_port_that_breaks_a_rule_of_the_read_is_refused_with_its_cause() {
    assert_eq!(as_port(POOL.elems + 1, |_, _| {}), Err(PORT_SHAPE));
    // Another pin, and no pin.
    let other = |b: &mut BindingData| b.inputs[0].pin.as_mut().unwrap().count.constant = 1;
    assert_eq!(as_port(POOL.elems, |_, b| other(b)), Err(PORT_SHAPE));
    assert_eq!(
        as_port(POOL.elems, |_, b| b.inputs[0].pin = None),
        Err(PORT_SHAPE)
    );
    // An index word in the name that is not the first position of the token or the first token of
    // its request.
    let word = || (1, of_request(STARTS, 0));
    assert_eq!(
        as_port(POOL.elems, |_, b| b.inputs[0].index.words.push(word())),
        Err(PORT_NAME)
    );
    // No launch of the unit reads the query starts: the first one asks for a fact about each, so a
    // launch before the unit did.
    assert_eq!(
        as_port(POOL.elems, |k, _| k.events[0].reads.truncate(1)),
        Ok(())
    );
    // The unit writes the lengths.
    let writes = |k: &mut ContractData, _: &mut BindingData| {
        let mut lengths = whole_table(LENGTHS, CLASS.requests);
        lengths.write_units = whole_table(LENGTHS, CLASS.requests).cells;
        k.events[0].writes.push(lengths);
    };
    assert_eq!(as_port(POOL.elems, writes), Err(PORT_WRITTEN));
}

/// **The blocks from before the step as a port**: its guard ends it at the request's older length,
/// its name is the position that ends the member's block, of the length that the guard says, and
/// its count is a word of the host.
#[test]
fn a_port_of_the_blocks_from_before_the_step_passes() {
    let port = |block: i64, facts: Vec<AssertData>| {
        as_port(POOL.elems, |k, b| {
            k.inputs[0] = cut_packed_port();
            k.events[0].int_pre = facts;
            b.inputs[0].index = affine(linear(block - 1, vec![(block, POSITION)]), vec![]);
        })
    };
    assert_eq!(port(BLOCK_LEN, cut_packed_facts(BLOCK_LEN)), Ok(()));
    // The name is by the ends of longer blocks, of shorter ones, or of every position.
    for block in [2 * BLOCK_LEN, BLOCK_LEN / 2, 1] {
        assert_eq!(port(block, cut_packed_facts(BLOCK_LEN)), Err(READ_BLOCK));
    }
    // Or it is a window's: from a word of the token on, a position a member.
    let window = as_port(POOL.elems, |k, b| {
        k.inputs[0] = cut_packed_port();
        k.events[0].int_pre = cut_packed_facts(BLOCK_LEN);
        b.inputs[0].index = affine(linear(0, vec![(1, POSITION)]), vec![closed(1)]);
    });
    assert_eq!(window, Err(READ_BLOCK));
    // The rule of points needs that the count leaves no closed block out, and that it counts no
    // open one. That it is not below 0 follows from the first and from the length before the step,
    // which is not; without both, no more. Nor may the facts speak of blocks of another length.
    let whole = cut_packed_facts(BLOCK_LEN).len();
    let without = |gone: &[usize]| {
        let facts = cut_packed_facts(BLOCK_LEN).into_iter().enumerate();
        let left = facts.filter(|(i, _)| !gone.contains(&(whole - 1 - i)));
        port(BLOCK_LEN, left.map(|(_, f)| f).collect())
    };
    let (above, below, not_negative, old_not_negative) = (0, 1, 2, 3);
    assert_eq!(
        [
            without(&[above]),
            without(&[below]),
            without(&[not_negative]),
            without(&[not_negative, old_not_negative]),
        ],
        [Err(PORT_POINTS), Err(PORT_POINTS), Ok(()), Err(PORT_POINTS)]
    );
    for block in [2 * BLOCK_LEN, BLOCK_LEN / 2] {
        assert_eq!(port(BLOCK_LEN, cut_packed_facts(block)), Err(PORT_POINTS));
    }
}

/// The packed read as a port: its name is the position that ends the member's block, of the length
/// that the facts count.
#[test]
fn a_port_of_closed_blocks_is_named_by_the_ends_of_blocks() {
    let port = |name: LinearData, facts: Vec<AssertData>| {
        as_port(POOL.elems, |k, b| {
            k.inputs[0] = packed_port();
            k.events[0].reads.push(whole_table(CLOSED, 12));
            k.events[0].int_pre = facts;
            b.inputs[0].index = affine(name, vec![]);
        })
    };
    let ends = |block: i64| linear(block - 1, vec![(block, POSITION)]);
    assert_eq!(port(ends(BLOCK_LEN), packed_facts(BLOCK_LEN)), Ok(()));
    // A count that may leave a closed block out has a point for each member that it counts. The
    // name says that these are the closed ones.
    let mut some = packed_facts(BLOCK_LEN);
    some.pop();
    assert_eq!(port(ends(BLOCK_LEN), some), Err(READ_NONE_LEFT));
    // The blocks of another layer; every position; the first position of the block, and the next
    // block's end.
    for name in [
        ends(128),
        ends(1),
        linear(0, vec![(BLOCK_LEN, POSITION)]),
        linear(7, vec![(BLOCK_LEN, POSITION)]),
    ] {
        assert_eq!(port(name, packed_facts(BLOCK_LEN)), Err(READ_BLOCK));
    }
    // The contract does not say that its call reads the count, or says it of fewer tokens than a
    // step may have, or of another table.
    for reads in [
        vec![],
        vec![whole_table(CLOSED, 11)],
        vec![whole_table(LENGTHS, 12)],
    ] {
        let undeclared = as_port(POOL.elems, |k, b| {
            k.inputs[0] = packed_port();
            k.events[0].reads.extend(reads);
            k.events[0].int_pre = packed_facts(BLOCK_LEN);
            b.inputs[0].index = affine(ends(BLOCK_LEN), vec![]);
        });
        assert_eq!(undeclared, Err(READ_COUNTED));
    }
    // A read of each position under the ends of blocks: the name alone makes no read of blocks.
    let plain = as_port(POOL.elems, |_, b| {
        b.inputs[0].index = affine(ends(BLOCK_LEN), vec![])
    });
    assert_eq!(plain, Err(READ_BLOCK));
    // Blocks of one position: a request then has more of them than the view has places.
    assert_eq!(port(ends(1), packed_facts(1)), Err(PORT_POINTS));
    // The unit writes the word that counts the token's blocks, or the starts that its pin reads, in
    // its first event or in a later one: the count is an earlier unit's. The lengths are no word of
    // this read. Only the facts at the unit's start speak of them, and the pass over the facts
    // looks at who writes before that.
    for (table, n) in [(CLOSED, 12), (STARTS, CLASS.requests + 1)] {
        for later in [false, true] {
            let writes = as_port(POOL.elems, |k, b| {
                k.inputs[0] = packed_port();
                k.events[0].reads.push(whole_table(CLOSED, 12));
                k.events[0].int_pre = packed_facts(BLOCK_LEN);
                b.inputs[0].index = affine(ends(BLOCK_LEN), vec![]);
                let mut words = whole_table(table, n);
                words.write_units = whole_table(table, n).cells;
                if later {
                    let (launches, preds, reads) = (vec![], vec![0], vec![]);
                    k.events.push(EventData {
                        launches,
                        preds,
                        reads,
                        writes: vec![],
                        int_pre: vec![],
                        int_post: vec![],
                    });
                }
                k.events.last_mut().unwrap().writes.push(words);
            });
            assert_eq!(
                writes,
                Err(PORT_WRITTEN),
                "buffer {}, later event: {later}",
                table.0
            );
        }
    }
}

// ---------------------------------------------------------------- One of several cards
/// How many batch tokens the whole step has, of which a card has some.
const STEP_TOKENS: ParamIx = ParamIx(2);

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

/// A card reads whole pages of its own tokens, the first card's too: its number of tokens is not
/// the step's.
#[test]
fn a_card_reads_its_own_tokens_of_the_step() {
    for (c, some) in [(0, false), (0, true), (4, false), (4, true)] {
        assert_eq!(
            as_port(POOL.elems, |k, b| as_card(k, b, c, some)),
            Ok(()),
            "{c}"
        );
        // Its tokens are not said to be the step's, or one of them is said to lie behind it: a
        // token may have no request.
        let alone = |k: &mut ContractData, b: &mut BindingData| {
            as_card(k, b, c, some);
            k.events[0].int_pre.pop();
        };
        assert_eq!(as_port(POOL.elems, alone), Err(PORT_POINTS), "{c}");
        let one_more = |k: &mut ContractData, b: &mut BindingData| {
            as_card(k, b, c, some);
            *k.events[0].int_pre.last_mut().unwrap() = rows_fact(c - 1, some);
        };
        assert_eq!(as_port(POOL.elems, one_more), Err(PORT_POINTS), "{c}");
    }
}

/// The closed blocks of a card's tokens, counted in a table of its own: entry `t` for its token
/// `t`.
#[test]
fn a_card_reads_the_closed_blocks_of_its_own_tokens() {
    let ends = |block: i64| linear(block - 1, vec![(block, POSITION)]);
    let port =
        |(c, some): (i64, bool), reads: Vec<ViewData>, name: LinearData, facts: Vec<AssertData>| {
            as_port(POOL.elems, |k, b| {
                k.inputs[0] = packed_port();
                k.events[0].reads.extend(reads);
                k.events[0].int_pre = facts;
                b.inputs[0].index = affine(name, vec![]);
                as_card(k, b, c, some);
            })
        };
    let (own, facts) = (|| vec![whole_table(CLOSED, 12)], || packed_facts(BLOCK_LEN));
    for (c, some) in [(0, false), (0, true), (4, false), (4, true)] {
        assert_eq!(
            port((c, some), own(), ends(BLOCK_LEN), facts()),
            Ok(()),
            "{c}"
        );
        // The blocks of another layer, and a count that may leave a closed block out.
        assert_eq!(
            port((c, some), own(), ends(128), facts()),
            Err(READ_BLOCK),
            "{c}"
        );
        let mut fewer = facts();
        fewer.pop();
        assert_eq!(
            port((c, some), own(), ends(BLOCK_LEN), fewer),
            Err(READ_NONE_LEFT),
            "{c}"
        );
        // The card declares fewer entries than it may have tokens, none, or those of another table.
        for reads in [
            vec![],
            vec![whole_table(CLOSED, 11)],
            vec![whole_table(LENGTHS, 12)],
        ] {
            let said = port((c, some), reads, ends(BLOCK_LEN), facts());
            assert_eq!(said, Err(READ_COUNTED), "{c}");
        }
    }
    // The card has starts and lengths of its own too, cut to its tokens. What they say of the
    // closed blocks stands in front, as the card counts its tokens: in another buffer, or behind
    // the step's starts in theirs.
    for (starts, behind) in [(SLOTS, 0), (STARTS, 64)] {
        let cut = |w: &mut WordData| match w.buffer {
            STARTS => (w.buffer, w.index.constant) = (starts, w.index.constant + behind),
            LENGTHS => w.buffer = BLOCK_TABLE,
            _ => {}
        };
        let read = as_port(POOL.elems, |k, b| {
            k.inputs[0] = packed_port();
            k.events[0].reads.extend(own());
            k.events[0].int_pre = facts();
            b.inputs[0].index = affine(ends(BLOCK_LEN), vec![]);
            as_card(k, b, 4, true);
            let mut own_tables = facts().split_off(facts().len() - 2);
            for f in &mut own_tables {
                let AssertData::AllHold {
                    guards, conclusion, ..
                } = f
                else {
                    unreachable!("only such facts here")
                };
                let terms = guards.iter_mut().chain([conclusion]);
                terms.flat_map(|a| &mut a.words).for_each(|(_, w)| cut(w));
            }
            k.events[0].int_pre.splice(0..0, own_tables);
        });
        assert_eq!(read, Ok(()), "{starts:?}");
    }
    // The card's entries are declared from another token on.
    let mut later = whole_table(CLOSED, 12);
    later.cells[0].offset.linear.constant = 16;
    assert_eq!(
        port((4, true), vec![later], ends(BLOCK_LEN), facts()),
        Err(READ_COUNTED)
    );
}
