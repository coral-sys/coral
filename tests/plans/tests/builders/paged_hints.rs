//! `coral_plan_schema::pieces` on reads through a page table: a kept value's rows, read by
//! attention and by the exit fact. A small plan in the served forms: the record's inbox, its
//! staging block and its device block hold a request's length and first row; unit 0 fills the
//! staging block, unit 1 uploads it, unit 2 stores this record's rows, unit 3 reads all of them.
//! Each read gets two pieces: the rows of earlier records from the entry fact, whose guard reads
//! the inbox, and this record's from the store. Taking away one fact that a piece needs leaves the
//! read without a hint. A gather, which reads the row that a table picks, gets one.
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::pieces::pieces;

use VarWire::Dim as D;

fn lin(c: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(c: i64, terms: Vec<(i64, VarWire)>, words: Vec<(i64, WordWire)>) -> AffineWire {
    AffineWire {
        linear: lin(c, terms),
        words,
    }
}

#[allow(non_snake_case)]
fn param(p: u64) -> VarWire {
    VarWire::Param(ParamIxWire(p))
}

/// Parameters: live rows (1 to 8), live requests (1 to 2), pages (1 to 4).
const ROWS_PARAM: u64 = 0;
const REQUESTS_PARAM: u64 = 1;
const PAGES: u64 = 2;
/// Buffers: the page pool, the rows' slots, the page table, and one block of 16 words in three
/// places.
const POOL: u64 = 0;
const SLOTS: u64 = 1;
const TABLE: u64 = 2;
const DEVICE: u64 = 3;
const STAGE: u64 = 4;
const INBOX: u64 = 5;
/// The block: lengths from word 0, first rows from word 8.
const BLOCK: i64 = 16;
const STARTS: i64 = 8;

fn word(b: u64, k: i64, d: u64, kind: WordKindWire) -> WordWire {
    WordWire {
        buffer: BufferIxWire(b),
        index: lin(k, vec![(1, D(d))]),
        kind,
    }
}

/// The length of request `d`, and its first row `s` requests on, in block `b`.
fn len(b: u64, d: u64) -> WordWire {
    word(b, 0, d, WordKindWire::I32)
}

fn first(b: u64, s: i64, d: u64) -> WordWire {
    word(b, STARTS + s, d, WordKindWire::I32)
}

fn slot() -> WordWire {
    word(SLOTS, 0, 0, WordKindWire::I64)
}

fn page(request: u64, page: u64) -> WordWire {
    WordWire {
        buffer: BufferIxWire(TABLE),
        index: lin(0, vec![(8192, D(request)), (1, D(page))]),
        kind: WordKindWire::I32,
    }
}

fn holds(bounds: Vec<LinearWire>, guards: Vec<AffineWire>, conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

/// Block `x` equals block `y`, both halves.
fn equal(x: u64, y: u64) -> Vec<AssertWire> {
    let half = |a, b| {
        let words = vec![(1, len(a, 0)), (-1, len(b, 0))];
        holds(vec![lin(BLOCK, vec![])], vec![], aff(0, vec![], words))
    };
    vec![half(x, y), half(y, x)]
}

/// Row `t` of request `s` at position `16 p + r` goes to row `r` of page `table[s, p]`, both
/// halves.
fn slot_facts() -> Vec<AssertWire> {
    let half = |k: i64| {
        let (last, l) = (first(DEVICE, 1, 1), len(DEVICE, 1));
        holds(
            vec![
                lin(0, vec![(1, param(ROWS_PARAM))]),
                lin(0, vec![(1, param(REQUESTS_PARAM))]),
                lin(8192, vec![]),
                lin(16, vec![]),
            ],
            vec![
                aff(0, vec![(1, D(0))], vec![(-1, first(DEVICE, 0, 1))]),
                aff(-1, vec![(-1, D(0))], vec![(1, last.clone())]),
                aff(
                    0,
                    vec![(16, D(2)), (1, D(3)), (-1, D(0))],
                    vec![(-1, l.clone()), (1, last.clone())],
                ),
                aff(
                    0,
                    vec![(1, D(0)), (-16, D(2)), (-1, D(3))],
                    vec![(1, l), (-1, last)],
                ),
            ],
            aff(
                0,
                vec![(-k, D(3))],
                vec![(k, slot()), (-16 * k, page(1, 2))],
            ),
        )
    };
    vec![half(1), half(-1)]
}

fn view(bounds: Vec<LinearWire>, guards: Vec<AffineWire>, offset: AffineWire) -> ViewWire {
    let cell = CellWire {
        buffer: BufferIxWire(POOL),
        offset,
        width: 2,
    };
    ViewWire {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn name(group: (i64, Option<u64>), index: u64) -> TargetWire {
    let dim = |d: u64| vec![(1, D(d))];
    TargetWire {
        node: NodeIdWire {
            base: NodeIxWire(5),
            sub: 0,
        },
        group: aff(group.0, group.1.map_or(vec![], dim), vec![]),
        index: aff(0, dim(index), vec![]),
        element: aff(
            0,
            dim(if group.1.is_some() { index + 1 } else { 2 }),
            vec![],
        ),
        pin: None,
    }
}

/// A request's kept rows: `(position, element, request, page, row in page)` where `guard` holds.
fn kept(guard: AffineWire) -> AssertWire {
    let bounds = vec![
        lin(131072, vec![]),
        lin(2, vec![]),
        lin(0, vec![(1, param(REQUESTS_PARAM))]),
        lin(8192, vec![]),
        lin(16, vec![]),
    ];
    let place = |k: i64| aff(0, vec![(k, D(0)), (-16 * k, D(3)), (-k, D(4))], vec![]);
    let offset = aff(0, vec![(4, D(4)), (2, D(1))], vec![(128, page(2, 3))]);
    AssertWire::Stores {
        view: view(bounds, vec![guard, place(1), place(-1)], offset),
        target: name((0, Some(2)), 0),
    }
}

/// Attention's read: `(row, position, element, request, page, row in page)`, its name pinned to the
/// row's request.
fn read() -> (ViewWire, TargetWire) {
    let bounds = vec![
        lin(0, vec![(1, param(ROWS_PARAM))]),
        lin(131072, vec![]),
        lin(2, vec![]),
        lin(0, vec![(1, param(REQUESTS_PARAM))]),
        lin(8192, vec![]),
        lin(16, vec![]),
    ];
    let mine = vec![
        aff(0, vec![(1, D(0))], vec![(-1, first(DEVICE, 0, 3))]),
        aff(-1, vec![(-1, D(0))], vec![(1, first(DEVICE, 1, 3))]),
    ];
    let mut guards = mine.clone();
    guards.push(aff(
        0,
        vec![(1, D(0)), (-1, D(1))],
        vec![(1, len(DEVICE, 3)), (-1, first(DEVICE, 1, 3))],
    ));
    guards.push(aff(0, vec![(1, D(1)), (-16, D(4)), (-1, D(5))], vec![]));
    guards.push(aff(0, vec![(-1, D(1)), (16, D(4)), (1, D(5))], vec![]));
    let offset = aff(0, vec![(4, D(5)), (2, D(2))], vec![(128, page(3, 4))]);
    let pin = Some(PinWire {
        guards: mine,
        count: lin(0, vec![(1, param(REQUESTS_PARAM))]),
    });
    (
        view(bounds, guards, offset),
        TargetWire {
            pin,
            ..name((0, Some(3)), 1)
        },
    )
}

/// The store: `(row, 0, element, page, row in page)` at the row's slot.
fn store() -> (ViewWire, TargetWire) {
    let bounds = vec![
        lin(0, vec![(1, param(ROWS_PARAM))]),
        lin(1, vec![]),
        lin(2, vec![]),
        lin(0, vec![(1, param(PAGES))]),
        lin(16, vec![]),
    ];
    let guards = vec![
        aff(0, vec![], vec![(1, slot())]),
        aff(0, vec![(16, D(3)), (1, D(4))], vec![(-1, slot())]),
        aff(0, vec![(-16, D(3)), (-1, D(4))], vec![(1, slot())]),
    ];
    (
        view(
            bounds,
            guards,
            aff(0, vec![(128, D(3)), (4, D(4)), (2, D(2))], vec![]),
        ),
        name((-2, None), 0),
    )
}

/// One allocation a buffer: the pool of four pages, eight slots, the table, and the three blocks.
fn frame() -> FrameWire {
    let bytes = [4 * 128, 64, 4 * 16384, 4 * BLOCK, 4 * BLOCK, 4 * BLOCK];
    FrameWire {
        params: vec![(1, 8), (1, 2), (1, 4)],
        allocs: bytes
            .iter()
            .map(|b| AllocWire {
                device: 0,
                tiles: vec![lin(*b, vec![])],
            })
            .collect(),
        buffers: (0..6)
            .map(|b| BufferWire {
                alloc: b,
                first: 0,
                count: 1,
            })
            .collect(),
    }
}

type Io = Vec<(ViewWire, TargetWire)>;

type Unit = (Vec<AssertWire>, Io, Io);

/// The plan and its contracts from the facts that the fill, the upload and the entry state.
fn plan(
    fill: Vec<AssertWire>,
    upload: Vec<AssertWire>,
    entry: Vec<AssertWire>,
) -> (PlanWire, Vec<ContractWire>) {
    let units = vec![
        (fill, vec![], vec![]),
        (upload, vec![], vec![]),
        (vec![], vec![], vec![store()]),
        (vec![], vec![read()], vec![]),
    ];
    plan_of(
        units,
        entry,
        vec![kept(aff(-1, vec![(-1, D(0))], vec![(1, len(DEVICE, 2))]))],
    )
}

/// The plan and its contracts, unit `u` with contract `u`: what it leaves behind, reads and stores.
fn plan_of(
    units: Vec<Unit>,
    entry: Vec<AssertWire>,
    exit: Vec<AssertWire>,
) -> (PlanWire, Vec<ContractWire>) {
    let none = || aff(0, vec![], vec![]);
    let mut plan = PlanWire {
        units: vec![],
        streams: 1,
        entry,
        exit,
        exit_srcs: vec![],
        frame: frame(),
        captured: None,
        hints: vec![],
    };
    let mut contracts = vec![];
    for (u, (int_post, inputs, outputs)) in units.into_iter().enumerate() {
        let names = |io: &Io| io.iter().map(|(_, t)| t.clone()).collect();
        plan.units.push(UnitWire {
            contract: ContractIxWire(u as u64),
            binding: BindingWire {
                body_nodes: vec![],
                item_group: none(),
                item_index: none(),
                inputs: names(&inputs),
                outputs: names(&outputs),
            },
            stream: StreamIxWire(0),
            waits: vec![],
            int_srcs: vec![],
        });
        let event = EventWire {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes: vec![],
            int_pre: vec![],
            int_post,
        };
        let port = |(view, _)| PortWire {
            view,
            members: none(),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        let output = |(view, _)| OutputWire {
            view,
            source: OperandWire::Body(0),
            live: vec![],
            pin: None,
        };
        contracts.push(ContractWire {
            events: vec![event],
            items: none(),
            inputs: inputs.into_iter().map(port).collect(),
            body: vec![],
            outputs: outputs.into_iter().map(output).collect(),
        });
    }
    (plan, contracts)
}

/// What the upload states: the block's copy, `first[s] >= 0`, the slots, and that a request's rows
/// end within the record's.
fn upload() -> Vec<AssertWire> {
    let mut all = equal(DEVICE, STAGE);
    all.push(holds(
        vec![lin(2, vec![])],
        vec![],
        aff(0, vec![], vec![(1, first(DEVICE, 0, 0))]),
    ));
    all.extend(slot_facts());
    let end = aff(
        0,
        vec![(1, param(ROWS_PARAM))],
        vec![(-1, first(DEVICE, 1, 0))],
    );
    all.push(holds(
        vec![lin(0, vec![(1, param(REQUESTS_PARAM))])],
        vec![],
        end,
    ));
    all
}

/// The rows of earlier records, by the inbox: positions below the length less this record's rows.
/// Then the table's pages.
fn entry() -> Vec<AssertWire> {
    let old = vec![
        (1, len(INBOX, 2)),
        (-1, first(INBOX, 1, 2)),
        (1, first(INBOX, 0, 2)),
    ];
    let any = || word(TABLE, 0, 0, WordKindWire::I32);
    let all = || vec![lin(16384, vec![])];
    vec![
        kept(aff(-1, vec![(-1, D(0))], old)),
        holds(all(), vec![], aff(0, vec![], vec![(1, any())])),
        holds(
            all(),
            vec![],
            aff(-1, vec![(1, param(PAGES))], vec![(-1, any())]),
        ),
    ]
}

/// The reads with a hint: the reading unit, its two sources, and the facts each piece carries.
fn hinted(p: (PlanWire, Vec<ContractWire>)) -> Vec<(Option<u64>, [String; 2], [String; 2])> {
    let source = |s: &ValSrcWire| match s {
        ValSrcWire::Entry(x) => format!("entry {x}"),
        ValSrcWire::Out { unit, output } => format!("unit {} output {output}", unit.0),
    };
    let fact = |s: &SrcWire| match s {
        SrcWire::Entry(x) => format!("entry {x}"),
        SrcWire::Post {
            unit,
            event: 0,
            index,
        } => format!("{unit}:{index}"),
        _ => "other".into(),
    };
    let rows = pieces(&p.0, &p.1).into_iter().map(
        |ProofHintWire::Pieces {
             unit,
             guards,
             pieces,
             ..
         }| {
            assert!(guards.len() == 1 && pieces.len() == 2);
            let (old, new) = (&pieces[0], &pieces[1]);
            let facts = |p: &PieceWire| p.facts.iter().map(fact).collect::<Vec<_>>().join(", ");
            (
                unit.map(|u| u.0),
                [source(&old.src), source(&new.src)],
                [facts(old), facts(new)],
            )
        },
    );
    rows.collect()
}

#[test]
fn both_reads_get_the_old_and_the_new_rows() {
    let from = || ["entry 0".to_string(), "unit 2 output 0".to_string()];
    let old = "1:0, 1:1, 0:0, 0:1, entry 1, entry 2".to_string();
    let want = vec![
        (
            Some(3),
            from(),
            [old.clone(), "1:3, 1:4, entry 1, entry 2, 1:2".into()],
        ),
        (
            None,
            from(),
            [old, "1:3, 1:4, entry 1, entry 2, 1:2, 1:5".into()],
        ),
    ];
    assert_eq!(hinted(plan(equal(STAGE, INBOX), upload(), entry())), want);
}

/// The old rows' guard reads the inbox: without half of a copy, nothing says that the reader's
/// block holds the same words.
#[test]
fn half_a_copy_leaves_no_hint() {
    let mut fill = equal(STAGE, INBOX);
    fill.pop();
    assert_eq!(hinted(plan(fill, upload(), entry())), vec![]);
}

/// Another block's equality is not the inbox's.
#[test]
fn a_copy_from_another_block_leaves_no_hint() {
    assert_eq!(hinted(plan(equal(STAGE, SLOTS), upload(), entry())), vec![]);
}

/// Without a slot fact no source is known for this record's rows.
#[test]
fn a_missing_slot_fact_leaves_no_hint() {
    let mut facts = upload();
    facts.remove(4);
    assert_eq!(hinted(plan(equal(STAGE, INBOX), facts, entry())), vec![]);
}

/// Without the bound on the table's pages, the entry fact's cells may lie outside the pool.
#[test]
fn a_missing_page_bound_leaves_no_hint() {
    let mut facts = entry();
    facts.pop();
    assert_eq!(hinted(plan(equal(STAGE, INBOX), upload(), facts)), vec![]);
}

/// Only the exit needs that a request's rows end within the record's.
#[test]
fn a_missing_end_fact_leaves_the_exit_without_a_hint() {
    let mut facts = upload();
    facts.pop();
    let reads: Vec<_> = hinted(plan(equal(STAGE, INBOX), facts, entry()))
        .into_iter()
        .map(|r| r.0)
        .collect();
    assert_eq!(reads, vec![Some(3)]);
}

/// The entry fact stores the rows one element further on: its cells are not the read's.
#[test]
fn an_entry_fact_in_other_cells_leaves_no_hint() {
    let mut facts = entry();
    let AssertWire::Stores { view, .. } = &mut facts[0] else {
        panic!("the kept rows")
    };
    view.cells[0].offset.linear.constant = 2;
    assert_eq!(hinted(plan(equal(STAGE, INBOX), upload(), facts)), vec![]);
}

/// The kept rows' last cell, row 15 of page 3 at most, ends at byte `3 * 128 + 15 * 4 + 4` of the
/// pool. With one byte less it lies past the pool's end.
#[test]
fn a_pool_too_small_for_the_kept_rows_leaves_no_hint() {
    let hints = |bytes| {
        let mut p = plan(equal(STAGE, INBOX), upload(), entry());
        p.0.frame.allocs[POOL as usize].tiles[0].constant = bytes;
        hinted(p).len()
    };
    assert_eq!((hints(448), hints(447)), (2, 0));
}

/// With a pool of 0 pages (`pages == 0`, pool size 0), the upper page bound is `-1`, so a cell's
/// offset with its word appears inside a 0-byte pool unless its offset without the word is checked
/// too.
#[test]
fn a_zero_page_pool_leaves_no_hint() {
    let mut p = plan(equal(STAGE, INBOX), upload(), entry());
    p.0.frame.params[PAGES as usize] = (0, 0);
    p.0.frame.allocs[POOL as usize].tiles[0].constant = 0;
    assert_eq!(hinted(p), vec![]);
}

/// The entry fact's cells start where the read's do and are half as wide: another value.
#[test]
fn an_entry_fact_in_narrower_cells_leaves_no_hint() {
    let mut facts = entry();
    let AssertWire::Stores { view, .. } = &mut facts[0] else {
        panic!("the kept rows")
    };
    view.cells[0].width /= 2;
    assert_eq!(hinted(plan(equal(STAGE, INBOX), upload(), facts)), vec![]);
}

/// A gather: unit 2 stores one row of two elements for each live row, and unit 3 reads row `len[p]`
/// of them, for each request `p`; the block's first words are the picks here, and the name reads
/// them in the inbox. `below` is the guard's bound on a pick.
fn gather(fill: Vec<AssertWire>, below: i64) -> Vec<ProofHintWire> {
    let named = |index| TargetWire {
        index,
        ..name((-2, None), 0)
    };
    let rows = || {
        vec![
            lin(0, vec![(1, param(ROWS_PARAM))]),
            lin(1, vec![]),
            lin(2, vec![]),
        ]
    };
    let stored = view(rows(), vec![], aff(0, vec![(4, D(0)), (2, D(2))], vec![]));
    let picks = vec![
        lin(0, vec![(1, param(REQUESTS_PARAM))]),
        lin(1, vec![]),
        lin(2, vec![]),
    ];
    let guards = vec![
        aff(0, vec![], vec![(1, len(DEVICE, 0))]),
        aff(
            below,
            vec![(1, param(ROWS_PARAM))],
            vec![(-1, len(DEVICE, 0))],
        ),
    ];
    let picked = view(
        picks,
        guards,
        aff(0, vec![(2, D(2))], vec![(4, len(DEVICE, 0))]),
    );
    let units = vec![
        (fill, vec![], vec![]),
        (upload(), vec![], vec![]),
        (
            vec![],
            vec![],
            vec![(stored, named(aff(0, vec![(1, D(0))], vec![])))],
        ),
        (
            vec![],
            vec![(picked, named(aff(0, vec![], vec![(1, len(INBOX, 0))])))],
            vec![],
        ),
    ];
    let (plan, contracts) = plan_of(units, vec![], vec![]);
    pieces(&plan, &contracts)
}

/// The row is the pick: the source's first coordinate is the word's, which comes after the reader's
/// three.
#[test]
fn a_gather_reads_the_picked_row() {
    let hints = gather(equal(STAGE, INBOX), -1);
    let [ProofHintWire::Pieces {
        unit: Some(UnitIxWire(3)),
        guards,
        pieces,
        ..
    }] = &hints[..]
    else {
        panic!("one hint")
    };
    assert!(guards.is_empty(), "one piece");
    assert!(matches!(
        pieces[0].src,
        ValSrcWire::Out {
            unit: UnitIxWire(2),
            output: 0
        }
    ));
    let row = &pieces[0].reindex.sig[0];
    assert_eq!(row.constant, -(1 << 31));
    assert!(matches!(row.terms[..], [(1, D(3))]));
    assert_eq!(
        (pieces.len(), pieces[0].alias.len(), pieces[0].facts.len()),
        (1, 1, 4)
    );
}

/// The guard lets the pick be one row past the stored ones.
#[test]
fn a_pick_past_the_rows_leaves_no_hint() {
    assert!(gather(equal(STAGE, INBOX), 0).is_empty());
}

/// The name reads the inbox, and nothing says its words are the device block's.
#[test]
fn a_gather_named_by_another_block_leaves_no_hint() {
    assert!(gather(vec![], -1).is_empty());
}
