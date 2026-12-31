//! A page that a copy reads, found by its record's numbers (`check_copies`). Plan 0 serves: it
//! reads a value of 4 elements a row from a pool of pages, 16 rows a page. Plan 1 copies page
//! `near` of the pool. Coordinates of its fact: row 0, member 1, element 2. Each test breaks one
//! thing; every wrong copy is refused by one name, that the fact is no whole page of a value that
//! another plan reads.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_analysis::event_tiles::list_events;
use coral_plan_ir::each_part::{CheckExecutor, Sequential};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_units::key_forms::{EdgeCount, KeyParts};
use coral_plan_dataflow::copy_numbers::{copy_numbers, DeploymentStates, NoNumbers};
use coral_plan_dataflow::entry_kinds::check_entry_kinds;
use coral_plan_dataflow::restored_unit_whole::CAUSE_PAGE_PART;
use coral_plan_dataflow::kept_cells_check::{check_kept_cells, CAUSE_CELLS_LEFT, CAUSE_CELLS_PLAN};
use coral_plan_dataflow::page_copies::*;
use coral_plan_dataflow::kept_buffer_parts::{check_kept_buffer_parts, CAUSE_BUFFER_PART_FORM};
use coral_plan_dataflow::kept_cache_writes::{self, CAUSE_CACHE_WRITE};
use coral_plan_dataflow::std_stores::{KeptPages, KeptBufferParts, StdStores};
use coral_plan_dataflow::stores::StoreSpec;
use coral_spec::model::value::WordKindData;

/// `check_cache_writes` with the lists of `d`'s events made for it, as a start makes them.
fn check_cache_writes<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> Result<(), Refusal> {
    let lists = list_events(d, hands, steps)?;
    kept_cache_writes::check_cache_writes(d, &lists, hands, steps)
}

const POOL: u64 = 0;
const TABLE: u64 = 1;
const LENS: u64 = 2;
const STAGED: u64 = 3;

fn lin(c: i64, terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant: c,
        terms: terms.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect(),
        stride_terms: vec![],
    }
}

fn plain(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// Word `at` of batched request 0 in buffer `b`, the next batched request's after it.
fn by_row(b: u64, at: i64) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index: lin(at, &[(1, 2)]),
        kind: WordKindData::I32,
    }
}

/// `lens[row] - 1 - position`.
fn all_rows() -> AffineData {
    AffineData {
        linear: lin(-1, &[(-1, 0)]),
        words: vec![(1, by_row(LENS, 64))],
    }
}

/// The same less the rows that the record adds.
fn old_rows() -> AffineData {
    let words = vec![
        (1, by_row(STAGED, 64)),
        (-1, by_row(STAGED, 129)),
        (1, by_row(STAGED, 128)),
    ];
    AffineData {
        linear: lin(-1, &[(-1, 0)]),
        words,
    }
}

/// The position is row 4 of page 3, one way (`sign` 1) or the other.
fn in_page(sign: i64) -> AffineData {
    plain(lin(0, &[(sign, 0), (-sign * 16, 3), (-sign, 4)]))
}

/// The value in the pool, for the positions that `count` counts.
fn kept(count: AffineData) -> AssertData {
    let page = WordData {
        buffer: BufferIx(TABLE),
        index: lin(0, &[(8, 2), (1, 3)]),
        kind: WordKindData::I32,
    };
    let requests = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(2)))],
        stride_terms: vec![],
    };
    let view = ViewData {
        rank: 5,
        bounds: vec![
            lin(128, &[]),
            lin(4, &[]),
            requests,
            lin(8, &[]),
            lin(16, &[]),
        ],
        guards: vec![count, in_page(1), in_page(-1)],
        cells: vec![CellData {
            buffer: BufferIx(POOL),
            offset: AffineData {
                linear: lin(0, &[(8, 4), (2, 1)]),
                words: vec![(128, page)],
            },
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, &[]),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        group: plain(lin(0, &[(1, 2)])),
        index: plain(lin(0, &[(1, 0)])),
        element: plain(lin(0, &[(1, 1)])),
        pin: None,
    };
    AssertData::Stores { view, target }
}

/// The parameters of a copy: the batched request, the page's first position, and its place in the
/// pool.
const ROW: u64 = 5;
const FIRST: u64 = 6;
const DEVICE_UNIT: u64 = 7;

fn param(k: i64, p: u64) -> (i64, VarData) {
    (k, VarData::Param(ParamIx(p)))
}

/// Page `near` of the value, whole, as a copy's plan says it.
fn device_fact() -> AssertData {
    let mut place = lin(0, &[(8, 0), (2, 2)]);
    place.terms.push(param(128, DEVICE_UNIT));
    let mut index = lin(0, &[]);
    index.terms.extend([param(1, FIRST), (1, VarData::Dim(0))]);
    let view = ViewData {
        rank: 3,
        bounds: vec![lin(16, &[]), lin(1, &[]), lin(4, &[])],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(POOL),
            offset: plain(place),
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, &[]),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        group: plain(LinearData {
            constant: 0,
            terms: vec![param(1, ROW)],
            stride_terms: vec![],
        }),
        index: plain(index),
        element: plain(lin(0, &[(1, 2)])),
        pin: None,
    };
    AssertData::Stores { view, target }
}

fn plan(entry: Vec<AssertData>, exit: Vec<AssertData>) -> PlanData {
    let tiles = || {
        vec![LinearData {
            constant: 4096,
            terms: vec![],
            stride_terms: vec![],
        }]
    };
    PlanData {
        units: vec![],
        streams: 1,
        entry,
        exit,
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(0, 31); 8],
            allocs: (0..4)
                .map(|_| AllocData {
                    device: 0,
                    tiles: tiles(),
                })
                .collect(),
            buffers: (0..4)
                .map(|a| BufferData {
                    alloc: a,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    }
}

/// Plan 0 serves, plan 1 is `copy`.
fn both(copy: PlanData) -> DeploymentData {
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
        contracts: vec![],
        plans: vec![plan(vec![kept(old_rows())], vec![kept(all_rows())]), copy],
    }
}

fn check(copy: PlanData) -> Result<(), Refusal> {
    check_copies(&both(copy), &mut 0)
}

/// The copy with `change` made to its fact.
fn with(change: impl Fn(&mut ViewData, &mut TargetData)) -> Result<(), Refusal> {
    let mut a = device_fact();
    if let AssertData::Stores { view, target } = &mut a {
        change(view, target);
    }
    check(plan(vec![a], vec![]))
}

fn refused(cause: &'static str) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(1),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values: vec![0],
    })
}

#[test]
fn one_whole_page_passes_every_check_of_kept_values() {
    let d = both(plan(vec![device_fact()], vec![]));
    assert_eq!(check_copies(&d, &mut 0), Ok(()));
    // The check of the pool's values takes both plans, and the copy has the value too.
    assert_eq!(check_kept_cells(&d, &Sequential, &mut 0), Ok(()));
    assert!(page_by_params_x(&device_fact()));
    assert!(placed_by_param_x(&device_fact()) && !position_by_param_only_x(&device_fact()));
    // It is of the pages' kind alone, though a parameter says where it lies, as with a buffer part.
    let mut steps = 0;
    assert!(
        KeptPages::check_is_about(&device_fact(), &mut steps)
            && !KeptBufferParts::check_is_about(&device_fact(), &mut steps)
    );
    let mut alone = d;
    alone.plans.remove(0);
    assert_eq!(check_entry_kinds::<StdStores>(&alone, &mut 0), Ok(()));
}

#[test]
fn a_part_of_a_page_is_refused() {
    let no = refused(CAUSE_COPY_PAGE);
    // Rows left out, elements left out, one row more than the page has.
    assert_eq!(with(|v, _| v.bounds[0] = lin(15, &[])), no);
    assert_eq!(with(|v, _| v.bounds[2] = lin(3, &[])), no);
    assert_eq!(with(|v, _| v.bounds[0] = lin(17, &[])), no);
    // A guard that leaves rows out in silence.
    assert_eq!(with(|v, _| v.guards.push(plain(lin(-3, &[(1, 0)])))), no);
}

#[test]
fn another_place_is_refused() {
    let no = refused(CAUSE_COPY_PAGE);
    // Half a page a number, a page further on, another width of rows, a word that finds it, another
    // buffer.
    assert_eq!(
        with(|v, _| v.cells[0].offset.linear.terms[2] = param(64, DEVICE_UNIT)),
        no
    );
    assert_eq!(with(|v, _| v.cells[0].offset.linear.constant = 128), no);
    assert_eq!(with(|v, _| v.cells[0].offset.linear.terms[0].0 = 16), no);
    assert_eq!(
        with(|v, _| v.cells[0].offset.words.push((1, by_row(LENS, 0)))),
        no
    );
    assert_eq!(with(|v, _| v.cells[0].buffer = BufferIx(STAGED)), no);
}

#[test]
fn another_name_is_refused() {
    let no = refused(CAUSE_COPY_PAGE);
    // One position further on, every row under one position, and the element of another coordinate.
    assert_eq!(with(|_, t| t.index.linear.constant = 1), no);
    assert_eq!(with(|_, t| t.index.linear.terms.truncate(1)), no);
    assert_eq!(with(|_, t| t.element = plain(lin(0, &[(1, 0)]))), no);
}

#[test]
fn another_value_is_refused() {
    let no = refused(CAUSE_COPY_PAGE);
    // A node that no plan reads there, another code, another lane.
    assert_eq!(with(|_, t| t.node.base = NodeIx(8)), no);
    assert_eq!(with(|v, _| v.codec = 1), no);
    assert_eq!(with(|v, _| v.lane = lin(1, &[])), no);
}

/// **A value that is kept once in several positions is not copied by numbers**: a copy names its
/// rows one by one, and here a row stands for the last of eight.
#[test]
fn a_value_kept_once_in_eight_positions_is_refused() {
    let every = |n: i64| {
        let mut d = both(plan(vec![device_fact()], vec![]));
        let PlanData { entry, exit, .. } = &mut d.plans[0];
        for a in entry.iter_mut().chain(exit) {
            if let AssertData::Stores { view, target } = a {
                view.guards[0].linear = lin(-n, &[(-n, 0)]);
                target.index = plain(lin(n - 1, &[(n, 0)]));
            }
        }
        check_copies(&d, &mut 0)
    };
    assert_eq!(every(1), Ok(()));
    assert_eq!(every(8), refused(CAUSE_COPY_PAGE));
}

#[test]
fn a_plan_with_another_pool_under_the_number_is_refused() {
    let mut copy = plan(vec![device_fact()], vec![]);
    copy.frame.allocs[0].tiles[0].constant = 2048;
    assert_eq!(check(copy), refused(CAUSE_COPY_PAGE));
}

#[test]
fn a_value_that_no_plan_reads_is_refused() {
    let mut d = both(plan(vec![device_fact()], vec![]));
    d.plans[0].entry.clear();
    assert_eq!(check_copies(&d, &mut 0), refused(CAUSE_COPY_PAGE));
}

#[test]
fn a_constant_batched_request_is_a_value_in_a_buffer_part() {
    // Such a fact is no copy's. A parameter names its place, so the buffer parts' kind judges it,
    // and refuses its form.
    let mut a = device_fact();
    if let AssertData::Stores { target, .. } = &mut a {
        target.group = plain(lin(0, &[]));
    }
    let mut steps = 0;
    assert!(!page_by_params_x(&a) && !by_param_x(&a));
    assert!(KeptBufferParts::check_is_about(&a, &mut steps));
    let parts = KeyParts {
        token_count_param: 0,
        picks: 0,
        load: 0,
        chain: 0,
        back: EdgeCount { edge: 0, count: 0 },
        past: EdgeCount { edge: 0, count: 0 },
        feed: 0,
        prev: 0,
        value: 0,
        per_gpu_counts: (0, 0),
    };
    let d = both(plan(vec![a], vec![]));
    assert_eq!(
        check_kept_buffer_parts(&d, &parts, &mut 0),
        refused(CAUSE_BUFFER_PART_FORM)
    );
}

/// The block that a copy back writes: the bytes of a page, at the page that the record's number
/// says.
fn block() -> ViewData {
    let mut place = lin(0, &[(1, 0)]);
    place.terms.push(param(128, DEVICE_UNIT));
    let cell = || CellData {
        buffer: BufferIx(POOL),
        offset: plain(place.clone()),
        width: 1,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(128, &[])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, &[]),
    }
}

/// Plan 0 serves; plan 1 restores a page: each of `writes` in a unit of its own, and it says `exit`
/// at its end.
fn back(writes: Vec<ViewData>, exit: Vec<AssertData>) -> DeploymentData {
    let none = || plain(lin(0, &[]));
    let mut p = plan(vec![], exit);
    let mut contracts = vec![];
    for (at, w) in (0..).zip(writes) {
        let e = EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes: vec![w],
            int_pre: vec![],
            int_post: vec![],
        };
        contracts.push(ContractData {
            events: vec![e],
            items: none(),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        });
        let binding = BindingData {
            body_nodes: vec![],
            item_group: none(),
            item_index: none(),
            inputs: vec![],
            outputs: vec![],
        };
        p.units.push(UnitData {
            contract: ContractIx(at),
            binding,
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        });
    }
    DeploymentData {
        contracts,
        ..both(p)
    }
}

/// What the two checks of a page's writes and of its facts say, by their causes.
fn says(d: &DeploymentData) -> [Option<&'static str>; 2] {
    let of = |r: Result<(), Refusal>| match r {
        Ok(()) => None,
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            ..
        }) => Some(cause),
        Err(_) => Some("another refusal"),
    };
    [
        of(check_cache_writes(
            d,
            &coral_plan_ir::each_part::Sequential,
            &mut 0,
        )),
        of(check_kept_cells(d, &Sequential, &mut 0)),
    ]
}

/// The page's fact at the end of a plan back, with `change`.
fn left(change: impl Fn(&mut ViewData, &mut TargetData)) -> AssertData {
    let mut a = device_fact();
    if let AssertData::Stores { view, target } = &mut a {
        change(view, target);
    }
    a
}

/// A block of the page with `change` in where it writes.
fn moved(change: impl Fn(&mut LinearData)) -> ViewData {
    let mut w = block();
    change(&mut w.write_units[0].offset.linear);
    w
}

#[test]
fn a_restored_page_is_taken() {
    assert_eq!(
        says(&back(vec![block()], vec![device_fact()])),
        [None, None]
    );
    // Beside it a copy into another buffer.
    let mut other = block();
    other.write_units[0].buffer = BufferIx(STAGED);
    assert_eq!(
        says(&back(vec![other, block()], vec![device_fact()])),
        [None, None]
    );
}

/// **A plan back that writes elsewhere than its fact says is refused at its write.**
#[test]
fn a_page_restored_into_another_place_is_refused() {
    let no = Some(CAUSE_CACHE_WRITE);
    let write = |w: ViewData| says(&back(vec![w], vec![device_fact()]))[0];
    // A page further than the fact, the page of another number, always the first, a table's word.
    assert_eq!(write(moved(|l| l.constant = 128)), no);
    assert_eq!(write(moved(|l| l.terms[1] = param(128, FIRST))), no);
    assert_eq!(write(moved(|l| l.terms.truncate(1))), no);
    assert_eq!(write(moved(|l| l.terms[1].0 = 64)), no);
    // One byte more than a page. (Less than one is `verify_plan`'s to refuse, by the fact that says
    // the page whole: `tiny/moves.rs` of coral-test-plans.)
    let mut long = block();
    long.bounds[0].constant = 129;
    assert_eq!(write(long), no);
    // The page, and after it the next one.
    assert_eq!(
        says(&back(
            vec![block(), moved(|l| l.constant = 128)],
            vec![device_fact()]
        ))[0],
        no
    );
}

/// **A write that no fact speaks of, and a fact that says another thing than the page.**
#[test]
fn a_restored_page_that_is_not_said_is_refused() {
    // The plan says nothing: its write stands at no slot, and nobody knows what lies there.
    assert_eq!(
        says(&back(vec![block()], vec![])),
        [Some(CAUSE_CACHE_WRITE), Some(CAUSE_CELLS_PLAN)]
    );
    type Change = fn(&mut ViewData, &mut TargetData);
    let changes: [(&str, Change); 7] = [
        ("half of the rows", |v, _| v.bounds[0] = lin(8, &[])),
        ("half of a row", |v, _| v.bounds[2] = lin(2, &[])),
        ("one element on", |_, t| t.element.linear.constant = 1),
        ("one step on", |_, t| t.index.linear.constant = 1),
        ("another format", |v, _| v.codec = 1),
        ("a row on", |v, _| v.cells[0].offset.linear.constant = 8),
        ("a guard", |v, _| v.guards.push(plain(lin(-3, &[(1, 0)])))),
    ];
    for (what, change) in changes {
        assert_eq!(
            says(&back(vec![block()], vec![left(change)]))[1],
            Some(CAUSE_CELLS_LEFT),
            "{what}"
        );
    }
    // The fact is about another value than the one that the plan that serves reads.
    assert_eq!(
        says(&back(
            vec![block()],
            vec![left(|_, t| t.node.base = NodeIx(8))]
        ))[1],
        Some(CAUSE_CELLS_PLAN)
    );
    // Two pages of one record: a plan restores one page of a value.
    let second = left(|v, _| v.cells[0].offset.linear.terms[2] = param(128, FIRST));
    assert_eq!(
        says(&back(vec![block()], vec![device_fact(), second])),
        [Some(CAUSE_CACHE_WRITE), Some(CAUSE_CELLS_LEFT)]
    );
}

/// A plan that says a page by a number and writes nothing: what it says is the business of the
/// sources, and it writes no other row.
#[test]
fn a_fact_without_a_write_stores_nothing() {
    assert_eq!(says(&back(vec![], vec![device_fact()])), [None, None]);
}

/// [`back`] of a store of two layers: the second one's value lies in the buffer of the lengths'
/// staging, found by the same block table. `change` makes the second layer's fact at the plan's
/// end.
fn two_layers(
    writes: Vec<ViewData>,
    change: impl Fn(&mut ViewData, &mut TargetData),
) -> DeploymentData {
    let layer = |mut a: AssertData| {
        if let AssertData::Stores { view, target } = &mut a {
            view.cells[0].buffer = BufferIx(OTHER);
            target.node.base = NodeIx(9);
        }
        a
    };
    let second = layer(left(change));
    let mut d = back(writes, vec![device_fact(), second]);
    for p in &mut d.plans {
        p.frame.allocs.push(AllocData {
            device: 0,
            tiles: vec![lin(4096, &[])],
        });
        p.frame.buffers.push(BufferData {
            alloc: 4,
            first: 0,
            count: 1,
        });
    }
    d.plans[0].entry.push(layer(kept(old_rows())));
    d.plans[0].exit.push(layer(kept(all_rows())));
    d
}

/// The second layer's pool.
const OTHER: u64 = 4;

/// The block of the second layer's page.
fn other_block() -> ViewData {
    let mut w = block();
    w.cells[0].buffer = BufferIx(OTHER);
    w.write_units[0].buffer = BufferIx(OTHER);
    w
}

/// **A page is restored for every layer of its store, or for none**: with a layer left out, each
/// value passes by itself, and a step would read an old page there.
#[test]
fn a_page_restored_for_some_layers_is_refused() {
    let both = || vec![block(), other_block()];
    assert_eq!(says(&two_layers(both(), |_, _| {})), [None, None]);
    // The second layer left out, its copy and its fact.
    let mut d = two_layers(vec![block()], |_, _| {});
    d.plans[1].exit.truncate(1);
    assert_eq!(says(&d), [None, Some(CAUSE_PAGE_PART)]);
    // The same page under another first position, and of another request.
    let d = two_layers(both(), |_, t| {
        t.index.linear.terms[0] = param(1, DEVICE_UNIT)
    });
    assert_eq!(says(&d), [None, Some(CAUSE_PAGE_PART)]);
    let d = two_layers(both(), |_, t| t.group.linear.terms[0] = param(1, FIRST));
    assert_eq!(says(&d), [None, Some(CAUSE_PAGE_PART)]);
    // Its page at another place, where the plan writes it too.
    let mut there = other_block();
    there.cells[0].offset.linear.terms[1] = param(128, ELSEWHERE);
    there.write_units[0].offset.linear.terms[1] = param(128, ELSEWHERE);
    let d = two_layers(vec![block(), there], |v, _| {
        v.cells[0].offset.linear.terms[2] = param(128, ELSEWHERE)
    });
    assert_eq!(says(&d), [None, Some(CAUSE_PAGE_PART)]);
}

/// A second number for a place.
const ELSEWHERE: u64 = 4;

/// `a` for a value of a store of its own, whose pages have 8 rows.
fn of_short_pages(mut a: AssertData) -> AssertData {
    if let AssertData::Stores { view, target } = &mut a {
        view.cells[0].buffer = BufferIx(OTHER);
        target.node.base = NodeIx(9);
        match &mut view.bounds[..] {
            [rows, _, _] => {
                rows.constant = 8;
                view.cells[0].offset.linear.terms[2].0 = 64;
            }
            bounds => {
                bounds[4].constant = 8;
                view.guards[1].linear.terms[1].0 = -8;
                view.guards[2].linear.terms[1].0 = 8;
                view.cells[0].offset.words[0].0 = 64;
            }
        }
    }
    a
}

/// The numbers of a plan with these facts at its start, `[near, row, first]` a page, and the rows
/// of a page.
fn numbers(entry: Vec<AssertData>) -> Result<(Vec<[u64; 3]>, i64), NoNumbers> {
    let mut d = both(plan(entry, vec![]));
    for p in &mut d.plans {
        p.frame.allocs.push(AllocData {
            device: 0,
            tiles: vec![lin(4096, &[])],
        });
        p.frame.buffers.push(BufferData {
            alloc: 4,
            first: 0,
            count: 1,
        });
    }
    d.plans[0].entry.push(of_short_pages(kept(old_rows())));
    let n = copy_numbers(&d, 1, &DeploymentStates::read(&d, &mut 0), &mut 0)?;
    Ok((
        n.pages
            .iter()
            .map(|k| [k.device_unit, k.row, k.first])
            .collect(),
        n.rows,
    ))
}

/// **What a plan that copies out writes is read off its facts, or refused by its reason**: nothing
/// that it reads by a number, a fact of no value, a number that says two things or that no record
/// has, and pages of two lengths.
#[test]
fn a_plan_out_without_its_numbers_is_refused() {
    assert_eq!(
        numbers(vec![device_fact()]),
        Ok((vec![[DEVICE_UNIT, ROW, FIRST]], 16))
    );
    assert_eq!(
        numbers(vec![of_short_pages(device_fact())]),
        Ok((vec![[DEVICE_UNIT, ROW, FIRST]], 8))
    );
    assert_eq!(numbers(vec![]), Err(NoNumbers::Nothing));
    assert_eq!(
        numbers(vec![left(|_, t| t.node.base = NodeIx(3))]),
        Err(NoNumbers::Fact { fact: 0 })
    );
    let twice = left(|_, t| t.index.linear.terms[0] = param(1, DEVICE_UNIT));
    assert_eq!(
        numbers(vec![twice]),
        Err(NoNumbers::Param { param: DEVICE_UNIT })
    );
    let none = left(|v, _| v.cells[0].offset.linear.terms[2] = param(128, 8));
    assert_eq!(numbers(vec![none]), Err(NoNumbers::Param { param: 8 }));
    assert_eq!(
        numbers(vec![device_fact(), of_short_pages(device_fact())]),
        Err(NoNumbers::Rows { fact: 1 })
    );
}

/// On two GPUs each has a block table for the one store. The parameter that counts the pages says
/// that it is one.
#[test]
fn a_page_restored_on_one_of_two_gpus_is_refused() {
    let on_two = |counted: bool| {
        let mut d = two_layers(vec![block()], |_, _| {});
        d.plans[1].exit.truncate(1);
        for p in &mut d.plans {
            // The second GPU's table: a buffer of its own.
            p.frame.allocs.push(AllocData {
                device: 0,
                tiles: vec![lin(4096, &[])],
            });
            p.frame.buffers.push(BufferData {
                alloc: 5,
                first: 0,
                count: 1,
            });
            if counted {
                p.frame.params[0] = (32, 32);
                for a in [0, 4] {
                    p.frame.allocs[a].tiles = vec![LinearData {
                        constant: 0,
                        terms: vec![param(128, 0)],
                        stride_terms: vec![],
                    }];
                }
            }
        }
        let p = &mut d.plans[0];
        for a in p.entry.last_mut().into_iter().chain(p.exit.last_mut()) {
            if let AssertData::Stores { view, .. } = a {
                view.cells[0].offset.words[0].1.buffer = BufferIx(5);
            }
        }
        says(&d)
    };
    assert_eq!(on_two(true), [None, Some(CAUSE_PAGE_PART)]);
    // Two stores: a page of the one is restored alone.
    assert_eq!(on_two(false), [None, None]);
}

/// A fact with no parameter in its place is about a value in the host's memory, where a piece is a
/// buffer of its own; no page of the pool's.
#[test]
fn a_place_without_a_number_is_in_the_host_cache() {
    let host_fact = left(|v, _| v.cells[0].offset.linear.terms.truncate(2));
    assert!(position_by_param_only_x(&host_fact) && !page_by_params_x(&host_fact));
    assert!(!position_by_param_only_x(&kept(old_rows())));
    let mut steps = 0;
    assert!(!KeptPages::check_is_about(&host_fact, &mut steps));
}
