//! A small page pool (`check_cache_writes`): two layers in one allocation, keys and values of the
//! first and keys of the second, two rows a page, three pages. One event writes the first layer's
//! values at the slots of four tokens. It passes against all three caches; each way to write a row
//! that no slot names is refused by name. A second pool keeps two values of different width in a
//! page: each write and each cache is judged by its own row, here and against another layer's write
//! (`check_event_misses`). Last, a write misses the rows that a request held before it
//! (`check_event_spares_given`), also where the request has given old pages back.
#![allow(
    clippy::expect_used,
    reason = "a helper of the tests stops where a test could not go on"
)]
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
#![allow(clippy::ptr_arg, reason = "CarriedFactsData borrows the Vec")]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::each_part::{CheckExecutor, Sequential, Threaded};
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_analysis::event_tiles::{list_events, EventTiles};
use coral_plan_analysis::read_places::reads_of_value;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_dataflow::cache_writers::*;
use coral_plan_dataflow::kept_cache_writes::*;
use coral_plan_dataflow::values_disjoint::check_event_misses;
use coral_plan_dataflow::values_given::{check_event_spares_given, CarriedFactsData, ReadGiven};
use coral_spec::model::value::WordKindData;
use std::collections::{BTreeMap, BTreeSet};
use vstd::prelude::Ghost;

/// `check_cache_writes` with the lists of `d`'s events made for it, as a start makes them.
fn check_cache_writes<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> Result<(), Refusal> {
    let lists = list_events(d, hands, steps)?;
    coral_plan_dataflow::kept_cache_writes::check_cache_writes(d, &lists, hands, steps)
}

/// The lists of the first plan's events.
fn events_of(d: &DeploymentData) -> EventTiles {
    EventTiles::of_plan(&d.plans[0], &d.contracts, &mut 0).expect("the lists of the events")
}

/// The first layer's buffer (the whole pool), the second's (from byte 32 on), the slot table, the
/// block table, the lengths, the starts, and a buffer that keeps nothing.
const FIRST: u64 = 0;
const SECOND: u64 = 1;
const SLOTS: u64 = 2;
const BLOCK: u64 = 3;
const LENGTHS: u64 = 4;
const STARTS: u64 = 5;
const OTHER: u64 = 6;

/// Rows a page, bytes a row (two elements of four bytes), bytes a page.
const ROWS: i64 = 2;
const ROW: i64 = 8;
const PAGE: i64 = 64;
/// Where the first layer's values start in a page.
const VALUES: i64 = 16;

/// A row of a cache or a write: its bytes and its elements of four bytes.
type Row = (i64, i64);
const NARROW: Row = (ROW, 2);
const WIDE: Row = (12, 3);
/// Where the narrow rows start after the page's wide ones.
const BEHIND: i64 = ROWS * WIDE.0;

fn lin(c: i64, terms: &[(i64, u64)]) -> LinearData {
    let terms = terms.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect();
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

fn word(b: u64, index: LinearData, kind: WordKindData) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index,
        kind,
    }
}

fn slot() -> WordData {
    word(SLOTS, lin(0, &[(1, 0)]), WordKindData::I64)
}

fn view(
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    cells: Vec<CellData>,
    writes: bool,
) -> ViewData {
    let write_units = if writes { cells.clone() } else { vec![] };
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells,
        write_units,
        codec: 0,
        lane: lin(0, &[]),
    }
}

/// The rows below each request's length, position by position, in the cache at `base` of buffer
/// `b`.
fn kept(b: u64, base: i64) -> AssertData {
    kept_rows(b, base, NARROW)
}

fn kept_rows(b: u64, base: i64, row: Row) -> AssertData {
    let page = word(BLOCK, lin(0, &[(3, 2), (1, 3)]), WordKindData::I32);
    let offset = aff(lin(base, &[(row.0, 4), (4, 1)]), vec![(PAGE, page)]);
    let bounds = [6, row.1, 1, 3, ROWS]
        .iter()
        .map(|n| lin(*n, &[]))
        .collect();
    AssertData::Stores {
        view: view(
            bounds,
            vec![],
            vec![CellData {
                buffer: BufferIx(b),
                offset,
                width: 4,
            }],
            false,
        ),
        target: target(),
    }
}

fn target() -> TargetData {
    let none = || aff(lin(0, &[]), vec![]);
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    TargetData {
        node,
        group: none(),
        index: none(),
        element: none(),
        pin: None,
    }
}

/// The write of four tokens' rows, each at its slot.
fn write() -> ViewData {
    write_rows(FIRST, VALUES, NARROW)
}

fn write_rows(b: u64, base: i64, row: Row) -> ViewData {
    let offset = aff(lin(base, &[(PAGE, 3), (row.0, 4), (4, 2)]), vec![]);
    let guards = vec![
        aff(lin(0, &[]), vec![(1, slot())]),
        aff(lin(0, &[(ROWS, 3), (1, 4)]), vec![(-1, slot())]),
        aff(lin(0, &[(-ROWS, 3), (-1, 4)]), vec![(1, slot())]),
    ];
    let bounds = [4, 1, row.1, 3, ROWS]
        .iter()
        .map(|n| lin(*n, &[]))
        .collect();
    view(
        bounds,
        guards,
        vec![CellData {
            buffer: BufferIx(b),
            offset,
            width: 4,
        }],
        true,
    )
}

/// The write of a value kept once in `k` places, `rows` rows a page: a token stores it where its
/// slot is the last place of a block (`z` is the slot's quotient by `k`, plus one).
fn write_packed(b: u64, base: i64, row: Row, k: i64, rows: i64) -> ViewData {
    let offset = aff(lin(base, &[(PAGE, 4), (row.0, 5), (4, 2)]), vec![]);
    let guards = vec![
        aff(lin(0, &[]), vec![(1, slot())]),
        aff(lin(1, &[(-k, 3)]), vec![(1, slot())]),
        aff(lin(k, &[(-k, 3)]), vec![(1, slot())]),
        aff(lin(-1, &[(k, 3)]), vec![(-1, slot())]),
        aff(lin(1, &[(rows, 4), (1, 5), (-1, 3)]), vec![]),
        aff(lin(-1, &[(1, 3), (-rows, 4), (-1, 5)]), vec![]),
    ];
    let bounds = [4, 1, row.1, 3 * rows + 1, 3, rows]
        .iter()
        .map(|n| lin(*n, &[]))
        .collect();
    view(
        bounds,
        guards,
        vec![CellData {
            buffer: BufferIx(b),
            offset,
            width: 4,
        }],
        true,
    )
}

/// No row the step writes is a row a request held: the fact that names the slot table.
fn apart() -> AssertData {
    let at = |b, more| word(b, lin(more, &[(1, 0)]), WordKindData::I32);
    let page = word(BLOCK, lin(0, &[(3, 0), (1, 1)]), WordKindData::I32);
    let old = aff(
        lin(-1, &[(-ROWS, 1), (-1, 2)]),
        vec![(1, at(LENGTHS, 0)), (-1, at(STARTS, 1)), (1, at(STARTS, 0))],
    );
    let live = || aff(lin(0, &[]), vec![(1, slot())]);
    AssertData::Apart {
        left: FamilyData {
            rank: 1,
            bounds: vec![lin(4, &[])],
            guards: vec![live()],
            value: live(),
        },
        right: FamilyData {
            rank: 3,
            bounds: vec![lin(1, &[]), lin(3, &[]), lin(ROWS, &[])],
            guards: vec![old],
            value: aff(lin(0, &[(1, 2)]), vec![(ROWS, page)]),
        },
    }
}

fn event(writes: Vec<ViewData>, int_pre: Vec<AssertData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes,
        int_pre,
        int_post: vec![],
    }
}

/// One plan: a unit that writes elsewhere, then the cache write `e`, over a pool with three kept
/// caches.
fn deployment(e: EventData) -> DeploymentData {
    let none = || aff(lin(0, &[]), vec![]);
    let elsewhere = CellData {
        buffer: BufferIx(OTHER),
        offset: aff(lin(0, &[(1, 0)]), vec![]),
        width: 1,
    };
    let contract = |e| ContractData {
        events: vec![e],
        items: aff(lin(1, &[]), vec![]),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let unit = |k| UnitData {
        contract: ContractIx(k),
        binding: BindingData {
            body_nodes: vec![],
            item_group: none(),
            item_index: none(),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let tables = (0..5).map(|t| BufferData {
        alloc: 1,
        first: t,
        count: 1,
    });
    let mut buffers = vec![
        BufferData {
            alloc: 0,
            first: 0,
            count: 2,
        },
        BufferData {
            alloc: 0,
            first: 1,
            count: 1,
        },
    ];
    buffers.extend(tables);
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![DeviceData {
            node: 0,
            kind: DeviceKindData::Device {
                backend: "cpu".into(),
            },
            ordinal: 0,
        }],
        reference_graph: GraphData {
            nodes: vec![NodeData {
                op: 0,
                inputs: vec![],
            }],
            kinds: vec![OpKindData::Weight],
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
        contracts: vec![
            contract(event(
                vec![view(vec![lin(16, &[])], vec![], vec![elsewhere], true)],
                vec![],
            )),
            contract(e),
        ],
        plans: vec![PlanData {
            units: vec![unit(0), unit(1)],
            streams: 1,
            entry: vec![kept(FIRST, 0), kept(FIRST, VALUES), kept(SECOND, 0)],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![
                    AllocData {
                        device: 0,
                        tiles: vec![lin(32, &[]), lin(160, &[])],
                    },
                    AllocData {
                        device: 0,
                        tiles: (0..5).map(|_| lin(64, &[])).collect(),
                    },
                ],
                buffers,
            },
            captured: None,
            hints: vec![],
        }],
    }
}

fn honest() -> DeploymentData {
    deployment(event(vec![write()], vec![apart()]))
}

fn refused(
    cause: &'static str,
    unit: Option<u64>,
    b: u64,
    values: Vec<i64>,
) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: unit.map(UnitIx),
        contract: None,
        buffer: Some(BufferIx(b)),
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

/// The write after `change`, refused at its unit against the cache of buffer `b`.
fn write_refused(b: u64, change: impl Fn(&mut EventData)) {
    let mut e = event(vec![write()], vec![apart()]);
    change(&mut e);
    assert_eq!(
        check_cache_writes(&deployment(e), &Sequential, &mut 0),
        refused(CAUSE_CACHE_WRITE, Some(1), b, vec![0])
    );
}

/// Against its own rows, the keys beside them, and the other layer of the same pages.
#[test]
fn a_write_at_its_slots_passes_for_every_cache() {
    assert_eq!(check_cache_writes(&honest(), &Sequential, &mut 0), Ok(()));
}

#[test]
fn a_write_at_other_slots_than_its_fact_names_is_refused() {
    write_refused(FIRST, |e| {
        for g in &mut e.writes[0].guards {
            g.words[0].1.index.constant += 1;
        }
    });
}

#[test]
fn a_write_without_the_apart_fact_is_refused() {
    write_refused(FIRST, |e| e.int_pre.clear());
}

/// Rows past the page's own would lie in the next cache of the page.
#[test]
fn a_write_past_the_rows_of_its_page_is_refused() {
    write_refused(FIRST, |e| e.writes[0].bounds[4].constant += 1);
}

#[test]
fn a_write_that_spills_into_the_next_row_is_refused() {
    write_refused(FIRST, |e| e.writes[0].bounds[2].constant += 1);
}

/// Its first row would be the values' second one, and its last would lie in the other layer.
#[test]
fn a_write_that_starts_a_row_late_is_refused() {
    write_refused(FIRST, |e| {
        e.writes[0].write_units[0].offset.linear.constant += ROW
    });
}

/// The first layer's buffer also covers the second layer's rows, from byte 32 of a page on. A write
/// there passes when it is in the second layer's window, and is refused for that layer's cache one
/// row further.
#[test]
fn a_write_through_the_other_layers_buffer_is_judged_by_its_place() {
    let mut e = event(vec![write()], vec![apart()]);
    e.writes[0].write_units[0].offset.linear.constant = 32;
    assert_eq!(
        check_cache_writes(&deployment(e), &Sequential, &mut 0),
        Ok(())
    );
    write_refused(SECOND, |e| {
        e.writes[0].write_units[0].offset.linear.constant = 40
    });
}

#[test]
fn a_write_without_the_guard_of_padded_tokens_is_refused() {
    write_refused(FIRST, |e| {
        e.writes[0].guards.remove(0);
    });
}

/// Another event that writes into the pool, whatever it writes there.
#[test]
fn another_writer_of_the_pool_is_refused() {
    let mut d = honest();
    d.contracts[0].events[0].writes[0].write_units[0].buffer = BufferIx(SECOND);
    assert_eq!(
        check_cache_writes(&d, &Sequential, &mut 0),
        refused(CAUSE_CACHE_WRITE, Some(0), FIRST, vec![0])
    );
}

/// Eight plans on threads, the second and the seventh with a write that lacks its fact in their
/// last unit. One of the two has many more units, so its thread ends last. The refusal is that of
/// the second plan all the same, as it is when the plans are asked one behind the other.
#[test]
fn the_first_wrong_plan_is_named_however_the_threads_end() {
    for longer in [1, 6] {
        let mut d = honest();
        let writes = d.plans[0].units.last().expect("a unit that writes").clone();
        let right = writes.contract.0 as usize;
        let mut wrong = d.contracts[right].clone();
        wrong.events[0].int_pre.clear();
        d.contracts.push(wrong);
        let wrong = ContractIx(d.contracts.len() as u64 - 1);
        let plan = d.plans[0].clone();
        d.plans = (0..8)
            .map(|q| {
                let mut p = plan.clone();
                let more = if q == longer { 400 } else { 0 };
                p.units.extend((0..more).map(|_| writes.clone()));
                if q == 1 || q == 6 {
                    p.units.push(writes.clone());
                    p.units.last_mut().expect("the one pushed").contract = wrong;
                }
                p
            })
            .collect();
        let d: &'static DeploymentData = Box::leak(Box::new(d));
        let one_by_one = check_cache_writes(d, &Sequential, &mut 0);
        let Err(Refusal::Failed {
            rule, cause, site, ..
        }) = &one_by_one
        else {
            panic!("two plans are wrong")
        };
        assert_eq!(
            (*rule, *cause, site.plan),
            (Rule::ReachingDefs, CAUSE_CACHE_WRITE, Some(1))
        );
        for most in [2, 6, 16] {
            for _ in 0..8 {
                assert_eq!(
                    check_cache_writes(d, &Threaded { most }, &mut 0),
                    one_by_one
                );
            }
        }
    }
}

#[test]
fn a_kept_fact_of_another_form_is_refused() {
    let mut d = honest();
    let AssertData::Stores { view, .. } = &mut d.plans[0].entry[1] else {
        panic!("a stored fact")
    };
    view.cells[0].offset.linear.terms.swap(0, 1);
    assert_eq!(
        check_cache_writes(&d, &Sequential, &mut 0),
        refused(CAUSE_CACHE_FORM, None, 0, vec![0, 1])
    );
}

#[test]
fn a_plan_without_the_pools_buffer_is_refused() {
    let mut d = honest();
    d.plans[0].frame.buffers[SECOND as usize].alloc = 2;
    assert_eq!(
        check_cache_writes(&d, &Sequential, &mut 0),
        refused(CAUSE_CACHE_TILES, None, SECOND, vec![])
    );
}

/// Each cache once: the first layer's keys and values and the second's keys, with their numbers.
#[test]
fn the_kept_caches_are_listed_once() {
    let mut d = honest();
    d.plans[0].entry.push(kept(FIRST, VALUES));
    let Ok(cs) = caches_of(&d, &mut 0) else {
        panic!("the facts have the paged form")
    };
    let found: Vec<_> = cs
        .iter()
        .map(|c| {
            (
                c.layout.pool.0,
                c.layout.first_row_offset,
                c.layout.page_bytes,
                c.layout.row_bytes,
                c.layout.elements_per_row,
                c.layout.cell_width_bytes,
                c.rows_per_page,
            )
        })
        .collect();
    let cache = |b, br| (b, br, PAGE, ROW, 2, 4, ROWS);
    assert_eq!(
        found,
        [cache(FIRST, 0), cache(FIRST, VALUES), cache(SECOND, 0)]
    );
}

/// The one event of unit `unit`, for each of the three caches.
fn all_of(unit: usize) -> impl Iterator<Item = CacheWriter> {
    (0..3).map(move |cache| CacheWriter {
        unit,
        event: 0,
        cache,
    })
}

#[test]
fn an_events_caches_are_listed_and_no_others() {
    let mut d = honest();
    let cs =
        caches_of(&d, &mut 0).unwrap_or_else(|e| panic!("the facts have the paged form: {e:?}"));
    // The first unit writes elsewhere. The second writes the first layer's values: the keys beside
    // them and the other layer, whose buffer lies in the same tiles, are listed too.
    assert_eq!(
        cache_writers(&d, 0, &cs, &events_of(&d), &mut 0),
        Ok(all_of(1).collect())
    );
    // Through the second layer's buffer the first unit touches the second tile, which both buffers
    // have.
    d.contracts[0].events[0].writes[0].write_units[0].buffer = BufferIx(SECOND);
    assert_eq!(
        cache_writers(&d, 0, &cs, &events_of(&d), &mut 0),
        Ok(all_of(0).chain(all_of(1)).collect())
    );
}

#[test]
fn a_plan_without_a_caches_buffer_has_no_list() {
    let mut d = honest();
    let cs =
        caches_of(&d, &mut 0).unwrap_or_else(|e| panic!("the facts have the paged form: {e:?}"));
    d.plans[0].frame.buffers.truncate(1);
    assert_eq!(
        cache_writers(&d, 0, &cs, &events_of(&d), &mut 0),
        refused_list(CAUSE_CACHE_TILES, SECOND)
    );
}

fn refused_list(cause: &'static str, b: u64) -> Result<Vec<CacheWriter>, Refusal> {
    let site = Site {
        plan: Some(0),
        unit: None,
        contract: None,
        buffer: Some(BufferIx(b)),
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values: vec![],
    })
}

#[test]
fn a_fact_finds_its_one_cache() {
    let d = honest();
    let mut cs =
        caches_of(&d, &mut 0).unwrap_or_else(|e| panic!("the facts have the paged form: {e:?}"));
    let entry = &d.plans[0].entry;
    assert_eq!(
        [0, 1, 2].map(|x| cache_at(&entry[x], &cs)),
        [Some(0), Some(1), Some(2)]
    );
    // A cache that no fact of the list has; and one that the list has twice.
    assert_eq!(cache_at(&kept(SECOND, VALUES), &cs), None);
    cs.extend(
        caches_of(&d, &mut 0).unwrap_or_else(|e| panic!("the facts have the paged form: {e:?}")),
    );
    assert_eq!(cache_at(&entry[0], &cs), None);
}

/// A pool whose pages keep wide rows, then narrow ones, and one event that writes `row`s from byte
/// `base` of a page on. A page after the pool's last is spare, so that a write one page further
/// still lies in the pool.
fn two_widths(base: i64, row: Row) -> Result<(), Refusal> {
    let mut d = deployment(event(vec![write_rows(FIRST, base, row)], vec![apart()]));
    d.plans[0].entry = vec![kept_rows(FIRST, 0, WIDE), kept_rows(FIRST, BEHIND, NARROW)];
    d.plans[0].frame.allocs[0].tiles[1].constant += PAGE;
    check_cache_writes(&d, &Sequential, &mut 0)
}

#[test]
fn a_page_keeps_two_values_of_different_width() {
    assert_eq!(two_widths(0, WIDE), Ok(()));
    assert_eq!(two_widths(BEHIND, NARROW), Ok(()));
}

/// Each write is refused for its place or its row alone: the test above writes the same rows where
/// they belong.
#[test]
fn a_write_of_another_width_over_kept_rows_is_refused() {
    let no = || refused(CAUSE_CACHE_WRITE, Some(1), FIRST, vec![0]);
    // The narrow rows one row early, over the last wide one; and at the wide rows' place.
    assert_eq!(two_widths(BEHIND - ROW, NARROW), no());
    assert_eq!(two_widths(0, NARROW), no());
    // The wide rows' place and row bytes, with fewer elements.
    assert_eq!(two_widths(0, (WIDE.0, 2)), no());
    // The narrow rows one page further than the slots say.
    assert_eq!(two_widths(BEHIND + PAGE, NARROW), no());
    // More elements than the write's own row holds.
    assert_eq!(two_widths(BEHIND, (ROW, 3)), no());
}

/// A page whose rows hold 12 bytes of a wide value and then 8 of a narrow one, `stride` bytes a
/// row. The event writes `row` from byte `base` on.
fn side_by_side(stride: i64, base: i64, row: Row) -> Result<(), Refusal> {
    let mut d = deployment(event(vec![write_rows(FIRST, base, row)], vec![apart()]));
    d.plans[0].entry = vec![
        kept_rows(FIRST, 0, (stride, 3)),
        kept_rows(FIRST, 12, (stride, 2)),
    ];
    d.plans[0].frame.allocs[0].tiles[1].constant += PAGE;
    check_cache_writes(&d, &Sequential, &mut 0)
}

#[test]
fn a_row_keeps_two_values_side_by_side() {
    assert_eq!(side_by_side(20, 0, (20, 3)), Ok(()));
    assert_eq!(side_by_side(20, 12, (20, 2)), Ok(()));
    // The last narrow row ends at byte 48 of the page's 64. Its stride would end at byte 68: it
    // holds nothing there.
    assert_eq!(side_by_side(28, 12, (28, 2)), Ok(()));
}

#[test]
fn a_write_that_reaches_beside_its_value_is_refused() {
    let no = || refused(CAUSE_CACHE_WRITE, Some(1), FIRST, vec![0]);
    // Four elements in place of three: the last lies in the narrow value of the same row.
    assert_eq!(side_by_side(20, 0, (20, 4)), no());
    // Three in place of two: the last lies in the wide value of the next row.
    assert_eq!(side_by_side(20, 12, (20, 3)), no());
    // The narrow value's place with another stride: its second row lies over the wide value.
    assert_eq!(side_by_side(20, 12, (12, 2)), no());
}

/// Whether the write of `row`s from byte `base` of the first layer's pages on misses the `out` rows
/// that the second layer wrote from byte 32 on; and the same with the two layers' parts exchanged.
fn misses_other_layer(base: i64, row: Row, out: Row) -> (bool, bool) {
    let frame = deployment(event(vec![], vec![])).plans.remove(0).frame;
    let (first, second) = (write_rows(FIRST, base, row), write_rows(SECOND, 0, out));
    let misses = |w: &ViewData, v: &ViewData| {
        check_event_misses(
            &frame,
            &event(vec![w.clone()], vec![]),
            v,
            &target(),
            &mut 0,
        )
    };
    (misses(&first, &second), misses(&second, &first))
}

/// Two narrow rows from byte 16 on end where the other layer starts; two wide ones end a narrow row
/// later.
#[test]
fn another_layers_rows_are_missed_by_each_sides_own_width() {
    assert_eq!(misses_other_layer(16, NARROW, WIDE), (true, true));
    assert_eq!(misses_other_layer(8, WIDE, NARROW), (true, true));
    assert_eq!(misses_other_layer(16, WIDE, NARROW), (false, false));
}

/// A row kept once for two places, one a page, against the two narrow rows of the other layer; each
/// side as the write.
#[test]
fn another_layers_rows_are_missed_by_a_row_for_a_block() {
    let frame = deployment(event(vec![], vec![])).plans.remove(0).frame;
    let misses = |w: &ViewData, v: &ViewData| {
        check_event_misses(
            &frame,
            &event(vec![w.clone()], vec![]),
            v,
            &target(),
            &mut 0,
        )
    };
    let second = write_rows(SECOND, 0, NARROW);
    for (base, apart) in [(16, true), (20, false), (24, false)] {
        let first = write_packed(FIRST, base, (16, 4), 2, 1);
        assert_eq!(
            (misses(&first, &second), misses(&second, &first)),
            (apart, apart),
            "from byte {base}"
        );
    }
}

// ---------------------------------------------------------------- Pages that have left
/// One block with the lengths, the starts and how many pages of each request have left, from these
/// words on.
const LEN_AT: i64 = 0;
const START_AT: i64 = 2;
const LEFT_AT: i64 = 8;

/// Word `at + request` of block `b`, the request at coordinate `d`.
fn control(b: u64, at: i64, d: u64) -> WordData {
    word(b, lin(at, &[(1, d)]), WordKindData::I32)
}

/// The words of a request's length before the record, in block `b`.
fn old_length(b: u64, d: u64) -> Vec<(i64, WordData)> {
    vec![
        (1, control(b, LEN_AT, d)),
        (-1, control(b, START_AT + 1, d)),
        (1, control(b, START_AT, d)),
    ]
}

/// `apart` over the block, entry `p` of a request naming its page `p + first`.
fn apart_left() -> AssertData {
    with_guard(apart(), |g| {
        g.words = old_length(LENGTHS, 0);
        g.words.push((-ROWS, control(LENGTHS, LEFT_AT, 0)));
    })
}

/// An `Apart` fact with its right guard changed.
fn with_guard(mut fact: AssertData, change: impl Fn(&mut AffineData)) -> AssertData {
    if let AssertData::Apart { right, .. } = &mut fact {
        right.guards.iter_mut().for_each(change);
    }
    fact
}

/// The older rows of the first layer's keys, read by block `b`.
fn older(b: u64) -> ViewData {
    let place = |s: i64| {
        aff(
            lin(0, &[(s, 0), (-s * ROWS, 3), (-s, 4)]),
            vec![(-s * ROWS, control(b, LEFT_AT, 2))],
        )
    };
    let page = word(BLOCK, lin(0, &[(3, 2), (1, 3)]), WordKindData::I32);
    let offset = aff(lin(0, &[(ROW, 4), (4, 1)]), vec![(PAGE, page)]);
    let bounds = [6, NARROW.1, 1, 3, ROWS]
        .iter()
        .map(|n| lin(*n, &[]))
        .collect();
    let guards = vec![
        aff(lin(-1, &[(-1, 0)]), old_length(b, 2)),
        place(1),
        place(-1),
    ];
    view(
        bounds,
        guards,
        vec![CellData {
            buffer: BufferIx(FIRST),
            offset,
            width: 4,
        }],
        false,
    )
}

/// Whether the write of the same rows misses the older ones, by the write's `fact` and the carried
/// `facts`.
fn misses(v: &ViewData, fact: AssertData, frame: &FrameData, facts: &Vec<AssertData>) -> bool {
    misses_by(vec![write_rows(FIRST, 0, NARROW)], v, fact, frame, facts)
}

/// A memory of index words, made as it is read: what each table may hold is `tables`' to say.
struct Memory {
    words: BTreeMap<(u64, i64), i64>,
    seed: u64,
    places: i64,
}

impl Memory {
    fn pick(&mut self, n: i64) -> i64 {
        self.seed = self
            .seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.seed >> 33) as i64) % n
    }

    /// The places of a row, one number a memory: a slot is none or the last place of such a row, a
    /// length counts rows; a page is one of three; a count of pages that have left may be any
    /// number, since no fact bounds it.
    fn word(&mut self, b: u64, i: i64) -> i64 {
        if let Some(x) = self.words.get(&(b, i)) {
            return *x;
        }
        let k = self.places;
        let x = match b {
            SLOTS => k * self.pick(3 * ROWS + 1) - 1,
            BLOCK => self.pick(3),
            _ if i >= LEFT_AT => self.pick(3) - 1,
            _ => k * self.pick(2 * ROWS + 1),
        };
        self.words.insert((b, i), x);
        x
    }

    fn linear(&self, l: &LinearData, p: &[i64]) -> i64 {
        let term = |t: &(i64, VarData)| match t.1 {
            VarData::Dim(d) => t.0 * p[d as usize],
            _ => t.0,
        };
        l.constant + l.terms.iter().map(term).sum::<i64>()
    }

    fn affine(&mut self, a: &AffineData, p: &[i64]) -> i64 {
        let mut x = self.linear(&a.linear, p);
        for (c, w) in &a.words {
            let i = self.linear(&w.index, p);
            x += c * self.word(w.buffer.0, i);
        }
        x
    }

    /// The points of a box where the guards hold; `whole` those of the box.
    fn points(&mut self, bounds: &[LinearData], guards: &[AffineData]) -> Vec<Vec<i64>> {
        let mut ps = vec![vec![]];
        for b in bounds {
            let n = self.linear(b, &[]);
            ps = ps
                .iter()
                .flat_map(|p: &Vec<i64>| (0..n).map(|x| [p.clone(), vec![x]].concat()))
                .collect();
        }
        ps.retain(|p| guards.iter().all(|g| self.affine(g, p) >= 0));
        ps
    }

    fn family(&mut self, f: &FamilyData) -> BTreeSet<i64> {
        let ps = self.points(&f.bounds, &f.guards);
        ps.iter().map(|p| self.affine(&f.value, p)).collect()
    }

    /// The bytes of `cells`, from the start of their allocation.
    fn bytes(&mut self, f: &FrameData, v: &ViewData, cells: &[CellData]) -> BTreeSet<(u64, i64)> {
        let mut r = BTreeSet::new();
        for p in self.points(&v.bounds, &v.guards) {
            for c in cells {
                let (b, x) = (&f.buffers[c.buffer.0 as usize], self.affine(&c.offset, &p));
                let tiles = &f.allocs[b.alloc as usize].tiles[..b.first as usize];
                let from = tiles.iter().map(|t| t.constant).sum::<i64>() + x;
                r.extend((from..from + c.width as i64).map(|y| (b.alloc, y)));
            }
        }
        r
    }
}

/// Whether the writes of `e` and the cells that `v` reads share a byte in one of many memories in
/// which the `Apart` facts of `e` hold.
fn meet_in_some_memory(f: &FrameData, e: &EventData, v: &ViewData) -> bool {
    (0..4000).any(|seed| {
        let places = [1, 2, 4, 128][seed as usize % 4];
        let mut m = Memory {
            words: BTreeMap::new(),
            seed,
            places,
        };
        let facts_hold = e.int_pre.iter().all(|x| match x {
            AssertData::Apart { left, right } => m.family(left).is_disjoint(&m.family(right)),
            _ => unreachable!("another fact"),
        });
        facts_hold && {
            let read = m.bytes(f, v, &v.cells);
            e.writes
                .iter()
                .any(|w| !m.bytes(f, w, &w.write_units).is_disjoint(&read))
        }
    })
}

/// Whether event `e` of unit `u` leaves the read `rd` alone, by its own facts and those of `facts`
/// whose source ran before `u`.
fn spares(
    frame: &FrameData,
    e: &EventData,
    rd: (&ViewData, &TargetData),
    (facts, live_from): (&Vec<AssertData>, &Vec<i64>),
    u: usize,
) -> bool {
    let places = reads_of_value(Ghost::assume_new(), rd.0, rd.1, Ghost::assume_new(), false);
    let carried = CarriedFactsData { facts, live_from };
    let given = ReadGiven {
        places: &places,
        facts: &carried,
        answers: &SharedAnswers::new(),
        sources: Ghost::assume_new(),
    };
    check_event_spares_given(frame, e, false, &given, u, &mut 0)
}

fn misses_by(
    ws: Vec<ViewData>,
    v: &ViewData,
    fact: AssertData,
    frame: &FrameData,
    facts: &Vec<AssertData>,
) -> bool {
    let e = event(ws, vec![fact]);
    let spared = spares(
        frame,
        &e,
        (v, &target()),
        (facts, &vec![-1; facts.len()]),
        1,
    );
    if facts.is_empty() {
        let reads_words = |w: &ViewData| w.write_units.iter().any(|c| c.buffer.0 == BLOCK);
        assert_eq!(
            spared,
            !meet_in_some_memory(frame, &e, v) && !e.writes.iter().any(reads_words),
            "what the check says, and what memories show"
        );
    }
    spared
}

fn one_block(v: &ViewData, fact: AssertData) -> bool {
    misses(v, fact, &honest().plans.remove(0).frame, &vec![])
}

#[test]
fn a_write_misses_the_older_rows_where_pages_have_left() {
    assert!(one_block(&older(LENGTHS), apart_left()));
    // Neither side with the word: every page stays.
    let mut every = older(LENGTHS);
    every.guards[1..].iter_mut().for_each(|g| g.words.clear());
    let whole = with_guard(apart_left(), |g| g.words.truncate(3));
    assert!(one_block(&every, whole.clone()));
    // One side alone counts from the first page that is left.
    assert!(!one_block(&older(LENGTHS), whole));
    assert!(!one_block(&every, apart_left()));
}

#[test]
fn a_write_whose_fact_counts_other_pages_is_a_writer_between() {
    let with = |change: &dyn Fn(&mut AffineData)| {
        one_block(&older(LENGTHS), with_guard(apart_left(), change))
    };
    assert!(with(&|_| ()));
    // The word of the next request; the page's coordinate for the request's; one page too few; half
    // a page a page.
    assert!(!with(&|g| g.words[3].1.index.constant += 1));
    assert!(!with(&|g| g.words[3].1.index.terms[0].1 = VarData::Dim(1)));
    assert!(!with(&|g| g.linear.constant -= ROWS));
    assert!(!with(&|g| g.words[3].0 = -1));
    // A fact that keeps one page more free of writes than was old says enough.
    assert!(with(&|g| g.linear.constant += ROWS));
}

// ---------------------------------------------------------------- A row kept once for a block of
// positions
/// [`older`] where row `j` of a request stands for position `k j + k - 1`: old if that position is.
/// Every page stays.
fn older_blocks(k: i64) -> ViewData {
    let mut v = older(LENGTHS);
    v.guards[0].linear = lin(-k, &[(-k, 0)]);
    v.guards[1..].iter_mut().for_each(|g| g.words.clear());
    v
}

/// The write's fact, for `k * ROWS` positions a page. Every page stays.
fn apart_places(k: i64) -> AssertData {
    let mut fact = with_guard(apart_left(), |g| {
        g.words.truncate(3);
        g.linear = lin(-1, &[(-k * ROWS, 1), (-1, 2)]);
    });
    if let AssertData::Apart { right, .. } = &mut fact {
        right.bounds[2] = lin(k * ROWS, &[]);
        right.value.words[0].0 = k * ROWS;
    }
    fact
}

/// Whether the write of rows of `k` positions, two a page, misses the older rows `v`, by `fact`.
fn blocks_miss(k: i64, v: &ViewData, fact: AssertData) -> bool {
    let w = if k == 1 {
        write_rows(FIRST, 0, NARROW)
    } else {
        write_packed(FIRST, 0, NARROW, k, ROWS)
    };
    misses_by(vec![w], v, fact, &honest().plans.remove(0).frame, &vec![])
}

#[test]
fn a_write_misses_the_older_rows_of_blocks() {
    for k in [1, 4, 128] {
        assert!(
            blocks_miss(k, &older_blocks(k), apart_places(k)),
            "blocks of {k}"
        );
    }
    // Pages that have left count their positions in the fact, and their rows in the read.
    let mut v = older(LENGTHS);
    v.guards[0].linear = lin(-4, &[(-4, 0)]);
    let left = |words: i64| {
        with_guard(apart_places(4), |g| {
            g.words.push((-words, control(LENGTHS, LEFT_AT, 0)))
        })
    };
    assert!(blocks_miss(4, &v, left(4 * ROWS)));
    assert!(!blocks_miss(4, &v, left(ROWS)));
}

/// A fact of a page with another number of positions speaks of other rows, and a write by another
/// number of positions stores others.
#[test]
fn a_write_whose_fact_counts_other_blocks_is_a_writer_between() {
    let misses = |(write, fact, read)| blocks_miss(write, &older_blocks(read), apart_places(fact));
    for (write, fact, read) in [
        (4, 128, 4),
        (128, 4, 4),
        (1, 4, 4),
        (4, 1, 4),
        (4, 4, 1),
        (4, 1, 1),
    ] {
        assert!(
            !misses((write, fact, read)),
            "a write of {write}, a fact of {fact}, a read of {read}"
        );
    }
    // A read that asks for more positions before it takes a row as old takes fewer rows.
    assert!(misses((4, 4, 128)) && misses((1, 1, 4)));
    let with = |change: &dyn Fn(&mut AffineData)| {
        blocks_miss(4, &older_blocks(4), with_guard(apart_places(4), change))
    };
    assert!(with(&|_| ()));
    // The fact counts positions: not whole blocks, not four of them a place, and a page has as many
    // as its rows stand for, not twice that.
    assert!(!with(&|g| g.linear.constant = -4));
    assert!(!with(&|g| g.linear.terms[1].0 = -4));
    assert!(!with(&|g| g.linear.terms[0].0 = -8 * ROWS));
    // With fewer a page it keeps more pages free of writes than were old.
    assert!(with(&|g| g.linear.terms[0].0 = -ROWS));
}

/// The guards of such a write, planted: the row after, and the row of another token.
#[test]
fn a_write_of_blocks_by_another_guard_is_a_writer_between() {
    let with = |change: &dyn Fn(&mut ViewData)| {
        let mut w = write_packed(FIRST, 0, NARROW, 4, ROWS);
        change(&mut w);
        misses_by(
            vec![w],
            &older_blocks(4),
            apart_places(4),
            &honest().plans.remove(0).frame,
            &vec![],
        )
    };
    assert!(with(&|_| ()));
    assert!(!with(&|w| w.guards[5].linear.constant = 0));
    assert!(!with(&|w| w.guards[3].words[0].1.index.constant += 1));
    // A token that does not end its block stores the block's row too: that row has a new position,
    // so no reader took it as old. A slot of no token has no row, and the quotient is bounded
    // twice.
    assert!(with(&|w| w.guards[1] = w.guards[0].clone()));
    assert!(with(&|w| w.guards[0].linear.constant = 1));
    assert!(with(&|w| w.guards[2].linear.constant = 5));
}

/// A page of 64 bytes with two narrow rows, one a position, from byte 0 on, and after them, at byte
/// `base`, one row of `elems` elements for both positions.
fn fewer(base: i64, elems: i64) -> AssertData {
    let mut a = kept_rows(FIRST, base, (4 * elems, elems));
    if let AssertData::Stores { view, target } = &mut a {
        view.bounds[4] = lin(1, &[]);
        target.index = aff(lin(1, &[(2, 0)]), vec![]);
    }
    a
}

/// A write of the narrow rows, and one of the row for both, by the same slots, over the two values
/// of a page.
#[test]
fn a_page_keeps_values_with_another_number_of_rows() {
    let of = |w: ViewData, fact: AssertData, base: i64| {
        let mut d = deployment(event(vec![w], vec![fact]));
        d.plans[0].entry = vec![kept_rows(FIRST, 0, NARROW), fewer(base, 4)];
        d.plans[0].frame.allocs[0].tiles[1].constant += PAGE;
        check_cache_writes(&d, &Sequential, &mut 0)
    };
    let narrow = || write_rows(FIRST, 0, NARROW);
    assert_eq!(of(narrow(), apart(), 16), Ok(()));
    let no = || refused(CAUSE_CACHE_WRITE, Some(1), FIRST, vec![0]);
    // The one row starts inside the second narrow one, or at its place.
    assert_eq!(of(narrow(), apart(), 12), no());
    assert_eq!(of(narrow(), apart(), 8), no());
    // The row for both, one a page: stored at the slot of the second position.
    let both = |k: i64| write_packed(FIRST, 16, (16, 4), k, 1);
    assert_eq!(of(both(2), apart(), 16), Ok(()));
    // A write by four positions a row, which the page has not; one at every slot; and one of a row
    // that ends no block.
    assert_eq!(of(both(4), apart(), 16), no());
    let mut each = write_rows(FIRST, 16, (16, 4));
    each.bounds[4] = lin(1, &[]);
    assert_eq!(of(each, apart(), 16), no());
    let mut open = both(2);
    open.guards[1] = open.guards[0].clone();
    assert_eq!(of(open, apart(), 16), no());
}

/// The one cell of `v` with elements of `width` bytes, `dim` the element's coordinate.
fn wide(mut v: ViewData, dim: u64, width: i64) -> ViewData {
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        c.width = width as u64;
        for t in &mut c.offset.linear.terms {
            if matches!(t.1, VarData::Dim(d) if d == dim) {
                t.0 = width;
            }
        }
    }
    v
}

/// Two values of a page may have elements of two widths: a write of the one leaves the other alone,
/// where they lie apart. At the place of a value a write of another width is refused.
#[test]
fn a_page_keeps_values_of_two_widths() {
    let bytes = || match fewer(16, 4) {
        AssertData::Stores { view, target } => AssertData::Stores {
            view: wide(view, 1, 1),
            target,
        },
        _ => unreachable!("a stored value"),
    };
    let of = |w: ViewData, second: AssertData| {
        let mut d = deployment(event(vec![w], vec![apart()]));
        d.plans[0].entry = vec![kept_rows(FIRST, 0, NARROW), second];
        d.plans[0].frame.allocs[0].tiles[1].constant += PAGE;
        check_cache_writes(&d, &Sequential, &mut 0)
    };
    let both = || write_packed(FIRST, 16, (16, 4), 2, 1);
    assert_eq!(of(write_rows(FIRST, 0, NARROW), bytes()), Ok(()));
    assert_eq!(of(wide(both(), 2, 1), bytes()), Ok(()));
    let no = || refused(CAUSE_CACHE_WRITE, Some(1), FIRST, vec![0]);
    assert_eq!(of(both(), bytes()), no());
    assert_eq!(of(wide(both(), 2, 1), fewer(16, 4)), no());
    // Eight bytes an element: the narrow rows' write reaches into the row after.
    assert_eq!(of(wide(write_rows(FIRST, 0, NARROW), 2, 8), bytes()), no());
}

/// The write's rows are the cache's and the cache's name says another number of positions a row:
/// the slots would name other rows.
#[test]
fn a_cache_named_by_other_positions_is_refused() {
    let of = |constant: i64| {
        let mut d = deployment(event(
            vec![write_packed(FIRST, 16, (16, 4), 2, 1)],
            vec![apart()],
        ));
        let mut cache = fewer(16, 4);
        if let AssertData::Stores { target, .. } = &mut cache {
            target.index.linear.constant = constant;
        }
        d.plans[0].entry = vec![cache];
        d.plans[0].frame.allocs[0].tiles[1].constant += PAGE;
        check_cache_writes(&d, &Sequential, &mut 0)
    };
    assert_eq!(of(1), Ok(()));
    for constant in [0, 2, 3, i64::MAX - 1] {
        assert_eq!(
            of(constant),
            refused(CAUSE_CACHE_WRITE, Some(1), FIRST, vec![0]),
            "{constant}"
        );
    }
    assert_eq!(
        of(i64::MAX),
        refused(CAUSE_CACHE_FORM, None, FIRST, vec![0, 0])
    );
}

/// The older rows of a value kept once for two positions, against a write of the value that has a
/// row a position: where both positions are old the page takes no new row at all, wherever the two
/// values lie in it. Where the reader asks for one old position alone, they have to lie apart.
#[test]
fn a_write_misses_a_value_with_another_number_of_rows() {
    let read = |base: i64, old: i64| {
        let mut v = older_blocks(2);
        v.guards[0].linear.constant = -old;
        v.bounds[1] = lin(4, &[]);
        v.bounds[4] = lin(1, &[]);
        v.cells[0].offset.linear = lin(base, &[(16, 4), (4, 1)]);
        v
    };
    for base in [16, 12, 0] {
        assert!(
            one_block(&read(base, 2), apart_places(1)),
            "from byte {base}"
        );
    }
    assert!(one_block(&read(16, 1), apart_places(1)));
    assert!(!one_block(&read(12, 1), apart_places(1)));
    assert!(!one_block(&read(0, 1), apart_places(1)));
}

#[test]
fn the_words_of_the_inbox_are_the_devices_by_the_copies_alone() {
    let mut frame = honest().plans.remove(0).frame;
    frame.params = vec![(0, 1)];
    let requests = || LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(0)))],
        stride_terms: vec![],
    };
    let mut v = older(STARTS);
    v.bounds[2] = requests();
    let mut fact = apart_left();
    if let AssertData::Apart { right, .. } = &mut fact {
        right.bounds[0] = requests();
    }
    let half = |to: u64, from: u64, words: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(words, &[])],
        guards: vec![],
        conclusion: aff(
            lin(0, &[]),
            vec![(1, control(to, 0, 0)), (-1, control(from, 0, 0))],
        ),
    };
    // The inbox (5) is filled into a slot (6), which is uploaded into the device's block (4).
    let copies = |n| {
        vec![
            half(OTHER, STARTS, n),
            half(STARTS, OTHER, n),
            half(LENGTHS, OTHER, n),
            half(OTHER, LENGTHS, n),
        ]
    };
    assert!(misses(&v, fact.clone(), &frame, &copies(16)));
    assert!(!misses(&v, fact.clone(), &frame, &vec![]));
    // The copies end before the pages that have left; the lengths and the starts are inside.
    assert!(!misses(&v, fact.clone(), &frame, &copies(LEFT_AT)));
    // The inbox's word is another one than the device's.
    let mut other = v.clone();
    other.guards[1..]
        .iter_mut()
        .for_each(|g| g.words[0].1.index.constant += 1);
    assert!(!misses(&other, fact, &frame, &copies(16)));
}

// ---------------------------------------------------------------- A row and a result by one event
/// A result of 16 bytes at the start of buffer `b`.
fn result(b: u64) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(b),
        offset: aff(lin(0, &[(1, 0)]), vec![]),
        width: 1,
    };
    view(vec![lin(16, &[])], vec![], vec![cell], true)
}

/// **One launch may keep a row and give a result in another buffer.** The result says nothing of
/// the pool: for the caches, for another layer's rows and for the rows that a request held before.
#[test]
fn a_row_and_a_result_in_one_event_pass() {
    let both = |b| vec![write(), result(b)];
    assert_eq!(
        check_cache_writes(
            &deployment(event(both(OTHER), vec![apart()])),
            &Sequential,
            &mut 0
        ),
        Ok(())
    );
    let frame = honest().plans.remove(0).frame;
    let misses_other_layer = |b| {
        check_event_misses(
            &frame,
            &event(both(b), vec![]),
            &write_rows(SECOND, 0, NARROW),
            &target(),
            &mut 0,
        )
    };
    assert!(misses_other_layer(OTHER) && !misses_other_layer(SECOND));
    let older = |b| {
        let ws = vec![write_rows(FIRST, 0, NARROW), result(b)];
        misses_by(ws, &older(LENGTHS), apart_left(), &frame, &vec![])
    };
    // A result over the rows, or over the block table that the older rows are found by, is a writer
    // between; one in the pages of the other layer is none.
    assert!(older(OTHER) && older(SECOND));
    assert!(!older(FIRST) && !older(BLOCK));
}

/// The result lies in a buffer with another number whose bytes are the pool's: the regions of a
/// store are buffers of one allocation.
#[test]
fn a_result_over_the_pool_beside_a_row_is_refused() {
    write_refused(FIRST, |e| e.writes.push(result(SECOND)));
    write_refused(FIRST, |e| e.writes.insert(0, result(FIRST)));
}
