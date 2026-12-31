//! What the events of a deployment's serving plans declare to read of its page pools, through the
//! check that such a read stays on pages which its rows list (`pool_reads`). The numbers of a pool
//! come from the plans' entry facts about kept pages, the lengths from the ports of the unit that
//! reads, as verified startup finds them.
#![allow(clippy::panic, reason = "a test's helper fails the test loudly")]
use coral_plan_ir::data::{AssertData, DeploymentData, FrameData, PlanData, ViewData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::lists::Tiles;
use coral_plan_analysis::rest_apart::{check_event_rest_apart, mark_buffers};
use coral_plan_analysis::tiles::tile_bases;
use coral_plan_units::paged_read::TableAt;
use coral_plan_units::read_check::find_read;
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_dataflow::kept_named::{page_place_x, PageKey};
use coral_plan_dataflow::page_is_cached_positions::page_is_cached_positions_x;
use coral_plan_dataflow::pool_reads::{reads_listed_x, cached_positions_within_x, PoolRead};
use coral_plan_dataflow::kept_cache_writes::{caches_of, PagedCacheLayoutData};
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::read::ReadPlans;
use coral_spec::model::value::WordKindData;

/// One read of a pool: its plan and unit, the pool as the check is asked, the view and the plan's
/// frame.
pub struct PoolView<'a> {
    pub at: (usize, usize),
    pub pool: PoolRead,
    pub view: &'a ViewData,
    pub frame: &'a FrameData,
}

impl PoolView<'_> {
    pub fn listed(&self) -> bool {
        reads_listed_x(self.frame, self.view, &self.pool)
    }
}

/// Of the pages of `pool`: the bytes a page, where in it the first cache's first row begins, and
/// where the last cache's last row ends.
fn extent(cs: &[PagedCacheLayoutData], pool: BufferIx) -> Option<(i64, i64, i64)> {
    let of: Vec<&PagedCacheLayoutData> = cs.iter().filter(|c| c.layout.pool.0 == pool.0).collect();
    let lo = of.iter().map(|c| c.layout.first_row_offset).min()?;
    let hi = of
        .iter()
        .map(|c| {
            c.layout.first_row_offset
                + c.layout.row_bytes * (c.rows_per_page - 1)
                + c.layout.elements_per_row * c.layout.cell_width_bytes as i64
        })
        .max()?;
    Some((of[0].layout.page_bytes, lo, hi))
}

/// The page table by which plan `p` finds the pages of `pool`.
fn key_of(p: &PlanData, pool: BufferIx) -> Option<PageKey> {
    p.entry.iter().find_map(|a| match a {
        AssertData::Stores { view, .. } if paged_x(a) && view.cells[0].buffer.0 == pool.0 => {
            page_place_x(a).map(|(k, _)| k)
        }
        _ => None,
    })
}

/// Each read view with a cell in a pool, of the plans that `serves` names. A unit whose ports tell
/// no lengths stands in `unread`.
pub fn pool_views<'a>(
    d: &'a DeploymentData,
    serves: &[usize],
) -> (Vec<PoolView<'a>>, Vec<(usize, usize)>) {
    let cs = caches_of(d, &mut 0).unwrap_or_else(|e| panic!("{e:?}"));
    let (mut views, mut unread) = (vec![], vec![]);
    for &q in serves {
        let p = &d.plans[q];
        for (u, unit) in p.units.iter().enumerate() {
            let k = &d.contracts[unit.contract.0 as usize];
            let lens = k.inputs.iter().filter(|x| x.view.rank == 6).find_map(|x| {
                find_read(x, &k.items, &k.events[0].int_pre, &p.frame.params, &mut 0).ok()
            });
            for view in k.events.iter().flat_map(|e| &e.reads) {
                let Some(pool) = view
                    .cells
                    .iter()
                    .map(|c| c.buffer)
                    .find(|b| cs.iter().any(|c| c.layout.pool.0 == b.0))
                else {
                    continue;
                };
                let (Some(x), Some(key), Some((page, lo, hi))) =
                    (&lens, key_of(p, pool), extent(&cs, pool))
                else {
                    unread.push((q, u));
                    continue;
                };
                let lens = TableAt {
                    buf: x.lens.buf,
                    at: x.lens.at,
                };
                let pool = PoolRead {
                    pool,
                    page,
                    lo,
                    hi,
                    table: BufferIx(key.table),
                    width: key.width,
                    kind: key.kind,
                    lens,
                    lens_kind: WordKindData::I32,
                    rows: x.n,
                    places: key.rows,
                };
                views.push(PoolView {
                    at: (q, u),
                    pool,
                    view,
                    frame: &p.frame,
                });
            }
        }
    }
    (views, unread)
}

/// How many views of the events of plan `q`, reads and writes, have a cell in the pool of a kept
/// cache.
pub fn touches(d: &DeploymentData, q: usize) -> usize {
    let cs = caches_of(d, &mut 0).unwrap_or_else(|e| panic!("{e:?}"));
    let events = d.plans[q]
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let views = events.flat_map(|e| e.reads.iter().chain(&e.writes));
    views
        .filter(|v| {
            v.cells
                .iter()
                .chain(&v.write_units)
                .any(|x| cs.iter().any(|c| c.layout.pool.0 == x.buffer.0))
        })
        .count()
}

/// Every such read stays on listed pages, there are some, and each of four planted faults is
/// refused: lengths of the next row, one more place a page, a page a byte shorter at each end,
/// another table.
pub fn check(d: &DeploymentData, serves: &[usize]) -> usize {
    let (views, unread) = pool_views(d, serves);
    assert!(
        unread.is_empty() && !views.is_empty(),
        "{} reads, and units that tell no lengths: {unread:?}",
        views.len()
    );
    let cs = caches_of(d, &mut 0).unwrap_or_else(|e| panic!("{e:?}"));
    for v in &views {
        let mut of = cs.iter().filter(|c| c.layout.pool.0 == v.pool.pool.0);
        assert!(
            of.all(|c| cached_positions_within_x(&v.pool, c)),
            "a row lies outside the page of {:?}",
            v.at
        );
        assert!(
            v.listed(),
            "plan and unit {:?}: {:?}",
            v.at,
            v.view.guards.len()
        );
        let faults = [
            PoolRead {
                lens: TableAt {
                    buf: v.pool.lens.buf,
                    at: v.pool.lens.at + 1,
                },
                ..v.pool
            },
            PoolRead {
                places: v.pool.places + 1,
                ..v.pool
            },
            PoolRead {
                hi: v.pool.hi - 1,
                lo: v.pool.lo + 1,
                ..v.pool
            },
            PoolRead {
                table: BufferIx(v.pool.table.0 + 1),
                ..v.pool
            },
        ];
        for (i, pool) in faults.into_iter().enumerate() {
            assert!(
                !reads_listed_x(v.frame, v.view, &pool),
                "fault {i} passed at {:?}",
                v.at
            );
        }
        // The guard on the length taken out: the read goes on to the end of the table's row.
        let mut open = v.view.clone();
        open.guards
            .retain(|g| !g.words.iter().any(|w| w.1.buffer.0 == v.pool.lens.buf));
        assert!(
            !reads_listed_x(v.frame, &open, &v.pool),
            "a read without an end passed at {:?}",
            v.at
        );
    }
    // A page that ends a byte early leaves the end of a last row out.
    let w = PoolRead {
        hi: views[0].pool.hi - 1,
        ..views[0].pool
    };
    assert!(
        cs.iter()
            .any(|c| c.layout.pool.0 == w.pool.0 && !cached_positions_within_x(&w, c)),
        "a page that ends early passed"
    );
    views.len()
}

/// The plans whose records have rows, each asked by itself (`check`), and that no other but a copy
/// names a pool: the session notes no page for a record without rows.
pub fn check_all(p: &ReadPlans) -> usize {
    let (mut n, mut rows, mut rowless) = (0, 0, 0);
    for (q, plan) in p.plans.iter().enumerate() {
        match &plan.role {
            PlanRole::Serving(class) => {
                let reads = check(&p.deployment, &[q]);
                println!("plan {q}, {class:?}: {reads} reads of a pool");
                rest(&p.deployment, q);
                (n, rows) = (n + reads, rows + 1);
            }
            PlanRole::MovesPages { .. } | PlanRole::MovesState { .. } => {}
            role => {
                assert_eq!(
                    touches(&p.deployment, q),
                    0,
                    "plan {q} has no rows and names a pool: {role:?}"
                );
                rest(&p.deployment, q);
                rowless += 1;
            }
        }
    }
    assert!(
        rows > 0 && rowless > 0,
        "{rows} plans with rows, {rowless} without"
    );
    whole(&p.deployment);
    println!(
        "{n} reads in {rows} plans with rows; {rowless} without rows, none of which names a pool"
    );
    n
}

/// Every unit of a kept pool is rows and nothing else; without the pool's first cache, or a byte
/// longer, it is not.
fn whole(d: &DeploymentData) {
    let mut cs = caches_of(d, &mut 0).unwrap_or_else(|e| panic!("{e:?}"));
    let (b, page) = (cs[0].layout.pool, cs[0].layout.page_bytes);
    let mut n = 0;
    for c in &cs {
        assert!(
            page_is_cached_positions_x(c.layout.pool, c.layout.page_bytes, &cs),
            "a unit of buffer {} has bytes in no row",
            c.layout.pool.0
        );
        n += 1;
    }
    assert!(
        !page_is_cached_positions_x(b, page + 1, &cs),
        "a unit a byte longer passed"
    );
    cs.remove(0);
    assert!(
        !page_is_cached_positions_x(b, page, &cs),
        "a unit without its first cache passed"
    );
    println!("{n} caches: each unit is rows and nothing else");
}

/// **All that an event of plan `q` consults beside its cells in a pool, and beside what it writes,
/// lies in other tiles than the pool's**: for every event and every pool. Asked of the block table
/// in a pool's place, some event is refused.
fn rest(d: &DeploymentData, q: usize) {
    let f = &d.plans[q].frame;
    let (bases, nt) = tile_bases(f).unwrap_or_else(|| panic!("plan {q} has too many tiles"));
    let t = Tiles { bases, nt };
    let marks = |bs: Vec<BufferIx>| {
        mark_buffers(f, &t, &bs, &mut 0)
            .unwrap_or_else(|| panic!("plan {q}: two of the buffers share a tile"))
    };
    let cs = caches_of(d, &mut 0).unwrap_or_else(|e| panic!("{e:?}"));
    let mut pools: Vec<BufferIx> = cs.iter().map(|c| c.layout.pool).collect();
    pools.dedup_by_key(|b| b.0);
    let events = || {
        d.plans[q].units.iter().enumerate().flat_map(|(u, x)| {
            d.contracts[x.contract.0 as usize]
                .events
                .iter()
                .map(move |e| (u, e))
        })
    };
    let all = marks(pools.clone());
    let alone: Vec<_> = pools.iter().map(|b| (b, marks(vec![*b]))).collect();
    let mut n = 0;
    for (u, e) in events() {
        assert!(
            check_event_rest_apart(f, &t, e, &all, &mut 0),
            "plan {q} unit {u} consults more of a pool"
        );
        for (b, ms) in &alone {
            assert!(
                check_event_rest_apart(f, &t, e, ms, &mut 0),
                "plan {q} unit {u} consults more of pool {}",
                b.0
            );
            n += 1;
        }
    }
    println!(
        "plan {q}: {n} times an event and a pool, nothing else of the event in the pool's tiles"
    );
    // A plan without rows may name no page table.
    let Some(table) = key_of(&d.plans[q], pools[0]).map(|k| BufferIx(k.table)) else {
        return;
    };
    let ms = marks(vec![table]);
    assert!(
        events().any(|(_, e)| !check_event_rest_apart(f, &t, e, &ms, &mut 0)),
        "no event of plan {q} reads the page table"
    );
}
