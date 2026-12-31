//! Each cache by the block table of its own store, as a session compares them when it opens
//! (`check_caches_on`, `check_stores_on`), on Llama 3.1 8B on one and on two GPUs and on the tiny
//! plans: accepted with the one table that the plans were built for. Controls: a GPU that has no
//! copy; no table; one entry fact that finds its pages elsewhere. A deployment without a page pool
//! needs none.
//!
//! And with two stores of equally many pages. The plans of this test have one store each, so the
//! tiny plans are changed: half of the caches find their pages by a second table, in every fact
//! that says so. Accepted with each cache's own table. Refused: the two tables exchanged; one table
//! for all; one launch that stores into a cache by the other store's table. And a plan whose cache
//! facts name two tables with one set of slots is refused by its stores.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use super::table_opens::{cases, tiny, Case};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::table_of::{
    check_caches_on, check_stores_on, CacheFault, StoreFault,
};
use coral_runtime_table_checks::staged_facts::table_words::TableShape;
use coral_plan_analysis::event_tiles::{list_events, EventTiles};
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData};
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::ids::BufferIx;
use coral_plan_dataflow::cache_writers::{cache_at, cache_writers};
use coral_plan_dataflow::kept_cache_writes::{caches_of, PagedCacheLayoutData};
use coral_test_plans::read::only;
use coral_test_plans::tiny::embed;

/// The lists of plan `q`'s events.
fn events_of(d: &DeploymentData, q: usize) -> EventTiles {
    EventTiles::of_plan(&d.plans[q], &d.contracts, &mut 0).expect("the lists of the events")
}

fn caches(d: &DeploymentData) -> Vec<PagedCacheLayoutData> {
    caches_of(d, &mut 0).expect("every paged fact has the paged form")
}

fn table(c: &Case, buffers: Vec<BufferIx>) -> TableShape {
    TableShape {
        buffers,
        rows: c.size.0,
        width: c.size.1,
    }
}

fn checked(d: &DeploymentData, of: &[usize], ts: &[TableShape]) -> Result<(), CacheFault> {
    check_caches_on(
        d,
        &caches(d),
        of,
        ts,
        &list_events(d, &Sequential, &mut 0).expect("each event of the plans has a list"),
        &mut 0,
    )
}

#[test]
fn every_cache_is_on_the_one_table() {
    for c in cases() {
        let of = vec![0; caches(c.deployment).len()];
        assert!(!of.is_empty(), "{}: a cache", c.name);
        let own = [table(&c, (0..c.gpus as u64).map(BufferIx).collect())];
        assert_eq!(checked(c.deployment, &of, &own), Ok(()), "{}", c.name);
        assert_eq!(
            checked(c.deployment, &of, &[]),
            Err(CacheFault::Stores),
            "{}: no table",
            c.name
        );
        assert_eq!(
            checked(c.deployment, &of[1..], &own),
            Err(CacheFault::Stores),
            "{}: a cache left out",
            c.name
        );
        // The last GPU has no copy: its caches are looked up in a buffer that nobody lists.
        let less = [table(&c, (1..c.gpus as u64).map(BufferIx).collect())];
        assert!(
            matches!(
                checked(c.deployment, &of, &less),
                Err(CacheFault::Reads { plan: 0, .. })
            ),
            "{}: a GPU without a copy",
            c.name
        );
        for q in 0..c.deployment.plans.len() {
            let places = open_places(c.deployment, q, &mut 0).expect("the places");
            assert_eq!(
                check_stores_on(&places.cells, &own),
                Ok(()),
                "{}, plan {q}",
                c.name
            );
            let none = check_stores_on(&places.cells, &[]);
            let want = if places.cells.is_empty() {
                Ok(())
            } else {
                Err(StoreFault::Count {
                    stores: 1,
                    tables: 0,
                })
            };
            assert_eq!(none, want, "{}, plan {q}: no table", c.name);
        }
    }
}

/// One entry fact finds its pages in a buffer that is no copy of the table: they would be nobody's,
/// whatever the plan's other facts say.
#[test]
fn one_entry_fact_that_finds_its_pages_in_another_buffer_is_refused() {
    for c in cases() {
        let mut d = only(c.deployment, &[0, 1]);
        let of = vec![0; caches(&d).len()];
        let own = [table(&c, (0..c.gpus as u64).map(BufferIx).collect())];
        assert_eq!(checked(&d, &of, &own), Ok(()), "{}: as it is", c.name);
        let word = d.plans[1].entry.iter_mut().find_map(|a| match a {
            AssertData::Stores { view, .. } => view
                .cells
                .iter_mut()
                .find_map(|x| x.offset.words.first_mut()),
            _ => None,
        });
        word.expect("a paged entry fact").1.buffer = BufferIx(9);
        assert!(
            matches!(
                checked(&d, &of, &own),
                Err(CacheFault::Reads { plan: 1, .. })
            ),
            "{}",
            c.name
        );
    }
}

/// Plans that keep nothing in pages read no table, and pass without one.
#[test]
fn plans_without_pages_need_no_table() {
    let d = embed::deployment().expect("plans").data;
    assert_eq!(checked(&d, &[], &[]), Ok(()));
}

/// Each word of `s` that loads buffer 0, the table, loads buffer `b`.
fn move_words<'a>(s: impl IntoIterator<Item = &'a mut AffineData>, b: BufferIx) {
    s.into_iter()
        .flat_map(|a| a.words.iter_mut())
        .filter(|(_, w)| w.buffer.0 == 0)
        .for_each(|(_, w)| w.buffer = b);
}

/// The cache facts among `s` name the block table `b` in place of buffer 0.
fn move_facts(s: &mut [AssertData], b: BufferIx) {
    for a in s {
        if let AssertData::Apart { right, .. } = a {
            move_words([&mut right.value], b);
        }
    }
}

/// The tiny plans with a second table in a buffer of its own, by which the second half of the
/// caches find their pages: the plans, the store of each cache, and the two tables.
fn two_tables(c: &Case) -> (DeploymentData, Vec<usize>, [TableShape; 2]) {
    let mut d = c.deployment.clone();
    let cs = caches(&d);
    assert!(cs.len() >= 2 && c.gpus == 1, "{} caches", cs.len());
    let of: Vec<usize> = (0..cs.len())
        .map(|i| usize::from(i >= cs.len() / 2))
        .collect();
    // The second table has the same number in every plan.
    let n = d
        .plans
        .iter()
        .map(|p| p.frame.buffers.len())
        .max()
        .expect("a plan");
    for p in &mut d.plans {
        let like = p.frame.buffers[0].clone();
        p.frame.buffers.resize(n + 1, like);
    }
    let second = BufferIx(n as u64);
    for q in 0..d.plans.len() {
        let writers = cache_writers(&d, q, &cs, &events_of(&d, q), &mut 0).expect("the writers");
        for w in writers.iter().filter(|w| of[w.cache] == 1) {
            let k = d.plans[q].units[w.unit].contract.0 as usize;
            move_facts(&mut d.contracts[k].events[w.event].int_pre, second);
        }
        let p = &mut d.plans[q];
        for a in p.entry.iter_mut().chain(&mut p.exit) {
            if cache_at(a, &cs).is_some_and(|i| of[i] == 1) {
                let AssertData::Stores { view, .. } = a else {
                    panic!("a stored value")
                };
                move_words(view.cells.iter_mut().map(|x| &mut x.offset), second);
            }
        }
    }
    (d, of, [table(c, vec![BufferIx(0)]), table(c, vec![second])])
}

/// The two stores have equally many pages, so no count tells the tables apart.
#[test]
fn two_tables_exchanged_are_refused() {
    let (d, of, [a, b]) = two_tables(&tiny());
    let exchanged = [
        table(&tiny(), b.buffers.clone()),
        table(&tiny(), a.buffers.clone()),
    ];
    let ts = [a, b];
    assert_eq!(checked(&d, &of, &ts), Ok(()));
    assert!(matches!(
        checked(&d, &of, &exchanged),
        Err(CacheFault::Reads { plan: 0, .. })
    ));
    assert!(
        matches!(
            checked(&d, &vec![0; of.len()], &ts),
            Err(CacheFault::Reads { plan: 0, .. })
        ),
        "one table for all"
    );
}

/// One launch stores into a cache of the second store, by the first one's table.
#[test]
fn a_writer_by_the_other_table_is_refused() {
    let (mut d, of, ts) = two_tables(&tiny());
    let cs = caches(&d);
    let writers = cache_writers(&d, 0, &cs, &events_of(&d, 0), &mut 0).expect("the writers");
    let w = writers
        .iter()
        .find(|w| of[w.cache] == 1)
        .expect("a writer of the second store");
    let (unit, event, cache) = (w.unit, w.event, w.cache);
    let k = d.plans[0].units[unit].contract.0 as usize;
    for a in &mut d.contracts[k].events[event].int_pre {
        if let AssertData::Apart { right, .. } = a {
            let words = right
                .value
                .words
                .iter_mut()
                .filter(|(_, w)| w.buffer == ts[1].buffers[0]);
            words.for_each(|(_, w)| w.buffer = BufferIx(0));
        }
    }
    assert_eq!(
        checked(&d, &of, &ts),
        Err(CacheFault::Writes {
            plan: 0,
            unit,
            event,
            cache
        })
    );
}

/// The plan's cache facts name two tables, but its record has one store, with one set of slots. It
/// is refused against two tables by their count, and against the first table alone by the block
/// that this table does not cover.
#[test]
fn one_set_of_slots_for_two_tables_is_refused() {
    let (d, _, ts) = two_tables(&tiny());
    let places = open_places(&d, 0, &mut 0).expect("the places");
    assert_eq!((places.cells.len(), places.cells[0].blocks.len()), (1, 2));
    assert_eq!(
        check_stores_on(&places.cells, &ts),
        Err(StoreFault::Count {
            stores: 1,
            tables: 2
        })
    );
    let block = ts[1].buffers[0].0;
    assert_eq!(
        check_stores_on(&places.cells, &ts[..1]),
        Err(StoreFault::Table { store: 0, block })
    );
}
