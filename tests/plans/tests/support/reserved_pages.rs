//! What the stores of served plans set aside: the pages of a store that no request gets, since a
//! kernel loads them whatever its list says
//! (`coral_runtime_execution::session::homes::reserved_pages`).
use coral_runtime_execution::session::control::StoreShape;
use coral_runtime_execution::session::homes::reserved_pages::{
    check_reserved_pages, ReservedPagesRefused,
};
use coral_planner_lm::plan::PlanRole;
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_test_plans::read::ReadPlans;
use vstd::prelude::Ghost;

/// What verified startup says of what the stores of `p` set aside (`check_reserved_pages`), each
/// with as many pages as its builder said; and how many pages that is of each.
fn reserved_pages_checked(p: &ReadPlans) -> (Vec<u64>, Result<(), ReservedPagesRefused>) {
    let d = &p.deployment;
    let Ok(caches) = caches_of(d, &mut 0) else {
        panic!("every paged fact has the paged form")
    };
    let shape = |units: u64, reserved_pages: u64| StoreShape {
        units: units as u32,
        reserved_pages: reserved_pages as u32,
        parts: 1,
        rows: 1,
        width: 1,
        cells: 1,
        table: None,
        pass_rows: false,
    };
    let stores: Vec<_> = p
        .built
        .stores
        .iter()
        .map(|s| shape(s.units, s.reserved_pages))
        .collect();
    let of: Vec<usize> = p.built.store_of.iter().map(|s| *s as usize).collect();
    assert_eq!(
        of.len(),
        caches.len(),
        "the builder names a store for each cache"
    );
    let pools: Vec<_> = caches
        .into_iter()
        .zip(&of)
        .map(|(c, s)| (c, stores[*s].units))
        .collect();
    let copies: Vec<bool> = p
        .plans
        .iter()
        .map(|o| {
            matches!(
                o.role,
                PlanRole::MovesPages { .. } | PlanRole::MovesState { .. }
            )
        })
        .collect();
    let said = check_reserved_pages::<()>(d, &copies, &pools, &(stores, of), Ghost::assume_new());
    (
        p.built.stores.iter().map(|s| s.reserved_pages).collect(),
        said,
    )
}

/// **No kernel that is served loads a page whatever its list says**: the builder sets none aside,
/// and verified startup finds no such load.
///
/// # Panics
/// A store of `p` sets a page aside, or verified startup refuses what is set aside.
pub fn sets_nothing_aside(p: &ReadPlans) {
    let (fronts, said) = reserved_pages_checked(p);
    assert_eq!(said, Ok(()), "what the stores set aside: {fronts:?}");
    assert!(
        !fronts.is_empty() && fronts.iter().all(|n| *n == 0),
        "{fronts:?}"
    );
}

/// **The builder sets page 0 of just these stores of `p` aside**, `want` in their order, and
/// verified startup takes it. Page 0 is set aside for a kernel that loads its last row for a place
/// that names no row, as FlashMLA's does with its lists.
///
/// # Panics
/// Another store is set aside, or verified startup refuses what is.
#[allow(dead_code, reason = "a program that asks no such target")]
pub fn sets_aside(p: &ReadPlans, want: &[u64]) {
    let (fronts, said) = reserved_pages_checked(p);
    assert_eq!(
        (&fronts[..], said),
        (want, Ok(())),
        "what the stores set aside"
    );
}
