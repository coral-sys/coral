//! The homes of the real Llama 3.1 8B serving deployments, on one MI210 and on two, through the
//! session's check at open. That the plan verifier accepts what each served target plans is asked
//! by `tests/served/declared_kernels.rs`, through `verify_deployment`, which runs the whole of
//! `verify_plan`.
use coral_runtime_execution::session::homes::kept::check_kept_allocation_ranges;
use coral_runtime_execution::session::homes::pools::PoolRefused;
use crate::names::ranges_at_open;
use coral_test_plans::homes::{homes_named, pools_checked, shared_allocation_ranges};
use coral_test_plans::llama::{pages, plans};

/// Each kept or weight allocation has one home across the plans of either deployment (the session's
/// check at open).
#[test]
fn the_kept_and_weight_allocations_take_one_home_each() -> Result<(), String> {
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        let of = shared_allocation_ranges(d);
        assert_eq!(
            check_kept_allocation_ranges(d, &of, homes_named(&of)),
            Ok(()),
            "{gpus} GPU(s)"
        );
        assert_eq!(ranges_at_open(d).err(), None, "{gpus} GPU(s)");
    }
    Ok(())
}

/// The pool of [`pages`] pages holds the keys and values of every layer in each of them, and no
/// page more (the session's check at open).
#[test]
fn the_pool_holds_its_pages_and_no_more() -> Result<(), String> {
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        let n = pages(gpus);
        // The keys and the values of 32 layers, on each GPU.
        assert_eq!(
            pools_checked(d, n),
            (64 * gpus as usize, Ok(())),
            "{gpus} GPU(s)"
        );
        assert!(
            matches!(pools_checked(d, n + 1).1, Err(PoolRefused::Short { plan: 0, cache: 0, units, .. }) if units == n + 1),
            "{gpus} GPU(s)"
        );
    }
    Ok(())
}
