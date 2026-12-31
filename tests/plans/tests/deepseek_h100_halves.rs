//! **DeepSeek-V2-Lite's plans on one H100 with the shared experts as two more of the routed ones**:
//! which kernels they launch, and that the plan check takes them.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_test_plans::libraries::H100LmLibrary as LmLibrary;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::kernel::{BatchBucketListWire, BatchBucketWire};
use coral_test_plans::deepseek::{reference_at, LITE};
use coral_test_plans::deepseek_h100::{plans_in_halves, PAGES};

/// The plans for `sizes`, or for the server's own, and the plan check's word on them.
fn check(sizes: Option<BatchBucketWire>) {
    let mut catalog = (H100_DEEPSEEK.catalog)();
    if let Some(size) = sizes {
        catalog.batch_buckets = vec![BatchBucketListWire {
            devices: 1,
            buckets: vec![size],
        }];
    }
    let plans =
        plans_in_halves(&catalog, PAGES).unwrap_or_else(|e| panic!("{sizes:?}: no plans: {e}"));
    let serving = catalog.classes_on(1).expect("a list for one GPU").len();
    for plan in &plans.plans[..serving] {
        let of = |what: &str| plan.kernels.iter().filter(|k| k.contains(what)).count();
        // With the choice in the same unit where a step has 2 to 128 rows.
        let experts = [of("/halved_experts"), of("/routed_experts")];
        assert!(
            [[26, 0], [0, 26]].contains(&experts),
            "one unit a layer with experts, of {:?}",
            plan.kernels
        );
        assert_eq!(
            of("shared"),
            0,
            "a kernel of the whole shared experts is left"
        );
    }
    let config = coral_test_plans::config(LITE).expect("the configuration");
    let model = model_of(reference_at(config).expect("the model").data);
    assert_eq!(
        verify_plan::<LmLibrary>(&model, &plans.deployment)
            .err()
            .map(|e| format!("{e:?}")),
        None
    );
}

#[test]
fn verify_plan_accepts_each_size_alone() {
    for (rows, steps) in [
        (1, 1),
        (2, 2),
        (3, 3),
        (8, 8),
        (16, 16),
        (24, 24),
        (32, 32),
        (32, 256),
        (32, 512),
        (32, 1024),
        (32, 2048),
    ] {
        check(Some(BatchBucketWire {
            requests: rows,
            tokens: steps,
        }));
    }
}

/// All sizes that the server has: they share one split of the graph and one place of every weight.
#[test]
fn verify_plan_accepts_all_sizes_together() {
    check(None);
}
