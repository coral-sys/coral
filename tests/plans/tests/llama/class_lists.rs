//! The step classes of the plans are the ones that the target's catalog lists: a target hands over
//! a list of its own, short or long, and gets one plan for each class, in its order. The model is
//! the real Llama 3.1 8B on the MI210's kernels, cut to two layers where the list is the test's
//! own.
use crate::plans;
use coral_test_plans::llama::catalog;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_plan_schema::kernel::{BatchBucketListWire, KernelCatalogWire, BatchBucketWire};
use coral_test_plans::llama::{placement, plans_of_text, EIGHT_B};

/// The model's text with `old` in it changed to `new`.
fn text(old: &str, new: &str) -> String {
    let text = EIGHT_B.replace("\"num_hidden_layers\":32", "\"num_hidden_layers\":2");
    let changed = text.replacen(old, new, 1);
    assert!(text != EIGHT_B && (changed != text || old == new), "{old}");
    changed
}

fn build(text: &str, catalog: &KernelCatalogWire, gpus: u64) -> Result<Plans, String> {
    plans_of_text(text, catalog, &placement(gpus))
}

/// The MI210's kernels with one list of classes, (requests, rows) each.
fn listed(devices: u64, list: &[(u64, u64)]) -> KernelCatalogWire {
    let classes = list
        .iter()
        .map(|&(rows, steps)| BatchBucketWire {
            requests: rows,
            tokens: steps,
        })
        .collect();
    KernelCatalogWire {
        batch_buckets: vec![BatchBucketListWire {
            devices,
            buckets: classes,
        }],
        ..catalog()
    }
}

/// The classes of the serving plans, which come first.
fn served<'a>(roles: impl Iterator<Item = &'a PlanRole>) -> Vec<(u64, u64)> {
    roles
        .map_while(|r| {
            if let PlanRole::Serving(c) = r {
                Some((c.requests, c.tokens))
            } else {
                None
            }
        })
        .collect()
}

#[test]
fn a_list_of_two_classes_gives_two_step_plans() -> Result<(), String> {
    // One row and a prompt of many requests; one row and a prompt alone.
    for list in [[(1, 1), (32, 64)], [(1, 1), (1, 384)]] {
        for gpus in [1, 2] {
            let p = build(&text("", ""), &listed(gpus, &list), gpus)?;
            assert_eq!(served(p.plans.iter().map(|p| &p.role)), list, "{gpus} GPUs");
        }
    }
    Ok(())
}

/// The MI210's own lists, whole and in order: the plans' numbers follow them.
#[test]
fn the_served_plans_are_the_mi210s_lists() -> Result<(), String> {
    for (gpus, n) in [(1, 31), (2, 33)] {
        let all = catalog();
        let list: Vec<_> = all
            .classes_on(gpus)
            .ok_or("no list")?
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect();
        assert_eq!(list.len(), n);
        assert_eq!(
            served(plans(gpus)?.plans.iter().map(|p| &p.role)),
            list,
            "{gpus} GPUs"
        );
    }
    Ok(())
}

/// One GPU's list never stands in for two GPUs, nor two GPUs' for one.
#[test]
fn a_list_of_another_number_of_gpus_is_not_taken() {
    for (has, asked) in [(1, 2), (2, 1)] {
        let why = build(&text("", ""), &listed(has, &[(1, 1), (32, 64)]), asked)
            .err()
            .expect("refused");
        assert!(
            why.contains(&format!(
                "NoClasses {{ device_kind: \"hip:gfx90a:64\", devices: {asked} }}"
            )),
            "{why}"
        );
    }
}

/// A size that the kernels are not cut for is refused with its place in the list: the list alone
/// gives no plan.
#[test]
fn a_class_that_no_kernel_serves_is_refused_by_its_place() {
    let why = build(&text("", ""), &listed(1, &[(1, 1), (32, 640)]), 1)
        .err()
        .expect("refused");
    assert!(
        why.contains("Select { class: 1,") && why.contains("tokens: 640"),
        "{why}"
    );
}

/// The list names no number format and no model. With it present, both are still refused by name:
/// FP8 as a key that nothing reads, another family by its kind, and a Llama of another width by the
/// first node that no kernel covers.
#[test]
fn fp8_and_other_models_are_refused_beside_a_list() {
    let refused = |old: &str, new: &str| {
        build(&text(old, new), &catalog(), 1)
            .err()
            .expect("refused")
    };
    let fp8 = refused(
        "\"model_type\"",
        "\"quantization_config\":{\"quant_method\":\"fp8\"},\"model_type\"",
    );
    assert!(fp8.contains("quantization_config"), "{fp8}");
    let qwen = refused("\"model_type\":\"llama\"", "\"model_type\":\"qwen3\"");
    assert!(
        qwen.contains("Unsupported(\"model_type\", Text(\"qwen3\"))"),
        "{qwen}"
    );
    let wide = refused("\"intermediate_size\":14336", "\"intermediate_size\":16384");
    assert!(
        wide.contains("Select { class: 0,") && wide.contains("Uncovered") && wide.contains("16384"),
        "{wide}"
    );
}
