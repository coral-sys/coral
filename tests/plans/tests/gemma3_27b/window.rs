//! **The store of the 52 sliding-window layers**: which kernels read it, and how large it may be.
use super::{PAGES, TWENTY_SEVEN_B};
use coral_gemma3_mi210::kernels;
use coral_kernel_mi210::pools::{pages_in_range32, HEADS_16_8};
use coral_test_plans::libraries::LmLibrary;
use coral_model_gemma3::graph::{Gemma3Window, HALVES};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_ir::refusal::Refusal;
use coral_plan_analysis::int_args::CAUSE_NOT_ARGS_FACT;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::token_step::TokenFamily as _;
use coral_test_plans::gemma3_27b::{placement, plans_of, two_layers, whole, JUDGED};
use coral_test_plans::{config, read};
use std::collections::BTreeMap;

/// **In every step the 52 sliding-window layers run the builds for a store under 2 GiB, and the 10
/// that see the whole chat do not**: their store may end past it.
#[test]
fn the_layers_behind_the_window_alone_run_the_build_for_a_small_store() -> Result<(), String> {
    let p = whole()?;
    let mut steps = 0;
    for built in &p.plans {
        let mut ran = BTreeMap::new();
        for entry in built.kernels.iter().filter(|e| {
            e.contains("/uattn_") || e.contains("/vua_decode_") || e.contains("/prompts_parted")
        }) {
            *ran.entry((entry.contains("_w1024"), entry.contains("_r32")))
                .or_insert(0) += 1;
        }
        if !ran.is_empty() {
            // Each of the two GPUs launches a kernel of its own for its half of the heads.
            assert_eq!(
                ran,
                BTreeMap::from([((true, true), 2 * 52), ((false, false), 2 * 10)])
            );
            steps += 1;
        }
    }
    assert_eq!(steps, 23, "one plan a class");
    Ok(())
}

/// **The window's store ends within 2 GiB, or the plans are refused**: 32,767 pages of 64 KiB are
/// taken and one more is not, by the fact of the kernels that count in 32 bits. The store of the
/// layers that see the whole chat may be larger than that.
#[test]
fn a_window_s_store_past_2_gib_is_refused() -> Result<(), String> {
    let text = two_layers()?;
    let model = read::model(&JUDGED, config(&text)?)?;
    let most = pages_in_range32(&HEADS_16_8) as u64;
    assert_eq!(most, 32_767);
    for (pools, want) in [
        ([most + 2, most], None),
        ([PAGES[0], most + 1], Some(CAUSE_NOT_ARGS_FACT)),
    ] {
        let plans = plans_of(&text, &kernels::text(), pools)?;
        let why = match verify_plan::<LmLibrary>(&model, &plans.deployment).err() {
            None => None,
            Some(Refusal::Failed { cause, .. }) => Some(cause.to_string()),
            Some(other) => Some(format!("{other:?}")),
        };
        assert_eq!(why.as_deref(), want, "{pools:?} pages");
    }
    Ok(())
}

/// Planted: the model with all layers in the one store that keeps every page, from the same
/// kernels. The window's kernels ask for a store that keeps no more than they see, so there is no
/// plan.
#[test]
fn a_model_without_a_store_for_the_window_gets_no_plans() -> Result<(), String> {
    let mut model = Gemma3Window
        .read(config(TWENTY_SEVEN_B)?)
        .map_err(|e| format!("{e:?}"))?;
    model.stores.truncate(1);
    model.regions.iter_mut().for_each(|r| r.store = 0);
    let one_store = coral_plan_schema::planned::Placement {
        pages: vec![PAGES[0]],
        ..placement(PAGES)
    };
    let why = plans_on_gpus(
        &model,
        &Parallelism::of(&[2], &HALVES),
        &kernels::text(),
        &one_store,
    )
    .err()
    .map(|e| format!("{e:?}"));
    let said = "the plan's store does not keep the steps of the kernel's window";
    assert!(why.as_ref().is_some_and(|w| w.contains(said)), "{why:?}");
    Ok(())
}
