//! **The page pool, an allocation a layer**, on the real Llama 3.1 8B plans: its regions count
//! together, and a kernel launched with a page stride that is not its views' is not the declared
//! one.
use crate::plans;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::Llama31;
use coral_plan_ir::data::{ArgData, DeploymentData};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::declared::not_as_declared;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_test_plans::start::check_placement;
use coral_test_plans::config;
use coral_test_plans::llama::{pages, EIGHT_B};
use coral_test_plans::{made_up, read};

/// The pool's 32 regions count together: a limit that every region alone fits under refuses the
/// plans. The count is the engine's own of the memory that it takes, and pinned, in bytes: a region
/// counted twice, or not, would move it. An empty buffer counts as one byte, for the engine asks a
/// GPU for no less.
#[test]
fn the_layers_of_the_pool_count_together() -> Result<(), String> {
    const LIMIT: u64 = 66_000_000_000;
    let mut wrong = vec![];
    for (gpus, dev, region, bytes) in [
        (1, 1, u64::from(pages(1)) * 65_536, 60_446_787_589),
        (2, 1, u64::from(pages(2)) * 32_768, 60_091_265_921),
        (2, 2, u64::from(pages(2)) * 32_768, 60_091_264_641),
    ] {
        let built = &plans(gpus)?.built;
        let sizing = [pages(gpus).into(), 0, 0, 0, 32];
        let all = check_placement(built, &sizing, dev, LIMIT)?;
        let (homes, _) =
            place_allocation_ranges(&plans(gpus)?.deployment).map_err(|e| format!("{e:?}"))?;
        let engine: u64 = homes
            .iter()
            .filter(|h| h.device == dev)
            .map(|h| h.size)
            .sum();
        if (all.bytes, engine) != (bytes, bytes) {
            wrong.push(format!(
                "{gpus} GPU(s), device {dev}: counted {}, the engine takes {engine}, and {bytes} is pinned",
                all.bytes
            ));
        }
        let pool = format!("KV pages {:.2} GB", (32 * region) as f64 / 1e9);
        assert!(all.report[0].contains(&pool), "{pool}: {}", all.report[0]);
        let limit = all.bytes - 31 * region;
        assert!(limit > region);
        let why = check_placement(built, &sizing, dev, limit)
            .expect_err("the layers together pass the limit");
        assert!(why.contains(&format!("need {} bytes", all.bytes)), "{why}");
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    Ok(())
}

/// **Control: a page stride word that is not the views'**, in every KV write. The plan verifier
/// does not compare a launch's words with its views, and accepts the plan; the contract is not the
/// declared one.
#[test]
fn a_kv_write_with_another_page_stride_is_not_as_declared() -> Result<(), String> {
    let right = &plans(1)?.deployment;
    let origins = origins_of(made_up::origins(right)?);
    let mut d = right.clone();
    let mut changed = 0;
    for l in d
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.launches)
    {
        // The one kernel of 14 words is the KV write; its word 7 is the page stride.
        if let (14, Some(ArgData::Scalar { value, .. })) = (l.args.len(), l.args.get_mut(7)) {
            assert_eq!(value.linear.constant, 32_768);
            value.linear.constant *= 32;
            changed += 1;
        }
    }
    assert!(changed > 0, "no KV write");
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    verify_plan::<LmLibrary>(&model, &d)
        .map_err(|e| format!("the plan verifier reads the views: {e:?}"))?;
    let says = |d: &DeploymentData| {
        verify_deployment::<LmLibrary<made_up::Kernels>>(&model, d, &origins).err()
    };
    // The plans as they are are accepted.
    assert_eq!(says(right), None);
    let why = says(&d);
    let by = matches!(&why, Some(Refusal::Failed { rule: Rule::KernelDeclared, cause, .. }) if *cause == not_as_declared());
    assert!(by, "a wrong stride word: {why:?}");
    Ok(())
}
