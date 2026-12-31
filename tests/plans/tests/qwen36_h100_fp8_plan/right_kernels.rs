//! **Each kernel of the FP8 products, of the experts and of the norm is right wherever the card's
//! list says so**, also where the servers take another: a plan with it is one that the plan
//! verifier takes. So which of them runs is a matter of speed, and an application says it
//! (`coral_qwen36_h100_fp8::kernels`).
use super::other_places::four_layers;
use coral_qwen36_h100_kernels::fp8 as fp8_catalog;
use coral_kernel_h100::places::{
    FP8_EXPERTS, FP8_NORM, FP8_PRODUCT_IN_2, FP8_PRODUCT_IN_3, FP8_PRODUCT_OUT,
};
use coral_model_qwen36::Qwen36Fp8;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::family::{BatchBucketRange, KernelChoice, KernelApplicability, Runs};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_qwen36_h100_fp8::kernels::PREFERENCES_WITH_DRAFTS;
use coral_test_plans::libraries::Fp8Library;
use coral_test_plans::qwen36_h100::{fp8_plans_of, PAGES};
use coral_test_plans::{config, read};

const fn size(rows: u64, steps: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: steps,
    }
}

/// Between them every kernel is asked at a size far under its own and at one far over it.
const SIZES: [BatchBucketWire; 5] = [
    size(1, 1),
    size(8, 8),
    size(32, 32),
    size(32, 512),
    size(32, 4_096),
];

/// The most kernels of one of the families.
const MOST: usize = 8;

/// The plans with the kernel of the number `nth` of each family at every size where it is right,
/// beginning again behind the last one.
#[test]
fn each_kernel_is_right_where_another_runs() -> Result<(), String> {
    let families: [&[KernelApplicability]; 5] = [
        &FP8_PRODUCT_IN_2.kernels,
        &FP8_PRODUCT_IN_3.kernels,
        &FP8_PRODUCT_OUT.kernels,
        &FP8_EXPERTS.kernels,
        &FP8_NORM.kernels,
    ];
    assert_eq!(families.iter().map(|f| f.len()).max(), Some(MOST));
    let text = four_layers()?;
    let model = read::model(&Qwen36Fp8, config(&text)?)?;
    std::thread::scope(|s| {
        let asked: Vec<_> = (0..MOST)
            .map(|nth| {
                let (text, model) = (&text, &model);
                s.spawn(move || {
                    let own = families.map(|f| (f[nth % f.len()].name, BatchBucketRange::ANY));
                    let choice = KernelChoice {
                        classes: &SIZES,
                        preferences: &[&own[..], PREFERENCES_WITH_DRAFTS].concat(),
                    };
                    for of in families {
                        let k = nth % of.len();
                        for at in SIZES.iter().filter(|at| of[k].is_supported(**at)) {
                            assert!(
                                matches!(choice.runs(of, *at), Runs::One(runs, _) if runs == k)
                            );
                        }
                    }
                    let plans = fp8_plans_of(text, &fp8_catalog::catalog_for(choice), PAGES)
                        .map_err(|e| format!("{own:?}: {e}"))?;
                    assert!(plans.deployment.plans.len() >= SIZES.len());
                    match verify_plan::<Fp8Library>(model, &plans.deployment) {
                        Ok(_) => Ok(()),
                        Err(why) => Err(format!("{own:?}: {why:?}")),
                    }
                })
            })
            .collect();
        asked
            .into_iter()
            .try_for_each(|t| t.join().map_err(|_| "a thread stopped".to_string())?)
    })
}
