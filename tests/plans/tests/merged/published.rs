//! The models at their published sizes in the CPU's contracts, whose numbers are of 32 bits: Qwen
//! 3.6 on one device, and Llama 3.1 8B on several ranks of one device. Nothing of them runs.
use crate::ranks::{kernels, one_row_a_device, placement};
use coral_cpu_kernels::catalog_for;
use coral_model_llama31::{tp2::HALVES, Llama31};
use coral_model_qwen36::Qwen36;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::Plans;
use coral_test_plans::{config, llama, qwen36, qwen36_h100};

/// A step in which every row gives a token, and one in which some do not.
pub(crate) const SIZES: [BatchBucketWire; 2] = [
    BatchBucketWire {
        requests: 32,
        tokens: 32,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 512,
    },
];

/// Qwen3.6-35B-A3B at its published sizes, in the CPU's contracts: its numbers are of 32 bits, and
/// its page tables of requests of 64 rows.
pub(crate) fn published_qwen36() -> (TokenModel, Plans) {
    let text = qwen36_h100::PUBLISHED.replace("bfloat16", "float32");
    let m = Qwen36.read(config(&text).expect("json"));
    let m = m.unwrap_or_else(|e| panic!("{e:?}"));
    let at = Placement {
        rows_per_page: 16,
        pages: vec![16_384],
        slots: 32,
        ..qwen36::placement()
    };
    let plans = plans_on_gpus(&m, &Parallelism::ONE, &catalog_for(&SIZES), &at);
    let plans = plans.unwrap_or_else(|e| panic!("no plans: {e:?}"));
    (m, plans)
}

/// Llama 3.1 8B at its published sizes on `ranks` ranks of one device.
pub(crate) fn published_llama(ranks: u64) -> (TokenModel, Plans) {
    let text = llama::EIGHT_B.replace("bfloat16", "float32");
    let model = Llama31.read(config(&text).expect("json"));
    let model = model.unwrap_or_else(|e| panic!("{e:?}"));
    let parts = [ranks as usize];
    let on = Parallelism::of(&parts, &HALVES);
    let at = placement(vec![1; ranks as usize], 16, 16_384);
    let plans = plans_on_gpus(&model, &on, &kernels(ranks, &SIZES), &at);
    let mut plans = plans.unwrap_or_else(|e| panic!("no plans: {e:?}"));
    one_row_a_device(&mut plans);
    (model, plans)
}
