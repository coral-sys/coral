//! **Gemma 3 27B on the mesh's own contracts**: the model, and its plans with a unit an operator.
use coral_gemma3_tpu::{kernels_of, FedGemma, KIND, PAGES, PAGE_ROWS, PARTS, REQUESTS, STEP_SIZES};
use coral_kernel_tpu::catalog::{HeadChoice, TARGET_V6E};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::Plans;
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;

pub(crate) fn model() -> TokenModel {
    let read = config(TWENTY_SEVEN_B).expect("a config");
    FedGemma.read(read).unwrap_or_else(|e| panic!("{e:?}"))
}

#[allow(dead_code, reason = "each target asks for its own step sizes")]
pub(crate) fn plans(model: &TokenModel) -> Plans {
    plans_of(model, STEP_SIZES)
}

/// The plans that have the step sizes `sizes` alone, for as many requests as the target has, with
/// the sampler.
#[allow(dead_code, reason = "some targets ask for either head")]
pub(crate) fn plans_of(model: &TokenModel, sizes: &[BatchBucketWire]) -> Plans {
    plans_by(HeadChoice::Sampled, model, sizes)
}

/// The same with the head `choice`.
pub(crate) fn plans_by(choice: HeadChoice, model: &TokenModel, sizes: &[BatchBucketWire]) -> Plans {
    let kernels = kernels_of(sizes);
    let at = Placement {
        device_kind: TARGET_V6E.into(),
        backend: KIND.target().into(),
        devices: vec![1; PARTS],
        rows_per_page: PAGE_ROWS,
        pages: PAGES.to_vec(),
        slots: REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    coral_gemma3_tpu::plans_that_choose(choice, model, &kernels, &at)
        .unwrap_or_else(|e| panic!("{e}"))
}
