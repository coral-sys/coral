//! **The plans of DeepSeek-V2-Lite over eight ranks**, those of the target `tpu-deepseek2`, each a
//! chip of the one device, at the published sizes and with all 27 layers, for all step sizes, with
//! load and updates. Every operator is one of the mesh's own programs over all ranks; one without a
//! program gives no plan.
use coral_deepseek2_tpu::{both_choices, plans_choosing, OnMesh};
pub use coral_deepseek2_tpu::{MAX_PAGES, PAGE_ROWS, PARTS as RANKS};
use coral_kernel_tpu::catalog::{catalog_dealt, HeadChoice, TARGET_V6E};
use coral_kernel_tpu::pools::dealt::REQUESTS;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::Plans;
use coral_test_plans::{config, deepseek::LITE};

pub fn model() -> TokenModel {
    let read = config(LITE).expect("a config");
    OnMesh.read(read).unwrap_or_else(|e| panic!("{e:?}"))
}

/// The eight ranks on the one device.
pub fn at_mesh() -> Placement {
    Placement {
        device_kind: TARGET_V6E.into(),
        backend: "tpu:v6e".into(),
        devices: vec![1; RANKS],
        rows_per_page: PAGE_ROWS,
        pages: vec![MAX_PAGES],
        slots: REQUESTS as u64,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    }
}

/// The plans, a unit an operator, from the mesh's own contracts over all ranks: those for any
/// request, whose head is the sampler.
pub fn plans(m: &TokenModel) -> Plans {
    plans_of(HeadChoice::Sampled, m)
}

/// Those whose head makes the choice `choice`.
pub fn plans_of(choice: HeadChoice, m: &TokenModel) -> Plans {
    plans_choosing(choice, m, &catalog_dealt(), &at_mesh())
        .unwrap_or_else(|e| panic!("no plans: {e}"))
}

/// They, and behind them their twins for steps in which nobody draws, as a start makes them.
pub fn with_twins(m: &TokenModel) -> Plans {
    both_choices(m, &catalog_dealt(), &at_mesh()).unwrap_or_else(|e| panic!("no plans: {e}"))
}
