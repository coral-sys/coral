//! The plans of DeepSeek-V4's own target on the mesh, as a start without options has them, for the
//! programs that ask them: both step sizes, the three stores with the pages that a start counts.
use crate::v4_eight_stand_ins::whole_steps;
use coral_deepseek4_tpu::{catalog, plans, tpu_deepseek4, MODEL, PAGES};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::Plans;
use coral_server_startup::{Application, Options};
use coral_test_plans::config;
use coral_test_plans::v4_slice::{cut, SliceForm};

/// The published configuration: 43 layers.
const FLASH: &str = include_str!("../../../../std/models/configs/deepseek_v4_flash.config.json");

const TARGET: Application = tpu_deepseek4();

/// Which plans are asked.
#[derive(Clone, Copy)]
pub struct Of {
    /// All 43 layers, or one of each kind.
    pub whole: bool,
    /// Each step merged as far as it goes.
    pub merged: bool,
}

/// The model with all layers, or with one of each kind.
pub fn model(whole: bool) -> TokenModel {
    let small = cut(SliceForm::AsStored).expect("the published file");
    let text = if whole { FLASH } else { &small };
    let read = MODEL.read(config(text).expect("JSON"));
    read.unwrap_or_else(|e| panic!("{e:?}"))
}

/// Where a start of the target puts its plans, with the pages that it counts.
fn placed() -> Placement {
    let options = Options::default();
    let sizing = TARGET.sizing(FLASH.as_bytes(), &options, None);
    let sizing = sizing.unwrap_or_else(|e| panic!("no sizes: {e}"));
    let at = sizing.placement(PAGES[0], false);
    at.unwrap_or_else(|e| panic!("no place: {e}"))
}

/// The plans, a unit an operator or merged, each merged unit under a digest of no program.
pub fn built(m: &TokenModel, of: Of) -> Plans {
    let p = plans(m, &catalog(), &placed()).unwrap_or_else(|e| panic!("{e}"));
    if of.merged {
        whole_steps(p).plans
    } else {
        p
    }
}
