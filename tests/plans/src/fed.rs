//! **The models beside Llama whose steps may take their token from the step before on the device**
//! ([`TokenModel::fed`]): the published sizes, on the cards and with the kernels that their targets
//! name, a plan for every class. No server runs them.
use crate::config;
use crate::gemma3_27b::TWENTY_SEVEN_B;
use crate::qwen36_h100::{PUBLISHED, PUBLISHED_FP8};
use coral_model_deepseek2::graph::SHARED_HALVES;
use coral_model_deepseek2::{DeepSeek, DeepSeekModel};
use coral_model_gemma3::graph::{Gemma3Window, HALVES};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::Plans;
use coral_model_qwen36::{Qwen36, Qwen36Fp8};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};

/// The published settings of DeepSeek-V2-Lite that Coral reads (`std/models/configs/README.md`).
const DEEPSEEK_V2_LITE_CONFIG: &str =
    include_str!("../../../std/models/configs/deepseek_v2_lite.config.json");

/// One of the models.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fed {
    /// DeepSeek-V2-Lite on one H100.
    DeepSeek,
    /// Qwen3.6-35B-A3B's 16-bit checkpoint on one H100.
    Qwen36,
    /// Its FP8 checkpoint there.
    Qwen36Fp8,
    /// Gemma 3 27B on two MI210s.
    Gemma3,
}

impl Fed {
    /// How many cards it runs on.
    #[must_use]
    pub fn gpus(self) -> u64 {
        if self == Fed::Gemma3 {
            2
        } else {
            1
        }
    }

    /// The model as its published `config.json` is read, and with the edge where `feed`.
    ///
    /// # Errors
    /// What its reader refuses, and what [`TokenModel::fed`] does.
    pub fn model(self, feed: bool) -> Result<TokenModel, String> {
        let (family, text): (&dyn TokenFamily, _) = match self {
            Fed::DeepSeek => (&DeepSeek, DEEPSEEK_V2_LITE_CONFIG),
            Fed::Qwen36 => (&Qwen36, PUBLISHED),
            Fed::Qwen36Fp8 => (&Qwen36Fp8, PUBLISHED_FP8),
            Fed::Gemma3 => (&Gemma3Window, TWENTY_SEVEN_B),
        };
        let model = family.read(config(text)?).map_err(|e| format!("{e:?}"))?;
        if feed {
            model.fed()
        } else {
            Ok(model)
        }
    }

    /// The plans of `model` from the kernels of `catalog`.
    ///
    /// # Errors
    /// What the plan builder refuses.
    pub fn plans(self, model: &TokenModel, catalog: &KernelCatalogWire) -> Result<Plans, String> {
        match self {
            Fed::DeepSeek => {
                // The shared experts are numbered in the model as it is read. The token that is fed
                // is one node more, in front of all that compute.
                let more = (model.graph.nodes.len() - self.model(false)?.graph.nodes.len()) as u64;
                let shared: Vec<_> =
                    DeepSeekModel::shared_experts(config(DEEPSEEK_V2_LITE_CONFIG)?)?
                        .iter()
                        .map(|n| NodeIxWire(n.0 + more))
                        .collect();
                let halves = Parallelism::in_halves(&SHARED_HALVES, &shared);
                plans_on_gpus(model, &halves, catalog, &crate::h100::placement(4_096))
            }
            Fed::Qwen36 | Fed::Qwen36Fp8 => plans_on_gpus(
                model,
                &Parallelism::ONE,
                catalog,
                &crate::qwen36_h100::placement(crate::qwen36_h100::PAGES),
            ),
            Fed::Gemma3 => plans_on_gpus(
                model,
                &Parallelism::of(&[2], &HALVES),
                catalog,
                &crate::gemma3_27b::placement(crate::gemma3_27b::PAGES),
            ),
        }
        .map_err(|e| format!("plan builder: {e:?}"))
    }
}
