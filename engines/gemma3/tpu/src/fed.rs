//! **Gemma 3 whose step takes its token from the step before, on the chips** ([`FedGemma`]), so
//! that a step may be on its way before the host has read the last one's words.
use coral_model_gemma3::graph::Gemma3Window;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{MadeTable, TokenFamily, TokenModel};

/// The model with that edge. Everything else is [`Gemma3Window`]'s.
pub struct FedGemma;

impl ModelSpec for FedGemma {
    fn name(&self) -> &'static str {
        Gemma3Window.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        Gemma3Window.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        Gemma3Window.reference(config)
    }
}

impl TokenFamily for FedGemma {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        let fed = Gemma3Window.read(source)?.fed();
        fed.map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Gemma3Window.tables(source)
    }
}
