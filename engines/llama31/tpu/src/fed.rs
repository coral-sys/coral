//! **Llama 3.1 whose step takes its token from the step before, on the chips** ([`FedLlama`]), so
//! that a step may be on its way before the host has read the last one's words.
use coral_model_llama31::Llama31;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{MadeTable, TokenFamily, TokenModel};

/// The model with that edge. Everything else is [`Llama31`]'s.
pub(crate) struct FedLlama;

impl ModelSpec for FedLlama {
    fn name(&self) -> &'static str {
        Llama31.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        Llama31.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        Llama31.reference(config)
    }
}

impl TokenFamily for FedLlama {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        let fed = Llama31.read(source)?.fed();
        fed.map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Llama31.tables(source)
    }
}
