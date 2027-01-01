//! **DeepSeek-V4 whose step takes its token from the step before, on the chips**
//! ([`FedDeepSeek4`]), so that a step may be on its way before the host has read the last one's
//! words. A server that has one step under way runs the same programs: then the host has every
//! word.
use coral_model_deepseek4::graph::DeepSeek4;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{MadeTable, TokenFamily, TokenModel};

/// This model with that edge. Everything else is its own.
pub struct FedDeepSeek4(pub(crate) DeepSeek4);

impl ModelSpec for FedDeepSeek4 {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.0.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        self.0.reference(config)
    }
}

impl TokenFamily for FedDeepSeek4 {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        let fed = self.0.read(source)?.fed();
        fed.map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        self.0.tables(source)
    }
}
