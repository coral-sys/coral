//! **A model whose server tries draft tokens** ([`WithDraftTokens`]). The graph, the weights and
//! the token rule are the model's own. Only the rule's row differs: it says that a request may have
//! several tokens in a step.
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{
    with_more_steps, Fp8WeightCopy, MadeTable, TokenFamily, TokenModel,
};

fn refused(why: String) -> ModelError {
    ModelError::Unsupported(why, ConfigValue::Null)
}

/// Model `M` with up to the given number of draft tokens after a request's last token in a step.
#[derive(Clone, Copy, Debug)]
pub struct WithDraftTokens<M>(pub M, pub u64);

impl<M: ModelSpec> ModelSpec for WithDraftTokens<M> {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.0.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        let reference = self.0.reference(config)?;
        with_more_steps(reference, self.1).map_err(refused)
    }
}

impl<M: TokenFamily> TokenFamily for WithDraftTokens<M> {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        let mut m = self.0.read(source)?;
        m.reference = with_more_steps(m.reference, self.1).map_err(refused)?;
        Ok(m)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        self.0.tables(source)
    }

    fn coded_copies(&self, source: ConfigReader) -> Result<Vec<Fp8WeightCopy>, String> {
        self.0.coded_copies(source)
    }

    fn coded(&self, copy: &Fp8WeightCopy, bf16: &[u8]) -> Result<[MadeTable; 2], String> {
        self.0.coded(copy, bf16)
    }
}
