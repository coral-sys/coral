//! **A model with a drafter from another checkpoint, as a target takes it**
//! ([`WithTrainedDrafter`]), one form for every model whose crate has such a pair
//! ([`ProposerInTwo`]). No token that a client gets is computed by the drafter.
use crate::plan::halves::with_parts_for;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{
    with_more_steps, MadeTable, Proposer, ProposerInTwo, TokenFamily, TokenModel, PROPOSER_PREFIX,
};

/// **The model `M` and its drafter on `cards` GPUs.**
#[derive(Clone, Copy, Debug)]
pub struct WithTrainedDrafter<M> {
    /// The model.
    pub model: M,
    /// Reads both from the served configuration, for a drafter that attends to so many of its last
    /// positions.
    pub read: fn(&mut ConfigReader, u64) -> Result<ProposerInTwo, ModelError>,
    /// Makes the drafter's table of angles.
    pub angles: fn(&mut ConfigReader, u64) -> Result<MadeTable, String>,
    /// How many of its last positions the drafter attends to.
    pub window: u64,
    /// The most draft tokens of a request in one plan invocation.
    pub draft_tokens: u64,
    /// The number of GPUs. Each has its part of the drafter's weights, as of the model's.
    pub cards: u64,
    /// How several GPUs share the operators of both.
    pub how: &'static [DeviceOpSplit],
}

fn refused(why: String) -> ModelError {
    ModelError::Unsupported(why, ConfigValue::Null)
}

impl<M> WithTrainedDrafter<M> {
    /// The model of `source`, whose rule takes this many draft tokens, and its drafter.
    ///
    /// # Errors
    /// What either refuses, a checkpoint without such a drafter, a key that neither of the two
    /// reads, and a drafter that these GPUs cannot share.
    pub fn both(&self, source: &ConfigReader) -> Result<(TokenModel, Proposer), ModelError> {
        let mut source = source.clone();
        let read = (self.read)(&mut source, self.window)?;
        source.finish()?;
        let (model, drafter) = read.joined().map_err(refused)?;
        let mut model = with_parts_for(model, &drafter, self.how, self.cards).map_err(refused)?;
        model.reference = with_more_steps(model.reference, self.draft_tokens).map_err(refused)?;
        Ok((model, drafter))
    }
}

impl<M: TokenFamily> ModelSpec for WithTrainedDrafter<M> {
    fn name(&self) -> &'static str {
        self.model.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.model.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        let reference = self.both(config)?.0.reference;
        // Marks as read what was read of the configuration.
        (self.read)(config, self.window)?;
        Ok(reference)
    }
}

impl<M: TokenFamily> TokenFamily for WithTrainedDrafter<M> {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        Ok(self.both(&source)?.0)
    }

    /// The model's tables, and the drafter's angles.
    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        let angles = (self.angles)(&mut source.clone(), self.window)?;
        let mut all = self.model.tables(source.without(PROPOSER_PREFIX))?;
        all.push(angles);
        Ok(all)
    }
}
