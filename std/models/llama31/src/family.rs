//! **What a serving target needs of a Llama 3.1 checkpoint**: its `config.json` gives the reference
//! graph and rows, and the rotary table's shape and words ([`Lm`]). [`TokenFamily`] hands them to a
//! target, which names a device, a kernel catalog and how the plans are made. A `model_type` that
//! this crate does not read is refused by name.
use crate::{Config, Llama31, Model, ROPE_TABLE};
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::rope::made_table;
use coral_plan_schema::token_step::{MadeTable, TokenFamily, TokenModel};

/// **Llama 3.1 as a server takes it.**
impl TokenFamily for Llama31 {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        let lm = open(source)?;
        Ok(lm.model.token_model(lm.reference()?))
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        let t = open(source)
            .map_err(|e| format!("config.json: {e:?}"))?
            .rope_table();
        Ok(vec![made_table(t.name, &t.words)?])
    }
}

/// A model read from its checkpoint's `config.json`.
pub struct Lm {
    source: ConfigReader,
    config: Config,
    model: Model,
}

/// The rotary table that a served checkpoint has beside its weights, as one tensor in a file of its
/// own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RopeTableShape {
    /// The tensor's name in the file.
    pub name: &'static str,
    /// Its dtype text: `BF16` or `F32`, the model's format.
    pub dtype: &'static str,
    /// Positions, then entries a position.
    pub shape: [u64; 2],
    /// The words of `coral/rope-cos` the table is made and checked by (`coral_plan_schema::rope`),
    /// the positions first.
    pub words: Vec<u64>,
}

/// Reads the model that `source` describes. Refused: a `model_type` that is not Llama's, by name,
/// and whatever [`Llama31`] refuses, including any key that no part of the model reads.
pub fn open(mut source: ConfigReader) -> Result<Lm, ModelError> {
    match source.get("model_type") {
        Some(ConfigValue::Text(t)) if Llama31.model_types().contains(&t.as_str()) => {}
        Some(v) => return Err(ModelError::Unsupported("model_type".into(), v.clone())),
        None => return Err(ModelError::Missing("model_type".into())),
    }
    reference_of(&Llama31, &mut source)?;
    let config = Config::read(&mut source)?;
    let model =
        Model::new(config.clone()).map_err(|e| ModelError::Unsupported(e, ConfigValue::Null))?;
    Ok(Lm {
        source,
        config,
        model,
    })
}

impl Lm {
    /// The reference graph, its op and decode rows, and the codec specs of its weights and leaves.
    pub fn reference(&self) -> Result<ReferenceModelWire, ModelError> {
        reference_of(&Llama31, &mut self.source.clone())
    }

    /// The rotary table the checkpoint must carry: every position of the context.
    pub fn rope_table(&self) -> RopeTableShape {
        let c = &self.config;
        let mut words = c.rope_attributes();
        words[0] = c.max_context_tokens;
        let dtype = if c.format == 0 { "BF16" } else { "F32" };
        RopeTableShape {
            name: ROPE_TABLE,
            dtype,
            shape: [c.max_context_tokens, c.head_dim()],
            words,
        }
    }
}

#[cfg(test)]
mod tests;
