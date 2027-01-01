//! **The model as the mesh runs it** ([`OnMesh`]): the graph and the tables are those of
//! coral-model-deepseek2, in the form that looks its cosines and sines up, and a step may take its
//! token on the chips from the step before ([`TokenModel::fed`]), so that it can be on its way
//! before the host has read that one's words. A position of the pool takes more room than its
//! latent and its turned key, since the attention's program reads the pool in tiles, so the room is
//! the kernel's.
use coral_kernel_tpu::pools::dealt::{MAX_LEN, POOL};
use coral_model_deepseek2::DeepSeekByTable;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{MadeTable, TokenFamily, TokenModel};

/// The model with a table of angles for every position that a text may have on the mesh.
const BY_TABLE: DeepSeekByTable = DeepSeekByTable {
    positions: MAX_LEN as u64,
};

/// DeepSeek-V2 with that edge, whose positions take the bytes of a row of [`POOL`].
pub struct OnMesh;

impl ModelSpec for OnMesh {
    fn name(&self) -> &'static str {
        BY_TABLE.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        BY_TABLE.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        BY_TABLE.reference(config)
    }
}

impl TokenFamily for OnMesh {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        let fed = BY_TABLE.read(source)?.fed();
        let mut m = fed.map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))?;
        for r in &mut m.regions {
            r.cell_bytes = (POOL.PAGE_BYTES / POOL.PAGE) as u64;
        }
        Ok(m)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        BY_TABLE.tables(source)
    }
}
