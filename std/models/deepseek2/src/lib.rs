//! DeepSeek-V2's language model, in the form of DeepSeek-V2-Lite. Plain Rust: the reference graph
//! is the model's specification, read against the authors' code and tested against their forward,
//! not proved.
#![forbid(unsafe_code)]

pub mod config;
pub mod graph;
pub mod ranks;
pub mod with_drafter;

pub use config::{Angles, DeepSeekConfig};
pub use graph::{DeepSeek, DeepSeekByTable, DeepSeekModel};

use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::rope::{check_yarn_frequencies, made_yarn_table, yarn_frequencies};
use coral_plan_schema::token_step::{
    MadeTable, PromptForm, RegionWire, StoreWire, TokenFamily, TokenModel, ROPE_TABLE,
};
use graph::FREQUENCIES;

/// **DeepSeek-V2 as a server takes it.** A layer keeps the latent and the rotated key part of every
/// token in pages, and nothing else outlives a step. So a prompt can be processed in pieces, and
/// requests with a common prefix share its pages.
impl TokenFamily for DeepSeek {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        // This refuses a key that nobody reads.
        reference_of(self, &mut source.clone())?;
        served(DeepSeekConfig::read(&mut source)?)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Ok(vec![read_whole(source)?.frequencies()?])
    }
}

/// The same with the table of angles as the one file beside the checkpoint.
impl TokenFamily for DeepSeekByTable {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        reference_of(self, &mut source.clone())?;
        served(DeepSeekConfig::read(&mut source)?.by_table(self.positions)?)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        let words = read_whole(source)?.table_words(self.positions);
        Ok(vec![made_yarn_table(ROPE_TABLE, &words)?])
    }
}

fn served(config: DeepSeekConfig) -> Result<TokenModel, ModelError> {
    DeepSeekModel::new(config)
        .and_then(DeepSeekModel::token_model)
        .map_err(|e| ModelError::Unsupported(e, ConfigValue::Null))
}

/// The configuration of a file that has no key which nobody reads.
fn read_whole(mut source: ConfigReader) -> Result<DeepSeekConfig, String> {
    DeepSeekConfig::read(&mut source)
        .and_then(|c| source.finish().map(|()| c))
        .map_err(|e| format!("config.json: {e:?}"))
}

impl DeepSeekConfig {
    /// The rotary frequencies, as 32-bit floats whatever the checkpoint's format is. The table
    /// includes no YaRN gain. The gain of the cosines and sines is 1: [`DeepSeekConfig::read`]
    /// refuses a `config.json` where it is not. The gain of attention's scores is a fraction, two
    /// words of [`graph::own::ATTEND_LATENT`].
    pub(crate) fn frequencies(&self) -> Result<MadeTable, String> {
        let words = self.yarn_words();
        let bad = |e| format!("the frequencies of the turning: {e:?}");
        let row = yarn_frequencies(&words).map_err(bad)?;
        check_yarn_frequencies(&words, &row).map_err(bad)?;
        let shape = vec![row.dim as u64];
        Ok(MadeTable {
            name: FREQUENCIES,
            dtype: "F32",
            shape,
            bytes: row.to_bytes().map_err(bad)?,
        })
    }
}

impl DeepSeekModel {
    /// The model as a server takes it.
    pub(crate) fn token_model(self) -> Result<TokenModel, String> {
        let m = self;
        let reference = m.reference()?;
        let mut region_of = vec![None; m.graph.nodes.len()];
        for (region, layer) in (0..).zip(&m.layers) {
            for n in layer.norm_in.0..=layer.sum_ffn.0 {
                region_of[n as usize] = Some(region);
            }
        }
        let element = if m.config.format == 0 { 2 } else { 4 };
        // A layer's cell is the latent and then the rotated key part, as the kernels read it.
        let layer = RegionWire {
            store: 0,
            cell_bytes: (m.config.latent_dim + m.config.rope_dim) * element,
            has_stated_values: true,
        };
        Ok(TokenModel {
            stores: vec![StoreWire {
                cells: None,
                steps_read: None,
                in_place: false,
            }],
            regions: vec![layer; m.layers.len()],
            max_context_tokens: m.config.max_context_tokens,
            prompt: PromptForm::Pieces,
            region_of,
            graph: m.graph,
            reference,
        })
    }
}

#[cfg(test)]
mod drafter_reference;
#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;
