//! Gemma 3: the configuration of a checkpoint ([`config`]), the reference graph of one token step
//! ([`graph`]) and that of the picture part ([`vision`]). Plain Rust. The graph is what the claim
//! is about, so it is read against the authors' code and tested, not proved.
//!
//! Written against `modeling_gemma3.py` and `configuration_gemma3.py` of Hugging Face transformers
//! 5.12.1.
//!
//! Left out, and refused by name where a configuration asks for it: capped scores and capped logits
//! (`tanh` caps), attention to later positions, biases, an output head that is not tied to the
//! embedding table, and models with only one kind of layer. [`Gemma3Window`] takes the text alone:
//! from a checkpoint with an image part it reads the text part and not its other tensors.
//! [`pictures`] is the model with both parts.
#![forbid(unsafe_code)]

pub mod config;
pub mod graph;
pub mod pictures;
pub mod vision;

use config::{Gemma3Config, Sight};
use coral_plan_schema::config::{reference_of, ConfigReader, ModelError};
use coral_plan_schema::rope::made_table;
use coral_plan_schema::token_step::{
    MadeTable, PromptForm, RegionWire, StoreWire, TokenFamily, TokenModel,
};
use graph::{read_model, Gemma3Window, WHOLE_ANGLES, WINDOW_ANGLES};

/// The store of the layers that attend to every position, which keeps all keys and values.
const WHOLE: u64 = 0;
/// The store of the layers with a sliding window.
const WINDOW: u64 = 1;

/// **Gemma 3 as a server takes it**, with two stores of pages. The layers with a sliding window
/// keep their keys and values in a store of their own, and a page of it can be freed once no later
/// step reads it. A prompt goes in by pieces. Requests share the pages of a common prefix, as long
/// as what a step reads before the end of that prefix is still there.
impl TokenFamily for Gemma3Window {
    /// Each layer has a region of its own, and the region names its store.
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        let reference = reference_of(self, &mut source.clone())?;
        let m = read_model(&mut source)?;
        let mut region_of = vec![None; m.graph.nodes.len()];
        for (region, layer) in (0..).zip(&m.layers) {
            for n in layer.norm_in.0..=layer.sum_ffn.0 {
                region_of[n as usize] = Some(region);
            }
        }
        let of_pages = |back| StoreWire {
            cells: None,
            steps_read: back,
            in_place: false,
        };
        let element = if m.config.format == 0 { 2 } else { 4 };
        let store = |l: u64| match m.config.sight(l) {
            Sight::Window => WINDOW,
            Sight::Whole => WHOLE,
        };
        let region = |l: u64| RegionWire {
            store: store(l),
            cell_bytes: 2 * m.config.kv_width() * element,
            has_stated_values: true,
        };
        Ok(TokenModel {
            stores: vec![of_pages(None), of_pages(Some(m.config.window))],
            regions: (0..m.config.layers).map(region).collect(),
            max_context_tokens: m.config.max_context_tokens,
            prompt: PromptForm::Pieces,
            region_of,
            graph: m.graph,
            reference,
        })
    }

    /// One table for the layers with a window and one for the others: each kind rotates by angles
    /// of its own.
    fn tables(&self, mut source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        let read = Gemma3Config::read(&mut source).and_then(|c| source.finish().map(|()| c));
        let c = read.map_err(|e| format!("config.json: {e:?}"))?;
        let table = |name, sight| made_table(name, &c.rope_attributes(sight));
        Ok(vec![
            table(WINDOW_ANGLES, Sight::Window)?,
            table(WHOLE_ANGLES, Sight::Whole)?,
        ])
    }
}

#[cfg(test)]
mod tests;
