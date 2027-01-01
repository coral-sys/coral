//! **The small Gemma 3 with two stores behind windows** ([`TwoWindows`]), as DeepSeek-V4 has them:
//! one of its layers with a window reads its last [`SHORT`] places alone, and its keys and values
//! are in a store of their own. That store keeps as many steps as the other layers' window has,
//! since one number says for all stores how many pages of a request have left.
use super::model::{WordProgram, WINDOW};
use super::{programs, Windows};
use crate::small::Fed;
use crate::texts::Emitted;
use coral_model_gemma3::config::Gemma3Config;
use coral_model_gemma3::graph::{gemma_ops::ATTENTION_SCALED, Gemma3Model, Gemma3Window};
use coral_plan_schema::binary::Binary;
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::graph::{Kind, Reach};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{MadeTable, StoreWire, TokenFamily, TokenModel};
use std::sync::{LazyLock, OnceLock};

/// The places that the layer [`SHORT_LAYER`] sees, its own among them.
pub const SHORT: usize = 8;
/// The layer that reads less far back than the others with a window.
pub const SHORT_LAYER: usize = 4;
/// Its store, behind that of the layers that see the whole text and that of the others.
const SHORT_STORE: u64 = 2;

/// The windows of this model.
pub struct TwoWindows;

impl Windows for TwoWindows {
    const NAMES: [&'static str; 2] = ["tpu-sim-windows", "tpu-sim-windows-merged"];
    const PROGRAMS: &'static [&'static [&'static Binary]] = programs::PROGRAMS_OF_TWO_WINDOWS;
    const STORES: usize = 2;

    fn family() -> &'static dyn TokenFamily {
        &Fed(Family)
    }

    fn read(source: ConfigReader) -> Result<TokenModel, ModelError> {
        Family.read(source)
    }

    fn words() -> &'static [WordProgram; 2] {
        static BOTH: LazyLock<[WordProgram; 2]> =
            LazyLock::new(|| [false, true].map(|r| WordProgram::new(r, WINDOW).seeing(SHORT)));
        &BOTH
    }

    fn texts() -> &'static [OnceLock<Vec<Emitted>>; 3] {
        static ALL: [OnceLock<Vec<Emitted>>; 3] = [const { OnceLock::new() }; 3];
        &ALL
    }
}

/// Its family.
struct Family;

/// Gemma's graph, the attention of [`SHORT_LAYER`] over the last [`SHORT`] steps.
fn made(config: &mut ConfigReader) -> Result<Gemma3Model, ModelError> {
    let refused = |e| ModelError::Unsupported(e, ConfigValue::Null);
    let mut m = Gemma3Model::new(Gemma3Config::read(config)?).map_err(refused)?;
    let at = m.layers[SHORT_LAYER].attention.0 as usize;
    let mut words = m.graph.ops[m.graph.nodes[at].op].attributes.clone();
    if words.get(4..6) != Some(&[2, m.config.window]) {
        return Err(refused(format!("an attention with the words {words:?}")));
    }
    words[5] = SHORT as u64;
    let op = m.graph.op_index(ATTENTION_SCALED, &words, Kind::Continuous);
    let node = &mut m.graph.nodes[at];
    node.op = op.map_err(refused)?;
    for kept in &mut node.inputs[1..] {
        kept.1 = Reach::Last(SHORT as u64);
    }
    Ok(m)
}

impl TokenFamily for Family {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        let of_all = Gemma3Window.read(source.clone())?;
        let reference = reference_of(self, &mut source.clone())?;
        let m = made(&mut source)?;
        let mut of = TokenModel {
            graph: m.graph,
            reference,
            ..of_all
        };
        of.regions[SHORT_LAYER].store = SHORT_STORE;
        of.stores.push(StoreWire {
            cells: None,
            steps_read: Some(WINDOW as u64),
            in_place: false,
        });
        Ok(of)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Gemma3Window.tables(source)
    }
}

impl ModelSpec for Family {
    fn name(&self) -> &'static str {
        "the small Gemma 3 with two stores behind windows"
    }

    fn model_types(&self) -> &'static [&'static str] {
        Gemma3Window.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        let refused = |e| ModelError::Unsupported(e, ConfigValue::Null);
        made(config)?.reference().map_err(refused)
    }
}
