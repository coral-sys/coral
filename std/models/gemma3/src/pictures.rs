//! Gemma 3 with its picture part, as one model ([`Gemma3Pictures`]): the graph of the text, whose
//! first operator reads a row of a picture where a placeholder token stands for one, followed by
//! the nodes of the picture's own step.
//!
//! A checkpoint's own token IDs end below `text_config.vocab_size`. The integers from there on are
//! placeholder tokens that Coral adds: `vocab_size + k` stands for row `k` of the picture that the
//! position belongs to, and the authors' code puts that row there in place of an embedded token
//! (`masked_scatter` of `Gemma3Model.forward`). All positions of a picture attend to one another,
//! as the authors' mask says (`token_type_ids`).
use crate::graph::{gemma_ops, read_model, Gemma3Model, Gemma3Window, HALVES};
use crate::vision::{Vision, VisionConfig};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::data::{RegisteredSpecWire, StageWire};
use coral_plan_schema::graph::{Kind, ModelGraph, RegisteredOp, Reach};
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{
    ops, AuxiliaryInputFormatWire, AuxiliaryInputKindWire, MadeTable, PlaceholderTokensWire,
    TokenFamily, TokenModel, STAGE_VALUE,
};

/// The token that starts an image. It stands where a chat has a picture, and is replaced by
/// [`IMAGE_PADDING`], this token, the placeholder tokens, [`IMAGE_END`] and [`IMAGE_PADDING`], as
/// the authors' processor writes them (`Gemma3Processor` of transformers 5.12.1).
pub const IMAGE_START: &str = "<start_of_image>";
/// The placeholder token of one position of an image.
pub const IMAGE_PLACEHOLDER: &str = "<image_soft_token>";
/// The token after an image's placeholder tokens.
pub const IMAGE_END: &str = "<end_of_image>";
/// The text before and after an image.
pub const IMAGE_PADDING: &str = "\n\n";

/// The edge from a step to the step that holds the picture it uses.
pub const PICTURE_EDGE: u64 = 3;

/// How two GPUs compute the operators of the text: as those of the text alone ([`HALVES`]), and the
/// first operator whole on each GPU, like the look-up and the scale that it replaces. The picture's
/// own step needs no line here: the GPUs either split it by patches ([`crate::vision::BY_PATCHES`])
/// or each compute all of it.
pub const HALVES_WITH_PICTURES: [DeviceOpSplit; HALVES.len() + 1] = {
    let mut all = [DeviceOpSplit::unsplit(ops::LOOKUP_OR_AUX_INPUT); HALVES.len() + 1];
    let mut i = 0;
    while i < HALVES.len() {
        all[i] = HALVES[i];
        i += 1;
    }
    all
};

/// The model with its picture part.
#[derive(Clone, Debug)]
pub struct WithPictures {
    /// The model as a server takes it. Its graph has the picture part's nodes after the text's own.
    pub text: TokenModel,
    /// The picture part's nodes.
    pub vision: Vision,
}

impl WithPictures {
    /// The model of `config`, the `config.json` of a checkpoint with images. Every size is read
    /// from it.
    pub fn read(config: &mut ConfigReader) -> Result<WithPictures, ModelError> {
        let served = Gemma3Window.read(config.clone())?;
        let text = read_model(config)?;
        let vision = VisionConfig::read(config)?;
        WithPictures::beside(&text, served, vision, true)
            .map_err(|e| ModelError::Unsupported(e, ConfigValue::Null))
    }

    /// Adds the picture part of `c` after the text `m`, which a server takes as `served`. `reads`:
    /// whether the text reads the picture's rows. If not, the text is that of a checkpoint without
    /// images and the picture's step stands beside it, so that this step can be examined alone.
    pub fn beside(
        m: &Gemma3Model,
        served: TokenModel,
        c: VisionConfig,
        reads: bool,
    ) -> Result<WithPictures, String> {
        let mut text = served;
        let mut graph = m.graph.clone();
        let vision = Vision::add_to(&mut graph, c, m.weights.len() as u64)?;
        // The unscaled row of the table, which no step computes once the first operator reads the
        // table itself.
        let unread = if reads {
            Some(read_rows(m, &mut graph, &vision)?)
        } else {
            None
        };

        let mut g1 = m.step.graph_data(&graph).map_err(|e| format!("{e:?}"))?;
        if g1.stages.len() as u64 != STAGE_VALUE {
            return Err("the text has another number of stages".into());
        }
        let first = vision.picture.0;
        for stage in g1.stages.iter_mut().take(2) {
            stage
                .nodes
                .retain(|n| *n < first && Some(NodeIxWire(*n)) != unread);
        }
        let own = (first..graph.nodes.len() as u64)
            .filter(|n| graph.kind(NodeIxWire(*n)) != Kind::Weight)
            .collect();
        g1.stages.push(StageWire {
            nodes: own,
            outputs: vec![],
        });

        let ReferenceModelWire { data, codecs } = &mut text.reference;
        (data.graph, data.ops) = (g1, graph.registered_specs());
        data.weights.extend(vision.weight_sources());
        data.leaves.push(vision.leaf_codec());
        let side = vision.config.image;
        let picture = AuxiliaryInputKindWire {
            edge: PICTURE_EDGE,
            stage: STAGE_VALUE,
            leaf: vision.picture,
            format: AuxiliaryInputFormatWire::Bytes,
            shape: vec![vision.config.channels, side, side],
            places: Some(PlaceholderTokensWire {
                first_token: m.config.vocab,
                tokens: vision.config.places(),
                computed_together: true,
            }),
        };
        let words = picture.words()?;
        data.decode
            .iter_mut()
            .for_each(|rule| rule.attributes.extend(&words));
        codecs.push(RegisteredSpecWire {
            id: "coral/u8".into(),
            attributes: vec![],
        });
        text.region_of.resize(graph.nodes.len(), None);
        text.graph = graph;
        Ok(WithPictures { text, vision })
    }
}

/// Makes the text `m` in `graph` read the rows of a picture. Returns the node that no step computes
/// any more.
fn read_rows(
    m: &Gemma3Model,
    graph: &mut ModelGraph,
    vision: &Vision,
) -> Result<NodeIxWire, String> {
    // The node of the token's scaled row becomes the first operator, which reads the table itself.
    // Nothing else reads the unscaled row, so no step has to compute it.
    let [row, scaled] = m.embed;
    let (word, table) = (m.step.token, m.weights[0]);
    let scale = graph.ops[graph.nodes[scaled.0 as usize].op]
        .attributes
        .clone();
    let [width, numerator, denominator, format] = scale[..] else {
        return Err("a scale of other words".into());
    };
    if width != vision.config.text_hidden {
        return Err("a picture's rows have another width than the text's".into());
    }
    let words = [
        m.config.vocab,
        width,
        numerator,
        denominator,
        vision.config.places(),
        format,
    ];
    let op = graph.op_index(ops::LOOKUP_OR_AUX_INPUT, &words, Kind::Continuous)?;
    graph.nodes[scaled.0 as usize].op = op;
    graph.nodes[scaled.0 as usize].inputs = vec![(word, Reach::Now), (table, Reach::Now)];
    graph.read_aux_input(scaled, vision.rows, PICTURE_EDGE)?;
    // The attention is given exactly the steps that a row may attend to, its whole picture among
    // them. The operator takes the last key that it is given as the row's own, so with mask 1 a
    // step's one row attends to every key, and the layers that attend to the whole chat keep their
    // attributes. A window that the operator counts back from the last key would cut an early
    // position of a picture short, so the layers with a window get mask 0, which masks nothing.
    for layer in &m.layers {
        let n = layer.attention.0 as usize;
        let RegisteredOp {
            id,
            mut attributes,
            kind,
        } = graph.ops[graph.nodes[n].op].clone();
        if id != gemma_ops::ATTENTION_SCALED {
            return Err(format!("the text's attention is {id}"));
        }
        if attributes[4] == 2 {
            (attributes[4], attributes[5]) = (0, 0);
        }
        graph.nodes[n].op = graph.op_index(&id, &attributes, kind)?;
        for (_, reach) in &mut graph.nodes[n].inputs {
            *reach = match *reach {
                Reach::Prefix => Reach::Grouped(None),
                Reach::Last(back) => Reach::Grouped(Some(back)),
                other => other,
            };
        }
    }
    Ok(row)
}

/// **Gemma 3 as a server takes it for requests that may have images**: [`Gemma3Window`] with the
/// picture part.
pub struct Gemma3Pictures;

impl ModelSpec for Gemma3Pictures {
    fn name(&self) -> &'static str {
        "Gemma 3 with pictures"
    }

    /// A checkpoint of the text alone (`gemma3_text`) has no picture part.
    fn model_types(&self) -> &'static [&'static str] {
        &["gemma3"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        WithPictures::read(config).map(|m| m.text.reference)
    }
}

impl TokenFamily for Gemma3Pictures {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        let m = WithPictures::read(&mut source)?;
        source.finish()?;
        Ok(m.text)
    }

    /// The tables of the text: every number of the picture part is in the checkpoint.
    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Gemma3Window.tables(source)
    }
}

#[cfg(test)]
mod tests;
