//! The model as a server takes it: `y(t) = x(t) + near y(t - 1) + far y(t - d)`, where `x(t)` is
//! the token's row of a table, and the logits are the products of `y(t)`, normed, with the rows of
//! a second table. A request keeps one state, the last `d` values of `y`.
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{ModelWire, ReferenceModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::token_step::{elements, ops, slot, SETTINGS_WORDS};
use coral_plan_schema::token_step::{
    MadeTable, PromptForm, RegionWire, StoreWire, TokenFamily, TokenModel, TokenStep,
};

/// The id of the model's own operator.
pub const ADVANCE: &str = "external.state/advance";
/// Coral's slice of a row.
pub const SLICE: &str = "coral/slice";

/// The word that names f32 as an operator's result format.
const F32: u64 = 1;
/// The epsilon of the norm.
const EPS: (u64, u64) = (1, 100_000);

/// The graph of one token step.
struct Model {
    graph: ModelGraph,
    step: TokenStep,
    weights: Vec<WeightSourceWire>,
    /// The state, and the node that takes the step's own value out of it.
    state: NodeIxWire,
    own: NodeIxWire,
    context: u64,
}

/// The checkpoint's tensor `name`.
fn weight(
    g: &mut ModelGraph,
    all: &mut Vec<WeightSourceWire>,
    name: &str,
    shape: &[u64],
) -> Result<NodeIxWire, String> {
    let n = elements(shape);
    let row = g.op_index(ops::WEIGHT, &[all.len() as u64, n], Kind::Weight)?;
    let node = g.node(row, &[], n)?;
    all.push(WeightSourceWire {
        node,
        tensors: vec![CheckpointTensorWire {
            name: name.to_string(),
            shape: shape.to_vec(),
        }],
        dtype: "F32".to_string(),
        codec: RegisteredSpecWire {
            id: "coral/f32".to_string(),
            attributes: vec![],
        },
        scales: None,
    });
    Ok(node)
}

/// A node that computes `op` over values of this step.
fn now(
    g: &mut ModelGraph,
    op: &str,
    words: &[u64],
    of: &[NodeIxWire],
    len: u64,
) -> Result<NodeIxWire, String> {
    let row = g.op_index(op, words, Kind::Continuous)?;
    let of: Vec<_> = of.iter().map(|n| (*n, Reach::Now)).collect();
    g.node(row, &of, len)
}

impl Model {
    /// The model of values of `n` numbers and `vocab` tokens that reads `d` steps back.
    fn new(n: u64, vocab: u64, d: u64, context: u64) -> Result<Model, String> {
        let mut graph = ModelGraph::default();
        let (g, mut weights) = (&mut graph, vec![]);
        let mut leaf = |s, len| {
            let row = g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
            g.node(row, &[], len)
        };
        let (token, position, settings) = (
            leaf(slot::TOKEN, 1)?,
            leaf(slot::POSITION, 1)?,
            leaf(slot::SETTINGS, SETTINGS_WORDS)?,
        );
        let table = weight(g, &mut weights, "embed.weight", &[vocab, n])?;
        let x = now(g, ops::LOOKUP, &[1, vocab, n], &[token, table], n)?;
        let near = weight(g, &mut weights, "mix.near", &[n])?;
        let far = weight(g, &mut weights, "mix.far", &[n])?;
        // The state after the step, from the one before: its last value is the step's own.
        let len = d.checked_mul(n).ok_or("a state past 64 bits")?;
        let row = g.op_index(ADVANCE, &[n, d], Kind::Continuous)?;
        let itself = NodeIxWire(g.nodes.len() as u64);
        let state = g.node(
            row,
            &[
                (itself, Reach::Before),
                (x, Reach::Now),
                (near, Reach::Now),
                (far, Reach::Now),
            ],
            len,
        )?;
        let own = now(g, SLICE, &[1, len, len - n, n], &[state], n)?;
        let scale = weight(g, &mut weights, "norm.weight", &[n])?;
        let normed = now(
            g,
            ops::RMS_NORM,
            &[1, n, EPS.0, EPS.1, F32],
            &[own, scale],
            n,
        )?;
        let head = weight(g, &mut weights, "head.weight", &[vocab, n])?;
        let logits = now(g, ops::MATMUL, &[1, vocab, n, F32], &[normed, head], vocab)?;
        let row = g.op_index(ops::SAMPLE, &[vocab], Kind::Discrete)?;
        let sample = g.node(
            row,
            &[
                (logits, Reach::Now),
                (settings, Reach::Now),
                (position, Reach::Now),
            ],
            1,
        )?;
        g.emitting = vec![logits, sample];
        let step = TokenStep {
            token,
            position,
            settings,
            logits,
            sample,
            vocab,
        };
        Ok(Model {
            graph,
            step,
            weights,
            state,
            own,
            context,
        })
    }

    fn reference(&self) -> Result<ReferenceModelWire, ModelError> {
        let refused = |e: String| ModelError::Unsupported(e, ConfigValue::Null);
        let codecs = ["coral/f32", "coral/i32", "coral/i64", "coral/u32"];
        Ok(ReferenceModelWire {
            data: ModelWire {
                graph: self
                    .step
                    .graph_data(&self.graph)
                    .map_err(|e| refused(format!("{e:?}")))?,
                ops: self.graph.registered_specs(),
                decode: vec![RegisteredSpecWire {
                    id: ops::SAMPLE_ONE.to_string(),
                    attributes: self.step.rule_words(),
                }],
                weights: self.weights.clone(),
                leaves: self.step.leaf_codecs(),
            },
            codecs: codecs
                .map(|id| RegisteredSpecWire {
                    id: id.to_string(),
                    attributes: vec![],
                })
                .into(),
        })
    }

    /// One store of states, a unit a request.
    fn token_model(self) -> Result<TokenModel, ModelError> {
        let mut region_of = vec![None; self.graph.nodes.len()];
        [self.state, self.own]
            .iter()
            .for_each(|n| region_of[n.0 as usize] = Some(0));
        let cell_bytes = 4 * self.graph.nodes[self.state.0 as usize].len;
        Ok(TokenModel {
            stores: vec![StoreWire {
                cells: Some(1),
                steps_read: Some(1),
                in_place: true,
            }],
            regions: vec![RegionWire {
                store: 0,
                cell_bytes,
                has_stated_values: true,
            }],
            region_of,
            max_context_tokens: self.context,
            prompt: PromptForm::OneToken,
            reference: self.reference()?,
            graph: self.graph,
        })
    }
}

/// The family of these models.
pub struct Values;

fn made(c: &mut ConfigReader) -> Result<Model, ModelError> {
    c.expect(
        "model_type",
        &[ConfigValue::Text("external-three-values".into())],
    )?;
    let mut size = |key: &str| -> Result<u64, ModelError> {
        match c.size(key)? {
            0 => Err(ModelError::Unsupported(key.into(), ConfigValue::Int(0))),
            n => Ok(n),
        }
    };
    let (n, vocab, d, context) = (
        size("hidden_size")?,
        size("vocab_size")?,
        size("far_distance")?,
        size("max_position_embeddings")?,
    );
    Model::new(n, vocab, d, context).map_err(|e| ModelError::Unsupported(e, ConfigValue::Null))
}

impl ModelSpec for Values {
    fn name(&self) -> &'static str {
        "a value from two of its own older ones"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["external-three-values"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        made(config)?.reference()
    }
}

impl TokenFamily for Values {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        reference_of(self, &mut source.clone())?;
        made(&mut source)?.token_model()
    }

    fn tables(&self, _source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Ok(vec![])
    }
}
