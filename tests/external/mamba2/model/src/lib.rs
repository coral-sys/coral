//! Mamba-2 as a server takes a model: the graph of one token step, its weights by the names of
//! transformers' `Mamba2ForCausalLM`, and what a request keeps from step to step. Written from the
//! Mamba-2 paper (arXiv 2405.21060) and the authors' published step (state-spaces/mamba,
//! `mamba_ssm/modules/mamba2.py` at commit 6b72c122713bb769cc82c6b8e6d019c53d27d6a1); a comment
//! beside a group of nodes gives the formula.
//!
//! **What outlives a step** is two values a layer: the last inputs of the convolution, and the
//! state, a matrix a head. Nothing is kept of every step, so the model has no store of pages.
#![forbid(unsafe_code)]
use coral::model::{
    CheckpointTensorWire, ConfigReader, ConfigValue, MadeTable, ModelError, ModelSpec, ModelWire,
    PromptForm, ReferenceModelWire, RegionWire, RegisteredSpecWire, SETTINGS_WORDS, StoreWire,
    TokenFamily, TokenModel, TokenStep, WeightSourceWire, elements, ops, reference_of, slot,
};
use coral::graph::{Kind, ModelGraph, NodeIxWire, Reach};

/// The ids of the operators that `token_step` has no name for: this plugin's own, and two of
/// Coral's.
pub mod own {
    pub const CONV: &str = "external.mamba2/conv";
    pub const STATE_STEP: &str = "external.mamba2/state-step";
    pub const STATE_READ: &str = "external.mamba2/state-read";
    pub const CONV_SHIFT: &str = "coral/conv-shift";
    pub const SLICE: &str = "coral/slice";
}

/// The word that names f32 as an operator's result format.
const F32: u64 = 1;
/// The epsilon of the norm inside a layer. That of the others is in the config.
const INNER_EPS: (u64, u64) = (1, 100_000);

/// The sizes, by the names of the family's `config.json`.
#[derive(Clone, Debug)]
pub struct Config {
    pub layers: u64,
    pub width: u64,
    /// The width of a layer's inside: `heads` of `size` numbers.
    pub inner: u64,
    pub heads: u64,
    pub size: u64,
    /// How many states each number of the inside has.
    pub states: u64,
    /// The inputs of the convolution before the step's own.
    pub taps: u64,
    pub vocab: u64,
    pub epsilon: (u64, u64),
    pub context: u64,
}

impl Config {
    /// The sizes that `c` has.
    ///
    /// # Errors
    /// A key that is not there or not of its type; heads that do not fill the inside; and what the
    /// graph below does not have: groups, a head of its own beside the table of the words, and the
    /// other choices that the family's code allows. `context`: the family's `config.json` names
    /// none, and a server needs one.
    pub fn read(c: &mut ConfigReader) -> Result<Config, ModelError> {
        // Absent, the first is 8 and the second false.
        for (key, value) in [
            ("n_groups", ConfigValue::Int(1)),
            ("tie_word_embeddings", ConfigValue::Bool(true)),
        ] {
            if c.get(key).is_none() {
                return Err(ModelError::Missing(key.into()));
            }
            c.expect(key, &[value])?;
        }
        c.expect("model_type", &[ConfigValue::Text("mamba2".into())])?;
        c.expect("use_bias", &[ConfigValue::Bool(false)])?;
        c.expect("use_conv_bias", &[ConfigValue::Bool(true)])?;
        c.expect("rms_norm", &[ConfigValue::Bool(true)])?;
        c.expect("hidden_act", &[ConfigValue::Text("silu".into())])?;
        let epsilon = c.fraction("layer_norm_epsilon")?;
        let mut size = |key: &str, least: u64| -> Result<u64, ModelError> {
            match c.size(key)? {
                n if n >= least => Ok(n),
                n => Err(ModelError::Unsupported(
                    key.into(),
                    ConfigValue::Int(n as i64),
                )),
            }
        };
        let (width, expand) = (size("hidden_size", 1)?, size("expand", 1)?);
        let of = Config {
            layers: size("num_hidden_layers", 1)?,
            width,
            inner: width.saturating_mul(expand),
            heads: size("num_heads", 1)?,
            size: size("head_dim", 1)?,
            states: size("state_size", 1)?,
            taps: size("conv_kernel", 2)? - 1,
            vocab: size("vocab_size", 1)?,
            epsilon,
            context: size("max_position_embeddings", 1)?,
        };
        if of.heads.checked_mul(of.size) != Some(of.inner) {
            return Err(ModelError::Unsupported(
                "num_heads".into(),
                ConfigValue::Int(of.heads as i64),
            ));
        }
        Ok(of)
    }
}

/// One value that a request keeps, and the node that reads it.
struct Kept {
    made: NodeIxWire,
    reader: NodeIxWire,
}

/// The graph of one token step.
pub struct Model {
    pub config: Config,
    pub graph: ModelGraph,
    pub step: TokenStep,
    weights: Vec<WeightSourceWire>,
    kept: Vec<Kept>,
}

/// The graph under construction. Every node is of one token.
struct Builder {
    c: Config,
    g: ModelGraph,
    weights: Vec<WeightSourceWire>,
    kept: Vec<Kept>,
}

type Made = Result<NodeIxWire, String>;

impl Builder {
    /// The checkpoint's tensor `name`.
    fn weight(&mut self, name: String, shape: &[u64]) -> Made {
        let n = elements(shape);
        let row = self
            .g
            .op_index(ops::WEIGHT, &[self.weights.len() as u64, n], Kind::Weight)?;
        let node = self.g.node(row, &[], n)?;
        self.weights.push(WeightSourceWire {
            node,
            tensors: vec![CheckpointTensorWire {
                name,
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

    fn node(&mut self, op: &str, words: &[u64], inputs: &[(NodeIxWire, Reach)], len: u64) -> Made {
        let row = self.g.op_index(op, words, Kind::Continuous)?;
        self.g.node(row, inputs, len)
    }

    /// A node over values of this step.
    fn now(&mut self, op: &str, words: &[u64], inputs: &[NodeIxWire], len: u64) -> Made {
        self.with(op, words, None, inputs, len)
    }

    /// A node over `before`, a value of the step before, and values of this step.
    fn with(
        &mut self,
        op: &str,
        words: &[u64],
        before: Option<NodeIxWire>,
        inputs: &[NodeIxWire],
        len: u64,
    ) -> Made {
        let now = inputs.iter().map(|n| (*n, Reach::Now));
        let inputs: Vec<_> = before
            .map(|n| (n, Reach::Before))
            .into_iter()
            .chain(now)
            .collect();
        self.node(op, words, &inputs, len)
    }

    /// A node over its own value of the step before, and values of this step.
    fn carried(&mut self, op: &str, words: &[u64], inputs: &[NodeIxWire], len: u64) -> Made {
        let itself = NodeIxWire(self.g.nodes.len() as u64);
        self.with(op, words, Some(itself), inputs, len)
    }

    /// `W x`, with the checkpoint's matrix `name` of `out` rows.
    fn product(&mut self, name: String, x: NodeIxWire, inner: u64, out: u64) -> Made {
        let w = self.weight(name, &[out, inner])?;
        self.now(ops::MATMUL, &[1, out, inner, F32], &[x, w], out)
    }

    /// `x` over the root of its mean square, scaled by the weight `name`.
    fn norm(&mut self, name: String, x: NodeIxWire, width: u64, eps: (u64, u64)) -> Made {
        let w = self.weight(name, &[width])?;
        self.now(
            ops::RMS_NORM,
            &[1, width, eps.0, eps.1, F32],
            &[x, w],
            width,
        )
    }

    /// The parts of `x`, of so many numbers each, which fill it.
    fn parts<const N: usize>(
        &mut self,
        x: NodeIxWire,
        of: [u64; N],
    ) -> Result<[NodeIxWire; N], String> {
        let (all, mut first, mut made) = (of.iter().sum::<u64>(), 0, [x; N]);
        for (n, part) in of.iter().zip(&mut made) {
            *part = self.now(own::SLICE, &[1, all, first, *n], &[x], *n)?;
            first += n;
        }
        Ok(made)
    }

    /// Layer `l` over the row `x`.
    fn mixer(&mut self, l: u64, x: NodeIxWire) -> Made {
        let Config {
            width,
            inner,
            heads,
            size,
            states,
            taps,
            ..
        } = self.c;
        let at = |n: &str| format!("backbone.layers.{l}.mixer.{n}");
        let channels = inner + 2 * states;
        // z, xBC, dt = W x.
        let all = self.product(at("in_proj.weight"), x, width, inner + channels + heads)?;
        let [z, xbc, dt] = self.parts(all, [inner, channels, heads])?;
        // xBC = silu(sum over the last inputs of each channel, weighted, + bias). The kept inputs
        // come first, since the convolution names them one step back.
        let weight = self.weight(at("conv1d.weight"), &[channels, 1, taps + 1])?;
        let bias = self.weight(at("conv1d.bias"), &[channels])?;
        let kept = self.carried(own::CONV_SHIFT, &[channels, taps], &[xbc], channels * taps)?;
        let conv = self.with(
            own::CONV,
            &[channels, taps],
            Some(kept),
            &[xbc, weight, bias],
            channels,
        )?;
        self.kept.push(Kept {
            made: kept,
            reader: conv,
        });
        let [x, b, c] = self.parts(conv, [inner, states, states])?;
        // t = softplus(dt + b_t), S' = exp(-exp(A_log) t) S + t x B^T; y = S' C + D x.
        let [dt_bias, a_log, d] = {
            let mut one = |n: &str| self.weight(at(n), &[heads]);
            [one("dt_bias")?, one("A_log")?, one("D")?]
        };
        let words = [heads, size, states];
        let state = self.carried(
            own::STATE_STEP,
            &words,
            &[x, b, dt, dt_bias, a_log],
            inner * states,
        )?;
        let read = self.now(own::STATE_READ, &words, &[state, x, c, d], inner)?;
        self.kept.push(Kept {
            made: state,
            reader: read,
        });
        // W norm(silu(z) y).
        let gated = self.now(ops::GATED_SILU, &[inner, F32], &[z, read], inner)?;
        let normed = self.norm(at("norm.weight"), gated, inner, INNER_EPS)?;
        self.product(at("out_proj.weight"), normed, inner, width)
    }
}

impl Model {
    /// The model of these sizes.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn new(config: Config) -> Result<Model, String> {
        let c = config.clone();
        let mut b = Builder {
            c: config,
            g: ModelGraph::default(),
            weights: vec![],
            kept: vec![],
        };
        let mut leaf = |s, len| {
            let row = b.g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
            b.g.node(row, &[], len)
        };
        let (token, position, settings) = (
            leaf(slot::TOKEN, 1)?,
            leaf(slot::POSITION, 1)?,
            leaf(slot::SETTINGS, SETTINGS_WORDS)?,
        );
        let table = b.weight("backbone.embeddings.weight".into(), &[c.vocab, c.width])?;
        let mut x = b.now(
            ops::LOOKUP,
            &[1, c.vocab, c.width],
            &[token, table],
            c.width,
        )?;
        for l in 0..c.layers {
            let normed = b.norm(
                format!("backbone.layers.{l}.norm.weight"),
                x,
                c.width,
                c.epsilon,
            )?;
            let out = b.mixer(l, normed)?;
            x = b.now(ops::ADD, &[c.width, 2, F32], &[x, out], c.width)?;
        }
        let x = b.norm("backbone.norm_f.weight".into(), x, c.width, c.epsilon)?;
        let logits = b.now(
            ops::MATMUL,
            &[1, c.vocab, c.width, F32],
            &[x, table],
            c.vocab,
        )?;
        let row = b.g.op_index(ops::SAMPLE, &[c.vocab], Kind::Discrete)?;
        let sample = b.g.node(
            row,
            &[
                (logits, Reach::Now),
                (settings, Reach::Now),
                (position, Reach::Now),
            ],
            1,
        )?;
        b.g.emitting = vec![logits, sample];
        let step = TokenStep {
            token,
            position,
            settings,
            logits,
            sample,
            vocab: c.vocab,
        };
        Ok(Model {
            config: c,
            graph: b.g,
            step,
            weights: b.weights,
            kept: b.kept,
        })
    }

    /// The reference model: the graph as plan data, with what its rows, weights and leaves mean.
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

    /// One store of states, a unit a request, with a region for each kept value.
    fn token_model(self) -> Result<TokenModel, ModelError> {
        let mut region_of = vec![None; self.graph.nodes.len()];
        for (region, k) in (0..).zip(&self.kept) {
            [k.made, k.reader]
                .iter()
                .for_each(|n| region_of[n.0 as usize] = Some(region));
        }
        let bytes = |k: &Kept| 4 * self.graph.nodes[k.made.0 as usize].len;
        Ok(TokenModel {
            stores: vec![StoreWire {
                cells: Some(1),
                steps_read: Some(1),
                in_place: true,
            }],
            regions: self
                .kept
                .iter()
                .map(|k| RegionWire {
                    store: 0,
                    cell_bytes: bytes(k),
                    has_stated_values: true,
                })
                .collect(),
            region_of,
            max_context_tokens: self.config.context,
            prompt: PromptForm::Pieces,
            reference: self.reference()?,
            graph: self.graph,
        })
    }
}

/// The Mamba-2 family.
pub struct Mamba2;

fn made(config: &mut ConfigReader) -> Result<Model, ModelError> {
    Model::new(Config::read(config)?).map_err(|e| ModelError::Unsupported(e, ConfigValue::Null))
}

impl ModelSpec for Mamba2 {
    fn name(&self) -> &'static str {
        "Mamba-2"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["mamba2"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        made(config)?.reference()
    }
}

impl TokenFamily for Mamba2 {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        reference_of(self, &mut source.clone())?;
        made(&mut source)?.token_model()
    }

    fn tables(&self, _source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Ok(vec![])
    }
}
