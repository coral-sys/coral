//! **The drafter** (`mtp.*`; the authors call it DSpark). It proposes draft tokens, those that
//! follow the next token, one block of them at once. The model's own pick accepts or rejects each,
//! and no token that a client gets is computed from them. After `DSparkAttention`, `DSparkBlock`
//! and `Transformer.forward_spec` in the authors' `inference/model.py`.
//!
//! **It runs in four parts**, each a graph of one row:
//! 1. [`Start`], appended to the model's own nodes: the means of the copies after some of the
//!    model's layers, joined and projected to one row. Every row of the model has one, those of a
//!    prompt too.
//! 2. [`Keep`], from that row alone: the row that each layer of the drafter keeps of the model's
//!    token at the same position. It computes no query and proposes nothing.
//! 3. [`DraftBlock`], a row for each draft token. The input of the first row is the token that the
//!    model has just given; that of the others is a filler for a token that is not known yet
//!    (`dspark_noise_token_id`). The rows take the positions after the last kept row, go through
//!    the drafter's layers, and give the logits of the draft tokens. **All rows of a block read the
//!    same rows**: the last `window` kept ones and the whole block, also the rows after their own.
//!    A graph cannot name a row after the reader's own, so this one names only the rows up to it.
//!    The operator's word `each` says that the kernel reads the whole block, and no claim says what
//!    a draft token is computed from.
//! 4. [`DraftChain`], one step for each draft token, in their order: what the token before adds to
//!    its logits, and the pick.
//!
//! **A kernel keeps the rows of a block in memory; the authors' code does not store them.** The
//! next step's [`Keep`] writes over them, and no row reads one of an earlier block.
//!
//! **Where the model has vLLM's formula and not the authors', its drafter has it too**: attention's
//! result is rounded before the product in groups, an expert's second rounding and its share are
//! vLLM's, and so is the least scale of a product's input. The drafter has no index.
//!
//! **Left out**: `confidence_head`, which says how sure a draft token is and changes none.
use super::*;

/// The input leaf that holds the row that a part starts from.
pub const ROW: u64 = 3;

/// The settings of the drafter in the checkpoint's `config.json`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DrafterConfig {
    /// `dspark_block_size`: how many draft tokens a block proposes.
    pub each: u64,
    /// `dspark_noise_token_id`: the token ID in the place of a token that is not known yet.
    pub filler: u64,
    /// `dspark_target_layer_ids`: the layers of the model after which the copies are taken, in
    /// their order.
    pub source_layers: Vec<u64>,
    /// `dspark_markov_rank`: the width of a token's row in the chain.
    pub rank: u64,
}

/// The number of the drafter's layers. Their kept rows are made side by side, so the number is part
/// of the graph.
pub const LAYERS: usize = 3;

impl DrafterConfig {
    /// The settings of the drafter that belongs to the model `c`.
    ///
    /// # Errors
    /// The first key that is missing, or holds a setting that these graphs do not compute.
    pub fn read(
        config: &mut ConfigReader,
        c: &DeepSeek4Config,
    ) -> Result<DrafterConfig, ModelError> {
        let refused =
            |key: &str, n: u64| ModelError::Unsupported(key.into(), ConfigValue::Int(n as i64));
        let sights = match config.get("compress_ratios") {
            Some(ConfigValue::List(all)) => all.len(),
            Some(_) => return Err(ModelError::WrongType("compress_ratios".into())),
            None => return Err(ModelError::Missing("compress_ratios".into())),
        };
        if sights != c.layers.len() + LAYERS {
            return Err(refused("compress_ratios", sights as u64));
        }
        let key = "dspark_target_layer_ids";
        let source_layers = match config.get(key) {
            Some(ConfigValue::List(all)) => all
                .iter()
                .map(|v| match v {
                    ConfigValue::Int(l) if (0..c.layers.len() as i64).contains(l) => Ok(*l as u64),
                    other => Err(ModelError::Unsupported(key.into(), other.clone())),
                })
                .collect::<Result<Vec<_>, _>>()?,
            Some(_) => return Err(ModelError::WrongType(key.into())),
            None => return Err(ModelError::Missing(key.into())),
        };
        // The authors take the copies in the order of the layers, whatever the order of the list.
        if source_layers.is_empty() || source_layers.windows(2).any(|two| two[0] >= two[1]) {
            return Err(refused(key, source_layers.len() as u64));
        }
        let [each, filler, rank] = [
            "dspark_block_size",
            "dspark_noise_token_id",
            "dspark_markov_rank",
        ]
        .map(|key| config.size(key));
        let d = DrafterConfig {
            each: each?,
            filler: filler?,
            source_layers,
            rank: rank?,
        };
        if d.each == 0 {
            return Err(refused("dspark_block_size", 0));
        }
        if d.filler >= c.vocab {
            return Err(refused("dspark_noise_token_id", d.filler));
        }
        if d.rank == 0 {
            return Err(refused("dspark_markov_rank", 0));
        }
        Ok(d)
    }
}

/// The name of the drafter's layer `l` in the checkpoint.
fn at(l: usize) -> String {
    format!("mtp.{l}")
}

/// The name of the drafter's last layer, which also has the tensors that are used after the layers.
fn end() -> String {
    format!("mtp.{}.", LAYERS - 1)
}

/// **Part 1**: nodes appended after those of the model, which stay as they are.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Start {
    /// The weight leaves, in the order of [`Start::tensors`].
    pub weights: Vec<NodeIxWire>,
    /// The mean of the copies after each of the layers.
    pub means: Vec<NodeIxWire>,
    /// The means joined in one row.
    pub joined: NodeIxWire,
    /// The row that [`Keep`] starts from.
    pub row: NodeIxWire,
}

impl Start {
    /// The tensors that these nodes read.
    pub fn tensors(c: &DeepSeek4Config, d: &DrafterConfig) -> Vec<NamedLeaf> {
        let (h, first) = (c.hidden, at(0));
        let all = vec![
            one(
                format!("{first}.main_proj.weight"),
                &[h, h * d.source_layers.len() as u64],
                LeafForm::Fp8,
            ),
            one(format!("{first}.main_norm.weight"), &[h], LeafForm::Bf16),
        ];
        in_format(c, all)
    }

    /// The nodes, appended to the graph of `m`.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn append_start(m: &mut DeepSeek4Model, d: &DrafterConfig) -> Result<Start, String> {
        let c = &m.config.clone();
        let g = std::mem::take(&mut m.graph);
        let mut b = Builder {
            c,
            g,
            named: BTreeMap::new(),
            token: Some(m.step.token),
            position: m.step.position,
            each: 0,
        };
        let weights = b.leaves(Start::tensors(c, d), m.weights.len())?;
        let (h, k) = (c.hidden, c.copies);
        let mut means = vec![];
        for l in &d.source_layers {
            let copies = m.layers[*l as usize].mix_experts.out;
            means.push(b.node(own::MEAN_ROWS, &[1, k, h, c.format], &[copies], h)?);
        }
        let (mut joined, mut len) = (means[0], h);
        for mean in &means[1..] {
            joined = b.node(own::CONCAT, &[1, len, h], &[joined, *mean], len + h)?;
            len += h;
        }
        let rounded = b.fp8(joined, len)?;
        let row = b.matmul(
            &format!("{}.main_proj.weight", at(0)),
            rounded,
            [h, len],
            c.format,
        )?;
        let row = b.norm(&format!("{}.main_norm.weight", at(0)), row, h)?;
        m.graph = b.g;
        Ok(Start {
            weights,
            means,
            joined,
            row,
        })
    }
}

/// **Part 2**: what the layers of the drafter keep of one token of the model.
#[derive(Clone, Debug)]
pub struct Keep {
    /// The graph.
    pub graph: ModelGraph,
    /// The weight leaves, in the order of [`Keep::tensors`].
    pub weights: Vec<NodeIxWire>,
    /// The row's position.
    pub position: NodeIxWire,
    /// [`Start::row`] of the token.
    pub row: NodeIxWire,
    /// The row that each layer keeps, in its parts.
    pub kept: [KeptParts; LAYERS],
}

impl Keep {
    /// The tensors that the graph reads. The matrices of all layers are one weight, since one
    /// product makes the rows of all.
    pub fn tensors(c: &DeepSeek4Config) -> Vec<NamedLeaf> {
        let layers: [usize; LAYERS] = std::array::from_fn(|l| l);
        let mut w = vec![stacked(
            c.hidden,
            layers.map(|l| (format!("{}.attn.wkv.weight", at(l)), c.head_dim)),
            LeafForm::Fp8,
        )];
        w.extend(layers.map(|l| {
            one(
                format!("{}.attn.kv_norm.weight", at(l)),
                &[c.head_dim],
                LeafForm::Bf16,
            )
        }));
        w.push(one(
            WINDOW_ANGLES.into(),
            &[c.max_context_tokens, c.rope_dim],
            LeafForm::F32,
        ));
        in_format(c, w)
    }

    /// The graph for the model `c`.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn new(c: &DeepSeek4Config) -> Result<Keep, String> {
        let mut g = ModelGraph::default();
        let position = input(&mut g, slot::POSITION, 1)?;
        let row = input(&mut g, ROW, c.hidden)?;
        let mut b = Builder {
            c,
            g,
            named: BTreeMap::new(),
            token: None,
            position,
            each: 0,
        };
        let weights = b.leaves(Keep::tensors(c), 0)?;
        // The layers round the same row, so it is rounded once.
        let rounded = b.fp8(row, c.hidden)?;
        let names: [String; LAYERS] = std::array::from_fn(|l| format!("{}.attn.wkv.weight", at(l)));
        let mut rows = b.products::<LAYERS>(
            std::array::from_fn(|l| (&names[l][..], c.head_dim)),
            rounded,
            c.hidden,
            c.format,
        )?;
        for (l, row) in rows.iter_mut().enumerate() {
            *row = b.norm(&format!("{}.attn.kv_norm.weight", at(l)), *row, c.head_dim)?;
        }
        let mut kept = vec![];
        for row in rows {
            // The kernel that keeps a row looks its angles up itself.
            let angles = b.angles(WINDOW_ANGLES, None)?;
            kept.push(b.kept(row, angles)?);
        }
        let kept: [KeptParts; LAYERS] = kept.try_into().map_err(|_| "a row for each layer")?;
        b.g.emitting = kept.concat();
        Ok(Keep {
            graph: b.g,
            weights,
            position,
            row,
            kept,
        })
    }
}

/// **Part 3**: one row of a block.
#[derive(Clone, Debug)]
pub struct DraftBlock {
    /// The graph.
    pub graph: ModelGraph,
    /// The weight leaves, in the order of [`DraftBlock::tensors`].
    pub weights: Vec<NodeIxWire>,
    /// The row's token: the model's last one in the first row, and [`DrafterConfig::filler`] in the
    /// others.
    pub token: NodeIxWire,
    /// Its position: the first row's is the one after the last kept row of the model.
    pub position: NodeIxWire,
    /// The layers. What each keeps ([`BlockAttentionNodes::kept`]) is stored with the rows of
    /// [`Keep::kept`] of the same layer.
    pub layers: Vec<DeepSeek4Layer>,
    /// The last row, after the drafter's own norm.
    pub norm_out: NodeIxWire,
    /// The logits of this row's draft token, without what the token before it adds.
    pub logits: NodeIxWire,
}

impl DraftBlock {
    /// The tensors that the graph reads. The embedding table and the head are the model's.
    pub fn tensors(c: &DeepSeek4Config) -> Vec<NamedLeaf> {
        let mut w = vec![one(
            "embed.weight".into(),
            &[c.vocab, c.hidden],
            LeafForm::Bf16,
        )];
        w.extend((0..LAYERS).flat_map(|l| layer_tensors(c, &at(l), EntrySight::Window, false)));
        w.extend(last_tensors(c, &end()));
        w.push(one(
            "head.weight".into(),
            &[c.vocab, c.hidden],
            LeafForm::Bf16,
        ));
        w.push(one(
            WINDOW_ANGLES.into(),
            &[c.max_context_tokens, c.rope_dim],
            LeafForm::F32,
        ));
        in_format(c, w)
    }

    /// The graph for the model `c`.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn new(c: &DeepSeek4Config, d: &DrafterConfig) -> Result<DraftBlock, String> {
        let mut g = ModelGraph::default();
        let token = input(&mut g, slot::TOKEN, 1)?;
        let position = input(&mut g, slot::POSITION, 1)?;
        let mut b = Builder {
            c,
            g,
            named: BTreeMap::new(),
            token: Some(token),
            position,
            each: d.each,
        };
        let weights = b.leaves(DraftBlock::tensors(c), 0)?;
        let [_, mut copies] = b.embed()?;
        let mut layers = vec![];
        for l in 0..LAYERS {
            let nodes = b.layer(&at(l), EntrySight::Window, false, copies)?;
            copies = nodes.mix_experts.out;
            layers.push(nodes);
        }
        let [norm_out, logits] = b.last(&end(), copies)?;
        b.g.emitting = vec![logits];
        Ok(DraftBlock {
            graph: b.g,
            weights,
            token,
            position,
            layers,
            norm_out,
            logits,
        })
    }
}

/// **Part 4**: one draft token.
#[derive(Clone, Debug)]
pub struct DraftChain {
    /// The graph.
    pub graph: ModelGraph,
    /// The weight leaves, in the order of [`DraftChain::tensors`].
    pub weights: Vec<NodeIxWire>,
    /// The token before the draft token, the logits that the draft token is picked from, and the
    /// draft token.
    pub step: TokenStep,
    /// [`DraftBlock::logits`] of the draft token's row.
    pub row: NodeIxWire,
    /// What the token before adds to those logits.
    pub more: NodeIxWire,
}

impl DraftChain {
    /// The tensors that the graph reads.
    pub fn tensors(c: &DeepSeek4Config, d: &DrafterConfig) -> Vec<NamedLeaf> {
        let of = |part: &str| {
            one(
                format!("{}markov_head.{part}.weight", end()),
                &[c.vocab, d.rank],
                LeafForm::Bf16,
            )
        };
        in_format(c, vec![of("markov_w1"), of("markov_w2")])
    }

    /// The graph for the model `c`.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn new(c: &DeepSeek4Config, d: &DrafterConfig) -> Result<DraftChain, String> {
        let mut g = ModelGraph::default();
        let token = input(&mut g, slot::TOKEN, 1)?;
        let position = input(&mut g, slot::POSITION, 1)?;
        let settings = input(&mut g, slot::SETTINGS, SETTINGS_WORDS)?;
        let row = input(&mut g, ROW, c.vocab)?;
        let mut b = Builder {
            c,
            g,
            named: BTreeMap::new(),
            token: Some(token),
            position,
            each: 0,
        };
        let weights = b.leaves(DraftChain::tensors(c, d), 0)?;
        let (format, name) = (c.format, |part: &str| {
            format!("{}markov_head.{part}.weight", end())
        });
        let table = b.weight(&name("markov_w1"))?;
        let word = b.node(ops::LOOKUP, &[1, c.vocab, d.rank], &[token, table], d.rank)?;
        let more = b.matmul(&name("markov_w2"), word, [c.vocab, d.rank], format)?;
        // The draft token's row of the block, whole. This is the one node that reads the leaf, so
        // that a plan can say which of the block's rows it is.
        let of_block = b.slice(row, [1, c.vocab], 0, c.vocab)?;
        let logits = b.node(ops::ADD, &[c.vocab, 2, format], &[of_block, more], c.vocab)?;
        let sample = b.pick(logits, settings)?;
        b.g.emitting = vec![logits, sample];
        let step = TokenStep {
            token,
            position,
            settings,
            logits,
            sample,
            vocab: c.vocab,
        };
        Ok(DraftChain {
            graph: b.g,
            weights,
            step,
            row,
            more,
        })
    }
}
