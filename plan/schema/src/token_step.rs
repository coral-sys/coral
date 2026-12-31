//! What the graph of a language model that gives one token a step has whatever the model is: the
//! client's three inputs, the stages, the words of the rule that turns steps into a request's
//! tokens, and the ids of the ops of a dense decoder. A model crate builds its graph
//! ([`crate::graph::ModelGraph`]) and names the shared nodes in a [`TokenStep`].
use crate::config::{ConfigReader, ModelError, ModelSpec};
use crate::data::{GraphWire, HistoryWire, RegisteredSpecWire, StageWire};
use crate::graph::{Kind, ModelGraph};
use crate::ids::{BufferIxWire, NodeIxWire};
use crate::load::{with_load_step_of, LoadStepError, LOAD_EDGE};
use crate::model::{CheckpointTensorWire, LeafCodecWire, ReferenceModelWire, WeightSourceWire};

/// The op ids that a dense decoder uses. A model with other ops names those itself.
pub mod ops {
    /// A value the client gives each step; words `[slot]`.
    pub const INPUT: &str = "coral/input";
    /// A checkpoint tensor; words `[index, elements]`.
    pub const WEIGHT: &str = "coral/weight";
    /// Rows of a table chosen by number.
    pub const LOOKUP: &str = "coral/lookup";
    /// A card's part of a look-up in a table that lies cut by its rows on the cards: the token's
    /// row where this card has it, and zeros where another one has. Words: how many tokens, the
    /// rows of the card's part, their width, and the first of them in the whole table. Inputs: the
    /// tokens and the card's part of the table.
    pub const LOOKUP_ROWS: &str = "coral/lookup-rows";
    /// `x * W^T`.
    pub const MATMUL: &str = "coral/matmul";
    /// Root-mean-square normalization.
    pub const RMS_NORM: &str = "coral/rms-norm";
    /// A sum of tensors.
    pub const ADD: &str = "coral/add";
    /// `silu(gate) * up`.
    pub const GATED_SILU: &str = "coral/gated-silu";
    /// A slice of a value repeated: words `[width, start, len, times]`,
    /// `out[k] = in[start + k mod len]`.
    pub const REPEAT_SLICE: &str = "coral/repeat-slice";
    /// The rotary rotation of each head.
    pub const ROTATE: &str = "coral/rotate";
    /// Attention over the key and value members.
    pub const ATTENTION: &str = "coral/attention";
    /// The next token from the logits, the request's settings and the position.
    pub const SAMPLE: &str = "coral/sample";
    /// The pick of a network that only proposes: the first of the largest logits. It gives a token
    /// whatever they are, where a sampler says that one is not finite.
    pub const FIRST_LARGEST: &str = "coral/first-largest";
    /// The token a step computes on: the output of the step before if it is given, else the token
    /// in the input leaf; words `[vocabulary]`.
    pub const FEED_TOKEN: &str = "coral/feed-word";
    /// The first operator of a model whose prompt has tokens that stand for the rows of an
    /// auxiliary input of the request: a token's row of the table times a fraction, or that row.
    /// Words `[vocabulary, width, numerator, denominator, rows of a value, format]`.
    pub const LOOKUP_OR_AUX_INPUT: &str = "coral/lookup-or-auxiliary";
    /// The token step rule, the decode row's id.
    pub const SAMPLE_ONE: &str = "coral/sample-one";
}

/// The words of the one-token rule: the links, then the vocabulary. The writer and the reader both
/// have their list of this length.
pub(crate) const RULE_WORDS: usize = 17;

/// The stage of a step that emits the next token.
pub const STAGE_EMIT: u64 = 0;
/// The stage of a prompt step that only fills the kept values.
pub const STAGE_FILL: u64 = 1;
/// The load step's stage: every weight leaf, emitting nothing.
pub const STAGE_LOAD: u64 = 2;
/// The first of the stages behind these, each of a step that holds an auxiliary input of a request:
/// it takes in no token and emits nothing. A model of tokens alone has none.
pub const STAGE_VALUE: u64 = 3;

/// The client input slots.
pub mod slot {
    /// The token id.
    pub const TOKEN: u64 = 0;
    /// The position of the token in its sequence.
    pub const POSITION: u64 = 1;
    /// The request's seven sampling words: temperature, top-k, top-p, min-p, the stream's two
    /// halves, the seeded flag.
    pub const SETTINGS: u64 = 2;
    /// The row that a step of a [`Proposer`](super::Proposer) goes on from.
    pub const ROW: u64 = 3;
}

/// Words of the sampling settings leaf.
pub const SETTINGS_WORDS: u64 = 7;

/// The rotary table's tensor name in the target's table file.
pub const ROPE_TABLE: &str = "rope.cos_sin";

/// A checkpoint tensor: its name and its shape as stored (rows, then columns).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CheckpointTensor {
    /// The tensor's name in its file.
    pub name: String,
    /// Its shape, outermost first.
    pub shape: Vec<u64>,
}

/// Elements of a tensor of `shape`.
pub fn elements(shape: &[u64]) -> u64 {
    shape.iter().product()
}

/// The nodes of a step's graph that the rule and the client name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TokenStep {
    /// The token id leaf.
    pub token: NodeIxWire,
    /// The position leaf.
    pub position: NodeIxWire,
    /// The sampling settings leaf.
    pub settings: NodeIxWire,
    /// The logits.
    pub logits: NodeIxWire,
    /// The next token.
    pub sample: NodeIxWire,
    /// The vocabulary.
    pub vocab: u64,
}

impl TokenStep {
    /// The words of the `coral/sample-one` row for this graph: the sixteen link words, then the
    /// vocabulary. Across, within and the input edge are the one chain edge; the token leaf is the
    /// input, fed with the token the step before emitted; prompt steps are of [`STAGE_FILL`], the
    /// first output step and every step after it of [`STAGE_EMIT`]; the sample is the output;
    /// position and settings are the rule's leaves; the weights come over [`LOAD_EDGE`] from the
    /// step of [`STAGE_LOAD`]. No step reads the sample before it on the device, so the feed edge
    /// and the joining node are 0: [`TokenModel::fed`] writes them for one that does.
    pub fn rule_words(&self) -> Vec<u64> {
        let (fed, feeds, feed_edge, join) = (1, 0, 0, 0);
        let words: [u64; RULE_WORDS] = [
            0,
            0,
            0,
            self.token.0,
            STAGE_FILL,
            STAGE_EMIT,
            STAGE_EMIT,
            fed,
            self.sample.0,
            self.position.0,
            self.settings.0,
            LOAD_EDGE,
            STAGE_LOAD,
            feeds,
            feed_edge,
            join,
            self.vocab,
        ];
        words.to_vec()
    }

    /// How a part of a proposing network with this step picks its token.
    pub fn pick(&self) -> ProposerSampling {
        ProposerSampling {
            settings: self.settings,
            proposed_token: self.sample,
            vocab: self.vocab,
        }
    }

    /// The number format of each client input and of the sampled token, as the client and the
    /// decode rule write them.
    pub fn leaf_codecs(&self) -> Vec<LeafCodecWire> {
        [
            (self.token, "coral/i32"),
            (self.position, "coral/i64"),
            (self.settings, "coral/u32"),
            (self.sample, "coral/i64"),
        ]
        .map(|(node, id)| LeafCodecWire {
            node,
            codec: RegisteredSpecWire {
                id: id.to_string(),
                attributes: vec![],
            },
        })
        .into()
    }

    /// The graph `g` as plan data, with two stages over the same nodes. A step of stage
    /// [`STAGE_EMIT`] computes every node and emits the next token: a request's last prompt step
    /// and every step after it. A step of stage [`STAGE_FILL`], a prompt step before the last, only
    /// fills the kept values: it computes neither the logits nor the sample, and emits nothing. The
    /// rule says which stage a step has.
    pub fn graph_data(&self, g: &ModelGraph) -> Result<GraphWire, LoadStepError> {
        let all: Vec<u64> = (0..g.nodes.len() as u64).collect();
        let skip = [self.logits.0, self.sample.0, self.settings.0];
        let fill = all.iter().copied().filter(|n| !skip.contains(n)).collect();
        let g1 = GraphWire {
            nodes: g.node_data(),
            kinds: g.kinds(),
            laws: vec![],
            parts: vec![],
            stages: vec![
                StageWire {
                    nodes: all,
                    outputs: vec![self.sample.0],
                },
                StageWire {
                    nodes: fill,
                    outputs: vec![],
                },
            ],
            lens: g.lens(),
            hist: HistoryWire {
                pad: None,
                padded: vec![],
            },
        };
        // Every weight leaf sits in the load step (stage STAGE_LOAD), read on the load edge, and
        // with it what that step makes of one.
        let made: Vec<u64> = g.loaded.iter().map(|n| n.0).collect();
        with_load_step_of(g1, &made).map(|(g1, _)| g1)
    }
}

/// **A store of what outlives a step**: numbered units that are taken and given back together. Unit
/// `u` of the store is unit `u` of each of its [regions](RegionWire).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StoreWire {
    /// Cells a unit has: `None`, one a token, as many as the card's page has rows; `Some(n)`, `n`
    /// states.
    pub cells: Option<u64>,
    /// How many steps a step reads: `None`, all; `Some(b)`, of a store of states the `b` older
    /// ones, held against the graph; of a store of pages the last `b`, itself among them, as an
    /// attention's window counts. What an attention leaves out is its operator's to say; this
    /// number is told to the store's kernels, and the pages that a request gives back behind its
    /// window are counted by it.
    pub steps_read: Option<u64>,
    /// A record writes the new value over the one it read, so a request needs one unit and no
    /// other. That a kernel reads a cell before it writes it is the plan check's to prove.
    pub in_place: bool,
}

/// **One buffer of a store.** A value lies in one region, at the same place in each cell, and the
/// place of each of its numbers there depends on the number's index alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegionWire {
    /// Its store.
    pub store: u64,
    /// Bytes of one cell: all that is kept in this buffer of one token, or one state.
    pub cell_bytes: u64,
    /// Whether the model's step keeps values here, of which the plans say where they lie. `false`:
    /// rows of a [`Proposer`] alone, of which no plan says a value.
    pub has_stated_values: bool,
}

/// **What a server's plans are built from, whatever the model is.** A model's crate makes one from
/// the checkpoint's `config.json`.
#[derive(Clone, Debug)]
pub struct TokenModel {
    /// The graph of one step.
    pub graph: ModelGraph,
    /// The reference model: the graph as plan data, its rows, weights and number formats.
    pub reference: ReferenceModelWire,
    /// The stores of what outlives a step.
    pub stores: Vec<StoreWire>,
    /// The buffers of those stores.
    pub regions: Vec<RegionWire>,
    /// The region of each node that keeps a value or reads a kept one. Another node of the layer
    /// may name it too.
    pub region_of: Vec<Option<u64>>,
    /// The longest context, in tokens.
    pub max_context_tokens: u64,
    /// How a prompt goes in.
    pub prompt: PromptForm,
}

/// **A small network that a model's checkpoint has beside the model**: it proposes the tokens after
/// the next one from the model's rows and the next token, on the devices that the model has.
#[derive(Clone, Debug)]
pub struct Proposer {
    /// Its parts, in the order that a record runs them. A record of more passes than there are
    /// parts runs the last one again, each time from what it made before.
    pub parts: Vec<ProposerPart>,
    /// The node of the model whose row the first part goes on from.
    pub start_node: NodeIxWire,
}

/// Which rows a part of a [`Proposer`] has in a record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TokenRule {
    /// Each row of the model's record before it, with the token behind that row, which the host
    /// gives. So what the part keeps has no hole.
    Every,
    /// So many rows for each request that wants proposed tokens, at the places behind its last
    /// token. The first has that token, the others the token `token`.
    Block {
        /// Rows a request.
        tokens: u64,
        /// The token of every row but the first.
        token: u32,
    },
    /// One row for each request that wants proposed tokens. Its token is the one proposed before,
    /// or the request's last token where no part has proposed one yet. Behind a
    /// [`TokenRule::Block`] the first such pass reads the first row that the block made of the
    /// request, the second the next one: a table names it. One `coral/slice` of that whole row
    /// takes it out, and the part hands the block on.
    One,
}

/// Where the host puts the inputs of one pass of a [`ProposingPlanLayout`]. The leaves are given by
/// their nodes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PassLayout {
    /// The rule for its rows.
    pub tokens: TokenRule,
    /// The token of each row. A pass that follows a proposed token takes that one instead, where
    /// its table says so.
    pub token: Option<u64>,
    /// The position of each row.
    pub place: Option<u64>,
    /// The settings by which it picks its token.
    pub settings: Option<u64>,
    /// The first byte of its proposed tokens in what the host reads: 64-bit words, one for each row
    /// that emits, in the pick table's order. `None`: it gives none.
    pub proposed_tokens: Option<u64>,
    /// How many positions of a request its rows look back over at most, their own included; 0: all.
    /// `None`: no row reads another one.
    pub reach: Option<u64>,
    /// Of a pass with one row for each request: how many positions that row is after the one that
    /// gives the first proposed token. **0: it is that row again.** An earlier pass has stored its
    /// key and value; this one reads them and stores none. The planner says it where it makes the
    /// pass: two networks whose passes look alike may differ in this alone. 0 also for a pass with
    /// other rows, which it says nothing of.
    pub ahead: u64,
}

/// **A plan that proposes tokens**, as the host that writes its passes has to know it. It runs one
/// pass after the other.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ProposingPlanLayout {
    /// Its index in the deployment.
    pub plan: u64,
    /// Whether a pick table says which rows of the first pass give a proposed token. Without one
    /// all of them do.
    pub has_pick_table: bool,
    /// What each pass takes from the host and gives back.
    pub passes: Vec<PassLayout>,
    /// Every table that the host writes for a plan invocation.
    pub tables: Vec<PassTable>,
}

/// A table that the host writes for a pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PassTable {
    /// The host buffer that it is in.
    pub buffer: BufferIxWire,
    /// Its first byte there.
    pub at: u64,
    /// The index of its pass.
    pub pass: u64,
    /// What is in it.
    pub words: PassWords,
}

/// What a [`PassTable`] has in it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PassWords {
    /// The token of each row.
    Token,
    /// The position of each row in its request.
    Place,
    /// The position of each row that gives a proposed token.
    PickedPlace,
    /// How each row's token is picked.
    Settings,
    /// How the token of each row that gives a proposed token is picked.
    PickedSettings,
    /// How many cached positions each request has after the pass.
    Lens,
    /// Each request's first row, and the end.
    Starts,
    /// The first position from which a request's rows in the cache may be read. The engine fills in
    /// the number.
    FirstRow,
    /// Where in the cache each row's keys and values go; -1 for an unused row.
    Slots,
    /// The rows that give a proposed token.
    PickRows,
    /// Whether a row continues from a proposed token of the pass before.
    Has,
    /// Which proposed token that is.
    Src,
    /// A number that no kernel writes and that must be at least this large. The engine writes the
    /// same number for a serving plan. The plan says the bound only as a fact on the GPU's copy of
    /// the table, which the host's buffer does not lead to.
    AtLeast(i64),
}

/// How a part of a [`Proposer`] picks its token.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ProposerSampling {
    /// The leaf with the settings.
    pub settings: NodeIxWire,
    /// The proposed token.
    pub proposed_token: NodeIxWire,
    /// The vocabulary.
    pub vocab: u64,
}

/// One part of a [`Proposer`]: a graph, and the rows that it runs on.
#[derive(Clone, Debug)]
pub struct ProposerPart {
    /// Its rows.
    pub tokens: TokenRule,
    /// The graph of one step of it.
    pub graph: ModelGraph,
    /// The leaf with the token of each row. `None`: it reads no token.
    pub token: Option<NodeIxWire>,
    /// The leaf with the place of each row in its request.
    pub position: Option<NodeIxWire>,
    /// How it proposes a token. `None`: it proposes none.
    pub pick: Option<ProposerSampling>,
    /// The leaf that holds the row that a step goes on from: what the pass before made, for the
    /// first the model's.
    pub input_node: Option<NodeIxWire>,
    /// What the next pass goes on from. It may be `row` itself, handed on.
    pub output_node: NodeIxWire,
    /// What it keeps for a later part and does not read itself, in the order in which it is stored:
    /// what a kernel stores together stands together.
    pub stored_nodes: Vec<NodeIxWire>,
    /// What each of several cards computes whole, though the model's lines would cut it: a small
    /// product whose readers take its row whole.
    pub unsplit_nodes: Vec<NodeIxWire>,
    /// Each weight leaf, and the leaf of the model's graph that holds it.
    pub weights: Vec<(NodeIxWire, NodeIxWire)>,
    /// The region of what each of its nodes keeps or reads of what is kept, among those of the
    /// model's stores. No node of the model has it.
    pub region_by_node: Vec<Option<u64>>,
}

impl ProposerPart {
    /// The leaves that the host fills: the token, the place and the settings.
    pub fn filled(&self) -> [Option<NodeIxWire>; 3] {
        [self.token, self.position, self.pick.map(|p| p.settings)]
    }

    /// The number format of each of them and of the proposed token, as [`TokenStep::leaf_codecs`]
    /// has them.
    pub fn leaf_codecs(&self) -> Vec<LeafCodecWire> {
        let [token, place, settings] = self.filled();
        let all = [
            (token, "coral/i32"),
            (place, "coral/i64"),
            (settings, "coral/u32"),
            (self.pick.map(|p| p.proposed_token), "coral/i64"),
        ];
        let row = |(node, id): (Option<NodeIxWire>, &str)| {
            Some(LeafCodecWire {
                node: node?,
                codec: RegisteredSpecWire {
                    id: id.to_string(),
                    attributes: vec![],
                },
            })
        };
        all.into_iter().filter_map(row).collect()
    }
}

/// What stands before the names of the tensors of a [`Proposer`] from another checkpoint, and
/// before its settings: its own files have tensors and keys of the same names as the model's.
pub const PROPOSER_PREFIX: &str = "drafter.";

/// The table of angles of such a network. `coral pin` makes it, as the model's.
pub const PROPOSER_ANGLES: &str = "drafter.rope.cos_sin";

/// The graph of one step of a part of a [`ProposerInTwo`], and its leaves.
#[derive(Clone, Debug)]
pub struct ProposerStep {
    /// The graph.
    pub graph: ModelGraph,
    /// Its weight leaves, each with the tensor that it holds. A tensor of the model's has the
    /// model's name.
    pub weights: Vec<(NodeIxWire, CheckpointTensor)>,
    /// The token after the row's.
    pub token: NodeIxWire,
    /// The row's position.
    pub position: NodeIxWire,
    /// The row that the step goes on from.
    pub row: NodeIxWire,
    /// The key as it is kept, and the value.
    pub kept: [NodeIxWire; 2],
}

/// How the second part of a [`ProposerInTwo`] goes on.
#[derive(Clone, Copy, Debug)]
pub struct ProposerOnward {
    /// The node that reads what is kept.
    pub attention: NodeIxWire,
    /// The row that the next step goes on from.
    pub made: NodeIxWire,
    /// How a token is picked.
    pub pick: ProposerSampling,
}

/// **A model, and a one-layer network from another checkpoint that is trained on its rows, as the
/// model's crate has them.** The network runs in two parts. The first makes its key and value for
/// every row of the model, those of a prompt too, without a query. The second is its whole step for
/// one row of a request, once for each proposed token. The first such step takes the last row of
/// the first part once more, at the position behind it: every pass writes only behind what the one
/// before it wrote.
///
/// In a served checkpoint its tensors stand beside the model's, under names that begin with
/// [`PROPOSER_PREFIX`], and its published settings in the object `drafter` of the `config.json`.
#[derive(Clone, Debug)]
pub struct ProposerInTwo {
    /// The model, with the nodes that give the network's first row, if it has such, after its own,
    /// and their weights after its own.
    pub model: TokenModel,
    /// The model's step.
    pub step: TokenStep,
    /// The node whose row the network goes on from.
    pub start_node: NodeIxWire,
    /// The first part, for every row.
    pub keep: ProposerStep,
    /// The second, for one row of a request.
    pub propose: ProposerStep,
    /// How it goes on.
    pub onward: ProposerOnward,
    /// The tensors that hold whole numbers of 32 bits. Every other one is in the model's format.
    pub whole_numbers: &'static [&'static str],
}

/// The leaf of the model's graph that holds `t`: the model's own where it has the tensor, else a
/// new one after all others, in the model's format.
fn held(
    model: &mut TokenModel,
    t: &CheckpointTensor,
    whole_numbers: bool,
) -> Result<NodeIxWire, String> {
    let rows = &mut model.reference.data.weights;
    let named = |w: &&WeightSourceWire| matches!(&w.tensors[..], [one] if one.name == t.name);
    if let Some(w) = rows.iter().find(named) {
        return if w.tensors[0].shape == t.shape {
            Ok(w.node)
        } else {
            Err(format!("{}: the model has it in another shape", t.name))
        };
    }
    let len = elements(&t.shape);
    let op = model
        .graph
        .op_index(ops::WEIGHT, &[rows.len() as u64, len], Kind::Weight)?;
    let node = model.graph.node(op, &[], len)?;
    let first = rows.first().ok_or("a model without weights")?.clone();
    let tensors = vec![CheckpointTensorWire {
        name: t.name.clone(),
        shape: t.shape.clone(),
    }];
    let mut row = WeightSourceWire {
        node,
        tensors,
        scales: None,
        ..first
    };
    if whole_numbers {
        (row.dtype, row.codec.id) = ("I32".into(), "coral/i32".into());
    }
    rows.push(row);
    Ok(node)
}

impl ProposerInTwo {
    /// The model and the network as the plan builder takes them. The model's nodes are the same,
    /// stand before all that is added, and read none of it. What the network keeps lies in one more
    /// region of the store that has every page, so it stays with a page that a later request finds
    /// again.
    ///
    /// # Errors
    /// A tensor of the model's that a part wants in another shape, and a graph that the builder
    /// refuses.
    pub fn joined(self) -> Result<(TokenModel, Proposer), String> {
        let ProposerInTwo {
            mut model,
            step,
            start_node,
            keep,
            propose,
            onward,
            whole_numbers,
        } = self;
        let region = model.regions.len() as u64;
        let element = if model
            .reference
            .data
            .weights
            .first()
            .is_some_and(|w| w.dtype == "BF16")
        {
            2
        } else {
            4
        };
        let numbers: u64 = keep
            .kept
            .iter()
            .map(|n| keep.graph.nodes[n.0 as usize].len)
            .sum();
        model.regions.push(RegionWire {
            store: 0,
            cell_bytes: numbers * element,
            has_stated_values: false,
        });
        let mut part = |p: ProposerStep,
                        rows: TokenRule,
                        onward: Option<ProposerOnward>|
         -> Result<ProposerPart, String> {
            let of = |(n, t): &(NodeIxWire, CheckpointTensor)| {
                Ok((
                    *n,
                    held(&mut model, t, whole_numbers.contains(&t.name.as_str()))?,
                ))
            };
            let weights = p
                .weights
                .iter()
                .map(of)
                .collect::<Result<Vec<_>, String>>()?;
            let there = |n: u64| {
                p.kept.contains(&NodeIxWire(n)) || onward.is_some_and(|d| d.attention.0 == n)
            };
            Ok(ProposerPart {
                tokens: rows,
                weights,
                region_by_node: (0..p.graph.nodes.len() as u64)
                    .map(|n| there(n).then_some(region))
                    .collect(),
                token: Some(p.token),
                position: Some(p.position),
                pick: onward.map(|d| d.pick),
                input_node: Some(p.row),
                // The first part hands its row on.
                output_node: onward.map_or(p.row, |d| d.made),
                // The second reads back what it keeps, so its graph says it.
                stored_nodes: if onward.is_some() {
                    vec![]
                } else {
                    p.kept.to_vec()
                },
                unsplit_nodes: vec![],
                graph: p.graph,
            })
        };
        let parts = vec![
            part(keep, TokenRule::Every, None)?,
            part(propose, TokenRule::One, Some(onward))?,
        ];

        let data = &mut model.reference.data;
        data.ops = model.graph.registered_specs();
        data.graph = step
            .graph_data(&model.graph)
            .map_err(|e| format!("{e:?}"))?;
        model.region_of.resize(model.graph.nodes.len(), None);
        Ok((model, Proposer { parts, start_node }))
    }
}

/// A table that `coral pin` makes and writes beside the checkpoint, as one tensor of its file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MadeTable {
    /// The tensor's name.
    pub name: &'static str,
    /// Its dtype text: `BF16`, `F32` or `F8_E4M3`.
    pub dtype: &'static str,
    /// Its shape, outermost first.
    pub shape: Vec<u64>,
    /// Its bytes.
    pub bytes: Vec<u8>,
}

/// A matrix of the checkpoint that `coral pin` writes once more, in FP8. What the model's crate
/// says of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fp8WeightCopy {
    /// The file that gets the two tensors and nothing else: a file that stands beside a checkpoint
    /// is never written anew, so a new tensor needs a new one.
    pub file: &'static str,
    /// The matrix, which the checkpoint has in 16-bit brain floats.
    pub source: CheckpointTensor,
    /// The name of the codes, of the matrix's shape.
    pub codes: &'static str,
    /// The name of the scales, in 32 bits: rows of blocks, then blocks of a row.
    pub scales: &'static str,
    /// The rows and the columns that have one scale.
    pub block: [u64; 2],
}

/// How a prompt goes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptForm {
    /// In pieces of many tokens.
    Pieces,
    /// One token a step, as the words after it: what the server has no class of pieces for. The
    /// words before the last give no output, so the plan builder asks for the kernels of
    /// `ModelGraph::emitting` for the output steps only
    /// ([`StepsWire::Emitting`](crate::kernel::StepsWire::Emitting)), at every size of a record.
    OneToken,
}

/// **A model as a server takes it**: what a model's crate says beside its [`ModelSpec`]. The
/// checkpoint's `config.json` is read by `read`, and by `tables` again, each time by a reader of
/// its own.
pub trait TokenFamily: ModelSpec + Sync {
    /// The model of a configuration. Refused: what [`ModelSpec::reference`] refuses, and a key that
    /// no part of the model reads.
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError>;

    /// The tables that the checkpoint must carry beside its own weights, each made and checked.
    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String>;

    /// The matrices of the checkpoint that `coral pin` writes once more in FP8, each into a file of
    /// its own: none, unless the model has a network that reads one. A model around another hands
    /// on the other's.
    fn coded_copies(&self, _source: ConfigReader) -> Result<Vec<Fp8WeightCopy>, String> {
        Ok(vec![])
    }

    /// The codes and the scales of `copy`, whose matrix has the bytes `bf16`. That is a format's
    /// arithmetic and no model's: an application gives a model that asks for copies with a format's
    /// crate around it (`std/formats/fp8-copies`), and a model around another hands on the other's.
    ///
    /// # Errors
    /// The bytes are no such matrix, or, as here, no format writes the copy.
    fn coded(&self, copy: &Fp8WeightCopy, _bf16: &[u8]) -> Result<[MadeTable; 2], String> {
        Err(format!(
            "{}: the application names no format that writes it",
            copy.file
        ))
    }
}

/// The vocabulary in the words of the token rule: the last of as many as [`TokenStep::rule_words`]
/// writes, behind which whole [kinds of value](AuxiliaryInputKindWire) may stand, and
/// [the most steps of a record](steps_of). `None`: they are not such words, or name no token.
pub fn vocab_of(words: &[u64]) -> Option<u32> {
    let (first, more) = words.split_at_checked(RULE_WORDS)?;
    let whole = more.len() % KIND_WORDS <= 1 && more.len() <= MOST_KINDS * KIND_WORDS + 1;
    let steps = steps_of(words);
    let vocab = first.last().filter(|_| whole && steps.is_some())?;
    u32::try_from(*vocab).ok().filter(|n| *n > 0)
}

/// **The parameters of a request, as the token rule reads them**: `each` gets the name and the
/// 32-bit words of one after the other. `max_new`: the most tokens of the answer. `sampling`:
/// temperature, top-k as an `i32`, top-p and min-p as `f32` bits. `stop`: the tokens that end the
/// answer, left out where there are none. `seed`: its low and its high half, left out where the
/// client sent none. The rule's reader has the same (`coral_decode_rules::token::shared`).
pub fn params_of(
    max_new: u32,
    sampling: [u32; 4],
    stop: &[u32],
    seed: Option<u64>,
    mut each: impl FnMut(&'static str, &[u32]),
) {
    each("max_new", &[max_new]);
    each("sampling", &sampling);
    if !stop.is_empty() {
        each("stop", stop);
    }
    if let Some(seed) = seed {
        each("seed", &[(seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32]);
    }
}

/// The most steps that a record adds to a request, in the words of the token rule: the last word
/// where one stands behind the kinds of value, else 1. `None`: a word that says less than two
/// there, or more than the rule takes. The rule's reader has the same
/// (`coral_decode_rules::token::rule::steps_in`).
pub fn steps_of(words: &[u64]) -> Option<u64> {
    let more = words.get(RULE_WORDS..)?;
    match more.last() {
        Some(steps) if more.len() % KIND_WORDS == 1 => {
            Some(*steps).filter(|n| (2..=MOST_STEPS).contains(n))
        }
        _ => Some(1),
    }
}

/// The most steps that the rule takes.
const MOST_STEPS: u64 = 65_535;

/// **The model for a server whose records may add up to `more` steps to a request beside its next
/// one**, as one that proposes tokens. Its token rules have [one word](steps_of) more and nothing
/// else is another. With `more` 0 it is the model itself.
///
/// # Errors
/// With `more` over 0, a step rule that is not the token rule, by its name.
pub fn with_more_steps(
    mut reference: ReferenceModelWire,
    more: u64,
) -> Result<ReferenceModelWire, String> {
    if more > 0 {
        for rule in &mut reference.data.decode {
            if rule.id != ops::SAMPLE_ONE {
                return Err(format!(
                    "the step rule {} is not {}, which alone has a word for the steps of a record",
                    rule.id,
                    ops::SAMPLE_ONE
                ));
            }
            rule.attributes.push(more.saturating_add(1));
        }
    }
    Ok(reference)
}

/// **The token rules of a server that proposes no token**, whatever its plans have room for: those
/// of `decode` without [the word](steps_of) that says how many steps a record adds. So each takes
/// one token of a request a step, as if the model had never been
/// [one with more steps](with_more_steps).
pub fn one_token_a_step(decode: &mut [RegisteredSpecWire]) {
    let more = |r: &&mut RegisteredSpecWire| {
        r.id == ops::SAMPLE_ONE && steps_of(&r.attributes).is_some_and(|n| n > 1)
    };
    for r in decode.iter_mut().filter(more) {
        r.attributes.pop();
    }
}

/// How many words a kind of value has behind those of the rule. The rule's reader has its list of
/// them too (`coral_decode_rules::token::rule`), and refuses other lengths.
const KIND_WORDS: usize = 14;

/// How many kinds the rule takes.
const MOST_KINDS: usize = 4;

/// The names of the auxiliary inputs of a request, by the place of their kind in the rule's words:
/// the rule's reader has the same ones and takes no other (`coral_decode_rules::token::rule`).
pub const KIND_NAMES: [&str; MOST_KINDS] = ["value-0", "value-1", "value-2", "value-3"];

/// The [kinds of value](AuxiliaryInputKindWire) that the words of a one-token rule name, in their
/// order: none behind those of a text's rule. `None`: they are not such words.
pub fn kinds_of(words: &[u64]) -> Option<Vec<AuxiliaryInputKindWire>> {
    vocab_of(words)?;
    words[RULE_WORDS..]
        .chunks_exact(KIND_WORDS)
        .map(AuxiliaryInputKindWire::of)
        .collect()
}

/// The number format in which a request has an auxiliary input.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AuxiliaryInputFormatWire {
    /// The row of the model's table of number formats.
    Row(u64),
    /// Bytes.
    Bytes,
    /// 32-bit words.
    Words,
}

/// The tokens of a prompt that stand for the rows of a value: `first + k` for row `k`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaceholderTokensWire {
    /// The token of row 0.
    pub first_token: u64,
    /// How many rows a value has.
    pub tokens: u64,
    /// All of them are computed in one record, and each may read each.
    pub computed_together: bool,
}

/// **A kind of auxiliary input that a request may have**, as the model says it to the step rule.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AuxiliaryInputKindWire {
    /// The edge from a step to the one that holds the value that it uses.
    pub edge: u64,
    /// The stage of that step.
    pub stage: u64,
    /// The leaf that takes the value in.
    pub leaf: NodeIxWire,
    /// Its number format.
    pub format: AuxiliaryInputFormatWire,
    /// Its shape, outermost first.
    pub shape: Vec<u64>,
    /// `None`: a value is for the whole request.
    pub places: Option<PlaceholderTokensWire>,
}

impl AuxiliaryInputKindWire {
    /// The kind that `words` name, as [`AuxiliaryInputKindWire::words`] writes them. `None`: it
    /// writes no such words.
    fn of(words: &[u64]) -> Option<AuxiliaryInputKindWire> {
        let [edge, stage, leaf, format, codec, rank, a, b, c, d, has, first, rows, together] =
            *words
        else {
            return None;
        };
        let format = match format {
            0 => AuxiliaryInputFormatWire::Row(codec),
            1 => AuxiliaryInputFormatWire::Bytes,
            2 => AuxiliaryInputFormatWire::Words,
            _ => return None,
        };
        let shape = [a, b, c, d].get(..usize::try_from(rank).ok()?)?.to_vec();
        let places = (has == 1).then_some(PlaceholderTokensWire {
            first_token: first,
            tokens: rows,
            computed_together: together == 1,
        });
        let kind = AuxiliaryInputKindWire {
            edge,
            stage,
            leaf: NodeIxWire(leaf),
            format,
            shape,
            places,
        };
        kind.words().is_ok_and(|w| w == words).then_some(kind)
    }

    /// The words that stand for the kind behind those of [`TokenStep::rule_words`].
    ///
    /// # Errors
    /// The value has more than four dimensions, or none.
    pub fn words(&self) -> Result<[u64; KIND_WORDS], String> {
        let AuxiliaryInputKindWire {
            edge,
            stage,
            leaf,
            format,
            shape,
            places,
        } = self;
        if !(1..=4).contains(&shape.len()) {
            return Err(format!(
                "a value of {} dimensions, and the step rule's words have room for four",
                shape.len()
            ));
        }
        let (format, codec) = match format {
            AuxiliaryInputFormatWire::Row(row) => (0, *row),
            AuxiliaryInputFormatWire::Bytes => (1, 0),
            AuxiliaryInputFormatWire::Words => (2, 0),
        };
        let at = |i: usize| shape.get(i).copied().unwrap_or(0);
        let (has, first, rows, together) = places.map_or((0, 0, 0, 0), |p| {
            (1, p.first_token, p.tokens, u64::from(p.computed_together))
        });
        let rank = shape.len() as u64;
        Ok([
            *edge,
            *stage,
            leaf.0,
            format,
            codec,
            rank,
            at(0),
            at(1),
            at(2),
            at(3),
            has,
            first,
            rows,
            together,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **What a kind writes is read back**, each part of it, and behind the words of a text's rule
    /// there is none. Refused: a kind cut short, and one that nobody writes: a format, a rank and a
    /// flag past the last. A rule without a word for the steps of a record is refused by its name,
    /// and not passed over.
    #[test]
    fn more_steps_of_another_rule_are_refused_by_its_name() {
        let other = RegisteredSpecWire {
            id: "t/other".into(),
            attributes: vec![],
        };
        let reference = ReferenceModelWire {
            data: crate::model::ModelWire {
                graph: GraphWire {
                    nodes: vec![],
                    kinds: vec![],
                    laws: vec![],
                    parts: vec![],
                    stages: vec![],
                    lens: vec![],
                    hist: HistoryWire {
                        pad: None,
                        padded: vec![],
                    },
                },
                ops: vec![],
                decode: vec![other.clone()],
                weights: vec![],
                leaves: vec![],
            },
            codecs: vec![],
        };
        let why = with_more_steps(reference.clone(), 3).expect_err("a rule that it does not know");
        assert!(
            why.contains("the step rule t/other is not coral/sample-one"),
            "{why}"
        );
        let same = with_more_steps(reference, 0).expect("no step more");
        assert_eq!(same.data.decode, [other]);
    }

    #[test]
    fn the_kinds_of_a_rules_words_are_read_back() {
        let picture = AuxiliaryInputKindWire {
            edge: 3,
            stage: 4,
            leaf: NodeIxWire(77),
            format: AuxiliaryInputFormatWire::Bytes,
            shape: vec![3, 896, 896],
            places: Some(PlaceholderTokensWire {
                first_token: 100,
                tokens: 256,
                computed_together: true,
            }),
        };
        let whole = AuxiliaryInputKindWire {
            format: AuxiliaryInputFormatWire::Row(2),
            shape: vec![5],
            places: None,
            ..picture.clone()
        };
        let text = [[0; RULE_WORDS - 1].as_slice(), &[100]].concat();
        assert_eq!(kinds_of(&text), Some(vec![]));
        let both = [
            &text[..],
            &picture.words().expect("three"),
            &whole.words().expect("one"),
        ]
        .concat();
        assert_eq!(kinds_of(&both), Some(vec![picture, whole]));
        assert_eq!(kinds_of(&both[..both.len() - 1]), None);
        // The most steps of a record stand behind them, and only where they are two or more.
        for words in [&text, &both] {
            let with = |steps: u64| [&words[..], &[steps]].concat();
            assert_eq!((steps_of(words), steps_of(&with(6))), (Some(1), Some(6)));
            assert_eq!(
                (kinds_of(&with(6)), vocab_of(&with(6))),
                (kinds_of(words), Some(100))
            );
            // And go for a server that proposes no token, from the token rule alone.
            let row = |id: &str, words: Vec<u64>| RegisteredSpecWire {
                id: id.to_string(),
                attributes: words,
            };
            let mut rules = [
                row(ops::SAMPLE_ONE, with(6)),
                row(ops::SAMPLE_ONE, words.clone()),
                row("other", with(6)),
            ];
            one_token_a_step(&mut rules);
            let one = row(ops::SAMPLE_ONE, words.clone());
            assert_eq!(rules, [one.clone(), one, row("other", with(6))]);
            for steps in [0, 1, MOST_STEPS + 1] {
                assert_eq!(
                    (steps_of(&with(steps)), vocab_of(&with(steps))),
                    (None, None),
                    "{steps}"
                );
            }
        }
        for (at, word) in [(3, 3), (5, 5), (5, 0), (10, 2), (13, 2)] {
            let mut wrong = both.clone();
            wrong[RULE_WORDS + at] = word;
            assert_eq!(kinds_of(&wrong), None, "word {at} is {word}");
        }
    }
}
