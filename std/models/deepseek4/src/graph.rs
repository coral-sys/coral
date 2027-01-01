//! The reference graph of one token step of DeepSeek-V4-Flash, after the authors'
//! `inference/model.py` and `inference/kernel.py` (revision 7872f01b of the `-0731` release). The
//! names from their code in the comments below are theirs. [`DeepSeek4`] is its [`ModelSpec`]. The
//! graph is the model's specification: a plan builder takes it and its rows as given and only
//! appends rows.
//!
//! **What a token leaves for later ones.** In every layer it leaves one row, which attention reads
//! while the token is in the window. A layer that sees further also keeps the raw rows from which
//! entries are made, and the entries.
//!
//! **An entry stands for a block of tokens, and in this graph every step makes one.** The authors
//! make an entry when a block closes. A node of a graph has the same length at every step, so the
//! graph makes an entry in each step: the authors' formula over the last rows
//! (`coral/block-entry`), by their place counted from the end. In the step that closes a block,
//! those are the rows of that block, and the value is the authors' entry. In any other step it is a
//! value that nothing reads: attention and the index read only the entries of closing steps
//! ([`Reach::Ends`]), the current step among them, and only those are kept.
//!
//! **The index** (`Indexer.forward`) compares a token's query with entries of its own, a short
//! vector for each block of 4 tokens, and names the best few by their number among the closed
//! blocks. Attention reads those entries and no others. If fewer blocks are closed than the index
//! chooses, the numbers left over are -1. If the longest sequence of a target closes no more blocks
//! than the index chooses, the graph has no index (`DeepSeek4Config::leaves_entries_out`):
//! attention then reads all entries, which are the ones that an index would name. Among equal
//! scores, the relation of a choice (`coral/block-choice`) allows any.
//!
//! **In five places the graph has the formula of vLLM 0.34.0, as its kernels for an H100 compute
//! it, and not the authors'.** This crate's README says what was measured of them.
//! - The index rounds the query and the entry to FP8, with one scale for each row. The authors
//!   first spread each over all its numbers by a Hadamard matrix and then round to FP4, with a
//!   scale for every 32 numbers. The matrix changes no product of two rows, so both are roundings
//!   of the same scores, and they may name different entries.
//! - Attention's result, rotated back, is rounded to FP8 before the grouped product: [`FP8_BLOCK`]
//!   numbers share a scale, which is a power of two and never below `2^-42`. The authors do not
//!   round it, and note beside that line that it "could do FP8 einsum here for better perf".
//! - Before an expert's last product, the numbers that it computed inside are rounded to FP8 by the
//!   scale `largest / 448` itself, but never by one below `10^-30`. The authors take the next power
//!   of two above it.
//! - An expert's share is multiplied in after that product. The authors multiply it in before that
//!   rounding (`Expert.forward`).
//! - The input of every other FP8 and FP4 product is rounded with no scale below `2^-33`, where the
//!   authors' least is `2^-22`. This changes numbers below `2^-28`, by at most `2^-32`.
//!
//! **Where a value is laid out differently from the authors':**
//! - Rotation: each head is cut into two slices, the last one is rotated, and both are joined
//!   again. The authors rotate it in place.
//! - A row that later tokens read is three values, as a kernel has it in memory: the FP8 numbers,
//!   their scales, and the rotated numbers. The authors keep the product of the first two, and the
//!   third, in one row. Attention multiplies and joins them.
//! - A row that several products read is rounded once. The authors' `linear` rounds it in each
//!   product again, to the same numbers.
//! - The index gives an entry's number among the entries, not the position of a row in the authors'
//!   cache. `get_window_topk_idxs` and the `offset` are how their code finds a row there.
//! - The experts: the authors sort the tokens by expert. The graph describes one token, with one
//!   operator (`coral/rounded-experts-and-product`) that adds the results of the chosen experts,
//!   each multiplied by its share, and the result of the shared expert.
//! - The logits are in the model's own format, 16-bit floats in the published file. The authors
//!   compute them as 32-bit floats (`ParallelHead`). So two tokens may have equal logits here and
//!   not there.
//! - The results of the chosen experts and of the shared expert are added and stored once, in 16
//!   bits. The authors first add those of the chosen ones in 32 bits.
//! - A layer's experts are two weights, each with its scales: the gate (`w1`) and up (`w3`)
//!   matrices of each expert, and the down matrix (`w2`) of each. A weight is the bytes of the
//!   file, two FP4 codes in each, and the operator reads the codes and their scales, as the
//!   authors' `fp4_gemm` does.
//! - The matrices of two products that one kernel computes together are one weight: `wkv` after
//!   `wq_a`, an entry's `wgate` after its `wkv`, and the shared expert's `w3` after its `w1`. Each
//!   product cuts out its own. A target whose kernels read each matrix by itself has each as a
//!   weight of its own ([`DeepSeek4::chips`]).
//!
//! **Left out here**: the drafter (`mtp.*`), which proposes draft tokens and changes no token of
//! the model. It has graphs of its own ([`drafter`]).
use crate::config::{DeepSeek4Config, EntrySight, WindowReads, FP4_BLOCK, FP8_BLOCK, KEPT_BLOCK};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{
    ModelWire, ReferenceModelWire, WeightScalesWire, CheckpointTensorWire, WeightSourceWire,
};
use coral_plan_schema::token_step::{elements, ops, slot, TokenStep, SETTINGS_WORDS};
use std::collections::BTreeMap;

pub mod drafter;

/// The operator ids of this model that a dense decoder does not have. A tensor of several rows
/// holds them one after another. Where the words of an operator are listed, a number followed by
/// `over` is a fraction: its numerator and its denominator.
pub mod own {
    pub use coral_plan_schema::experts::SLICE;
    /// Rows joined: each row of the result is that row of every input, in the order of the inputs.
    pub const CONCAT: &str = "coral/concat";
    /// Each head rotated, by pairs of neighbouring numbers.
    pub const ROTATE_PAIRS: &str = "coral/rotate-pairs";

    /// How the copies of the hidden row are mixed: a weight for each copy on the way into a half of
    /// a layer, one on the way out, and a balanced matrix. Words `[copies, width, rounds, epsilon
    /// of the norm, over, epsilon of the weights, over, format]`.
    pub const HYPER_WEIGHTS: &str = "coral/hyper-weights";
    /// The weights by which the copies after the last layer are added. Words as for
    /// [`HYPER_WEIGHTS`], without `rounds`.
    pub const HYPER_LAST: &str = "coral/hyper-last";
    /// The sum of the copies, each multiplied by its weight: words `[copies, width, format]`.
    pub const HYPER_IN: &str = "coral/hyper-in";
    /// The new copies, from the result of a layer's half, the old copies, a weight for each copy
    /// and the matrix: words `[copies, width, format]`.
    pub const HYPER_OUT: &str = "coral/hyper-out";
    /// Each row divided by the root of epsilon plus the mean of its squares: words `[rows, width,
    /// epsilon, over, format]`.
    pub const RMS_SCALE: &str = "coral/rms-scale";
    /// Numbers rounded to FP8 or FP4, each group with a power of two as its scale: words `[length,
    /// group, bits, least]`. No scale is below `2^-least`.
    pub const QUANT_MX: &str = "coral/quant-mx";
    /// One of the two parts of such a rounded row: the numbers of the format, before they are
    /// multiplied by their scales. Words as for [`QUANT_MX`].
    pub const MX_CODES: &str = "coral/mx-codes";
    /// The other part: the scale of each group.
    pub const MX_SCALES: &str = "coral/mx-scales";
    /// The row of a table for the position's place in its block: words `[block, width]`.
    pub const LOOKUP_IN_BLOCK: &str = "coral/lookup-in-block";
    /// The row of a table that is `back` places before the position, or the first row if there is
    /// none: words `[rows, width, back]`.
    pub const LOOKUP_BACK: &str = "coral/lookup-back";
    /// Each head rotated back: words `[heads, dim, format]`.
    pub const UNROTATE_PAIRS: &str = "coral/unrotate-pairs";
    /// The entry of the last `block` rows: words `[block, before, width, format]`. With `before` 1
    /// it is also made of the block before them.
    pub const BLOCK_ENTRY: &str = "coral/block-entry";
    /// The best entries of one part of the closed blocks: words `[heads, width, block, chosen,
    /// group, each, parts, part]`. An entry is given in two parts: numbers of a small format, and
    /// their scales, one for each `group` of them. The entries are dealt to the `parts` parts in
    /// turn, in runs of `each`. The result is the numbers of `chosen` entries, then the scores by
    /// which they were chosen.
    pub const BLOCK_CHOICE_PART: &str = "coral/block-choice-part";
    /// The score of every entry of one part of the closed entries: words `[heads, width, block,
    /// group, run, parts, part, places]`, and the inputs of [`BLOCK_CHOICE_PART`]. The result is a
    /// score for each of the part's places, 0 where it has no more entries.
    pub const BLOCK_SCORES: &str = "coral/block-scores";
    /// The index of its word `part`.
    pub const SCORES_PART_WORD: usize = 6;
    /// How many of the closed entries belong to one part: words `[run, parts, part, places]`.
    pub const ENTRIES_OF_PART: &str = "coral/entries-of-part";
    /// The index of its word `part`.
    pub const ENTRIES_PART_WORD: usize = 2;
    /// The best entries by the scores of all parts: words `[parts, chosen, run, places]`. A part is
    /// given as the row of its scores and, last, how many entries it has. The
    /// result has a truth for each entry of the text, 32 in a whole number.
    pub const CHOICE_BY_SCORES: &str = "coral/choice-by-scores";
    /// [`ATTEND_BLOCKS`] over the entries that such truths say: the word `chosen` is how many whole
    /// numbers there are.
    pub const ATTEND_TAKEN_BLOCKS: &str = "coral/attend-taken-blocks";
    /// The index of the word `part`.
    pub const PART_WORD: usize = 7;
    /// The numbers of the best entries among the results of all parts, by the scores in those
    /// results: words `[parts, chosen]`.
    pub const CHOICE_OF_PARTS: &str = "coral/choice-of-parts";
    /// Attention over the last rows and over the entries of closed blocks: words `[heads, width,
    /// turned, group, window, block, chosen, format]`. `block` is 0 if there are no entries, and
    /// `chosen` is 0 if all of them are read. Rows and entries are given in three parts: numbers of
    /// a small format, their scales, one for each `group` of them, and the last `turned` numbers,
    /// which have no scale.
    pub const ATTEND_BLOCKS: &str = "coral/attend-blocks";
    /// Attention of a block of `each` draft tokens. Each of their rows reads the same rows: the
    /// last `window` before the block and the whole block, also the rows after its own. Words
    /// `[heads, width, turned, group, window, each, format]`.
    pub const ATTEND_BLOCK: &str = "coral/attend-block";
    /// The mean of several rows of one length: words `[1, rows, width, format]`.
    pub const MEAN_ROWS: &str = "coral/mean-rows";
    /// Each part of a row multiplied by a matrix of its own: words `[groups, out, in, format]`.
    pub const GROUPED_MATMUL: &str = "coral/grouped-matmul";
    /// The experts that a token's row takes: the best by the root of the softplus of their logits,
    /// plus a bias. Words `[experts, chosen]`.
    pub const ROUTED_CHOICE: &str = "coral/routed-choice";
    /// The share of each chosen expert: its score, without the bias, divided by the sum of the
    /// scores of all chosen ones, times a factor. Words `[experts, chosen, factor, over, format]`.
    pub const ROUTED_WEIGHTS: &str = "coral/routed-weights";
    /// `silu(gate) * up`, both clamped first: words `[length, limit, over, format]`.
    pub const CUT_GATED_SILU: &str = "coral/cut-gated-silu";
    /// The sum of the results of the chosen experts and of the shared expert, which every token
    /// takes. It is one operator, so a plan over several GPUs adds their parts once. Words
    /// `[experts, chosen, width, inner, limit, over, group, least, block, from, count, format,
    /// form, shift, shared]`.
    ///
    /// The row is rounded before the first products, with a power of two as the scale of each
    /// `group` numbers. Each expert's activation is rounded before the last product, with the
    /// largest magnitude of a group over 448 as its scale, but at least `10^-30`. A weight is bytes
    /// of two FP4 codes, the low half first, with a scale for each `block` codes of a row. The
    /// weights hold `count` experts, the first of them number `from`; a chosen expert that is not
    /// among them adds nothing.
    ///
    /// Inputs: the row, the chosen experts, their shares, the gate and up matrices, their scales,
    /// the down matrices, their scales, the `shared` numbers inside the shared expert, rounded, and
    /// its down matrix.
    pub const EXPERTS_AND_PRODUCT: &str = "coral/rounded-experts-and-product";
}

/// The rotation angles of the layers that see the window alone: a row for each position, the
/// cosines and then the sines. The tensor is in a pinned file of the target's own, not in the
/// checkpoint.
pub const WINDOW_ANGLES: &str = "rope.angles.window";
/// The rotation angles of the other layers.
pub const ENTRY_ANGLES: &str = "rope.angles.entries";

/// The number of parts in which the entries of a sequence are searched, unless a target says
/// another ([`DeepSeek4::chips`]). It says how the entries are divided, not how many GPUs
/// there are: the graph is the same on any number of them, and up to this many can share the
/// search.
pub const INDEX_PARTS: usize = 4;
/// The number of consecutive entries that belong to one part: those of one page.
pub(crate) const INDEX_RUN: u64 = 32;
/// The truths that one whole number of a choice by scores holds.
const TRUTHS_IN_A_NUMBER: u64 = 32;

/// The format word of 32-bit floats. The other results are in the model's own format.
const F32: u64 = 1;

/// The word `form` of `coral/rounded-experts-and-product` for weights whose bytes are those of the
/// file.
const FILE_FORM: u64 = 0;
/// Its word `shift`: the model takes the [`SCALES`] scale bytes directly above it, `2^(118 - 127)`
/// to `2^(129 - 127)`. The kernels that vLLM 0.34.0 has for these weights on an H100 can represent
/// twelve scales and no more. Every scale of the published files is one of these.
const SCALE_SHIFT: u64 = 117;
/// The number of these scales (`SCALES` of `coral-op-quant`).
const SCALES: u64 = 12;
/// The format of bytes that are numbers only from its first word to its second, so that verified
/// startup refuses a file with any other byte.
const BYTES_WITHIN: &str = "coral/u8-within";
/// The same for 64-bit integers.
const NUMBERS_WITHIN: &str = "coral/i64-within";

/// FP8 codes with a scale for each block of them.
const FP8_BLOCKS: &str = "coral/fp8-e4m3-blk";
/// Its word for scales that are powers of two, one byte each.
const SCALE_E8M0: u64 = 1;
/// Its word for scales that are 32-bit floats.
const SCALE_F32: u64 = 0;

/// The least scale of a group of FP8 codes that are kept, in a row, an entry or the index, is
/// `2^-22`: `act_quant_kernel` counts the largest magnitude of a group as at least `1e-4`, and
/// `1e-4 / 448`, which lies between `2^-23` and `2^-22`, is rounded up.
const LEAST_FP8: u64 = 22;
/// The least scale of a product's input, `2^-33`: vLLM's quantizer (`per_token_group_quant.cu`)
/// takes no scale below `1e-10`, and rounds that up to `2^-33`. The authors have [`LEAST_FP8`] here
/// too.
const LEAST_INPUT: u64 = 33;
/// The least scale of the row before the grouped product, `2^-42`: vLLM's kernel counts the largest
/// magnitude of a group as at least `1e-10`, and `1e-10 / 448`, which lies between `2^-43` and
/// `2^-42`, is rounded up.
const LEAST_GROUPED: u64 = 42;

/// How the checkpoint stores a tensor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LeafForm {
    /// 16-bit floats.
    Bf16,
    /// 32-bit floats.
    F32,
    /// 64-bit integers from 0 up to but not including this number, which is how many things they
    /// can name.
    Below(u64),
    /// FP8 codes, with a scale for each block of 128 rows and 128 columns. The scales are in the
    /// tensor beside it whose name ends in `scale`.
    Fp8,
    /// Bytes, each holding two FP4 codes.
    Bytes,
    /// Scales, each a power of two in a byte.
    Scales,
}

impl LeafForm {
    /// The rows and the columns of codes that share a scale, for codes whose scales belong to the
    /// same leaf. `None` for every other form: the scales of FP4 codes are a leaf of their own.
    pub fn block(self) -> Option<[u64; 2]> {
        match self {
            LeafForm::Fp8 => Some([FP8_BLOCK, FP8_BLOCK]),
            _ => None,
        }
    }
}

/// **What one weight leaf holds**: tensors of the checkpoint whose rows have the same length, one
/// after another.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct NamedLeaf {
    /// The name of each tensor and its shape in numbers, in the leaf's order.
    pub tensors: Vec<CheckpointTensorWire>,
    /// How each of them is stored.
    pub stored: LeafForm,
}

impl NamedLeaf {
    /// How many numbers the leaf has.
    pub fn numbers(&self) -> u64 {
        self.tensors.iter().map(|t| elements(&t.shape)).sum()
    }

    /// The tensors that hold the leaf's scales, in the same order, with the shape of each.
    pub fn scales(&self) -> Option<Vec<CheckpointTensorWire>> {
        let block = self.stored.block()?;
        let of = |t: &CheckpointTensorWire| CheckpointTensorWire {
            name: format!(
                "{}.scale",
                t.name.strip_suffix(".weight").unwrap_or(&t.name)
            ),
            shape: t
                .shape
                .iter()
                .zip(block)
                .map(|(n, b)| n.div_ceil(b))
                .collect(),
        };
        Some(self.tensors.iter().map(of).collect())
    }
}

/// The nodes that mix the copies of the hidden row around one half of a layer: before it and after
/// it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MixNodes {
    /// All weights of the mixing.
    pub weights: NodeIxWire,
    /// The slices of them: the weights on the way in, those on the way out, and the matrix.
    pub parts: [NodeIxWire; 3],
    /// The one row that the half works on.
    pub row: NodeIxWire,
    /// That row, normalized.
    pub norm: NodeIxWire,
    /// The copies after the half.
    pub out: NodeIxWire,
}

/// A row that later tokens read, as three values: the FP8 numbers of the part that is not rotated,
/// the scale of each [`KEPT_BLOCK`] of them, and the rotated numbers.
pub type KeptParts = [NodeIxWire; 3];

/// The nodes that make an entry and rotate it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EntryNodes {
    /// The step's raw rows: the values, and the gates plus the weight of the step's place in its
    /// block. Kept: later steps make entries of them.
    pub raw: [NodeIxWire; 2],
    /// The entry before its norm.
    pub made: NodeIxWire,
    /// The entry as attention reads it, in its parts. Kept.
    pub entry: KeptParts,
}

/// The nodes of the index.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IndexNodes {
    /// The step's raw rows, as in [`EntryNodes::raw`]. Kept.
    pub raw: [NodeIxWire; 2],
    /// The entry before its norm.
    pub made: NodeIxWire,
    /// The entry as the choice reads it: its FP8 numbers and their scale. Kept.
    pub entry: [NodeIxWire; 2],
    /// The queries, rotated and rounded.
    pub query: NodeIxWire,
    /// A weight for each head.
    pub weights: NodeIxWire,
    /// What the search of the first part gives. The other parts follow it.
    pub first_part: NodeIxWire,
    /// Behind what the search of a part gives stand the number of its entries and the row of both.
    pub counted: bool,
    /// The chosen entries, right behind the last part: their numbers, or truths.
    pub choice: NodeIxWire,
}

impl IndexNodes {
    /// What the search of each part gives.
    pub fn parts(&self) -> impl Iterator<Item = NodeIxWire> {
        let turn = if self.counted { 3 } else { 1 };
        (self.first_part.0..self.choice.0)
            .step_by(turn)
            .map(NodeIxWire)
    }

    /// How many entries each part has, where nodes of their own say so.
    pub fn counts(&self) -> impl Iterator<Item = NodeIxWire> {
        let counted = self.counted;
        let parts = self.parts().filter(move |_| counted);
        parts.map(|part| NodeIxWire(part.0 + 1))
    }
}

/// The nodes of a layer's attention.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlockAttentionNodes {
    /// The low-rank query (`wq_a`), normalized.
    pub low_query: NodeIxWire,
    /// The queries, each head normalized and rotated.
    pub query: NodeIxWire,
    /// The row that all heads read as key and as value, in its three parts. Kept.
    pub kept: KeptParts,
    /// The entries, in the layers that have them.
    pub entry: Option<EntryNodes>,
    /// The index, in the layers that choose entries.
    pub index: Option<IndexNodes>,
    /// What attention gives for each head.
    pub attention: NodeIxWire,
    /// The same, rotated back.
    pub unturned: NodeIxWire,
    /// Each group of it multiplied by its small matrix (`wo_a`).
    pub grouped: NodeIxWire,
    /// The result of the output projection (`wo_b`).
    pub out: NodeIxWire,
}

/// The nodes of a layer's experts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RoutedNodes {
    /// The router's logits, one for each expert, from which the scores are made.
    pub router: NodeIxWire,
    /// The chosen experts, which a table names by the token or the router chooses.
    pub ids: NodeIxWire,
    /// Their shares.
    pub shares: NodeIxWire,
    /// The numbers inside the shared expert, rounded, before its down product.
    pub shared_row: NodeIxWire,
    /// The sum of the results of the chosen experts and of the shared expert.
    pub out: NodeIxWire,
}

/// The nodes of one layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DeepSeek4Layer {
    /// The mixing around attention.
    pub mix_attention: MixNodes,
    /// Attention.
    pub attention: BlockAttentionNodes,
    /// The mixing around the experts.
    pub mix_experts: MixNodes,
    /// The experts.
    pub experts: RoutedNodes,
}

/// The graph of one token step, and the nodes that a plan builder names.
#[derive(Clone, Debug)]
pub struct DeepSeek4Model {
    /// The configuration.
    pub config: DeepSeek4Config,
    /// The graph.
    pub graph: ModelGraph,
    /// The input leaves, the logits and the next token.
    pub step: TokenStep,
    /// The weight leaves, in [`tensors`] order.
    pub weights: Vec<NodeIxWire>,
    /// The embedding of the token, and its copies.
    pub embed: [NodeIxWire; 2],
    /// Each layer's nodes.
    pub layers: Vec<DeepSeek4Layer>,
    /// The final norm.
    pub norm_out: NodeIxWire,
}

/// The experts of a layer as the checkpoint names them: the gate and up matrices of each, their
/// scales, the down matrix of each, and its scales. **The order is the authors'**: expert `e` is
/// entry `e` of `MoE.experts`, and column `e` of the router's scores belongs to it.
fn experts_tensors(layer: &str, c: &DeepSeek4Config) -> [NamedLeaf; 4] {
    let of = |parts: &'static [&'static str], kind: &'static str, shape: [u64; 2], stored| {
        let named = move |e: u64| {
            parts
                .iter()
                .map(move |part| format!("{layer}.ffn.experts.{e}.{part}.{kind}"))
        };
        NamedLeaf {
            tensors: CheckpointTensorWire::alike(
                (0..c.loaded_experts).flat_map(named).collect(),
                &shape,
            ),
            stored,
        }
    };
    let (h, inner) = (c.hidden, c.inner);
    [
        of(&["w1", "w3"], "weight", [inner, h / 2], LeafForm::Bytes),
        of(
            &["w1", "w3"],
            "scale",
            [inner, h / FP4_BLOCK],
            LeafForm::Scales,
        ),
        of(&["w2"], "weight", [h, inner / 2], LeafForm::Bytes),
        of(&["w2"], "scale", [h, inner / FP4_BLOCK], LeafForm::Scales),
    ]
}

/// The tensors of every weight leaf, in the order of the leaves. The model fixes the names, their
/// order and the shapes, and a plan builder never does: two tensors of the same size can only be
/// told apart by name.
pub fn tensors(c: &DeepSeek4Config) -> Vec<NamedLeaf> {
    let mut w = vec![one(
        "embed.weight".into(),
        &[c.vocab, c.hidden],
        LeafForm::Bf16,
    )];
    for (l, sight) in c.layers.iter().enumerate() {
        w.extend(layer_tensors(
            c,
            &format!("layers.{l}"),
            *sight,
            (l as u64) < c.hash_layers,
        ));
    }
    w.extend(last_tensors(c, ""));
    w.push(one(
        "head.weight".into(),
        &[c.vocab, c.hidden],
        LeafForm::Bf16,
    ));
    w.extend([WINDOW_ANGLES, ENTRY_ANGLES].map(|table| {
        one(
            table.into(),
            &[c.max_context_tokens, c.rope_dim],
            LeafForm::F32,
        )
    }));
    in_format(c, w)
}

/// One tensor in a leaf of its own.
fn one(name: String, shape: &[u64], stored: LeafForm) -> NamedLeaf {
    NamedLeaf {
        tensors: CheckpointTensorWire::alike(vec![name], shape),
        stored,
    }
}

/// Matrices with rows of `width` numbers, one after another. If they are codes, the rows of each
/// but the last fill whole blocks of scales (`DeepSeek4Config` sees to that).
fn stacked<const N: usize>(width: u64, all: [(String, u64); N], stored: LeafForm) -> NamedLeaf {
    let of = |(name, rows): (String, u64)| CheckpointTensorWire {
        name,
        shape: vec![rows, width],
    };
    NamedLeaf {
        tensors: all.into_iter().map(of).collect(),
        stored,
    }
}

/// The matrices of two products of one row: [`stacked`], or each a leaf of its own, as `c` says.
fn of_two_products(
    c: &DeepSeek4Config,
    width: u64,
    two: [(String, u64); 2],
    stored: LeafForm,
) -> Vec<NamedLeaf> {
    if c.chips.is_some() {
        two.map(|(name, rows)| one(name, &[rows, width], stored))
            .into()
    } else {
        vec![stacked(width, two, stored)]
    }
}

/// The leaves as a checkpoint in the format of `c` stores them.
fn in_format(c: &DeepSeek4Config, mut w: Vec<NamedLeaf>) -> Vec<NamedLeaf> {
    if c.format == 1 {
        w.iter_mut().for_each(|leaf| leaf.stored = LeafForm::F32);
    }
    w
}

/// The tensors that end the model, or the drafter with the prefix `at` before their names: the last
/// mixing and the norm.
fn last_tensors(c: &DeepSeek4Config, at: &str) -> [NamedLeaf; 4] {
    let (h, k) = (c.hidden, c.copies);
    [
        one(format!("{at}hc_head_fn"), &[k, k * h], LeafForm::F32),
        one(format!("{at}hc_head_scale"), &[1], LeafForm::F32),
        one(format!("{at}hc_head_base"), &[k], LeafForm::F32),
        one(format!("{at}norm.weight"), &[h], LeafForm::Bf16),
    ]
}

/// The tensors of the layer `p`. With `named`, a table names its experts by the token.
fn layer_tensors(c: &DeepSeek4Config, p: &str, sight: EntrySight, named: bool) -> Vec<NamedLeaf> {
    use LeafForm::{Below, Bf16, Fp8, F32};
    let (h, k, mix) = (c.hidden, c.copies, (2 + c.copies) * c.copies);
    // An entry of `width` numbers, whose raw rows are `rows` times as long.
    let entry = |at: &str, block: u64, rows: u64, width: u64| {
        let raw = rows * width;
        let two = ["wkv", "wgate"].map(|part| (format!("{at}.{part}.weight"), raw));
        let mut leaves = vec![one(format!("{at}.ape"), &[block, raw], F32)];
        leaves.extend(of_two_products(c, h, two, Bf16));
        leaves.push(one(format!("{at}.norm.weight"), &[width], Bf16));
        leaves
    };
    let mut w = vec![];
    let a = format!("{p}.attn");
    for half in ["attn", "ffn"] {
        w.push(one(format!("{p}.hc_{half}_fn"), &[mix, k * h], F32));
        w.push(one(format!("{p}.hc_{half}_scale"), &[3], F32));
        w.push(one(format!("{p}.hc_{half}_base"), &[mix], F32));
        w.push(one(format!("{p}.{half}_norm.weight"), &[h], Bf16));
    }
    let two = [
        (format!("{a}.wq_a.weight"), c.q_rank),
        (format!("{a}.wkv.weight"), c.head_dim),
    ];
    w.extend(of_two_products(c, h, two, Fp8));
    w.extend([
        one(format!("{a}.q_norm.weight"), &[c.q_rank], Bf16),
        one(
            format!("{a}.wq_b.weight"),
            &[c.heads * c.head_dim, c.q_rank],
            Fp8,
        ),
        one(format!("{a}.kv_norm.weight"), &[c.head_dim], Bf16),
        one(format!("{a}.attn_sink"), &[c.heads], F32),
        one(
            format!("{a}.wo_a.weight"),
            &[c.groups * c.o_rank, c.heads * c.head_dim / c.groups],
            Fp8,
        ),
        one(format!("{a}.wo_b.weight"), &[h, c.groups * c.o_rank], Fp8),
    ]);
    match sight {
        EntrySight::Window => {}
        EntrySight::Every(block) => {
            w.extend(entry(&format!("{a}.compressor"), block, 1, c.head_dim))
        }
        EntrySight::Chosen(block) => {
            w.extend(entry(&format!("{a}.compressor"), block, 2, c.head_dim));
            if c.leaves_entries_out(block) {
                w.extend(entry(
                    &format!("{a}.indexer.compressor"),
                    block,
                    2,
                    c.index_head_dim,
                ));
                w.push(one(
                    format!("{a}.indexer.wq_b.weight"),
                    &[c.index_heads * c.index_head_dim, c.q_rank],
                    Fp8,
                ));
                w.push(one(
                    format!("{a}.indexer.weights_proj.weight"),
                    &[c.index_heads, h],
                    Bf16,
                ));
            }
        }
    }
    w.push(one(format!("{p}.ffn.gate.weight"), &[c.experts, h], Bf16));
    w.push(if named {
        one(
            format!("{p}.ffn.gate.tid2eid"),
            &[c.vocab, c.experts_per_token],
            Below(c.experts),
        )
    } else {
        one(format!("{p}.ffn.gate.bias"), &[c.experts], F32)
    });
    w.extend(experts_tensors(p, c));
    let shared = |part: &str| format!("{p}.ffn.shared_experts.{part}.weight");
    let two = ["w1", "w3"].map(|part| (shared(part), c.shared_expert_dim));
    w.extend(of_two_products(c, h, two, Fp8));
    w.push(one(shared("w2"), &[h, c.shared_expert_dim], Fp8));
    w
}

/// Where a checkpoint tensor lies: in `leaf`, which has `whole` numbers, the `count` numbers from
/// `first` on.
#[derive(Clone, Copy)]
struct Stand {
    leaf: NodeIxWire,
    first: u64,
    count: u64,
    whole: u64,
}

/// The graph under construction, with the place of each checkpoint tensor by its name.
struct Builder<'a> {
    c: &'a DeepSeek4Config,
    g: ModelGraph,
    named: BTreeMap<String, Stand>,
    token: Option<NodeIxWire>,
    position: NodeIxWire,
    /// The number of draft tokens that one attention computes together, in the graph of the
    /// drafter's block. 0 in every other graph.
    each: u64,
}

type Made = Result<NodeIxWire, String>;

/// The cosines and the sines for one position.
type Angles = [NodeIxWire; 2];

/// An entry before it is rotated and rounded.
struct RawEntry {
    raw: [NodeIxWire; 2],
    made: NodeIxWire,
    normed: NodeIxWire,
}

/// What the index takes from a layer's own row: the products of its compressor and the weights of
/// its heads.
type IndexRow = ([NodeIxWire; 2], NodeIxWire);

/// The input leaf `s`, of `len` numbers.
fn input(g: &mut ModelGraph, s: u64, len: u64) -> Made {
    let op_ix = g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
    g.node(op_ix, &[], len)
}

impl Builder<'_> {
    /// Adds `leaves` as further weight leaves, the first of them with number `first`.
    fn leaves(&mut self, leaves: Vec<NamedLeaf>, first: usize) -> Result<Vec<NodeIxWire>, String> {
        let mut nodes = vec![];
        for (i, t) in leaves.into_iter().enumerate() {
            let whole = t.numbers();
            let op_ix = self
                .g
                .op_index(ops::WEIGHT, &[(first + i) as u64, whole], Kind::Weight)?;
            let leaf = self.g.node(op_ix, &[], whole)?;
            nodes.push(leaf);
            let mut first = 0;
            for CheckpointTensorWire { name, shape } in t.tensors {
                let count = elements(&shape);
                self.named.insert(
                    name,
                    Stand {
                        leaf,
                        first,
                        count,
                        whole,
                    },
                );
                first += count;
            }
        }
        Ok(nodes)
    }

    /// The step's token.
    fn word(&self) -> Made {
        self.token
            .ok_or_else(|| "a graph without a word reads one".into())
    }

    fn stand(&self, name: &str) -> Result<Stand, String> {
        self.named
            .get(name)
            .copied()
            .ok_or_else(|| format!("no tensor {name}"))
    }

    /// The leaf that holds the checkpoint tensor `name`.
    fn weight(&self, name: &str) -> Made {
        Ok(self.stand(name)?.leaf)
    }

    /// A node that computes the operator `id` with `words`, each input with the steps that it
    /// reads.
    fn reading(
        &mut self,
        id: &str,
        words: &[u64],
        inputs: &[(NodeIxWire, Reach)],
        len: u64,
    ) -> Made {
        let op_ix = self.g.op_index(id, words, Kind::Continuous)?;
        self.g.node(op_ix, inputs, len)
    }

    /// The same with inputs from this step alone.
    fn node(&mut self, id: &str, words: &[u64], inputs: &[NodeIxWire], len: u64) -> Made {
        let inputs: Vec<_> = inputs.iter().map(|n| (*n, Reach::Now)).collect();
        self.reading(id, words, &inputs, len)
    }

    /// `x`, of `inn` numbers, times the weight `name`. The result is stored in `format`.
    fn matmul(&mut self, name: &str, x: NodeIxWire, [out, inn]: [u64; 2], format: u64) -> Made {
        let [made] = self.products([(name, out)], x, inn, format)?;
        Ok(made)
    }

    /// The same with several weights, each with the length of its result. A weight that shares its
    /// leaf with others is cut out of it. All slices come first and the products follow, because a
    /// kernel covers nodes that are next to each other in the graph.
    fn products<const N: usize>(
        &mut self,
        named: [(&str, u64); N],
        x: NodeIxWire,
        inn: u64,
        format: u64,
    ) -> Result<[NodeIxWire; N], String> {
        let mut made = [x; N];
        for (w, (name, out)) in made.iter_mut().zip(named) {
            let at = self.stand(name)?;
            if at.count != out * inn {
                return Err(format!(
                    "{name} has {} numbers, not {out} times {inn}",
                    at.count
                ));
            }
            *w = if at.count == at.whole {
                at.leaf
            } else {
                self.slice(at.leaf, [1, at.whole], at.first, at.count)?
            };
        }
        for (w, (_, out)) in made.iter_mut().zip(named) {
            *w = self.node(ops::MATMUL, &[1, out, inn, format], &[x, *w], out)?;
        }
        Ok(made)
    }

    /// `RMSNorm`.
    fn norm(&mut self, name: &str, x: NodeIxWire, width: u64) -> Made {
        let (w, (eps, over)) = (self.weight(name)?, self.c.eps);
        self.node(
            ops::RMS_NORM,
            &[1, width, eps, over, self.c.format],
            &[x, w],
            width,
        )
    }

    /// Columns `first .. first + count` of each of the `rows` rows of `x`.
    fn slice(&mut self, x: NodeIxWire, [rows, columns]: [u64; 2], first: u64, count: u64) -> Made {
        self.node(
            own::SLICE,
            &[rows, columns, first, count],
            &[x],
            rows * count,
        )
    }

    /// `x`, `len` numbers, rounded to FP8 as the input of a product.
    fn fp8(&mut self, x: NodeIxWire, len: u64) -> Made {
        self.node(own::QUANT_MX, &[len, FP8_BLOCK, 8, LEAST_INPUT], &[x], len)
    }

    /// The cosines and the sines of a row of the table: that of the position, or the one `back`
    /// places before it.
    fn angles(&mut self, table: &str, back: Option<u64>) -> Result<Angles, String> {
        let (rows, rope) = (self.c.max_context_tokens, self.c.rope_dim);
        let of = [self.position, self.weight(table)?];
        let row = match back {
            None => self.node(ops::LOOKUP, &[1, rows, rope], &of, rope)?,
            Some(back) => self.node(own::LOOKUP_BACK, &[rows, rope, back], &of, rope)?,
        };
        Ok([
            self.slice(row, [1, rope], 0, rope / 2)?,
            self.slice(row, [1, rope], rope / 2, rope / 2)?,
        ])
    }

    /// `apply_rotary_emb`: the last numbers of each of the `heads` heads of `x` rotated, or rotated
    /// back if `back`.
    fn turned(
        &mut self,
        x: NodeIxWire,
        [heads, head]: [u64; 2],
        [cos, sin]: Angles,
        back: bool,
    ) -> Made {
        let rope = self.c.rope_dim;
        let nope = head - rope;
        let first = self.slice(x, [heads, head], 0, nope)?;
        let last = self.slice(x, [heads, head], nope, rope)?;
        let last = if back {
            self.node(
                own::UNROTATE_PAIRS,
                &[heads, rope, self.c.format],
                &[last, cos, sin],
                heads * rope,
            )?
        } else {
            self.node(
                own::ROTATE_PAIRS,
                &[1, heads, rope, self.c.format],
                &[last, cos, sin],
                heads * rope,
            )?
        };
        self.node(
            own::CONCAT,
            &[heads, nope, rope],
            &[first, last],
            heads * head,
        )
    }

    /// A row that later tokens read, rotated by `angles`, with the numbers that are not rotated in
    /// FP8.
    fn kept(&mut self, x: NodeIxWire, [cos, sin]: Angles) -> Result<KeptParts, String> {
        let (head, rope) = (self.c.head_dim, self.c.rope_dim);
        let nope = head - rope;
        let first = self.slice(x, [1, head], 0, nope)?;
        let words = [nope, KEPT_BLOCK, 8, LEAST_FP8];
        let codes = self.node(own::MX_CODES, &words, &[first], nope)?;
        let scales = self.node(own::MX_SCALES, &words, &[first], nope / KEPT_BLOCK)?;
        let last = self.slice(x, [1, head], nope, rope)?;
        let last = self.node(
            own::ROTATE_PAIRS,
            &[1, 1, rope, self.c.format],
            &[last, cos, sin],
            rope,
        )?;
        Ok([codes, scales, last])
    }

    /// `Block.hc_pre` and the norm after it, before the half `half` (`attn` or `ffn`) of the layer
    /// `at`.
    fn mix_in(&mut self, at: &str, half: &str, copies: NodeIxWire) -> Result<MixNodes, String> {
        let c = self.c;
        let (k, h, mix) = (c.copies, c.hidden, (2 + c.copies) * c.copies);
        let of = |part: &str| self.weight(&format!("{at}.hc_{half}_{part}"));
        let inputs = [copies, of("fn")?, of("scale")?, of("base")?];
        let words = [
            k,
            h,
            c.rounds,
            c.eps.0,
            c.eps.1,
            c.mix_eps.0,
            c.mix_eps.1,
            F32,
        ];
        let weights = self.node(own::HYPER_WEIGHTS, &words, &inputs, mix)?;
        let mut part = |first, count| self.slice(weights, [1, mix], first, count);
        let parts = [part(0, k)?, part(k, k)?, part(2 * k, k * k)?];
        let row = self.node(
            own::HYPER_IN,
            &[k, h, self.c.format],
            &[copies, parts[0]],
            h,
        )?;
        let norm = self.norm(&format!("{at}.{half}_norm.weight"), row, h)?;
        Ok(MixNodes {
            weights,
            parts,
            row,
            norm,
            out: norm,
        })
    }

    /// Which steps a node names that takes only the last `steps` rows.
    fn back(&self, steps: u64) -> Reach {
        match self.c.reads {
            WindowReads::AllSteps => Reach::Prefix,
            WindowReads::LastSteps => Reach::Last(steps),
        }
    }

    /// `Block.hc_post`: the copies after a half whose result is `x`.
    fn mix_out(
        &mut self,
        mix: MixNodes,
        x: NodeIxWire,
        copies: NodeIxWire,
    ) -> Result<MixNodes, String> {
        let (k, h) = (self.c.copies, self.c.hidden);
        let out = self.node(
            own::HYPER_OUT,
            &[k, h, self.c.format],
            &[x, copies, mix.parts[1], mix.parts[2]],
            k * h,
        )?;
        Ok(MixNodes { out, ..mix })
    }

    /// The two products of a compressor: the values and the gates of the step's raw rows, `raw`
    /// numbers each.
    fn raw_rows(&mut self, at: &str, x: NodeIxWire, raw: u64) -> Result<[NodeIxWire; 2], String> {
        let [values, gates] = ["wkv", "wgate"].map(|part| format!("{at}.{part}.weight"));
        self.products([(&values, raw), (&gates, raw)], x, self.c.hidden, F32)
    }

    /// The raw rows that a compressor keeps, of `raw` numbers: its values, and its gates with the
    /// numbers of the token's place in its block.
    fn placed(
        &mut self,
        at: &str,
        [rows, gates]: [NodeIxWire; 2],
        [block, raw]: [u64; 2],
    ) -> Result<[NodeIxWire; 2], String> {
        // `score += self.ape[start_pos % ratio]`: this sum is what the authors keep, not the gate
        // alone.
        let of = [self.position, self.weight(&format!("{at}.ape"))?];
        let place = self.node(own::LOOKUP_IN_BLOCK, &[block, raw], &of, raw)?;
        let gates = self.node(ops::ADD, &[raw, 2, F32], &[gates, place], raw)?;
        Ok([rows, gates])
    }

    /// `Compressor.forward` from the raw rows that are kept to its norm: the entry of the last
    /// `block` of them, and that entry normalized. With `before` 1 the entry is also made of the
    /// block before them, and a raw row has numbers for both uses.
    fn entry(
        &mut self,
        at: &str,
        [rows, gates]: [NodeIxWire; 2],
        [block, before, width]: [u64; 3],
    ) -> Result<RawEntry, String> {
        let back = self.back((1 + before) * block);
        let inputs = [(rows, back), (gates, back)];
        let made = self.reading(
            own::BLOCK_ENTRY,
            &[block, before, width, self.c.format],
            &inputs,
            width,
        )?;
        let normed = self.norm(&format!("{at}.norm.weight"), made, width)?;
        Ok(RawEntry {
            raw: [rows, gates],
            made,
            normed,
        })
    }

    /// `Indexer.forward`, with vLLM's rounding of the query and of the entry: once rotated, to FP8
    /// with one scale for each row. `rows` are the two products of its compressor, or, on chips
    /// that share one program, the raw rows that it keeps; `weights` one number a head, and `low`
    /// is the low-rank query, rounded.
    fn index(
        &mut self,
        at: &str,
        (rows, weights): IndexRow,
        low: NodeIxWire,
        block: u64,
    ) -> Result<IndexNodes, String> {
        let c = self.c;
        let (heads, width) = (c.index_heads, c.index_head_dim);

        // The step's entry, rotated by the position of the first token of its block.
        let compressor = format!("{at}.compressor");
        let rows = if c.chips.is_some() {
            rows
        } else {
            self.placed(&compressor, rows, [block, 2 * width])?
        };
        let RawEntry { raw, made, normed } = self.entry(&compressor, rows, [block, 1, width])?;
        let angles = self.angles(ENTRY_ANGLES, Some(block - 1))?;
        let row = self.turned(normed, [1, width], angles, false)?;
        let words = [width, width, 8, LEAST_FP8];
        let entry = [
            self.node(own::MX_CODES, &words, &[row], width)?,
            self.node(own::MX_SCALES, &words, &[row], 1)?,
        ];

        let len = heads * width;
        // The product comes first, and then the nodes from the angles to the choice, which one
        // kernel covers: a kernel takes nodes that follow one another.
        let query = self.matmul(&format!("{at}.wq_b.weight"), low, [len, c.q_rank], c.format)?;
        let angles = self.angles(ENTRY_ANGLES, None)?;
        let query = self.turned(query, [heads, width], angles, false)?;
        let query = self.node(own::QUANT_MX, &[len, width, 8, LEAST_FP8], &[query], len)?;

        // The best entries of each part, and then the best of these. The result is a choice of the
        // best of all entries, by `lemma_choice_of_parts` beside the two operators.
        let mut inputs = vec![(query, Reach::Now), (weights, Reach::Now)];
        inputs.extend(entry.map(|part| (part, Reach::Ends(block))));
        let (mut parts, mut first_part) = (vec![], None);
        let chosen = c.index_chosen;
        let (op_ix, len) = match c.chips {
            None => {
                let count = INDEX_PARTS as u64;
                for k in 0..count {
                    let words = [heads, width, block, chosen, width, INDEX_RUN, count, k];
                    let op = own::BLOCK_CHOICE_PART;
                    let op_ix = self.g.op_index(op, &words, Kind::Discrete)?;
                    let part = self.g.node(op_ix, &inputs, 2 * chosen)?;
                    first_part.get_or_insert(part);
                    parts.push((part, Reach::Now));
                }
                let (op, words) = (own::CHOICE_OF_PARTS, [count, chosen]);
                (self.g.op_index(op, &words, Kind::Discrete)?, chosen)
            }
            Some(count) => {
                let count = count as u64;
                let places = c.places_of_a_part(block, count);
                for k in 0..count {
                    let words = [heads, width, block, width, INDEX_RUN, count, k, places];
                    let scores = self.reading(own::BLOCK_SCORES, &words, &inputs, places)?;
                    let scales = (entry[1], Reach::Ends(block));
                    let words = [INDEX_RUN, count, k, places];
                    let counted = self.reading(own::ENTRIES_OF_PART, &words, &[scales], 1)?;
                    let of_part = [scores, counted];
                    let list = self.node(own::CONCAT, &[1, places, 1], &of_part, places + 1)?;
                    first_part.get_or_insert(scores);
                    parts.push((list, Reach::Now));
                }
                let op = own::CHOICE_BY_SCORES;
                let words = [count, chosen, INDEX_RUN, places];
                let truths = count * places / TRUTHS_IN_A_NUMBER;
                (self.g.op_index(op, &words, Kind::Discrete)?, truths)
            }
        };
        let first_part = first_part.ok_or("an index is searched in no part")?;
        let choice = self.g.node(op_ix, &parts, len)?;
        Ok(IndexNodes {
            raw,
            made,
            entry,
            query,
            weights,
            first_part,
            counted: c.chips.is_some(),
            choice,
        })
    }

    /// `Attention.forward`.
    fn attention(
        &mut self,
        at: &str,
        sight: EntrySight,
        x: NodeIxWire,
    ) -> Result<BlockAttentionNodes, String> {
        let c = self.c;
        let (heads, head, h) = (c.heads, c.head_dim, c.hidden);
        let table = if sight == EntrySight::Window {
            WINDOW_ANGLES
        } else {
            ENTRY_ANGLES
        };

        // The query, by way of a low-rank row, and the one row that is every head's key and value.
        // The two products come next to each other, then the two norms, then what is rotated by one
        // row of angles: a kernel covers nodes that follow one another.
        let rounded = self.fp8(x, h)?;
        let [short, one] = ["wq_a", "wkv"].map(|part| format!("{at}.{part}.weight"));
        let [low, row] = self.products(
            [(&short, c.q_rank), (&one, head)],
            rounded,
            h,
            self.c.format,
        )?;
        let low_query = self.norm(&format!("{at}.q_norm.weight"), low, c.q_rank)?;
        let row = self.norm(&format!("{at}.kv_norm.weight"), row, head)?;
        let low = self.fp8(low_query, c.q_rank)?;
        let query = self.matmul(
            &format!("{at}.wq_b.weight"),
            low,
            [heads * head, c.q_rank],
            self.c.format,
        )?;
        let angles = self.angles(table, None)?;
        let query = self.node(
            own::RMS_SCALE,
            &[heads, head, c.eps.0, c.eps.1, self.c.format],
            &[query],
            heads * head,
        )?;
        let query = self.turned(query, [heads, head], angles, false)?;
        // Chips that share one program store what lies in a row by one kernel, which looks its
        // angles up itself; and what both compressors keep lies in one row, so that is made before
        // the entries.
        let chips = c.chips.is_some();
        let mut kept = None;
        if !chips {
            kept = Some(self.kept(row, angles)?);
        }

        // The entries, rotated by the position of the first token of their block.
        let (mut entry, mut index, mut reach) = (None, None, Reach::Now);
        let mut words = [
            heads,
            head,
            c.rope_dim,
            KEPT_BLOCK,
            c.window,
            0,
            0,
            self.c.format,
        ];
        if let EntrySight::Every(block) | EntrySight::Chosen(block) = sight {
            let before = u64::from(sight == EntrySight::Chosen(block));
            // The five products of the row `x` come next to each other: one kernel covers them.
            let compressor = format!("{at}.compressor");
            let raw_width = (1 + before) * head;
            let mut rows = self.raw_rows(&compressor, x, raw_width)?;
            let mut of_index = if before == 1 && c.leaves_entries_out(block) {
                let at = format!("{at}.indexer");
                let two = 2 * c.index_head_dim;
                let raw = self.raw_rows(&format!("{at}.compressor"), x, two)?;
                let name = format!("{at}.weights_proj.weight");
                Some((raw, self.matmul(&name, x, [c.index_heads, h], c.format)?))
            } else {
                None
            };
            if chips {
                let angles = self.angles(table, None)?;
                kept = Some(self.kept(row, angles)?);
            }
            rows = self.placed(&compressor, rows, [block, raw_width])?;
            if let Some((raw, _)) = of_index.as_mut().filter(|_| chips) {
                let at = format!("{at}.indexer.compressor");
                *raw = self.placed(&at, *raw, [block, 2 * c.index_head_dim])?;
            }
            let RawEntry { raw, made, normed } =
                self.entry(&compressor, rows, [block, before, head])?;
            let angles = self.angles(table, Some(block - 1))?;
            entry = Some(EntryNodes {
                raw,
                made,
                entry: self.kept(normed, angles)?,
            });
            words[5] = block;
            reach = Reach::Ends(block);
            if let Some(row) = of_index {
                index = Some(self.index(&format!("{at}.indexer"), row, low, block)?);
                words[6] = index.map_or(0, |i: IndexNodes| self.g.nodes[i.choice.0 as usize].len);
            }
        }

        let kept = match kept {
            Some(kept) => kept,
            None => {
                let angles = self.angles(table, None)?;
                self.kept(row, angles)?
            }
        };

        let sink = self.weight(&format!("{at}.attn_sink"))?;
        let mut inputs = vec![(query, Reach::Now), (sink, Reach::Now)];
        let attention = if self.each > 0 {
            // A graph cannot name a row after the step's own. The operator's word `each` says that
            // the kernel reads the whole block, and no claim says what a draft token is computed
            // from.
            inputs.extend(kept.map(|part| (part, Reach::Prefix)));
            let words = [
                heads, head, c.rope_dim, KEPT_BLOCK, c.window, self.each, c.format,
            ];
            self.reading(own::ATTEND_BLOCK, &words, &inputs, heads * head)?
        } else {
            inputs.extend(kept.map(|part| (part, self.back(c.window))));
            inputs.extend(entry.iter().flat_map(|e| e.entry).map(|part| (part, reach)));
            inputs.extend(index.map(|i| (i.choice, Reach::Now)));
            let op = match (c.chips, index) {
                (Some(_), Some(_)) => own::ATTEND_TAKEN_BLOCKS,
                _ => own::ATTEND_BLOCKS,
            };
            self.reading(op, &words, &inputs, heads * head)?
        };
        // The angles once more: the kernel that rotates the result back looks them up itself.
        let angles = self.angles(table, None)?;
        let unturned = self.turned(attention, [heads, head], angles, true)?;

        // The output, by way of a low-rank row that is computed group by group.
        let small = self.weight(&format!("{at}.wo_a.weight"))?;
        let short = c.groups * c.o_rank;
        let words = [c.groups, c.o_rank, heads * head / c.groups, self.c.format];
        let len = heads * head;
        let row = self.node(
            own::QUANT_MX,
            &[len, FP8_BLOCK, 8, LEAST_GROUPED],
            &[unturned],
            len,
        )?;
        let grouped = self.node(own::GROUPED_MATMUL, &words, &[row, small], short)?;
        let rounded = self.fp8(grouped, short)?;
        let out = self.matmul(
            &format!("{at}.wo_b.weight"),
            rounded,
            [h, short],
            self.c.format,
        )?;
        Ok(BlockAttentionNodes {
            low_query,
            query,
            kept,
            entry,
            index,
            attention,
            unturned,
            grouped,
            out,
        })
    }

    /// `Gate.forward`, `MoE.forward` and `Expert.forward`.
    fn experts(&mut self, at: &str, named: bool, x: NodeIxWire) -> Result<RoutedNodes, String> {
        let c = self.c;
        let (experts, chosen, h, inner) = (c.experts, c.experts_per_token, c.hidden, c.inner);
        let router = self.matmul(&format!("{at}.gate.weight"), x, [experts, h], F32)?;
        let ids = if named {
            let table = self.weight(&format!("{at}.gate.tid2eid"))?;
            self.node(
                ops::LOOKUP,
                &[1, c.vocab, chosen],
                &[self.word()?, table],
                chosen,
            )?
        } else {
            let bias = self.weight(&format!("{at}.gate.bias"))?;
            let op_ix = self
                .g
                .op_index(own::ROUTED_CHOICE, &[experts, chosen], Kind::Discrete)?;
            self.g
                .node(op_ix, &[(router, Reach::Now), (bias, Reach::Now)], chosen)?
        };
        let (factor, over) = c.expert_factor;
        let shares = self.node(
            own::ROUTED_WEIGHTS,
            &[experts, chosen, factor, over, F32],
            &[router, ids],
            chosen,
        )?;

        // A leaf is found by the name of its first tensor.
        let mut inputs = vec![x, ids, shares];
        for first in ["w1.weight", "w1.scale", "w2.weight", "w2.scale"] {
            inputs.push(self.weight(&format!("{at}.experts.0.{first}"))?);
        }
        let (limit, over) = c.limit;
        let inside = c.shared_expert_dim;
        let of = |part: &str| format!("{at}.shared_experts.{part}.weight");
        let rounded = self.fp8(x, h)?;
        let [gate, up] = self.products(
            [(&of("w1"), inside), (&of("w3"), inside)],
            rounded,
            h,
            self.c.format,
        )?;
        let shared = self.node(
            own::CUT_GATED_SILU,
            &[inside, limit, over, self.c.format],
            &[gate, up],
            inside,
        )?;
        let shared_row = self.fp8(shared, inside)?;
        inputs.extend([shared_row, self.weight(&of("w2"))?]);
        let words = [
            experts,
            chosen,
            h,
            inner,
            limit,
            over,
            FP8_BLOCK,
            LEAST_INPUT,
            FP4_BLOCK,
            0,
            c.loaded_experts,
            self.c.format,
            FILE_FORM,
            SCALE_SHIFT,
            inside,
        ];
        let out = self.node(own::EXPERTS_AND_PRODUCT, &words, &inputs, h)?;
        Ok(RoutedNodes {
            router,
            ids,
            shares,
            shared_row,
            out,
        })
    }

    /// `Block.forward` of the layer `at`. If `named`, a table names its experts by the token.
    fn layer(
        &mut self,
        at: &str,
        sight: EntrySight,
        named: bool,
        copies: NodeIxWire,
    ) -> Result<DeepSeek4Layer, String> {
        let mix = self.mix_in(at, "attn", copies)?;
        let attention = self.attention(&format!("{at}.attn"), sight, mix.norm)?;
        let mix_attention = self.mix_out(mix, attention.out, copies)?;
        let mix = self.mix_in(at, "ffn", mix_attention.out)?;
        let experts = self.experts(&format!("{at}.ffn"), named, mix.norm)?;
        let mix_experts = self.mix_out(mix, experts.out, mix_attention.out)?;
        Ok(DeepSeek4Layer {
            mix_attention,
            attention,
            mix_experts,
            experts,
        })
    }

    /// The token's embedding and its copies.
    fn embed(&mut self) -> Result<[NodeIxWire; 2], String> {
        let (k, h) = (self.c.copies, self.c.hidden);
        let of = [self.word()?, self.weight("embed.weight")?];
        let word = self.node(ops::LOOKUP, &[1, self.c.vocab, h], &of, h)?;
        let copied = self.node(ops::REPEAT_SLICE, &[h, 0, h, k], &[word], k * h)?;
        Ok([word, copied])
    }

    /// `hc_head` and the norm, whose tensors have `at` before their names, and then the matrix of
    /// `ParallelHead`: the last row and the logits.
    fn last(&mut self, at: &str, copies: NodeIxWire) -> Result<[NodeIxWire; 2], String> {
        let c = self.c;
        let (k, h) = (c.copies, c.hidden);
        let of = |part: &str| self.weight(&format!("{at}hc_head_{part}"));
        let inputs = [copies, of("fn")?, of("scale")?, of("base")?];
        let words = [k, h, c.eps.0, c.eps.1, c.mix_eps.0, c.mix_eps.1, F32];
        let last = self.node(own::HYPER_LAST, &words, &inputs, k)?;
        let row = self.node(own::HYPER_IN, &[k, h, c.format], &[copies, last], h)?;
        let norm = self.norm(&format!("{at}norm.weight"), row, h)?;
        Ok([
            norm,
            self.matmul("head.weight", norm, [c.vocab, h], c.format)?,
        ])
    }

    /// The token picked from `logits` by `settings`.
    fn pick(&mut self, logits: NodeIxWire, settings: NodeIxWire) -> Made {
        let op_ix = self
            .g
            .op_index(ops::SAMPLE, &[self.c.vocab], Kind::Discrete)?;
        self.g.node(
            op_ix,
            &[logits, settings, self.position].map(|n| (n, Reach::Now)),
            1,
        )
    }
}

impl DeepSeek4Model {
    /// The graph of one token step of `config`.
    ///
    /// # Errors
    /// A graph that the builder refuses.
    pub fn new(config: DeepSeek4Config) -> Result<DeepSeek4Model, String> {
        let c = &config;
        let mut g = ModelGraph::default();
        let token = input(&mut g, slot::TOKEN, 1)?;
        let position = input(&mut g, slot::POSITION, 1)?;
        let settings = input(&mut g, slot::SETTINGS, SETTINGS_WORDS)?;
        let mut b = Builder {
            c,
            g,
            named: BTreeMap::new(),
            token: Some(token),
            position,
            each: 0,
        };
        let weights = b.leaves(tensors(c), 0)?;

        // `Transformer.forward`.
        let embed = b.embed()?;
        let (mut copies, mut layers) = (embed[1], vec![]);
        for (l, sight) in c.layers.iter().enumerate() {
            let nodes = b.layer(
                &format!("layers.{l}"),
                *sight,
                (l as u64) < c.hash_layers,
                copies,
            )?;
            copies = nodes.mix_experts.out;
            layers.push(nodes);
        }
        let [norm_out, logits] = b.last("", copies)?;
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
        let graph = b.g;
        Ok(DeepSeek4Model {
            config,
            graph,
            step,
            weights,
            embed,
            layers,
            norm_out,
        })
    }

    /// The tensors of each weight leaf: their names, the shape of each in numbers, the dtype as the
    /// file writes it, the number format, and where the scales are.
    pub fn weight_sources(&self) -> Vec<WeightSourceWire> {
        rows_of(tensors(&self.config), &self.weights)
    }

    /// The model as data: its graph, the rows of its operators and weights, and the number formats.
    ///
    /// # Errors
    /// A graph that the token step refuses.
    pub fn reference(&self) -> Result<ReferenceModelWire, String> {
        let weights = self.weight_sources();
        let plain = [
            "coral/bf16",
            "coral/f32",
            "coral/i32",
            "coral/i64",
            "coral/u32",
        ]
        .map(|id| codec_spec(id, &[]));
        // The formats in which a plan stores values. A weight's row names the format of the file,
        // whose scales are powers of two. A GPU reads the same codes with 32-bit scales. It also
        // keeps rows as codes alone, with their scales, one byte each, in a value of their own.
        let mut codecs: Vec<_> = plain.into();
        for w in &weights {
            let read = match w.codec.id.as_str() {
                FP8_BLOCKS => vec![
                    codec_spec(FP8_BLOCKS, &[SCALE_F32]),
                    codec_spec("coral/fp8-e4m3", &[]),
                    codec_spec("coral/ue8m0", &[]),
                ],
                _ => vec![w.codec.clone()],
            };
            codecs.extend(
                read.into_iter()
                    .filter(|row| !codecs.contains(row))
                    .collect::<Vec<_>>(),
            );
        }
        Ok(ReferenceModelWire {
            data: ModelWire {
                graph: self
                    .step
                    .graph_data(&self.graph)
                    .map_err(|e| format!("{e:?}"))?,
                ops: self.graph.registered_specs(),
                decode: vec![RegisteredSpecWire {
                    id: ops::SAMPLE_ONE.to_string(),
                    attributes: self.step.rule_words(),
                }],
                weights,
                leaves: self.step.leaf_codecs(),
            },
            codecs,
        })
    }
}

/// The leaves in the form of a model's data, each with the node that holds it.
pub(crate) fn rows_of(leaves: Vec<NamedLeaf>, nodes: &[NodeIxWire]) -> Vec<WeightSourceWire> {
    let row = |(t, node): (NamedLeaf, &NodeIxWire)| {
        let (dtype, codec) = match t.stored {
            LeafForm::Bf16 => ("BF16", codec_spec("coral/bf16", &[])),
            LeafForm::F32 => ("F32", codec_spec("coral/f32", &[])),
            // A table that names an expert that does not exist is refused at verified startup.
            LeafForm::Below(n) => ("I64", codec_spec(NUMBERS_WITHIN, &[0, n.saturating_sub(1)])),
            LeafForm::Fp8 => ("F8_E4M3", codec_spec(FP8_BLOCKS, &[SCALE_E8M0])),
            LeafForm::Bytes => ("I8", codec_spec("coral/u8", &[])),
            // The operator says which power of two a byte is, and the format which bytes a file may
            // have.
            LeafForm::Scales => (
                "F8_E8M0",
                codec_spec(BYTES_WITHIN, &[SCALE_SHIFT + 1, SCALE_SHIFT + SCALES]),
            ),
        };
        let scales = t
            .scales()
            .zip(t.stored.block())
            .map(|(tensors, [block_rows, block_cols])| WeightScalesWire {
                tensors,
                dtype: "F8_E8M0".into(),
                block_rows,
                block_cols,
            });
        WeightSourceWire {
            node: *node,
            tensors: t.tensors,
            dtype: dtype.into(),
            codec,
            scales,
        }
    };
    leaves.into_iter().zip(nodes).map(row).collect()
}

fn codec_spec(id: &str, words: &[u64]) -> RegisteredSpecWire {
    RegisteredSpecWire {
        id: id.to_string(),
        attributes: words.to_vec(),
    }
}

/// The model family DeepSeek-V4, in the form of DeepSeek-V4-Flash.
pub struct DeepSeek4 {
    /// The rows of the two tables of angles, one for each position of the longest sequence. `None`:
    /// as many as `config.json` allows. If the file allows fewer than this, the tables have the
    /// file's number.
    pub longest: Option<u64>,
    /// The tokens of the longest sequence that the target takes, if that is less than the tables
    /// have rows. A kernel is built for a number of table rows, and short sequences need no index
    /// ([`DeepSeek4Config::leaves_entries_out`]). So a target for short sequences can use the
    /// kernels of long ones and have no index.
    pub max_request_tokens: Option<u64>,
    /// Which steps the graph names for the rows that only the last steps need. This decides in how
    /// many stores a server keeps them.
    pub reads: WindowReads,
    /// **The chips that share one program**, if a target has such. The graph is then the one that
    /// their program computes:
    /// - an index is searched in as many parts, each of which gives the scores of its entries, and
    ///   one operator chooses by them, so there is one choice. The attention reads it as truths.
    ///   Without this each of [`INDEX_PARTS`] parts chooses, and one operator the best of these;
    /// - each matrix of the checkpoint is a weight of its own, and not one with that of another
    ///   product of the same row;
    /// - the codes of a kept row, with their scales and its mark, lie in one array, and its turned
    ///   numbers in another; so do the codes and the scales of the index's entries; the raw rows of
    ///   a layer's two compressors lie in one;
    /// - what lies in one row of a store is computed in one stretch, with a look at the table of
    ///   angles of its own.
    pub chips: Option<usize>,
    /// Whether a checkpoint that has only 32-bit floats is accepted, as a test's device needs it.
    /// No target accepts one: in that form a scale is any float, and no number format says which
    /// scales the experts can represent.
    pub floats: bool,
}

impl DeepSeek4 {
    /// The configuration of a checkpoint with the settings of this value.
    ///
    /// # Errors
    /// What [`DeepSeek4Config::read`] refuses.
    pub(crate) fn config(&self, source: &mut ConfigReader) -> Result<DeepSeek4Config, ModelError> {
        let c = DeepSeek4Config::read(source)?;
        if c.format == 1 && !self.floats {
            return Err(ModelError::Unsupported(
                "torch_dtype".into(),
                ConfigValue::Text("float32".into()),
            ));
        }
        let context = self
            .longest
            .map_or(c.max_context_tokens, |n| n.min(c.max_context_tokens));
        let texts = self.max_request_tokens.map_or(context, |n| n.min(context));
        Ok(DeepSeek4Config {
            max_context_tokens: context,
            max_request_tokens: texts,
            reads: self.reads,
            chips: self.chips,
            ..c
        })
    }
}

impl ModelSpec for DeepSeek4 {
    fn name(&self) -> &'static str {
        "DeepSeek-V4"
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["deepseek_v4"]
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        let made = DeepSeek4Model::new(self.config(config)?).and_then(|m| m.reference());
        made.map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
    }
}
