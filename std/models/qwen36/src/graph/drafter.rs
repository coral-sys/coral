//! **The drafter**: the small network of the checkpoint (`mtp.*`) that proposes the token after the
//! next one. One step of it takes a token and the model's row of the token before that, and gives a
//! draft token. Nothing trusts the draft tokens: each is judged by the model's own pick, and no
//! emitted token is computed from them.
//!
//! The authors' code (transformers) does not run the drafter and skips its tensors. So the graph is
//! read from vLLM v0.34.0 (62d4bc3c), which does run it: a comment gives the lines of
//! `vllm/model_executor/models/qwen3_5_mtp.py`, and of
//! `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py` where it says so.
//!
//! **A step at position `p`** reads the token at `p + 1` and the model's row at `p`, after its last
//! norm. It rotates its queries and keys by `p` (speculator.py 494-499), attends to its own steps
//! up to `p`, and proposes the token at `p + 2`. For the draft token after that, the next step
//! takes this draft token as its token and this step's own last row, after its norm, in place of
//! the model's (speculator.py 653-689): one graph serves both.
//!
//! **The head of an FP8 checkpoint's drafter is a copy of the model's in FP8** ([`own_head`]): half
//! the bytes to read in each pass. vLLM has such a copy as an option (`draft_lm_head_quantization:
//! fp8`), with one scale per row; here a scale covers a block. The model's own step keeps the head
//! as the checkpoint has it, so the copy changes neither what the model gives nor how a draft token
//! is judged.
use super::*;
use coral_plan_schema::token_step::Fp8WeightCopy;

/// The input leaf that holds the row of the model, or of the step before.
pub const ROW: u64 = 3;

/// The nodes of the drafter's graph.
#[derive(Clone, Debug)]
pub struct Drafter {
    /// The configuration of the model.
    pub config: Qwen36Config,
    /// The graph of one step.
    pub graph: ModelGraph,
    /// The token.
    pub token: NodeIxWire,
    /// The position of the row.
    pub position: NodeIxWire,
    /// The settings of the request, which no step of the network reads.
    pub settings: NodeIxWire,
    /// The row that the step continues from.
    pub row: NodeIxWire,
    /// The checkpoint tensors, in the order of [`tensors`].
    pub weights: Vec<NodeIxWire>,
    /// The embedded token.
    pub embed: NodeIxWire,
    /// The token and the row, each normalized.
    pub normed: [NodeIxWire; 2],
    /// Both in one row, the token first.
    pub joined: NodeIxWire,
    /// Their projection.
    pub into: NodeIxWire,
    /// The one layer, which attends.
    pub layer: Qwen36Layer,
    /// The last norm: what the next step continues from.
    pub norm_out: NodeIxWire,
    /// The logits.
    pub logits: NodeIxWire,
    /// The draft token.
    pub draft_token: NodeIxWire,
}

/// The codes of [`own_head`].
pub const OWN_HEAD: &str = "mtp.lm_head.weight";

/// **The drafter's own copy of the head, in FP8.** It is no tensor of the checkpoint: `coral pin`
/// makes it from the model's 16-bit head. A scale covers a block of the same size as for the
/// checkpoint's other codes. `None`: the checkpoint is not in FP8, and the drafter reads the
/// model's head.
pub fn own_head(c: &Qwen36Config) -> Option<Fp8WeightCopy> {
    let q = c.fp8.as_ref()?;
    let [head, _] = head_and_angles(c);
    Some(Fp8WeightCopy {
        file: "mtp-lm-head-fp8.safetensors",
        source: head,
        codes: OWN_HEAD,
        scales: "mtp.lm_head.weight_scale_inv",
        block: q.scale_block_shape,
    })
}

/// Every stored tensor that the drafter reads, by weight leaf and in the leaves' order. The
/// embedding table, the table of angles and, in a checkpoint that is not in FP8, the head are the
/// model's own (318-332).
pub fn tensors(c: &Qwen36Config) -> Vec<StoredLeaf> {
    let h = c.hidden;
    let mut all = vec![
        tensor(EMBEDDING, &[c.vocab, h]),
        tensor("mtp.pre_fc_norm_embedding.weight", &[h]),
        tensor("mtp.pre_fc_norm_hidden.weight", &[h]),
        tensor("mtp.fc.weight", &[h, 2 * h]),
    ];
    all.extend(layer_tensors(c, LayerKind::Attention, "mtp.layers.0"));
    all.push(tensor("mtp.norm.weight", &[h]));
    let [head, angles] = head_and_angles(c);
    match own_head(c) {
        None => all.push(head),
        Some(own) => all.push(CheckpointTensor {
            name: own.codes.into(),
            ..head
        }),
    }
    all.push(angles);
    as_stored(c, all)
}

impl Drafter {
    /// The graph of one step of the drafter of `c`: lines 148-193, then 303-308.
    pub fn new(c: Qwen36Config) -> Result<Drafter, String> {
        if !c.drafter {
            return Err(
                "text_config.mtp_num_hidden_layers: no drafter of one layer over the model's own embedding table"
                    .into(),
            );
        }
        let h = c.hidden;
        let mut g = ModelGraph::default();
        let mut input = |s: u64, len: u64| {
            let op_ix = g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
            g.node(op_ix, &[], len)
        };
        let (token, position) = (input(slot::TOKEN, 1)?, input(slot::POSITION, 1)?);
        let settings = input(slot::SETTINGS, SETTINGS_WORDS)?;
        let row = input(ROW, h)?;
        let (weights, mut b) = Build::over(&c, g, tensors(&c), position)?;
        let table = b.weight()?;
        let embed = b.now(ops::LOOKUP, &[1, c.vocab, h], &[token, table], h)?;
        // 163-166. The projection reads its row as it is, in an FP8 checkpoint too
        // (`modules_to_not_convert`).
        let normed = [b.norm(embed, 1, h)?, b.norm(row, 1, h)?];
        let joined = b.now(own_ops::CONCAT, &[1, h, h], &normed, 2 * h)?;
        let into = b.product(joined, h, 2 * h)?;
        // 121-127 and 178-182.
        let layer = b.layer(into, LayerKind::Attention)?;
        let norm_out = b.norm(layer.sum_experts, 1, h)?;
        let rounded = b.as_fp8(norm_out, 1, h, OF_A_ROW)?;
        let logits = b.product(rounded, c.vocab, h)?;
        let (mut g, _) = b.done()?;
        // The largest logit, whatever the request's settings are. vLLM's proposer passes the
        // temperature to its pick (speculator.py 375-383, 416-424), so above 0 its draft tokens may
        // be others.
        let pick = g.op_index(own_ops::FIRST_LARGEST, &[c.vocab], Kind::Discrete)?;
        let draft_token = g.node(pick, &[(logits, Reach::Now)], 1)?;
        // The next step continues from the norm's own row, so the rows of the steps that yield a
        // token are gathered from that row. In FP8 its rounding for the head comes after the
        // gather.
        g.emitting = if rounded == norm_out {
            vec![logits, draft_token]
        } else {
            vec![rounded, logits, draft_token]
        };
        Ok(Drafter {
            config: c,
            graph: g,
            token,
            position,
            settings,
            row,
            weights,
            embed,
            normed,
            joined,
            into,
            layer,
            norm_out,
            logits,
            draft_token,
        })
    }

    /// The step's nodes in the form that all one-token models share.
    pub fn step(&self) -> TokenStep {
        TokenStep {
            token: self.token,
            position: self.position,
            settings: self.settings,
            logits: self.logits,
            sample: self.draft_token,
            vocab: self.config.vocab,
        }
    }
}
