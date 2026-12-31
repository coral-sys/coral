//! **What a node computes**: the ops of the op table with their attribute words, read from a plan's
//! words ([`Op::from_attributes`]), and what each says of itself.

use super::family::{tensor_of, FamilyOp, OpFamily};
use super::{attention, dense, experts, mla, quant, recurrent, Members};
use crate::judge::stored::Elem;

/// **A dense op with its attribute words** (`coral-op-dense`'s table; [`Op::from_attributes`] reads
/// a plan's words).
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// `coral/lookup` (places, rows, width): row numbers; table. [`dense::lookup`].
    Lookup {
        /// Rows looked up.
        places: usize,
        /// The table's rows.
        rows: usize,
        /// The table's width.
        width: usize,
    },
    /// `coral/lookup-rows` (places, rows, width, from): row numbers of a larger table; the rows
    /// `from` to `from + rows` of it. [`dense::lookup`] of the numbers less `from`.
    LookupRows {
        /// Rows looked up.
        places: usize,
        /// The rows that are here.
        rows: usize,
        /// The table's width.
        width: usize,
        /// The first of them in the larger table.
        from: usize,
    },
    /// `coral/matmul` (places, out, in, format): rows of `in`; weight, `out` rows of `in`.
    /// [`dense::gemm`].
    Matmul {
        /// Rows.
        places: usize,
        /// Output columns.
        out: usize,
        /// The reduced width.
        inner: usize,
    },
    /// `coral/rms-norm` and `coral/rms-norm-plus-one` (places, width, eps numerator, eps
    /// denominator, format): rows; weight. [`dense::rms_norm`].
    RmsNorm {
        /// Rows.
        places: usize,
        /// Elements per row.
        width: usize,
        /// Epsilon's numerator.
        eps_num: u64,
        /// Epsilon's denominator.
        eps_den: u64,
        /// What is added to the stored weight: 0, or 1 for `rms-norm-plus-one`.
        offset: u64,
    },
    /// `coral/add` (length, count, format): `count` tensors. [`dense::add`].
    Add {
        /// Elements of each tensor.
        length: usize,
        /// The tensors added.
        count: usize,
    },
    /// `coral/gated-silu` (length, format): gate; up. [`dense::silu_mul`].
    GatedSilu {
        /// Elements of each tensor.
        length: usize,
    },
    /// `coral/affine` (length, factor, less, over, format): a tensor. [`super::picture::affine`].
    Affine {
        /// Elements.
        length: usize,
        /// What each is multiplied by.
        up: u64,
        /// What is taken off then.
        less: u64,
        /// What that is divided by.
        parts: u64,
    },
    /// `coral/swap-axes` (a, b, c, d): `a` x `b` x `c` runs of `d`. [`super::picture::swap_axes`].
    SwapAxes {
        /// The words.
        words: [usize; 4],
    },
    /// `coral/layer-norm` (places, width, eps numerator, eps denominator, format): rows; weight;
    /// bias. [`super::picture::layer_norm`].
    LayerNorm {
        /// Rows.
        places: usize,
        /// Elements per row.
        width: usize,
        /// Epsilon's numerator.
        eps_num: u64,
        /// Epsilon's denominator.
        eps_den: u64,
    },
    /// `coral/gelu-tanh` (length, format): a tensor. [`super::picture::gelu_tanh`].
    GeluTanh {
        /// Elements.
        length: usize,
    },
    /// `coral/mean-rows` (groups, count, width, format): `groups` x `count` rows.
    /// [`super::picture::mean_rows`].
    MeanRows {
        /// The groups.
        groups: usize,
        /// The rows of each.
        count: usize,
        /// Elements per row.
        width: usize,
    },
    /// `coral/gated-gelu-tanh` (length, format): gate; up. [`dense::gelu_mul`].
    GatedGelu {
        /// Elements of each tensor.
        length: usize,
    },
    /// `coral/scale` (length, numerator, denominator, format): one tensor. [`dense::scale`].
    Scale {
        /// Elements of the tensor.
        length: usize,
        /// The fraction's numerator.
        num: u64,
        /// Its denominator.
        den: u64,
    },
    /// `coral/lookup-or-auxiliary` (rows, width, numerator, denominator, auxiliary, format): a
    /// word; table; `auxiliary` rows, one tensor or none. [`dense::lookup_or_auxiliary`].
    LookupOrAuxiliary {
        /// Rows of the table.
        rows: usize,
        /// Elements of a row.
        width: usize,
        /// The numerator of the fraction that a table's row is scaled by.
        num: u64,
        /// Its denominator.
        den: u64,
        /// Rows of the auxiliary input.
        auxiliary: usize,
    },
    /// `coral/rope-cos` and `coral/rope-sin` (places, dim, theta, scaled, factor, low, high,
    /// original, format): positions. [`dense::rope_angles`].
    Angles {
        /// Positions.
        places: usize,
        /// Entries a row (twice the angles).
        dim: usize,
        /// The frequencies' base.
        theta: u64,
        /// The long-context stretch (`scaled` 1).
        stretch: Option<dense::RopeStretch>,
        /// Cosines or sines.
        trig: dense::Trig,
    },
    /// `coral/rotate` (places, heads, dim, format): rows of heads; cosines; sines.
    /// [`dense::rotate`].
    Rotate {
        /// Rows.
        places: usize,
        /// Heads a row.
        heads: usize,
        /// The head width.
        dim: usize,
    },
    /// `coral/turn-cos` and `coral/turn-sin` (places, half, format): positions; frequencies.
    /// [`super::turn::angles`].
    Turn {
        /// Positions.
        places: usize,
        /// Frequencies, and angles a row.
        half: usize,
        /// Cosines or sines.
        trig: dense::Trig,
    },
    /// `coral/rotate-pairs` (places, heads, dim, format): rows of heads; cosines; sines.
    /// [`super::turn::pairs`].
    RotatePairs {
        /// Rows.
        places: usize,
        /// Heads a row.
        heads: usize,
        /// The head width.
        dim: usize,
    },
    /// `coral/attention` (places, heads, kv_heads, dim, mask, window, skip, format): q; K members;
    /// V members; and with `skip`, mark members. `coral/attention-scaled` has the divisor as a
    /// ninth word. [`attention::attention`].
    Attention(attention::Attention),
    /// `coral/mla-attend-latent` (places, heads, nope, rope, latent, value, gain numerator, gain
    /// denominator, format): the queries' two parts; the weight; latent members; members of the
    /// keys' part with position. [`mla::attend_latent`].
    AttendLatent(mla::LatentAttention),
    /// `coral/slice` (rows, columns, first, count): one tensor. [`dense::slice`].
    Slice {
        /// Rows.
        rows: usize,
        /// Columns of the input.
        columns: usize,
        /// The first column kept.
        first: usize,
        /// Columns kept.
        count: usize,
    },
    /// `coral/concat` (places, then one width an input). [`dense::concat`].
    Concat {
        /// Rows.
        places: usize,
        /// Each input's width.
        widths: Vec<usize>,
    },
    /// `coral/sample` (vocab): a logits row; the seven settings words; the position. Discrete:
    /// judged by its relation ([`super::sample::allowed`]); its value is the greedy pick or `-1`
    /// where those are the only answer, NaN elsewhere.
    Sample {
        /// Logits a row.
        vocab: usize,
    },
    /// `coral/feed-word` (vocab): the leaf's token; the output of the step before, one member or
    /// none. The value is that output if there is one, else the leaf's token; 0 for a token outside
    /// `[0, vocab)`.
    FeedToken {
        /// Tokens of the vocabulary.
        vocab: usize,
    },
    /// `coral/conv-step` (channels, taps, format): the kept inputs or none; the row; the weight.
    /// [`recurrent::conv_step`].
    ConvStep {
        /// Channels.
        channels: usize,
        /// Kept inputs a channel.
        taps: usize,
        /// The format of the result.
        format: Elem,
    },
    /// `coral/conv-shift` (channels, taps): the kept inputs or none; the row.
    /// [`recurrent::conv_shift`].
    ConvShift {
        /// Channels.
        channels: usize,
        /// Kept inputs a channel.
        taps: usize,
    },
    /// `coral/gated-delta` (heads, value heads, key width, value width, epsilon's numerator and
    /// denominator): the state or none; the row; the two gates; the layer's two rows. Stored in
    /// f32. [`recurrent::gated_delta`].
    GatedDelta {
        /// The heads and their widths.
        sizes: recurrent::StepSizes,
        /// Epsilon's numerator and denominator.
        eps: (u64, u64),
    },
    /// `coral/gated-delta-read` (the same six, format): the state after the row; the row.
    /// [`recurrent::gated_delta_read`].
    GatedDeltaRead {
        /// The heads and their widths.
        sizes: recurrent::StepSizes,
        /// Epsilon's numerator and denominator.
        eps: (u64, u64),
        /// The format of the result.
        format: Elem,
    },
    /// `coral/gated-sigmoid` (gates, each, format): the gates; `each` values a gate.
    /// [`recurrent::gated_sigmoid`].
    GatedSigmoid {
        /// Gates.
        gates: usize,
        /// Values a gate.
        each: usize,
        /// The format of the result.
        format: Elem,
    },
    /// `coral/expert-choice` (experts, chosen, score, groups, kept): a row of logits. Discrete:
    /// judged by its relation ([`experts::choice`]); its value is the choice with no slack, best
    /// first. Softmax scores and one group only.
    ExpertChoice {
        /// The experts in all.
        experts: usize,
        /// The experts a row takes.
        chosen: usize,
    },
    /// `coral/expert-weights` (experts, chosen, score, normalized, factor's numerator, denominator,
    /// format): the logits; the experts taken. [`experts::weights`].
    ExpertWeights {
        /// The experts in all.
        experts: usize,
        /// The experts a row takes.
        chosen: usize,
        /// Whether the weights are divided by their sum.
        normalized: bool,
        /// The factor's numerator and denominator.
        factor: (u64, u64),
    },
    /// `coral/expert-product` (experts, chosen, in, out, own, from, count, parts, format): one row,
    /// or one a pick; the experts taken; the weights in `parts` tensors. [`experts::product`].
    ExpertProduct {
        /// The words the value reads.
        words: experts::PickProduct,
        /// The experts a row takes.
        chosen: usize,
        /// The experts whose weights are there.
        count: usize,
        /// The weight tensors.
        parts: usize,
    },
    /// `coral/expert-sum` (chosen, width, format): the weights; the experts' results.
    /// [`experts::sum`].
    ExpertSum {
        /// The experts a row takes.
        chosen: usize,
        /// Elements of a result.
        width: usize,
    },
    /// `coral/repeat-slice` (width, start, length, times): one tensor. [`dense::repeat_slice`].
    RepeatSlice {
        /// Elements of the input.
        width: usize,
        /// The first element of the run.
        start: usize,
        /// The run's length.
        length: usize,
        /// How many times the run repeats.
        times: usize,
    },
    /// `coral/quant-fp8-e4m3` (places, width, group, scale_form): rows. The value is
    /// `code * scale`, one number an element, judged by [`quant::judge_products`]; a kernel stores
    /// the two apart, and [`quant::judge`] judges them so.
    QuantFp8(quant::Quant),
    /// An operator of a family, which says itself what is asked of it. [`super::family`].
    Family(OpFamily),
}

/// The output format a format word names (0 bf16, 1 f32), `None` for any other word.
pub fn format_of(word: u64) -> Option<Elem> {
    match word {
        0 => Some(Elem::Bf16),
        1 => Some(Elem::F32),
        _ => None,
    }
}

impl Op {
    /// **Which of the `len` elements of its result are numbers that it read, unchanged**, over the
    /// operands `inputs`: of an operator whose rule gives room to the others. The judge holds these
    /// bit for bit. Empty: none is.
    #[must_use]
    pub fn copied(&self, inputs: &[&[&[f64]]], len: usize) -> Vec<bool> {
        let Op::LookupOrAuxiliary { rows, width, .. } = self else {
            return Vec::new();
        };
        let words = inputs
            .first()
            .and_then(|members| members.first().copied())
            .unwrap_or(&[]);
        if !words.iter().any(|word| *word >= *rows as f64) {
            return Vec::new();
        }
        (0..len)
            .map(|i| {
                words
                    .get(i / (*width).max(1))
                    .is_some_and(|word| *word >= *rows as f64)
            })
            .collect()
    }

    /// **The op `id` with attribute words `w`**, and the output format its format word names
    /// (`None` for an op with no format word: it moves data and is exact).
    ///
    /// # Errors
    /// An unknown id, the wrong number of words, a zero size, or a format word that names no
    /// format.
    pub fn from_attributes(id: &str, w: &[u64]) -> Result<(Op, Option<Elem>), String> {
        if let Some(of) = OpFamily::of_words(id, w) {
            return of.map(|(op, format)| (Op::Family(op), format));
        }
        let n = |i: usize| usize::try_from(w[i]).map_err(|_| format!("{id}: word {i} is {}", w[i]));
        let want = |k: usize| {
            if w.len() == k {
                Ok(())
            } else {
                Err(format!("{id}: {} words, the op takes {k}", w.len()))
            }
        };
        let fmt = |i: usize| {
            format_of(w[i])
                .map(Some)
                .ok_or_else(|| format!("{id}: format word {}", w[i]))
        };
        let op = match id {
            "coral/lookup" => {
                want(3)?;
                (
                    Op::Lookup {
                        places: n(0)?,
                        rows: n(1)?,
                        width: n(2)?,
                    },
                    None,
                )
            }
            "coral/lookup-rows" => {
                want(4)?;
                (
                    Op::LookupRows {
                        places: n(0)?,
                        rows: n(1)?,
                        width: n(2)?,
                        from: n(3)?,
                    },
                    None,
                )
            }
            "coral/matmul" => {
                want(4)?;
                (
                    Op::Matmul {
                        places: n(0)?,
                        out: n(1)?,
                        inner: n(2)?,
                    },
                    fmt(3)?,
                )
            }
            "coral/rms-norm" | "coral/rms-norm-plus-one" => {
                want(5)?;
                let offset = u64::from(id != "coral/rms-norm");
                (
                    Op::RmsNorm {
                        places: n(0)?,
                        width: n(1)?,
                        eps_num: w[2],
                        eps_den: w[3],
                        offset,
                    },
                    fmt(4)?,
                )
            }
            "coral/add" => {
                want(3)?;
                (
                    Op::Add {
                        length: n(0)?,
                        count: n(1)?,
                    },
                    fmt(2)?,
                )
            }
            "coral/gated-silu" => {
                want(2)?;
                (Op::GatedSilu { length: n(0)? }, fmt(1)?)
            }
            "coral/gated-gelu-tanh" => {
                want(2)?;
                (Op::GatedGelu { length: n(0)? }, fmt(1)?)
            }
            "coral/affine" => {
                want(5)?;
                (
                    Op::Affine {
                        length: n(0)?,
                        up: w[1],
                        less: w[2],
                        parts: w[3],
                    },
                    fmt(4)?,
                )
            }
            "coral/swap-axes" => {
                want(4)?;
                (
                    Op::SwapAxes {
                        words: [n(0)?, n(1)?, n(2)?, n(3)?],
                    },
                    None,
                )
            }
            "coral/layer-norm" => {
                want(5)?;
                (
                    Op::LayerNorm {
                        places: n(0)?,
                        width: n(1)?,
                        eps_num: w[2],
                        eps_den: w[3],
                    },
                    fmt(4)?,
                )
            }
            "coral/gelu-tanh" => {
                want(2)?;
                (Op::GeluTanh { length: n(0)? }, fmt(1)?)
            }
            "coral/mean-rows" => {
                want(4)?;
                (
                    Op::MeanRows {
                        groups: n(0)?,
                        count: n(1)?,
                        width: n(2)?,
                    },
                    fmt(3)?,
                )
            }
            "coral/scale" => {
                want(4)?;
                if w[1] == w[2] {
                    return Err(format!("{id}: a fraction of 1"));
                }
                (
                    Op::Scale {
                        length: n(0)?,
                        num: w[1],
                        den: w[2],
                    },
                    fmt(3)?,
                )
            }
            "coral/lookup-or-auxiliary" => {
                want(6)?;
                (
                    Op::LookupOrAuxiliary {
                        rows: n(0)?,
                        width: n(1)?,
                        num: w[2],
                        den: w[3],
                        auxiliary: n(4)?,
                    },
                    fmt(5)?,
                )
            }
            "coral/rope-cos" | "coral/rope-sin" => {
                want(9)?;
                let stretch = match w[3] {
                    0 if w[4..8].iter().all(|&x| x == 0) => None,
                    1 if w[4] >= 1 && w[5] < w[6] && w[7] >= 1 => Some(dense::RopeStretch {
                        factor: w[4],
                        low: w[5],
                        high: w[6],
                        original: w[7],
                    }),
                    _ => return Err(format!("{id}: stretch words {:?}", &w[3..8])),
                };
                let f = if id == "coral/rope-cos" {
                    dense::Trig::Cos
                } else {
                    dense::Trig::Sin
                };
                if w[1] < 2 || !w[1].is_multiple_of(2) {
                    return Err(format!("{id}: dim {}", w[1]));
                }
                (
                    Op::Angles {
                        places: n(0)?,
                        dim: n(1)?,
                        theta: w[2],
                        stretch,
                        trig: f,
                    },
                    fmt(8)?,
                )
            }
            "coral/rotate" => {
                want(4)?;
                (
                    Op::Rotate {
                        places: n(0)?,
                        heads: n(1)?,
                        dim: n(2)?,
                    },
                    fmt(3)?,
                )
            }
            "coral/turn-cos" | "coral/turn-sin" => {
                want(3)?;
                let f = if id == "coral/turn-cos" {
                    dense::Trig::Cos
                } else {
                    dense::Trig::Sin
                };
                (
                    Op::Turn {
                        places: n(0)?,
                        half: n(1)?,
                        trig: f,
                    },
                    fmt(2)?,
                )
            }
            "coral/rotate-pairs" => {
                want(4)?;
                if w[2] < 2 || !w[2].is_multiple_of(2) {
                    return Err(format!("{id}: dim {}", w[2]));
                }
                (
                    Op::RotatePairs {
                        places: n(0)?,
                        heads: n(1)?,
                        dim: n(2)?,
                    },
                    fmt(3)?,
                )
            }
            "coral/attention" | "coral/attention-scaled" => {
                let scaled = id == "coral/attention-scaled";
                want(if scaled { 9 } else { 8 })?;
                let divisor = if scaled { n(8)? } else { n(3)? };
                if scaled && divisor == n(3)? {
                    return Err(format!(
                        "{id}: a divisor of the head's own size is the operator without one"
                    ));
                }
                let mask = attention::Mask::from_attributes(w[4], n(5)?)
                    .ok_or_else(|| format!("{id}: mask {}", w[4]))?;
                let format = fmt(7)?;
                let a = attention::Attention {
                    places: n(0)?,
                    heads: n(1)?,
                    kv_heads: n(2)?,
                    dim: n(3)?,
                    mask,
                    skip: w[6] == 1,
                    divisor,
                };
                (Op::Attention(a), format)
            }
            "coral/mla-attend-latent" => {
                want(9)?;
                let a = mla::LatentAttention {
                    places: n(0)?,
                    heads: n(1)?,
                    nope: n(2)?,
                    rope: n(3)?,
                    latent: n(4)?,
                    value: n(5)?,
                    gain_num: w[6],
                    gain_den: w[7],
                };
                let format = fmt(8)?.ok_or_else(|| format!("{id}: a word that names no format"))?;
                (Op::AttendLatent(a), Some(format))
            }
            "coral/slice" => {
                want(4)?;
                (
                    Op::Slice {
                        rows: n(0)?,
                        columns: n(1)?,
                        first: n(2)?,
                        count: n(3)?,
                    },
                    None,
                )
            }
            "coral/concat" => {
                if w.len() < 2 {
                    return Err(format!(
                        "{id}: {} words, the op takes places and one width an input",
                        w.len()
                    ));
                }
                let widths = (1..w.len()).map(n).collect::<Result<_, _>>()?;
                (
                    Op::Concat {
                        places: n(0)?,
                        widths,
                    },
                    None,
                )
            }
            "coral/sample" => {
                want(1)?;
                if w[0] > coral_op_dense::sample::MAX_VOCAB {
                    return Err(format!(
                        "{id}: vocab {} above {}",
                        w[0],
                        coral_op_dense::sample::MAX_VOCAB
                    ));
                }
                (Op::Sample { vocab: n(0)? }, None)
            }
            "coral/feed-word" => {
                want(1)?;
                if w[0] > coral_op_dense::sample::MAX_VOCAB {
                    return Err(format!(
                        "{id}: vocab {} above {}",
                        w[0],
                        coral_op_dense::sample::MAX_VOCAB
                    ));
                }
                (Op::FeedToken { vocab: n(0)? }, None)
            }
            "coral/conv-step" => {
                want(3)?;
                let format =
                    format_of(w[2]).ok_or_else(|| format!("{id}: format word {}", w[2]))?;
                (
                    Op::ConvStep {
                        channels: n(0)?,
                        taps: n(1)?,
                        format,
                    },
                    Some(format),
                )
            }
            "coral/conv-shift" => {
                want(2)?;
                (
                    Op::ConvShift {
                        channels: n(0)?,
                        taps: n(1)?,
                    },
                    None,
                )
            }
            "coral/gated-delta" | "coral/gated-delta-read" => {
                let read = id == "coral/gated-delta-read";
                want(6 + usize::from(read))?;
                if w[0] == 0 || !w[1].is_multiple_of(w[0]) {
                    return Err(format!("{id}: {} key heads for {} value heads", w[0], w[1]));
                }
                let sizes = recurrent::StepSizes {
                    heads: n(0)?,
                    v_heads: n(1)?,
                    k: n(2)?,
                    v: n(3)?,
                };
                let eps = (w[4], w[5]);
                if read {
                    let format =
                        format_of(w[6]).ok_or_else(|| format!("{id}: format word {}", w[6]))?;
                    (Op::GatedDeltaRead { sizes, eps, format }, Some(format))
                } else {
                    (
                        Op::GatedDelta { sizes, eps },
                        format_of(coral_op_dense::recurrent::delta::STATE_FORMAT),
                    )
                }
            }
            "coral/gated-sigmoid" => {
                want(3)?;
                let format =
                    format_of(w[2]).ok_or_else(|| format!("{id}: format word {}", w[2]))?;
                (
                    Op::GatedSigmoid {
                        gates: n(0)?,
                        each: n(1)?,
                        format,
                    },
                    Some(format),
                )
            }
            "coral/expert-choice" => {
                want(5)?;
                if w[2] != 0 || w[3] != 1 || w[4] != 1 {
                    return Err(format!(
                        "{id}: the oracle takes softmax scores and one group of experts, not {:?}",
                        &w[2..]
                    ));
                }
                (
                    Op::ExpertChoice {
                        experts: n(0)?,
                        chosen: n(1)?,
                    },
                    None,
                )
            }
            "coral/expert-weights" => {
                want(7)?;
                if w[2] != 0 || w[3] > 1 {
                    return Err(format!(
                        "{id}: the oracle takes softmax scores, not {:?}",
                        &w[2..4]
                    ));
                }
                let (normalized, factor) = (w[3] == 1, (w[4], w[5]));
                (
                    Op::ExpertWeights {
                        experts: n(0)?,
                        chosen: n(1)?,
                        normalized,
                        factor,
                    },
                    fmt(6)?,
                )
            }
            "coral/expert-product" => {
                want(9)?;
                if w[4] > 1
                    || w[7] == 0
                    || !w[6].is_multiple_of(w[7])
                    || w[5].saturating_add(w[6]) > w[0]
                {
                    return Err(format!("{id}: words {w:?}"));
                }
                let words = experts::PickProduct {
                    experts: n(0)?,
                    inner: n(2)?,
                    out: n(3)?,
                    own: w[4] == 1,
                    from: n(5)?,
                };
                (
                    Op::ExpertProduct {
                        words,
                        chosen: n(1)?,
                        count: n(6)?,
                        parts: n(7)?,
                    },
                    fmt(8)?,
                )
            }
            "coral/expert-sum" => {
                want(3)?;
                (
                    Op::ExpertSum {
                        chosen: n(0)?,
                        width: n(1)?,
                    },
                    fmt(2)?,
                )
            }
            "coral/repeat-slice" => {
                want(4)?;
                if w[1] + w[2] > w[0] {
                    return Err(format!(
                        "{id}: a run of {} from {} past {} elements",
                        w[2], w[1], w[0]
                    ));
                }
                (
                    Op::RepeatSlice {
                        width: n(0)?,
                        start: n(1)?,
                        length: n(2)?,
                        times: n(3)?,
                    },
                    None,
                )
            }
            "coral/quant-fp8-e4m3" => (
                Op::QuantFp8(quant::Quant::from_attributes(w).map_err(|e| format!("{id}: {e}"))?),
                None,
            ),
            "coral/quant-mx" => (
                Op::QuantFp8(quant::Quant::of_mx(w).map_err(|e| format!("{id}: {e}"))?),
                None,
            ),
            _ => return Err(format!("op {id:?}: the oracle has no meaning for it")),
        };
        // The size words, each at least 1 (the op's wf); a concat's are all its words.
        let sizes: &[usize] = match id {
            "coral/lookup" | "coral/lookup-rows" | "coral/matmul" | "coral/rotate"
            | "coral/rotate-pairs" => &[0, 1, 2],
            "coral/rms-norm"
            | "coral/rms-norm-plus-one"
            | "coral/affine"
            | "coral/swap-axes"
            | "coral/layer-norm" => &[0, 1, 2, 3],
            "coral/mean-rows" => &[0, 1, 2],
            "coral/lookup-or-auxiliary" => &[0, 1, 2, 3, 4],
            "coral/rope-cos" | "coral/rope-sin" => &[0, 1, 2],
            "coral/add" | "coral/turn-cos" | "coral/turn-sin" => &[0, 1],
            "coral/scale" => &[0, 1, 2],
            "coral/attention" => &[0, 1, 2, 3],
            "coral/mla-attend-latent" => &[0, 1, 2, 3, 4, 5, 6, 7],
            "coral/attention-scaled" => &[0, 1, 2, 3, 8],
            "coral/slice" => &[0, 1, 3],
            "coral/repeat-slice" => &[2, 3],
            "coral/conv-step" | "coral/conv-shift" | "coral/gated-sigmoid" => &[0, 1],
            "coral/gated-delta" | "coral/gated-delta-read" => &[0, 1, 2, 3, 4, 5],
            "coral/expert-choice" | "coral/expert-sum" => &[0, 1],
            "coral/expert-weights" => &[0, 1, 4, 5],
            "coral/expert-product" => &[0, 1, 2, 3, 6],
            _ => &[0],
        };
        let all: Vec<usize> = (0..w.len()).collect();
        let sizes = if id == "coral/concat" {
            &all[..]
        } else {
            sizes
        };
        if let Some(&i) = sizes.iter().find(|&&i| w[i] == 0) {
            return Err(format!("{id}: size word {i} is 0"));
        }
        Ok(op)
    }

    /// The op's id in the op table ([`crate::judge::ops::OPS`]).
    pub fn id(&self) -> &'static str {
        match self {
            Op::Lookup { .. } => "coral/lookup",
            Op::LookupRows { .. } => "coral/lookup-rows",
            Op::Matmul { .. } => "coral/matmul",
            Op::RmsNorm { offset: 0, .. } => "coral/rms-norm",
            Op::RmsNorm { .. } => "coral/rms-norm-plus-one",
            Op::Add { .. } => "coral/add",
            Op::GatedSilu { .. } => "coral/gated-silu",
            Op::GatedGelu { .. } => "coral/gated-gelu-tanh",
            Op::Affine { .. } => "coral/affine",
            Op::SwapAxes { .. } => "coral/swap-axes",
            Op::LayerNorm { .. } => "coral/layer-norm",
            Op::GeluTanh { .. } => "coral/gelu-tanh",
            Op::MeanRows { .. } => "coral/mean-rows",
            Op::Scale { .. } => "coral/scale",
            Op::LookupOrAuxiliary { .. } => "coral/lookup-or-auxiliary",
            Op::Angles {
                trig: dense::Trig::Cos,
                ..
            } => "coral/rope-cos",
            Op::Angles {
                trig: dense::Trig::Sin,
                ..
            } => "coral/rope-sin",
            Op::Rotate { .. } => "coral/rotate",
            Op::Turn {
                trig: dense::Trig::Cos,
                ..
            } => "coral/turn-cos",
            Op::Turn {
                trig: dense::Trig::Sin,
                ..
            } => "coral/turn-sin",
            Op::RotatePairs { .. } => "coral/rotate-pairs",
            Op::Attention(a) if a.divisor != a.dim => "coral/attention-scaled",
            Op::Attention(_) => "coral/attention",
            Op::AttendLatent(_) => "coral/mla-attend-latent",
            Op::Slice { .. } => "coral/slice",
            Op::Concat { .. } => "coral/concat",
            Op::RepeatSlice { .. } => "coral/repeat-slice",
            Op::ConvStep { .. } => "coral/conv-step",
            Op::ConvShift { .. } => "coral/conv-shift",
            Op::GatedDelta { .. } => "coral/gated-delta",
            Op::GatedDeltaRead { .. } => "coral/gated-delta-read",
            Op::GatedSigmoid { .. } => "coral/gated-sigmoid",
            Op::Sample { .. } => "coral/sample",
            Op::FeedToken { .. } => "coral/feed-word",
            Op::ExpertChoice { .. } => "coral/expert-choice",
            Op::ExpertWeights { .. } => "coral/expert-weights",
            Op::ExpertProduct { .. } => "coral/expert-product",
            Op::ExpertSum { .. } => "coral/expert-sum",
            Op::QuantFp8(q) => q.id(),
            Op::Family(f) => f.id(),
        }
    }

    /// **Whether the op chooses experts**: what it gives is judged by its own relation
    /// ([`Op::chooses`]), and what follows is worked out for the choice that a kernel made.
    pub fn is_choice(&self) -> bool {
        match self {
            Op::ExpertChoice { .. } => true,
            Op::Family(f) => f.is_choice(),
            _ => false,
        }
    }

    /// **Whether a row with the operands `args` may take the experts `ids`**, by the op's own
    /// relation.
    ///
    /// # Errors
    /// Why not, operands that do not fit, and an op that chooses none.
    pub fn chooses(&self, args: &[Members<'_>], ids: &[f64]) -> Result<(), String> {
        match self {
            Op::ExpertChoice { experts, .. } => {
                experts::choice(tensor_of(args, 0, *experts)?.values, ids)
            }
            Op::Family(f) => f.chooses(args, ids),
            _ => Err(format!("{} chooses no expert", self.id())),
        }
    }

    /// **What the op's rule adds for each element by the size of the one beside it**
    /// ([`crate::policy::Size::Beside`]), from the node's operands `inputs`, a gate and a value.
    /// Empty where the rule reads no such size, and where the operands are not given.
    pub fn also_allowed(&self, inputs: &[&[&[f64]]]) -> Vec<f64> {
        match (
            crate::judge::ops::rate(self.id(), crate::policy::Size::Beside),
            inputs,
        ) {
            // A GELU without a gate is its number times a factor that a kernel stores as 0 where it
            // is faint.
            (rate, [_, [up]] | [[up]]) if rate > 0.0 => up.iter().map(|u| rate * u.abs()).collect(),
            _ => Vec::new(),
        }
    }

    /// **Whether the operator `id` with the words `w` gives numbers of FP8**: by its own kind, and
    /// by the format that its words name. An operator that comes to this list has to say it.
    ///
    /// # Errors
    /// As [`Op::from_attributes`]: an operator without a meaning here, or words that it does not
    /// take.
    pub fn gives_fp8(id: &str, w: &[u64]) -> Result<bool, String> {
        let (op, format) = Op::from_attributes(id, w)?;
        let quantizer = match op {
            Op::QuantFp8(_) => true,
            Op::Lookup { .. }
            | Op::LookupRows { .. }
            | Op::Matmul { .. }
            | Op::RmsNorm { .. }
            | Op::Add { .. }
            | Op::GatedSilu { .. }
            | Op::GatedGelu { .. }
            | Op::Scale { .. }
            | Op::LookupOrAuxiliary { .. }
            | Op::Affine { .. }
            | Op::SwapAxes { .. }
            | Op::LayerNorm { .. }
            | Op::GeluTanh { .. }
            | Op::MeanRows { .. }
            | Op::Angles { .. }
            | Op::Rotate { .. }
            | Op::Turn { .. }
            | Op::RotatePairs { .. }
            | Op::Attention(_)
            | Op::AttendLatent(_)
            | Op::Slice { .. }
            | Op::Concat { .. }
            | Op::Sample { .. }
            | Op::FeedToken { .. }
            | Op::ConvStep { .. }
            | Op::ConvShift { .. }
            | Op::GatedDelta { .. }
            | Op::GatedDeltaRead { .. }
            | Op::GatedSigmoid { .. }
            | Op::ExpertChoice { .. }
            | Op::ExpertWeights { .. }
            | Op::ExpertProduct { .. }
            | Op::ExpertSum { .. }
            | Op::RepeatSlice { .. }
            | Op::Family(_) => false,
        };
        Ok(quantizer || matches!(format, Some(Elem::E4m3 | Elem::Scaled)))
    }

    /// **Elements per row of the op's result**, the row the judge's row term reads (the row its
    /// `rel` names): a matmul's `out`, a norm's `width`, one place's heads for rotate and
    /// attention, one head for rotate-pairs, a lookup's `width`, a slice's `count`, a concat's
    /// summed widths, an add's or gated SiLU's whole `length`, a repeat-slice's run, a quantizer's
    /// group, a convolution's channels, a value head's matrix or its values for the gated delta
    /// step and its read.
    pub fn row_len(&self) -> u64 {
        let n = match self {
            Op::Lookup { width, .. }
            | Op::LookupRows { width, .. }
            | Op::LookupOrAuxiliary { width, .. } => *width,
            Op::Matmul { out, .. } => *out,
            Op::RmsNorm { width, .. }
            | Op::LayerNorm { width, .. }
            | Op::MeanRows { width, .. } => *width,
            Op::SwapAxes { words } => words[3],
            Op::Add { length, .. }
            | Op::GatedSilu { length, .. }
            | Op::GatedGelu { length }
            | Op::Affine { length, .. }
            | Op::GeluTanh { length }
            | Op::Scale { length, .. } => *length,
            Op::Angles { dim, .. } => *dim,
            Op::Rotate { heads, dim, .. } => heads * dim,
            Op::Turn { half, .. } => *half,
            Op::RotatePairs { dim, .. } => *dim,
            Op::Attention(a) => a.heads * a.dim,
            Op::AttendLatent(a) => a.heads * a.value,
            Op::Slice { count, .. } => *count,
            Op::Concat { widths, .. } => widths.iter().sum(),
            Op::RepeatSlice { length, .. } => *length,
            Op::ConvStep { channels, .. } | Op::ConvShift { channels, .. } => *channels,
            Op::GatedDelta { sizes, .. } => sizes.matrix(),
            Op::GatedDeltaRead { sizes, .. } => sizes.v,
            Op::GatedSigmoid { each, .. } => *each,
            Op::Sample { vocab } => *vocab,
            Op::FeedToken { .. } => 1,
            Op::ExpertChoice { chosen, .. } | Op::ExpertWeights { chosen, .. } => *chosen,
            Op::ExpertProduct { words, .. } => words.out,
            Op::ExpertSum { width, .. } => *width,
            Op::QuantFp8(q) => q.group,
            Op::Family(f) => f.row_len(),
        };
        n as u64
    }

    /// The operands the op reads (attention's K, V and marks are one operand each, of one member a
    /// step).
    pub fn arity(&self) -> usize {
        match self {
            Op::Add { count, .. } => *count,
            Op::Attention(a) => 3 + usize::from(a.skip),
            Op::AttendLatent(_) => 5,
            Op::Rotate { .. }
            | Op::RotatePairs { .. }
            | Op::LayerNorm { .. }
            | Op::LookupOrAuxiliary { .. } => 3,
            Op::Affine { .. }
            | Op::SwapAxes { .. }
            | Op::GeluTanh { .. }
            | Op::MeanRows { .. }
            | Op::Slice { .. }
            | Op::RepeatSlice { .. }
            | Op::Angles { .. }
            | Op::ExpertChoice { .. }
            | Op::QuantFp8(_)
            | Op::Scale { .. } => 1,
            Op::ExpertProduct { parts, .. } => 2 + parts,
            Op::Concat { widths, .. } => widths.len(),
            Op::Sample { .. } | Op::ConvStep { .. } => 3,
            Op::GatedDelta { .. } => 6,
            Op::Family(f) => f.arity(),
            _ => 2,
        }
    }
}
