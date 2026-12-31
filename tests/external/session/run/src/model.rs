//! The model: one table with a row of logits for each token, and the sampler. Nothing is kept from
//! step to step, so the next token depends on the last one alone, and [`next`] says which it is.
use coral::model::{
    CheckpointTensorWire, ModelWire, PromptForm, ReferenceModelWire, RegisteredSpecWire,
    SETTINGS_WORDS, TokenModel, TokenStep, WeightSourceWire, ops, slot,
};
use coral::graph::{Kind, ModelGraph, NodeIxWire, Reach};

/// The tokens that the model knows.
pub const VOCAB: u64 = 16;

/// The most tokens of one request, its prompt and its answer together.
pub const LONGEST: u64 = 64;

/// The table's name in the checkpoint.
const TABLE: &str = "table.weight";

/// **The rule that the table holds**: the token after `token`. From any token it comes to all 16
/// before one comes again.
pub fn next(token: u32) -> u32 {
    (5 * token + 3) % VOCAB as u32
}

/// The answer to `prompt` by the rule alone, with nothing of Coral's: what the session is compared
/// with.
pub fn by_the_rule(prompt: &[u32], most: usize) -> Vec<u32> {
    let last = prompt.last().copied();
    std::iter::successors(last.map(next), |w| Some(next(*w)))
        .take(most)
        .collect()
}

/// The checkpoint, a file of `safetensors`: its header with the length word, and its data. The
/// largest number of row `w` stands at `next(w)`.
pub fn checkpoint() -> (Vec<u8>, Vec<u8>) {
    file(|w, c| if c == next(w) { 1f32 } else { 0f32 })
}

/// The file whose table has `number(w, c)` at place `c` of row `w`.
pub(crate) fn file(number: impl Fn(u32, u32) -> f32) -> (Vec<u8>, Vec<u8>) {
    let vocab = VOCAB as u32;
    let all = (0..vocab).flat_map(|w| (0..vocab).map(move |c| (w, c)));
    let numbers = all.map(|(w, c)| number(w, c));
    let data: Vec<u8> = numbers.flat_map(f32::to_le_bytes).collect();
    let json = format!(
        r#"{{"{TABLE}":{{"dtype":"F32","shape":[{VOCAB},{VOCAB}],"data_offsets":[0,{}]}}}}"#,
        data.len()
    );
    let header = [&(json.len() as u64).to_le_bytes()[..], json.as_bytes()].concat();
    (header, data)
}

/// The model as Coral's plan builder takes it.
///
/// # Errors
/// What the graph refuses.
pub fn model() -> Result<TokenModel, String> {
    model_of(|_, looked_up| Ok(looked_up))
}

/// The model whose logits are what `then` makes, in the graph, of the row that the token names.
pub(crate) fn model_of(
    then: impl FnOnce(&mut ModelGraph, NodeIxWire) -> Result<NodeIxWire, String>,
) -> Result<TokenModel, String> {
    let mut graph = ModelGraph::default();
    let g = &mut graph;
    let mut leaf = |s, len| {
        let row = g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
        g.node(row, &[], len)
    };
    let (token, position, settings) = (
        leaf(slot::TOKEN, 1)?,
        leaf(slot::POSITION, 1)?,
        leaf(slot::SETTINGS, SETTINGS_WORDS)?,
    );
    let numbers = VOCAB * VOCAB;
    let row = g.op_index(ops::WEIGHT, &[0, numbers], Kind::Weight)?;
    let table = g.node(row, &[], numbers)?;
    let row = g.op_index(ops::LOOKUP, &[1, VOCAB, VOCAB], Kind::Continuous)?;
    let looked_up = g.node(row, &[(token, Reach::Now), (table, Reach::Now)], VOCAB)?;
    let logits = then(g, looked_up)?;
    let row = g.op_index(ops::SAMPLE, &[VOCAB], Kind::Discrete)?;
    let sample = g.node(
        row,
        &[
            (logits, Reach::Now),
            (settings, Reach::Now),
            (position, Reach::Now),
        ],
        1,
    )?;
    // Every row looks its token up, and only one that gives a token samples.
    g.emitting = vec![sample];
    let step = TokenStep {
        token,
        position,
        settings,
        logits,
        sample,
        vocab: VOCAB,
    };
    let format = |id: &str| RegisteredSpecWire {
        id: id.to_string(),
        attributes: vec![],
    };
    let reference = ReferenceModelWire {
        data: ModelWire {
            // A step that gives no token leaves out what `logits` and `sample` name. Here it
            // computes the logits all the same, so the sampler stands for both.
            graph: TokenStep {
                logits: sample,
                ..step
            }
            .graph_data(&graph)
            .map_err(|e| format!("{e:?}"))?,
            ops: graph.registered_specs(),
            decode: vec![RegisteredSpecWire {
                id: ops::SAMPLE_ONE.to_string(),
                attributes: step.rule_words(),
            }],
            weights: vec![WeightSourceWire {
                node: table,
                tensors: vec![CheckpointTensorWire {
                    name: TABLE.to_string(),
                    shape: vec![VOCAB, VOCAB],
                }],
                dtype: "F32".to_string(),
                codec: format("coral/f32"),
                scales: None,
            }],
            leaves: step.leaf_codecs(),
        },
        codecs: crate::kernels::FORMATS.map(|(id, _)| format(id)).into(),
    };
    Ok(TokenModel {
        stores: vec![],
        regions: vec![],
        region_of: vec![None; graph.nodes.len()],
        max_context_tokens: LONGEST,
        prompt: PromptForm::OneToken,
        reference,
        graph,
    })
}
