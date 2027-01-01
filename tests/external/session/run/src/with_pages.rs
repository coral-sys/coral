//! **A model that keeps pages.** The row that a token names in the table is kept, and the logits of
//! a step are an attention over the rows of all tokens up to its own. So each token of an answer
//! depends on the whole text before it.
use crate::model::{file, model_of, VOCAB};
use coral::graph::{Kind, ModelGraph, NodeIxWire, Reach};
use coral::model::{ops, RegionWire, StoreWire, TokenModel};

/// The words of the attention over rows of `len` numbers: one place a step, one head for queries
/// and one for keys, every place up to the step's own, and 32-bit floats.
pub fn attention_words(len: u64) -> [u64; 8] {
    [1, 1, 1, len, 1, 0, 0, 1]
}

/// Number `c` of the table's row `w`: made up, so that answers with other beginnings differ.
fn number(w: u32, c: u32) -> f32 {
    ((11 * w + 13 * c + 10 * w * c + w * w) % 17) as f32 / 4.0 - 2.0
}

/// What the attention gives for a query over the rows `seen`, which are the keys and the values.
pub fn attended(query: &[f64], seen: &[Vec<f64>]) -> Vec<f64> {
    let root = (query.len() as f64).sqrt();
    let score = |row: &Vec<f64>| query.iter().zip(row).map(|(a, b)| a * b).sum::<f64>() / root;
    let scores: Vec<f64> = seen.iter().map(score).collect();
    let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
    let all: f64 = weights.iter().sum();
    let sum = |c: usize| {
        weights
            .iter()
            .zip(seen)
            .map(|(p, row)| p * row[c])
            .sum::<f64>()
    };
    let any = if seen.is_empty() { 0.0 } else { 1.0 / all };
    (0..query.len())
        .map(|c| if seen.is_empty() { 0.0 } else { sum(c) * any })
        .collect()
}

/// The answer to `prompt` by a plain loop, which keeps no page and looks at the whole text for each
/// token.
pub fn by_a_plain_loop(prompt: &[u32], most: usize) -> Vec<u32> {
    let row = |w: &u32| -> Vec<f64> {
        (0..VOCAB as u32)
            .map(|c| f64::from(number(*w, c)))
            .collect()
    };
    let mut text = prompt.to_vec();
    for _ in 0..most {
        let seen: Vec<_> = text.iter().map(row).collect();
        let logits = attended(&seen[seen.len() - 1], &seen);
        let best = (0..logits.len()).reduce(|a, b| if logits[b] > logits[a] { b } else { a });
        text.extend(best.map(|b| b as u32));
    }
    text.split_off(prompt.len())
}

/// The checkpoint.
pub fn checkpoint() -> (Vec<u8>, Vec<u8>) {
    file(number)
}

/// The model as Coral's plan builder takes it: one store of pages, with one region.
///
/// # Errors
/// What the graph refuses.
pub fn model() -> Result<TokenModel, String> {
    model_with(|_, query| Ok(query))
}

/// The same, whose attention asks with what `then` makes, in the graph, of the row that the token
/// names.
///
/// # Errors
/// What the graph refuses, or `then`.
pub fn model_with(
    then: impl FnOnce(&mut ModelGraph, NodeIxWire) -> Result<NodeIxWire, String>,
) -> Result<TokenModel, String> {
    let mut paged = vec![];
    let mut model = model_of(|g, row| {
        // The query is the same row, looked up once more: the plan builder has one place for a
        // value, so what is kept in the pages cannot also be read as this step's own.
        let look_up = g.nodes[row.0 as usize].clone();
        let query = g.node(look_up.op, &look_up.inputs, VOCAB)?;
        let query = then(g, query)?;
        let op = g.op_index(ops::ATTENTION, &attention_words(VOCAB), Kind::Continuous)?;
        let reads = [
            (query, Reach::Now),
            (row, Reach::Prefix),
            (row, Reach::Prefix),
        ];
        let logits = g.node(op, &reads, VOCAB)?;
        paged = vec![row, logits];
        Ok(logits)
    })?;
    model.stores = vec![StoreWire {
        cells: None,
        steps_read: None,
        in_place: false,
    }];
    model.regions = vec![RegionWire {
        store: 0,
        cell_bytes: 4 * VOCAB,
        has_stated_values: true,
    }];
    for n in paged {
        model.region_of[n.0 as usize] = Some(0);
    }
    Ok(model)
}
