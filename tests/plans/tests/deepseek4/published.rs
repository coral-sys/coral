//! The graph against the authors' own code: a tiny model with a different weight in every role,
//! whose tokens, logits and operators' results
//! `tests/hardware/bench/reference/tiny_deepseek4_card.py` takes from the published files, run with
//! 64-bit numbers in the place of 16 and 32 bits and with the graph's places as vLLM rounds them
//! put in by a hand of its own. That the graph gives the numbers of the authors' unchanged files
//! where these places are put back is held in [`crate::card`]. The authors make an entry where a
//! block closes, for blocks of 8 tokens in the one model and of 128 in the other. The walk gives
//! the same numbers, and with a mistake planted in an operator the comparison names the first value
//! that the mistake reaches.
use crate::walk::{result, Fault, Input, Walk};
use coral_operator_values::math::*;
use coral_model_deepseek4::graph::{own, tensors, DeepSeek4Model, IndexNodes, KeptParts, LeafForm};
use coral_plan_schema::config::{ConfigReader, ConfigValue};
use coral_plan_schema::graph::{RegisteredOp, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_test_plans::deepseek4::{by_leaf, weights, token, SharedNumbers, Tiny};
use std::collections::BTreeMap;

/// How far a number may lie from the authors'. Both sides compute in 64 bits, in another order.
const FAR: f64 = 1e-9;

pub fn numbers(v: &ConfigValue) -> WideNumbers {
    let ConfigValue::List(all) = v else {
        panic!("no list: {v:?}")
    };
    let number = |v: &ConfigValue| match v {
        ConfigValue::Real(x) => *x,
        ConfigValue::Int(n) => *n as f64,
        other => panic!("no number: {other:?}"),
    };
    all.iter().map(number).collect()
}

pub fn reader(text: &str) -> ConfigReader {
    coral_test_plans::config(text).expect("JSON")
}

pub fn prompt(n: usize) -> Vec<u64> {
    (0..n).map(|i| token(n, i)).collect()
}

pub fn max_abs_difference(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| if x == y { 0.0 } else { (x - y).abs() })
        .fold(0.0, f64::max)
}

/// What the file `text` has behind the prompt of `n`: the logits that chose the first and the last
/// of the tokens, and the tokens.
fn answer(text: &str, n: usize) -> [WideNumbers; 3] {
    let mut published = reader(text);
    let Some(ConfigValue::List(cases)) = published.get("cases") else {
        panic!("no cases")
    };
    let of = |case: &ConfigValue| match case {
        ConfigValue::Map(m) => {
            let is = |key: &str, v: ConfigValue| m.get(key) == Some(&v);
            let this = is("run", ConfigValue::Text("wide".into()))
                && is("prompt", ConfigValue::Int(n as i64));
            this.then(|| m.clone())
        }
        _ => None,
    };
    let case: BTreeMap<String, ConfigValue> = cases.iter().find_map(of).expect("the case");
    ["first", "last", "tokens"].map(|key| numbers(&case[key]))
}

/// The name in a file of what it has of the prompt of `n` words, for a model whose index takes as
/// many entries as that of `m`.
fn run_of(m: &DeepSeek4Model, n: usize) -> String {
    format!("k{}-p{n}", m.config.index_chosen)
}

/// One walk after the prompt of `n` tokens, for every file that it is held against.
pub struct Heard<'a> {
    m: &'a DeepSeek4Model,
    n: usize,
    /// What the walk has at the last token of the prompt, by the names of the authors' values.
    values: Vec<(String, WideNumbers)>,
    /// The logits after the prompt and behind each token of the answer but the last.
    rows: Vec<WideNumbers>,
}

impl<'a> Heard<'a> {
    /// Walks `m` with `fault` over the prompt of `n`, and on over the tokens that the file `text`
    /// has after it.
    pub fn over(text: &str, m: &'a DeepSeek4Model, n: usize, fault: Fault) -> Heard<'a> {
        Heard::after(
            text,
            PublishedComparison::over(m, &by_leaf(m, &weights(m)), n, fault),
            n,
            fault,
        )
    }

    /// The same from a walk that stands behind the prompt.
    fn after(text: &str, mut end: PublishedComparison<'a>, n: usize, fault: Fault) -> Heard<'a> {
        let m = end.m;
        let (values, out) = (end.named(), m.step.logits.0 as usize);
        let mut rows = vec![end.last[out].to_vec()];
        let [_, _, tokens] = answer(text, n);
        rows.extend(
            tokens[..tokens.len() - 1]
                .iter()
                .map(|t| end.walk.step(*t as u64, fault)[out].to_vec()),
        );
        Heard { m, n, values, rows }
    }

    /// The first operator whose result at the last token of the prompt is not that of the file
    /// `text`. Where all are the same, they are all that the file has.
    pub fn other_operator(&self, text: &str) -> Option<String> {
        let run = run_of(self.m, self.n);
        let (wrong, held, most) = first_wrong(&self.values, text, &run);
        if wrong.is_none() {
            assert_eq!(
                held,
                compared(text, self.m, &run),
                "values held against the file, of those it has"
            );
            println!(
                "{} words: {held} values differ by at most {most:.1e}",
                self.n
            );
        }
        wrong
    }

    /// Where the tokens, or the logits that chose the first and the last of them, are not those of
    /// the file `text`: the first of them. `stored` is what a server makes of a row of logits.
    pub fn other_tokens(&self, text: &str, stored: fn(&[f64]) -> WideNumbers) -> Option<String> {
        let [first, last, tokens] = answer(text, self.n);
        let rows: Vec<WideNumbers> = self.rows.iter().map(|row| stored(row)).collect();
        let off = max_abs_difference(&rows[0], &first);
        if off >= FAR {
            return Some(format!("the logits behind the prompt differ by {off:.1e}"));
        }
        for (i, (row, token)) in rows.iter().zip(&tokens).enumerate() {
            if largest(row, 1)[0] as f64 != *token {
                return Some(format!("word {i} is another"));
            }
        }
        let after = max_abs_difference(&rows[rows.len() - 1], &last);
        println!(
            "{} words: the logits differ by at most {off:.1e} behind the prompt and {after:.1e} at the last word",
            self.n
        );
        (after >= FAR).then(|| format!("the logits of the last word differ by {after:.1e}"))
    }
}

/// Where the words after a prompt of `n`, or the logits that chose the first and the last of them,
/// are not those of the file `text`, with `fault` in the walk of `m`: the first of them.
pub fn other_tokens(text: &str, m: &DeepSeek4Model, n: usize, fault: Fault) -> Option<String> {
    Heard::over(text, m, n, fault).other_tokens(text, <[f64]>::to_vec)
}

/// **One walk for all that the file `text` says behind the prompt of `n`**, for a prompt of some
/// hundred words: every value at its last word, and the words behind it with their logits. `always`
/// is in each step. Before that the last word is walked once for each of `plants`, a mistake in
/// every node of an operator, and the first value that is wrong has to be the one that it names.
pub fn check_after_prompt(
    text: &str,
    m: &DeepSeek4Model,
    n: usize,
    always: Fault,
    plants: &[(&str, Mistake, &str)],
) {
    let words = prompt(n);
    let mut walk = Walk::new(m, &by_leaf(m, &weights(m)));
    words[..n - 1]
        .iter()
        .for_each(|token| drop(walk.step(*token, always)));
    let run = run_of(m, n);
    let ends = |fault: Fault| {
        let mut walk = walk.clone();
        let last = walk.step(words[n - 1], fault);
        PublishedComparison { m, walk, last }
    };
    for (id, mistake, first) in plants {
        assert!(
            m.graph.ops.iter().any(|r| r.id == *id),
            "{id} is in the graph"
        );
        let fault = |at: usize, op: &RegisteredOp, ins: &[Input]| {
            let wrong = if op.id == *id { mistake(op, ins) } else { None };
            wrong.or_else(|| always(at, op, ins))
        };
        assert_eq!(
            first_wrong(&ends(&fault).named(), text, &run).0.as_deref(),
            Some(*first),
            "{id}"
        );
    }
    let right = Heard::after(text, ends(always), n, always);
    assert_eq!(right.other_operator(text), None);
    assert_eq!(right.other_tokens(text, <[f64]>::to_vec), None);
}

fn same_tokens(block: u64, n: usize) {
    let of = Tiny::of(block);
    let m = of.model();
    assert_eq!(
        Heard::over(of.published, &m, n, &|_, _, _| None)
            .other_tokens(of.published, <[f64]>::to_vec),
        None
    );
}

macro_rules! words {
    ($($name:ident: $block:expr, $n:expr;)*) => { $(#[test] fn $name() { same_tokens($block, $n); })* };
}

words! {
    tokens_after_3_by_blocks_of_8: 8, 3;
    tokens_after_7_by_blocks_of_8: 8, 7;
    tokens_after_8_by_blocks_of_8: 8, 8;
    tokens_after_9_by_blocks_of_8: 8, 9;
    tokens_after_16_by_blocks_of_8: 8, 16;
    tokens_after_17_by_blocks_of_8: 8, 17;
    tokens_after_41_by_blocks_of_8: 8, 41;
    tokens_after_127_by_blocks_of_128: 128, 127;
    tokens_after_128_by_blocks_of_128: 128, 128;
    tokens_after_129_by_blocks_of_128: 128, 129;
    tokens_after_260_by_blocks_of_128: 128, 260;
}

/// A walk that stands at the last token of a prompt, with what it has there, to hold against the
/// values of the authors' operators.
struct PublishedComparison<'a> {
    m: &'a DeepSeek4Model,
    walk: Walk<'a>,
    last: Vec<SharedNumbers>,
}

impl<'a> PublishedComparison<'a> {
    /// The walk over the prompt of `n` tokens, with `fault`.
    fn over(
        m: &'a DeepSeek4Model,
        leaves: &[SharedNumbers],
        n: usize,
        fault: Fault,
    ) -> PublishedComparison<'a> {
        let (mut walk, mut last) = (Walk::new(m, leaves), vec![]);
        for token in prompt(n) {
            last = walk.step(token, fault);
        }
        PublishedComparison { m, walk, last }
    }

    fn at(&self, n: NodeIxWire) -> WideNumbers {
        self.last[n.0 as usize].to_vec()
    }

    /// A kept row whole: that of the last token, or the entry of the last block that is closed.
    fn join_kept_row(&mut self, parts: KeptParts, block: usize) -> WideNumbers {
        let at = self.walk.at / block * block - 1;
        let [codes, scales, turned] = parts.map(|n| self.walk.kept_at(n.0, at).clone());
        joined(&codes, &scales, &turned, codes.len() / scales.len())
    }

    /// The entry of the index that the word of place `at` left.
    fn index_entry(&mut self, index: &IndexNodes, at: usize) -> WideNumbers {
        let [codes, scales] = index.entry.map(|n| self.walk.kept_at(n.0, at).clone());
        joined(&codes, &scales, &[], codes.len() / scales.len())
    }

    /// The names of the authors' values and the walk's own numbers for each.
    fn named(&mut self) -> Vec<(String, WideNumbers)> {
        let (m, tokens) = (self.m, self.walk.at);
        let mut out = vec![];
        for (l, layer) in m.layers.iter().enumerate() {
            let mut name = |what: &str, row: WideNumbers| out.push((format!("{l}.{what}"), row));
            let a = &layer.attention;
            name("attn_mix", self.at(layer.mix_attention.row));
            name("attn_mix_post", self.at(layer.mix_attention.parts[1]));
            name("attn_mix_comb", self.at(layer.mix_attention.parts[2]));
            name("attn_norm", self.at(layer.mix_attention.norm));
            name("q_low", self.at(a.low_query));
            name("q_turned", self.at(a.query));
            let row = self.join_kept_row(a.kept, 1);
            name("kv", row);
            let block = match m.graph.nodes[a.attention.0 as usize].inputs.get(5) {
                Some((_, Reach::Ends(block))) => *block as usize,
                _ => usize::MAX,
            };
            if let Some(index) = a.index.filter(|_| tokens >= block) {
                name("index_q", self.at(index.query));
                name("index_weights", self.at(index.weights));
                let entries: Vec<WideNumbers> = (1..=tokens / block)
                    .map(|j| self.index_entry(&index, block * j - 1))
                    .collect();
                let read: Vec<&[f64]> = entries.iter().map(|e| &e[..]).collect();
                name("index_entries", entries[entries.len() - 1].to_vec());
                name(
                    "index_score",
                    block_scores(&self.at(index.query), &self.at(index.weights), &read),
                );
                // The authors count the entries behind the rows of the prompt.
                let chosen = self
                    .at(index.choice)
                    .into_iter()
                    .filter(|j| *j >= 0.0)
                    .map(|j| j + tokens as f64);
                name("index_chosen", chosen.collect());
            }
            if let Some(entry) = a.entry.filter(|_| tokens >= block) {
                let entry = self.join_kept_row(entry.entry, block);
                name("entries", entry);
            }
            name("attended", self.at(a.attention));
            name("turned_back", self.at(a.unturned));
            name(
                "rounded_back",
                self.at(m.graph.nodes[a.grouped.0 as usize].inputs[0].0),
            );
            name("grouped", self.at(a.grouped));
            name("attn", self.at(a.out));
            name("attn_row", self.at(layer.mix_attention.out));
            name("ffn_mix", self.at(layer.mix_experts.row));
            name("ffn_mix_post", self.at(layer.mix_experts.parts[1]));
            name("ffn_mix_comb", self.at(layer.mix_experts.parts[2]));
            name("ffn_norm", self.at(layer.mix_experts.norm));
            let e = &layer.experts;
            let choice = &m.graph.nodes[e.ids.0 as usize];
            if m.graph.ops[choice.op].id == own::ROUTED_CHOICE {
                let bias = self.at(choice.inputs[1].0);
                name(
                    "gate_score",
                    root_softplus(&self.at(e.router))
                        .iter()
                        .zip(bias)
                        .map(|(s, b)| s + b)
                        .collect(),
                );
            }
            name("gate_weights", self.at(e.shares));
            name("experts", self.at(e.ids));
            // The product of the expert that every token takes is no node: it is worked out here
            // from the two inputs that the sum reads.
            let [row, down] = [7, 8].map(|i| self.at(m.graph.nodes[e.out.0 as usize].inputs[i].0));
            name("shared", linear(&down, &row));
            name("ffn", self.at(e.out));
            name("ffn_row", self.at(layer.mix_experts.out));
        }
        let head = m.graph.nodes[m.norm_out.0 as usize].inputs[0].0;
        out.push(("head_mix".into(), self.at(head)));
        out.push(("head_norm".into(), self.at(m.norm_out)));
        out
    }
}

/// `numbers` in rising order.
fn rising(mut numbers: WideNumbers) -> WideNumbers {
    numbers.sort_by(f64::total_cmp);
    numbers
}

/// The first value that is not the authors', by its name; how many were held against theirs; and
/// the largest difference among those.
fn first_wrong(
    all: &[(String, WideNumbers)],
    text: &str,
    run: &str,
) -> (Option<String>, usize, f64) {
    let mut most = 0.0f64;
    let mut published = reader(text);
    let mut held = 0;
    for (name, row) in all {
        let Some(want) = published.get(&format!("operators.{run}.{name}")) else {
            // The authors round nothing there, and their files have no such value.
            assert!(name.ends_with(".rounded_back"), "no {name}");
            continue;
        };
        let want = numbers(want);
        let picked: WideNumbers = match row.len() {
            0..=64 => row.clone(),
            n => (0..64).map(|i| row[i * n / 64]).collect(),
        };
        // Which entries an index chose is a set: the authors give it by the scores, the operator by
        // the places.
        let (picked, want) = if name.ends_with(".index_chosen") {
            assert!(
                row.len() <= 64,
                "{name}: some of a set are not the same some of another order"
            );
            (rising(picked), rising(want))
        } else {
            (picked, want)
        };
        let off = max_abs_difference(&picked, &want);
        if off > FAR {
            return (Some(name.clone()), held, most);
        }
        most = most.max(off);
        held += 1;
    }
    (None, held, most)
}

/// How many values of the file `published` the comparison holds: all but `q` of each layer, the
/// query of each head before its norm, which the graph has under no name of its own.
fn compared(published: &str, m: &DeepSeek4Model, run: &str) -> usize {
    let mut p = reader(published);
    let mut has = |l: usize, what: &str| p.get(&format!("operators.{run}.{l}.{what}")).is_some();
    let unnamed = (0..m.layers.len()).filter(|l| has(*l, "q")).count();
    let text = published
        .split_once(&format!("\"{run}\": {{\n"))
        .expect("the run")
        .1;
    text.split("\n  }").next().expect("its end").lines().count() - unnamed
}

fn same_operators(block: u64, n: usize) {
    let of = Tiny::of(block);
    let m = of.model();
    let mut end = PublishedComparison::over(&m, &by_leaf(&m, &weights(&m)), n, &|_, _, _| None);
    let (wrong, held, most) = first_wrong(&end.named(), of.published, &run_of(&m, n));
    assert_eq!(
        (wrong, held),
        (None, compared(of.published, &m, &run_of(&m, n))),
        "values held against the file, of those it has"
    );
    println!("{n} words: {held} values differ by at most {most:.1e}");
}

#[test]
fn operators_by_blocks_of_8() {
    same_operators(8, 17);
}

#[test]
fn operators_by_blocks_of_128() {
    same_operators(128, 129);
}

/// What an operator gives with a mistake in it; `None` where it is right.
pub type Mistake = fn(&RegisteredOp, &[Input]) -> Option<WideNumbers>;

/// The result of the same operator with other words or inputs.
pub fn result_with_words(op: &RegisteredOp, ins: &[Input], words: &[(usize, u64)]) -> WideNumbers {
    let mut op = op.clone();
    words.iter().for_each(|(i, w)| op.attributes[*i] = *w);
    result(&op, ins)
}

/// The first value that is wrong when each node of `id` makes `mistake`.
pub fn planted(id: &str, block: u64, n: usize, mistake: Mistake) -> Option<String> {
    let (m, text) = (Tiny::of(block).model(), Tiny::of(block).published);
    assert!(
        m.graph.ops.iter().any(|r| r.id == id),
        "{id} is in the graph"
    );
    let leaves = by_leaf(&m, &weights(&m));
    let fault = |_: usize, op: &RegisteredOp, ins: &[Input]| {
        if op.id == id {
            mistake(op, ins)
        } else {
            None
        }
    };
    first_wrong(
        &PublishedComparison::over(&m, &leaves, n, &fault).named(),
        text,
        &run_of(&m, n),
    )
    .0
}

fn reversed(x: &[f64]) -> WideNumbers {
    x.iter().rev().copied().collect()
}

/// Mistakes in the operators that this model brings, but for the experts.
#[test]
fn a_mistake_in_an_operator_is_named_by_the_first_value_it_reaches() {
    let table: [(&str, &str, Mistake, &str); 20] = [
        (
            own::HYPER_WEIGHTS,
            "balanced once",
            |r, i| Some(result_with_words(r, i, &[(2, 1)])),
            "0.attn_mix_comb",
        ),
        // In the first layer, whose copies are equal, 19 balancings already give it to 8 digits.
        (
            own::HYPER_WEIGHTS,
            "a balancing fewer",
            |r, i| Some(result_with_words(r, i, &[(2, r.attributes[2] - 1)])),
            "1.attn_mix_comb",
        ),
        // The copies are still equal before the first layer.
        (
            own::HYPER_IN,
            "the weights in another order",
            |r, i| {
                Some(hyper_in(
                    &i[0][0],
                    &reversed(&i[1][0]),
                    r.attributes[1] as usize,
                ))
            },
            "0.ffn_mix",
        ),
        // Equal copies take the same from a balanced matrix by its rows, so the first half of the
        // first layer does not show it.
        (
            own::HYPER_OUT,
            "rows of the matrix for columns",
            |r, i| {
                let k = r.attributes[0] as usize;
                let turned: WideNumbers = (0..k * k).map(|e| i[3][0][e % k * k + e / k]).collect();
                Some(hyper_out(&i[0][0], &i[1][0], &i[2][0], &turned))
            },
            "0.ffn_row",
        ),
        (
            own::HYPER_LAST,
            "without the epsilon",
            |r, i| {
                let eps = r.attributes[4] as f64 / r.attributes[5] as f64;
                Some(result(r, i).iter().map(|x| x - eps).collect())
            },
            "head_mix",
        ),
        (
            own::RMS_SCALE,
            "without the epsilon",
            |r, i| Some(rms_scale(&i[0][0], r.attributes[1] as usize, 0.0)),
            "0.q_turned",
        ),
        (
            own::QUANT_MX,
            "FP8 not rounded",
            |r, i| (r.attributes[2] == 8).then(|| i[0][0].to_vec()),
            "0.q_low",
        ),
        (
            own::MX_CODES,
            "not rounded",
            |r, i| {
                let group = r.attributes[1] as usize;
                let [_, scales] = mx_parts(&i[0][0], group, r.attributes[2], r.attributes[3]);
                Some(
                    i[0][0]
                        .iter()
                        .enumerate()
                        .map(|(e, x)| x / scales[e / group])
                        .collect(),
                )
            },
            "0.kv",
        ),
        (
            own::MX_SCALES,
            "a scale of twice the size",
            |r, i| Some(result(r, i).iter().map(|s| 2.0 * s).collect()),
            "0.kv",
        ),
        (
            own::LOOKUP_IN_BLOCK,
            "the first place at every word",
            |r, i| {
                Some(result_with_words(
                    r,
                    &[vec![vec![0.0].into()], i[1].to_vec()],
                    &[],
                ))
            },
            "1.entries",
        ),
        (
            own::LOOKUP_BACK,
            "the last word's position",
            |r, i| Some(result_with_words(r, i, &[(2, 0)])),
            "1.entries",
        ),
        (
            own::UNROTATE_PAIRS,
            "turned on, not back",
            |r, i| {
                Some(rotate_pairs(
                    &i[0][0],
                    r.attributes[1] as usize,
                    &i[1][0],
                    &i[2][0],
                    1.0,
                ))
            },
            "0.turned_back",
        ),
        (
            own::BLOCK_ENTRY,
            "without the block's first word",
            |r, i| {
                let (block, width) = (r.attributes[0] as usize, r.attributes[2] as usize);
                // The token is there, and counts for nothing.
                let mut gates = i[1].to_vec();
                if let Some(first) = gates.len().checked_sub(block) {
                    gates[first] = vec![-1e9; width].into();
                }
                Some(result(r, &[i[0].clone(), gates]))
            },
            "1.entries",
        ),
        (
            own::ATTEND_BLOCKS,
            "a window of a word less",
            |r, i| Some(result_with_words(r, i, &[(4, r.attributes[4] - 1)])),
            "0.attended",
        ),
        (
            own::ATTEND_BLOCKS,
            "the first closed block not seen",
            |r, i| {
                (r.attributes[5] > 0).then(|| {
                    let mut ins = i.to_vec();
                    ins[5..8]
                        .iter_mut()
                        .for_each(|part| *part = part.get(1..).unwrap_or_default().to_vec());
                    result(r, &ins)
                })
            },
            "1.attended",
        ),
        (
            own::ATTEND_BLOCKS,
            "without the sink",
            |r, i| {
                let mut ins = i.to_vec();
                ins[1][0] = vec![-1e9; r.attributes[0] as usize].into();
                Some(result(r, &ins))
            },
            "0.attended",
        ),
        (
            own::GROUPED_MATMUL,
            "one matrix for all parts",
            |r, i| {
                let one = i[1][0].len() / r.attributes[0] as usize;
                Some(grouped_matmul(
                    &i[0][0],
                    &i[1][0][..one].repeat(r.attributes[0] as usize),
                    r.attributes[0] as usize,
                ))
            },
            "0.grouped",
        ),
        (
            own::ROUTED_WEIGHTS,
            "without the root",
            |r, i| {
                let squares: WideNumbers = root_softplus(&i[0][0]).iter().map(|s| s * s).collect();
                let taken: WideNumbers = i[1][0].iter().map(|e| squares[*e as usize]).collect();
                let (sum, factor) = (
                    taken.iter().sum::<f64>(),
                    r.attributes[2] as f64 / r.attributes[3] as f64,
                );
                Some(taken.iter().map(|s| factor * s / sum).collect())
            },
            "0.gate_weights",
        ),
        (
            own::ROUTED_WEIGHTS,
            "not over their sum",
            |r, i| {
                let (scores, factor) = (
                    root_softplus(&i[0][0]),
                    r.attributes[2] as f64 / r.attributes[3] as f64,
                );
                Some(
                    i[1][0]
                        .iter()
                        .map(|e| factor * scores[*e as usize])
                        .collect(),
                )
            },
            "0.gate_weights",
        ),
        (
            own::CUT_GATED_SILU,
            "the up not cut",
            |r, i| {
                let limit = r.attributes[1] as f64 / r.attributes[2] as f64;
                Some(
                    i[0][0]
                        .iter()
                        .zip(i[1][0].iter())
                        .map(|(g, u)| silu(g.min(limit)) * u)
                        .collect(),
                )
            },
            "0.shared",
        ),
    ];
    let named = table.map(|(id, what, mistake, first)| {
        (format!("{id}: {what}"), planted(id, 8, 17, mistake), first)
    });
    let wrong: Vec<_> = named
        .iter()
        .filter(|(_, seen, first)| seen.as_deref() != Some(*first))
        .collect();
    assert!(
        wrong.is_empty(),
        "mistake, the first wrong value, the one that it should be: {wrong:#?}"
    );
}

/// What the chosen experts give, without the one that every token takes.
fn chosen_alone(op: &RegisteredOp, ins: &[Input]) -> WideNumbers {
    let mut ins = ins.to_vec();
    ins[8][0] = vec![0.0; ins[8][0].len()].into();
    result(op, &ins)
}

/// The experts, whose sum alone the authors' code shows: the share of the first chosen expert for
/// all of them, the high half of a byte read first, and the expert that every token takes left out.
#[test]
fn a_mistake_in_the_experts_is_named() {
    let one_share: Mistake = |r, i| {
        let mut ins = i.to_vec();
        ins[2][0] = vec![i[2][0][0]; i[2][0].len()].into();
        Some(result(r, &ins))
    };
    assert_eq!(
        planted(own::EXPERTS_AND_PRODUCT, 8, 17, one_share).as_deref(),
        Some("0.ffn")
    );
    let halves: Mistake = |r, i| {
        let mut ins = i.to_vec();
        for w in [3, 5] {
            ins[w][0] = i[w][0]
                .iter()
                .map(|b| (*b as u64 / 16 + *b as u64 % 16 * 16) as f64)
                .collect::<WideNumbers>()
                .into();
        }
        Some(result(r, &ins))
    };
    assert_eq!(
        planted(own::EXPERTS_AND_PRODUCT, 8, 17, halves).as_deref(),
        Some("0.ffn")
    );
    assert_eq!(
        planted(own::EXPERTS_AND_PRODUCT, 8, 17, |r, i| Some(chosen_alone(
            r, i
        )))
        .as_deref(),
        Some("0.ffn")
    );
}

/// The formula of the weights gives no number twice where a mistake could hide: no two tensors of
/// one size are equal.
#[test]
fn no_two_weights_are_equal() {
    let m = Tiny::of(8).model();
    let all = weights(&m);
    let sizes: BTreeMap<String, LeafForm> = tensors(&m.config)
        .into_iter()
        .flat_map(|l| {
            let stored = l.stored;
            l.tensors.into_iter().map(move |t| (t.name, stored))
        })
        .collect();
    let mut seen: BTreeMap<Vec<u64>, &String> = BTreeMap::new();
    for (name, row) in &all {
        // A few scales of three values each can be equal by chance; the names after them are held
        // by the products.
        if row.len() < 32 || sizes[name] == LeafForm::Scales {
            continue;
        }
        let bits = row.iter().map(|x| x.to_bits()).collect();
        assert_eq!(seen.insert(bits, name), None, "{name}");
    }
}
