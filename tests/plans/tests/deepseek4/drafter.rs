//! The drafter's graphs against the authors' own code: what
//! `tests/hardware/bench/reference/tiny_deepseek4_drafter.py` takes from the published files with
//! their drafter on, run unchanged with 64-bit numbers. The graphs have vLLM's formula in some
//! places, as the model's has, and here each of them is put back as the authors have it
//! ([`crate::card::as_the_authors`]). The model walks word by word, the drafter keeps its rows of
//! each, and behind each told word a block is guessed: the five rows of a block go through the
//! graph side by side, node by node, since each reads what the others keep. With a mistake planted
//! in what a block reads, the numbers are others.
use crate::card::as_the_authors;
use crate::published::{max_abs_difference, numbers, prompt, reader};
use crate::walk::{result, Input, Walk};
use coral_model_deepseek4::config::DeepSeek4Config;
use coral_model_deepseek4::graph::drafter::{
    DraftBlock, DraftChain, DrafterConfig, Keep, Start, LAYERS, ROW,
};
use coral_model_deepseek4::graph::{own, DeepSeek4Model, NamedLeaf};
use coral_operator_values::math::WideNumbers;
use coral_plan_schema::config::ConfigValue;
use coral_plan_schema::graph::{ModelGraph, RegisteredOp};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, slot};
use coral_test_plans::deepseek4::{by_leaf, joined, weights, weights_of, SharedNumbers};
use std::collections::BTreeMap;
use std::rc::Rc;

const BLOCKS_8: &str =
    include_str!("../../../hardware/bench/reference/tiny_deepseek4_drafter_blocks_8.json");
const BLOCKS_128: &str =
    include_str!("../../../hardware/bench/reference/tiny_deepseek4_drafter_blocks_128.json");

/// How far a number may lie from the authors'. Both sides compute in 64 bits, in another order.
const FAR: f64 = 1e-9;

/// A mistake in what a block reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Wrong {
    Nothing,
    /// A row does not see the rows of the block behind it.
    OnlyBefore,
    /// The window has one row less: its width counts the row itself, as the model's does.
    WindowWithItself,
    /// The block stands one place too early, over the last kept row's.
    OnePlaceEarly,
}

/// The rows that the layers of the drafter keep, each in its three parts, a row a word of the
/// model.
type Past = [Vec<[SharedNumbers; 3]>; LAYERS];

/// The input leaves of one row, by slot.
type Inputs = BTreeMap<u64, WideNumbers>;

fn mean(op: &RegisteredOp, ins: &[Input]) -> Option<WideNumbers> {
    (op.id == own::MEAN_ROWS).then(|| {
        let (rows, width) = (op.attributes[1] as usize, op.attributes[2] as usize);
        (0..width)
            .map(|i| ins[0][0].iter().skip(i).step_by(width).sum::<f64>() / rows as f64)
            .collect()
    })
}

/// Every node of `g` for each of `rows`, which go through it side by side.
fn run(
    g: &ModelGraph,
    weights: &BTreeMap<u64, SharedNumbers>,
    rows: &[Inputs],
    past: &Past,
    wrong: Wrong,
) -> Vec<Vec<SharedNumbers>> {
    let mut all: Vec<Vec<SharedNumbers>> = vec![vec![]; rows.len()];
    let mut layer = 0;
    for (n, node) in g.nodes.iter().enumerate() {
        let op = &g.ops[node.op];
        let value = |r: usize| -> SharedNumbers {
            let one = |source: NodeIxWire| all[r][source.0 as usize].clone();
            match &op.id[..] {
                ops::WEIGHT => weights[&(n as u64)].clone(),
                // The settings of the pick are 0, which takes the best.
                ops::INPUT => Rc::new(rows[r].get(&op.attributes[0]).cloned().unwrap_or(vec![
                        0.0;
                        node.len
                            as usize
                    ])),
                own::ATTEND_BLOCK => {
                    let [heads, head, turned, group, window, each, format] = op.attributes[..]
                    else {
                        panic!("the words of the operator: {:?}", op.attributes)
                    };
                    assert_eq!(
                        each as usize,
                        rows.len(),
                        "a block has as many rows as the operator says"
                    );
                    let window = window as usize - usize::from(wrong == Wrong::WindowWithItself);
                    let before = &past[layer][past[layer].len().saturating_sub(window)..];
                    let seen = if wrong == Wrong::OnlyBefore {
                        r + 1
                    } else {
                        rows.len()
                    };
                    let part = |p: usize| -> Input {
                        let own = node.inputs[2 + p].0 .0 as usize;
                        before
                            .iter()
                            .map(|k| k[p].clone())
                            .chain((0..seen).map(|r| all[r][own].clone()))
                            .collect()
                    };
                    let ins = [
                        vec![one(node.inputs[0].0)],
                        vec![one(node.inputs[1].0)],
                        part(0),
                        part(1),
                        part(2),
                    ];
                    // Attention over all the rows that it is given, by the operator of the model's
                    // layers.
                    let words = vec![
                        heads,
                        head,
                        turned,
                        group,
                        ins[2].len() as u64,
                        0,
                        0,
                        format,
                    ];
                    Rc::new(result(
                        &RegisteredOp {
                            id: own::ATTEND_BLOCKS.into(),
                            attributes: words,
                            kind: op.kind,
                        },
                        &ins,
                    ))
                }
                _ => {
                    let ins: Vec<Input> = node.inputs.iter().map(|(s, _)| vec![one(*s)]).collect();
                    Rc::new(as_the_authors(n, op, &ins).unwrap_or_else(|| result(op, &ins)))
                }
            }
        };
        let made: Vec<_> = (0..rows.len()).map(value).collect();
        for (row, value) in all.iter_mut().zip(made) {
            assert_eq!(value.len() as u64, node.len, "node {n}");
            row.push(value);
        }
        layer += usize::from(op.id == own::ATTEND_BLOCK);
    }
    all
}

/// A graph's weight leaves with their numbers.
fn filled(
    c: &DeepSeek4Config,
    nodes: &[NodeIxWire],
    leaves: Vec<NamedLeaf>,
) -> BTreeMap<u64, SharedNumbers> {
    let w = weights_of(c, leaves.clone());
    nodes.iter().map(|n| n.0).zip(joined(leaves, &w)).collect()
}

/// The numbers of `row` that the file keeps.
fn few(row: &[f64]) -> WideNumbers {
    if row.len() <= 64 {
        return row.to_vec();
    }
    (0..64).map(|i| row[i * row.len() / 64]).collect()
}

fn list(v: &ConfigValue) -> &[ConfigValue] {
    let ConfigValue::List(all) = v else {
        panic!("no list: {v:?}")
    };
    all
}

fn field<'a>(v: &'a ConfigValue, key: &str) -> &'a ConfigValue {
    let ConfigValue::Map(m) = v else {
        panic!("no map: {v:?}")
    };
    &m[key]
}

fn integer(v: &ConfigValue) -> u64 {
    let ConfigValue::Int(n) = v else {
        panic!("no whole number: {v:?}")
    };
    *n as u64
}

/// The configuration of the file `text`: the model's and the drafter's.
fn read(text: &str) -> (DeepSeek4Config, DrafterConfig) {
    let (_, rest) = text.split_once("\"config\": ").expect("a config");
    let config = rest
        .split_once(",\n \"cases\"")
        .expect("the cases after it")
        .0;
    let c = DeepSeek4Config::read(&mut reader(config)).expect("the model's settings");
    let d = DrafterConfig::read(&mut reader(config), &c).expect("the drafter's settings");
    (c, d)
}

/// The first of the file's cases that the graphs do not give, with a mistake `wrong` in the blocks,
/// and how far the numbers of all cases lie from it at most.
fn against(text: &str, wrong: Wrong) -> (Option<String>, f64) {
    let (c, d) = read(text);
    let mut m = DeepSeek4Model::new(c.clone()).expect("the model");
    let mut w = by_leaf(&m, &weights(&m));
    let start = Start::append_start(&mut m, &d).expect("the start");
    let leaves = Start::tensors(&c, &d);
    w.extend(joined(leaves.clone(), &weights_of(&c, leaves)));
    m.weights.extend(&start.weights);
    let (keep, block, chain) = (
        Keep::new(&c).expect("part 2"),
        DraftBlock::new(&c, &d).expect("part 3"),
        DraftChain::new(&c, &d).expect("part 4"),
    );
    let keep_w = filled(&c, &keep.weights, Keep::tensors(&c));
    let block_w = filled(&c, &block.weights, DraftBlock::tensors(&c));
    let chain_w = filled(&c, &chain.weights, DraftChain::tensors(&c, &d));
    let none = Past::default();

    let mut published = reader(text);
    let cases = published.get("cases").expect("cases").clone();
    let (mut first, mut most) = (None, 0f64);
    for case in list(&cases) {
        let n = integer(field(case, "prompt")) as usize;
        let mut walk = Walk::new(&m, &w);
        let mut past = Past::default();
        let mut step = |token: u64, past: &mut Past| {
            let at = walk.at as f64;
            let now = walk.step(token, &|n, row, ins| {
                mean(row, ins).or_else(|| as_the_authors(n, row, ins))
            });
            let row = now[start.row.0 as usize].to_vec();
            let of = [(slot::POSITION, vec![at]), (ROW, row)]
                .into_iter()
                .collect();
            let kept = run(&keep.graph, &keep_w, &[of], &none, Wrong::Nothing).remove(0);
            for (rows, parts) in past.iter_mut().zip(keep.kept) {
                rows.push(parts.map(|part| kept[part.0 as usize].clone()));
            }
            (
                now[m.step.sample.0 as usize][0] as u64,
                now[start.joined.0 as usize].clone(),
            )
        };
        let (mut told, _) = prompt(n)
            .into_iter()
            .map(|token| step(token, &mut past))
            .last()
            .expect("a prompt");
        for (i, want) in list(field(case, "steps")).iter().enumerate() {
            let (word, from) = step(told, &mut past);
            told = word;
            let place = n + i + 1 - usize::from(wrong == Wrong::OnePlaceEarly);
            let rows: Vec<Inputs> = (0..d.each)
                .map(|r| {
                    let token = if r == 0 { word } else { d.filler };
                    [
                        (slot::TOKEN, vec![token as f64]),
                        (slot::POSITION, vec![(place as u64 + r) as f64]),
                    ]
                    .into()
                })
                .collect();
            let made = run(&block.graph, &block_w, &rows, &past, wrong);
            let (mut before, mut draft_tokens, mut apart) = (
                word,
                vec![],
                max_abs_difference(&few(&from), &numbers(field(want, "from"))),
            );
            for (row, logits) in made.iter().zip(list(field(want, "logits"))) {
                let of = [
                    (slot::TOKEN, vec![before as f64]),
                    (ROW, row[block.logits.0 as usize].to_vec()),
                ];
                let now = run(
                    &chain.graph,
                    &chain_w,
                    &[of.into_iter().collect()],
                    &none,
                    Wrong::Nothing,
                )
                .remove(0);
                before = now[chain.step.sample.0 as usize][0] as u64;
                draft_tokens.push(before);
                apart = apart.max(max_abs_difference(
                    &few(&now[chain.step.logits.0 as usize]),
                    &numbers(logits),
                ));
            }
            most = most.max(apart);
            let same = word == integer(field(want, "word"))
                && draft_tokens
                    == list(field(want, "guesses"))
                        .iter()
                        .map(integer)
                        .collect::<Vec<_>>();
            if (!same || apart > FAR) && first.is_none() {
                first = Some(format!(
                    "behind {n} words and {i}: {word}, {draft_tokens:?}, {apart:.1e} off"
                ));
            }
        }
    }
    (first, most)
}

/// **The guesses, their logits and the row that the drafter goes on from are the authors'**, behind
/// prompts shorter than the window, as long, and longer.
#[test]
fn the_guesses_are_the_authors() {
    let (first, most) = against(BLOCKS_8, Wrong::Nothing);
    println!("the farthest number of the short window: {most:.1e}");
    assert_eq!(first, None);
}

#[test]
fn the_guesses_are_the_authors_with_the_published_window() {
    let (first, most) = against(BLOCKS_128, Wrong::Nothing);
    println!("the farthest number of the published window: {most:.1e}");
    assert_eq!(first, None);
}

/// Each planted mistake moves a number by far more than the comparison takes.
#[test]
fn a_block_that_reads_other_rows_is_seen() {
    for wrong in [
        Wrong::OnlyBefore,
        Wrong::WindowWithItself,
        Wrong::OnePlaceEarly,
    ] {
        let (first, most) = against(BLOCKS_8, wrong);
        println!("{wrong:?}: {most:.1e}, {first:?}");
        assert!(
            first.is_some() && most > 1e-6,
            "{wrong:?} is not seen: {most:.1e}"
        );
    }
}

/// The nodes in front of the drafter's start are the model's, one by one, and none of them reads
/// what stands behind them.
#[test]
fn the_model_stays_the_model() {
    let (c, d) = read(BLOCKS_8);
    let mut m = DeepSeek4Model::new(c).expect("the model");
    let alone = m.graph.clone();
    Start::append_start(&mut m, &d).expect("the start");
    assert_eq!(m.graph.nodes[..alone.nodes.len()], alone.nodes);
    assert_eq!(m.graph.ops[..alone.ops.len()], alone.ops);
    assert_eq!(m.graph.emitting, alone.emitting);
}
