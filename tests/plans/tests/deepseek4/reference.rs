//! The graph walked on a tiny model with a different weight in every role: which rows count and
//! which do not, and that every weight has its own place.
use crate::walk::{Fault, Walk};
use coral_operator_values::math::WideNumbers;
use coral_model_deepseek4::graph::{own, tensors, DeepSeek4Model};
use coral_test_plans::deepseek4::{by_leaf, SharedNumbers, weights, token, Tiny};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::ids::NodeIxWire;
use std::collections::BTreeMap;
use std::rc::Rc;

const NO_FAULT: Fault = &|_, _, _| None;

fn apart(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// What the walk gives at the logits for tokens `from..to` of the prompt of `n`.
fn logits(m: &DeepSeek4Model, walk: &mut Walk, n: usize, to: usize) -> Vec<WideNumbers> {
    let out = m.step.logits.0 as usize;
    (walk.at..to)
        .map(|i| walk.step(token(n, i), NO_FAULT)[out].to_vec())
        .collect()
}

/// The entries of each layer that has them, with the tokens of a block.
fn entries(m: &DeepSeek4Model) -> Vec<(NodeIxWire, usize)> {
    let g = &m.graph;
    let blocks = |n: &coral_plan_schema::graph::Node| match &g.ops[n.op].id[..] {
        own::ATTEND_BLOCKS => n.inputs[5..]
            .iter()
            .map(|(source, reach)| match reach {
                Reach::Ends(block) => (*source, *block as usize),
                other => panic!("the entries are read by {other:?}"),
            })
            .collect(),
        _ => vec![],
    };
    g.nodes.iter().flat_map(blocks).collect()
}

/// **An entry of a step that closes no block is read by nothing, and one that closes a block is.**
/// The tokens so far end within a block.
#[test]
fn only_the_entries_of_closed_blocks_count() {
    let m = Tiny::of(8).model();
    let w = by_leaf(&m, &weights(&m));
    let (before, all) = (22, 30);
    let right = logits(&m, &mut Walk::new(&m, &w), all, all).split_off(before);
    let all_entries = entries(&m);
    assert_eq!(
        all_entries
            .iter()
            .map(|(_, block)| *block)
            .collect::<Vec<_>>(),
        [8; 6]
    );

    // Every entry of an open block, of all layers at once.
    let mut walk = Walk::new(&m, &w);
    logits(&m, &mut walk, all, before);
    for (node, block) in &all_entries {
        for at in (0..before).filter(|at| (at + 1) % block != 0) {
            let kept = walk.kept_at(node.0, at);
            *kept = Rc::new(vec![1e6; kept.len()]);
        }
    }
    assert_eq!(
        logits(&m, &mut walk, all, all),
        right,
        "an entry of an open block was read"
    );

    // The entries of closed blocks, a node at a time.
    for (node, block) in &all_entries {
        let mut walk = Walk::new(&m, &w);
        logits(&m, &mut walk, all, before);
        for at in (0..before).filter(|at| (at + 1) % block == 0) {
            let kept = walk.kept_at(node.0, at);
            *kept = Rc::new(kept.iter().map(|x| -x).collect());
        }
        let other = logits(&m, &mut walk, all, all);
        let moved = other
            .iter()
            .zip(&right)
            .map(|(a, b)| apart(a, b))
            .fold(0.0, f64::max);
        assert!(
            moved > 1e-6,
            "node {}: no word reads its closed blocks",
            node.0
        );
    }
}

/// The rows behind the window, and the raw rows after the block that is open, are read by nothing.
#[test]
fn rows_behind_a_window_do_not_count() {
    let m = Tiny::of(8).model();
    let w = by_leaf(&m, &weights(&m));
    let (before, all) = (22, 30);
    let right = logits(&m, &mut Walk::new(&m, &w), all, all).split_off(before);
    let entry: Vec<NodeIxWire> = entries(&m).iter().map(|(n, _)| *n).collect();
    for (after, counts) in [(12 - 1, false), (12 - 2, true)] {
        let mut walk = Walk::new(&m, &w);
        logits(&m, &mut walk, all, before);
        for node in m
            .graph
            .nodes_read_over_steps()
            .iter()
            .filter(|n| !entry.contains(n))
        {
            for at in 0..before - after {
                let kept = walk.kept_at(node.0, at);
                *kept = Rc::new(vec![1e6; kept.len()]);
            }
        }
        // The next token reads the last 11 rows and its own, and the block of 8 that is open has 6
        // tokens.
        assert_eq!(
            logits(&m, &mut walk, all, all) != right,
            counts,
            "{after} rows left"
        );
    }
}

/// The leaves in groups of one shape, by their names.
fn alike(m: &DeepSeek4Model) -> BTreeMap<u64, Vec<(usize, String)>> {
    let mut out: BTreeMap<u64, Vec<(usize, String)>> = BTreeMap::new();
    for (i, leaf) in tensors(&m.config).iter().enumerate() {
        out.entry(leaf.numbers())
            .or_default()
            .push((i, leaf.tensors[0].name.clone()));
    }
    out
}

/// With two weights of one size exchanged the logits are others: each weight with the next one of
/// its size, those of part `part` of `parts`.
fn exchanged(part: usize, parts: usize) {
    let m = Tiny::of(8).model();
    let w = by_leaf(&m, &weights(&m));
    let tokens = 18;
    let right = logits(&m, &mut Walk::new(&m, &w), tokens, tokens);
    let pairs: Vec<_> = alike(&m)
        .into_values()
        .flat_map(|of| of.windows(2).map(<[_]>::to_vec).collect::<Vec<_>>())
        .collect();
    assert!(pairs.len() > 50, "{} pairs", pairs.len());
    for pair in pairs.iter().skip(part).step_by(parts) {
        let [(a, first), (b, second)] = &pair[..] else {
            panic!("a pair")
        };
        let mut other: Vec<SharedNumbers> = w.clone();
        other.swap(*a, *b);
        let mut walk = Walk::new(&m, &other);
        let out = m.step.logits.0 as usize;
        // The first token that shows it is enough.
        let seen = (0..tokens)
            .any(|i| apart(&walk.step(token(tokens, i), NO_FAULT)[out], &right[i]) > 1e-9);
        assert!(seen, "{first} and {second} exchanged, and no logit moved");
    }
}

/// **A product reads its own matrix of the two that are one weight**: with the second of them
/// first, the logits are others.
#[test]
fn two_matrices_of_one_weight_exchanged() {
    let m = Tiny::of(8).model();
    let named = weights(&m);
    let w = by_leaf(&m, &named);
    // The token behind the first block reads the entry of it.
    let tokens = 9;
    let right = logits(&m, &mut Walk::new(&m, &w), tokens, tokens);
    let leaves = tensors(&m.config);
    let two: Vec<_> = leaves
        .iter()
        .enumerate()
        .filter(|(_, leaf)| leaf.tensors.len() == 2)
        .collect();
    assert_eq!(two.len(), 2 * m.layers.len() + entries(&m).len() / 3);
    for (i, leaf) in two {
        let [first, second] = [0, 1].map(|t| &leaf.tensors[t].name);
        let mut other = w.clone();
        other[i] = Rc::new([&named[second][..], &named[first][..]].concat());
        let wrong = logits(&m, &mut Walk::new(&m, &other), tokens, tokens);
        let moved = wrong
            .iter()
            .zip(&right)
            .map(|(a, b)| apart(a, b))
            .fold(0.0, f64::max);
        assert!(moved > 1e-6, "{second} before {first}, and no logit moved");
    }
}

#[test]
fn weights_exchanged_part_0() {
    exchanged(0, 2);
}

#[test]
fn weights_exchanged_part_1() {
    exchanged(1, 2);
}
