//! **The reads of the last steps give the numbers of the reads of all**: the same tiny model walked
//! in both forms, word by word, behind the window and behind several blocks. So a server may give
//! the pages behind the window back.
use crate::walk::Walk;
use coral_model_deepseek4::config::{DeepSeek4Config, WindowReads};
use coral_model_deepseek4::graph::DeepSeek4Model;
use coral_plan_schema::graph::Reach;
use coral_test_plans::deepseek4::{by_leaf, token, weights, Tiny};

/// The model `of` with reads of the last steps, each `less` steps shorter than the operators take.
fn last_steps(of: &Tiny, less: u64) -> DeepSeek4Model {
    let config = DeepSeek4Config {
        reads: WindowReads::LastSteps,
        ..of.model().config
    };
    let mut m = DeepSeek4Model::new(config).expect("graph");
    for (_, reach) in m.graph.nodes.iter_mut().flat_map(|n| &mut n.inputs) {
        if let Reach::Last(n) = reach {
            *n -= less;
        }
    }
    m
}

/// The first word whose logits differ between the walk of the model as it is and that of `other`,
/// among `words` words of the tiny model with blocks of `block`.
fn first_other(block: u64, words: usize, less: u64) -> Option<usize> {
    let of = Tiny::of(block);
    let (all, last) = (of.model(), last_steps(&of, less));
    let numbers = by_leaf(&all, &weights(&all));
    let (mut a, mut b) = (Walk::new(&all, &numbers), Walk::new(&last, &numbers));
    let logits = all.step.logits.0 as usize;
    (0..words).find(|i| {
        let token = token(words, *i);
        let [x, y] = [&mut a, &mut b].map(|walk| walk.step(token, &|_, _, _| None)[logits].clone());
        x != y
    })
}

/// Blocks of 4 words with an index, of 8 with a window of 12, and of 128 with one of 128: each past
/// its window and several blocks. The logits are the same to the last bit, as the operators get the
/// same rows.
#[test]
fn the_last_steps_are_all_that_a_word_reads() {
    for (block, words) in [(4, 60), (8, 60), (128, 300)] {
        assert_eq!(first_other(block, words, 0), None, "blocks of {block}");
    }
}

/// Planted: each read ends one step too early. The first word behind the shortest of them has other
/// logits.
#[test]
fn a_read_that_is_a_step_short_is_seen() {
    for (block, words) in [(4, 60), (8, 60), (128, 300)] {
        let at = first_other(block, words, 1);
        println!("blocks of {block}, reads a step short: the first other word is {at:?}");
        assert!(at.is_some(), "blocks of {block}");
    }
}
