//! vLLM's pick of a draft token: the two launches of `greedy_argmax.py`, held against what its
//! Python hands them (lines 57 to 65), and what the contract says of the word.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use coral_kernel_h100::contracts::rows::sample::first_largest;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;

const PICKS: ParamIxWire = ParamIxWire(7);
const ROWS: ParamIxWire = ParamIxWire(9);
const VOCAB: i64 = 248_320;
/// `triton.cdiv(vocab, 4096)`.
const BLOCKS: i64 = 61;

fn built(nth: usize, picks: usize) -> (Vec<String>, ContractWire) {
    let variant = first_largest::variant(nth, PICKS, picks, ROWS).expect("a row");
    (
        variant
            .entries()
            .expect("its builds")
            .iter()
            .map(ToString::to_string)
            .collect(),
        variant.contract().expect("its contract"),
    )
}

fn numbers(all: &[AffineWire]) -> Vec<i64> {
    all.iter().map(|a| a.linear.constant).collect()
}

/// The buffers of a launch, in the order of its arguments. The two that Triton adds are null.
fn buffers(launch: &LaunchWire) -> Vec<u64> {
    launch
        .args
        .iter()
        .filter_map(|a| {
            if let ArgWire::Ptr { buffer, .. } = a {
                Some(buffer.0)
            } else {
                None
            }
        })
        .collect()
}

/// `_argmax_partial[(rows, splits)](logits, values, indices, ..)`, then
/// `_argmax_finish[(rows,)](values, indices, out, ..)`, over every captured row, at each count of
/// rows that the drafter has. What the first writes is what the second reads.
#[test]
fn each_launch_gets_what_vllm_gives_it() {
    for nth in [0, 1] {
        for picks in [1, 2, 4, 8, 16, 24, 32] {
            let (builds, c) = built(nth, picks);
            assert_eq!(
                builds,
                [
                    "greedy_argmax_partial_v034_v248320",
                    "greedy_argmax_finish_v034_s61"
                ]
            );
            let [first, second] = &c.events[..] else {
                panic!("{} launches", c.events.len())
            };
            let n = picks as i64;
            assert_eq!(
                numbers(&first.launches[0].grid),
                [n, BLOCKS, 1],
                "{picks} picks"
            );
            assert_eq!(
                numbers(&second.launches[0].grid),
                [n, 1, 1],
                "{picks} picks"
            );
            assert_eq!(
                (
                    numbers(&first.launches[0].block),
                    numbers(&second.launches[0].block)
                ),
                (vec![128, 1, 1], vec![32, 1, 1])
            );
            let ([logits, best, place], [again, there, out]) = (
                &buffers(&first.launches[0])[..],
                &buffers(&second.launches[0])[..],
            ) else {
                panic!("three buffers each")
            };
            assert_eq!((best, place), (again, there));
            assert!(
                [logits, best, place].iter().all(|b| *b != out)
                    && best != place
                    && logits != best
                    && logits != place
            );
            assert_eq!(first.preds.len(), 0);
            assert_eq!(second.preds, [0], "the second waits for the first");
        }
    }
}

/// **It computes the drafter's own operation, over the logits alone**: no setting and no place of a
/// request is an input, so it cannot stand for the sampler.
#[test]
fn it_is_the_drafters_own_operation() {
    let variant = first_largest::variant(0, PICKS, 8, ROWS).expect("a row");
    let ops: Vec<_> = variant
        .ops()
        .expect("its operations")
        .into_iter()
        .map(|(_, op, words, _)| (op, words))
        .collect();
    assert_eq!(ops, [("coral/first-largest", vec![Some(VOCAB as u64)])]);
    let (_, c) = built(0, 8);
    assert_eq!((c.inputs.len(), c.outputs.len(), c.body.len()), (1, 1, 1));
}

/// **The token lies in the vocabulary in every captured row, whatever the logits are**: the next
/// pass and the model read it. Two facts, one for each end, with no guard.
#[test]
fn the_word_lies_in_the_vocabulary_in_every_row() {
    for nth in [0, 1] {
        let (_, c) = built(nth, 8);
        let ends: Vec<_> = c.events[1]
            .int_post
            .iter()
            .filter_map(|f| match f {
                AssertWire::AllHold {
                    bounds,
                    guards,
                    conclusion,
                    ..
                } if guards.is_empty() => {
                    let bound: Vec<_> =
                        bounds.iter().map(|b| (b.constant, b.terms.len())).collect();
                    let by: Vec<_> = conclusion.words.iter().map(|(by, _)| *by).collect();
                    Some((bound, by, conclusion.linear.constant))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            ends,
            [
                (vec![(8, 0)], vec![1], 0),
                (vec![(8, 0)], vec![-1], VOCAB - 1)
            ]
        );
    }
}
