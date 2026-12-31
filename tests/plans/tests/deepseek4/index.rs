//! **The model with both choices**, as published but for its sizes: of its seven layers each sees
//! the window alone, or chooses the best 512 among the entries of 4 tokens, or sees all entries of
//! 128; experts that a table names in the first three layers and a router chooses behind them. The
//! index of the published size has all its entries to take behind 2,048 tokens, and leaves some out
//! behind more. The tests of that have an index of 64 ([`SMALLER`]), so both happen at 256 tokens:
//! a walk over 2,100 is slow. No test of a small model fills an index of 512: the plans' tests and
//! a server with the real weights ask that.
//!
//! **The graph's index is vLLM's.** As long as the index leaves nothing out, and with the graph's
//! two other places as the authors have them ([`as_the_authors`]) the tokens are the published ones
//! (`tiny_deepseek4_full_authors.json`). Behind them they are held to `tiny_deepseek4_card.py`: its
//! file with the experts' second rounding as the authors have it has all else as on a card, the
//! logits in 16 bits too, and the walk puts these two in.
use crate::card::{as_the_authors, logits_in_16_bits, the_experts_as_the_authors};
use crate::published::{check_after_prompt, other_tokens, result_with_words, Mistake};
use crate::walk::Input;
use coral_model_deepseek4::graph::{own, DeepSeek4Model};
use coral_operator_values::math::{routed_choice, WideNumbers};
use coral_plan_schema::graph::RegisteredOp;
use coral_test_plans::deepseek4::Tiny;

const CARD_BUT_EXPERTS: &str = include_str!(
    "../../../hardware/bench/reference/tiny_deepseek4_full_card-but-experts-exact-scale.json"
);

/// The entries that the index takes in the file's prompts of more than 12 tokens.
const SMALLER: u64 = 64;

/// The model with that index.
fn smaller() -> DeepSeek4Model {
    Tiny {
        chosen: SMALLER,
        ..Tiny::of(4)
    }
    .model()
}

/// Where that file is another than the graph.
fn card(m: &DeepSeek4Model) -> impl Fn(usize, &RegisteredOp, &[Input]) -> Option<WideNumbers> + '_ {
    move |n, row, ins| {
        the_experts_as_the_authors(row, ins).or_else(|| logits_in_16_bits(m, n, row, ins))
    }
}

/// Fewer tokens than a block of the odd layers has: every closed block of 4 is taken.
#[test]
fn the_authors_words_and_a_card_s_after_12_words() {
    let of = Tiny::of(4);
    let m = of.model();
    assert_eq!(other_tokens(of.published, &m, 12, &as_the_authors), None);
    assert_eq!(other_tokens(CARD_BUT_EXPERTS, &m, 12, &card(&m)), None);
}

/// **Without an index, for a longest text of 2,048 tokens**: attention reads every entry, which are
/// those that the index would take, and the answers are the published ones.
#[test]
fn a_model_for_2048_words_needs_no_index() {
    let of = Tiny {
        longest: Some(2048),
        ..Tiny::of(4)
    };
    let m = of.model();
    assert!(m.layers.iter().all(|l| l.attention.index.is_none()));
    assert_eq!(other_tokens(of.published, &m, 12, &as_the_authors), None);
    assert_eq!(other_tokens(CARD_BUT_EXPERTS, &m, 12, &card(&m)), None);
}

/// Token 256 closes the 64th block, and the index has all its entries to take; token 260 the 65th,
/// and one is left out. The answers behind 255 tokens go over both places.
#[test]
fn words_after_255() {
    let m = smaller();
    assert_eq!(other_tokens(CARD_BUT_EXPERTS, &m, 255, &card(&m)), None);
}

/// The last choice of the index where no part's result has the best entry of all, so that the next
/// one comes in.
fn without_the_best(op: &RegisteredOp, ins: &[Input]) -> WideNumbers {
    let chosen = op.attributes[1] as usize;
    let told = ins
        .iter()
        .flat_map(|part| part.iter())
        .flat_map(|one| one[..chosen].iter().zip(&one[chosen..]));
    let best = told
        .filter(|(j, _)| **j >= 0.0)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(-1.0, |(j, _)| *j);
    let without_best = |part: &Input| -> Input {
        let of = |one: &[f64]| -> WideNumbers {
            one.iter()
                .enumerate()
                .map(|(at, x)| if at < chosen && *x == best { -1.0 } else { *x })
                .collect()
        };
        part.iter().map(|one| of(one).into()).collect()
    };
    result_with_words(op, &ins.iter().map(without_best).collect::<Vec<_>>(), &[])
}

/// Behind 308 tokens the index leaves 13 entries out. The mistakes: a query that is not rounded,
/// the best entry left out and the 65th taken, and the router's choice by the scores alone, without
/// the bias.
#[test]
fn all_after_308() {
    let m = smaller();
    // The query of the index has 12 heads of 64 numbers.
    let plants: [(&str, Mistake, &str); 3] = [
        (
            own::QUANT_MX,
            |r, i| (r.attributes[..] == [12 * 64, 64, 8, 22]).then(|| i[0][0].to_vec()),
            "2.index_q",
        ),
        (
            own::CHOICE_OF_PARTS,
            |r, i| Some(without_the_best(r, i)),
            "2.index_chosen",
        ),
        (
            own::ROUTED_CHOICE,
            |r, i| {
                Some(routed_choice(
                    &i[0][0],
                    &vec![0.0; i[0][0].len()],
                    r.attributes[1] as usize,
                ))
            },
            "3.gate_weights",
        ),
    ];
    check_after_prompt(CARD_BUT_EXPERTS, &m, 308, &card(&m), &plants);
}
