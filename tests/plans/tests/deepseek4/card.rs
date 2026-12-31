//! **The places where the graph has vLLM 0.34.0's formula and not the authors', one by one, against
//! references made by another hand** (`tests/hardware/bench/reference/tiny_deepseek4_card.py`): the
//! authors' code with these places replaced by the formulas of vLLM's kernels. The graph gives that
//! file's numbers ([`crate::published`]). Here a walk puts a place back as the authors have it:
//! with all of them back it gives what the authors' own files give, unchanged; with one of them the
//! file that has this one as the authors have it, and it is told from the graph's by that place's
//! name.
//!
//! These two models have no index; that place is held in [`crate::index`]. And no number of theirs
//! reaches a least scale, so neither the products' inputs, whose least scale is another than the
//! authors', nor the side of the second rounding on which an expert's share stands can be told
//! here: [`crate::math`] has numbers for both.
use crate::published::{result_with_words, Heard};
use crate::walk::{in_16_bits, result, Input};
use coral_model_deepseek4::graph::{own, DeepSeek4Model};
use coral_operator_values::math::WideNumbers;
use coral_operator_values::{by_the_authors, Rows};
use coral_plan_schema::graph::RegisteredOp;
use coral_test_plans::deepseek4::Tiny;

/// What a place gives as the authors have it, from the node's words and its inputs; `None` where a
/// node is not the place.
type AsTheAuthors = fn(&RegisteredOp, &[Input]) -> Option<WideNumbers>;

struct Place {
    /// All as on a card but this place, for blocks of 8 and of 128.
    files: [&'static str; 2],
    /// The first operator that shows it.
    shown: &'static str,
    back: AsTheAuthors,
}

macro_rules! file {
    ($model:literal, $form:literal) => {
        include_str!(concat!(
            "../../../hardware/bench/reference/tiny_deepseek4_",
            $model,
            "_",
            $form,
            ".json"
        ))
    };
}

/// The authors' own numbers.
const AUTHORS: [&str; 2] = [
    include_str!("../../../hardware/bench/reference/tiny_deepseek4_blocks_8.json"),
    include_str!("../../../hardware/bench/reference/tiny_deepseek4_blocks_128.json"),
];

/// All places as on a card, the logits in 16 bits too.
const CARD: [&str; 2] = [file!("blocks_8", "card"), file!("blocks_128", "card")];

const PLACES: [Place; 2] = [
    // Attention's result, turned back, goes into the grouped product as it is.
    Place {
        files: [
            file!("blocks_8", "card-but-groups-fp8"),
            file!("blocks_128", "card-but-groups-fp8"),
        ],
        shown: "0.rounded_back",
        back: |row, ins| {
            (row.id == own::QUANT_MX && row.attributes[3] == 42).then(|| ins[0][0].to_vec())
        },
    },
    Place {
        files: [
            file!("blocks_8", "card-but-experts-exact-scale"),
            file!("blocks_128", "card-but-experts-exact-scale"),
        ],
        shown: "0.ffn",
        back: the_experts_as_the_authors,
    },
];

/// An expert as the authors have it: its share multiplies before the second rounding, that rounding
/// is by a power of two, and no scale of either rounding is below `2^-22`.
pub fn the_experts_as_the_authors(op: &RegisteredOp, ins: &[Input]) -> Option<WideNumbers> {
    if op.id != own::EXPERTS_AND_PRODUCT {
        return None;
    }
    let ins: Vec<Rows> = ins
        .iter()
        .map(|rows| rows.iter().map(|r| &r[..]).collect())
        .collect();
    let mut words = op.attributes.clone();
    words[7] = 22;
    by_the_authors(&op.id, &words, &ins)
}

/// The least scale of a product's input as the authors have it, that of the experts' first products
/// too.
fn inputs_as_the_authors(op: &RegisteredOp, ins: &[Input]) -> Option<WideNumbers> {
    let least = [(own::QUANT_MX, 3), (own::EXPERTS_AND_PRODUCT, 7)]
        .into_iter()
        .find(|(id, _)| op.id == *id)?
        .1;
    (op.attributes[least] == 33).then(|| result_with_words(op, ins, &[(least, 22)]))
}

/// The logits as a server stores them. The graph names their format; the walk stores no number in
/// 16 bits by itself.
pub fn logits_in_16_bits(
    m: &DeepSeek4Model,
    n: usize,
    op: &RegisteredOp,
    ins: &[Input],
) -> Option<WideNumbers> {
    (m.step.logits.0 == n as u64).then(|| in_16_bits(&result(op, ins)))
}

/// All of these places as the authors have them.
pub fn as_the_authors(_: usize, op: &RegisteredOp, ins: &[Input]) -> Option<WideNumbers> {
    PLACES
        .iter()
        .find_map(|place| (place.back)(op, ins))
        .or_else(|| inputs_as_the_authors(op, ins))
}

/// The two models, by the words of a block, with the prompt whose operators the files have.
const MODELS: [(u64, usize); 2] = [(8, 17), (128, 129)];

/// With all places back the graph gives the authors' own files.
fn the_authors(which: usize, n: usize) {
    let (block, recorded) = MODELS[which];
    let m = Tiny::of(block).model();
    let heard = Heard::over(AUTHORS[which], &m, n, &as_the_authors);
    assert_eq!(
        heard.other_tokens(AUTHORS[which], <[f64]>::to_vec),
        None,
        "{n} words"
    );
    if n == recorded {
        assert_eq!(heard.other_operator(AUTHORS[which]), None);
    }
}

macro_rules! with_all_places_back {
    ($($name:ident: $which:expr, $n:expr;)*) => { $(#[test] fn $name() { the_authors($which, $n); })* };
}

with_all_places_back! {
    the_authors_tokens_after_3_by_blocks_of_8: 0, 3;
    the_authors_tokens_after_7_by_blocks_of_8: 0, 7;
    the_authors_tokens_after_8_by_blocks_of_8: 0, 8;
    the_authors_tokens_after_9_by_blocks_of_8: 0, 9;
    the_authors_tokens_after_16_by_blocks_of_8: 0, 16;
    the_authors_tokens_after_17_by_blocks_of_8: 0, 17;
    the_authors_tokens_after_41_by_blocks_of_8: 0, 41;
    the_authors_tokens_after_127_by_blocks_of_128: 1, 127;
    the_authors_tokens_after_128_by_blocks_of_128: 1, 128;
    the_authors_tokens_after_129_by_blocks_of_128: 1, 129;
    the_authors_tokens_after_260_by_blocks_of_128: 1, 260;
}

/// The graph as it is gives a card's file once its logits are stored in 16 bits, and neither the
/// authors' numbers nor, without those 16 bits, a card's.
fn as_it_is(which: usize) {
    let (block, n) = MODELS[which];
    let m = Tiny::of(block).model();
    let heard = Heard::over(CARD[which], &m, n, &|_, _, _| None);
    assert_eq!(heard.other_operator(CARD[which]), None);
    assert_eq!(heard.other_tokens(CARD[which], in_16_bits), None);
    assert!(heard.other_operator(AUTHORS[which]).is_some());
    assert!(heard.other_tokens(CARD[which], <[f64]>::to_vec).is_some());
}

/// One place back: it is not the graph's form, by that place's name, nor the authors', and it is
/// the file that says so.
fn one_place_back(which: usize, place: usize) {
    let (block, n) = MODELS[which];
    let of = Tiny::of(block);
    let m = of.model();
    let Place { files, shown, back } = &PLACES[place];
    let heard = Heard::over(files[which], &m, n, &|_, row, ins| back(row, ins));
    assert_eq!(heard.other_operator(of.published).as_deref(), Some(*shown));
    assert!(
        heard.other_tokens(of.published, <[f64]>::to_vec).is_some(),
        "the logits show it too"
    );
    assert!(
        heard.other_operator(AUTHORS[which]).is_some(),
        "the other place is there"
    );
    assert_eq!(heard.other_operator(files[which]), None);
    assert_eq!(heard.other_tokens(files[which], in_16_bits), None);
}

macro_rules! place_by_place {
    ($($name:ident: $run:ident($($at:expr),*);)*) => { $(#[test] fn $name() { $run($($at),*); })* };
}

place_by_place! {
    the_graph_is_a_card_s_by_blocks_of_8: as_it_is(0);
    the_graph_is_a_card_s_by_blocks_of_128: as_it_is(1);
    the_grouped_product_as_the_authors_is_seen_by_blocks_of_8: one_place_back(0, 0);
    the_grouped_product_as_the_authors_is_seen_by_blocks_of_128: one_place_back(1, 0);
    an_expert_as_the_authors_is_seen_by_blocks_of_8: one_place_back(0, 1);
    an_expert_as_the_authors_is_seen_by_blocks_of_128: one_place_back(1, 1);
}

/// **What these files cannot tell**: the least scale of a product's input as the authors have it
/// changes no number of them.
#[test]
fn no_input_of_the_tiny_models_reaches_a_least_scale() {
    for (block, n) in MODELS {
        let of = Tiny::of(block);
        let m = of.model();
        let has = |id: &str, least: usize| {
            m.graph
                .ops
                .iter()
                .any(|r| r.id == id && r.attributes[least] == 33)
        };
        assert!(
            has(own::QUANT_MX, 3) && has(own::EXPERTS_AND_PRODUCT, 7),
            "the graph has the place"
        );
        let back = |_: usize, op: &RegisteredOp, ins: &[Input]| inputs_as_the_authors(op, ins);
        assert_eq!(
            Heard::over(of.published, &m, n, &back).other_operator(of.published),
            None,
            "blocks of {block}"
        );
    }
}
