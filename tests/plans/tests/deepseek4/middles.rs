//! **Where the walk in 32 bits says another token than the one in 64, numbers beside the middle of
//! two FP8 codes are the whole cause.** Here the walk in 32 bits takes at each rounding the code
//! that 64 bits take, and computes and stores all else in 32 bits. Then it says every published
//! token, 64 behind each prompt, with the published logits. And each number for which 32 bits by
//! themselves take the other code lies beside the middle of the two, by no more than what 32 bits
//! lose on the way there. So a token that [`crate::session`] lists as another is no fault of a
//! formula that 64 bits hide.
use crate::published::max_abs_difference;
use crate::session::published;
use crate::walk::{result, Fault, Input, Walk};
use coral_model_deepseek4::graph::own;
use coral_op_quant::experts::SCALES;
use coral_operator_values::math::{largest, mx_parts};
use coral_plan_schema::graph::RegisteredOp;
use coral_plan_schema::token_step::ops;
use coral_test_plans::deepseek4::{by_leaf, weights, token, Tiny};
use std::cell::RefCell;

/// The prompts by the tokens of a block, each with the first token behind it that the walk in 32
/// bits says otherwise than the published one, of 64. The list is of this graph's own steps: with
/// the router's scores stored in 32 bits before the shares are made of them, as two operators
/// would, word 44 behind 260 is another too.
const FIRST_OTHER: [(u64, usize, Option<usize>); 11] = [
    (8, 3, None),
    (8, 7, None),
    (8, 8, Some(51)),
    (8, 9, None),
    (8, 16, None),
    (8, 17, Some(31)),
    (8, 41, None),
    (128, 127, None),
    (128, 128, None),
    (128, 129, Some(6)),
    (128, 260, None),
];

pub fn first_other(block: u64, n: usize) -> Option<usize> {
    FIRST_OTHER
        .iter()
        .find(|row| (row.0, row.1) == (block, n))
        .expect("a prompt of the list")
        .2
}

/// How far a number that 32 bits round to another code may lie from the middle of the two, in last
/// bits of 32 of the largest number of its group: a number that is the sum of others is only as
/// exact as those. Seen: 0.40, among 23 numbers after all these prompts, 19 of them where
/// attention's result is rounded.
const MAX_ROUNDING_DISTANCE: f64 = 1.0;
/// How far the logits of the walk by the codes of 64 bits may lie from those of 64 bits.
const NEAR: f64 = 1e-5;

/// A number that 32 bits round to another code than 64.
struct Parted {
    /// The place of the token.
    at: usize,
    node: usize,
    /// The least scale of the rounding, `2^-least`: it says which of the graph's roundings this is.
    least: u64,
    /// The number in 64 and in 32 bits, and the numbers that they are rounded to.
    number: [f64; 2],
    taken: [f64; 2],
    /// How far the number in 64 bits lies from the middle of those two, in units of the last bit of
    /// 32: of the number itself, and of the largest number of its group.
    bits: [f64; 2],
}

impl Parted {
    fn says(&self) -> String {
        let Parted {
            at,
            node,
            least,
            number: [wide, narrow],
            taken: [one, other],
            bits: [own, most],
        } = self;
        format!("place {at}, node {node}, least scale 2^-{least}: {wide:e} is taken for {one:e} and in 32 bits, {narrow:e}, for {other:e}; from the middle {own:.2} last bits of its own and {most:.3} of its group's largest")
    }
}

/// The numbers of a group, the bits of the format and the least scale of the rounding that an
/// operator begins with. The second rounding of the experts is of what they compute in 64 bits from
/// codes alone, so it is the same where the first one is.
fn rounding(op: &RegisteredOp) -> Option<[u64; 3]> {
    match op.id.as_str() {
        own::QUANT_MX | own::MX_CODES | own::MX_SCALES => {
            Some([op.attributes[1], op.attributes[2], op.attributes[3]])
        }
        own::EXPERTS_AND_PRODUCT => Some([op.attributes[6], 8, op.attributes[7]]),
        _ => None,
    }
}

/// The step from `x` to the next number of 32 bits.
fn last_bit(x: f64) -> f64 {
    let x = x.abs() as f32;
    f64::from(f32::from_bits(x.to_bits() + 1)) - f64::from(x)
}

fn parted(at: usize, node: usize, [group, bits, least]: [u64; 3], x: [&[f64]; 2]) -> Vec<Parted> {
    let group = group as usize;
    let [wide, narrow] = x.map(|x| mx_parts(x, group, bits, least));
    let taken = |i: usize| [&wide, &narrow].map(|parts| parts[0][i] * parts[1][i / group]);
    let other = (0..x[0].len()).filter(|i| taken(*i)[0] != taken(*i)[1]);
    let of = |i: usize| {
        let taken = taken(i);
        let off = (x[0][i] - (taken[0] + taken[1]) / 2.0).abs();
        let most = x[0][i / group * group..][..group]
            .iter()
            .fold(0.0f64, |a, x| a.max(x.abs()));
        let bits = [x[0][i], most].map(|of| off / last_bit(of));
        Parted {
            at,
            node,
            least,
            number: x.map(|x| x[i]),
            taken,
            bits,
        }
    };
    other.map(of).collect()
}

/// What the walk in 32 bits by the codes of 64 has after the prompt of `n` and each of the tokens
/// `want` but the last: how far its logits lie from those of 64 bits at the most, the place of the
/// first token that is not one of `want`, and the numbers that 32 bits alone round to another code.
/// `fault`: another result for a node of the walk in 32 bits.
fn by_the_codes_of_64_bits(
    of: &Tiny,
    n: usize,
    want: &[u32],
    fault: Fault,
) -> (f64, Option<usize>, Vec<Parted>) {
    let m = of.model();
    let w = by_leaf(&m, &weights(&m));
    let (mut wide, mut narrow) = (Walk::new(&m, &w), Walk::in_32_bits(&m, &w));
    let (mut off, mut other, all) = (0.0f64, None, RefCell::new(vec![]));
    let tokens = (0..n)
        .map(|i| token(n, i))
        .chain(want.iter().map(|t| u64::from(*t)));
    for (at, token) in tokens.take(n + want.len() - 1).enumerate() {
        let right = wide.step(token, &|_, _, _| None);
        let led = |node: usize, op: &RegisteredOp, ins: &[Input]| {
            let Some(form) = rounding(op) else {
                return fault(node, op, ins);
            };
            let whole = &right[m.graph.nodes[node].inputs[0].0 .0 as usize];
            all.borrow_mut()
                .extend(parted(at, node, form, [whole, &ins[0][0]]));
            if op.id != own::EXPERTS_AND_PRODUCT {
                return Some(right[node].to_vec());
            }
            let mut ins = ins.to_vec();
            ins[0] = vec![whole.clone()];
            Some(result(op, &ins))
        };
        let row = narrow.step(token, &led)[m.step.logits.0 as usize].clone();
        let Some(token_index) = (at + 1).checked_sub(n) else {
            continue;
        };
        off = off.max(max_abs_difference(&row, &right[m.step.logits.0 as usize]));
        if largest(&row, 1)[0] as u32 != want[token_index] && other.is_none() {
            other = Some(token_index);
        }
    }
    (off, other, all.into_inner())
}

/// The whole cause, for one prompt.
fn middles_alone(block: u64, n: usize) {
    let of = Tiny::of(block);
    let want = published(&of, n).0;
    let (off, other, parted) = by_the_codes_of_64_bits(&of, n, &want, &|_, _, _| None);
    let most = |k: usize| parted.iter().map(|p| p.bits[k]).fold(0.0, f64::max);
    let of_least = [22, 33, 42].map(|least| parted.iter().filter(|p| p.least == least).count());
    println!(
        "blocks of {block}, {n} words: by the codes of 64 bits the logits are up to {off:.1e} away; {} numbers take another code in 32 bits, {of_least:?} by the least scales 2^-22, 2^-33 and 2^-42, at most {:.1} last bits of their own and {:.2} of their group's largest from the middle",
        parted.len(),
        most(0),
        most(1),
    );
    parted.iter().take(3).for_each(|p| println!("{}", p.says()));
    assert_eq!(
        other, None,
        "{n} words: the first word that is another by the codes of 64 bits"
    );
    assert!(off < NEAR, "{n} words: {off:.1e}");
    let far_off = parted.iter().find(|p| p.bits[1] > MAX_ROUNDING_DISTANCE);
    assert!(
        far_off.is_none(),
        "no number beside a middle: {:?}",
        far_off.map(Parted::says)
    );
    // Up to the first of them this walk is the one that 32 bits make by themselves. So a token that
    // is another there stands after it.
    if let Some(token_index) = first_other(block, n) {
        assert!(
            parted.first().is_some_and(|p| p.at < n + token_index),
            "{n} words: word {token_index} is another before any number parts"
        );
    }
}

macro_rules! middles {
    ($($name:ident: $block:expr, $n:expr;)*) => { $(#[test] fn $name() { middles_alone($block, $n); })* };
}

middles! {
    middles_after_3_tokens_by_blocks_of_8: 8, 3;
    middles_after_7_tokens_by_blocks_of_8: 8, 7;
    middles_after_8_tokens_by_blocks_of_8: 8, 8;
    middles_after_9_tokens_by_blocks_of_8: 8, 9;
    middles_after_16_tokens_by_blocks_of_8: 8, 16;
    middles_after_17_tokens_by_blocks_of_8: 8, 17;
    middles_after_41_tokens_by_blocks_of_8: 8, 41;
    middles_after_127_tokens_by_blocks_of_128: 128, 127;
    middles_after_128_tokens_by_blocks_of_128: 128, 128;
    middles_after_129_tokens_by_blocks_of_128: 128, 129;
    middles_after_260_tokens_by_blocks_of_128: 128, 260;
}

/// Planted in the walk in 32 bits alone: each norm of a row a two-thousandth too large. Taking the
/// codes of 64 bits does not hide it: the logits are away, and numbers that lie at no middle take
/// another code.
#[test]
fn a_fault_that_32_bits_alone_have_is_seen() {
    let of = Tiny::of(8);
    let want = published(&of, 17).0;
    let wrong = |_: usize, op: &RegisteredOp, ins: &[Input]| {
        (op.id == ops::RMS_NORM).then(|| {
            result(op, ins)
                .iter()
                .map(|x| x * (1.0 + 1.0 / 2048.0))
                .collect()
        })
    };
    let (off, _, parted) = by_the_codes_of_64_bits(&of, 17, &want, &wrong);
    let most = parted.iter().map(|p| p.bits[1]).fold(0.0, f64::max);
    println!("a norm a two-thousandth too large: the logits are up to {off:.1e} away, a number up to {most:.0} last bits from a middle");
    assert!(
        off > 10.0 * NEAR && most > 100.0 * MAX_ROUNDING_DISTANCE,
        "{off:.1e}, {most}"
    );
}

/// The model's graph asks of a file the scales that the experts' operator counts with: both say how
/// many, each in a crate that does not read the other.
#[test]
fn the_file_s_scales_are_the_operator_s() {
    let m = Tiny::of(8).model();
    let shift = m
        .graph
        .ops
        .iter()
        .find(|r| r.id == own::EXPERTS_AND_PRODUCT)
        .expect("the experts")
        .attributes[13];
    let scales: Vec<_> = m
        .weight_sources()
        .into_iter()
        .filter(|w| w.codec.id == "coral/u8-within")
        .collect();
    assert_eq!(scales.len(), 2 * m.layers.len());
    assert!(scales
        .iter()
        .all(|w| w.codec.attributes == [shift + 1, shift + SCALES]));
}
