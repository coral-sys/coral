//! **The integers that a launch promises, for whatever it is given.** A contract says of a sampled
//! token that it is from -2 to below the vocabulary, and of a row's experts that they are numbers
//! of experts and no two alike, in every row that the program has: also in one past the live ones,
//! whose logits, settings and position are what was left in memory. The cases do not say which
//! token or which experts, only what is promised of them.
use crate::builder::ModuleBuilder;
use crate::cases::{builder, finish, given, on_one_chip, write_text, Given};
use crate::emit::{operator, OperatorInput};
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
use crate::why::EmitError;
use Element::{Bf16, F32, I32, I64, U16, U32};

/// Numbers that no two calls share, by a fixed start.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let x = (self.0 ^ self.0 >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let x = (x ^ x >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ x >> 31
    }

    fn of(&mut self, all: &[u32]) -> u32 {
        all[self.next() as usize % all.len()]
    }
}

/// The bf16 bits of a row's numbers are drawn from one of these: NaNs of both signs, infinities,
/// zeros, the largest numbers, whose difference no f32 holds, and those next to 0, which a chip may
/// take for 0.
const LOGITS: &[&[u32]] = &[
    &[0x7FC0],
    &[0xFFC0, 0x7F81],
    &[0x7F80],
    &[0xFF80],
    &[0x7F80, 0xFF80],
    &[0x7FC0, 0x3F80, 0xBF80, 0x0000],
    &[0xFF80, 0x3F80, 0xC000],
    &[0x0000],
    &[0x8000],
    &[0x8000, 0x0000],
    &[0x7F7F],
    &[0xFF7F],
    &[0x7F7F, 0xFF7F, 0x0000],
    &[0x0001, 0x0002, 0x007F],
    &[0x8001, 0x807F],
    &[0x0001, 0x8001, 0x8000],
    &[0x0001, 0xBF80, 0xFF7F],
    &[0x0080, 0x0001, 0x8080],
    &[0x3F80, 0x4000, 0x4040, 0xC120],
];

/// The bits of the settings that are read as f32: those that decide a case, and what is no number.
const SETTINGS: &[u32] = &[
    0,
    0x8000_0000,
    1,
    0x007F_FFFF,
    0x0080_0000,
    0x3E80_0000,
    0x3F7F_FFFF,
    0x3F80_0000,
    0x3F80_0001,
    0x4000_0000,
    0x7F7F_FFFF,
    0x7F80_0000,
    0x7FC0_0000,
    0x8000_0001,
    0xBF80_0000,
    0xFF80_0000,
    0xFFFF_FFFF,
];
const TOP_K: &[u32] = &[0, 1, 2, 17, 64, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF];

/// `rows` rows of `n` logits as bf16 bits: each of [`LOGITS`] in turn, and every fourth row any
/// bits at all.
fn logits(rows: usize, n: usize, d: &mut Draws) -> Given {
    let mut all = vec![];
    for r in 0..rows {
        for _ in 0..n {
            all.push(f64::from(match r % 4 {
                3 => d.next() as u32 & 0xFFFF,
                _ => d.of(LOGITS[r % LOGITS.len()]),
            }));
        }
    }
    given(U16, &[rows as u64, n as u64], all)
}

/// 1 where `least <= x < behind`, else 0, i32.
fn within(b: &mut ModuleBuilder, x: Val, least: i64, behind: u64) -> Result<Val, EmitError> {
    let (element, shape) = (b.element(x), b.shape(x).to_vec());
    let least = b.constant(Number::Int(least), element, &shape)?;
    let behind = b.constant(Number::Int(behind as i64), element, &shape)?;
    let (low, high) = (
        b.compare(Order::Ge, x, least)?,
        b.compare(Order::Lt, x, behind)?,
    );
    let both = b.binary(BinaryOperation::And, low, high)?;
    b.convert(both, I32)
}

/// How many pairs of places of each row of `x`, a place with itself too, have the same number: as
/// many as there are places where no two are alike.
fn alike(b: &mut ModuleBuilder, x: Val) -> Result<Val, EmitError> {
    let &[rows, n] = b.shape(x) else {
        panic!("rows")
    };
    let one = b.broadcast(x, &[rows, n, n], &[0, 1])?;
    let other = b.broadcast(x, &[rows, n, n], &[0, 2])?;
    let same = b.compare(Order::Eq, one, other)?;
    let same = b.convert(same, I32)?;
    b.reduce(Fold::Add, same, &[1, 2])
}

fn made(b: &mut ModuleBuilder, id: &str, words: &[u64], inputs: &[Val]) -> Result<Val, EmitError> {
    let rows = b.shape(inputs[0])[0];
    let inputs: Vec<OperatorInput> = inputs.iter().map(|v| OperatorInput::Rows(*v)).collect();
    Ok(operator(b, id, words, rows, &inputs)?.expect("it has a lowering"))
}

#[test]
fn a_token_is_in_its_range_whatever_the_row_is() {
    const VOCAB: usize = 64;
    let rows = 4 * LOGITS.len() * SETTINGS.len();
    let d = &mut Draws(1);
    let x = logits(rows, VOCAB, d);
    let (mut words, mut at) = (vec![], vec![]);
    for r in 0..rows {
        // The temperature goes through all of its cases beside each kind of logits.
        words.push(SETTINGS[r / LOGITS.len() % SETTINGS.len()]);
        words.extend([d.of(TOP_K), d.of(SETTINGS), d.of(SETTINGS)]);
        words.extend([d.next() as u32, d.next() as u32, d.next() as u32]);
        at.push((d.next() >> 11) as f64 - 2f64.powi(52));
    }
    let words: Vec<f64> = words.into_iter().map(f64::from).collect();
    let n = rows as u64;
    let inputs = [x, given(U32, &[n, 7], words), given(I64, &[n, 1], at)];
    let wanted = vec![1.0; rows];
    on_one_chip("left-token", &inputs, &[wanted], 0.0, |b, v| {
        let x = b.bits_as(v[0], Bf16)?;
        let token = made(b, "coral/sample", &[VOCAB as u64], &[x, v[1], v[2]])?;
        Ok(vec![within(b, token, -2, VOCAB as u64)?])
    });
}

/// `any-order`: a row with a NaN may come in any order, and the case has to hold in each.
#[test]
fn experts_are_numbers_of_experts_and_no_two_alike_whatever_the_row_is() {
    const EXPERTS: usize = 256;
    const TAKEN: usize = 8;
    let rows = 4 * LOGITS.len();
    let x = logits(rows, EXPERTS, &mut Draws(2));
    let wanted = [vec![1.0; rows * TAKEN], vec![TAKEN as f64; rows]];
    on_one_chip("any-order-left-experts", &[x], &wanted, 0.0, |b, v| {
        let x = b.bits_as(v[0], Bf16)?;
        let words = [EXPERTS as u64, TAKEN as u64, 0, 1, 1];
        let ids = made(b, "coral/expert-choice", &words, &[x])?;
        Ok(vec![within(b, ids, 0, EXPERTS as u64)?, alike(b, ids)?])
    });
}

/// Rows of 8 numbers of which none is over the largest one next to 0: each of `near`, f32 or bf16
/// bits, beside itself, zeros of both signs, others of `near`, and numbers below all of them. `up`
/// lifts bf16 bits to the format's.
fn near_0(near: &[u32], up: u32, d: &mut Draws) -> (u64, Vec<f64>) {
    let mut all = vec![];
    for own in near {
        for beside in [
            &[*own][..],
            &[0],
            &[0x8000 << up],
            &[0xBF80 << up],
            near,
            &[0xFF80 << up],
            &[0x8080 << up],
            &[*own, 0, 0x8000 << up, near[0]],
        ] {
            let place = d.next() as usize % 8;
            let one = |i| if i == place { *own } else { d.of(beside) };
            all.extend((0..8).map(one).map(f64::from));
        }
    }
    (all.len() as u64 / 8, all)
}

/// `x`, but the least normal number for each that is next to 0, or 0.
fn lifted(b: &mut ModuleBuilder, x: Val) -> Result<Val, EmitError> {
    let shape = b.shape(x).to_vec();
    let (of, exponent, least) = match b.element(x) {
        Bf16 => (U16, 0x7F80, 0x0080),
        _ => (U32, 0x7F80_0000, 0x0080_0000),
    };
    let bits = b.bits_as(x, of)?;
    let exponent = b.constant(Number::Int(exponent), of, &shape)?;
    let own = b.binary(BinaryOperation::And, bits, exponent)?;
    let zero = b.constant(Number::Int(0), of, &shape)?;
    let is_near = b.compare(Order::Eq, own, zero)?;
    let least = b.constant(Number::Int(least), of, &shape)?;
    let bits = b.select(is_near, least, bits)?;
    b.bits_as(bits, b.element(x))
}

/// What a row's largest number, its comparisons and its sort say of one another, each a number a
/// row: 1 where some place equals the largest; 0 where none is over it; 0 where nothing in the
/// sorted row is over the one before it, nor equal to it and from an earlier place; the places in
/// the sorted row that are alike, 8; 1 where the first of the sorted row is the first place that
/// equals the largest. Then the bits of the largest, and how many places equal 0, for the reader.
///
/// Before these: 1 where two neighbours' maximum equals one of them and neither is over it. With
/// `planted` a maximum next to 0 is the least normal number, which equals none of them.
fn agreement(b: &mut ModuleBuilder, x: Val, planted: bool) -> Result<Vec<Val>, EmitError> {
    let shape = b.shape(x).to_vec();
    let &[rows, n] = &shape[..] else {
        panic!("rows")
    };
    let any = |b: &mut ModuleBuilder, x: Val| {
        let x = b.convert(x, I32)?;
        b.reduce(Fold::Maximum, x, &[1])
    };
    let two = |b: &mut ModuleBuilder, x: Val| -> Result<(Val, Val), EmitError> {
        Ok((b.slice(x, 1, 0, n - 1)?, b.slice(x, 1, 1, n)?))
    };
    let (left, right) = two(b, x)?;
    let more = b.binary(BinaryOperation::Maximum, left, right)?;
    let more = if planted { lifted(b, more)? } else { more };
    let (is_left, is_right) = (
        b.compare(Order::Eq, more, left)?,
        b.compare(Order::Eq, more, right)?,
    );
    let one = b.binary(BinaryOperation::Or, is_left, is_right)?;
    let one = b.convert(one, I32)?;
    let one = b.reduce(Fold::Minimum, one, &[1])?;
    let (left_over, right_over) = (
        b.compare(Order::Gt, left, more)?,
        b.compare(Order::Gt, right, more)?,
    );
    let pair_over = b.binary(BinaryOperation::Or, left_over, right_over)?;
    let largest = b.reduce(Fold::Maximum, x, &[1])?;
    let largest = if planted {
        lifted(b, largest)?
    } else {
        largest
    };
    let each = b.broadcast(largest, &shape, &[0])?;
    let is_largest = b.compare(Order::Eq, x, each)?;
    let over = b.compare(Order::Gt, x, each)?;
    let places = b.iota(I32, &shape, 1)?;
    let behind = b.constant(Number::Int(n as i64), I32, &shape)?;
    let first = b.select(is_largest, places, behind)?;
    let first = b.reduce(Fold::Minimum, first, &[1])?;
    let sorted = b.sort_descending(x, &[places])?;
    let (before, next) = two(b, sorted[0])?;
    let (from, to) = two(b, sorted[1])?;
    let rises = b.compare(Order::Gt, next, before)?;
    let ties = b.compare(Order::Eq, next, before)?;
    let back = b.compare(Order::Lt, to, from)?;
    let turned = b.binary(BinaryOperation::And, ties, back)?;
    let wrong = b.binary(BinaryOperation::Or, rises, turned)?;
    let ahead = b.slice(sorted[1], 1, 0, 1)?;
    let ahead = b.reshape(ahead, &[rows])?;
    let same = b.compare(Order::Eq, ahead, first)?;
    let same = b.convert(same, I32)?;
    let bits = if b.element(x) == Bf16 { U16 } else { U32 };
    let zeros = b.constant(Number::Int(0), b.element(x), &shape)?;
    let as_0 = b.compare(Order::Eq, x, zeros)?;
    let as_0 = b.convert(as_0, I32)?;
    Ok(vec![
        one,
        any(b, pair_over)?,
        any(b, is_largest)?,
        any(b, over)?,
        any(b, wrong)?,
        alike(b, sorted[1])?,
        same,
        b.bits_as(largest, bits)?,
        b.reduce(Fold::Add, as_0, &[1])?,
    ])
}

/// **The largest number of a row equals one of its places, next to 0 too.** A chip may take a
/// number that is less than the least normal one for 0. If the maximum did and a comparison did
/// not, no place would equal the largest, and the token would be one behind the vocabulary. A sort
/// only has to keep every place once.
#[test]
fn numbers_next_to_0_have_one_order() {
    let d = &mut Draws(3);
    let short: Vec<u32> = (1..0x80).flat_map(|x| [x, x | 0x8000]).collect();
    let mut long: Vec<u32> = short.iter().map(|x| x << 16).collect();
    long.extend([1, 0x8000_0001, 0x007F_FFFF, 0x807F_FFFF]);
    long.extend((0..750).map(|_| d.next() as u32 & 0x807F_FFFF | 1));
    let wanted = |rows: u64| {
        let of = |x: f64| vec![x; rows as usize];
        let open = of(f64::NAN);
        // Whether a sort keeps two numbers apart that a comparison takes for 0 is the chip's own:
        // JAX's processor does. No text compares what it sorts, so the case leaves it open.
        [
            of(1.0),
            of(0.0),
            of(1.0),
            of(0.0),
            open.clone(),
            of(8.0),
            open.clone(),
            open.clone(),
            open,
        ]
    };
    for (name, near, up, element) in [
        ("bf16", &short, 0, Bf16),
        // As the sampler has its logits.
        ("converted", &short, 0, F32),
        ("f32", &long, 16, F32),
    ] {
        let (rows, bits) = near_0(near, up, d);
        let kept = if up == 0 { U16 } else { U32 };
        let x = [given(kept, &[rows, 8], bits)];
        let as_kept = if up == 0 { Bf16 } else { F32 };
        let build = |b: &mut ModuleBuilder, v: Val, planted: bool| {
            let x = b.bits_as(v, as_kept)?;
            let x = b.convert(x, element)?;
            agreement(b, x, planted)
        };
        let name = format!("left-near-0-{name}");
        on_one_chip(&name, &x, &wanted(rows), 0.0, |b, v| build(b, v[0], false));
        // A text alone: with the numbers above it has to be wrong.
        let mut b = builder(1, &x);
        let made = build(&mut b, Val(0), true).expect("fits");
        write_text(&format!("planted-{name}"), &finish(b, made));
    }
}

/// The experts go by the numbers themselves next to 0 too, where a chip's comparison of floats may
/// see no difference; both zeros are one number, and the first of equal ones goes first.
#[test]
fn a_choice_goes_by_the_numbers_next_to_0() {
    let bits: [[u32; 6]; 2] = [
        [0x0001, 0x0003, 0x8002, 0x0000, 0x8000, 0x0002],
        [0x8000, 0x8001, 0x0000, 0xFF80, 0x7F80, 0x007F],
    ];
    let ids = [1, 5, 0, 3, 4, 2, 4, 5, 0, 2, 1, 3].map(f64::from);
    for (name, kept, up, element) in [("bf16", U16, 0, Bf16), ("f32", U32, 16, F32)] {
        let bits: Vec<f64> = bits.concat().iter().map(|x| f64::from(x << up)).collect();
        let x = [given(kept, &[2, 6], bits)];
        let name = format!("choice-next-to-0-{name}");
        on_one_chip(&name, &x, &[ids.to_vec()], 0.0, |b, v| {
            let x = b.bits_as(v[0], element)?;
            Ok(vec![made(
                b,
                "coral/expert-choice",
                &[6, 6, 0, 1, 1],
                &[x],
            )?])
        });
    }
}

/// **The whole order of the scores that are easily put wrong**, all six of a row taken: the least
/// numbers of either sign beside both zeros, which are equal, and the least numbers that are none
/// of those; equal scores, of which the lower number goes first, and both infinities; what is no
/// number, of both signs and with other bits, before all else. The same in both formats.
#[test]
fn the_scores_next_to_0_and_those_that_are_none_stand_in_order() {
    let bits: [[u32; 6]; 3] = [
        [0x0001, 0x0000, 0x8000, 0x8001, 0x0080, 0x8080],
        [0x4040, 0x4040, 0xC040, 0x7F80, 0xFF80, 0x4040],
        [0xFF81, 0x7F80, 0x7FC0, 0xFFC0, 0xFF80, 0x7F81],
    ];
    let wanted = [[4, 0, 1, 2, 3, 5], [3, 0, 1, 5, 2, 4], [0, 2, 3, 5, 1, 4]];
    let wanted = wanted.concat().into_iter().map(f64::from).collect();
    for (name, kept, up, element) in [("bf16", U16, 0, Bf16), ("f32", U32, 16, F32)] {
        let bits: Vec<f64> = bits.concat().iter().map(|x| f64::from(x << up)).collect();
        let x = [given(kept, &[3, 6], bits)];
        let name = format!("choice-in-order-{name}");
        on_one_chip(&name, &x, &[Vec::clone(&wanted)], 0.0, |b, v| {
            let x = b.bits_as(v[0], element)?;
            Ok(vec![made(
                b,
                "coral/expert-choice",
                &[6, 6, 0, 1, 1],
                &[x],
            )?])
        });
    }
}

/// **A score that is no number is chosen first, of either sign, and leaves the row no share.** Two
/// of six are taken, so one with the sign would stand last in the order of the bits and be left
/// out: the row would go on with the others as if it were well.
#[test]
fn a_score_that_is_no_number_is_taken_first_and_makes_the_row_none() {
    let bits: [[u32; 6]; 3] = [
        [0x3F80, 0xFFC0, 0x4000, 0x7FC0, 0x7F80, 0xC000],
        [0x0000, 0x3F80, 0xFF81, 0x4040, 0xBF80, 0x0001],
        [0x0000, 0x3F80, 0xC040, 0x4040, 0xBF80, 0x0001],
    ];
    let first = [1, 3, 2, 3, 3, 1].map(f64::from);
    let none = [1, 1, 1, 1, 0, 0].map(f64::from);
    for (name, kept, up, element) in [("bf16", U16, 0, Bf16), ("f32", U32, 16, F32)] {
        let bits: Vec<f64> = bits.concat().iter().map(|x| f64::from(x << up)).collect();
        let x = [given(kept, &[3, 6], bits)];
        let name = format!("choice-of-no-number-{name}");
        on_one_chip(&name, &x, &[first.to_vec(), none.to_vec()], 0.0, |b, v| {
            let x = b.bits_as(v[0], element)?;
            let ids = made(b, "coral/expert-choice", &[6, 2, 0, 1, 1], &[x])?;
            let words = [6, 2, 0, 1, 1, 1, 1];
            let shares = made(b, "coral/expert-weights", &words, &[x, ids])?;
            let is_none = b.compare(Order::Ne, shares, shares)?;
            Ok(vec![ids, b.convert(is_none, I32)?])
        });
    }
}

/// What the two cases above ask by finds a number at each end, one past it, and two alike.
#[test]
fn a_number_outside_and_two_alike_are_seen() {
    let ids = [0.0, 3.0, 2.0, -1.0, 1.0, 4.0, 2.0, 0.0, 2.0];
    let wanted = [
        vec![1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        vec![3.0, 3.0, 5.0],
    ];
    let inputs = [given(I32, &[3, 3], ids)];
    on_one_chip("left-seen", &inputs, &wanted, 0.0, |b, v| {
        Ok(vec![within(b, v[0], 0, 4)?, alike(b, v[0])?])
    });
}
