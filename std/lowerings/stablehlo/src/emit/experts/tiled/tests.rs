//! The call by a stand-in for the kernel whose text a processor can run, and the served kernels by
//! their sizes.
//!
//! The stand-in walks over the tiles as the kernel does, and gives a row its own numbers times a
//! sum over all bytes of its experts, by its shares. So an operand in another's place, a wrong
//! tile and a wrong expert each show in whole numbers. What the pinned kernel makes of the bytes is
//! asked of it elsewhere (`tools/tpubuild/tests/test_fp4_pins.py`, and on chips).
use super::*;
use crate::calls::{pinned, plain, Generation};
use crate::cases::{builder, finish, given, on_one_chip, shown, write_case, write_text, Given};
use crate::ir::Element::{Bf16, F32, I32, I64, U32, U8};
use crate::ir::{Fold, Module, Number, Order};

pub(crate) const ROWS: u64 = 7;
/// 16 experts, a chip has 4 of them from 8 on; 3 a row; rows of 8, 4 inside; blocks of 4; the
/// shared expert's part has 2 inside.
pub(crate) const WORDS: [u64; 15] = [16, 3, 8, 4, 10, 1, 4, 33, 4, 8, 4, 1, 0, 117, 2];

/// The arrays of a call with these words, without numbers, in the order of [`TiledOperands`].
fn arrays(w: &[u64; 15], rows: u64, held: u64) -> [Given; 9] {
    let (width, inner, block) = (w[2], w[3], w[8]);
    let none = |element, shape: &[u64]| given(element, shape, vec![]);
    [
        none(Bf16, &[rows, width]),
        none(I32, &[rows, w[1]]),
        none(F32, &[rows, w[1]]),
        none(U8, &[held, 2, inner, width / 2]),
        none(U8, &[held, 2, inner, width / block]),
        none(U8, &[held, width, inner / 2]),
        none(U8, &[held, width, inner / block]),
        none(Bf16, &[rows, w[14]]),
        none(Bf16, &[width, w[14]]),
    ]
}

fn operands(v: &[Val], moved: u64) -> TiledOperands {
    TiledOperands {
        row: v[0],
        rounded: v[0],
        ids: v[1],
        shares: v[2],
        gate_up: v[3],
        gate_up_scales: v[4],
        down: v[5],
        down_scales: v[6],
        inside: v[7],
        weight: v[8],
        moved,
    }
}

/// What a byte of each of the four arrays counts in the stand-in.
const COUNTS: [i64; 4] = [1, 2, 4, 8];

/// The stand-in for the arrays of [`WORDS`] with `held` experts.
pub(crate) fn stand_in(held: u64) -> PinnedCall {
    let (choices, tiles, width) = (
        ROWS * WORDS[1],
        ROWS * WORDS[1] / TILE + WORDS[10] + 1,
        WORDS[2],
    );
    let [rows, _, _, gate_up, gate_up_scales, down, down_scales, ..] = arrays(&WORDS, ROWS, held);
    let tile = given(I32, &[tiles], vec![]);
    let takes = [
        rows,
        given(I32, &[choices], vec![]),
        tile.clone(),
        tile.clone(),
        tile,
        given(F32, &[choices], vec![]),
        gate_up,
        gate_up_scales,
        down,
        down_scales,
    ];
    let mut b = builder(1, &takes);
    let mut made = || -> Result<Val, EmitError> {
        let b = &mut b;
        let v: Vec<Val> = (0..10).map(Val).collect();
        // What each expert's bytes come to.
        let mut worth = b.constant(Number::Int(0), F32, &[held])?;
        for (array, count) in v[6..].iter().zip(COUNTS) {
            let numbers = b.convert(*array, F32)?;
            let dims: Vec<usize> = (1..b.shape(numbers).len()).collect();
            let all = b.reduce(Fold::Add, numbers, &dims)?;
            let count = b.constant(Number::Int(count), F32, &[held])?;
            let all = b.binary(BinaryOperation::Multiply, all, count)?;
            worth = b.binary(BinaryOperation::Add, worth, all)?;
        }
        let as_sum = |b: &mut ModuleBuilder, on: Val, x: Val, over: usize| {
            let on = b.convert(on, F32)?;
            let each = b.binary(BinaryOperation::Multiply, on, x)?;
            b.reduce(Fold::Add, each, &[over])
        };
        // Of each tile's expert, of each choice's tile, of each row's choices.
        let (by_expert, by_place, by_row) = ([tiles, held], [tiles, choices], [ROWS, choices]);
        let named = b.broadcast(v[2], &by_expert, &[0])?;
        let expert = b.iota(I32, &by_expert, 1)?;
        let named = b.compare(Order::Eq, named, expert)?;
        let worth = b.broadcast(worth, &by_expert, &[1])?;
        let of_tile = as_sum(b, named, worth, 1)?;
        let end = b.binary(BinaryOperation::Add, v[3], v[4])?;
        let (begin, end) = (
            b.broadcast(v[3], &by_place, &[0])?,
            b.broadcast(end, &by_place, &[0])?,
        );
        let place = b.iota(I32, &by_place, 1)?;
        let (past, short) = (
            b.compare(Order::Ge, place, begin)?,
            b.compare(Order::Lt, place, end)?,
        );
        let inside = b.binary(BinaryOperation::And, past, short)?;
        let of_tile = b.broadcast(of_tile, &by_place, &[0])?;
        let of_place = as_sum(b, inside, of_tile, 0)?;
        let of_place = b.binary(BinaryOperation::Multiply, of_place, v[5])?;
        let of_place = b.broadcast(of_place, &by_row, &[1])?;
        let (order, row) = (b.broadcast(v[1], &by_row, &[1])?, b.iota(I32, &by_row, 0)?);
        let own = b.compare(Order::Eq, order, row)?;
        let of_row = as_sum(b, own, of_place, 1)?;
        let of_row = b.broadcast(of_row, &[ROWS, width], &[0])?;
        let numbers = b.convert(v[0], F32)?;
        b.binary(BinaryOperation::Multiply, numbers, of_row)
    };
    let sum = made().expect("a stand-in");
    let text = shown(&finish(b, vec![sum]));
    let (_, function) = text
        .split_once("func.func public @main")
        .expect("a function");
    let function = function.trim_end().strip_suffix('}').expect("the module");
    let name = "walks_over_the_tiles";
    let whole = [
        ("limit", 10),
        ("group", 4),
        ("scale_low", 114),
        ("scale_high", 140),
        ("tile", 64),
        ("parts", 4),
        ("pieces", 2),
        ("tenths_in_least_between", 30),
    ];
    let ty = |g: &Given| Type {
        element: g.element,
        shape: g.shape.clone(),
    };
    PinnedCall {
        role: CallRole::ExpertsTiled,
        generation: Generation::V6e,
        name: name.into(),
        text: format!("func.func private @{name}{function}"),
        sha256: [0; 32],
        inputs: takes.iter().map(ty).collect(),
        outputs: vec![Type {
            element: F32,
            shape: vec![ROWS, width],
        }],
        constants: whole.map(|(n, over)| (n.to_owned(), over, 1)).to_vec(),
    }
}

/// The arrays with numbers: whole ones, and shares of 32nds. The last two rows are nobody's.
pub(crate) fn numbers(held: u64) -> [Given; 9] {
    let mut all = arrays(&WORDS, ROWS, held);
    let of = [7, 0, 0, 251, 139, 241, 113, 9, 11];
    for (at, (array, of)) in all
        .iter_mut()
        .zip(of)
        .enumerate()
        .filter(|(_, (_, of))| *of > 0)
    {
        let many = array.shape.iter().product::<u64>();
        let low = if array.element == U8 {
            0.0
        } else {
            (of / 2) as f64
        };
        array.numbers = (0..many)
            .map(|i| ((i * i * 3 + i * 5 + at as u64) % of) as f64 - low)
            .collect();
    }
    let ids = [
        [9, 3, 11],
        [0, 9, 8],
        [10, 11, 8],
        [1, 7, 12],
        [15, 9, 11],
        [-1, -1, -1],
        [-1, -1, -1],
    ];
    all[1].numbers = ids.concat().into_iter().map(f64::from).collect();
    all[2].numbers = (0..21).map(|i| (i * 5 % 32) as f64 / 32.0).collect();
    all
}

/// What the operator with the stand-in in the kernel's place has to give, by loops.
fn wanted(all: &[Given; 9], moved: u64) -> Vec<f64> {
    wanted_on(0, all, moved)
}

/// The same for a chip, whose experts lie behind those of the chips before it.
fn wanted_on(chip: u64, all: &[Given; 9], moved: u64) -> Vec<f64> {
    wanted_from(WORDS[9] + chip * WORDS[10], all, moved)
}

/// The same for a chip whose first expert is number `from`.
pub(crate) fn wanted_from(from: u64, all: &[Given; 9], moved: u64) -> Vec<f64> {
    let [rows, ids, shares, bytes @ .., inside, weight] = all;
    let (width, of, held) = (
        WORDS[2] as usize,
        WORDS[14] as usize,
        bytes[0].shape[0] as usize,
    );
    let worth = |expert: usize| -> f64 {
        let own = |(array, count): (&Given, i64)| {
            let one = array.numbers.len() / held;
            array.numbers[expert * one..][..one].iter().sum::<f64>() * count as f64
        };
        bytes.iter().zip(COUNTS).map(own).sum()
    };
    let mut out = vec![];
    for r in 0..ROWS as usize {
        let mut sum = 0.0;
        for c in 3 * r..3 * r + 3 {
            let place = ids.numbers[c] - from as f64;
            if (0.0..WORDS[10] as f64).contains(&place) {
                sum += shares.numbers[c] * worth(place as usize + moved as usize);
            }
        }
        for e in 0..width {
            let own = (0..of).map(|i| inside.numbers[r * of + i] * weight.numbers[e * of + i]);
            out.push(rows.numbers[r * width + e] * sum + own.sum::<f64>());
        }
    }
    out
}

/// **One layer's arrays, and the third of four layers in arrays of all of them**: the same words,
/// another number. A row that is nobody's gets the product alone, also in the stack, where its -1
/// moved by a layer would be the last expert of the layer before.
#[test]
fn a_row_gets_its_experts_by_its_shares_and_the_product() {
    for (name, held, moved) in [("alone", 4, 0), ("stacked", 16, 8)] {
        let (all, calls) = (
            numbers(held),
            PinnedCalls::of(Generation::V6e, vec![stand_in(held)]),
        );
        let want = wanted(&all, moved);
        let run = |words: [u64; 15], name: String, tolerance: f64| {
            on_one_chip(
                &name,
                &all,
                std::slice::from_ref(&want),
                tolerance,
                |b, v| {
                    Ok(vec![experts_and_product(
                        b,
                        &words,
                        ROWS,
                        operands(v, moved),
                        &calls,
                    )?])
                },
            );
        };
        // Whole numbers and 32nds below 2^24: nothing is rounded in f32.
        assert!(want.iter().all(|x| x.abs() * 32.0 < f64::from(1 << 24)));
        run(WORDS, format!("experts-call-{name}"), 0.0);
        // In bf16 the sum is rounded once, to eight bits. The case is written in f32 numbers.
        let mut words = WORDS;
        words[11] = 0;
        run(words, format!("experts-call-{name}-bf16"), 1.0 / 256.0);

        // Each of these would show.
        let mut others = vec![];
        for (array, a, b) in [
            (1, 0, 1),
            (2, 3, 4),
            (3, 0, 70),
            (4, 1, 20),
            (5, 0, 20),
            (6, 0, 12),
        ] {
            let mut other = all.clone();
            // Bytes of this layer's experts, wherever they stand in the arrays.
            let of_one = other[array].numbers.len() / held as usize;
            let from = if array < 3 {
                0
            } else {
                moved as usize * of_one
            };
            other[array].numbers.swap(from + a, from + b);
            others.push(wanted(&other, moved));
        }
        if moved > 0 {
            others.push(wanted(&all, moved - 1));
        }
        assert!(others.iter().all(|o| *o != want), "{name}");
    }
}

/// **The experts' numbers as the checkpoint's own table has them**, in 64 bits: the same sum. Those
/// of a choice are i32, and the text is then the same as it was; numbers of another type are
/// refused.
#[test]
fn a_row_gets_the_experts_that_a_table_of_64_bits_names() {
    let calls = PinnedCalls::of(Generation::V6e, vec![stand_in(4)]);
    let of = |element| {
        let mut all = numbers(4);
        all[1].element = element;
        all
    };
    let call = |b: &mut ModuleBuilder, v: &[Val]| {
        experts_and_product(b, &WORDS, ROWS, operands(v, 0), &calls)
    };
    let (all, want) = (of(I64), vec![wanted(&numbers(4), 0)]);
    on_one_chip("experts-call-by-table", &all, &want, 0.0, |b, v| {
        Ok(vec![call(b, v)?])
    });
    let steps = |element| {
        let mut b = builder(1, &of(element));
        let values: Vec<Val> = (0..9).map(Val).collect();
        let made = call(&mut b, &values)?;
        Ok::<_, EmitError>(finish(b, vec![made]).steps.len())
    };
    let (near, far) = (steps(I32).expect("i32"), steps(I64).expect("i64"));
    assert_eq!(far, near + 1, "one conversion and nothing else");
    let why = format!("{:?}", steps(U32).expect_err("a refusal"));
    assert!(why.contains("no i32 and no i64"), "{why}");
}

/// **Two chips by one text, each with its own experts**: the first has 8 to 11 and the second 12 to
/// 15. Their arrays have other bytes, and the two parts added are the whole sum.
#[test]
fn each_chip_gives_the_part_of_its_own_experts() {
    let calls = PinnedCalls::of(Generation::V6e, vec![stand_in(4)]);
    let first = numbers(4);
    let mut second = first.clone();
    for bytes in &mut second[3..7] {
        bytes.numbers.reverse();
    }
    let each = [wanted_on(0, &first, 0), wanted_on(1, &second, 0)];
    // Both have experts that some row takes, and the second one's are not the first one's.
    assert!(each[1] != wanted_on(0, &second, 0));
    assert!(each[1] != wanted_on(1, &first, 0));
    let mut b = builder(2, &first);
    let v: Vec<Val> = (0..9).map(Val).collect();
    let made = experts_and_product(&mut b, &WORDS, ROWS, operands(&v, 0), &calls);
    let module = finish(b, vec![made.expect("a kernel")]);
    let given: Vec<_> = first
        .into_iter()
        .zip(second)
        .map(|(a, b)| vec![a.numbers, b.numbers])
        .collect();
    write_case("experts-call-on-2", &module, &given, &[each.to_vec()], 0.0);

    // A third chip would have experts that there are not.
    let mut b = builder(3, &numbers(4));
    let made = experts_and_product(&mut b, &WORDS, ROWS, operands(&v, 0), &calls);
    let why = format!("{:?}", made.expect_err("a refusal"));
    assert!(why.contains("more experts than there are"), "{why}");
}

/// V4's own words on one of eight chips.
const SERVED: [u64; 15] = [
    256, 6, 4096, 2048, 10, 1, 128, 33, 32, 64, 32, 0, 0, 117, 256,
];

fn module(
    chips: u64,
    w: &[u64; 15],
    rows: u64,
    held: u64,
    moved: u64,
    calls: &PinnedCalls,
) -> Result<Module, EmitError> {
    let mut b = builder(chips, &arrays(w, rows, held));
    let v: Vec<Val> = (0..9).map(Val).collect();
    let made = experts_and_product(&mut b, w, rows, operands(&v, moved), calls)?;
    Ok(finish(b, vec![made]))
}

#[test]
fn each_step_of_v4_finds_its_kernel() {
    let calls = pinned(Generation::V6e);
    for rows in [32, 1024] {
        // On all eight, whose first has the experts from 0 on, and one chip's part by itself.
        let mut of_all = SERVED;
        of_all[9] = 0;
        for (chips, words, name) in [
            (8, of_all, "text-experts-on-8"),
            (1, SERVED, "text-experts-call"),
        ] {
            let m = module(chips, &words, rows, 32, 0, &calls).expect("a kernel");
            let names: Vec<&str> = m.calls.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(names, [format!("experts_tiled_e32k6r{rows}t64p4_fp4_v6e")]);
            write_text(&format!("{name}-{rows}"), &m);
        }
    }
}

/// **Words that the kernel does not keep are refused**, each by its own name, and nothing is
/// written in the kernel's place.
#[test]
fn what_the_kernel_does_not_do_is_refused() {
    let calls = pinned(Generation::V6e);
    let said = |change: &dyn Fn(&mut [u64; 15]), held: u64, moved: u64| {
        let mut words = SERVED;
        change(&mut words);
        match module(1, &words, 32, held, moved, &calls) {
            Ok(_) => "taken".to_owned(),
            Err(EmitError::Shape { why, .. }) => why.to_owned(),
            Err(EmitError::NoKernel { role, .. }) => format!("no kernel: {role:?}"),
            Err(why) => panic!("{why:?}"),
        }
    };
    assert_eq!(said(&|_| (), 32, 0), "taken");
    let form = "the codes are not in the order of the file (word form)";
    for other in [1, 2, u64::MAX] {
        assert_eq!(said(&|w| w[12] = other, 32, 0), form);
    }
    // 114 to 140 are held, and the operator takes the twelve above the shift.
    let scales = "scales that the kernel does not hold (word shift)";
    for (shift, says) in [
        (112, scales),
        (113, "taken"),
        (128, "taken"),
        (129, scales),
        (u64::MAX, scales),
    ] {
        assert_eq!(said(&|w| w[13] = shift, 32, 0), says, "{shift}");
    }
    let more = "no block, or more experts than there are";
    assert_eq!(said(&|w| w[9] = 225, 32, 0), more);
    assert_eq!(said(&|w| w[0] = 95, 32, 0), more);
    // Another layer than the arrays have.
    let ends = "the arrays end before this layer's experts";
    assert_eq!(said(&|_| (), 32, 1), ends);
    assert_eq!(said(&|_| (), 32, u64::MAX), ends);
    // Another limit, group or number of rows' choices, or the arrays of a stack: it is another
    // kernel, and none is served.
    let missing = "no kernel: ExpertsTiled";
    assert_eq!(said(&|w| w[4] = 9, 32, 0), missing);
    assert_eq!(said(&|w| w[6] = 64, 32, 0), missing);
    assert_eq!(said(&|w| w[1] = 5, 32, 0), missing);
    assert_eq!(said(&|_| (), 640, 32), missing);
    // The same words by plain operations: there are none.
    let none = module(1, &SERVED, 32, 32, 0, &plain()).expect_err("a refusal");
    assert!(matches!(none, EmitError::NoKernel { .. }), "{none:?}");
}
