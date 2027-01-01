//! Cosine and sine of a position times a frequency, over the positions and frequencies of
//! DeepSeek-V2-Lite and at the ends of what the form takes.
use super::super::turn::{turn_cos, turn_sin};
use super::{check, flat, result_of, rows, steps, BF16};
use crate::cases::{given, write_text};
use crate::emit::OperatorInput;
use crate::ir::Element::{Bf16, F32, I32, I64, U32};
use crate::why::EmitError;
use coral_plan_schema::rope::yarn_frequencies;

/// How many positions the model takes.
const POSITIONS: u64 = 163_840;

/// The limit, which `turn.rs` works out operation by operation.
const OFF: f64 = steps(4);

/// The model's 32 frequencies, f32: `yarn-frequency` with the words of its configuration.
fn frequencies() -> Vec<f64> {
    let words = [64, 10_000, 40, 32, 1, 4_096, 1];
    let table = yarn_frequencies(&words).expect("frequencies");
    let one = |bits: &u32| f64::from(f32::from_bits(*bits));
    table.entries.iter().map(one).collect()
}

/// `of` each position times each frequency. The product of the two is exact in f64: it has at most
/// 18 and 24 digits, or few by choice.
fn wanted(positions: &[f64], frequencies: &[f64], of: fn(f64) -> f64) -> Vec<f64> {
    let row = |p: &f64| -> Vec<f64> { frequencies.iter().map(|f| of(p * f)).collect() };
    positions.iter().flat_map(row).collect()
}

fn both(name: &str, positions: &[f64], frequencies: &[f64]) {
    let (rows_of, half) = (positions.len() as u64, frequencies.len() as u64);
    for (id, of) in [
        ("cos", f64::cos as fn(f64) -> f64),
        ("sin", f64::sin as fn(f64) -> f64),
    ] {
        for (integer, e) in [("i64", I64), ("i32", I32)] {
            let given = [rows(e, rows_of, positions), flat(F32, &[half], frequencies)];
            let want = wanted(positions, frequencies, of);
            let name = format!("turn-{id}-{name}-{integer}");
            check(
                &name,
                &format!("coral/turn-{id}"),
                &[1, half, 1],
                rows_of,
                &given,
                want,
                OFF,
            );
        }
    }
}

#[test]
fn angles_are_right_from_the_first_to_the_last_position() {
    let near: Vec<u64> = (0..64).collect();
    let far = POSITIONS - 64..POSITIONS;
    // Every 389th, a prime: 422 of them.
    let between = (64..POSITIONS - 64).step_by(389);
    let all = near.into_iter().chain(between).chain(far);
    let all: Vec<f64> = all.map(|p| p as f64).collect();
    let f = frequencies();
    assert_eq!((f.len(), f[0]), (32, 1.0));
    both("model", &all, &f);

    // What the case would say of three faults, each far past its limit.
    let far_off = |a: &[f64], b: &[f64]| {
        let off = |(a, b): (&f64, &f64)| (a - b).abs();
        a.iter().zip(b).map(off).fold(0.0, f64::max)
    };
    let cosines = wanted(&all, &f, f64::cos);
    let next: Vec<f64> = all.iter().map(|p| p + 1.0).collect();
    let rounded = |x: f64| f64::cos(f64::from(x as f32));
    for (what, faulty) in [
        ("sines for cosines", wanted(&all, &f, f64::sin)),
        ("the next position", wanted(&next, &f, f64::cos)),
        ("a product in f32", wanted(&all, &f, rounded)),
    ] {
        let most = far_off(&cosines, &faulty);
        assert!(most > 1000.0 * OFF, "{what}: {most}");
    }
}

#[test]
fn angles_are_right_at_the_ends_of_the_form() {
    // The largest position of an i32; and quarters of a turn, where the function changes: 355/113
    // is pi but for a 3.7 millionth.
    let last = f64::from(i32::MAX);
    both(
        "ends",
        &[0.0, 1.0, 355.0, 710.0, 65_535.0, 65_536.0, last - 1.0, last],
        &[
            0.0,
            1.0,
            0.5,
            0.25,
            0.125,
            1.75,
            1.984_375,
            0.000_030_517_578_125,
        ],
    );
}

#[test]
fn angles_have_two_places_an_item_and_a_stored_format() {
    let positions = [3.0, 163_839.0, 77.0, 4_096.0];
    let f = frequencies();
    let given = [rows(I32, 2, &positions), flat(F32, &[32], &f)];
    let want = wanted(&positions, &f, f64::cos);
    let words = [2, 32, 0];
    check(
        "turn-places",
        "coral/turn-cos",
        &words,
        2,
        &given,
        want,
        BF16,
    );
}

#[test]
fn a_frequency_that_the_form_does_not_take_gives_no_number() {
    // Compared as bits: a wrong number would not have those of the NaN. The one between them stays
    // right: it is zero, whose cosine is exactly 1.
    let f = [2.0, -0.5, f64::INFINITY, f64::NAN, 0.0];
    let inputs = [given(I32, &[2, 1], [0.0, 9.0]), given(F32, &[5], f)];
    let none = f64::from(0x7FC0_0000);
    let one = f64::from(1.0_f32.to_bits());
    let want = [none, none, none, none, one].repeat(2);
    crate::cases::on_one_chip("turn-unknown", &inputs, &[want], 0.0, |b, v| {
        let made = turn_cos(
            b,
            &[1, 5, 1],
            2,
            &[OperatorInput::Rows(v[0]), OperatorInput::Flat(v[1])],
        )?;
        Ok(vec![b.bits_as(made, U32)?])
    });
}

#[test]
fn angles_that_do_not_fit_are_refused() {
    let made = |words: &[u64], inputs: &[_]| result_of("coral/turn-sin", words, 2, inputs);
    let (at, f) = ((I32, Ok(&[2, 1][..])), (F32, Err(&[3][..])));
    assert!(made(&[1, 3, 0], &[at, f]).is_ok());
    for (what, words, inputs) in [
        ("positions that are floats", [1, 3, 0], [(F32, at.1), f]),
        (
            "frequencies of another format",
            [1, 3, 0],
            [at, (Bf16, f.1)],
        ),
        (
            "frequencies an item",
            [1, 3, 0],
            [at, (F32, Ok(&[2, 3][..]))],
        ),
        ("a frequency too few", [1, 4, 0], [at, f]),
        ("a format that is none", [1, 3, 2], [at, f]),
    ] {
        let made = made(&words, &inputs);
        assert!(
            matches!(made, Err(EmitError::Shape { .. })),
            "{what}: {made:?}"
        );
    }
}

/// The programs that `tests/run/angles.py` runs over all positions, on a chip too: cosine and sine
/// in one, as a step of the model has them, with positions in i64 as its contract has them.
#[test]
fn angles_have_a_text_at_the_sizes_of_a_step() {
    for rows in [32, 512] {
        let inputs = [given(I64, &[rows, 1], vec![]), given(F32, &[32], vec![])];
        let mut b = crate::cases::builder(1, &inputs);
        let of = [
            OperatorInput::Rows(crate::ir::Val(0)),
            OperatorInput::Flat(crate::ir::Val(1)),
        ];
        let made = [turn_cos, turn_sin].map(|f| f(&mut b, &[1, 32, 1], rows, &of).expect("fits"));
        let module = crate::cases::finish(b, made.to_vec());
        write_text(&format!("text-turn-{rows}"), &module);
    }
}
