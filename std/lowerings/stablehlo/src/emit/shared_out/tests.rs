//! The sum by owners against the sum of the parts, and what it refuses.
use super::*;
use crate::cases::{builder, finish, given, write_case};
use crate::ir::Element::Bf16;

const CHIPS: usize = 4;
const N: usize = 3;

/// What chip `chip` has, in eighths, so that every sum is a bf16 number.
fn part(chip: usize, rows: usize) -> Vec<f64> {
    (0..rows * N)
        .map(|i| ((i * 7 + chip * 5) % 17) as f64 / 8.0 - 1.0)
        .collect()
}

/// Every chip has every row of the sum, in the rows' order.
#[test]
fn each_row_is_added_up_by_its_owner() {
    let rows = 8;
    let parts: Vec<Vec<f64>> = (0..CHIPS).map(|chip| part(chip, rows)).collect();
    let shape = [rows as u64, N as u64];
    let mut b = builder(CHIPS as u64, &[given(Bf16, &shape, parts[0].clone())]);
    let made = sum(&mut b, &[N as u64, CHIPS as u64, 0], rows as u64, Val(0)).expect("fits");
    assert_eq!(b.shape(made.own), [2, N as u64]);
    let wanted: Vec<f64> = (0..rows * N)
        .map(|i| parts.iter().map(|p| p[i]).sum())
        .collect();
    write_case(
        "sum-by-owners-4",
        &finish(b, vec![made.all]),
        &[parts],
        &[vec![wanted; CHIPS]],
        0.0,
    );
}

/// Six rows on four chips: no chip is the one owner of a row, so a second one would make it again.
#[test]
fn a_row_that_a_second_chip_would_make_again_is_refused() {
    let b = &mut builder(CHIPS as u64, &[given(Bf16, &[6, N as u64], part(0, 6))]);
    match sum(b, &[N as u64, CHIPS as u64, 0], 6, Val(0)) {
        Err(EmitError::Shape { why, .. }) => assert!(why.contains("a second chip"), "{why}"),
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("it is made"),
    }
}

/// Each chip adds two operands for its own rows, and every chip has the sums of all.
#[test]
fn an_operator_of_a_chip_s_own_rows_gives_all_of_them() {
    let rows = 8;
    let (x, y) = (part(0, rows), part(1, rows));
    let shape = [rows as u64, N as u64];
    let mut b = builder(
        CHIPS as u64,
        &[
            given(Bf16, &shape, x.clone()),
            given(Bf16, &shape, y.clone()),
        ],
    );
    let inputs = [0, 1].map(|v| {
        let both = own_rows_of(&mut b, Val(v), rows as u64).expect("fits");
        assert_eq!(b.shape(both.own), [2, N as u64]);
        SharedInput::Rows(both)
    });
    let words = [N as u64, 2, 0];
    let made = operator(&mut b, ProvedOperator::Add, &words, rows as u64, &inputs).expect("fits");
    let wanted: Vec<f64> = x.iter().zip(&y).map(|(a, b)| a + b).collect();
    write_case(
        "add-by-owners-4",
        &finish(b, vec![made.all]),
        &[vec![x; CHIPS], vec![y; CHIPS]],
        &[vec![wanted; CHIPS]],
        0.0,
    );
}

/// Each chip multiplies its own rows by a weight that is one for all rows.
#[test]
fn a_weight_goes_whole_to_every_chip_s_own_rows() {
    let rows = 8;
    let x = part(0, rows);
    let weight = [1.0, 2.0, 0.0, -1.0, 0.0, 4.0];
    let mut b = builder(
        CHIPS as u64,
        &[
            given(Bf16, &[rows as u64, N as u64], x.clone()),
            given(Bf16, &[2, N as u64], weight.to_vec()),
        ],
    );
    let both = own_rows_of(&mut b, Val(0), rows as u64).expect("fits");
    let inputs = [SharedInput::Rows(both), SharedInput::Flat(Val(1))];
    let words = [1, 2, N as u64, 0];
    let made =
        operator(&mut b, ProvedOperator::Matmul, &words, rows as u64, &inputs).expect("fits");
    let wanted: Vec<f64> = x
        .chunks(N)
        .flat_map(|row| {
            weight
                .chunks(N)
                .map(|w| row.iter().zip(w).map(|(a, b)| a * b).sum())
        })
        .collect();
    write_case(
        "product-by-owners-4",
        &finish(b, vec![made.all]),
        &[vec![x; CHIPS], vec![weight.to_vec(); CHIPS]],
        &[vec![wanted; CHIPS]],
        0.0,
    );
}

/// A pair that no note of this module says to be one value is no operand.
#[test]
fn a_pair_of_which_no_note_tells_is_refused() {
    let shape = [8, N as u64];
    let b = &mut builder(CHIPS as u64, &[given(Bf16, &shape, part(0, 8))]);
    let both = own_rows_of(b, Val(0), 8).expect("fits");
    let other = Shared {
        own: both.all,
        ..both
    };
    let words = [N as u64, 1, 0];
    match operator(
        b,
        ProvedOperator::Add,
        &words,
        8,
        &[SharedInput::Rows(other)],
    ) {
        Err(EmitError::Shape { why, .. }) => assert!(why.contains("no note"), "{why}"),
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("it is made"),
    }
}
