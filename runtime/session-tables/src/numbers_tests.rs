//! Which numbers the ledger gives: the same one for equal bytes that it still has, and different
//! ones for other bytes, whatever their marks are.
use super::ValueNumbers;
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_spec::model::value::{TensorCodec, WordKindData};

fn value(bytes: &[u8]) -> TensorData {
    let codec = TensorCodec::Int(WordKindData::U8);
    TensorData {
        codec,
        shape: vec![bytes.len() as u64],
        bytes: bytes.to_vec(),
    }
}

/// 64 bytes, all 0 but the first, and eight from byte 32 on that cancel what the first one changed
/// in the mark.
fn alike(first: u8, back: [u8; 8]) -> TensorData {
    let mut bytes = [0; 64];
    bytes[0] = first;
    bytes[32..40].copy_from_slice(&back);
    value(&bytes)
}

fn five_of_one_mark() -> [TensorData; 5] {
    let five = [
        alike(0, [0; 8]),
        alike(1, [83, 2, 189, 34, 70, 134, 203, 161]),
        alike(2, [167, 247, 63, 68, 141, 15, 147, 71]),
        alike(3, [236, 201, 187, 103, 211, 181, 90, 229]),
        alike(4, [206, 203, 53, 150, 26, 59, 98, 139]),
    ];
    assert!(
        five.iter().all(|x| x.mark() == five[0].mark()),
        "the five have one mark"
    );
    five
}

fn numbers(of: &ValueNumbers, asked: &[&TensorData]) -> Vec<u32> {
    asked
        .iter()
        .map(|x| of.number(x).expect("a number").number())
        .collect()
}

/// **Values with one mark are told apart by their bytes**, and each is found again after the
/// others: a client that makes a value with another one's mark gets nothing from it.
#[test]
fn values_of_one_mark_have_numbers_of_their_own() {
    let [zero, one, two, ..] = five_of_one_mark();
    let of = ValueNumbers::new(100, 8);
    assert_eq!(numbers(&of, &[&zero, &one, &two]), [0, 1, 2]);
    assert_eq!(
        numbers(&of, &[&zero, &one, &two, &one, &zero]),
        [0, 1, 2, 1, 0]
    );
}

/// **At most four values with one mark are compared**: the first of five is not looked at after the
/// four others and gets another number, and the second is still found.
#[test]
fn no_more_than_four_of_one_mark_are_compared() {
    let [a, b, c, d, e] = five_of_one_mark();
    let of = ValueNumbers::new(100, 8);
    assert_eq!(numbers(&of, &[&a, &b, &c, &d, &e]), [0, 1, 2, 3, 4]);
    assert_eq!(numbers(&of, &[&b, &a, &a]), [1, 5, 5]);
}

/// Of the values that no request holds, the least recently asked for goes first; asked for again
/// after that, it gets another number.
#[test]
fn a_value_that_is_asked_for_again_stays() {
    let [a, b, c] = [1, 2, 3].map(|x| value(&[x; 40]));
    let of = ValueNumbers::new(100, 2);
    for x in [&a, &b, &a] {
        let n = of.number(x).expect("a number");
        of.kept(&n);
        of.over(&n);
    }
    // `b` makes room for `c`, since `a` was asked for after it.
    assert_eq!(numbers(&of, &[&c, &a, &b]), [2, 0, 3]);
}

/// **A value whose request is not over outlives an idle one, though it is the older of the two.**
/// With two requests it stays until both are over.
#[test]
fn a_value_of_a_live_request_outlives_an_idle_one() {
    let [a, b, c, d] = [1, 2, 3, 4].map(|x| value(&[x; 40]));
    let of = ValueNumbers::new(100, 2);
    let live = of.number(&a).expect("a number");
    of.kept(&live);
    of.kept(&live);
    let idle = of.number(&b).expect("a number");
    of.kept(&idle);
    of.over(&idle);
    assert_eq!(numbers(&of, &[&c]), [2]);
    of.over(&live);
    // One of its two requests goes on: `c` is dropped, and `a` is still known.
    assert_eq!(numbers(&of, &[&d, &a]), [3, 0]);
    of.over(&live);
    // `a` is as idle as `d` here, and `d` was asked for after it, so `a` goes.
    assert_eq!(numbers(&of, &[&d, &b, &a]), [3, 4, 5]);
}
