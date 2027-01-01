//! Arrays that lie side by side in one buffer.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand};
use super::{any_bits, case, row};
use crate::ir::Element::{Bf16, I32, U16};
use crate::layout::ArrayAt;
use crate::why::EmitError;
use coral_plan_schema::data::{ArgWire, WordKindWire};
use coral_plan_schema::ids::BufferIxWire;

/// The pick of [`super::rows`], whose words lie from byte `at` of a block on, behind another table.
fn pick_from(at: i64) -> Hand {
    let mut h = Hand::new(3, 0);
    let (words, x) = (h.array(I32, &[3]), h.array(U16, &[5, 4]));
    let y = h.array(U16, &[3, 4]);
    let found = h.picked(x, Bf16, 4, words, 5);
    h.store(y, Bf16, 4, found);
    if at > 0 {
        h.arrays.arrays[0].offset = at as u64;
        let before = ArrayAt {
            offset: 0,
            ..h.arrays.arrays[0].clone()
        };
        h.arrays.arrays.push(before);
    }
    if let ArgWire::Ptr { offset, .. } = &mut h.launch().args[0] {
        offset.linear.constant = at;
    }
    let own = word(words, WordKindWire::I32, at / 4, &[(1, dim(0))]);
    let view = &mut h.contract.inputs[0].view;
    view.cells[0].offset.words[0].1 = own.clone();
    view.guards = vec![sum(0, &[], &[(1, own.clone())]), sum(4, &[], &[(-1, own)])];
    h
}

/// Where a table stands is neither in the text nor in what the program takes.
#[test]
fn a_table_at_another_place_gives_the_same_program() {
    let first = pick_from(0).module().expect("a pick");
    for at in [12, 64, 4096] {
        let module = pick_from(at).module().expect("a pick from a block");
        assert_eq!(module.text(), first.text());
        assert_eq!((&module.takes, &module.gives), (&first.takes, &first.gives));
    }
    let x = any_bits(20);
    let y = [4, 1, 2].iter().flat_map(|t| row(&x, 4, *t).to_vec());
    let y = y.collect();
    let module = pick_from(64).module().expect("a pick from a block");
    case(
        "unit-picked-from-a-block",
        &module,
        &[vec![4.0, 1.0, 2.0], x],
        &[y],
        0.0,
    );
}

#[test]
fn an_array_that_is_not_where_the_pointer_is_is_refused() {
    let refused = |h: &Hand| h.module().expect_err("a refusal");
    let pointer = |change: i64| {
        let mut h = pick_from(64);
        if let ArgWire::Ptr { offset, .. } = &mut h.launch().args[0] {
            offset.linear.constant += change;
        }
        h
    };
    for change in [-4, 4] {
        let why = format!("{:?}", refused(&pointer(change)));
        assert!(why.contains("an array's first byte"), "{why}");
    }
    // To the table before it: then the launch has none to the port's own.
    assert!(matches!(
        refused(&pointer(-64)),
        EmitError::View { buffer: 0, why, .. } if why.contains("no pointer to it")
    ));
    // A place that a step's counts move.
    let mut h = pick_from(64);
    if let ArgWire::Ptr { offset, .. } = &mut h.launch().args[0] {
        offset.linear = linear(64, &[(4, super::by_hand::LIVE)]);
    }
    assert!(format!("{:?}", refused(&h)).contains("an array's first byte"));
    // Two arrays of one byte.
    let mut h = pick_from(64);
    h.arrays.arrays[3].offset = 56;
    assert_eq!(refused(&h), EmitError::NoArray(0));
    // No array where the pointer is.
    let mut h = pick_from(64);
    h.arrays.arrays[0].buffer = BufferIxWire(77);
    assert!(format!("{:?}", refused(&h)).contains("an array's first byte"));
}
