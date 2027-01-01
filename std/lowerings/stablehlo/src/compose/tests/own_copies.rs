//! A float that each chip computes for itself out of what all chips have, as Gemma scales its
//! embedding. The plan has a node of it for each chip, and the text writes it once. **No chip may
//! read another's**: the two may differ in their last digits (`xla-equal-copies`).
use super::by_hand::Hand;
use crate::checked::unit::Unchecked;
use crate::ir::Element::{Bf16, U16};
use coral_plan_schema::data::OperandWire;

const CHIPS: usize = 8;
/// The numbers of a row.
const ROW: i64 = 4;
/// The sum's node, behind each chip's own part.
const SUM: usize = CHIPS;
/// What the check says of a chip that reads another's copy.
const ANOTHERS: &str = "an operand that another chip has";
/// And of a chip that leaves another's copy in its array.
const ANOTHERS_LEFT: &str = "an output of a value that another chip has";

/// Each chip gives its part to a sum, scales the sum and adds its part: `scales` nodes scale it,
/// of which chip `c` reads number `c`, or the last where there are fewer.
fn scaled_by(scales: usize) -> Hand {
    let mut h = Hand::new(3, 0);
    let n = ROW as u64;
    let [given, kept] = [0; 2].map(|_| [(); CHIPS].map(|()| h.array(U16, &[3, n])));
    let mut parts = vec![];
    for chip in 0..CHIPS {
        h.on_chip(given[chip].0 as usize, chip);
        h.on_chip(kept[chip].0 as usize, chip);
        let x = h.row(given[chip], Bf16, ROW);
        parts.push(h.node("coral/gated-silu", &[n, 0], &[x.clone(), x], ROW));
    }
    let sum = h.node("coral/add", &[n, CHIPS as u64, 0], &parts, ROW);
    let own: Vec<OperandWire> = (0..scales)
        .map(|_| {
            h.node(
                "coral/scale",
                &[n, 147, 2, 0],
                std::slice::from_ref(&sum),
                ROW,
            )
        })
        .collect();
    for (chip, part) in parts.into_iter().enumerate() {
        let scaled = own[chip.min(scales - 1)].clone();
        let made = h.node("coral/add", &[n, 2, 0], &[scaled, part], ROW);
        h.store(kept[chip], Bf16, ROW, made);
    }
    h
}

/// Every chip reads its own copy: the text has one multiplication by the scale, and is right.
#[test]
fn each_chip_reads_its_own_copy_of_a_float() {
    let h = scaled_by(CHIPS);
    assert_eq!(h.checked(&h, CHIPS as u64), vec![]);
}

/// Planted: the plan has the scaled sum once, and all chips read it.
#[test]
fn one_float_that_all_chips_compute_is_refused() {
    let h = scaled_by(1);
    let of_the_others = SUM + 3..SUM + 2 + CHIPS;
    let wanted: Vec<_> = of_the_others
        .map(|b| Unchecked::Node(b, ANOTHERS))
        .collect();
    assert_eq!(wanted.len(), CHIPS - 1);
    assert_eq!(h.checked(&h, CHIPS as u64), wanted);
}

/// Planted: chip 3 reads the copy of chip 5, in the contract alone, and in the unit that the text
/// is made of too.
#[test]
fn a_chip_that_reads_anothers_copy_is_refused() {
    let right = scaled_by(CHIPS);
    let mut wrong = right.clone();
    let its = SUM + 1 + CHIPS + 3;
    wrong.contract.body[its].args[0] = OperandWire::Body((SUM + 1 + 5) as u64);
    let wanted = vec![Unchecked::Node(its, ANOTHERS)];
    assert_eq!(right.checked(&wrong, CHIPS as u64), wanted);
    assert_eq!(wrong.checked(&wrong, CHIPS as u64), wanted);
}

/// The sum of the chips' parts, scaled twice and left in an array of each chip, which no node reads
/// behind it, as the rows behind the last layer of a step without a head: `copies` nodes of each
/// scaling, of which chip `c` leaves number `c`, or the last where there are fewer.
fn left_by(copies: usize) -> Hand {
    let mut h = Hand::new(3, 0);
    let n = ROW as u64;
    let [given, kept] = [0; 2].map(|_| [(); CHIPS].map(|()| h.array(U16, &[3, n])));
    let mut parts = vec![];
    for chip in 0..CHIPS {
        h.on_chip(given[chip].0 as usize, chip);
        h.on_chip(kept[chip].0 as usize, chip);
        let x = h.row(given[chip], Bf16, ROW);
        parts.push(h.node("coral/gated-silu", &[n, 0], &[x.clone(), x], ROW));
    }
    let sum = h.node("coral/add", &[n, CHIPS as u64, 0], &parts, ROW);
    let mut own = vec![];
    for _ in 0..copies {
        let once = h.node(
            "coral/scale",
            &[n, 147, 2, 0],
            std::slice::from_ref(&sum),
            ROW,
        );
        own.push(h.node("coral/scale", &[n, 5, 8, 0], &[once], ROW));
    }
    for (chip, to) in kept.into_iter().enumerate() {
        h.store(to, Bf16, ROW, own[chip.min(copies - 1)].clone());
    }
    h
}

/// **Every chip leaves its own copy**, which no node reads: the copies are the chips' all the same,
/// and what they are made of is too.
#[test]
fn each_chip_leaves_its_own_copy_of_a_float() {
    let h = left_by(CHIPS);
    assert_eq!(h.checked(&h, CHIPS as u64), vec![]);
}

/// Planted: the plan has the value once, and all chips leave it.
#[test]
fn one_float_that_all_chips_leave_is_refused() {
    let h = left_by(1);
    let wanted: Vec<_> = (1..CHIPS)
        .map(|o| Unchecked::Output(o, ANOTHERS_LEFT))
        .collect();
    assert_eq!(h.checked(&h, CHIPS as u64), wanted);
}

/// Planted: chip 3 leaves the copy of chip 5. In the contract alone it is refused there; where the
/// text is made of it too, the copy is chip 3's and chip 5 leaves another's.
#[test]
fn a_chip_that_leaves_anothers_copy_is_refused() {
    let right = left_by(CHIPS);
    let mut wrong = right.clone();
    wrong.contract.outputs[3].source = wrong.contract.outputs[5].source.clone();
    let of = |o: usize| vec![Unchecked::Output(o, ANOTHERS_LEFT)];
    assert_eq!(right.checked(&wrong, CHIPS as u64), of(3));
    assert_eq!(wrong.checked(&wrong, CHIPS as u64), of(5));
}
