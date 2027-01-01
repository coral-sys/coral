//! Neighbouring units as one: a value that a later part reads is a node of the body and stands in
//! no array.
use super::attention::{attend, attended_step};
use super::by_hand::{plain, Hand};
use super::rows::{each_row, product, ONCE};
use super::stores::{store_pairs, Order};
use super::{any_bits, bf16_bits, case, row};
use crate::ir::Element::{Bf16, I64, U16};
use crate::ir::Operation;
use coral_plan_schema::data::{ArgWire, OperandWire};
use coral_plan_schema::program::ProgramResultWire;

/// From the attention of one layer to the store of the next: the unit reads the pool of the one and
/// writes that of the other, by keys and values that it has just made. The first is lent, the
/// second given for good.
#[test]
fn a_unit_attends_over_one_pool_and_stores_into_the_next() {
    let mut h = attend(false);
    let next = h.array(U16, &[4, 4, 2, 2, 3]);
    let (key, value) = (h.array(Bf16, &[6, 12]), h.array(Bf16, &[6, 12]));
    let slots = h.array(I64, &[4]);
    let query = OperandWire::Input(0);
    let sources = [key, value].map(|w| {
        let w = h.shared(w, Bf16, 0, 72);
        h.node("coral/matmul", &[1, 6, 12, 0], &[query.clone(), w], 6)
    });
    store_pairs(&mut h, next, slots, sources, Order::Runs);
    let module = h.module().expect("one program");
    let into: Vec<_> = module.gives.iter().map(|g| g.into).collect();
    assert_eq!(
        into,
        [ProgramResultWire::Fresh(5), ProgramResultWire::InPlace(5)]
    );
    let donated: Vec<u32> = (module.takes.iter())
        .filter(|t| t.donated)
        .map(|t| t.slot)
        .collect();
    assert_eq!(donated, [6]);

    let (mut inputs, out) = attended_step();
    // Two ones a row, so that every key and value is a number that bf16 has: they are compared bit
    // by bit.
    let weight = |by: usize| {
        let one = move |i: usize| i % 12 == i / 12 + by || i % 12 == (i / 12 + by + 4) % 12;
        (0..72)
            .map(|i| f64::from(u8::from(one(i))))
            .collect::<Vec<f64>>()
    };
    let (key, value) = (weight(0), weight(6));
    let made = |w: &[f64]| bf16_bits(&each_row(4, |t| product(row(&inputs[0], 12, t), w)));
    let (keys, values) = (made(&key), made(&value));
    let slots = [7, 0, -1, 14];
    let old = any_bits(4 * 4 * 12);
    let mut new = old.clone();
    for (t, slot) in (0..).zip(slots) {
        let Ok(slot) = usize::try_from(slot) else {
            continue;
        };
        new[slot * 12..slot * 12 + 6].copy_from_slice(row(&keys, 6, t));
        new[slot * 12 + 6..slot * 12 + 12].copy_from_slice(row(&values, 6, t));
    }
    let slots = slots.map(f64::from).to_vec();
    inputs.extend([old, key, value, slots]);
    // One limit a case, and a NaN is not compared: the attention near its numbers, the pool at its
    // very bits.
    let nothing = |x: &[f64]| vec![f64::NAN; x.len()];
    case(
        "unit-attend-and-keep-attended",
        &module,
        &inputs,
        &[out.clone(), nothing(&new)],
        ONCE,
    );
    case(
        "unit-attend-and-keep-kept",
        &module,
        &inputs,
        &[nothing(&out), new],
        0.0,
    );
}

/// Two turns by one row of cosines and one of sines. With `twice` each part of the unit has its own
/// ports and pointers, as a merge lays its parts one behind the other; else they are named once.
fn two_turns(twice: bool) -> Hand {
    let mut h = Hand::new(3, 0);
    let rows = [0; 4].map(|_| h.array(U16, &[3, 4]));
    let [x, z, cos, sin] = rows;
    let (y, w) = (h.array(U16, &[3, 4]), h.array(U16, &[3, 4]));
    let angles = |h: &mut Hand| [cos, sin].map(|a| h.row(a, Bf16, 4));
    let one = angles(&mut h);
    for (part, (from, to)) in [(x, y), (z, w)].into_iter().enumerate() {
        let [cos, sin] = if twice && part == 1 {
            for buffer in [cos, sin, from] {
                let offset = plain(0, &[]);
                h.launch().args.push(ArgWire::Ptr { buffer, offset });
            }
            let write = h.contract.events[0].writes[0].clone();
            h.event().writes.push(write);
            angles(&mut h)
        } else {
            one.clone()
        };
        let row = h.row(from, Bf16, 4);
        let turned = h.node("coral/rotate", &[1, 1, 4, 0], &[row, cos, sin], 4);
        h.store(to, Bf16, 4, turned);
    }
    h
}

/// The text does not depend on how a merge lists what its parts read: one array is one argument,
/// read once and cast once.
#[test]
fn an_array_that_two_parts_read_is_read_once() {
    let (once, twice) = (two_turns(false), two_turns(true));
    assert!(twice.contract.inputs.len() == 6 && once.contract.inputs.len() == 4);
    let [once, twice] = [once, twice].map(|h| h.module().expect("two turns"));
    assert_eq!(once.text(), twice.text());
    assert_eq!((&once.takes, &once.gives), (&twice.takes, &twice.gives));
    let casts = |s: &&crate::ir::Instruction| s.op == Operation::BitcastConvert;
    // Four arrays that are read and two that are left.
    assert_eq!(twice.steps.iter().filter(casts).count(), 6);
}
