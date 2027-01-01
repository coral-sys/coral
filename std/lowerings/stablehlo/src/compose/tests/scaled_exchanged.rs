//! **Two weights of one shape whose scales stand in each other's place in the arguments' order, on
//! one chip alone.** The start of a server takes such a plan, rightly: every byte is there, on its
//! chip and of its type, and which parameter of the text is which array is not its question. So
//! the check of the text has to refuse it, by the node of that chip, and does so by the buffer
//! that the argument points into, or, where both arrays lie in one buffer, by the byte.
use super::by_hand::{plain, Hand};
use super::scaled::{view, Lies, GROUP, ROWS};
use crate::checked::unit::Unchecked;
use crate::ir::Element::{Bf16, F32, F8E4M3Fn};
use coral_plan_schema::data::ArgWire;
use coral_plan_schema::ids::BufferIxWire;

const CHIPS: usize = 4;
/// The chip whose arguments are exchanged.
const THIS: usize = 3;
/// The rows of the step.
const STEP: usize = 3;
/// A weight: outputs and inputs, three blocks each way.
const SIZE: [usize; 2] = [3 * ROWS, 3 * GROUP];
const BLOCKS: [usize; 2] = [3, 3];
/// The bytes of a weight's scales.
const SCALES: usize = 4 * BLOCKS[0] * BLOCKS[1];

/// On each chip its own row times two weights of its own; and the buffers of the scales, weight by
/// weight and chip by chip. Node and port of weight `w` on chip `c` are the `w * CHIPS + c`-th.
fn two_products() -> (Hand, [[BufferIxWire; CHIPS]; 2]) {
    let long = |n: [usize; 2]| n.map(|n| n as u64);
    let [o, i] = SIZE;
    let mut h = Hand::new(STEP as i64, 0);
    let x = [(); CHIPS].map(|()| h.array(Bf16, &long([STEP, i])));
    let codes = [0; 2].map(|_| [(); CHIPS].map(|()| h.array(F8E4M3Fn, &long(SIZE))));
    let scales = [0; 2].map(|_| [(); CHIPS].map(|()| h.array(F32, &long(BLOCKS))));
    let y = [0; 2].map(|_| [(); CHIPS].map(|()| h.array(F32, &long([STEP, o]))));
    for w in 0..2 {
        for c in 0..CHIPS {
            for array in [x[c], codes[w][c], scales[w][c], y[w][c]] {
                h.on_chip(array.0 as usize, c);
            }
            let lies = Lies {
                codes: codes[w][c],
                scales: scales[w][c],
                size: SIZE,
                blocks: BLOCKS,
            };
            let seen = view(&h, lies, F32);
            let weight = h.port(seen);
            let row = h.row(x[c], Bf16, i as i64);
            let words = [1, o as u64, i as u64, 1];
            let made = h.node("coral/matmul", &words, &[row, weight], o as i64);
            h.store(y[w][c], F32, o as i64, made);
        }
    }
    (h, scales)
}

/// The same contract, but on each chip the second weight's scales lie behind the first's in one
/// buffer, for the launch's pointers and for the ports.
fn in_one_buffer(h: &Hand, scales: &[[BufferIxWire; CHIPS]; 2]) -> Hand {
    let mut one = h.clone();
    for c in 0..CHIPS {
        one.launch().args[scales[1][c].0 as usize] = ArgWire::Ptr {
            buffer: scales[0][c],
            offset: plain(SCALES as i64, &[]),
        };
    }
    let ports = one.contract.inputs.iter_mut();
    let of_second = ports.filter(|p| p.view.cells.len() == 2).skip(CHIPS);
    for (c, port) in of_second.enumerate() {
        let cell = &mut port.view.cells[1];
        assert_eq!(cell.buffer, scales[1][c]);
        cell.buffer = scales[0][c];
        cell.offset.linear.constant = SCALES as i64;
    }
    one
}

/// The scales' two arguments of that chip in each other's place.
fn exchanged(h: &Hand, scales: &[[BufferIxWire; CHIPS]; 2]) -> Hand {
    let mut other = h.clone();
    let [a, b] = [0, 1].map(|w| scales[w][THIS].0 as usize);
    other.launch().args.swap(a, b);
    assert_ne!(other.contract, h.contract);
    other
}

/// Both products of that chip, and no other, for this reason.
fn both(why: &'static str) -> Vec<Unchecked> {
    [0, 1]
        .map(|w| Unchecked::Node(w * CHIPS + THIS, why))
        .to_vec()
}

#[test]
fn scales_exchanged_on_one_chip_between_two_buffers_are_refused() {
    let (h, scales) = two_products();
    assert_eq!(h.checked(&h, CHIPS as u64), vec![]);
    let wrong = exchanged(&h, &scales);
    let why = "codes or scales of another buffer than the port's";
    assert_eq!(h.checked(&wrong, CHIPS as u64), both(why));
}

#[test]
fn scales_exchanged_on_one_chip_inside_one_buffer_are_refused() {
    let (h, scales) = two_products();
    let one = in_one_buffer(&h, &scales);
    assert_eq!(h.checked(&one, CHIPS as u64), vec![]);
    let wrong = exchanged(&one, &scales);
    let why = "another view than that of a weight in blocks, each with its scale";
    assert_eq!(h.checked(&wrong, CHIPS as u64), both(why));
}
