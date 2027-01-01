//! Neighbouring units over all chips as one: parts behind each other, in each the nodes of all
//! chips, with a sum over the chips in the middle that the next part reads.
use super::by_hand::{plain, Hand};
use super::ranks::{case, small};
use super::rows::{each_row, product};
use super::{bf16_bits, row};
use crate::ir::Element::{Bf16, I32, U16};
use crate::ir::{Module, Operation};
use coral_plan_schema::data::{ArgWire, OperandWire};
use coral_plan_schema::ids::BufferIxWire;

const CHIPS: usize = 8;
/// Rows of a step, rows that the table picks among, numbers of a row.
const ROWS: usize = 3;
const FROM: usize = 5;
const WIDTH: usize = 4;

/// The buffers, a list a role with one for each chip, and the nodes, by role and chip.
struct Step {
    h: Hand,
    first: Vec<BufferIxWire>,
    second: Vec<BufferIxWire>,
    pieces: Vec<OperandWire>,
    /// The first of the nodes that add, and of the products behind them.
    adds: usize,
    products: usize,
}

/// Three parts. The first picks each chip's rows of `x` by a table and multiplies them by the
/// chip's weight; the sum of all chips' pieces is every chip's. The second picks the chip's rows of
/// `kept` by the same table, for which it has a port of its own, adds the sum and stores the rows.
/// The third multiplies those rows, which it has from the second and not from memory, by the chip's
/// second weight; the parts side by side go to every chip.
fn step() -> Step {
    let n = |x: usize| x as u64;
    let mut h = Hand::new(ROWS as i64, 0);
    let table = h.array(I32, &[n(ROWS)]);
    let mut each = |element, shape: [usize; 2]| {
        let one = |chip| {
            let b = h.array(element, &shape.map(n));
            h.on_chip(b.0 as usize, chip);
            b
        };
        (0..CHIPS).map(one).collect::<Vec<_>>()
    };
    let x = each(U16, [FROM, WIDTH]);
    let first = each(Bf16, [WIDTH, WIDTH]);
    let kept = each(U16, [FROM, WIDTH]);
    let new = each(U16, [ROWS, WIDTH]);
    let second = each(Bf16, [WIDTH, WIDTH]);
    let out = each(Bf16, [ROWS, CHIPS * WIDTH]);

    let wide = WIDTH as i64;
    let words = [1, n(WIDTH), n(WIDTH), 0];
    let square = (WIDTH * WIDTH) as i64;
    let mut pieces = vec![];
    for chip in 0..CHIPS {
        let own = h.picked(x[chip], Bf16, wide, table, FROM as i64);
        let w = h.shared(first[chip], Bf16, 0, square);
        pieces.push(h.node("coral/matmul", &words, &[own, w], wide));
    }
    let sum = h.node("coral/add", &[n(WIDTH), n(CHIPS), 0], &pieces, wide);
    let adds = h.contract.body.len();
    let mut rows = vec![];
    for chip in 0..CHIPS {
        let own = h.picked(kept[chip], Bf16, wide, table, FROM as i64);
        let args = [own, sum.clone()];
        rows.push(h.node("coral/add", &[n(WIDTH), 2, 0], &args, wide));
        h.store(new[chip], Bf16, wide, rows[chip].clone());
    }
    let products = h.contract.body.len();
    let mut parts = vec![];
    for chip in 0..CHIPS {
        let w = h.shared(second[chip], Bf16, 0, square);
        parts.push(h.node("coral/matmul", &words, &[rows[chip].clone(), w], wide));
    }
    let widths = [vec![1], vec![n(WIDTH); CHIPS]].concat();
    let side_by_side = h.node("coral/concat", &widths, &parts, (CHIPS * WIDTH) as i64);
    for b in out {
        h.store(b, Bf16, (CHIPS * WIDTH) as i64, side_by_side.clone());
    }
    Step {
        h,
        first,
        second,
        pieces,
        adds,
        products,
    }
}

/// What the program is given, for each chip numbers of its own: `x`, the first weight, `kept`, the
/// second weight.
type Given = [Vec<Vec<f64>>; 4];

const PICKED: [usize; ROWS] = [4, 0, 2];

fn given() -> Given {
    let of = |n: usize, most, seed| (0..CHIPS).map(|c| small(n, most, seed + 3 * c)).collect();
    [
        of(FROM * WIDTH, 1, 1),
        of(WIDTH * WIDTH, 1, 2),
        of(FROM * WIDTH, 2, 3),
        of(WIDTH * WIDTH, 1, 4),
    ]
}

/// The numbers of all buffers: what is given, the rows that each chip stores and what all have in
/// the end. Without `summed` each chip adds its own piece alone.
fn numbers([x, first, kept, second]: &Given, summed: bool) -> Vec<Vec<f64>> {
    let picked = |of: &[f64]| each_row(ROWS, |t| row(of, WIDTH, PICKED[t]).to_vec());
    let rows_by = |x: &[f64], w: &[f64]| each_row(ROWS, |t| product(row(x, WIDTH, t), w));
    let pieces: Vec<Vec<f64>> = (x.iter().zip(first))
        .map(|(x, w)| rows_by(&picked(x), w))
        .collect();
    let sum = |i: usize| pieces.iter().map(|p| p[i]).sum::<f64>();
    let new = |chip: usize| -> Vec<f64> {
        let piece = |i: usize| if summed { sum(i) } else { pieces[chip][i] };
        let own = picked(&kept[chip]);
        own.iter().enumerate().map(|(i, k)| k + piece(i)).collect()
    };
    let new: Vec<Vec<f64>> = (0..CHIPS).map(new).collect();
    let parts: Vec<Vec<f64>> = (new.iter().zip(second))
        .map(|(x, w)| rows_by(x, w))
        .collect();
    let all = each_row(ROWS, |t| {
        let own = parts.iter().map(|p| row(p, WIDTH, t).to_vec());
        own.collect::<Vec<_>>().concat()
    });
    let bits = |x: &Vec<f64>| bf16_bits(x);
    let mut numbers = vec![PICKED.map(|t| t as f64).to_vec()];
    numbers.extend(x.iter().map(bits));
    numbers.extend(first.iter().cloned());
    numbers.extend(kept.iter().map(bits));
    numbers.extend(new.iter().map(bits));
    numbers.extend(second.iter().cloned());
    numbers.extend(vec![all; CHIPS]);
    numbers
}

fn count(module: &Module, of: fn(&Operation) -> bool) -> usize {
    module.steps.iter().filter(|s| of(&s.op)).count()
}

#[test]
fn a_sum_over_the_chips_goes_on_into_the_next_part() {
    let h = step().h;
    let module = h.on(CHIPS as u64).expect("one text");
    assert_eq!(
        count(&module, |o| matches!(o, Operation::DotGeneral { .. })),
        2
    );
    assert_eq!(
        count(&module, |o| matches!(o, Operation::AllReduce { .. })),
        1
    );
    assert_eq!(count(&module, |o| matches!(o, Operation::AllGather(_))), 1);
    // The table is one argument, though each part has its own ports on it. No array between two
    // parts is one.
    assert_eq!((module.inputs.len(), module.outputs.len()), (5, 2));
    let numbers = numbers(&given(), true);
    case("merged-ranks", &module, &numbers, 0.0);
}

/// If the second part read each chip's own piece in place of the sum, all chips would still do the
/// same, so that is a unit too: the numbers tell the two apart. On one chip alone it is refused.
#[test]
fn a_chips_own_piece_is_not_the_sum() {
    let right = numbers(&given(), true);
    let mut s = step();
    for chip in 0..CHIPS {
        s.h.contract.body[s.adds + chip].args[1] = s.pieces[chip].clone();
    }
    let module = s.h.on(CHIPS as u64).expect("one text");
    let wrong = numbers(&given(), false);
    let new = 1 + 3 * CHIPS;
    for chip in 0..CHIPS {
        assert_ne!(right[new + chip], wrong[new + chip], "chip {chip}");
    }
    assert_ne!(right.last(), wrong.last());
    case("merged-ranks-own-piece", &module, &wrong, 0.0);

    let mut s = step();
    s.h.contract.body[s.adds + 3].args[1] = s.pieces[3].clone();
    assert!(refused(&s.h).contains("do not all do the same"));
}

/// Why the chips cannot run `h` as one text.
fn refused(h: &Hand) -> String {
    format!("{:?}", h.on(CHIPS as u64).expect_err("a refusal"))
}

/// Between two parts each chip's value goes to the same chip's part, with the same chip's weight.
#[test]
fn what_goes_to_another_chips_part_is_refused() {
    let across = "over the values of several chips";
    // The rows that chip 3 made go to chip 4's product.
    let mut s = step();
    s.h.contract.body[s.products + 4].args[0] = OperandWire::Body(s.adds as u64 + 3);
    assert!(refused(&s.h).contains(across));
    // Chips 2 and 5 have each other's weight, of the second part and of the first.
    for weights in [step().second, step().first] {
        let mut s = step();
        s.h.on_chip(weights[2].0 as usize, 5);
        s.h.on_chip(weights[5].0 as usize, 2);
        assert!(refused(&s.h).contains(across));
    }
    // Both operands of two products change places: each product is right, and the parts are joined
    // in another order.
    let mut s = step();
    s.h.contract.body.swap(s.products + 2, s.products + 5);
    assert!(refused(&s.h).contains("in the chips' order"));
    // One chip has the weights of its two parts the other way round.
    let mut s = step();
    let ports = [&s.first[6], &s.second[6]].map(|b| {
        let reads = |p: &coral_plan_schema::data::PortWire| p.view.cells[0].buffer == *b;
        s.h.contract.inputs.iter().position(reads).expect("a port")
    });
    s.h.contract.inputs.swap(ports[0], ports[1]);
    assert!(refused(&s.h).contains("do not all do the same"));
}

/// A row that is no number, on one chip in the middle of the unit or on all from the first part on:
/// every other row has the bits that it has without it, and so has what the other chips add to the
/// sick one.
#[test]
fn a_sick_row_changes_no_other_row() {
    let module = step().h.on(CHIPS as u64).expect("one text");
    let healthy = numbers(&given(), true);
    let sick = 1;
    let nan = f64::from(0x7fc0);
    // `x` is in the sum, so that all chips have the row sick; `kept` is chip 3's alone, and so are
    // its rows.
    let (x, kept, new) = (1, 1 + 2 * CHIPS, 1 + 3 * CHIPS);
    // No one asks for a number that a NaN is in.
    let nobody = |of: &mut Vec<f64>, from: usize, many: usize| of[from..from + many].fill(f64::NAN);
    let long = CHIPS * WIDTH;
    for (name, first, on) in [("all", x, 0..CHIPS), ("one", kept, 3..4)] {
        let mut numbers = healthy.clone();
        let at = PICKED[sick] * WIDTH;
        numbers[first + 3][at..at + WIDTH].fill(nan);
        for all in numbers.iter_mut().rev().take(CHIPS) {
            nobody(all, sick * long + on.start * WIDTH, on.len() * WIDTH);
        }
        for chip in on {
            nobody(&mut numbers[new + chip], sick * WIDTH, WIDTH);
        }
        case(&format!("merged-ranks-sick-{name}"), &module, &numbers, 0.0);
    }
}

/// A merged launch names each pointer once and keeps every number at its place: a pointer behind a
/// number has the slot that it stands at.
#[test]
fn a_number_between_the_pointers_keeps_its_place() {
    let s = step();
    let plain_launch = s.h.on(CHIPS as u64).expect("one text");
    let mut h = s.h;
    let behind = h.launch().args.len() - 2 * CHIPS;
    let number = ArgWire::Scalar {
        value: plain(7, &[]),
        width: 4,
    };
    h.launch().args.insert(behind, number);
    let module = h.on(CHIPS as u64).expect("one text");
    let slots = |m: &Module| m.takes.iter().map(|t| t.slot).collect::<Vec<_>>();
    let moved = |slot: &u32| slot + u32::from(*slot as usize >= behind);
    let wanted: Vec<u32> = slots(&plain_launch).iter().map(moved).collect();
    assert_eq!(slots(&module), wanted);
    assert_eq!(module.steps.len(), plain_launch.steps.len());
}
