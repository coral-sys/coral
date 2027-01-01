//! `coral/grouped-matmul` of one group whose weight lies as codes with a scale for each block: its
//! numbers, and what the check says of it, nothing of the right one and of each wrong one the fault
//! by its name. The faults are planted in the contract that the text is held against.
use super::super::view::linear;
use super::by_hand::{dim, plain, Hand};
use super::rows::ONCE;
use super::scaled::{codes, of_code, view, wanted, Lies, GROUP, ROWS};
use super::{case, numbers};
use crate::ir::Element::{self, Bf16, F32, F8E4M3Fn, U8};
use coral_plan_schema::data::ViewWire;

/// The weight: outputs and inputs, three blocks each way.
const SIZE: [usize; 2] = [3 * ROWS, 3 * GROUP];
/// The rows of the step.
const STEP: usize = 3;

/// The operator over codes and scales. `groups` is its first word; the weight has all groups'
/// outputs, its codes in an array of `element`.
fn grouped(groups: u64, element: Element) -> Hand {
    let [o, i] = SIZE;
    let long = |a: usize, b: usize| [a as u64, b as u64];
    let mut h = Hand::new(STEP as i64, 0);
    let x = h.array(Bf16, &long(STEP, i * groups as usize));
    let l = Lies {
        codes: h.array(element, &long(o, i)),
        scales: h.array(F32, &long(o / ROWS, i / GROUP)),
        size: SIZE,
        blocks: [o / ROWS, i / GROUP],
    };
    let y = h.array(F32, &long(STEP, o));
    let seen = view(&h, l, F32);
    let weight = h.port(seen);
    let row = h.row(x, Bf16, (i * groups as usize) as i64);
    let words = [groups, o as u64 / groups, i as u64, 1];
    let made = h.node("coral/grouped-matmul", &words, &[row, weight], o as i64);
    h.store(y, F32, o as i64, made);
    h
}

#[test]
fn one_group_over_codes_and_scales_is_the_product() {
    let (x, c) = (numbers(STEP * SIZE[1], 1), codes(SIZE[0] * SIZE[1]));
    // Nine blocks, each with an exponent of its own.
    let scales: Vec<f64> = [0, -7, 4, -9, -2, 2, -5, 1, -11]
        .iter()
        .map(|e| 2f64.powi(*e))
        .collect();
    let y = wanted(&x, SIZE, &c, &scales);
    let codes: Vec<f64> = c.iter().map(|c| of_code(*c)).collect();
    let module = grouped(1, F8E4M3Fn).module().expect("a product");
    case(
        "scaled-grouped-matmul",
        &module,
        &[x, codes, scales],
        &[y],
        ONCE,
    );
}

/// What the check says of the text against the contract that `planted` makes of its own.
fn said(planted: impl FnOnce(&mut ViewWire)) -> String {
    told(|asked| planted(weights_view(asked)))
}

/// The same where more than the view may be changed.
fn told(planted: impl FnOnce(&mut Hand)) -> String {
    let h = grouped(1, F8E4M3Fn);
    let mut asked = h.clone();
    planted(&mut asked);
    format!("{:?}", h.checked(&asked, 1))
}

/// The view of the weight's port, the one of two cells.
fn weights_view(h: &mut Hand) -> &mut ViewWire {
    let ports = h.contract.inputs.iter_mut();
    let mut of_weight = ports.filter(|p| p.view.cells.len() == 2);
    &mut of_weight.next().expect("the weight's port").view
}

#[test]
fn the_check_takes_one_group_and_refuses_another_scale() {
    assert_eq!(said(|_| {}), "[]");
    let box_of = "another view than that of a weight in blocks, each with its scale";
    // The scale of the next block of inputs, and of the next block of outputs.
    for (at, why) in [(4, box_of), (4 * 3, box_of)] {
        let all = said(|v| v.cells[1].offset.linear.constant = at);
        assert!(all.contains(why), "{at}: {all}");
    }
    // The code before.
    let before = said(|v| v.cells[0].offset.linear.constant = 1);
    assert!(before.contains(box_of), "{before}");
    // The two arrays exchanged.
    let exchanged = said(|v| {
        let codes = v.cells[0].buffer;
        v.cells[0].buffer = v.cells[1].buffer;
        v.cells[1].buffer = codes;
    });
    let why = "codes or scales of another buffer than the port's";
    assert!(exchanged.contains(why), "{exchanged}");
    // The codes alone, as if they were the weight: the port is then no weight in blocks, and the
    // value that the text multiplies by is no array of the launch.
    let alone = said(|v| {
        v.cells.truncate(1);
        v.cells[0].offset = plain(0, &[]);
    });
    assert_ne!(alone, "[]");
}

/// What is refused of any operator's weight of codes and scales, and nothing else shows. The
/// emitter refuses codes as plain bytes; the check refuses scales in another array of the launch,
/// as another chip's are, and blocks of another height in the port than in the text.
#[test]
fn another_form_of_the_two_arrays_is_refused() {
    let bytes = grouped(1, U8).module().expect_err("codes as bytes");
    let why = "the array's elements are of another format";
    assert!(format!("{bytes:?}").contains(why), "{bytes:?}");
    let another = told(|h| {
        let scales = [SIZE[0] / ROWS, SIZE[1] / GROUP].map(|n| n as u64);
        let other = h.array(F32, &scales);
        weights_view(h).cells[1].buffer = other;
    });
    let why = "codes or scales of another buffer than the port's";
    assert!(another.contains(why), "{another}");
    let lower = said(|v| {
        // Twice the blocks of outputs, each of half the rows.
        let (many, rows) = (2 * SIZE[0] / ROWS, ROWS as i64 / 2);
        v.bounds[5] = linear(many as i64, &[]);
        v.bounds[6] = linear(rows, &[]);
        v.guards[2] = plain(0, &[(1, dim(3)), (-rows, dim(5)), (-1, dim(6))]);
        v.guards[3] = plain(0, &[(-1, dim(3)), (rows, dim(5)), (1, dim(6))]);
    });
    let why = "another view than that of a weight in blocks, each with its scale";
    assert!(lower.contains(why), "{lower}");
}

/// Of several groups no lowering is proved, and none is written.
#[test]
fn two_groups_are_refused() {
    let why = format!(
        "{:?}",
        grouped(2, F8E4M3Fn).module().expect_err("two groups")
    );
    assert!(why.contains("not one group"), "{why}");
}
