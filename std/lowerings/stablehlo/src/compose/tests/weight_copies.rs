//! A weight of which each chip has a copy that its own node names: the ports behind the first say
//! that they are copies of it. So a plan says of rows that the chips share out that all of them
//! work with one weight.
use super::super::view::{sum, word};
use super::by_hand::{dim, Hand};
use super::ranks::case;
use super::rows::each_row;
use super::{bf16_bits, numbers, row};
use crate::checked::unit::Unchecked;
use crate::ir::Element::{self, Bf16, I32, U16};
use coral_plan_schema::data::{AssertWire, OperandWire, WordKindWire};

const CHIPS: usize = 4;
const ROWS: usize = 3;
const ROW: usize = 4;
const TABLE: usize = 6;
/// What the check says of a chip whose node names another's array.
const ANOTHERS: &str = "a value of another buffer than the port's";

/// Each chip adds to its own row the row of a table that a token of all chips names, and has a norm
/// of the sum by a weight. It has a copy of the table and one of the weight. Node `3 c` is chip
/// `c`'s look-up, `3 c + 1` its sum and `3 c + 2` its norm. `tables`: what the array of each chip's
/// table is of. A table is only handed on, so it lies as the bits of its numbers.
fn unit(tables: [Element; CHIPS]) -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let (r, n) = (ROWS as u64, ROW as u64);
    let tokens = h.array(I32, &[r]);
    let token = h.row(tokens, I32, 1);
    // Each token names a row of the table: 0 or more, and below its rows.
    let own = word(tokens, WordKindWire::I32, 0, &[(1, dim(0))]);
    for (constant, factor) in [(0, 1), (TABLE as i64 - 1, -1)] {
        let fact = AssertWire::AllHold {
            rank: 1,
            bounds: vec![h.contract.items.linear.clone()],
            guards: vec![],
            conclusion: sum(constant, &[], &[(factor, own.clone())]),
        };
        h.event().int_pre.push(fact);
    }
    let mut first: Option<[u64; 2]> = None;
    for (chip, of_table) in tables.into_iter().enumerate() {
        let own = |h: &mut Hand, element, shape: &[u64]| {
            let b = h.array(element, shape);
            h.on_chip(b.0 as usize, chip);
            b
        };
        let given = own(&mut h, Bf16, &[r, n]);
        let table = own(&mut h, of_table, &[TABLE as u64, n]);
        let weight = own(&mut h, Bf16, &[n]);
        let kept = own(&mut h, Bf16, &[r, n]);
        let x = h.row(given, Bf16, ROW as i64);
        let table = h.shared(table, Bf16, 0, (TABLE * ROW) as i64);
        let weight = h.shared(weight, Bf16, 0, ROW as i64);
        let ports = [&table, &weight].map(|p| match p {
            OperandWire::Input(at) => *at,
            _ => panic!("a port"),
        });
        if let Some(first) = first {
            for (port, of) in ports.into_iter().zip(first) {
                h.contract.inputs[port as usize].mirror = Some(of);
            }
        }
        first.get_or_insert(ports);
        let words = [1, TABLE as u64, n];
        let found = h.node("coral/lookup", &words, &[token.clone(), table], ROW as i64);
        let sum = h.node("coral/add", &[n, 2, 0], &[found, x], ROW as i64);
        let words = [1, n, 1, 1_000_000, 0];
        let made = h.node("coral/rms-norm", &words, &[sum, weight], ROW as i64);
        h.store(kept, Bf16, ROW as i64, made);
    }
    h
}

/// The walk takes it as one text and the check says yes to it; every chip works with its own copy,
/// and the numbers are right.
#[test]
fn each_chips_node_names_its_own_copy_of_a_weight() {
    let h = unit([U16; CHIPS]);
    let module = h.on(CHIPS as u64).expect("one text");
    // The start looks at every copy: each chip takes its table as bits.
    let shape = [TABLE as u64, ROW as u64];
    let tables = module.takes.iter().filter(|t| t.array.shape == shape);
    let tables: Vec<Element> = tables.map(|t| t.array.element).collect();
    assert_eq!(tables, [U16; CHIPS]);
    assert_eq!(h.checked(&h, CHIPS as u64), vec![]);
    let tokens = [5, 0, 2];
    let (table, weight) = (numbers(TABLE * ROW, 3), numbers(ROW, 4));
    let mut all = vec![tokens.map(|t| t as f64).to_vec()];
    for chip in 0..CHIPS {
        let given = numbers(ROWS * ROW, 5 + chip);
        let out = each_row(ROWS, |t| {
            let (x, y) = (row(&given, ROW, t), row(&table, ROW, tokens[t]));
            let sum: Vec<f64> = x.iter().zip(y).map(|(x, y)| x + y).collect();
            let mean = sum.iter().map(|x| x * x).sum::<f64>() / ROW as f64;
            let by = |(x, w): (&f64, &f64)| x * w / (mean + 1e-6).sqrt();
            sum.iter().zip(&weight).map(by).collect()
        });
        all.extend([given, bf16_bits(&table), weight.clone(), out]);
    }
    case("ranks-weight-copies", &module, &all, 1e-2);
}

/// Planted: chip 3's nodes name chip 2's copies. The text is the same, for each chip reads its own;
/// the check refuses the contract.
#[test]
fn a_chip_whose_node_names_anothers_copy_is_refused() {
    let right = unit([U16; CHIPS]);
    for (node, arg) in [(3 * 3, 1), (3 * 3 + 2, 1)] {
        let mut wrong = right.clone();
        let anothers = right.contract.body[node - 3].args[arg].clone();
        wrong.contract.body[node].args[arg] = anothers;
        let wanted = vec![Unchecked::Node(node, ANOTHERS)];
        assert_eq!(right.checked(&wrong, CHIPS as u64), wanted, "node {node}");
        assert_eq!(wrong.checked(&wrong, CHIPS as u64), wanted, "node {node}");
    }
}

/// Planted: a port that says to be a copy of another weight. Both weights are of one shape here, so
/// that nothing but their places tells them apart.
#[test]
fn a_copy_of_another_weight_is_refused() {
    let two = |of: [usize; 2]| {
        let mut h = Hand::new(ROWS as i64, 0);
        let (r, n) = (ROWS as u64, ROW as u64);
        let mut first: Option<[u64; 2]> = None;
        for chip in 0..2 {
            let own = |h: &mut Hand, shape: &[u64]| {
                let b = h.array(Bf16, shape);
                h.on_chip(b.0 as usize, chip);
                b
            };
            let given = own(&mut h, &[r, n]);
            let weights = [(); 2].map(|()| own(&mut h, &[n]));
            let kept = own(&mut h, &[r, n]);
            let mut x = h.row(given, Bf16, ROW as i64);
            let ports = weights.map(|w| h.shared(w, Bf16, 0, ROW as i64));
            let at = ports.each_ref().map(|p| match p {
                OperandWire::Input(at) => *at,
                _ => panic!("a port"),
            });
            if let Some(first) = first {
                for (port, of) in at.into_iter().zip(of) {
                    h.contract.inputs[port as usize].mirror = Some(first[of]);
                }
            }
            first.get_or_insert(at);
            for w in ports {
                let words = [1, n, 1, 1_000_000, 0];
                x = h.node("coral/rms-norm", &words, &[x, w], ROW as i64);
            }
            h.store(kept, Bf16, ROW as i64, x);
        }
        h
    };
    let h = two([0, 1]);
    assert_eq!(h.checked(&h, 2), vec![]);
    // The two exchanged, and both of the first.
    for (of, why) in [
        ([1, 0], "do not all do the same"),
        ([0, 0], "two copies of one value on one chip"),
    ] {
        let said = format!("{:?}", two(of).on(2).expect_err("a refusal"));
        assert!(said.contains(why), "{of:?}: {said}");
    }
}

/// Planted: one chip's table lies as floats and the others' as bits. One text takes one type.
#[test]
fn copies_that_lie_otherwise_are_refused() {
    let mut tables = [U16; CHIPS];
    tables[2] = Bf16;
    let said = format!(
        "{:?}",
        unit(tables).on(CHIPS as u64).expect_err("a refusal")
    );
    let why = "two chips have arrays of other types";
    assert!(said.contains(why), "{said}");
}
