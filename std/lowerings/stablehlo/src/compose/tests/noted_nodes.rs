//! What the check says of the nodes of a unit over two chips, and of a lookup: nothing of right
//! ones, and of each wrong one the fault by its name. Faults are planted in the contract that the
//! text is held against, or in the walk's word of where the nodes are.
use super::super::view::{sum, word};
use super::by_hand::Hand;
use crate::checked::unit::WhoHasWhat;
use crate::ir::Element::{self, Bf16, F16, I32, I64, U16};
use coral_plan_schema::data::{AssertWire, OperandWire, VarWire, WordKindWire};
use coral_plan_schema::ids::BufferIxWire;

/// The chips.
const CHIPS: usize = 2;
/// The numbers of a row, of which each chip has half.
const ROW: usize = 4;

/// One array of this shape on each chip.
fn each(h: &mut Hand, element: Element, shape: &[usize]) -> [BufferIxWire; CHIPS] {
    let shape: Vec<u64> = shape.iter().map(|n| *n as u64).collect();
    [0, 1].map(|chip| {
        let b = h.array(element, &shape);
        h.on_chip(b.0 as usize, chip);
        b
    })
}

/// On each chip the product of the rows `x` by its own weight of so many outputs.
fn products(
    h: &mut Hand,
    x: &OperandWire,
    weights: [BufferIxWire; CHIPS],
    outputs: usize,
) -> [OperandWire; CHIPS] {
    let words = [1, outputs as u64, ROW as u64, 0];
    weights.map(|w| {
        let args = [x.clone(), h.shared(w, Bf16, 0, (outputs * ROW) as i64)];
        h.node("coral/matmul", &words, &args, outputs as i64)
    })
}

/// Nodes 0 and 1: each chip's half of a product; 2: the halves one behind the other; 3 and 4: each
/// chip's part of a sum; 5: the sum; 6 and 7: each chip's product of the sum, which is stored.
fn step() -> Hand {
    let mut h = Hand::new(3, 0);
    let (half, row) = (ROW / CHIPS, ROW as i64);
    let x = h.array(Bf16, &[3, ROW as u64]);
    let halves = each(&mut h, Bf16, &[half, ROW]);
    let parts = each(&mut h, Bf16, &[ROW, ROW]);
    let last = each(&mut h, Bf16, &[ROW, ROW]);
    let to = each(&mut h, Bf16, &[3, ROW]);
    let x = h.row(x, Bf16, row);
    let own = products(&mut h, &x, halves, half);
    let words = [1, half as u64, half as u64];
    let whole = h.node("coral/concat", &words, &own, row);
    let own = products(&mut h, &whole, parts, ROW);
    let sum = h.node("coral/add", &[ROW as u64, 2, 0], &own, row);
    let made = products(&mut h, &sum, last, ROW);
    for (to, y) in to.into_iter().zip(made) {
        h.store(to, Bf16, row, y);
    }
    h
}

/// What the check says of `h`'s text against the contract that `change` makes of `h`'s, where the
/// walk says what `lie` makes of its word.
fn said(
    h: &Hand,
    chips: usize,
    change: impl FnOnce(&mut Hand),
    lie: impl FnOnce(&mut WhoHasWhat),
) -> String {
    let mut asked = h.clone();
    change(&mut asked);
    format!("{:?}", h.checked_as_told(&asked, chips as u64, lie))
}

/// It says this.
fn says(all: &str, wanted: &str) {
    assert!(all.contains(wanted), "{wanted}: {all}");
}

/// The halves and the sum are nodes of one chip, and the other chip's nodes take them all the same.
#[test]
fn joins_and_what_takes_them_on_each_chip_are_taken() {
    assert_eq!(said(&step(), CHIPS, |_| {}, |_| {}), "[]");
}

/// A join takes every chip's part once, in the chips' order; and a value that only one chip has is
/// no operand of another chip's node.
#[test]
fn a_join_of_other_parts_is_refused() {
    let order = |b: usize| format!("Node({b}, \"a join that does not take every chip's part once");
    let changed = |change: fn(&mut Hand)| said(&step(), CHIPS, change, |_| {});
    let args = changed(|h| h.contract.body[2].args.swap(0, 1));
    says(&args, &order(2));
    let twice = changed(|h| h.contract.body[5].args[1] = h.contract.body[5].args[0].clone());
    says(&twice, &order(5));
    let fewer = changed(|h| drop(h.contract.body[2].args.pop()));
    says(&fewer, &order(2));
    let of_a_port = changed(|h| h.contract.body[5].args[0] = OperandWire::Input(0));
    says(&of_a_port, &order(5));
    let one_chips = changed(|h| h.contract.body[7].args[0] = OperandWire::Body(3));
    says(&one_chips, "Node(7, \"an operand that another chip has");
    let later = changed(|h| h.contract.body[3].args[0] = OperandWire::Body(5));
    says(&later, "Node(3, \"a node that comes later");
}

/// A result on one chip has a node of another chip: each chip makes its product for itself, and two
/// chips that compute one number may round it differently.
#[test]
fn an_output_of_another_chips_node_is_refused() {
    for (output, node) in [(0, 7), (1, 6)] {
        let stored = |h: &mut Hand| h.contract.outputs[output].source = OperandWire::Body(node);
        says(
            &said(&step(), CHIPS, stored, |_| {}),
            &format!("Output({output}, \"an output of a value that another chip has"),
        );
    }
}

/// The walk names a part on another chip than it is on.
#[test]
fn a_part_on_another_chip_is_refused() {
    let all = said(
        &step(),
        CHIPS,
        |_| {},
        |who| {
            who.nodes[4].chip = 0;
        },
    );
    says(&all, "Node(4,");
    says(
        &all,
        "Node(5, \"a join that does not take every chip's part once",
    );
}

/// Bits of all chips one behind the other: they are the bits of numbers in the format that the
/// parts are read in, and no other; and as integers they are not the numbers.
#[test]
fn gathered_bits_are_read_in_their_own_format() {
    let mut h = Hand::new(3, 0);
    let (from, to) = (
        each(&mut h, U16, &[3, ROW]),
        each(&mut h, U16, &[3, 2 * ROW]),
    );
    let all = [1, ROW as u64, 0, ROW as u64];
    let own = from.map(|x| {
        let x = h.row(x, Bf16, ROW as i64);
        h.node("coral/slice", &all, &[x], ROW as i64)
    });
    let words = [1, ROW as u64, ROW as u64];
    let whole = h.node("coral/concat", &words, &own, 2 * ROW as i64);
    for to in to {
        h.store(to, Bf16, 2 * ROW as i64, whole.clone());
    }
    assert_eq!(said(&h, CHIPS, |_| {}, |_| {}), "[]");
    for wrong in [Some(F16), None] {
        let all = said(&h, CHIPS, |_| {}, |who| who.nodes[2].at.bits_of = wrong);
        says(
            &all,
            "Node(2, \"a join that does not take every chip's part once",
        );
    }
}

/// Each chip's row, and the half of it that begins at the chip's own number: the first chip's at 0.
/// The rows are bits that were read, or numbers that a product has made. The last two nodes are the
/// halves.
fn halves(bits: bool) -> Hand {
    let mut h = Hand::new(3, 0);
    let (half, row) = (ROW / CHIPS, ROW as i64);
    let rows = if bits {
        each(&mut h, U16, &[3, ROW]).map(|x| h.row(x, Bf16, row))
    } else {
        let x = h.array(Bf16, &[3, ROW as u64]);
        let weights = each(&mut h, Bf16, &[ROW, ROW]);
        let x = h.row(x, Bf16, row);
        products(&mut h, &x, weights, ROW)
    };
    let to = each(&mut h, if bits { U16 } else { Bf16 }, &[3, half]);
    let mut chip = 0;
    let own = rows.map(|x| {
        let words = [1, ROW as u64, chip * half as u64, half as u64];
        chip += 1;
        h.node("coral/slice", &words, &[x], half as i64)
    });
    for (to, y) in to.into_iter().zip(own) {
        h.store(to, Bf16, half as i64, y);
    }
    h
}

/// Of a slice that begins at another number on each chip, the node of a chip is the slice with that
/// chip's number, and not with another's: both chips with one number, the two numbers exchanged,
/// and a node said to be on the other chip.
#[test]
fn a_run_of_each_chip_is_held_against_its_own_first_number() {
    for bits in [true, false] {
        let h = halves(bits);
        let first = h.contract.body.len() - CHIPS;
        let other = |b: usize| format!("Node({b}, \"another operator than the node's");
        let begins = |firsts: [u64; CHIPS]| {
            let change = |h: &mut Hand| {
                for (chip, own) in firsts.into_iter().enumerate() {
                    h.ops[first + chip].attributes[2] = own;
                }
            };
            said(&h, CHIPS, change, |_| {})
        };
        let half = (ROW / CHIPS) as u64;
        assert_eq!(begins([0, half]), "[]");
        for (firsts, wrong) in [
            ([0, 0], [false, true]),
            ([half, half], [true, false]),
            ([half, 0], [true, true]),
        ] {
            let all = begins(firsts);
            for (chip, wrong) in wrong.into_iter().enumerate() {
                assert_eq!(
                    all.contains(&other(first + chip)),
                    wrong,
                    "{firsts:?}: {all}"
                );
            }
        }
        let moved = said(&h, CHIPS, |_| {}, |who| who.nodes[first + 1].chip = 0);
        says(&moved, &other(first + 1));
        let taken = |h: &mut Hand| {
            h.contract.body[first + 1].args[0] = h.contract.body[first].args[0].clone();
        };
        says(
            &said(&h, CHIPS, taken, |_| {}),
            &format!("Node({},", first + 1),
        );
        // As the bits of numbers of another format, and as the integers that they are.
        for wrong in [Some(F16), None].into_iter().filter(|_| bits) {
            let all = said(&h, CHIPS, |_| {}, |who| who.nodes[first].at.bits_of = wrong);
            says(&all, &format!("Node({first},"));
        }
    }
}

/// The rows of the table of a lookup.
const NAMED: i64 = 5;

/// A lookup in a table of bf16, or of the bits of it, by whole numbers. Of each number the contract
/// says that it is 0 or more, and that it is `most` at the most.
fn lookup(numbers: Element, table: Element, most: Option<i64>) -> Hand {
    let (mut h, row) = (Hand::new(3, 0), ROW as i64);
    let at = h.array(numbers, &[3]);
    let rows = h.array(table, &[NAMED as u64, ROW as u64]);
    let to = h.array(table, &[3, ROW as u64]);
    let args = [h.row(at, numbers, 1), h.shared(rows, Bf16, 0, NAMED * row)];
    let words = [1, NAMED as u64, ROW as u64];
    let found = h.node("coral/lookup", &words, &args, row);
    h.store(to, Bf16, row, found);
    let kind = match numbers {
        I64 => WordKindWire::I64,
        _ => WordKindWire::I32,
    };
    let own = word(at, kind, 0, &[(1, VarWire::Dim(0))]);
    let mut fact = |constant, factor| {
        let fact = AssertWire::AllHold {
            rank: 1,
            bounds: vec![h.contract.items.linear.clone()],
            guards: vec![],
            conclusion: sum(constant, &[], &[(factor, own.clone())]),
        };
        h.event().int_pre.push(fact);
    };
    fact(0, 1);
    if let Some(most) = most {
        fact(most, -1);
    }
    h
}

/// The bits of a table's row are the row's numbers where there is such a row. For a number that
/// names none the text gives the integer 0, and that this is the bits of zero nobody says. So the
/// contract has to say of each number that it names a row: positions of 64 bits, as Llama's angles
/// are looked up by, and words of 32.
#[test]
fn bits_are_looked_up_by_numbers_that_the_contract_keeps_to_the_table() {
    let no_fact = "Node(0, \"row numbers of which the contract does not say that they name rows";
    for numbers in [I64, I32] {
        let of = |table, most| said(&lookup(numbers, table, most), 1, |_| {}, |_| {});
        assert_eq!(of(U16, Some(NAMED - 1)), "[]");
        // A fact too few, and one that leaves room for a row past the last.
        says(&of(U16, None), no_fact);
        says(&of(U16, Some(NAMED)), no_fact);
        // Of a table of numbers it is not asked: there 0 is what the operator says.
        assert_eq!(of(Bf16, None), "[]");
    }
}

/// A row rounded to 8 bits, in two groups of four, by the operator of this name.
fn rounded(id: &str, least: u64) -> Hand {
    let mut h = Hand::new(3, 0);
    let many: i64 = if id == "coral/mx-scales" { 2 } else { 8 };
    let (x, y) = (h.array(Bf16, &[3, 8]), h.array(Bf16, &[3, many as u64]));
    let args = [h.row(x, Bf16, 8)];
    let made = h.node(id, &[8, 4, 8, least], &args, many);
    h.store(y, Bf16, many, made);
    h
}

/// A rounding is known by its note: the numbers, the codes and the scales. A contract that asks
/// for another least scale, or for another of the three, is not met.
#[test]
fn a_rounded_row_is_taken_and_no_other_rounding_passes_for_it() {
    for id in ["coral/quant-mx", "coral/mx-codes", "coral/mx-scales"] {
        assert_eq!(said(&rounded(id, 33), 1, |_| {}, |_| {}), "[]", "{id}");
        let least = |h: &mut Hand| h.ops[0].attributes[3] = 34;
        says(
            &said(&rounded(id, 33), 1, least, |_| {}),
            "Node(0, \"another operator",
        );
    }
    let codes = |h: &mut Hand| h.ops[0].id = "coral/mx-codes".into();
    let of_numbers = said(&rounded("coral/quant-mx", 33), 1, codes, |_| {});
    says(&of_numbers, "Node(0, \"another operator");
}
