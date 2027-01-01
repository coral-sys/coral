//! What the check of a finished module says: nothing of a right one, and of each wrong one the
//! fault by its name. A fault is planted in the contract that the text is held against, which is
//! the same as one in the text.
use super::super::view::linear;
use super::by_hand::{plain, Hand};
use super::stores::{store_pairs, Order};
use crate::builder::ModuleBuilder;
use crate::checked::blocks::blocks;
use crate::checked::choices::check_choices;
use crate::checked::origin::Steps;
use crate::checked::unit::{refusals, NodeSeen, SeenAs, Unchecked, ValueSeen, WhoHasWhat};
use crate::emit::dense::proved;
use crate::emit::{NormInput, OperatorInput};
use crate::ir::Element::{Bf16, F16, F32, I32, I64, U16};
use crate::ir::{Instruction, Module, Operation, Type, Val};
use crate::layout::MeshShape;
use crate::proofs::operators::ProvedOperator;
use coral_plan_schema::data::*;
use coral_plan_schema::program::{ProgramGivesWire, ProgramResultWire, ProgramTakesWire};

/// The numbers of a row.
const ROW: i64 = 4;

/// Two products of a row by two weights, their sum with the row, a row that a word names, and one
/// that is only moved: what is stored are the sum and the moved row.
fn step() -> Hand {
    let mut h = Hand::new(3, 0);
    let n = ROW as u64;
    let x = h.array(U16, &[3, n]);
    let first = h.array(U16, &[n, n]);
    let second = h.array(U16, &[n, n]);
    let (words, table) = (h.array(I32, &[3]), h.array(U16, &[5, n]));
    let (sum_at, moved_at) = (h.array(U16, &[3, n]), h.array(U16, &[3, 2]));
    let row = h.row(x, Bf16, ROW);
    let (a, b) = (
        h.shared(first, Bf16, 0, ROW * ROW),
        h.shared(second, Bf16, 0, ROW * ROW),
    );
    let by_word = h.picked(table, Bf16, ROW, words, 5);
    let words_of = [1, n, n, 0];
    let one = h.node("coral/matmul", &words_of, &[row.clone(), a], ROW);
    let two = h.node("coral/matmul", &words_of, &[row.clone(), b], ROW);
    let sum = h.node(
        "coral/add",
        &[n, 4, 0],
        &[row, one, two, by_word.clone()],
        ROW,
    );
    let moved = h.node("coral/slice", &[1, n, 1, 2], &[by_word], 2);
    h.store(sum_at, Bf16, ROW, sum);
    h.store(moved_at, Bf16, 2, moved);
    h
}

/// What the check says of the step held against the contract with one thing changed.
fn against(change: impl FnOnce(&mut Hand)) -> Vec<Unchecked> {
    let h = step();
    let mut asked = h.clone();
    change(&mut asked);
    h.checked(&asked, 1)
}

/// The change is refused, at just this place and in these words.
fn refused(at: &str, change: impl FnOnce(&mut Hand)) {
    let said = format!("{:?}", against(change));
    assert!(said.contains(at), "{at}: {said}");
}

#[test]
fn a_right_module_is_taken() {
    assert_eq!(against(|_| {}), vec![]);
}

#[test]
fn a_node_that_is_not_what_the_contract_says_is_refused() {
    // Two operands of a sum, and two weights, exchanged.
    refused("Node(2, \"another value than", |h| {
        h.contract.body[2].args.swap(1, 2)
    });
    refused("Node(0, \"a value of another buffer", |h| {
        h.contract.body[0].args[1] = h.contract.body[1].args[1].clone();
    });
    refused("Node(3, \"another operator", |h| h.ops[3].attributes[2] = 0);
    refused("Node(2, \"another number of operands", |h| {
        h.contract.body[2].args.pop();
    });
    refused("Node(0, \"a value of another length", |h| {
        h.contract.body[0].len = plain(ROW - 1, &[]);
    });
}

#[test]
fn a_port_that_reads_other_numbers_is_refused() {
    let row =
        |h: &mut Hand, by: i64| h.contract.inputs[0].view.cells[0].offset.linear.constant += by;
    // The neighbour's row, and the row a number further on.
    refused("Node(0, \"other numbers", |h| row(h, 2 * ROW));
    refused("goes on in the next one", |h| row(h, 2));
    refused("Node(0, \"more than one member", |h| {
        h.contract.inputs[0].view.bounds[1] = linear(2, &[]);
    });
    refused("Node(2, \"a row number that may name", |h| {
        h.contract.inputs[3].view.guards[1].linear.constant += 1;
    });
}

#[test]
fn an_output_that_does_not_find_its_value_is_refused() {
    refused("Output(0, \"another value", |h| {
        h.contract.outputs[0].source = OperandWire::Body(0)
    });
    refused("Output(1,", |h| {
        h.contract.outputs[1].view.cells[0].offset.linear.constant += 4
    });
    // The launch does not say that it writes the last row.
    refused("Rest(0,", |h| {
        h.event().writes[0].bounds[0] = linear(2, &[])
    });
    refused("Rest(1,", |h| {
        h.event().writes.pop();
    });
}

#[test]
fn a_contract_that_does_not_say_how_many_items_is_refused() {
    refused("does not say how many items", |h| h.params.clear());
}

/// The sum of two rows of bit patterns, whose note is true: integers are numbers too. A walk that
/// marks the sum and its operands as bits of bf16 would pass it for the sum of the numbers that the
/// bits are.
#[test]
fn a_sum_of_bit_patterns_marked_as_bits_is_refused() {
    let n = ROW as u64;
    let mut h = Hand::new(3, 0);
    let (x, y) = (h.array(U16, &[3, n]), h.array(U16, &[3, n]));
    let to = h.array(U16, &[3, n]);
    // Each port moved first, so that the sum's operands are nodes that may stand as bits.
    let (x, y) = (h.row(x, Bf16, ROW), h.row(y, Bf16, ROW));
    let all = [1, n, 0, n];
    let (a, b) = (
        h.node("coral/slice", &all, &[x], ROW),
        h.node("coral/slice", &all, &[y], ROW),
    );
    let sum = h.node("coral/add", &[n, 2, 0], &[a, b], ROW);
    h.store(to, Bf16, ROW, sum);

    let array = |at: usize| h.arrays.arrays[at].array.clone();
    let takes = (0..2).map(|slot| ProgramTakesWire {
        slot,
        array: array(slot as usize),
        donated: false,
    });
    let mut m = ModuleBuilder::new(MeshShape { chips: 1 }, takes.collect()).expect("two arrays");
    let moved = |m: &mut ModuleBuilder, x| {
        let x = [OperatorInput::Rows(x)];
        proved(m, NormInput::AsStored, ProvedOperator::Slice, &all, 3, &x)
            .expect("a run of columns")
    };
    let (a, b) = (moved(&mut m, Val(0)), moved(&mut m, Val(1)));
    let of = [OperatorInput::Rows(a), OperatorInput::Rows(b)];
    let sum = proved(
        &mut m,
        NormInput::AsStored,
        ProvedOperator::Add,
        &[n, 2, 0],
        3,
        &of,
    )
    .expect("integers are added too");
    let left = m.bits_as(sum, U16).expect("of one size");
    let gives = ProgramGivesWire {
        into: ProgramResultWire::Fresh(2),
        array: array(2),
    };
    let done = m.finished(vec![left], vec![gives]).expect("of its type");
    let marked = |value, note, bits_of| NodeSeen {
        chip: 0,
        at: ValueSeen {
            value,
            bits_of,
            of: SeenAs::Itself,
        },
        note,
    };
    let of = h.deployment();
    let said = |mark| {
        let nodes = vec![
            marked(a, 0, Some(Bf16)),
            marked(b, 1, Some(Bf16)),
            marked(sum, 2, mark),
        ];
        let who = WhoHasWhat {
            nodes,
            some: vec![],
        };
        let all = refusals(
            &done,
            &of.contracts[0],
            &of.policy.ops,
            &of.policy.codecs,
            &who,
        );
        format!("{all:?}")
    };
    // Marked as bits it is refused for that, and unmarked since the operands are not the numbers.
    assert!(
        said(Some(Bf16)).contains("Node(2, \"numbers that were computed"),
        "{}",
        said(Some(Bf16))
    );
    assert!(
        said(None).contains("Node(2, \"another value than"),
        "{}",
        said(None)
    );
}

/// A walk that names another node's value, another chip, or another format for bits.
#[test]
fn a_walk_that_lies_is_refused() {
    let told = |at: &str, lie: fn(&mut WhoHasWhat)| {
        let h = step();
        let said = format!("{:?}", h.checked_as_told(&h, 1, lie));
        assert!(said.contains(at), "{at}: {said}");
    };
    // The moved row stands as the bits of bf16, which is how the port reads the table.
    let of = |h: &Hand| {
        let mut bits_of = None;
        h.checked_as_told(h, 1, |who| bits_of = who.nodes[3].at.bits_of);
        bits_of
    };
    assert_eq!(of(&step()), Some(Bf16));
    told("Node(3, \"numbers that are read in another format", |who| {
        who.nodes[3].at.bits_of = Some(F16);
    });
    told("Node(0, \"a note of another value", |who| {
        who.nodes[0].at.value = who.nodes[1].at.value;
    });
    told("Node(0, \"a node without a note", |who| {
        who.nodes[0].note = usize::MAX
    });
    told("Node(1, \"a note of another value", |who| {
        who.nodes[1].note = 0
    });
    told("Node(2, \"a node on a chip", |who| who.nodes[2].chip = 1);
}

/// A row's experts, and a node that reads them: the choice has to be one that the operator accepts,
/// so nothing behind it is left out, whether an output stores the experts or not.
#[test]
fn a_node_may_read_a_rows_experts() {
    let mut h = Hand::new(3, 0);
    let (x, to) = (h.array(F32, &[3, 8]), h.array(I32, &[3, 2]));
    let row = h.row(x, F32, 8);
    let experts = h.node("coral/expert-choice", &[8, 2, 0, 1, 1], &[row], 2);
    for stored in [false, true] {
        if stored {
            h.store(to, I32, 2, experts.clone());
        }
        let mut h = h.clone();
        h.node(
            "coral/slice",
            &[1, 2, 0, 1],
            std::slice::from_ref(&experts),
            1,
        );
        assert_eq!(check_choices(&h.contract, &h.ops), Ok(()), "{stored}");
    }
}

/// A drawn token that an output stores, and a node that reads it. The output holds the token that
/// was drawn, and the reader would be excused all the same, since it stands behind the draw's
/// guard.
#[test]
fn a_node_that_reads_a_stored_choice_is_refused() {
    let n = ROW as u64;
    let mut h = Hand::new(3, 0);
    let (x, to) = (h.array(F32, &[3, n]), h.array(I32, &[3, 1]));
    let row = h.row(x, F32, ROW);
    let token = h.node("coral/sample", &[n], &[row], 1);
    h.store(to, I32, 1, token.clone());
    assert_eq!(check_choices(&h.contract, &h.ops), Ok(()));
    let cont = plain(0, &[]);
    let readers = [
        token,
        OperandWire::Carry {
            init: 0,
            body: 0,
            cont: cont.clone(),
        },
        OperandWire::Extended {
            init: 0,
            body: 0,
            count: cont,
            own: OwnItemsWire::up_to_reader(),
        },
    ];
    for reads in readers {
        let mut h = h.clone();
        h.node("coral/slice", &[1, 1, 0, 1], &[reads], 1);
        let said = Err((1, "a node that reads a token that another one draws"));
        assert_eq!(check_choices(&h.contract, &h.ops), said);
    }
}

/// Whether the check names this fault of `h` held against the contract with one thing changed.
fn named(h: &Hand, at: &str, change: impl FnOnce(&mut ContractWire)) {
    assert_eq!(h.checked(h, 1), vec![], "the right one, before {at}");
    let mut asked = h.clone();
    change(&mut asked.contract);
    let said = format!("{:?}", h.checked(&asked, 1));
    assert!(said.contains(at), "{at}: {said}");
}

/// A row and two numbers of it, stored side by side in one array of six columns.
#[test]
fn a_value_that_lies_a_column_off_is_refused() {
    let n = ROW as u64;
    let mut h = Hand::new(3, 0);
    let (x, to) = (h.array(U16, &[3, n]), h.array(U16, &[3, n + 2]));
    let row = h.row(x, Bf16, ROW);
    let all = h.node(
        "coral/slice",
        &[1, n, 0, n],
        std::slice::from_ref(&row),
        ROW,
    );
    let two = h.node("coral/slice", &[1, n, 1, 2], &[row], 2);
    h.store_columns(to, Bf16, (ROW + 2, 0, ROW), all);
    h.store_columns(to, Bf16, (ROW + 2, ROW, 2), two);
    // Both views of one cell, one bf16 to the left.
    named(&h, "Output(1, \"no value of its own", |k| {
        let view = &mut k.outputs[1].view;
        view.cells[0].offset.linear.constant -= 2;
        view.write_units = view.cells.clone();
    });
    named(&h, "Output(0, \"another value", |k| {
        k.outputs[0].source = OperandWire::Body(1);
    });
}

/// A sum in bf16, stored as f32: the array has its numbers in no other format than that.
#[test]
fn a_widened_value_that_is_read_as_the_narrow_one_is_refused() {
    let n = ROW as u64;
    let mut h = Hand::new(3, 0);
    let (x, to) = (h.array(U16, &[3, n]), h.array(F32, &[3, n]));
    let row = h.row(x, Bf16, ROW);
    let narrow = h.contract.inputs[0].view.codec;
    let sum = h.node("coral/add", &[n, 2, 0], &[row.clone(), row], ROW);
    h.store(to, F32, ROW, sum);
    named(&h, "Output(0, \"a result in another format", |k| {
        k.outputs[0].view.codec = narrow;
    });
}

/// Two values of two columns are four, and no result of five.
#[test]
fn parts_that_leave_a_column_are_refused() {
    let of = |columns: u64| Type {
        element: U16,
        shape: vec![3, columns],
    };
    let said = |columns: u64| {
        let join = Instruction {
            op: Operation::Concatenate { dim: 1 },
            operands: vec![Val(0), Val(0)],
            results: vec![of(columns)],
        };
        let module = Module {
            chips: 1,
            takes: vec![],
            inputs: vec![of(2)],
            steps: vec![join],
            gives: vec![],
            outputs: vec![Val(1)],
            in_place: vec![None],
            calls: vec![],
        };
        let types = [of(2), of(columns)];
        blocks(&Steps::of(&module, &types), Val(1), columns).map(|all| all.len())
    };
    assert_eq!(said(4), Ok(2));
    assert_eq!(said(5), Err("parts of a result that do not fill it"));
    assert_eq!(said(3), Err("parts of a result that do not fit it"));
}

/// Two rows moved into a pool that chip 0 has: each row's key and value at the row's slot. The
/// contract asks the three facts that a store needs of its slots.
fn store() -> Hand {
    const POOL: [u64; 4] = [4, 4, 2, 3];
    let [pages, positions, heads, numbers] = POOL;
    let n = heads * numbers;
    let mut h = Hand::new(5, 0);
    let (k, v) = (h.array(U16, &[5, n]), h.array(U16, &[5, n]));
    let pool = h.array(U16, &[pages, positions, 2, heads, numbers]);
    let slots = h.array(I64, &[5]);
    for at in 0..4 {
        h.on_chip(at, 0);
    }
    let moved = |h: &mut Hand, of| {
        let row = h.row(of, Bf16, n as i64);
        h.node("coral/slice", &[1, n, 0, n], &[row], n as i64)
    };
    let sources = [moved(&mut h, k), moved(&mut h, v)];
    store_pairs(&mut h, pool, slots, sources, Order::Runs);
    h
}

#[test]
fn a_store_whose_keys_are_the_values_is_refused() {
    named(&store(), "Output(0, \"another value", |k| {
        let (key, value) = (k.outputs[0].source.clone(), k.outputs[1].source.clone());
        (k.outputs[0].source, k.outputs[1].source) = (value, key);
    });
    // The keys' output reads the values' half.
    named(&store(), "Output(0, \"another value", |k| {
        k.outputs[0].view = k.outputs[1].view.clone();
    });
}
