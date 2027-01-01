//! **What a norm computes on behind a sum that was rounded** ([`NormInput`]): the stored sum, or
//! the one in f32, as the target says.
use crate::builder::ModuleBuilder;
use crate::checked::note::LoweringNote;
use crate::emit::{operator_for, NormInput, OperatorInput};
use crate::ir::{BinaryOperation, Element, Operation, Val};
use crate::layout::MeshShape;
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
};

/// Two items.
const ITEMS: u64 = 2;
/// The numbers of a row.
const WIDTH: u64 = 6;
/// What makes a sum.
const ADD: Operation = Operation::Binary(BinaryOperation::Add);

/// A module that is given two rows an item, in `element`, and the weight of a norm.
fn begun(element: Element) -> ModuleBuilder {
    let taken = |slot, array| ProgramTakesWire {
        slot,
        array,
        donated: false,
    };
    let weight = ProgramArrayWire {
        shape: vec![WIDTH],
        ..array(Element::Bf16)
    };
    let takes = vec![
        taken(0, array(element)),
        taken(1, array(element)),
        taken(2, weight),
    ];
    ModuleBuilder::new(MeshShape { chips: 1 }, takes).expect("three arrays")
}

/// The norm `id` of the sum of both rows, which is stored by the format word, and what stands
/// before it: the instruction whose result the norm squares, whose rows have one place.
fn read_by_the_norm(norms: NormInput, rows: Element, stored: u64, id: &str) -> Operation {
    let mut b = begun(rows);
    let add = |b: &mut ModuleBuilder, x, y| {
        let given = [OperatorInput::Rows(x), OperatorInput::Rows(y)];
        let sum = operator_for(b, norms, "coral/add", &[WIDTH, 2, stored], ITEMS, &given);
        sum.expect("a sum").expect("it has a lowering")
    };
    // Another sum behind it, with a note of its own: the norm has to find the one that it is given.
    let sum = add(&mut b, Val(0), Val(1));
    let other = add(&mut b, Val(1), Val(1));
    let given = [OperatorInput::Rows(sum), OperatorInput::Flat(Val(2))];
    let words = [1, WIDTH, 1, 100, 0];
    let normed = operator_for(&mut b, norms, id, &words, ITEMS, &given);
    let normed = normed.expect("a norm").expect("it has a lowering");
    let gives = [0, 1].map(|at| ProgramGivesWire {
        into: ProgramResultWire::Fresh(3 + at),
        array: array(if stored == 1 && at == 1 {
            Element::F32
        } else {
            Element::Bf16
        }),
    });
    let m = b
        .finish(vec![normed, other], gives.to_vec())
        .expect("a module");
    // Each instruction but none of several results: value 3 + n is that of instruction n.
    assert!(m.steps.iter().all(|s| s.results.len() == 1));
    let made = |v: Val| &m.steps[v.0 as usize - 3];
    let multiply = Operation::Binary(BinaryOperation::Multiply);
    let square = m
        .steps
        .iter()
        .find(|s| s.op == multiply && s.operands[0] == s.operands[1]);
    let read = made(square.expect("a square").operands[0]);
    if read.op == Operation::Convert {
        assert_eq!(
            made(read.operands[0]).op,
            Operation::Convert,
            "of the rounded sum"
        );
    } else {
        // Of the two sums the one of both rows, not of the second with itself.
        let terms: Vec<Val> = read.operands.clone();
        let of = |v: &Val| if v.0 < 3 { *v } else { made(*v).operands[0] };
        assert_eq!(terms.iter().map(of).collect::<Vec<_>>(), [Val(0), Val(1)]);
    }
    read.op.clone()
}

/// A row of each item.
fn array(element: Element) -> ProgramArrayWire {
    ProgramArrayWire {
        element,
        shape: vec![ITEMS, WIDTH],
        place: ProgramPlaceWire::Whole,
    }
}

/// Both norms read the sum itself where the target says so, and the stored one where it does not.
#[test]
fn a_norm_reads_the_sum_that_the_target_says() {
    for id in ["coral/rms-norm", "coral/rms-norm-plus-one"] {
        let read = |norms| read_by_the_norm(norms, Element::Bf16, 0, id);
        assert_eq!(read(NormInput::BeforeRounding), ADD, "{id}");
        assert_eq!(read(NormInput::AsStored), Operation::Convert, "{id}");
    }
}

/// A sum that is stored in f32 was not rounded, and the norm reads it with either word.
#[test]
fn a_sum_that_is_not_rounded_is_read_as_it_is() {
    for norms in [NormInput::BeforeRounding, NormInput::AsStored] {
        let read = read_by_the_norm(norms, Element::Bf16, 1, "coral/rms-norm");
        assert_eq!(read, ADD);
    }
}

/// Without the target's word no note is left, so that whatever is read of the module is as before.
#[test]
fn a_note_is_left_for_the_target_that_asks_alone() {
    let notes = |norms| {
        let mut b = begun(Element::Bf16);
        let given = [OperatorInput::Rows(Val(0)), OperatorInput::Rows(Val(1))];
        let sum = operator_for(&mut b, norms, "coral/add", &[WIDTH, 2, 0], ITEMS, &given);
        let sum = sum.expect("a sum").expect("it has a lowering");
        let noted = (0..b.notes_made()).filter_map(|n| b.note_at(n));
        let rounded =
            noted.filter(|n| matches!(n, LoweringNote::RoundedSum { value, .. } if *value == sum));
        (
            rounded.count(),
            b.sum_before_rounding(sum).is_some(),
            b.sum_before_rounding(Val(0)).is_some(),
        )
    };
    assert_eq!(notes(NormInput::BeforeRounding), (1, true, false));
    assert_eq!(notes(NormInput::AsStored), (0, false, false));
}
