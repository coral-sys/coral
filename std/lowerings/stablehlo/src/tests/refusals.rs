//! What the builder refuses.
use super::{array, bits, gives, takes, WHOLE};
use crate::builder::ModuleBuilder;
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
use crate::layout::{chips_said, Cut, MeshShape};
use crate::why::EmitError;
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
};

#[test]
fn operands_that_do_not_fit_are_refused() {
    let mesh = MeshShape { chips: 4 };
    let two = vec![
        takes(0, array(&[2, 3], WHOLE), true),
        takes(1, array(&[3, 2], WHOLE), false),
    ];
    let mut b = ModuleBuilder::new(mesh, two).expect("fits");
    let refused = |r: Result<Val, EmitError>, name: &str| {
        assert!(
            matches!(r, Err(EmitError::Shape { at, .. }) if at == name),
            "{name}"
        );
    };
    refused(b.binary(BinaryOperation::Add, Val(0), Val(1)), "binary");
    refused(b.reshape(Val(0), &[7]), "reshape");
    refused(b.slice(Val(0), 1, 2, 4), "slice");
    refused(b.take_rows(Val(0), Val(1)), "gather");
    refused(b.transpose(Val(0), &[0, 0]), "transpose");
    refused(
        b.constant(Number::MinusInfinity, Element::I32, &[]),
        "constant",
    );
    for (n, element) in [
        (2, Element::Bool),
        (128, Element::I8),
        (-1, Element::U8),
        (65536, Element::U16),
        (1 << 31, Element::I32),
        (-1, Element::U32),
        (449, Element::F8E4M3Fn),
        (65505, Element::F16),
    ] {
        refused(b.constant(Number::Int(n), element, &[]), "constant");
    }
    refused(
        b.constant(Number::Ratio(900, 2), Element::F8E4M3Fn, &[]),
        "constant",
    );
    refused(
        b.constant(Number::Ratio(1, 0), Element::F32, &[]),
        "constant",
    );
    refused(b.iota(Element::Bool, &[2], 0), "iota");
    let truth = b.compare(Order::Eq, Val(0), Val(0)).expect("fits");
    refused(b.bits_as(truth, Element::U8), "bitcast_convert");
    refused(b.binary(BinaryOperation::Add, truth, truth), "binary");
    refused(b.reduce(Fold::Add, truth, &[0]), "reduce");
    refused(b.all_reduce(truth, 4), "all_reduce");
    let half = b.convert(Val(0), Element::Bf16).expect("fits");
    let whole = b.convert(Val(0), Element::U8).expect("fits");
    for (x, element) in [
        (Val(0), Element::Bf16),
        (half, Element::F16),
        (half, Element::I32),
        (whole, Element::I32),
        (truth, Element::Bool),
    ] {
        refused(
            b.dot(x, x, (&[], &[]), (&[1], &[1]), element),
            "dot_general",
        );
    }
    refused(b.all_reduce(Val(0), 3), "all_reduce");
    refused(
        b.all_gather(Val(0), Cut { axis: 2, parts: 4 }),
        "all_gather",
    );
    // Three columns have no four parts, and a dimension is not exchanged with itself.
    for (parts, to) in [(4, 1), (2, 0)] {
        let cut = Cut { axis: 0, parts };
        refused(b.all_to_all(Val(0), cut, to), "all_to_all");
    }
    let two = |float: bool| {
        let one = array(&[2, 3], WHOLE);
        let one = if float { one } else { bits(one) };
        let given = vec![
            takes(0, one.clone(), true),
            takes(1, bits(array(&[3, 2], WHOLE)), false),
        ];
        (ModuleBuilder::new(mesh, given).expect("fits"), one)
    };
    let (_, one) = two(false);
    let of = |into| gives(into, one.clone());
    let back = || of(ProgramResultWire::InPlace(0));
    let fresh = || of(ProgramResultWire::Fresh(2));
    let left = |gives: Vec<ProgramGivesWire>| two(false).0.finish(vec![Val(0); gives.len()], gives);
    assert!(left(vec![back(), fresh()]).is_ok());
    assert!(
        left(vec![of(ProgramResultWire::InPlace(1)), back()]).is_err(),
        "input 1 is another array"
    );
    assert!(
        left(vec![back(), fresh(), fresh()]).is_err(),
        "one place, two values"
    );
    assert!(left(vec![fresh()]).is_err(), "input 0 was given for good");
    let (b, one) = two(true);
    let floats = b.finish(
        vec![Val(0)],
        vec![gives(ProgramResultWire::InPlace(0), one)],
    );
    assert!(
        matches!(floats, Err(EmitError::Shape { why, .. }) if why.contains("array of floats")),
        "{floats:?}"
    );
    let three = ProgramPlaceWire::Cut { axis: 0, parts: 3 };
    assert!(ModuleBuilder::new(mesh, vec![takes(0, array(&[6, 3], three), false)]).is_err());
}

/// A pool, given for good or named as one that is never cast: its new rows are cast, and rows that
/// were taken. The pool itself, under another shape or with the rows in it, is not.
#[test]
fn a_whole_kept_array_is_never_cast() {
    let pool = ProgramArrayWire {
        element: Element::U16,
        ..array(&[8, 6], WHOLE)
    };
    for donated in [true, false] {
        let given = vec![takes(0, pool.clone(), donated)];
        let mut b = ModuleBuilder::new(MeshShape { chips: 1 }, given).expect("fits");
        if !donated {
            assert!(b.bits_as(Val(0), Element::Bf16).is_ok(), "borrowed rows");
            b.never_cast(Val(0));
        }
        let at = b.iota(Element::I32, &[2], 0).expect("fits");
        let new = b
            .constant(Number::Int(1), Element::Bf16, &[2, 6])
            .expect("fits");
        let new = b.bits_as(new, Element::U16).expect("new rows");
        let stored = b.put_rows(Val(0), at, new).expect("fits");
        let shaped = b.reshape(stored, &[8, 2, 3]).expect("fits");
        for whole in [Val(0), stored, shaped] {
            let made = b.bits_as(whole, Element::Bf16);
            assert!(
                matches!(made, Err(EmitError::Shape { why, .. }) if why.contains("cast the rows that are stored, or those that were taken")),
                "{made:?}"
            );
            // A barrier would have it copied.
            let made = b.barrier(whole);
            assert!(
                matches!(made, Err(EmitError::Shape { at: "barrier", .. })),
                "{made:?}"
            );
        }
        let taken = b.take_rows(shaped, at).expect("fits");
        assert!(b.bits_as(taken, Element::Bf16).is_ok(), "rows");
        assert!(b.barrier(taken).is_ok(), "rows");
    }
}

/// The plan's data count chips in 32 bits. The longest mesh is asked of the check alone, since a
/// module asks what each chip has.
#[test]
fn a_mesh_that_the_plans_data_cannot_say_is_refused() {
    let most = u64::from(u32::MAX);
    let refused = Err(EmitError::Shape {
        at: "array",
        why: "a mesh of more chips than the plan's data can say",
    });
    assert_eq!(chips_said(MeshShape { chips: most }), Ok(()));
    assert_eq!(chips_said(MeshShape { chips: most + 1 }), refused);
    let begun = ModuleBuilder::new(MeshShape { chips: most + 1 }, vec![]);
    assert_eq!(begun.map(|_| ()), refused);
}
