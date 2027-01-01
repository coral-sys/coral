//! A kernel that a module takes as it is, and an input that goes back into its own memory.
use super::{array, bits, gives, takes, WHOLE};
use crate::builder::ModuleBuilder;
use crate::calls::{CallRole, Generation, PinnedCall};
use crate::cases::{builder, finish, given, shown, write_case};
use crate::ir::{BinaryOperation, Element, Number, Type, Val};
use crate::layout::MeshShape;
use coral_plan_schema::program::{ProgramArrayWire, ProgramResultWire};

fn call(name: &str, text: &str, inputs: usize, outputs: usize) -> PinnedCall {
    let one = Type {
        element: Element::F32,
        shape: vec![2, 2],
    };
    PinnedCall {
        role: CallRole::RecurrentStep,
        generation: Generation::V5e,
        name: name.into(),
        text: text.into(),
        sha256: [0; 32],
        inputs: vec![one.clone(); inputs],
        outputs: vec![one; outputs],
        constants: vec![],
    }
}

/// Written by hand, in the short form that the emitter never uses, with a comment and spaces that a
/// printer would lose.
const TWO: &str = "func.func private @sum_and_product(%x: tensor<2x2xf32>,   %y: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  // The first result is the sum.
  %0 = stablehlo.add %x, %y : tensor<2x2xf32>
  %1 = stablehlo.multiply   %x, %y : tensor<2x2xf32>

  return %0, %1 : tensor<2x2xf32>, tensor<2x2xf32>
}

";
const ONE: &str = "func.func private @turned(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %0 = stablehlo.transpose %x, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}";

#[test]
fn a_pinned_kernel_stands_in_the_module_byte_for_byte_and_once() {
    let (two, one) = (
        call("sum_and_product", TWO, 2, 2),
        call("turned", ONE, 1, 1),
    );
    let (x, y) = ([1.0, 2.0, 3.0, 4.0], [5.0, 7.0, -11.0, 13.0]);
    let inputs = [
        given(Element::F32, &[2, 2], x),
        given(Element::F32, &[2, 2], y),
    ];
    let mut b = builder(1, &inputs);
    let first = b.pinned_call(&two, &[Val(0), Val(1)]).expect("fits");
    let turned = b.pinned_call(&one, &[first[1]]).expect("fits");
    let again = b.pinned_call(&two, &[turned[0], first[0]]).expect("fits");
    let module = finish(b, vec![first[0], first[1], turned[0], again[0], again[1]]);
    let text = shown(&module);
    for kernel in [TWO, ONE] {
        assert_eq!(text.matches(kernel).count(), 1, "{text}");
    }
    let sum: Vec<f64> = (0..4).map(|i| x[i] + y[i]).collect();
    let product: Vec<f64> = (0..4).map(|i| x[i] * y[i]).collect();
    let turned: Vec<f64> = [0, 2, 1, 3].map(|i| product[i]).to_vec();
    let next = |f: fn(f64, f64) -> f64| (0..4).map(|i| f(turned[i], sum[i])).collect();
    let wanted: [Vec<f64>; 5] = [
        sum.clone(),
        product,
        turned.clone(),
        next(|a, b| a + b),
        next(|a, b| a * b),
    ];
    write_case(
        "pinned-call",
        &module,
        &[vec![x.to_vec()], vec![y.to_vec()]],
        &wanted.map(|w| vec![w]),
        0.0,
    );
}

#[test]
fn a_call_that_no_text_could_hold_is_refused() {
    let mut b = builder(1, &[given(Element::F32, &[2, 2], [])]);
    let one = call("turned", ONE, 1, 1);
    assert!(b.pinned_call(&one, &[]).is_err(), "no operand");
    assert!(b.pinned_call(&one, &[Val(0)]).is_ok());
    let other = call("turned", "func.func private @turned() { return }", 1, 1);
    assert!(
        b.pinned_call(&other, &[Val(0)]).is_err(),
        "one name, two kernels"
    );
    let main = call("main", ONE, 1, 1);
    assert!(
        b.pinned_call(&main, &[Val(0)]).is_err(),
        "the module's own name"
    );
    let none = call("silent", "func.func private @silent() { return }", 1, 0);
    assert!(b.pinned_call(&none, &[Val(0)]).is_err(), "no result");
}

/// Two inputs go back into their own memory in another order than they came, beside an output in
/// new memory and an input that stays.
#[test]
fn a_donated_input_comes_back_in_its_place() {
    let u16s = ProgramArrayWire {
        element: Element::U16,
        ..array(&[3, 2], WHOLE)
    };
    let u32s = bits(array(&[4], WHOLE));
    let given = vec![
        takes(0, u16s.clone(), true),
        takes(1, bits(array(&[2], WHOLE)), false),
        takes(2, u32s.clone(), true),
    ];
    let mut b = ModuleBuilder::new(MeshShape { chips: 1 }, given).expect("fits");
    let one = b
        .constant(Number::Int(1), Element::I32, &[1])
        .expect("fits");
    let row = b
        .constant(Number::Int(9), Element::U16, &[1, 2])
        .expect("fits");
    let first = b.put_rows(Val(0), one, row).expect("fits");
    let own = b
        .binary(BinaryOperation::Add, Val(1), Val(1))
        .expect("fits");
    let mut two = b.iota(Element::I32, &[2], 0).expect("fits");
    two = b.binary(BinaryOperation::Add, two, two).expect("fits");
    let second = b.put_rows(Val(2), two, own).expect("fits");
    let gives = vec![
        gives(ProgramResultWire::InPlace(2), u32s),
        gives(ProgramResultWire::Fresh(3), bits(array(&[2], WHOLE))),
        gives(ProgramResultWire::InPlace(0), u16s),
    ];
    let module = b.finish(vec![second, own, first], gives).expect("fits");
    assert_eq!(module.in_place, [Some(2), None, Some(0)]);
    let on = |x: &[f64]| vec![x.to_vec()];
    write_case(
        "donated",
        &module,
        &[
            // Bits of a number that is not one, and of the least above 0.
            on(&[32705.0, 1.0, 3.0, 4.0, 65535.0, 6.0]),
            on(&[7.0, 8.0]),
            on(&[1.0, 2143289345.0, 3.0, 4.0]),
        ],
        &[
            on(&[14.0, 2143289345.0, 16.0, 4.0]),
            on(&[14.0, 16.0]),
            on(&[32705.0, 1.0, 9.0, 9.0, 65535.0, 6.0]),
        ],
        0.0,
    );
}
