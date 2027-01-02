//! **A program that reads each value twice, forty times over.** There are 2^40 ways through it, so
//! a question that goes back along each does not come to its end.
use coral_tpu_program::lines::{BinaryOp, Line, Number, ProgramText, ProgramValue};
use coral_tpu_validate::every_run::steady_values;
use coral_tpu_words::shapes::Element::F32;

#[test]
fn the_larger_of_a_value_and_itself_is_asked_once() {
    let value = |line| ProgramValue {
        element: F32,
        shape: vec![4],
        line,
    };
    let zero = Number::Whole {
        minus: false,
        size: 0,
    };
    let mut values = vec![value(Line::Constant(zero))];
    for x in 0..40 {
        values.push(value(Line::Binary(BinaryOp::Maximum, x, x)));
    }
    let t = ProgramText {
        chips: 1,
        into: vec![],
        values,
        results: vec![40],
        kernels: vec![],
    };
    assert_eq!(steady_values(&t), Some(vec![true; 41]));
}
