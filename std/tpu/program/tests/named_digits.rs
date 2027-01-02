//! **Two constants that would be written alike.** `2 root(2 / pi)` is a number that no digits are,
//! and the printer writes 16 digits for it. The decimal with these digits is another number, so the
//! printer refuses it.
use coral_tpu_program::lines::{Line, Number, ProgramText, ProgramValue};
use coral_tpu_program::text::print::print;
use coral_tpu_words::shapes::Element;

const DIGITS: u64 = 595_769_121_605_731;

/// What the printer says of a program that gives this constant back: its value 1.
fn written(element: Element, n: Number) -> Result<String, usize> {
    let value = |line| ProgramValue {
        element,
        shape: vec![2, 3],
        line,
    };
    let bytes = print(&ProgramText {
        chips: 2,
        into: vec![None],
        values: vec![value(Line::Argument(0)), value(Line::Constant(n))],
        results: vec![1],
        kernels: vec![],
    })?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn decimal(whole: u64, part: u64, places: u32, power: u64) -> Number {
    Number::Decimal {
        minus: false,
        whole,
        part,
        places,
        low: false,
        power,
    }
}

#[test]
fn a_decimal_with_the_digits_of_a_named_number_is_refused() {
    use Element::{Bf16, F16, F32, F8E4M3Fn};
    for element in [Bf16, F16, F32, F8E4M3Fn] {
        assert_eq!(written(element, decimal(1, DIGITS, 15, 0)), Err(1));
        let named = written(element, Number::TwiceRootOfTwoOverPi).expect("the number itself");
        assert!(named.contains("dense<1.595769121605731e0>"));
    }
}

/// Each differs in one field, and is written apart.
#[test]
fn its_neighbours_are_taken() {
    let named = written(Element::F32, Number::TwiceRootOfTwoOverPi).expect("the number itself");
    let signed = |minus, low| Number::Decimal {
        minus,
        whole: 1,
        part: DIGITS,
        places: 15,
        low,
        power: 0,
    };
    for near in [
        signed(true, false),
        signed(false, true),
        decimal(2, DIGITS, 15, 0),
        decimal(1, DIGITS + 1, 15, 0),
        decimal(1, DIGITS, 16, 0),
        decimal(1, DIGITS, 15, 1),
    ] {
        assert_ne!(written(Element::F32, near).expect("a neighbour"), named);
    }
}
