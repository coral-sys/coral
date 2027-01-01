//! Operations on each element alone: every one, on every element type that the builder lets it
//! have.
use super::numbers::{half_step, indices, least, most, named, signed, some, width, wrapped, ALL};
use crate::cases::{given, on_one_chip};
use crate::ir::{is_float, BinaryOperation, Element, Order, UnaryOperation, Val};

#[test]
fn an_iota_counts_along_its_dimension() {
    for element in ALL.into_iter().filter(|e| *e != Element::Bool) {
        let shape = [2, 3, 4];
        let wanted: Vec<Vec<f64>> = (0..3)
            .map(|dim| indices(&shape).iter().map(|at| at[dim] as f64).collect())
            .collect();
        on_one_chip(&named("iota", element), &[], &wanted, 0.0, |b, _| {
            (0..3).map(|dim| b.iota(element, &shape, dim)).collect()
        });
    }
}

/// Each type to each other, by numbers that both have.
#[test]
fn a_conversion_keeps_the_numbers_that_both_types_have() {
    for from in ALL {
        let others: Vec<Element> = ALL.into_iter().filter(|e| *e != from).collect();
        let numbers = |to: Element| {
            let below = |e| is_float(e) || signed(e);
            if from == Element::Bool || to == Element::Bool {
                vec![0.0, 1.0, 1.0, 0.0]
            } else if below(from) && below(to) {
                vec![0.0, 1.0, -6.0, 96.0]
            } else {
                vec![0.0, 1.0, 6.0, 96.0]
            }
        };
        let wanted: Vec<Vec<f64>> = others.iter().map(|to| numbers(*to)).collect();
        let inputs: Vec<_> = wanted
            .iter()
            .map(|x| given(from, &[4], x.clone()))
            .collect();
        on_one_chip(&named("convert", from), &inputs, &wanted, 0.0, |b, x| {
            others
                .iter()
                .zip(x)
                .map(|(to, v)| b.convert(*v, *to))
                .collect()
        });
    }
}

/// What the other type has not: a float goes to the nearest one, and from the middle to the even
/// one; to an integer the part behind the point is dropped.
#[test]
fn a_conversion_rounds() {
    let part = |k: f64| 1.0 + k / 256.0;
    let x = given(
        Element::F32,
        &[4],
        vec![part(1.0), part(3.0), part(3.5), -part(1.5)],
    );
    let y = given(Element::F32, &[4], vec![2.75, -2.75, 0.5, -0.5]);
    let wanted = [
        vec![1.0, part(4.0), part(4.0), -part(2.0)],
        vec![2.0, -2.0, 0.0, 0.0],
    ];
    on_one_chip("convert-rounds", &[x, y], &wanted, 0.0, |b, _| {
        Ok(vec![
            b.convert(Val(0), Element::Bf16)?,
            b.convert(Val(1), Element::I32)?,
        ])
    });
}

/// Bits that no arithmetic keeps are among them: the least number above 0, which some chips take
/// for 0.
#[test]
fn bits_stay_under_another_type() {
    let tiny = |e: i32| 2f64.powi(e);
    let pairs = [
        (
            Element::U16,
            Element::Bf16,
            vec![0x3F80, 0xC040, 0x0001, 0x7F80],
            vec![1.0, -3.0, tiny(-133), f64::INFINITY],
        ),
        (
            Element::U16,
            Element::F16,
            vec![0x3C00, 0xC200, 0x0001, 0x7C00],
            vec![1.0, -3.0, tiny(-24), f64::INFINITY],
        ),
        (
            Element::U32,
            Element::F32,
            vec![0x3F80_0000, 0xC040_0000, 1, 0x7F80_0000],
            vec![1.0, -3.0, tiny(-149), f64::INFINITY],
        ),
        (
            Element::U8,
            Element::F8E4M3Fn,
            vec![0x38, 0xC4, 0x01, 0x7E],
            vec![1.0, -3.0, tiny(-9), 448.0],
        ),
        (
            Element::U32,
            Element::I32,
            vec![5, u32::MAX, 1 << 31, 0],
            vec![5.0, -1.0, -(2f64.powi(31)), 0.0],
        ),
        (
            Element::I8,
            Element::U8,
            vec![5, 0, 1, 127],
            vec![5.0, 0.0, 1.0, 127.0],
        ),
    ];
    for (whole, other, bits, numbers) in pairs {
        let bits: Vec<f64> = bits.into_iter().map(f64::from).collect();
        let inputs = [
            given(whole, &[4], bits.clone()),
            given(other, &[4], numbers.clone()),
        ];
        let name = named(&format!("bits-{whole:?}"), other);
        on_one_chip(&name, &inputs, &[numbers, bits], 0.0, |b, _| {
            Ok(vec![b.bits_as(Val(0), other)?, b.bits_as(Val(1), whole)?])
        });
    }
}

#[test]
fn a_function_of_each_element() {
    type Of = fn(f64) -> f64;
    let functions: [(UnaryOperation, Of); 6] = [
        (UnaryOperation::Negate, |x| -x),
        (UnaryOperation::Exponential, f64::exp),
        (UnaryOperation::Log, f64::ln),
        (UnaryOperation::LogPlusOne, f64::ln_1p),
        (UnaryOperation::Sqrt, f64::sqrt),
        (UnaryOperation::Rsqrt, |x| 1.0 / x.sqrt()),
    ];
    for element in ALL.into_iter().filter(|e| is_float(*e)) {
        for (op, f) in functions {
            let mut x = vec![0.25, 0.5, 1.0, 1.75, 2.5, 3.5];
            match op {
                UnaryOperation::Log | UnaryOperation::Sqrt | UnaryOperation::Rsqrt => {}
                // Near 0, too, where the sum with 1 would lose what the operation is for.
                UnaryOperation::LogPlusOne => x.extend([-0.25, -0.5, 1.0 / 512.0]),
                _ => x.extend([-0.25, -1.0, -2.5]),
            }
            let wanted = x.iter().map(|v| f(*v)).collect();
            // One rounding, and in f32 the few last places that a library's function is off.
            let tolerance = half_step(element) + 5e-7;
            let x = given(element, &[x.len() as u64], x);
            let name = named(&format!("unary-{op:?}"), element);
            on_one_chip(&name, &[x], &[wanted], tolerance, |b, _| {
                Ok(vec![b.unary(op, Val(0))?])
            });
        }
    }
}

#[test]
fn the_functions_of_whole_numbers() {
    for element in ALL.into_iter().filter(|e| !is_float(*e)) {
        let x: Vec<i128> = match element {
            Element::Bool => vec![0, 1],
            e if signed(e) => vec![0, 1, -7, 100, -(1 << (width(e) - 1))],
            _ => vec![0, 1, 7, 100],
        };
        let numbers: Vec<f64> = x.iter().map(|v| *v as f64).collect();
        // The largest i64 is no f64.
        let not = |v: &i128| match element {
            Element::I64 if *v < -(1 << 52) => f64::NAN,
            e => wrapped(e, !*v),
        };
        let mut wanted = vec![x.iter().map(not).collect::<Vec<f64>>()];
        if element != Element::Bool {
            wanted.push(x.iter().map(|v| wrapped(element, -v)).collect());
        }
        let x = given(element, &[x.len() as u64], numbers);
        on_one_chip(&named("not", element), &[x], &wanted, 0.0, |b, _| {
            let mut made = vec![b.unary(UnaryOperation::Not, Val(0))?];
            if element != Element::Bool {
                made.push(b.unary(UnaryOperation::Negate, Val(0))?);
            }
            Ok(made)
        });
    }
}

#[test]
fn two_floats() {
    type Of = fn(f64, f64) -> f64;
    let functions: [(BinaryOperation, Of); 6] = [
        (BinaryOperation::Add, |a, b| a + b),
        (BinaryOperation::Subtract, |a, b| a - b),
        (BinaryOperation::Multiply, |a, b| a * b),
        (BinaryOperation::Divide, |a, b| a / b),
        (BinaryOperation::Maximum, f64::max),
        (BinaryOperation::Minimum, f64::min),
    ];
    let a = vec![6.0, -5.0, 3.5, 0.5, -7.0];
    let b = vec![4.0, 2.0, -0.5, 3.0, -7.0];
    for element in ALL.into_iter().filter(|e| is_float(*e)) {
        let inputs = [
            given(element, &[5], a.clone()),
            given(element, &[5], b.clone()),
        ];
        let wanted: Vec<Vec<f64>> = functions
            .iter()
            .map(|(_, f)| a.iter().zip(&b).map(|(a, b)| f(*a, *b)).collect())
            .collect();
        // One rounding.
        let tolerance = half_step(element);
        on_one_chip(
            &named("binary", element),
            &inputs,
            &wanted,
            tolerance,
            |b, _| {
                functions
                    .iter()
                    .map(|(op, _)| b.binary(*op, Val(0), Val(1)))
                    .collect()
            },
        );
    }
}

#[test]
fn two_whole_numbers() {
    type Of = fn(i128, i128) -> i128;
    let functions: [(BinaryOperation, Of); 9] = [
        (BinaryOperation::Add, |a, b| a + b),
        (BinaryOperation::Subtract, |a, b| a - b),
        (BinaryOperation::Multiply, |a, b| a * b),
        (BinaryOperation::Divide, |a, b| a / b),
        (BinaryOperation::Maximum, i128::max),
        (BinaryOperation::Minimum, i128::min),
        (BinaryOperation::And, |a, b| a & b),
        (BinaryOperation::Or, |a, b| a | b),
        (BinaryOperation::Xor, |a, b| a ^ b),
    ];
    for element in ALL.into_iter().filter(|e| !is_float(*e)) {
        let of_bits = element == Element::Bool;
        // The sums and products of the large ones do not fit and wrap.
        let (a, b): (Vec<i128>, Vec<i128>) = if of_bits {
            (vec![0, 0, 1, 1], vec![0, 1, 0, 1])
        } else if signed(element) {
            let big = 1 << (width(element) - 2);
            (
                vec![7, -7, big, -big, 0, 100],
                vec![2, 2, big, -big / 2, 5, -7],
            )
        } else {
            let big = 1 << (width(element) - 1);
            (vec![7, 2, big, 3, 0, 100], vec![2, 7, big, big, 5, 7])
        };
        let numbers = |x: &Vec<i128>| {
            given(
                element,
                &[x.len() as u64],
                x.iter().map(|v| *v as f64).collect::<Vec<_>>(),
            )
        };
        let used = &functions[if of_bits { 4 } else { 0 }..];
        let wanted: Vec<Vec<f64>> = used
            .iter()
            .map(|(_, f)| {
                a.iter()
                    .zip(&b)
                    .map(|(a, b)| wrapped(element, f(*a, *b)))
                    .collect()
            })
            .collect();
        let name = named("binary", element);
        on_one_chip(&name, &[numbers(&a), numbers(&b)], &wanted, 0.0, |b, _| {
            used.iter()
                .map(|(op, _)| b.binary(*op, Val(0), Val(1)))
                .collect()
        });
    }
}

/// By as many places as there are and more, too: then nothing is left.
#[test]
fn bits_are_shifted() {
    for element in ALL
        .into_iter()
        .filter(|e| !is_float(*e) && *e != Element::Bool)
    {
        let bits = width(element);
        // Whole multiples of 4096, so that an f64 has what is left of an i64.
        let unit: i128 = if bits > 16 { 4096 } else { 1 };
        let x: Vec<i128> = [3, 5, 100, 1, 1, 3, 101].map(|v| v * unit).to_vec();
        let x: Vec<i128> = if signed(element) {
            x.iter().map(|v| -v).collect()
        } else {
            x
        };
        let by = [0, 1, 3, bits - 1, bits, bits + 5, 2];
        let raw = |v: i128| v.rem_euclid(1 << bits);
        let of = |f: &dyn Fn(i128, u32) -> i128| -> Vec<f64> {
            x.iter()
                .zip(by)
                .map(|(v, n)| {
                    if n >= bits {
                        0.0
                    } else {
                        wrapped(element, f(raw(*v), n))
                    }
                })
                .collect()
        };
        let wanted = [of(&|v, n| v >> n)];
        let numbers = |x: Vec<f64>| given(element, &[7], x);
        let inputs = [
            numbers(x.iter().map(|v| *v as f64).collect()),
            numbers(by.map(f64::from).to_vec()),
        ];
        on_one_chip(&named("shift", element), &inputs, &wanted, 0.0, |b, _| {
            Ok(vec![b.binary(
                BinaryOperation::ShiftRightLogical,
                Val(0),
                Val(1),
            )?])
        });
    }
}

#[test]
fn a_comparison_and_a_choice() {
    type Of = fn(&f64, &f64) -> bool;
    let orders: [(Order, Of); 6] = [
        (Order::Eq, f64::eq),
        (Order::Ne, f64::ne),
        (Order::Lt, f64::lt),
        (Order::Le, f64::le),
        (Order::Gt, f64::gt),
        (Order::Ge, f64::ge),
    ];
    for element in ALL {
        // The largest number of an unsigned type would be a negative one of a signed type.
        let far = if element == Element::I64 {
            1.0
        } else {
            most(element)
        };
        let a = vec![0.0, 1.0, 1.0, far, least(element)];
        let b = vec![1.0, 0.0, 1.0, 0.0, 1.0];
        let mut wanted: Vec<Vec<f64>> = orders
            .iter()
            .map(|(_, f)| {
                a.iter()
                    .zip(&b)
                    .map(|(a, b)| f64::from(u8::from(f(a, b))))
                    .collect()
            })
            .collect();
        let (yes, no) = (some(element, 5), some(element, 10)[5..].to_vec());
        let on = [1.0, 0.0, 0.0, 1.0, 1.0];
        wanted.push(
            (0..5)
                .map(|i| if on[i] == 1.0 { yes[i] } else { no[i] })
                .collect(),
        );
        let inputs = [
            given(element, &[5], a),
            given(element, &[5], b),
            given(Element::Bool, &[5], on),
            given(element, &[5], yes),
            given(element, &[5], no),
        ];
        on_one_chip(&named("compare", element), &inputs, &wanted, 0.0, |b, _| {
            let mut made: Vec<Val> = vec![];
            for (order, _) in orders {
                made.push(b.compare(order, Val(0), Val(1))?);
            }
            made.push(b.select(Val(2), Val(3), Val(4))?);
            Ok(made)
        });
    }
}

/// A NaN is no number, not even itself: so an input that is one arrives as one.
#[test]
fn a_nan_that_is_fed_is_equal_to_nothing() {
    for element in [Element::Bf16, Element::F32] {
        let x = given(element, &[3], [1.0, f64::NAN, 0.0]);
        let wanted = [vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 0.0], vec![0.0; 3]];
        on_one_chip(&named("nan", element), &[x], &wanted, 0.0, |b, v| {
            [Order::Eq, Order::Ne, Order::Lt]
                .iter()
                .map(|order| b.compare(*order, v[0], v[0]))
                .collect()
        });
    }
}
