//! Operations that move elements to other places, and the product.
use super::numbers::{distinct, half_step, indices, named, place, some, ALL};
use crate::cases::{builder, finish, given, on_one_chip, shown};
use crate::ir::{is_float, Element, Val};

/// The numbers of an array of `shape`, whose element at each index is `x` at the place that `from`
/// says.
fn moved(x: &[f64], shape: &[u64], from: impl Fn(&[usize]) -> usize) -> Vec<f64> {
    indices(shape).iter().map(|at| x[from(at)]).collect()
}

#[test]
fn elements_move_to_other_places() {
    for element in ALL {
        let x = some(element, 24);
        let y = some(element, 28)[22..].to_vec();
        let shape = [2, 3, 4];
        let wanted = [
            x.clone(),
            // Two permutations that are not their own inverses, and their results' shapes.
            moved(&x, &[4, 2, 3], |at| place(&shape, &[at[1], at[2], at[0]])),
            moved(&x, &[3, 4, 2], |at| place(&shape, &[at[2], at[0], at[1]])),
            moved(&y, &[2, 2, 3], |at| at[0] * 3 + at[2]),
            moved(&y, &[2, 3, 2], |at| at[0] * 3 + at[1]),
            vec![distinct(element, 22); 4],
            moved(&x, &[2, 1, 4], |at| place(&shape, &[at[0], 1, at[2]])),
            moved(&x, &[2, 3, 2], |at| {
                place(&shape, &[at[0], at[1], at[2] + 1])
            }),
            // The second operand is one entry of the first, so the lengths differ.
            moved(&x, &[2, 4, 4], |at| {
                place(&shape, &[at[0], if at[1] == 3 { 1 } else { at[1] }, at[2]])
            }),
            x.clone(),
            x.clone(),
        ];
        let inputs = [given(element, &shape, x), given(element, &[2, 3], y)];
        on_one_chip(&named("moved", element), &inputs, &wanted, 0.0, |b, v| {
            let (x, y) = (v[0], v[1]);
            let middle = b.slice(x, 1, 1, 2)?;
            let corner = b.slice(y, 0, 0, 1)?;
            let corner = b.slice(corner, 1, 0, 1)?;
            let one = b.reshape(corner, &[])?;
            Ok(vec![
                b.reshape(x, &[6, 1, 4])?,
                b.transpose(x, &[2, 0, 1])?,
                b.transpose(x, &[1, 2, 0])?,
                b.broadcast(y, &[2, 2, 3], &[0, 2])?,
                b.broadcast(y, &[2, 3, 2], &[0, 1])?,
                b.broadcast(one, &[4], &[])?,
                middle,
                b.slice(x, 2, 1, 3)?,
                b.concatenate(&[x, middle], 1)?,
                b.concatenate(&[x], 0)?,
                b.barrier(x)?,
            ])
        });
    }
}

/// An array without elements is made, moved and joined like another.
#[test]
fn an_empty_array() {
    let x = given(Element::F32, &[2, 3], some(Element::F32, 6));
    let wanted = [vec![], x.numbers.clone(), vec![], vec![], vec![0.0; 2]];
    on_one_chip("empty", &[x], &wanted, 0.0, |b, v| {
        let none = b.slice(v[0], 1, 2, 2)?;
        let zero = b.constant(crate::ir::Number::Int(0), Element::F32, &[2, 0])?;
        Ok(vec![
            none,
            b.concatenate(&[none, v[0], zero], 1)?,
            b.transpose(none, &[1, 0])?,
            zero,
            b.reduce(crate::ir::Fold::Add, none, &[1])?,
        ])
    });
}

/// How a product joins its operands: batch and contracted dimensions of each.
struct Product {
    a: &'static [u64],
    b: &'static [u64],
    batch: (&'static [usize], &'static [usize]),
    contract: (&'static [usize], &'static [usize]),
}

const PRODUCTS: [Product; 6] = [
    // Rows by a weight `[out, in]`.
    Product {
        a: &[2, 3],
        b: &[4, 3],
        batch: (&[], &[]),
        contract: (&[1], &[1]),
    },
    // One batch dimension, elsewhere in each.
    Product {
        a: &[2, 3, 4],
        b: &[4, 5, 3],
        batch: (&[1], &[2]),
        contract: (&[2], &[0]),
    },
    // Two of each, in another order than they lie.
    Product {
        a: &[2, 3, 4, 2],
        b: &[2, 4, 3, 2],
        batch: (&[2, 0], &[1, 3]),
        contract: (&[3, 1], &[0, 2]),
    },
    // Batch alone.
    Product {
        a: &[3, 2],
        b: &[3, 4],
        batch: (&[0], &[0]),
        contract: (&[], &[]),
    },
    // Each by each.
    Product {
        a: &[3],
        b: &[2],
        batch: (&[], &[]),
        contract: (&[], &[]),
    },
    // One number.
    Product {
        a: &[2, 3],
        b: &[3, 2],
        batch: (&[], &[]),
        contract: (&[0, 1], &[1, 0]),
    },
];

/// The sum over every pair of indices that agree in the batch and in the contracted dimensions, at
/// the place that `ir.rs` says.
fn product(p: &Product, a: &[f64], b: &[f64]) -> Vec<f64> {
    let left = |shape: &[u64], x: &[usize], y: &[usize]| -> Vec<usize> {
        (0..shape.len())
            .filter(|d| !x.contains(d) && !y.contains(d))
            .collect()
    };
    let (own_a, own_b) = (
        left(p.a, p.batch.0, p.contract.0),
        left(p.b, p.batch.1, p.contract.1),
    );
    let mut shape: Vec<u64> = p.batch.0.iter().map(|d| p.a[*d]).collect();
    shape.extend(own_a.iter().map(|d| p.a[*d]));
    shape.extend(own_b.iter().map(|d| p.b[*d]));
    let mut sums = vec![0.0; shape.iter().product::<u64>() as usize];
    for i in indices(p.a) {
        for j in indices(p.b) {
            let agree = |x: &[usize], y: &[usize]| x.iter().zip(y).all(|(d, e)| i[*d] == j[*e]);
            if agree(p.batch.0, p.batch.1) && agree(p.contract.0, p.contract.1) {
                let mut at: Vec<usize> = p.batch.0.iter().map(|d| i[*d]).collect();
                at.extend(own_a.iter().map(|d| i[*d]));
                at.extend(own_b.iter().map(|d| j[*d]));
                sums[place(&shape, &at)] += a[place(p.a, &i)] * b[place(p.b, &j)];
            }
        }
    }
    sums
}

#[test]
fn a_product_sums_over_its_contracted_dimensions() {
    let types = [
        (Element::Bf16, Element::F32),
        (Element::Bf16, Element::Bf16),
        (Element::F16, Element::F32),
        (Element::F16, Element::F16),
        (Element::F32, Element::F32),
        (Element::F8E4M3Fn, Element::F32),
        (Element::F8E4M3Fn, Element::Bf16),
        (Element::I8, Element::I32),
        (Element::I32, Element::I32),
        (Element::U8, Element::U32),
    ];
    for (from, to) in types {
        // Small whole numbers, whose sums each type here has: the largest is 6 * 3 * 3.
        let low = if from == Element::U8 { 0.0 } else { 1.0 };
        let numbers = |shape: &[u64], step: usize| -> Vec<f64> {
            (0..shape.iter().product::<u64>() as usize)
                .map(|k| ((k * step + k / 4) % 5) as f64 - low)
                .collect()
        };
        let mut inputs = vec![];
        let mut wanted = vec![];
        for p in &PRODUCTS {
            let (a, b) = (numbers(p.a, 3), numbers(p.b, 2));
            wanted.push(product(p, &a, &b));
            inputs.push(given(from, p.a, a));
            inputs.push(given(from, p.b, b));
        }
        assert!(is_float(from) == is_float(to) && half_step(to) < 0.01);
        let name = named(&format!("dot-{from:?}"), to);
        on_one_chip(&name, &inputs, &wanted, 0.0, |b, _| {
            (PRODUCTS.iter().enumerate())
                .map(|(i, p)| {
                    let i = 2 * i as u32;
                    b.dot(Val(i), Val(i + 1), p.batch, p.contract, to)
                })
                .collect()
        });
    }
}

/// Each product of f32 operands asks the chips for all digits; one of bf16 operands leaves it to
/// them.
#[test]
fn a_product_of_f32_operands_asks_for_all_digits() {
    let asked = |element| {
        let inputs = [given(element, &[2, 3], []), given(element, &[4, 3], [])];
        let mut b = builder(1, &inputs);
        let y = b
            .dot(Val(0), Val(1), (&[], &[]), (&[1], &[1]), Element::F32)
            .expect("fits");
        let text = shown(&finish(b, vec![y]));
        text.matches("#stablehlo<precision HIGHEST>").count()
    };
    assert_eq!((asked(Element::F32), asked(Element::Bf16)), (2, 0));
}
