//! Ports and outputs of rows: whole, columns of a wider one, shared, a word an item, picked by a
//! word.
use super::by_hand::Hand;
use super::{any_bits, bf16_bits, case, numbers, row};
use crate::cases::shown;
use crate::ir::Element::{self, Bf16, I32, I64, U16};
use crate::ir::{Module, Operation};
use crate::why::EmitError;
use coral_plan_schema::program::ProgramResultWire;

/// How far one rounding to bf16 may be off: half of the last of its 8 bits, so 2^-8 of the number.
/// What is computed before it in f32 is off by some 2^-24 a step, for which 2^-16 is room.
pub(super) const ONCE: f64 = 1.0 / 256.0 + 1.0 / 65_536.0;

/// `x / sqrt(mean(x^2) + 1/100000) * w`.
fn normed(x: &[f64], w: &[f64]) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let by = (mean + 1e-5).sqrt();
    x.iter().zip(w).map(|(v, w)| v / by * w).collect()
}

/// For each output of `w` the sum of its row times `x`.
pub(super) fn product(x: &[f64], w: &[f64]) -> Vec<f64> {
    let rows = w.chunks(x.len());
    rows.map(|w| x.iter().zip(w).map(|(a, b)| a * b).sum())
        .collect()
}

pub(super) fn each_row(rows: usize, of: impl FnMut(usize) -> Vec<f64>) -> Vec<f64> {
    (0..rows).flat_map(of).collect()
}

fn norm_from(first: u64) -> Hand {
    let mut h = Hand::new(3, first);
    let (x, w, y) = (
        h.array(Bf16, &[3, 8]),
        h.array(Bf16, &[8]),
        h.array(Bf16, &[3, 8]),
    );
    let args = [h.row(x, Bf16, 8), h.shared(w, Bf16, 0, 8)];
    let made = h.node("coral/rms-norm", &[1, 8, 1, 100_000, 0], &args, 8);
    h.store(y, Bf16, 8, made);
    h
}

#[test]
fn a_norm_takes_its_row_and_its_weight() {
    let module = norm_from(0).module().expect("a norm");
    let slots: Vec<(u32, bool)> = module.takes.iter().map(|t| (t.slot, t.donated)).collect();
    assert_eq!(slots, [(0, false), (1, false)]);
    assert_eq!(module.gives[0].into, ProgramResultWire::Fresh(2));
    let (x, w) = (numbers(24, 1), numbers(8, 2));
    let y = each_row(3, |t| normed(row(&x, 8, t), &w));
    case("unit-norm", &module, &[x, w], &[y], ONCE);
}

/// The text is a kernel's name, so it says nothing of where the unit stands.
#[test]
fn the_same_unit_over_other_buffers_has_the_same_text() {
    let (one, other) = (norm_from(0), norm_from(4_711));
    assert_ne!(one.contract, other.contract);
    let text = |h: &Hand| h.module().expect("a norm").text();
    assert_eq!(text(&one), text(&other));
}

/// `y = x * w` for `w` of 6 outputs, with the two inputs of the body as given.
pub(super) fn product_of(swapped: bool) -> Hand {
    product_by("coral/matmul", swapped)
}

/// The same by operator `id`, whose first word is 1.
fn product_by(id: &str, swapped: bool) -> Hand {
    let mut h = Hand::new(6, 0);
    let (x, w) = (h.array(Bf16, &[6, 6]), h.array(Bf16, &[6, 6]));
    let y = h.array(Bf16, &[6, 6]);
    let mut args = [h.row(x, Bf16, 6), h.shared(w, Bf16, 0, 36)];
    if swapped {
        args.swap(0, 1);
    }
    let made = h.node(id, &[1, 6, 6, 0], &args, 6);
    h.store(y, Bf16, 6, made);
    h
}

#[test]
fn a_product_takes_its_row_and_then_its_weight() {
    let module = product_of(false).module().expect("a product");
    let (x, w) = (numbers(36, 3), numbers(36, 4));
    let y = each_row(6, |t| product(row(&x, 6, t), &w));
    case("unit-product", &module, &[x, w], &[y], ONCE);
    // The weight is not a row an item, so the two cannot change places unseen.
    assert!(product_of(true).module().is_err());
}

/// A product by groups of which there is one is the product, over a weight of 16-bit numbers that
/// stands in an array as a matrix or in one of another shape.
#[test]
fn a_grouped_product_with_one_group_has_the_products_text() {
    let (grouped, plain) = ("coral/grouped-matmul", "coral/matmul");
    let text = |id| product_by(id, false).module().expect("a product").text();
    assert_eq!(text(grouped), text(plain));
    let in_a_list = |id: &str| {
        let mut h = Hand::new(3, 0);
        let (x, w) = (h.array(Bf16, &[3, 4]), h.array(Bf16, &[2, 3, 4]));
        let y = h.array(Bf16, &[3, 6]);
        let args = [h.row(x, Bf16, 4), h.shared(w, Bf16, 0, 24)];
        let made = h.node(id, &[1, 6, 4, 0], &args, 6);
        h.store(y, Bf16, 6, made);
        h.module().expect("a product")
    };
    let module = in_a_list(grouped);
    assert_eq!(module.text(), in_a_list(plain).text());
    let (x, w) = (numbers(12, 8), numbers(24, 9));
    let y = each_row(3, |t| product(row(&x, 4, t), &w));
    case("unit-grouped-product", &module, &[x, w], &[y], ONCE);
}

#[test]
fn a_lookup_reads_one_word_a_row() {
    let mut h = Hand::new(4, 0);
    let (tokens, table) = (h.array(I32, &[4]), h.array(Bf16, &[5, 3]));
    let out = h.array(Bf16, &[4, 3]);
    let args = [h.row(tokens, I32, 1), h.shared(table, Bf16, 0, 15)];
    let made = h.node("coral/lookup", &[1, 5, 3], &args, 3);
    h.store(out, Bf16, 3, made);
    let module = h.module().expect("a lookup");
    let table = numbers(15, 5);
    let named = [3, 0, 4, 3];
    let found = each_row(4, |t| row(&table, 3, named[t]).to_vec());
    let named = named.map(|t| t as f64).to_vec();
    case("unit-lookup", &module, &[named, table], &[found], 0.0);
}

/// **The experts of a token out of a table whose numbers have bounds**: i64, of which 0 to 255 are
/// numbers, left as i32. As an output such a format is refused.
#[test]
fn a_lookup_reads_numbers_with_bounds() {
    let made = |left: bool| {
        let mut h = Hand::new(4, 0);
        let (tokens, table) = (h.array(I32, &[4]), h.array(I64, &[5, 3]));
        let out = h.array(I32, &[4, 3]);
        let token = h.row(tokens, I32, 1);
        let of = h.shared(table, I64, 0, 15);
        h.read_last_as("coral/i64-within");
        let found = h.node("coral/lookup", &[1, 5, 3], &[token, of], 3);
        h.store(out, I32, 3, found);
        if left {
            let bounded = h.contract.inputs[1].view.codec;
            h.contract.outputs[0].view.codec = bounded;
        }
        h.module()
    };
    let module = made(false).expect("a lookup");
    let table: Vec<f64> = (0..15).map(|i| f64::from(i * 17 % 256)).collect();
    let named = [3, 0, 4, 3];
    let found = each_row(4, |t| row(&table, 3, named[t]).to_vec());
    let named = named.map(|t| t as f64).to_vec();
    case(
        "unit-lookup-within",
        &module,
        &[named, table],
        &[found],
        0.0,
    );
    let why = format!("{:?}", made(true).expect_err("an output with bounds"));
    assert!(why.contains("a format that no array has"), "{why}");
}

/// The words of V4, and the experts that a table names for each.
const WORDS: usize = 129_280;
const NAMED: usize = 6;

/// A look-up of `rows` tokens in a table of 64-bit numbers that lies in an array of this element
/// and shape, its format by this name.
fn in_halves(rows: usize, array: (Element, [u64; 2]), format: &str) -> Result<Module, EmitError> {
    let mut h = Hand::new(rows as i64, 0);
    let (rows, count) = (rows as u64, (WORDS * NAMED) as i64);
    let (tokens, table) = (h.array(I32, &[rows]), h.array(array.0, &array.1));
    let out = h.array(I32, &[rows, NAMED as u64]);
    let token = h.row(tokens, I32, 1);
    let of = h.shared(table, I64, 0, count);
    h.read_last_as(format);
    let words = [1, WORDS as u64, NAMED as u64];
    let found = h.node("coral/lookup", &words, &[token, of], NAMED as i64);
    h.store(out, I32, NAMED as i64, found);
    h.module()
}

/// **V4's table of named experts in 32-bit words**, at its own size and for both steps: the rows
/// are taken first, its first and its last among them, and then the low half of each number. No
/// number of the text has 64 bits. Read the other way round, the high half first, every name would
/// be 0. One high half is not 0: there the contract has no number, and the text is free to give the
/// low one.
#[test]
fn a_table_in_halves_gives_the_rows_of_its_tokens() {
    let half = [WORDS as u64, 2 * NAMED as u64];
    let name = |word: usize, at: usize| (word * 7 + at * 41) % 256;
    let mut table: Vec<f64> = (0..WORDS * NAMED)
        .flat_map(|i| [name(i / NAMED, i % NAMED) as f64, 0.0])
        .collect();
    // The last number of word 5 is none: nobody is owed one.
    let high = 2 * (5 * NAMED + NAMED - 1) + 1;
    (table[high - 1], table[high]) = (3.0, 1.0);
    for rows in [32, 1_024] {
        let module = in_halves(rows, (I32, half), "coral/i64-within").expect("a look-up");
        let text = shown(&module);
        assert!(!text.contains("xi64>"), "a number of 64 bits:\n{text}");
        let whole = text.matches("tensor<129280x12xi32>").count();
        assert_eq!(
            whole, 2,
            "the table comes in and its rows are taken, nothing else:\n{text}"
        );
        let mut named: Vec<usize> = (0..rows).map(|t| (t * 50_021 + 11) % WORDS).collect();
        (named[0], named[1], named[2]) = (0, WORDS - 1, 5);
        let found = each_row(rows, |t| {
            let mut own: Vec<f64> = (0..NAMED).map(|at| name(named[t], at) as f64).collect();
            if named[t] == 5 {
                own[NAMED - 1] = 3.0;
            }
            own
        });
        let named = named.iter().map(|t| *t as f64).collect();
        let case_of = format!("unit-lookup-in-halves-{rows}");
        case(&case_of, &module, &[named, table.clone()], &[found], 0.0);
    }
}

/// **Halves are read where the format bounds the numbers, and there alone**: a plain i64 whose high
/// half may be anything is refused, and so is a table of another shape.
#[test]
fn halves_of_numbers_without_bounds_are_refused() {
    let half = [WORDS as u64, 2 * NAMED as u64];
    let why = |array, format: &str| {
        let made = in_halves(32, array, format);
        format!("{:?}", made.map(|_| ()).expect_err("a refusal"))
    };
    let plain = why((I32, half), "coral/i64");
    assert!(plain.contains("of another format"), "{plain}");
    let turned = why((I32, [half[1], half[0]]), "coral/i64-within");
    assert!(turned.contains("another shape"), "{turned}");
    let short = why((I32, [half[0], half[1] - 1]), "coral/i64-within");
    assert!(short.contains("not every item reads whole"), "{short}");
}

/// A residual sum behind a gated product of a normed row: six operators, one result. What lies
/// between is stored nowhere.
#[test]
fn a_body_of_six_operators_stores_one_value() {
    let mut h = Hand::new(3, 0);
    let (x, scale) = (h.array(Bf16, &[3, 4]), h.array(Bf16, &[4]));
    // The gate's weight and the other one's, one behind the other.
    let (gate_up, down) = (h.array(Bf16, &[10, 4]), h.array(Bf16, &[4, 5]));
    let y = h.array(Bf16, &[3, 4]);
    let whole = h.row(x, Bf16, 4);
    let scale = h.shared(scale, Bf16, 0, 4);
    let (gate, up) = (
        h.shared(gate_up, Bf16, 0, 20),
        h.shared(gate_up, Bf16, 20, 20),
    );
    let down = h.shared(down, Bf16, 0, 20);
    let args = [whole.clone(), scale];
    let n = h.node("coral/rms-norm", &[1, 4, 1, 100_000, 0], &args, 4);
    let g = h.node("coral/matmul", &[1, 5, 4, 0], &[n.clone(), gate], 5);
    let u = h.node("coral/matmul", &[1, 5, 4, 0], &[n, up], 5);
    let a = h.node("coral/gated-silu", &[5, 0], &[g, u], 5);
    let d = h.node("coral/matmul", &[1, 4, 5, 0], &[a, down], 4);
    let s = h.node("coral/add", &[4, 2, 0], &[whole, d], 4);
    h.store(y, Bf16, 4, s);
    let module = h.module().expect("a gated block");
    assert_eq!((module.inputs.len(), module.outputs.len()), (4, 1));
    let small = |x: Vec<f64>| x.iter().map(|v| v / 8.0).collect::<Vec<f64>>();
    let (x, scale) = (numbers(12, 6), small(numbers(4, 7)));
    let (gate_up, down) = (small(numbers(40, 8)), small(numbers(20, 9)));
    // Beside each number the most that the roundings before it may have moved it: a value of a
    // product gets that of its inputs times the weights, and one rounding more.
    let off = |x: &[f64], from: Vec<f64>| -> Vec<f64> {
        let one = |(x, e): (&f64, f64)| e + ONCE * (x.abs() + e);
        x.iter().zip(from).map(one).collect()
    };
    let size = |w: &[f64]| w.iter().map(|v| v.abs()).collect::<Vec<f64>>();
    let mut limit: f64 = 0.0;
    let y = each_row(3, |t| {
        let n = normed(row(&x, 4, t), &scale);
        let n_off = off(&n, vec![0.0; 4]);
        let (gate, up) = (&gate_up[..20], &gate_up[20..]);
        let (g, u) = (product(&n, gate), product(&n, up));
        let g_off = off(&g, product(&n_off, &size(gate)));
        let u_off = off(&u, product(&n_off, &size(up)));
        let silu = |v: f64| v / (1.0 + (-v).exp());
        let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        // The slope of silu is nowhere above 1.1.
        let from =
            (0..5).map(|i| 1.1 * g_off[i] * (u[i].abs() + u_off[i]) + silu(g[i]).abs() * u_off[i]);
        let a_off = off(&a, from.collect());
        let d = product(&a, &down);
        let d_off = off(&d, product(&a_off, &size(&down)));
        let y: Vec<f64> = d.iter().zip(row(&x, 4, t)).map(|(a, b)| a + b).collect();
        for (y, e) in y.iter().zip(off(&y, d_off)) {
            limit = limit.max(e / y.abs().max(1.0));
        }
        y
    });
    assert!(limit < 0.25, "a limit that shows nothing: {limit}");
    case(
        "unit-gated-block",
        &module,
        &[x, scale, gate_up, down],
        &[y],
        limit,
    );
}

/// Columns of a wider row, and two results side by side in one array.
#[test]
fn columns_are_cut_out_and_put_together() {
    let mut h = Hand::new(3, 0);
    let (x, y) = (h.array(U16, &[3, 2, 4]), h.array(U16, &[3, 6]));
    let (high, low) = (h.columns(x, Bf16, (8, 5, 3)), h.columns(x, Bf16, (8, 0, 3)));
    h.store_columns(y, Bf16, (6, 3, 3), low);
    h.store_columns(y, Bf16, (6, 0, 3), high);
    let module = h.module().expect("a copy");
    assert_eq!(module.gives[0].into, ProgramResultWire::Fresh(1));
    assert_eq!(
        (module.inputs[0].element, module.gives[0].array.element),
        (U16, U16)
    );
    let x = any_bits(24);
    let y = each_row(3, |t| [&row(&x, 8, t)[5..8], &row(&x, 8, t)[0..3]].concat());
    case("unit-columns", &module, &[x], &[y], 0.0);
}

/// The rows of another count than the unit's, by the words of a table.
#[test]
fn a_row_is_picked_by_its_word() {
    let mut h = Hand::new(3, 0);
    let (words, x) = (h.array(I32, &[3]), h.array(U16, &[5, 4]));
    let y = h.array(U16, &[3, 4]);
    let found = h.picked(x, Bf16, 4, words, 5);
    h.store(y, Bf16, 4, found);
    let module = h.module().expect("a pick");
    let x = any_bits(20);
    let named = [4, 1, 2];
    let y = each_row(3, |t| row(&x, 4, named[t]).to_vec());
    let named = named.map(|t| t as f64).to_vec();
    case("unit-picked", &module, &[named, x], &[y], 0.0);
}

/// An array of which the unit writes some columns goes in for good, as integers, and the others
/// keep their bits: a NaN with a payload and a denormal too.
#[test]
fn an_array_that_is_written_in_part_comes_back_in_place() {
    let mut h = Hand::new(2, 0);
    let (x, y) = (h.array(U16, &[2, 3]), h.array(U16, &[4, 5]));
    let value = h.row(x, Bf16, 3);
    // Rows 1 and 2, columns 1 to 3.
    h.store_columns(y, Bf16, (5, 5 + 1, 3), value);
    let module = h.module().expect("a store into a part");
    assert_eq!(module.gives[0].into, ProgramResultWire::InPlace(1));
    assert!(module.takes[1].donated);
    assert!(module
        .steps
        .iter()
        .all(|s| s.op != Operation::BitcastConvert));
    let x = any_bits(6);
    let old = any_bits(20);
    let mut new = old.clone();
    for t in 0..2 {
        new[5 * (t + 1) + 1..5 * (t + 1) + 4].copy_from_slice(row(&x, 3, t));
    }
    case("unit-part-in-place", &module, &[x, old], &[new], 0.0);
}

/// Each chip that has all of every array does the same.
#[test]
fn whole_arrays_are_worked_on_by_every_chip() {
    let module = norm_from(0).on(4).expect("a norm on four chips");
    let one = norm_from(0).module().expect("a norm");
    assert_eq!((module.chips, &module.steps), (4, &one.steps));
}

/// An input that is both computed on and copied goes in as integers, and only what is computed on
/// is cast.
#[test]
fn an_input_may_be_copied_and_computed_on() {
    let mut h = Hand::new(3, 0);
    let (x, y) = (h.array(U16, &[3, 4]), h.array(U16, &[3, 4]));
    let twice = h.array(Bf16, &[3, 4]);
    let value = h.row(x, Bf16, 4);
    h.store(y, Bf16, 4, value.clone());
    let sum = h.node("coral/add", &[4, 2, 0], &[value.clone(), value], 4);
    h.store(twice, Bf16, 4, sum);
    let module = h.module().expect("a copy and a sum");
    let elements: Vec<_> = module.gives.iter().map(|g| g.array.element).collect();
    assert_eq!(
        (module.inputs[0].element, &elements[..]),
        (U16, &[U16, Bf16][..])
    );
    let x = numbers(12, 15);
    let bits = bf16_bits(&x);
    let doubled = x.iter().map(|v| 2.0 * v).collect();
    case(
        "unit-copy-and-sum",
        &module,
        std::slice::from_ref(&bits),
        &[bits.clone(), doubled],
        0.0,
    );
}

/// A copy of bf16 numbers as bf16: a chip would make its denormals 0. Refused on either side, by
/// name.
#[test]
fn a_copy_of_floats_is_refused() {
    let copy = |from, to| {
        let mut h = Hand::new(3, 0);
        let (x, y) = (h.array(from, &[3, 4]), h.array(to, &[3, 4]));
        let value = h.row(x, Bf16, 4);
        h.store(y, Bf16, 4, value);
        h.module()
    };
    assert!(copy(U16, U16).is_ok());
    for (from, to, over) in [(Bf16, Bf16, 0), (Bf16, U16, 0), (U16, Bf16, 1)] {
        let made = copy(from, to);
        assert!(
            matches!(made, Err(EmitError::View { buffer, why, .. }) if buffer == over && why.contains("copy of an array of floats")),
            "{made:?}"
        );
    }
}
