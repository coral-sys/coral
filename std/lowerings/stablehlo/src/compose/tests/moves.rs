//! Units that move numbers: what is moved out of an array of integers stays the bits that it is,
//! and is a number only for what computes on it.
use super::by_hand::Hand;
use super::experts::{over_ranks, RANKS};
use super::rows::each_row;
use super::{any_bits, bf16_bits, case, numbers, row};
use crate::cases::{shown, write_case, OnChips};
use crate::emit::dense::tests::gated_attention::normed_plus_one;
use crate::ir::Element::{Bf16, F32, I32, I64, U16, U32};
use crate::ir::{is_float, Element, Module};
use crate::tests::near::{limit, numbers_of, BF16};
use crate::why::EmitError;
use coral_plan_schema::data::OperandWire;

/// Heads of a row and numbers of a head.
const H: usize = 4;
const D: usize = 6;

/// `cut_gates`: of each head the second half of its `2 D` numbers.
fn cut_gates(from: Element, to: Element) -> Hand {
    let mut h = Hand::new(3, 0);
    let all = (H * D) as u64;
    let (x, gate) = (h.array(from, &[3, 2 * all]), h.array(to, &[3, all]));
    let args = [h.row(x, Bf16, 2 * all as i64)];
    let (heads, dim) = (H as u64, D as u64);
    let words = [heads, 2 * dim, dim, dim];
    let made = h.node("coral/slice", &words, &args, all as i64);
    h.store(gate, Bf16, all as i64, made);
    h
}

fn has_floats(m: &Module) -> bool {
    let made = m.steps.iter().flat_map(|s| &s.results);
    m.inputs.iter().chain(made).any(|t| is_float(t.element))
}

/// The gates come out with the bits that they had, NaNs with a payload and denormals too, and the
/// program names no float: a chip would change them.
#[test]
fn gates_are_cut_out_as_bits() {
    let x = any_bits(3 * H * 2 * D);
    let gates = |t: usize| {
        let heads = row(&x, H * 2 * D, t).chunks(2 * D);
        heads.flat_map(|h| h[D..].to_vec()).collect()
    };
    let gates = each_row(3, gates);
    let module = cut_gates(U16, U16).module().expect("a copy");
    assert!(!has_floats(&module), "{}", shown(&module));
    let given = std::slice::from_ref(&x);
    case(
        "unit-cut-gates",
        &module,
        given,
        std::slice::from_ref(&gates),
        0.0,
    );
}

/// `turn_first`: the first 4 numbers of each head turned, the last 2 as they are, in one array.
fn turn_first() -> Hand {
    let mut h = Hand::new(3, 0);
    let all = (H * D) as i64;
    let (x, cos) = (h.array(U16, &[3, all as u64]), h.array(Bf16, &[3, 4]));
    let (sin, y) = (h.array(Bf16, &[3, 4]), h.array(U16, &[3, all as u64]));
    let args = [
        h.row(x, Bf16, all),
        h.row(cos, Bf16, 4),
        h.row(sin, Bf16, 4),
    ];
    let [x, cos, sin] = args;
    let (heads, dim) = (H as u64, D as u64);
    let first = h.node(
        "coral/slice",
        &[heads, dim, 0, 4],
        std::slice::from_ref(&x),
        16,
    );
    let turned = h.node("coral/rotate", &[1, heads, 4, 0], &[first, cos, sin], 16);
    let rest = h.node("coral/slice", &[heads, dim, 4, 2], &[x], 8);
    let whole = h.node("coral/concat", &[heads, 4, 2], &[turned, rest], all);
    h.store(y, Bf16, all, whole);
    h
}

/// What is computed on becomes numbers, and what stands beside it stays bits.
#[test]
fn a_head_is_turned_in_front_and_moved_behind() {
    let module = turn_first().module().expect("a turn");
    // The last two of each head, as they are cut out.
    let text = shown(&module);
    assert!(text.contains("tensor<12x2xui16>"), "{text}");
    // Whole numbers, so that every product and sum is exact; the last two of a head any bits.
    let (front, behind) = (numbers(3 * H * 4, 21), any_bits(3 * H * 2));
    let (cos, sin) = (numbers(3 * 4, 22), numbers(3 * 4, 23));
    let (mut x, mut y) = (vec![], vec![]);
    for head in 0..3 * H {
        let (a, t) = (row(&front, 4, head), head / H);
        let turned = |i: usize| {
            let across = if i < 2 { -a[i + 2] } else { a[i - 2] };
            a[i] * row(&cos, 4, t)[i] + across * row(&sin, 4, t)[i]
        };
        let turned: Vec<f64> = (0..4).map(turned).collect();
        x.extend([bf16_bits(a), row(&behind, 2, head).to_vec()].concat());
        y.extend([bf16_bits(&turned), row(&behind, 2, head).to_vec()].concat());
    }
    let given = [x, cos, sin];
    case(
        "unit-turn-first",
        &module,
        &given,
        std::slice::from_ref(&y),
        0.0,
    );
}

/// `norm_queries`: the first halves are cut out as bits and normed as numbers.
#[test]
fn what_is_moved_and_then_computed_on_is_a_number() {
    let mut h = Hand::new(3, 0);
    let all = (H * D) as u64;
    let (x, w) = (h.array(U16, &[3, 2 * all]), h.array(Bf16, &[D as u64]));
    let y = h.array(Bf16, &[3, all]);
    let args = [
        h.row(x, Bf16, 2 * all as i64),
        h.shared(w, Bf16, 0, D as i64),
    ];
    let [x, w] = args;
    let (heads, dim, all) = (H as u64, D as u64, all as i64);
    let first = h.node("coral/slice", &[heads, 2 * dim, 0, dim], &[x], all);
    let words = [heads, dim, 3, 2, 0];
    let made = h.node("coral/rms-norm-plus-one", &words, &[first, w], all);
    h.store(y, Bf16, all, made);
    let module = h.module().expect("a norm of cut heads");
    let (x, w) = (numbers(3 * H * 2 * D, 24), numbers(D, 25));
    let first: Vec<f64> = x.chunks(2 * D).flat_map(|h| h[..D].to_vec()).collect();
    let y = normed_plus_one(&first, &w, 1.5, BF16);
    let inputs = [bf16_bits(&x), w];
    let wanted = [numbers_of(&y)];
    case("unit-norm-queries", &module, &inputs, &wanted, limit(&y));
}

/// The bits of a moved number are not those of the same number in a wider format, so it is not
/// stored in one.
#[test]
fn a_moved_number_keeps_its_format() {
    let mut h = Hand::new(3, 0);
    let (x, y) = (h.array(U16, &[3, 4]), h.array(U32, &[3, 2]));
    let args = [h.row(x, Bf16, 4)];
    let made = h.node("coral/slice", &[1, 4, 1, 2], &args, 2);
    h.store(y, F32, 2, made);
    let made = h.module().map(|m| m.steps.len());
    assert!(
        matches!(made, Err(EmitError::Unit { why, .. }) if why.contains("a format it was not made in")),
        "{made:?}"
    );
}

/// Numbers that are only moved travel as integers from argument to result; an array of floats on
/// either side is refused.
#[test]
fn a_moved_copy_of_floats_is_refused() {
    for (from, to, over) in [(Bf16, Bf16, 0), (Bf16, U16, 0), (U16, Bf16, 1)] {
        let made = cut_gates(from, to).module();
        assert!(
            matches!(made, Err(EmitError::View { buffer, why, .. }) if buffer == over && why.contains("copy of an array of floats")),
            "{made:?}"
        );
    }
}

/// The gates of all experts are cut out of their one weight inside the experts' group, which is one
/// value here: so what is cut out is no value that another node could read.
#[test]
fn a_moved_value_inside_a_group_is_refused_by_name() {
    let mut h = over_ranks();
    assert!(h.on(RANKS as u64).is_ok());
    for rank in 0..RANKS {
        // Behind a copy a rank of the weights, six nodes a rank, the gates first.
        let at = RANKS + 6 * rank;
        let gates = OperandWire::Body(at as u64);
        let all = h.contract.body[at].len.linear.constant;
        let twice = [gates.clone(), gates];
        h.node("coral/add", &[all as u64, 2, 0], &twice, all);
    }
    let made = h.on(RANKS as u64).map(|m| m.steps.len());
    assert!(
        matches!(made, Err(EmitError::Unit { why, .. }) if why.contains("inside a group")),
        "{made:?}"
    );
}

/// Angles of positions: rows of a table that is kept as integers, and each half of a row twice. All
/// of it moves numbers, so the program names no float and every bit comes through.
#[test]
fn a_table_of_bits_is_looked_up_as_bits() {
    let unit = |table_as| {
        let mut h = Hand::new(3, 0);
        let (at, table) = (h.array(I64, &[3]), h.array(table_as, &[5, 4]));
        let (cos, sin) = (h.array(U16, &[3, 4]), h.array(U16, &[3, 4]));
        let args = [h.row(at, I64, 1), h.shared(table, Bf16, 0, 20)];
        let found = h.node("coral/lookup", &[1, 5, 4], &args, 4);
        for (to, first) in [(cos, 0), (sin, 2)] {
            let args = std::slice::from_ref(&found);
            let half = h.node("coral/repeat-slice", &[4, first, 2, 2], args, 4);
            h.store(to, Bf16, 4, half);
        }
        h.module().expect("a lookup")
    };
    let module = unit(U16);
    assert!(!has_floats(&module), "{}", shown(&module));
    let table = any_bits(20);
    // The last position is no row of the table: its place is zeros.
    let at = [4, 1, 7];
    let half = |first: usize| {
        each_row(3, |t| match at[t] {
            r if r < 5 => row(&table, 4, r)[first..first + 2].repeat(2),
            _ => vec![0.0; 4],
        })
    };
    let given = [at.map(|t| t as f64).to_vec(), table.clone()];
    case(
        "unit-lookup-of-bits",
        &module,
        &given,
        &[half(0), half(2)],
        0.0,
    );
    // A table of floats is looked up as numbers, as the plans that are not cut have it.
    assert!(has_floats(&unit(Bf16)));
}

/// The same over two chips: each looks up in its own rows, by numbers that count through all, and
/// parts that were only moved are gathered as the bits that they are.
#[test]
fn chips_look_up_and_gather_bits() {
    let chips = 2;
    let mut h = Hand::new(3, 0);
    let on = |h: &mut Hand, shape: &[u64], chip: usize| {
        let b = h.array(U16, shape);
        h.on_chip(b.0 as usize, chip);
        b
    };
    let at = h.array(I32, &[3]);
    let tables = [0, 1].map(|c| on(&mut h, &[4, 3], c));
    let found = [0, 1].map(|c| on(&mut h, &[3, 3], c));
    let beside = [0, 1].map(|c| on(&mut h, &[3, 6], c));
    let at = h.row(at, I32, 1);
    let mut parts = vec![];
    for (c, table) in tables.into_iter().enumerate() {
        let table = h.shared(table, Bf16, 0, 12);
        let words = [1, 4, 3, 4 * c as u64];
        parts.push(h.node("coral/lookup-rows", &words, &[at.clone(), table], 3));
        h.store(found[c], Bf16, 3, parts[c].clone());
    }
    let all = h.node("coral/concat", &[1, 3, 3], &parts, 6);
    for to in beside {
        h.store(to, Bf16, 6, all.clone());
    }
    let module = h.on(chips).expect("one text");
    assert!(!has_floats(&module), "{}", shown(&module));
    let table = any_bits(24);
    let named = [6, 0, 5];
    let own = |c: usize| {
        each_row(3, |t| match named[t] / 4 == c {
            true => row(&table, 3, named[t]).to_vec(),
            false => vec![0.0; 3],
        })
    };
    let (one, two) = (own(0), own(1));
    let both = each_row(3, |t| [row(&one, 3, t), row(&two, 3, t)].concat());
    let named = named.map(|t| t as f64).to_vec();
    let given: [OnChips; 2] = [
        vec![named; 2],
        table.chunks(12).map(<[f64]>::to_vec).collect(),
    ];
    write_case(
        "unit-lookup-rows-of-bits",
        &module,
        &given,
        &[vec![one, two], vec![both; 2]],
        0.0,
    );
}
