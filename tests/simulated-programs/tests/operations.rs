//! Each operation on a small case with a result worked out by hand, and the texts that the reader
//! refuses.
mod common;

use common::{module, of, one, one_on, plain, value, written};
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_simulated_programs::calls::KernelStandIns;
use coral_simulated_programs::evaluate::{run, ProgramValues};
use coral_simulated_programs::text;
use coral_simulated_programs::value::ChipValue;
use std::sync::Arc;

const F: Element = Element::F32;
const I: Element = Element::I32;
const B: Element = Element::Bool;

/// One input on one chip.
fn input(t: ArrayType, x: &[f64]) -> (ArrayType, Vec<ChipValue>) {
    let v = value(&t, x);
    (t, vec![v])
}

/// The one result of an operation on one chip.
fn made(
    name: &str,
    attributes: &str,
    inputs: &[(ArrayType, Vec<ChipValue>)],
    to: ArrayType,
) -> ChipValue {
    let name = format!("stablehlo.{name}");
    let mut out = one(&name, attributes, inputs, &[to]).unwrap_or_else(|e| panic!("{e}"));
    out.remove(0).remove(0)
}

fn gives(
    name: &str,
    attributes: &str,
    inputs: &[(ArrayType, Vec<ChipValue>)],
    to: ArrayType,
    want: &[f64],
) {
    assert_eq!(plain(&made(name, attributes, inputs, to)), want, "{name}");
}

#[test]
fn numbers_from_nothing() {
    let c = |text: &str, t: &str| format!("<{{value = dense<{text}> : {t}}}>");
    gives(
        "constant",
        &c("-1.5e0", "tensor<2xf32>"),
        &[],
        of(F, &[2]),
        &[-1.5, -1.5],
    );
    gives(
        "constant",
        &c("0xFF80", "tensor<bf16>"),
        &[],
        of(Element::Bf16, &[]),
        &[f64::NEG_INFINITY],
    );
    gives(
        "constant",
        &c("1.0e-1", "tensor<bf16>"),
        &[],
        of(Element::Bf16, &[]),
        &[0.100_097_656_25],
    );
    gives(
        "constant",
        &c("-7", "tensor<i32>"),
        &[],
        of(I, &[]),
        &[-7.0],
    );
    gives(
        "constant",
        &c("true", "tensor<2xi1>"),
        &[],
        of(B, &[2]),
        &[1.0, 1.0],
    );
    gives(
        "iota",
        "<{iota_dimension = 1 : i64}>",
        &[],
        of(I, &[2, 3]),
        &[0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
    );
    gives(
        "iota",
        "<{iota_dimension = 0 : i64}>",
        &[],
        of(F, &[2, 2]),
        &[0.0, 0.0, 1.0, 1.0],
    );
}

#[test]
fn each_element_alone() {
    let real = |x: &[f64]| input(of(F, &[x.len() as u64]), x);
    let cases: [(&str, f64, f64); 9] = [
        ("negate", 2.0, -2.0),
        ("exponential", 1.0, std::f64::consts::E),
        ("log", 2.0, std::f64::consts::LN_2),
        ("log_plus_one", 1.0, std::f64::consts::LN_2),
        ("sqrt", 2.25, 1.5),
        ("rsqrt", 4.0, 0.5),
        ("tanh", 0.5, 0.462_117_157_26),
        ("cosine", 0.0, 1.0),
        ("sine", 0.5, 0.479_425_538_6),
    ];
    for (name, x, want) in cases {
        let got = plain(&made(name, "", &[real(&[x])], of(F, &[1])));
        assert!((got[0] - want).abs() < 1e-7, "{name}: {got:?}");
    }
    gives(
        "not",
        "",
        &[input(of(B, &[2]), &[0.0, 1.0])],
        of(B, &[2]),
        &[1.0, 0.0],
    );
    gives(
        "not",
        "",
        &[input(of(Element::U8, &[1]), &[1.0])],
        of(Element::U8, &[1]),
        &[254.0],
    );
    gives(
        "negate",
        "",
        &[input(of(I, &[1]), &[f64::from(i32::MIN)])],
        of(I, &[1]),
        &[f64::from(i32::MIN)],
    );
}

#[test]
fn two_elements_at_a_place() {
    let two = |e, a: f64, b: f64| [input(of(e, &[1]), &[a]), input(of(e, &[1]), &[b])];
    let cases = [
        ("add", F, 1.5, 2.0, 3.5),
        ("subtract", F, 1.5, 2.0, -0.5),
        ("multiply", F, 1.5, -2.0, -3.0),
        ("divide", F, 3.0, 2.0, 1.5),
        ("remainder", F, -5.5, 2.0, -1.5),
        ("maximum", F, 3.0, 2.0, 3.0),
        ("minimum", F, 3.0, 2.0, 2.0),
        ("add", I, 2_147_483_647.0, 1.0, -2_147_483_648.0),
        ("divide", I, -7.0, 2.0, -3.0),
        ("remainder", I, -7.0, 2.0, -1.0),
        ("and", I, 12.0, 10.0, 8.0),
        ("or", I, 12.0, 10.0, 14.0),
        ("xor", I, 12.0, 10.0, 6.0),
        ("shift_left", Element::U32, 0x8000_0001u32.into(), 1.0, 2.0),
        ("shift_left", Element::U32, 1.0, 32.0, 0.0),
        ("shift_right_logical", I, -1.0, 28.0, 15.0),
        ("maximum", B, 0.0, 1.0, 1.0),
        // 1 + 2^-8 lies between two numbers of 8 digits, and the even one is 1.
        ("add", Element::Bf16, 1.0, 0.003_906_25, 1.0),
    ];
    for (name, e, a, b, want) in cases {
        gives(name, "", &two(e, a, b), of(e, &[1]), &[want]);
    }
    let nan = made("maximum", "", &two(F, f64::NAN, 1.0), of(F, &[1]));
    assert!(plain(&nan)[0].is_nan());
}

#[test]
fn comparing_and_choosing() {
    let x = || input(of(F, &[3]), &[1.0, 2.0, f64::NAN]);
    let y = || input(of(F, &[3]), &[2.0, 2.0, f64::NAN]);
    let cases = [
        ("EQ", [0.0, 1.0, 0.0]),
        ("NE", [1.0, 0.0, 1.0]),
        ("LT", [1.0, 0.0, 0.0]),
        ("LE", [1.0, 1.0, 0.0]),
        ("GT", [0.0, 0.0, 0.0]),
        ("GE", [0.0, 1.0, 0.0]),
    ];
    for (way, want) in cases {
        let how = format!("<{{comparison_direction = #stablehlo<comparison_direction {way}>}}>");
        gives("compare", &how, &[x(), y()], of(B, &[3]), &want);
    }
    let on = input(of(B, &[2]), &[1.0, 0.0]);
    let (a, b) = (
        input(of(I, &[2]), &[1.0, 2.0]),
        input(of(I, &[2]), &[3.0, 4.0]),
    );
    gives("select", "", &[on, a, b], of(I, &[2]), &[1.0, 4.0]);
}

#[test]
fn another_type() {
    let real = || input(of(F, &[3]), &[-1.75, 300.0, 0.1]);
    gives("convert", "", &[real()], of(I, &[3]), &[-1.0, 300.0, 0.0]);
    gives(
        "convert",
        "",
        &[real()],
        of(Element::F8E4M3Fn, &[3]),
        &[-1.75, 288.0, 0.101_562_5],
    );
    gives(
        "convert",
        "",
        &[input(of(I, &[2]), &[0.0, 5.0])],
        of(B, &[2]),
        &[0.0, 1.0],
    );
    gives(
        "convert",
        "",
        &[input(of(I, &[1]), &[16_777_217.0])],
        of(F, &[1]),
        &[16_777_216.0],
    );
    gives(
        "bitcast_convert",
        "",
        &[input(of(F, &[1]), &[1.0])],
        of(Element::U32, &[1]),
        &[f64::from(0x3F80_0000)],
    );
    gives(
        "bitcast_convert",
        "",
        &[input(
            of(Element::U16, &[2]),
            &[f64::from(0x3F80), f64::from(0xC000)],
        )],
        of(Element::Bf16, &[2]),
        &[1.0, -2.0],
    );
    // What 8 bits cannot hold is open.
    let open = made("convert", "", &[real()], of(Element::I8, &[3]));
    assert_eq!(open.marks, Some(vec![false, true, false]));
}

/// Every pattern of 16 bits is itself again after it was a `bf16`.
#[test]
fn bits_go_through_a_float_type_unchanged() {
    let t = of(Element::U16, &[65536]);
    let all: Vec<f64> = (0..65536).map(f64::from).collect();
    let real = made(
        "bitcast_convert",
        "",
        &[input(t.clone(), &all)],
        of(Element::Bf16, &[65536]),
    );
    let back = made("bitcast_convert", "", &[(real.of.clone(), vec![real])], t);
    assert_eq!(plain(&back), all);
}

#[test]
fn elements_that_move() {
    let x = || input(of(I, &[2, 3]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    gives(
        "reshape",
        "",
        &[x()],
        of(I, &[3, 2]),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    gives(
        "optimization_barrier",
        "",
        &[x()],
        of(I, &[2, 3]),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    gives(
        "transpose",
        "<{permutation = array<i64: 1, 0>}>",
        &[x()],
        of(I, &[3, 2]),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
    );
    // Of three dimensions: element (i, j, k) of the result is element (j, k, i) of the operand.
    let cube: Vec<f64> = (0..12).map(f64::from).collect();
    let cube = input(of(I, &[2, 3, 2]), &cube);
    gives(
        "transpose",
        "<{permutation = array<i64: 2, 0, 1>}>",
        &[cube],
        of(I, &[2, 2, 3]),
        &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0],
    );
    let one = input(of(I, &[2]), &[7.0, 8.0]);
    gives(
        "broadcast_in_dim",
        "<{broadcast_dimensions = array<i64: 0>}>",
        std::slice::from_ref(&one),
        of(I, &[2, 2]),
        &[7.0, 7.0, 8.0, 8.0],
    );
    gives(
        "broadcast_in_dim",
        "<{broadcast_dimensions = array<i64: 1>}>",
        &[one],
        of(I, &[2, 2]),
        &[7.0, 8.0, 7.0, 8.0],
    );
    gives(
        "broadcast_in_dim",
        "<{broadcast_dimensions = array<i64>}>",
        &[input(of(I, &[]), &[5.0])],
        of(I, &[3]),
        &[5.0, 5.0, 5.0],
    );
    let part = "<{start_indices = array<i64: 0, 1>, limit_indices = array<i64: 2, 3>, strides = array<i64: 1, 1>}>";
    gives("slice", part, &[x()], of(I, &[2, 2]), &[2.0, 3.0, 5.0, 6.0]);
    let more = input(of(I, &[2, 1]), &[8.0, 9.0]);
    gives(
        "concatenate",
        "<{dimension = 1 : i64}>",
        &[x(), more],
        of(I, &[2, 4]),
        &[1.0, 2.0, 3.0, 8.0, 4.0, 5.0, 6.0, 9.0],
    );
}

fn dot(a: &str, b: &str, c: &str, d: &str) -> String {
    format!("<{{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [{a}], rhs_batching_dimensions = [{b}], lhs_contracting_dimensions = [{c}], rhs_contracting_dimensions = [{d}]>}}>")
}

#[test]
fn sums_of_products() {
    let a = || input(of(F, &[2, 2]), &[1.0, 2.0, 3.0, 4.0]);
    let b = || input(of(F, &[2, 2]), &[5.0, 6.0, 7.0, 8.0]);
    gives(
        "dot_general",
        &dot("", "", "1", "0"),
        &[a(), b()],
        of(F, &[2, 2]),
        &[19.0, 22.0, 43.0, 50.0],
    );
    gives(
        "dot_general",
        &dot("", "", "1", "1"),
        &[a(), b()],
        of(F, &[2, 2]),
        &[17.0, 23.0, 39.0, 53.0],
    );
    gives(
        "dot_general",
        &dot("0", "0", "1", "1"),
        &[a(), b()],
        of(F, &[2]),
        &[17.0, 53.0],
    );
    gives(
        "dot_general",
        &dot("", "", "0, 1", "0, 1"),
        &[a(), b()],
        of(F, &[]),
        &[70.0],
    );
    let exact = |p: &str| {
        dot("", "", "1", "0").replace(
            ">}>",
            &format!(
                ">, precision_config = [#stablehlo<precision {p}>, #stablehlo<precision {p}>]}}>"
            ),
        )
    };
    gives(
        "dot_general",
        &exact("HIGHEST"),
        &[a(), b()],
        of(F, &[2, 2]),
        &[19.0, 22.0, 43.0, 50.0],
    );
    let less = one(
        "stablehlo.dot_general",
        &exact("OTHER"),
        &[a(), b()],
        &[of(F, &[2, 2])],
    );
    assert!(less.is_err_and(|e| e.contains("its `precision_config` is not the highest")));
    let whole = |x: &[f64]| input(of(Element::I8, &[2]), x);
    gives(
        "dot_general",
        &dot("", "", "0", "0"),
        &[whole(&[100.0, 100.0]), whole(&[100.0, 100.0])],
        of(I, &[]),
        &[20000.0],
    );
    // The sum is rounded once, at its end: 1 + 256 times 2^-9 is 1.5, and each step alone would be
    // lost in 8 digits.
    let ones = vec![1.0; 257];
    let mut small = vec![0.001_953_125; 257];
    small[0] = 1.0;
    let t = of(Element::Bf16, &[257]);
    gives(
        "dot_general",
        &dot("", "", "0", "0"),
        &[input(t.clone(), &ones), input(t, &small)],
        of(Element::Bf16, &[]),
        &[1.5],
    );
}

const ROWS: &str = "<{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>, indices_are_sorted = false}>";
const ALONG: &str = "<{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>, indices_are_sorted = false}>";

fn put(region: &str) -> String {
    format!("<{{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}}> ({{\n  ^bb0(%a: tensor<i32>, %b: tensor<i32>):\n    \"stablehlo.return\"({region}) : (tensor<i32>) -> ()\n  }})")
}

#[test]
fn rows_taken_and_put() {
    let x = || input(of(I, &[3, 2]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    // An index outside is taken to the nearest one inside.
    let at = input(of(I, &[4]), &[2.0, 0.0, 9.0, -1.0]);
    gives(
        "gather",
        ROWS,
        &[x(), at],
        of(I, &[4, 2]),
        &[5.0, 6.0, 1.0, 2.0, 5.0, 6.0, 1.0, 2.0],
    );
    let at = input(of(I, &[3, 2]), &[1.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
    gives(
        "gather",
        ALONG,
        &[x(), at],
        of(I, &[3, 2]),
        &[2.0, 2.0, 3.0, 4.0, 6.0, 5.0],
    );
    // One outside writes nothing.
    let at = input(of(I, &[3]), &[2.0, 3.0, -1.0]);
    let rows = input(of(I, &[3, 2]), &[7.0, 8.0, 9.0, 9.0, 9.0, 9.0]);
    let out = made("scatter", &put("%b"), &[x(), at, rows], of(I, &[3, 2]));
    assert_eq!(plain(&out), [1.0, 2.0, 3.0, 4.0, 7.0, 8.0]);
    assert_eq!(out.marks, None);
    // Two different rows for one entry: what they agree on is known, the rest is open.
    let at = input(of(I, &[2]), &[1.0, 1.0]);
    let rows = input(of(I, &[2, 2]), &[7.0, 8.0, 7.0, 9.0]);
    let out = made("scatter", &put("%b"), &[x(), at, rows], of(I, &[3, 2]));
    assert_eq!(
        out.marks,
        Some(vec![false, false, false, true, false, false])
    );
}

/// The promise that all indices differ changes no number where it is kept. Where it is broken, be
/// it by equal rows or by places outside, no number of the result is known.
#[test]
fn a_broken_promise_that_all_places_differ_leaves_nothing_known() {
    let promised = put("%b").replace("unique_indices = false", "unique_indices = true");
    let stored = |at: &[f64]| {
        let x = input(of(I, &[3, 2]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let rows = input(of(I, &[3, 2]), &[7.0, 8.0, 7.0, 8.0, 7.0, 8.0]);
        let at = input(of(I, &[3]), at);
        made("scatter", &promised, &[x, at, rows], of(I, &[3, 2]))
    };
    let kept = stored(&[2.0, -2.0, -3.0]);
    assert_eq!(plain(&kept), [1.0, 2.0, 3.0, 4.0, 7.0, 8.0]);
    assert_eq!(kept.marks, None);
    for broken in [[2.0, 2.0, 0.0], [2.0, -1.0, -1.0], [3.0, 0.0, 3.0]] {
        assert_eq!(stored(&broken).marks, Some(vec![true; 6]), "{broken:?}");
    }
    // An index that nobody knows may name any row, also the one that it seems to name.
    let x = input(of(I, &[3, 2]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let rows = input(of(I, &[1, 2]), &[7.0, 8.0]);
    let (t, mut at) = input(of(I, &[1]), &[2.0]);
    let open = at.remove(0).marked(Some(vec![true]));
    let out = made(
        "scatter",
        &put("%b"),
        &[x, (t, vec![open]), rows],
        of(I, &[3, 2]),
    );
    assert_eq!(out.marks, Some(vec![true; 6]));
}

/// **A device that holds a text to its promise refuses a false one by name**: two rows for one
/// place, inside or outside. Without the promise the same places are taken.
#[test]
fn a_device_that_holds_promises_refuses_a_false_one() {
    let device = KernelStandIns::known().holding_promises();
    let run = |at: &[f64], promise: &str| {
        let x = input(of(I, &[3, 2]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let rows = input(of(I, &[3, 2]), &[7.0, 8.0, 9.0, 9.0, 5.0, 5.0]);
        let how = put("%b").replace("unique_indices = false", promise);
        let inputs = [x, input(of(I, &[3]), at), rows];
        one_on(
            &device,
            "stablehlo.scatter",
            &how,
            &inputs,
            &[of(I, &[3, 2])],
        )
    };
    let kept = run(&[2.0, -2.0, -3.0], "unique_indices = true").expect("all differ");
    assert_eq!(plain(&kept[0][0]), [1.0, 2.0, 3.0, 4.0, 7.0, 8.0]);
    for (at, says) in [
        ([1.0, 0.0, 1.0], "rows 0 and 2 both go to entry 1,"),
        ([2.0, -1.0, -1.0], "rows 1 and 2 both go to entry -1,"),
        ([3.0, 3.0, 0.0], "rows 0 and 1 both go to entry 3,"),
    ] {
        let why = run(&at, "unique_indices = true").expect_err("two are equal");
        assert!(
            why.contains(says) && why.contains("the text promises"),
            "{why}"
        );
        assert!(
            run(&at, "unique_indices = false").is_ok(),
            "{at:?} without it"
        );
    }
}

fn fold(op: &str, t: &str) -> String {
    format!("({{\n  ^bb0(%a: {t}, %b: {t}):\n    %c = \"stablehlo.{op}\"(%a, %b) : ({t}, {t}) -> {t}\n    \"stablehlo.return\"(%c) : ({t}) -> ()\n  }})")
}

#[test]
fn folds_and_orders() {
    let x = || input(of(F, &[2, 3]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let start = |s| input(of(F, &[]), &[s]);
    let how = |dims: &str, op| {
        format!(
            "<{{dimensions = array<i64: {dims}>}}> {}",
            fold(op, "tensor<f32>")
        )
    };
    gives(
        "reduce",
        &how("1", "add"),
        &[x(), start(0.0)],
        of(F, &[2]),
        &[6.0, 15.0],
    );
    gives(
        "reduce",
        &how("0", "add"),
        &[x(), start(0.0)],
        of(F, &[3]),
        &[5.0, 7.0, 9.0],
    );
    gives(
        "reduce",
        &how("0, 1", "maximum"),
        &[x(), start(f64::NEG_INFINITY)],
        of(F, &[]),
        &[6.0],
    );
    gives(
        "reduce",
        &how("1", "minimum"),
        &[x(), start(2.5)],
        of(F, &[2]),
        &[1.0, 2.5],
    );

    let sort = "<{dimension = 1 : i64, is_stable = true}> ({\n  ^bb0(%a0: tensor<f32>, %b0: tensor<f32>, %a1: tensor<i32>, %b1: tensor<i32>):\n    %c = \"stablehlo.compare\"(%a0, %b0) <{comparison_direction = #stablehlo<comparison_direction GT>}> : (tensor<f32>, tensor<f32>) -> tensor<i1>\n    \"stablehlo.return\"(%c) : (tensor<i1>) -> ()\n  })";
    let keys = input(of(F, &[2, 3]), &[1.0, 3.0, 1.0, 0.0, 5.0, 7.0]);
    let with = input(of(I, &[2, 3]), &[0.0, 1.0, 2.0, 0.0, 1.0, 2.0]);
    let to = [of(F, &[2, 3]), of(I, &[2, 3])];
    let out = one("stablehlo.sort", sort, &[keys, with], &to).expect("sorts");
    assert_eq!(plain(&out[0][0]), [3.0, 1.0, 1.0, 7.0, 5.0, 0.0]);
    assert_eq!(plain(&out[0][1]), [1.0, 0.0, 2.0, 2.0, 1.0, 0.0]);
}

/// Chip `c` has `[c, 10 c]` along the dimension that is joined.
#[test]
fn collectives_on_1_2_and_8_chips_and_in_groups() {
    for (groups, parts) in [
        (vec![vec![0]], 1u64),
        (vec![vec![0, 1]], 2),
        (vec![(0..8).collect::<Vec<u32>>()], 8),
        (vec![vec![0, 4], vec![1, 5], vec![2, 6], vec![3, 7]], 2),
    ] {
        let chips = groups.concat().len();
        let rows: Vec<String> = groups.iter().map(|g| format!("{g:?}")).collect();
        let set = format!(
            "replica_groups = dense<[{}]> : tensor<{}x{parts}xi64>",
            rows.join(", "),
            groups.len()
        );
        let of_chip = |c: usize| {
            groups
                .iter()
                .find(|g| g.contains(&(c as u32)))
                .expect("a group")
        };
        let own = |c: usize| [c as f64, 10.0 * c as f64];
        let t = of(F, &[2]);
        let x = (
            t.clone(),
            (0..chips).map(|c| value(&t, &own(c))).collect::<Vec<_>>(),
        );

        let how = format!("<{{{set}}}> {}", fold("add", "tensor<f32>"));
        let out = one(
            "stablehlo.all_reduce",
            &how,
            std::slice::from_ref(&x),
            std::slice::from_ref(&t),
        )
        .expect("runs");
        for (c, out) in out.iter().enumerate() {
            let sum: u32 = of_chip(c).iter().sum();
            assert_eq!(
                plain(&out[0]),
                [f64::from(sum), 10.0 * f64::from(sum)],
                "chip {c}"
            );
        }

        let how = format!("<{{all_gather_dim = 0 : i64, {set}}}>");
        let out = one("stablehlo.all_gather", &how, &[x], &[of(F, &[2 * parts])]).expect("runs");
        for (c, out) in out.iter().enumerate() {
            let all: Vec<f64> = of_chip(c).iter().flat_map(|k| own(*k as usize)).collect();
            assert_eq!(plain(&out[0]), all, "chip {c}");
        }

        // Element (i, j) of chip c is 100 c + 10 i + j. Each chip gives each other its own part:
        // once the columns, put one below the other, and once the rows, side by side.
        let n = parts;
        for (from, to, split, join) in [
            ([2, 2 * n], [2 * n, 2], 1, 0),
            ([2 * n, 2], [2, 2 * n], 0, 1),
        ] {
            let t = of(F, &from);
            let at = |c: usize, i: u64, j: u64| (100 * c as u64 + 10 * i + j) as f64;
            let own = |c: usize| -> Vec<f64> {
                let rows = (0..from[0]).flat_map(|i| (0..from[1]).map(move |j| (i, j)));
                rows.map(|(i, j)| at(c, i, j)).collect()
            };
            let x = (
                t.clone(),
                (0..chips).map(|c| value(&t, &own(c))).collect::<Vec<_>>(),
            );
            let how = |count: u64| {
                format!("<{{concat_dimension = {join} : i64, {set}, split_count = {count} : i64, split_dimension = {split} : i64}}>")
            };
            let ask = |count| {
                one(
                    "stablehlo.all_to_all",
                    &how(count),
                    std::slice::from_ref(&x),
                    &[of(F, &to)],
                )
            };
            for (c, out) in ask(parts).expect("runs").iter().enumerate() {
                let group = of_chip(c);
                let place = group.iter().position(|k| *k as usize == c).expect("in it") as u64;
                let rows = (0..to[0]).flat_map(|i| (0..to[1]).map(move |j| (i, j)));
                let wanted: Vec<f64> = rows
                    .map(|(i, j)| {
                        let giver = |along: u64| group[(along / 2) as usize] as usize;
                        if join == 0 {
                            at(giver(i), i % 2, 2 * place + j)
                        } else {
                            at(giver(j), 2 * place + i, j % 2)
                        }
                    })
                    .collect();
                assert_eq!(plain(&out[0]), wanted, "chip {c}, split along {split}");
            }
            // Another number of parts than the group has chips is refused.
            assert!(ask(2 * parts).is_err());
        }
    }
    let ids = (0..3).map(|_| value(&of(F, &[]), &[0.0])).collect();
    let body = "  %v0 = \"stablehlo.replica_id\"() : () -> tensor<ui32>";
    let u = of(Element::U32, &[]);
    let program =
        text::program(&module(3, &[(of(F, &[]), None)], body, &[("%v0", u)], "")).expect("reads");
    let given = |v: &ChipValue| coral_simulated_programs::evaluate::ProgramValues {
        values: vec![std::sync::Arc::new(v.clone())],
    };
    let ids: Vec<ChipValue> = ids;
    let kernels = coral_simulated_programs::calls::KernelStandIns::default();
    let out = coral_simulated_programs::evaluate::run(
        &program,
        ids.iter().map(given).collect(),
        &kernels,
    )
    .expect("runs");
    let own: Vec<f64> = out.iter().map(|o| plain(&o.values[0])[0]).collect();
    assert_eq!(own, [0.0, 1.0, 2.0]);
}

/// A masked place is clean by each of the three masks, and one that a mask only makes small is not.
#[test]
fn a_mark_goes_where_the_number_goes() {
    let marked = |t: ArrayType, x: &[f64], m: &[bool]| {
        let v = value(&t, x).marked(Some(m.to_vec()));
        (t, vec![v])
    };
    let t = || of(F, &[2]);
    let x = || marked(t(), &[5.0, 6.0], &[true, false]);
    let on = input(of(B, &[2]), &[0.0, 0.0]);
    let (zero, least) = (
        input(t(), &[0.0, 0.0]),
        input(t(), &[f64::NEG_INFINITY, 0.0]),
    );
    assert_eq!(
        made("select", "", &[on, x(), zero.clone()], t()).marks,
        None
    );
    assert_eq!(made("multiply", "", &[zero.clone(), x()], t()).marks, None);
    assert_eq!(made("add", "", &[x(), least], t()).marks, None);
    assert_eq!(
        made("add", "", &[x(), input(t(), &[-1e9, 0.0])], t()).marks,
        Some(vec![true, false])
    );
    assert_eq!(
        made("exponential", "", &[x()], t()).marks,
        Some(vec![true, false])
    );
    let ends = dot("", "", "0", "0");
    assert_eq!(
        made(
            "dot_general",
            &ends,
            &[input(t(), &[0.0, 1.0]), x()],
            of(F, &[])
        )
        .marks,
        None
    );
    assert_eq!(
        made(
            "dot_general",
            &ends,
            &[input(t(), &[1e-9, 1.0]), x()],
            of(F, &[])
        )
        .marks,
        Some(vec![true])
    );
    // A marked index marks what it chose.
    let at = marked(of(I, &[2]), &[1.0, 0.0], &[false, true]);
    let from = input(of(I, &[2, 2]), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        made("gather", ROWS, &[from, at], of(I, &[2, 2])).marks,
        Some(vec![false, false, true, true])
    );
}

/// Each text differs from a right one in one thing, and is refused for that.
#[test]
fn a_text_of_another_form_is_refused_by_its_reason() {
    let line = |body: &str| module(2, &[(of(F, &[2]), None)], body, &[("%v0", of(F, &[2]))], "");
    let right = line("  %v0 = \"stablehlo.negate\"(%arg0) : (tensor<2xf32>) -> tensor<2xf32>");
    let program = text::program(&right).expect("the right one");
    // The head that the emitter writes in front changes nothing but the numbers of the lines.
    let head = "// coral program 1\n// mesh 2\n// takes slot 0 f32 [2] whole\n// gives slot 1 f32 [2] whole\n// end of head\n";
    let headed = text::program(&format!("{head}{right}")).expect("the same with its head");
    assert_eq!(headed.signature, program.signature);
    assert_eq!(headed.steps[0].op, program.steps[0].op);
    assert_eq!(headed.steps[0].line, program.steps[0].line + 5);
    let bare = text::program(&format!("coral program 1\n{right}"));
    assert!(bare.is_err_and(|e| e.contains("line 1: expected `module`")));
    let same = "(tensor<2xf32>) -> tensor<2xf32>";
    let bodies = [
        (format!("  %v0 = \"stablehlo.cholesky\"(%arg0) : {same}"), "`stablehlo.cholesky`: this device does not know the operation"),
        (format!("  %v0 = \"chlo.negate\"(%arg0) : {same}"), "`chlo.negate`: this device does not know"),
        (format!("  %v0 = \"stablehlo.custom_call\"(%arg0) <{{call_target_name = @f}}> : {same}"), "`stablehlo.custom_call`: this device does not know"),
        (format!("  %v0 = \"stablehlo.negate\"(%arg0) <{{fast = true}}> : {same}"), "it has the attribute `fast`"),
        (format!("  %v0 = \"stablehlo.negate\"(%arg1) : {same}"), "nothing makes the value `%arg1`"),
        ("  %v0 = \"stablehlo.negate\"(%arg0) : (tensor<3xf32>) -> tensor<3xf32>".to_string(), "and it is read as"),
        (format!("  %v0 = \"stablehlo.not\"(%arg0) : {same}"), "it does not give"),
        ("  %v0 = \"stablehlo.reshape\"(%arg0) : (tensor<2xf32>) -> tensor<3xf32>".to_string(), "it does not give"),
        (format!("  %v0 = \"func.call\"(%arg0) <{{callee = @f}}> : {same}"), "the module has no function `f`"),
        ("  %v0 = \"stablehlo.constant\"() <{value = dense<1> : tensor<2xf32>}> : () -> tensor<2xf32>".to_string(), "`1` is no number of its type"),
        (format!("  %v0 = \"stablehlo.all_reduce\"(%arg0) <{{replica_groups = dense<[[0, 0]]> : tensor<1x2xi64>}}> {} : {same}", fold("add", "tensor<f32>")), "do not have each chip once"),
        (format!("  %v0 = \"stablehlo.all_reduce\"(%arg0) <{{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}}> {} : {same}", fold("subtract", "tensor<f32>")), "its region is no fold"),
        (format!("  %v0 = \"stablehlo.negate\"(%arg0) : {same}\n  %v0 = \"stablehlo.negate\"(%arg0) : {same}"), "made twice"),
        (format!("  %v0 = \"stablehlo.negate\"(%arg0) : {same} extra"), "expected an operation's name"),
    ];
    for (body, why) in bodies {
        let said = text::program(&line(&body)).expect_err("a refusal");
        assert!(said.contains(why), "{said}\n  and not: {why}");
    }
    let changed = [
        ("num_partitions = 1", "num_partitions = 2", "partitions"),
        (
            "mhlo.num_replicas",
            "mhlo.other",
            "the attribute `mhlo.other`",
        ),
        ("@main", "@other", "beside its one `main`"),
        (
            "%arg0: tensor<2xf32>",
            "%arg0: tensor<2xf64>",
            "an element type that is known",
        ),
        (
            "%arg0: tensor<2xf32>",
            "%arg0: tensor<2xf32> {mhlo.sharding = 0 : i32}",
            "`tf.aliasing_output`",
        ),
        (
            "%arg0: tensor<2xf32>",
            "%arg0: tensor<2xf32> {tf.aliasing_output = 1 : i32}",
            "not of its type",
        ),
        (
            "-> (tensor<2xf32>) {",
            "-> (tensor<3xf32>) {",
            "returns other types",
        ),
    ];
    for (from, to, why) in changed {
        assert!(right.contains(from));
        let said = text::program(&right.replacen(from, to, 1)).expect_err("a refusal");
        assert!(said.contains(why), "{said}\n  and not: {why}");
    }
    let rows = put("%a");
    let x = |d: &[u64]| input(of(I, d), &vec![0.0; d.iter().product::<u64>() as usize]);
    let kept = one(
        "stablehlo.scatter",
        &rows,
        &[x(&[3, 2]), x(&[1]), x(&[1, 2])],
        &[of(I, &[3, 2])],
    );
    assert!(kept.is_err_and(|e| e.contains("it does not replace whole entries")));
    let part = ROWS.replace("array<i64: 1, 2>", "array<i64: 1, 1>");
    let part = one(
        "stablehlo.gather",
        &part,
        &[x(&[3, 2]), x(&[1])],
        &[of(I, &[1, 2])],
    );
    assert!(part.is_err_and(|e| e.contains("it takes neither whole entries")));
}

/// A program of two chips that gives what the function `own` gives for its input.
fn calling(function: &str) -> String {
    let t = of(F, &[2]);
    let call = format!(
        "  %v0 = \"func.call\"(%arg0) <{{callee = @own}}> : ({0}) -> {0}",
        written(&t)
    );
    module(2, &[(t.clone(), None)], &call, &[("%v0", t)], function)
}

/// The function `own` with these operations, which make `%y` of `%x`.
fn own(operations: &str) -> String {
    let t = written(&of(F, &[2]));
    format!("func.func private @own(%x: {t}) -> {t} {{\n{operations}\n  \"func.return\"(%y) : ({t}) -> ()\n}}\n")
}

fn of_each_chip(text: &str, kernels: &KernelStandIns) -> Result<Vec<Vec<f64>>, String> {
    let chip = |x: [f64; 2]| ProgramValues {
        values: vec![Arc::new(value(&of(F, &[2]), &x))],
    };
    let made = run(
        &text::program(text)?,
        vec![chip([1.0, -2.0]), chip([8.0, 0.5])],
        kernels,
    )?;
    Ok(made.iter().map(|own| plain(&own.values[0])).collect())
}

/// A function of plain operations is run by its own text, on each chip with the chip's numbers. One
/// that is listed by its name goes before the text.
#[test]
fn a_function_that_says_what_it_does_needs_no_kernel() {
    let t = written(&of(F, &[2]));
    let text = calling(&own(&format!(
        "  %z = \"stablehlo.add\"(%x, %x) : ({t}, {t}) -> {t}\n  %y = \"stablehlo.multiply\"(%z, %x) : ({t}, {t}) -> {t}"
    )));
    let known = KernelStandIns::known();
    assert_eq!(
        of_each_chip(&text, &known),
        Ok(vec![vec![2.0, 8.0], vec![128.0, 0.5]])
    );
    let listed = known.with("own", |x, _| Ok(vec![ChipValue::clone(&x[0])]));
    assert_eq!(
        of_each_chip(&text, &listed),
        Ok(vec![vec![1.0, -2.0], vec![8.0, 0.5]])
    );
}

/// What a function may not hold to be run by its text: an operation that nobody here knows, as a
/// kernel's, one over all chips, and a call.
#[test]
fn a_function_that_is_no_plain_one_needs_a_kernel() {
    let t = written(&of(F, &[2]));
    let plain = format!("\"stablehlo.negate\"(%x) : ({t}) -> {t}");
    let known = KernelStandIns::known();
    let run =
        |operation: &str| of_each_chip(&calling(&own(&format!("  %y = {operation}"))), &known);
    assert!(run(&plain).is_ok());
    for other in [
        format!("\"stablehlo.custom_call\"(%x) : ({t}) -> {t}"),
        format!("stablehlo.custom_call @f(%x) {{a = 1}} : ({t}) -> {t}"),
        format!("\"stablehlo.all_reduce\"(%x) <{{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}}> {} : ({t}) -> {t}", fold("add", "tensor<f32>")),
        format!("\"func.call\"(%x) <{{callee = @own}}> : ({t}) -> {t}"),
    ] {
        let why = run(&other).expect_err(&other);
        assert!(
            why.contains("no kernel stands for the function `own`"),
            "{other}: {why}"
        );
    }
}
