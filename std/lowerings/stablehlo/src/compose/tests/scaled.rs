//! Products whose weight lies as codes of 8 bits with a scale for each block of them, against sums
//! worked out here from the codes' own bits.
use super::super::view::{linear, sum};
use super::by_hand::{dim, plain, Hand};
use super::rows::{each_row, ONCE};
use super::{case, numbers, row};
use crate::cases::shown;
use crate::ir::Element::{self, Bf16, F32, F8E4M3Fn, U8};
use crate::ir::Module;
use crate::why::EmitError;
use coral_plan_schema::data::{AffineWire, CellWire, OperandWire, ViewWire};
use coral_plan_schema::ids::BufferIxWire;

/// A block has so many outputs and so many inputs here.
pub(super) const ROWS: usize = 2;
pub(super) const GROUP: usize = 4;
/// The elements of the codes and of the scales that a plan has.
const ONE_FORM: (Element, Element) = (F8E4M3Fn, F32);

/// The number that a code is: a sign, 4 bits of exponent, 3 of digits, no infinity.
pub(super) fn of_code(c: u8) -> f64 {
    let (e, m) = (i32::from(c >> 3 & 15), f64::from(c & 7));
    let size = if e == 0 {
        m * 2f64.powi(-9)
    } else {
        (8.0 + m) * 2f64.powi(e - 10)
    };
    assert!(c & 127 != 127, "a code that is no number");
    if c & 128 == 0 {
        size
    } else {
        -size
    }
}

/// Codes that hang on their place, none of them no number.
pub(super) fn codes(n: usize) -> Vec<u8> {
    let one = |i: usize| (i * 89 + i / 7 * 13) as u8;
    (0..n)
        .map(|i| if one(i) & 127 == 127 { 1 } else { one(i) })
        .collect()
}

/// Where a weight's two arrays lie, and how many outputs, inputs and blocks each way.
#[derive(Clone, Copy)]
pub(super) struct Lies {
    pub codes: BufferIxWire,
    pub scales: BufferIxWire,
    pub size: [usize; 2],
    pub blocks: [usize; 2],
}

/// The view that a contract has of it: number `e` of all, each of whose places is split into the
/// output and the input, and these into their blocks and the rest.
pub(super) fn view(h: &Hand, l: Lies, scale: Element) -> ViewWire {
    let ([o, i], [a, s]) = (l.size.map(|n| n as i64), l.blocks.map(|n| n as i64));
    let bounds = [1, o * i, o, i, a, o / a, s, i / s].map(|n| linear(n, &[]));
    let tie = |x: u64, by: i64, p: u64| {
        let ends = [(1, dim(x)), (-by, dim(p)), (-1, dim(p + 1))];
        let back = [(-1, dim(x)), (by, dim(p)), (1, dim(p + 1))];
        [plain(0, &ends), plain(0, &back)]
    };
    let width = scale.bytes() as i64;
    let cell = |buffer, offset: AffineWire, width: i64| CellWire {
        buffer,
        offset,
        width: width as u64,
    };
    let kind = match scale {
        F32 => 0,
        U8 => 1,
        _ => 2,
    };
    ViewWire {
        rank: 9,
        bounds: [vec![h.contract.items.linear.clone()], bounds.to_vec()].concat(),
        guards: [tie(2, i, 3), tie(3, o / a, 5), tie(4, i / s, 7)].concat(),
        cells: vec![
            cell(l.codes, plain(0, &[(1, dim(2))]), 1),
            cell(
                l.scales,
                plain(0, &[(width * s, dim(5)), (width, dim(7))]),
                width,
            ),
        ],
        write_units: vec![],
        codec: Hand::SCALED + kind,
        lane: linear(0, &[]),
    }
}

/// Three rows times a weight of `size`, in blocks of [`ROWS`] by [`GROUP`], whose codes stand in an
/// array of `codes` and its scales in one of `scale`; `planted` may change the view.
fn product(
    size: [usize; 2],
    elements: (Element, Element),
    planted: impl FnOnce(&mut ViewWire),
) -> Result<Module, EmitError> {
    let blocks = [size[0] / ROWS, size[1] / GROUP];
    product_of("coral/matmul", 3, (size, blocks), elements, planted)
}

/// The same by the operator `by` for `rows` rows, the weight in so many `blocks` each way.
fn product_of(
    by: &str,
    rows: usize,
    (size, blocks): ([usize; 2], [usize; 2]),
    (codes, scale): (Element, Element),
    planted: impl FnOnce(&mut ViewWire),
) -> Result<Module, EmitError> {
    let [o, i] = size;
    let long = |a: usize, b: usize| [a as u64, b as u64];
    let mut h = Hand::new(rows as i64, 0);
    let x = h.array(Bf16, &long(rows, i));
    let l = Lies {
        codes: h.array(codes, &long(o, i)),
        scales: h.array(scale, &long(blocks[0], blocks[1])),
        size,
        blocks,
    };
    let y = h.array(F32, &long(rows, o));
    let mut seen = view(&h, l, scale);
    planted(&mut seen);
    let weight: OperandWire = h.port(seen);
    let row = h.row(x, Bf16, i as i64);
    let words = [1, o as u64, i as u64, 1];
    let made = h.node(by, &words, &[row, weight], o as i64);
    h.store(y, F32, o as i64, made);
    h.module()
}

/// Each row of `x` times the weight of these codes and scales.
pub(super) fn wanted(x: &[f64], [o, i]: [usize; 2], codes: &[u8], scales: &[f64]) -> Vec<f64> {
    let own = |r: usize, c: usize| {
        let scale = scales[r / ROWS * (i / GROUP) + c / GROUP];
        of_code(codes[r * i + c]) * scale
    };
    let line = |t: usize, r: usize| (0..i).map(|c| row(x, i, t)[c] * own(r, c)).sum();
    each_row(3, |t| (0..o).map(|r| line(t, r)).collect())
}

#[test]
fn a_weight_of_codes_is_each_code_times_its_blocks_scale() {
    let size = [6, 12];
    let (x, c) = (numbers(36, 1), codes(72));
    // Nine blocks, each with an exponent of its own.
    let powers = [0, -7, 4, -9, -2, 2, -5, 0, -11];
    let scales = powers.map(|p| 2f64.powi(p)).to_vec();
    let y = wanted(&x, size, &c, &scales);
    let stored: Vec<f64> = c.iter().map(|c| of_code(*c)).collect();
    let module = product(size, ONE_FORM, |_| ()).expect("a product");
    let inputs = [x, stored, scales];
    case("scaled-product-codes-by-f32", &module, &inputs, &[y], ONCE);
}

/// Every code that is a number, each alone: a row picks one input of the weight's.
#[test]
fn every_code_is_its_number() {
    let size = [32, 8];
    let mut all: Vec<u8> = (0..=255).collect();
    all[0x7f] = 0;
    all[0xff] = 0;
    let scales: Vec<f64> = (0..32).map(|b| 2f64.powi(b - 17)).collect();
    let stored: Vec<f64> = all.iter().map(|c| of_code(*c)).collect();
    let module = product(size, ONE_FORM, |_| ()).expect("a product");
    for first in [0, 3, 5] {
        let x: Vec<f64> = (0..24)
            .map(|k| f64::from(u8::from(k % 8 == first + k / 8)))
            .collect();
        let y = wanted(&x, size, &all, &scales);
        let name = format!("scaled-every-code-{first}");
        case(
            &name,
            &module,
            &[x, stored.clone(), scales.clone()],
            &[y],
            0.0,
        );
    }
}

/// A view that gives a code another scale, or the weight otherwise, is refused.
#[test]
fn another_scale_for_a_code_is_refused() {
    let refused_of = |elements, planted: &dyn Fn(&mut ViewWire)| {
        let made = product([6, 12], elements, planted);
        match made {
            Err(EmitError::View { why, .. } | EmitError::Unit { why, .. }) => why,
            other => panic!("not refused by its view: {:?}", other.is_ok()),
        }
    };
    let refused = |planted: &dyn Fn(&mut ViewWire)| refused_of(ONE_FORM, planted);
    let other =
        "a weight of codes that not every item reads whole, or with another scale for a code";
    let faults: [&dyn Fn(&mut ViewWire); 7] = [
        // The scales' two dimensions exchanged.
        &|v| v.cells[1].offset = plain(0, &[(4, dim(5)), (12, dim(7))]),
        // The scale of the next block of inputs.
        &|v| v.cells[1].offset.linear.constant = 4,
        // One scale for all blocks of outputs.
        &|v| v.cells[1].offset = plain(0, &[(4, dim(7))]),
        // The code before.
        &|v| v.cells[0].offset.linear.constant = 1,
        // Outputs in blocks of another size than the scales say.
        &|v| {
            v.guards[2] = plain(0, &[(1, dim(3)), (-3, dim(5)), (-1, dim(6))]);
            v.guards[3] = plain(0, &[(-1, dim(3)), (3, dim(5)), (1, dim(6))]);
        },
        // A place that nothing ties to its number.
        &|v| v.guards.truncate(5),
        // Fewer items than the step has.
        &|v| v.bounds[0] = linear(1, &[]),
    ];
    for fault in faults {
        assert_eq!(refused(fault), other);
    }
    // Codes as plain bytes, scales in one byte or as bf16, and a codec that the arrays are not of.
    let elements = "the array's elements are of another format";
    let codec = "codes with scales of a format that no array has";
    assert_eq!(refused_of((U8, F32), &|_| ()), elements);
    assert_eq!(refused_of((F8E4M3Fn, U8), &|_| ()), codec);
    assert_eq!(refused_of((F8E4M3Fn, Bf16), &|_| ()), codec);
    assert_eq!(refused_of((F8E4M3Fn, U8), &|v| v.codec -= 1), elements);
    assert_eq!(refused(&|v| v.codec += 1), codec);
    let cells = refused(&|v| v.cells.truncate(1));
    assert_eq!(cells, "a view of codes with scales that has not two cells");
    let words = sum(0, &[], &[]);
    assert!(refused(&|v| v.cells.push(CellWire {
        buffer: v.cells[0].buffer,
        offset: words.clone(),
        width: 1
    }))
    .contains("two cells"));
}

/// The texts at the sizes that V4's weights have on a chip, 128 by 128 numbers a scale, for whoever
/// asks the compiler what they cost: written where `CORAL_SCALED_TEXTS` says.
#[test]
fn v4s_own_sizes_have_a_text() {
    for size in [
        [1024, 4096],
        [4096, 1024],
        [512, 4096],
        [256, 4096],
        [4096, 256],
        [8192, 1024],
    ] {
        let blocks = size.map(|n| n / 128);
        for rows in [32, 1024] {
            let of = (F8E4M3Fn, F32);
            let module = product_of("coral/matmul", rows, (size, blocks), of, |_| ());
            let text = shown(&module.expect("a product"));
            // The array has the format's own type: a cast of the bytes stands apart from the
            // product on the chip, and costs more than it.
            assert!(!text.contains("bitcast_convert"), "{size:?}");
            if let Some(folder) = std::env::var_os("CORAL_SCALED_TEXTS") {
                let name = format!("r{rows}-{}x{}-f32.mlir", size[0], size[1]);
                let at = std::path::Path::new(&folder).join(name);
                std::fs::write(at, text).expect("a text");
            }
        }
    }
}

/// A chip has one group of the attention's output, and that matrix lies in codes too: its text is
/// the product's, byte for byte, and its scales with their two dimensions exchanged are refused.
#[test]
fn one_group_of_codes_is_the_products_text() {
    let (size, blocks) = ([1024, 4096], [8, 32]);
    let by = |id: &str, planted: &dyn Fn(&mut ViewWire)| {
        product_of(id, 32, (size, blocks), (F8E4M3Fn, F32), planted).map(|m| shown(&m))
    };
    let (grouped, plain) = ("coral/grouped-matmul", "coral/matmul");
    let text = by(grouped, &|_| ()).expect("a product of one group");
    assert!(text.contains("f8E4M3FN"));
    assert_eq!(text, by(plain, &|_| ()).expect("a product"));
    let exchanged = |v: &mut ViewWire| {
        v.cells[1].offset = self::plain(0, &[(4, dim(5)), (32, dim(7))]);
    };
    assert!(matches!(
        by(grouped, &exchanged),
        Err(EmitError::View { .. } | EmitError::Unit { .. })
    ));
}

/// Two layers of V4's products by its FP8 matrices as its plan has them, for whoever asks the
/// compiler what they cost where one stands behind the other: the query's is cut into its 8 heads,
/// each with a norm of its own, and in the second layer the index's into 64. Between them stand the
/// operators that need no more than rows. The attention itself is not here: the queries and the
/// kept rows go on as one. `codes`: the weights as they are served, else as numbers of `Bf16`.
fn two_layers(rows: usize, codes: bool) -> Module {
    let mut h = Hand::new(rows as i64, 0);
    let weight = |h: &mut Hand, size: [usize; 2]| {
        let long = size.map(|n| n as u64);
        if !codes {
            let b = h.array(Bf16, &long);
            return h.shared(b, Bf16, 0, (size[0] * size[1]) as i64);
        }
        let blocks = size.map(|n| n / 128);
        let l = Lies {
            codes: h.array(F8E4M3Fn, &long),
            scales: h.array(F32, &blocks.map(|n| n as u64)),
            size,
            blocks,
        };
        let seen = view(h, l, F32);
        h.port(seen)
    };
    let times = |h: &mut Hand, x: &OperandWire, size: [usize; 2]| {
        let w = weight(h, size);
        let words = [1, size[0] as u64, size[1] as u64, 0];
        h.node("coral/matmul", &words, &[x.clone(), w], size[0] as i64)
    };
    // Each of so many parts of a row by its own size.
    let norm = |h: &mut Hand, x: OperandWire, parts: u64, each: u64| {
        let b = h.array(Bf16, &[each]);
        let w = h.shared(b, Bf16, 0, each as i64);
        let words = [parts, each, 1, 1_000_000, 0];
        h.node("coral/rms-norm", &words, &[x, w], (parts * each) as i64)
    };
    let given = h.array(Bf16, &[rows as u64, 4096]);
    let mut x = h.row(given, Bf16, 4096);
    let mut found = vec![];
    for layer in 0..2 {
        let low = times(&mut h, &x, [1024, 4096]);
        let query = times(&mut h, &low, [4096, 1024]);
        let query = norm(&mut h, query, 8, 512);
        if layer == 1 {
            let asked = times(&mut h, &low, [8192, 1024]);
            found.push((norm(&mut h, asked, 64, 128), 8192));
        }
        let kept = times(&mut h, &x, [512, 4096]);
        let kept = h.node("coral/repeat-slice", &[512, 0, 512, 8], &[kept], 4096);
        let read = h.node("coral/add", &[4096, 2, 0], &[query, kept], 4096);
        let low = times(&mut h, &read, [1024, 4096]);
        let out = times(&mut h, &low, [4096, 1024]);
        x = h.node("coral/add", &[4096, 2, 0], &[x, out], 4096);
        let gate = times(&mut h, &x, [256, 4096]);
        let up = times(&mut h, &x, [256, 4096]);
        let inside = h.node("coral/gated-silu", &[256, 0], &[gate, up], 256);
        let out = times(&mut h, &inside, [4096, 256]);
        x = h.node("coral/add", &[4096, 2, 0], &[x, out], 4096);
    }
    found.push((x, 4096));
    for (value, width) in found {
        let b = h.array(Bf16, &[rows as u64, width]);
        h.store(b, Bf16, width as i64, value);
    }
    h.module().expect("two layers")
}

/// No matrix of codes has a side of 1 or of a row's heads in the text: with one the chip lays every
/// weight anew in other tiles before it reads it, and the code of a step is five times as long.
#[test]
fn two_of_v4s_layers_have_plain_matrices() {
    for rows in [32, 1024] {
        for (name, codes) in [("codes", true), ("numbers", false)] {
            let text = shown(&two_layers(rows, codes));
            assert_eq!(text.matches("stablehlo.dot_general").count(), 17, "{name}");
            let stored = text
                .split("tensor<")
                .skip(1)
                .filter_map(|t| t.split_once('>'));
            let of_codes: Vec<&str> = stored
                .map(|t| t.0)
                .filter(|t| t.ends_with("xf8E4M3FN"))
                .collect();
            assert_eq!(!of_codes.is_empty(), codes);
            let plain = |t: &&str| t.split('x').count() == 3 && !t.starts_with("1x");
            assert!(of_codes.iter().all(plain), "{of_codes:?}");
            if let Some(folder) = std::env::var_os("CORAL_SCALED_TEXTS") {
                let at = std::path::Path::new(&folder).join(format!("layers-{rows}-{name}.mlir"));
                std::fs::write(at, text).expect("a text");
            }
        }
    }
}
