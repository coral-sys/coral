//! Units of a picture's encoder on eight chips, a copy on each: every chip has its own weights and
//! the numbers of the whole picture. An item is a picture.
use super::by_hand::Hand;
use super::ranks::{case, small};
use crate::checked::unit::{refusals, Unchecked};
use crate::emit::dense::tests::by_meaning::product;
use crate::ir::Element::{self, Bf16, U8};
use crate::ir::{Module, Operation};
use crate::layout::MeshShape;
use crate::tests::near::{exact, is_seen, limit, numbers_of, sum, NearNumber, BF16, F32_};
use crate::why::EmitError;
use coral_plan_schema::data::{DeploymentWire, OperandWire};
use coral_plan_schema::ids::BufferIxWire;

const CHIPS: usize = 8;
/// Patches a side, numbers a side of a patch, channels, numbers of a row behind the first product.
const GRID: usize = 2;
const PATCH: usize = 2;
const CHANNELS: usize = 3;
const WIDTH: usize = 4;
const PLACES: usize = GRID * GRID;
const OF_A_PATCH: usize = CHANNELS * PATCH * PATCH;
const PIXELS: usize = PLACES * OF_A_PATCH;

pub(super) fn each(h: &mut Hand, element: Element, shape: &[usize]) -> Vec<BufferIxWire> {
    let shape: Vec<u64> = shape.iter().map(|n| *n as u64).collect();
    let one = |chip| {
        let b = h.array(element, &shape);
        h.on_chip(b.0 as usize, chip);
        b
    };
    (0..CHIPS).map(one).collect()
}

/// The start of an encoder for one picture: the bytes, which all chips have once, as numbers and
/// cut into patches; each chip's product of them, its bias in every row, and its positions.
fn start() -> Hand {
    let n = |x: usize| x as u64;
    let i = |x: usize| x as i64;
    let mut h = Hand::new(1, 0);
    let picture = h.array(U8, &[1, n(PIXELS)]);
    let weights = each(&mut h, Bf16, &[WIDTH, OF_A_PATCH]);
    let biases = each(&mut h, Bf16, &[WIDTH]);
    let positions = each(&mut h, Bf16, &[PLACES, WIDTH]);
    let out = each(&mut h, Bf16, &[1, PLACES * WIDTH]);
    let mut port = Hand::rows_view(
        picture,
        U8,
        h.contract.items.linear.clone(),
        (i(PIXELS), 0, i(PIXELS)),
    );
    port.codec = BYTES;
    let bytes = h.port(port);
    let whole = PLACES * WIDTH;
    for chip in 0..CHIPS {
        let words = [n(PIXELS), 2, 255, 255, 0];
        let scaled = h.node(
            "coral/affine",
            &words,
            std::slice::from_ref(&bytes),
            i(PIXELS),
        );
        let words = [1, n(CHANNELS), n(GRID), n(PATCH * GRID * PATCH)];
        let apart = h.node("coral/swap-axes", &words, &[scaled], i(PIXELS));
        let words = [n(GRID), n(CHANNELS * PATCH), n(GRID), n(PATCH)];
        let patches = h.node("coral/swap-axes", &words, &[apart], i(PIXELS));
        let w = h.shared(weights[chip], Bf16, 0, i(WIDTH * OF_A_PATCH));
        let words = [n(PLACES), n(WIDTH), n(OF_A_PATCH), 0];
        let made = h.node("coral/matmul", &words, &[patches, w], i(whole));
        let bias = h.shared(biases[chip], Bf16, 0, i(WIDTH));
        let words = [n(WIDTH), 0, n(WIDTH), n(PLACES)];
        let bias = h.node("coral/repeat-slice", &words, &[bias], i(whole));
        let words = [n(whole), 2, 0];
        let biased = h.node("coral/add", &words, &[made, bias], i(whole));
        let positions = h.shared(positions[chip], Bf16, 0, i(whole));
        let embedded = h.node("coral/add", &words, &[biased, positions], i(whole));
        h.store(out[chip], Bf16, i(whole), embedded);
    }
    h
}

/// The number of the format of plain bytes in the tests' table.
pub(super) const BYTES: u64 = 10;

/// The unit's module, where a view may name that format.
pub(super) fn with_bytes(h: &Hand) -> Result<Module, EmitError> {
    let d = deployment_with_bytes(h);
    crate::emit(&d, 0, 0, &h.arrays, MESH, &crate::calls::plain())
}

const MESH: MeshShape = MeshShape {
    chips: CHIPS as u64,
};

fn deployment_with_bytes(h: &Hand) -> DeploymentWire {
    let d = h.deployment();
    assert_eq!(d.policy.codecs[BYTES as usize].id, "coral/u8");
    d
}

/// What the proved check of a unit has against the unit's own module for so many chips.
pub(super) fn refused_with_bytes(h: &Hand, chips: u64) -> Vec<Unchecked> {
    let mesh = MeshShape { chips };
    let d = deployment_with_bytes(h);
    let made = crate::emit_with_notes(&d, 0, 0, &h.arrays, mesh, &crate::calls::plain());
    let (made, who) = made.expect("one text");
    let policy = &d.policy;
    refusals(&made, &d.contracts[0], &policy.ops, &policy.codecs, &who)
}

/// Number `(channel, y, x)` of the patch in row `row` and column `column` of the picture.
fn pixel(row: usize, column: usize, at: usize) -> usize {
    let (channel, y, x) = (at / (PATCH * PATCH), at / PATCH % PATCH, at % PATCH);
    let side = GRID * PATCH;
    (channel * side + row * PATCH + y) * side + column * PATCH + x
}

/// The rows of [`start`]: the patches by `at`, the bias `c` and the positions `p`.
fn embedded(
    bytes: &[f64],
    w: &[f64],
    c: &[f64],
    p: &[f64],
    at: impl Fn(usize, usize, usize) -> usize,
) -> Vec<NearNumber> {
    let mut out = vec![];
    for place in 0..PLACES {
        let one = |i: usize| {
            let x = bytes[at(place / GRID, place % GRID, i)];
            exact(&[(2.0 * x - 255.0) / 255.0])[0]
                .rounded(F32_)
                .rounded(BF16)
        };
        let row: Vec<NearNumber> = (0..OF_A_PATCH).map(one).collect();
        for (i, made) in product(&row, w).into_iter().enumerate() {
            let twice = |a: NearNumber, b: f64| sum(&[a, exact(&[b])[0]], &[(1, F32_), (1, BF16)]);
            let biased = twice(made.rounded(BF16), c[i]);
            out.push(twice(biased, p[place * WIDTH + i]));
        }
    }
    out
}

#[test]
fn the_patches_have_their_bias_and_their_positions() {
    let module = with_bytes(&start()).expect("one text");
    // The bytes are cut once, for all copies.
    let turns = module
        .steps
        .iter()
        .filter(|s| matches!(s.op, Operation::Transpose { .. }));
    assert_eq!(turns.count(), 2);
    assert_eq!(module.inputs.len(), 4);
    let bytes: Vec<f64> = (0..PIXELS)
        .map(|i| ((i * 37 + i / 7) % 256) as f64)
        .collect();
    let (w, c) = (small(WIDTH * OF_A_PATCH, 3, 1), small(WIDTH, 5, 2));
    let p = small(PLACES * WIDTH, 7, 3);
    let wanted = embedded(&bytes, &w, &c, &p, pixel);
    // Planted: the bias left out, the positions one off, rows and columns of patches exchanged, and
    // rows and columns inside a patch.
    let mut one_off = p.clone();
    one_off.rotate_left(WIDTH);
    let faults = [
        ("no bias", embedded(&bytes, &w, &[0.0; WIDTH], &p, pixel)),
        (
            "positions one off",
            embedded(&bytes, &w, &c, &one_off, pixel),
        ),
        (
            "patches exchanged",
            embedded(&bytes, &w, &c, &p, |r, q, i| pixel(q, r, i)),
        ),
        ("a patch turned", {
            let turned = |i: usize| i / 4 * 4 + [0, 2, 1, 3][i % 4];
            embedded(&bytes, &w, &c, &p, |r, q, i| pixel(r, q, turned(i)))
        }),
    ];
    for (name, fault) in &faults {
        is_seen(name, &wanted, fault);
    }
    let mut numbers = vec![bytes];
    for of in [w, c, p, numbers_of(&wanted)] {
        numbers.extend(vec![of; CHIPS]);
    }
    case("ranks-picture-start", &module, &numbers, limit(&wanted));
}

/// Four places of two heads of two numbers, on each chip the attention over the unit's own values:
/// the sums of what the chip was given and of its bias.
fn attention(words: [u64; 8]) -> Hand {
    let whole = PLACES * WIDTH;
    let (n, i) = (whole as u64, whole as i64);
    let mut h = Hand::new(1, 0);
    let x = each(&mut h, Bf16, &[1, whole]);
    let y = each(&mut h, Bf16, &[1, whole]);
    let out = each(&mut h, Bf16, &[1, whole]);
    for chip in 0..CHIPS {
        let [x, y] = [x[chip], y[chip]].map(|b| h.row(b, Bf16, i));
        let mut add = |a: &OperandWire, b: &OperandWire| {
            h.node("coral/add", &[n, 2, 0], &[a.clone(), b.clone()], i)
        };
        let own = [add(&x, &y), add(&y, &y), add(&x, &x)];
        let made = h.node("coral/attention", &words, &own, i);
        h.store(out[chip], Bf16, i, made);
    }
    h
}

#[test]
fn an_attention_reads_the_keys_that_its_unit_made() {
    let words = [PLACES as u64, 2, 2, 2, 0, 0, 0, 0];
    let module = attention(words).on(CHIPS as u64).expect("one text");
    let products = module
        .steps
        .iter()
        .filter(|s| matches!(s.op, Operation::DotGeneral { .. }));
    assert_eq!((products.count(), module.inputs.len()), (2, 2));
    // Queries of 0 weigh all places alike, so what comes out is the mean of the values, 2 x, over
    // the four places of each head: the weights are 1/4, which bf16 has, and so has the sum.
    let x = small(PLACES * WIDTH, 4, 1);
    let y: Vec<f64> = x.iter().map(|v| -v).collect();
    let mean = |e: usize| (0..PLACES).map(|p| 2.0 * x[p * WIDTH + e]).sum::<f64>() / 4.0;
    let wanted: Vec<f64> = (0..PLACES * WIDTH).map(|k| mean(k % WIDTH)).collect();
    // Under a causal mask the first place would see itself alone.
    assert_ne!(
        wanted[..WIDTH],
        x[..WIDTH].iter().map(|v| 2.0 * v).collect::<Vec<_>>()
    );
    let mut numbers = vec![];
    for of in [x, y, wanted] {
        numbers.extend(vec![of; CHIPS]);
    }
    case("ranks-picture-attention", &module, &numbers, 0.0);
    // With a mask it is an attention over a pool, and these are no pool's.
    for mask in [1, 2] {
        let mut words = words;
        (words[4], words[5]) = (mask, if mask == 2 { 3 } else { 0 });
        let why = attention(words).on(CHIPS as u64).expect_err("a refusal");
        assert!(format!("{why:?}").contains("other than the keys and the values of one pool"));
    }
}
