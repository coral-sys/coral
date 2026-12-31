//! The kernels of a mixture of experts, on numbers worked out by hand: 3 experts, 2 a row, rows of
//! width 2, one number inside an expert. Each planted mistake gives another result than the right
//! one, or is refused.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_cpu_kernels::{catalog, codes, table, TARGET};
use coral_simulated_driver::device::{ArgKind, DeviceMem, KernelArg, OutOfRange};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::{NodeIdWire, OperandWire, PolicyWire, RegisteredSpecWire};
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::select::SelectError;

/// The bytes of `row` as f32.
fn numbers(row: &[f32]) -> Vec<u8> {
    row.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The bytes of `row` as i64.
fn ids(row: &[i64]) -> Vec<u8> {
    row.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The kernel `name` over `rows` rows: `buffers` in the order of its arguments, then its scalars.
/// The buffers afterwards.
fn run(
    name: &str,
    rows: u32,
    buffers: &[Vec<u8>],
    scalars: &[u64],
) -> Result<Vec<Vec<u8>>, OutOfRange> {
    let code = codes()
        .find(|c| c.name == name)
        .expect("a kernel of this crate");
    let kernel = table()
        .expect("the table")
        .get(&code.digest())
        .expect("in the table");
    let mut mem = DeviceMem::new();
    let at: Vec<u64> = buffers
        .iter()
        .map(|b| mem.alloc(b.len()).expect("room"))
        .collect();
    at.iter()
        .zip(buffers)
        .try_for_each(|(a, b)| mem.write(*a, b))?;
    let ptr = at.iter().map(|word| KernelArg {
        kind: ArgKind::Ptr,
        word: *word,
        width: 8,
    });
    let args: Vec<_> = ptr
        .chain(scalars.iter().map(|word| KernelArg {
            kind: ArgKind::Scalar,
            word: *word,
            width: 8,
        }))
        .collect();
    kernel([rows, 1, 1], [1; 3], &args, &mut mem)?;
    at.iter()
        .zip(buffers)
        .map(|(a, b)| mem.read(*a, b.len()))
        .collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect()
}

fn near(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-4)
}

/// The experts that two rows of three logits take, and their weights: divided by their sum or not,
/// times `factor`.
fn choice(logits: &[f32], normalized: u64, factor: [u64; 2]) -> (Vec<u8>, Vec<f32>) {
    let taken = run(
        "expert_choice",
        2,
        &[numbers(logits), ids(&[9; 4])],
        &[3, 2],
    )
    .expect("it runs")
    .remove(1);
    let buffers = [numbers(logits), taken.clone(), numbers(&[9.0; 4])];
    let weights = run(
        "expert_weights",
        2,
        &buffers,
        &[3, 2, normalized, factor[0], factor[1]],
    )
    .expect("it runs");
    (taken, f32s(&weights[2]))
}

/// The logits 2, 1, 0 have the softmax 0.6652, 0.2447, 0.0900.
#[test]
fn a_row_takes_its_largest_experts_with_their_weights() {
    // The second row has the largest logit last, and two equal ones: the lower number comes first.
    let logits = [2.0, 1.0, 0.0, 1.0, 1.0, 2.0];
    for (normalized, factor, want) in [
        (1, [1, 1], [0.7311, 0.2689, 0.7311, 0.2689]),
        (0, [1, 1], [0.6652, 0.2447, 0.5761, 0.2119]),
        (1, [5, 2], [1.8276, 0.6724, 1.8276, 0.6724]),
    ] {
        let (taken, weights) = choice(&logits, normalized, factor);
        assert_eq!(taken, ids(&[0, 1, 2, 0]));
        assert!(near(&weights, &want), "{weights:?}");
    }
}

/// A row with a logit that is not finite still takes experts of the table, each once, and none of
/// its weights is a number: also where that logit is the smallest in the order, so that its expert
/// is not taken. The next row keeps its own.
#[test]
fn a_logit_that_is_not_finite_shows_in_the_weights() {
    for (wrong, first) in [
        (f32::NAN, [1, 0]),
        (f32::INFINITY, [1, 0]),
        (-f32::NAN, [0, 2]),
        (f32::NEG_INFINITY, [0, 2]),
    ] {
        let (taken, weights) = choice(&[2.0, wrong, 0.0, 2.0, 1.0, 0.0], 1, [1, 1]);
        assert_eq!(taken, ids(&[first[0], first[1], 0, 1]), "{wrong}");
        assert!(
            weights[..2].iter().all(|w| w.is_nan()) && near(&weights[2..], &[0.7311, 0.2689]),
            "{weights:?}"
        );
    }
}

const GATE: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
const UP: [f32; 6] = [0.0, 1.0, 1.0, 0.0, 1.0, -1.0];
const DOWN: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];

/// What the row `(1, 2)` gets from the experts `taken` with `weights`: the four kernels' work, with
/// the gate between them. It has the matrices of `count` experts, from expert `from` on. A row
/// before it takes other experts.
fn experts(taken: [i64; 2], weights: [f32; 2], from: usize, count: usize) -> Vec<f32> {
    in_parts(taken, weights, from, count, 1)
}

/// The same with `each` experts in every part of the tables.
fn in_parts(
    taken: [i64; 2],
    weights: [f32; 2],
    from: usize,
    count: usize,
    each: usize,
) -> Vec<f32> {
    through([&GATE, &UP], taken, weights, [from, count, each])
}

/// The same with these matrices for the gate and the up product.
fn through(
    inside: [&[f32; 6]; 2],
    taken: [i64; 2],
    weights: [f32; 2],
    table: [usize; 3],
) -> Vec<f32> {
    let [from, count, each] = table;
    let taken = ids(&[2, 0, taken[0], taken[1]]);
    let product = |x: Vec<u8>, matrices: &[f32; 6], [inner, out, own]: [u64; 3]| {
        let mut buffers = vec![x, taken.clone()];
        buffers.extend(
            matrices[2 * from..2 * (from + count)]
                .chunks(2 * each)
                .map(numbers),
        );
        buffers.push(numbers(&vec![9.0; 4 * out as usize]));
        let words = [2, inner, out, own, from as u64, each as u64];
        run("expert_product", 2, &buffers, &words)
            .expect("it runs")
            .pop()
            .expect("the result")
    };
    let x = numbers(&[3.0, -1.0, 1.0, 2.0]);
    let (gate, up) = (
        product(x.clone(), inside[0], [2, 1, 0]),
        product(x, inside[1], [2, 1, 0]),
    );
    let mid = run("gated_silu", 2, &[gate, up, numbers(&[9.0; 4])], &[2])
        .expect("it runs")
        .remove(2);
    let results = product(mid, &DOWN, [1, 2, 1]);
    let buffers = [
        numbers(&[0.5, 0.5, weights[0], weights[1]]),
        results,
        numbers(&[9.0; 4]),
    ];
    f32s(&run("expert_sum", 2, &buffers, &[2, 2]).expect("it runs")[2])[2..].to_vec()
}

/// The softmax of 2 and 1.
const WEIGHTS: [f32; 2] = [0.731_058_6, 0.268_941_43];
const RIGHT: [f32; 2] = [1.0689, 0.4738];

#[test]
fn a_row_is_the_weighted_sum_of_its_experts() {
    let got = experts([0, 1], WEIGHTS, 0, 3);
    assert!(near(&got, &RIGHT), "{got:?}");
    // All experts in one weight, as Qwen3.6's bf16 checkpoint has them, or one weight each, as
    // DeepSeek's.
    assert_eq!(in_parts([0, 1], WEIGHTS, 0, 3, 3), got);
}

/// Each expert's gate and then its up in one weight: the kernel that takes both at once gives what
/// the two products and the silu give. Planted: the up before the gate, and the gates of all
/// experts before the ups.
#[test]
fn both_halves_at_once_are_the_two_products() {
    let (x, taken) = (numbers(&[3.0, -1.0, 1.0, 2.0]), ids(&[2, 0, 1, 7]));
    let product = |matrices: &[f32]| {
        let buffers = [
            x.clone(),
            taken.clone(),
            numbers(matrices),
            numbers(&[9.0; 4]),
        ];
        run("expert_product", 2, &buffers, &[2, 2, 1, 0, 0, 3])
            .expect("it runs")
            .remove(3)
    };
    let apart = run(
        "gated_silu",
        2,
        &[product(&GATE), product(&UP), numbers(&[9.0; 4])],
        &[2],
    )
    .expect("it runs")
    .remove(2);
    let whole = |weight: Vec<f32>| {
        let buffers = [
            numbers(&weight),
            x.clone(),
            taken.clone(),
            numbers(&[9.0; 4]),
        ];
        run("gated_experts", 2, &buffers, &[2, 2, 1, 3])
            .expect("it runs")
            .remove(3)
    };
    let pairs = |first: &[f32], second: &[f32]| {
        first
            .chunks(2)
            .zip(second.chunks(2))
            .flat_map(|(a, b)| [a, b].concat())
            .collect::<Vec<f32>>()
    };
    let got = whole(pairs(&GATE, &UP));
    assert!(
        near(&f32s(&got), &f32s(&apart)),
        "{:?} {:?}",
        f32s(&got),
        f32s(&apart)
    );
    assert_eq!(f32s(&got)[3], 0.0, "number 7 is no expert's");
    for other in [pairs(&UP, &GATE), [GATE, UP].concat()] {
        assert!(!near(&f32s(&whole(other)), &f32s(&apart)));
    }
}

/// Two devices with a part of the experts each: an expert of the other one gives zeros, and the two
/// sums add up.
#[test]
fn the_parts_of_two_devices_add_up() {
    let (one, two) = (
        experts([0, 1], WEIGHTS, 0, 1),
        experts([0, 1], WEIGHTS, 1, 2),
    );
    assert!(
        near(&one, &[1.0689, 0.0]) && near(&two, &[0.0, 0.4738]),
        "{one:?} {two:?}"
    );
}

#[test]
fn a_planted_mistake_gives_another_row() {
    for (mistake, got, want) in [
        (
            "another expert's matrix",
            experts([0, 2], WEIGHTS, 0, 3),
            [0.3003, -0.7686],
        ),
        (
            "one expert lost",
            experts([0, -1], WEIGHTS, 0, 3),
            [1.0689, 0.0],
        ),
        (
            "one expert twice",
            experts([0, 0], WEIGHTS, 0, 3),
            [1.4621, 0.0],
        ),
        (
            "the weight of another expert",
            experts([0, 1], [WEIGHTS[1], WEIGHTS[0]], 0, 3),
            [0.3932, 1.2878],
        ),
        (
            "weights not divided by their sum",
            experts([0, 1], [0.665_240_94, 0.244_728_48], 0, 3),
            [0.9727, 0.4311],
        ),
        (
            "gate and up exchanged",
            through([&UP, &GATE], [0, 1], WEIGHTS, [0, 3, 1]),
            [1.2878, 0.3932],
        ),
    ] {
        assert!(
            near(&got, &want) && !near(&got, &RIGHT),
            "{mistake}: {got:?}"
        );
    }
}

/// A node of the group of five: its operation, its words, what it reads and its length. The five
/// are nodes 0 to 4.
type Part = (&'static str, Vec<u64>, Vec<u64>, u64);

/// The weight, the row and the experts that the group reads.
const LEAVES: [u64; 3] = [10, 11, 12];

/// Five experts of which a row takes two, rows of 7, three numbers inside an expert: the two cuts,
/// the two products and the silu.
fn group() -> Vec<Part> {
    let ([weight, x, taken], product) = (LEAVES, vec![5, 2, 7, 3, 0, 0, 5, 1, 1]);
    vec![
        ("coral/slice", vec![5, 42, 0, 21], vec![weight], 105),
        ("coral/slice", vec![5, 42, 21, 21], vec![weight], 105),
        (
            "coral/expert-product",
            product.clone(),
            vec![x, taken, 0],
            6,
        ),
        ("coral/expert-product", product, vec![x, taken, 1], 6),
        ("coral/gated-silu", vec![6, 1], vec![2, 3], 6),
    ]
}

/// The contract that the catalog makes for `group`, or why it makes none.
fn chosen(group: &[Part]) -> Result<BuiltWire, SelectError> {
    let row = |id: &str, words: &[u64]| RegisteredSpecWire {
        id: id.into(),
        attributes: words.to_vec(),
    };
    let node = |n: u64| NodeIdWire {
        base: NodeIxWire(n),
        sub: 0,
    };
    let policy = PolicyWire {
        ops: group.iter().map(|(id, words, ..)| row(id, words)).collect(),
        codecs: vec![row("coral/f32", &[]), row("coral/i64", &[])],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let op = |(op, (_, _, reads, len)): (u64, &Part)| NeedOpWire {
        node: node(op),
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        inputs: reads.iter().copied().map(node).collect(),
        op,
        len: *len,
    };
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: TARGET.to_string(),
        ops: (0..).zip(group).map(op).collect(),
        bucket: BatchBucketWire {
            requests: 4,
            tokens: 4,
        },
        max_picked_tokens: 4,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: None,
        params: vec![("rows".to_string(), ParamIxWire(0))],
        rank: 0,
        device: 0,
        ranks: vec![0],
    };
    catalog().select(&need).map(|pick| pick.built)
}

/// The contract has the five operations, each with what it reads, and a buffer for the last value
/// alone.
#[test]
fn the_group_s_contract_stores_its_last_value_alone() {
    use OperandWire::{Body, Input};
    let k = chosen(&group()).expect("a contract");
    let reads: Vec<_> = k.contract.body.iter().map(|b| b.args.clone()).collect();
    let product = |half| vec![Input(1), Input(2), Body(half)];
    assert_eq!(
        reads,
        [
            vec![Input(0)],
            vec![Input(0)],
            product(0),
            product(1),
            vec![Body(2), Body(3)]
        ]
    );
    assert_eq!(
        k.binding
            .inputs
            .iter()
            .map(|t| t.node.base.0)
            .collect::<Vec<_>>(),
        LEAVES
    );
    assert_eq!(
        k.binding
            .outputs
            .iter()
            .map(|t| t.node.base.0)
            .collect::<Vec<_>>(),
        [4]
    );
    assert!(matches!(k.contract.outputs[..], [ref out] if out.source == Body(4)));
    let bytes: Vec<_> = k
        .buffers
        .iter()
        .map(|b| (b.role.as_str(), b.bytes))
        .collect();
    assert_eq!(
        bytes,
        [
            ("weight", Some(4 * 210)),
            ("x", Some(4 * 28)),
            ("ids", Some(8 * 8)),
            ("out", Some(4 * 24))
        ]
    );
}

/// Planted: groups of the same five operations that read something else, or whose words do not fit.
/// The kernel would compute another value than the group's, so each is refused, for its own reason.
#[test]
fn a_group_that_the_kernel_does_not_compute_is_refused() {
    let [weight, x, taken] = LEAVES;
    let other = 13;
    let halves = "the kernel takes the gate of each expert and then its up in one weight";
    let form = "the kernel takes two products of one form with all experts, and the silu of the whole of them";
    let one_weight = "the kernel takes the gates and the ups out of one weight";
    let one_row = "the kernel multiplies one row by the gate and the up of the same experts";
    let silu = "the kernel multiplies the silu of the gates' product by the ups'";
    type Plant = (&'static str, fn(&mut Vec<Part>, [u64; 4]), &'static str);
    let plants: [Plant; 10] = [
        (
            "the ups of another weight",
            |g, [.., other]| g[1].2 = vec![other],
            one_weight,
        ),
        (
            "the ups out of the row",
            |g, [_, x, ..]| g[1].2 = vec![x],
            one_weight,
        ),
        (
            "another row for the ups",
            |g, [_, _, taken, other]| g[3].2 = vec![other, taken, 1],
            one_row,
        ),
        (
            "other experts for the ups",
            |g, [_, x, _, other]| g[3].2 = vec![x, other, 1],
            one_row,
        ),
        (
            "the ups' row and experts exchanged",
            |g, [_, x, taken, _]| g[3].2 = vec![taken, x, 1],
            one_row,
        ),
        (
            "both products with the gates",
            |g, [_, x, taken, _]| g[3].2 = vec![x, taken, 0],
            silu,
        ),
        ("the silu of the ups", |g, _| g[4].2 = vec![3, 2], silu),
        (
            "the up before the gate",
            |g, _| (g[0].1[2], g[1].1[2]) = (21, 0),
            halves,
        ),
        (
            "rows of another width for the ups",
            |g, _| (g[3].1[2], g[3].1[3]) = (3, 7),
            form,
        ),
        (
            "a silu of fewer numbers",
            |g, _| (g[4].1[0], g[4].3) = (5, 5),
            form,
        ),
    ];
    for (what, plant, why) in plants {
        let mut wrong = group();
        plant(&mut wrong, [weight, x, taken, other]);
        assert_ne!(wrong, group(), "{what}");
        let refused = chosen(&wrong).err();
        assert_eq!(
            refused,
            Some(SelectError::NotBuilt(
                "coral.cpu/gated-experts-f32".into(),
                why
            )),
            "{what}"
        );
    }
}
