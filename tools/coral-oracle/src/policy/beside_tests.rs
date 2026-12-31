//! Which contracts have a rule beside their operators' lines: by a small contract of each kind, and
//! one thing of it changed at a time.
use super::*;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{AffineData, EventData, LaunchData, LinearData, PortData, ViewData};

const FP8: &str = "coral/fp8-e4m3-blk";
const HALF: &str = "coral/bf16";

fn zero() -> AffineData {
    AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// A contract over the operators `ops`, each with its operands, whose ports have the formats
/// `ports`, and one launch of the digest `launch`.
fn of(ports: &[&str], ops: &[(&str, &[OperandData])], launch: &[u8]) -> (PolicyData, ContractData) {
    let row = |id: &str| RegisteredSpec {
        id: id.to_string(),
        attributes: vec![],
    };
    let port = |codec: usize| PortData {
        view: ViewData {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            cells: vec![],
            write_units: vec![],
            codec: codec as u64,
            lane: zero().linear,
        },
        members: zero(),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let node = |(op, (_, args)): (usize, &(&str, &[OperandData]))| BodyNodeData {
        op: op as u64,
        args: args.to_vec(),
        len: zero(),
    };
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: launch.to_vec(),
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let policy = PolicyData {
        ops: ops.iter().map(|(id, _)| row(id)).collect(),
        codecs: ports.iter().map(|id| row(id)).collect(),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let contract = ContractData {
        events: vec![event],
        items: zero(),
        inputs: (0..ports.len()).map(port).collect(),
        body: ops.iter().enumerate().map(node).collect(),
        outputs: vec![],
    };
    (policy, contract)
}

/// **A product has the rule where its row and its weights are FP8 numbers, and nowhere else**: the
/// row by a port of codes or by the body's rounding, the weights by such a port or by a slice of
/// one, for both kinds of product.
#[test]
fn a_product_of_fp8_numbers_alone_has_the_rule_for_its_sums() {
    use OperandData::{Body, Input};
    let asked = |ports: &[&str], ops: &[(&str, &[OperandData])]| {
        let (p, c) = of(ports, ops, &[]);
        let all = fp8_products(&p, &c);
        assert_eq!(
            beside(&p, &c),
            RulesBeside {
                squares: false,
                fp8_sums: all.contains(&true)
            }
        );
        all
    };
    let product = [("coral/matmul", &[Input(0), Input(1)][..])];
    assert_eq!(asked(&[FP8, FP8], &product), [true]);
    assert_eq!(asked(&[HALF, FP8], &product), [false], "a row of 16 bits");
    assert_eq!(asked(&[FP8, HALF], &product), [false], "weights of 16 bits");
    let rounded = [
        ("coral/quant-fp8-e4m3", &[Input(0)][..]),
        ("coral/matmul", &[Body(0), Input(1)][..]),
    ];
    assert_eq!(
        asked(&[HALF, FP8], &rounded),
        [false, true],
        "the rounding adds nothing"
    );
    let sliced = [
        ("coral/slice", &[Input(1)][..]),
        ("coral/matmul", &[Input(0), Body(0)][..]),
    ];
    assert_eq!(asked(&[FP8, FP8], &sliced), [false, true]);
    assert_eq!(asked(&[FP8, HALF], &sliced), [false, false]);
    // An experts' product takes the row, the experts and the weights.
    let experts = [("coral/expert-product", &[Input(0), Input(1), Input(2)][..])];
    assert_eq!(asked(&[FP8, HALF, FP8], &experts), [true]);
    assert_eq!(asked(&[FP8, FP8, HALF], &experts), [false]);
    assert_eq!(
        asked(&[FP8, FP8], &[("coral/matmul", &[Input(0)][..])]),
        [false],
        "no weights"
    );
    assert_eq!(
        asked(&[FP8, FP8], &[("coral/add", &[Input(0), Input(1)][..])]),
        [false],
        "no product"
    );
}

/// The room for a square of 64 rows goes by the launch's digest alone.
#[test]
fn a_launch_of_the_two_named_ones_has_the_room_for_its_squares() {
    let has = |digest: &[u8]| {
        let (p, c) = of(&[], &[], digest);
        assert_eq!(
            beside(&p, &c),
            RulesBeside {
                squares: squares(&c),
                fp8_sums: false
            }
        );
        squares(&c)
    };
    assert!(has(&SQUARED));
    let mut other = SQUARED;
    other[31] ^= 1;
    assert!(!has(&other) && !has(&SQUARED[..31]) && !has(&[]));
}
