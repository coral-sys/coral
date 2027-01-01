//! What a layer of Gemma 3 has beside a Llama's, on eight chips: the embedding cut by its rows and
//! scaled, and the GELU gate of which each chip has a part.
use super::by_hand::Hand;
use super::ranks::{case, small};
use super::rows::each_row;
use super::row;
use crate::cases::write_text;
use crate::emit::dense::tests::gemma::{gates, gelu_gated, scaled};
use crate::ir::Element::{self, Bf16, I32};
use crate::ir::{BinaryOperation, Instruction, Module, Operation};
use crate::tests::near::{is_seen, limit, numbers_of, BF16};
use coral_plan_schema::data::OperandWire;
use coral_plan_schema::ids::BufferIxWire;

const CHIPS: usize = 8;

/// An array a chip.
fn each(h: &mut Hand, element: Element, shape: [usize; 2]) -> Vec<BufferIxWire> {
    let one = |chip| {
        let b = h.array(element, &shape.map(|n| n as u64));
        h.on_chip(b.0 as usize, chip);
        b
    };
    (0..CHIPS).map(one).collect()
}

/// The rows of a table of `vocabulary` rows that `rows` tokens name, of which each chip has an
/// eighth: eight lookups and their sum, which goes to every chip. With `scale` it is scaled first,
/// once for each chip.
fn embedded(rows: usize, vocabulary: usize, width: usize, scale: Option<(u64, u64)>) -> Hand {
    let n = |x: usize| x as u64;
    let mut h = Hand::new(rows as i64, 0);
    let own = vocabulary / CHIPS;
    let tokens = h.array(I32, &[n(rows)]);
    let tables = each(&mut h, Bf16, [own, width]);
    let out = each(&mut h, Bf16, [rows, width]);
    let token = h.row(tokens, I32, 1);
    let mut found = vec![];
    for (chip, table) in tables.into_iter().enumerate() {
        let table = h.shared(table, Bf16, 0, (own * width) as i64);
        let words = [1, n(own), n(width), n(chip * own)];
        let args = [token.clone(), table];
        found.push(h.node("coral/lookup-rows", &words, &args, width as i64));
    }
    let words = [n(width), n(CHIPS), 0];
    let whole = h.node("coral/add", &words, &found, width as i64);
    for out in out {
        let made = scale.map(|(over, under)| {
            let words = [n(width), over, under, 0];
            h.node(
                "coral/scale",
                &words,
                std::slice::from_ref(&whole),
                width as i64,
            )
        });
        h.store(out, Bf16, width as i64, made.unwrap_or(whole.clone()));
    }
    h
}

/// The table has a row of 5,376 numbers for each of 262,208 words, 32,776 rows a chip. No number is
/// computed here: the text goes to the real chips' compiler beside the cases.
#[test]
fn the_embedding_of_gemma_is_one_text_for_eight_chips() {
    let (vocabulary, width) = (262_208, 5376);
    for rows in [32, 512] {
        let h = embedded(rows, vocabulary, width, None);
        let module = h.on(CHIPS as u64).expect("one text");
        let shapes: Vec<&[u64]> = module.inputs.iter().map(|t| &t.shape[..]).collect();
        assert_eq!(shapes, [&[rows as u64][..], &[32_776, 5376]]);
        let sums = (module.steps.iter()).filter(|s| matches!(s.op, Operation::AllReduce { .. }));
        let sums: Vec<_> = sums.flat_map(|s| &s.results).collect();
        assert_eq!(sums.len(), 1);
        // Added as the rows are kept: of each row one chip has the numbers and the others zeros.
        assert_eq!(
            (sums[0].element, &sums[0].shape[..]),
            (Bf16, &[rows as u64, 5376][..])
        );
        write_text(&format!("size-embed-262208-r{rows}-on-8"), &module);
    }
    // A chip whose rows begin where its neighbour's do.
    let mut h = embedded(32, vocabulary, width, None);
    h.ops[5].attributes[3] -= 32_776;
    let why = format!("{:?}", h.on(CHIPS as u64).expect_err("a refusal"));
    assert!(why.contains("do not all do the same"), "{why}");
}

#[test]
fn the_rows_of_all_chips_are_scaled() {
    let (rows, vocabulary, width) = (4, 24, 6);
    // Gemma 3 27B's scale. The first and the last row of a chip's part, and of the table.
    let (by, tokens) = ((147, 2), [0, 23, 8, 14]);
    let [plain, module] = [None, Some(by)]
        .map(|by| embedded(rows, vocabulary, width, by).on(CHIPS as u64))
        .map(|module| module.expect("one text"));
    // Every chip scales the same rows: the text says it once. The other product is the number of a
    // chip's first row.
    let products = |m: &Module| {
        let of = |s: &&Instruction| s.op == Operation::Binary(BinaryOperation::Multiply);
        m.steps.iter().filter(of).count()
    };
    assert_eq!(products(&module), products(&plain) + 1);
    let table = small(vocabulary * width, 9, 3);
    let found = each_row(rows, |t| row(&table, width, tokens[t]).to_vec());
    let wanted = scaled(&found, by, BF16);
    is_seen("the scale left out", &wanted, &scaled(&found, (1, 1), BF16));
    let mut numbers = vec![tokens.map(|t| t as f64).to_vec()];
    numbers.extend(table.chunks(table.len() / CHIPS).map(<[f64]>::to_vec));
    numbers.extend(vec![numbers_of(&wanted); CHIPS]);
    case("ranks-embed-scaled", &module, &numbers, limit(&wanted));
}

/// Each chip multiplies its part of the values by its part of the gate, and keeps the product.
#[test]
fn each_chip_opens_its_part_of_the_gelu_gate() {
    let mut h = Hand::new(2, 0);
    let own = 2;
    let shape = [2, own];
    let [gate, up, out] = [0; 3].map(|_| each(&mut h, Bf16, shape));
    let wide = own as i64;
    for chip in 0..CHIPS {
        let args: Vec<OperandWire> = [gate[chip], up[chip]]
            .map(|b| h.row(b, Bf16, wide))
            .to_vec();
        let made = h.node("coral/gated-gelu-tanh", &[own as u64, 0], &args, wide);
        h.store(out[chip], Bf16, wide, made);
    }
    let module = h.on(CHIPS as u64).expect("one text");
    assert_eq!((module.inputs.len(), module.outputs.len()), (2, 1));
    // Two items of 16, of which chip `c` has numbers `2 c` and `2 c + 1`.
    let (gate, up) = gates();
    let wanted = gelu_gated(&gate, &up, BF16);
    let part = |x: &[f64], chip: usize| each_row(2, |t| x[t * 16 + chip * own..][..own].to_vec());
    let y = numbers_of(&wanted);
    let numbers = [&gate, &up, &y].map(|x| (0..CHIPS).map(|c| part(x, c)).collect::<Vec<_>>());
    case(
        "ranks-gelu-gate",
        &module,
        &numbers.concat(),
        limit(&wanted),
    );
}
