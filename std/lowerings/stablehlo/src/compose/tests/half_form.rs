//! Runs of a row that begin at another number on each chip, and what stands on them: attention of
//! which each chip has some query heads over one key head, and the row of all of them.
use super::attention::{attended_step, port, C, D, G, H, M, P};
use super::by_hand::Hand;
use super::ranks::{case, small};
use super::rows::{each_row, ONCE};
use super::{bf16_bits, row};
use crate::ir::Element::{Bf16, I32, U16};
use crate::ir::Operation;
use coral_plan_schema::data::OperandWire;

/// One query head a chip, two chips a key head.
const CHIPS: usize = H;
const ROWS: usize = 4;
/// A chip's arrays: its queries, its keys, its values, its pool, the keys and the values that it
/// keeps, and the row.
const EACH: usize = 7;
const TABLES: usize = 3;

/// Where the runs of each chip begin: of the keys, of the values, of the queries, and of those once
/// more.
type Firsts = [[usize; 4]; CHIPS];

const RIGHT: Firsts = [
    [0, 0, 0, 0],
    [0, 0, 0, D],
    [D, D, 2 * D, 0],
    [D, D, 2 * D, D],
];

fn half_form(firsts: Firsts) -> Hand {
    let n = |x: usize| x as u64;
    let mut h = Hand::new(ROWS as i64, 0);
    let tables = [
        h.array(I32, &[3, n(M)]),
        h.array(I32, &[2]),
        h.array(I32, &[3]),
    ];
    let mut parts = vec![];
    let mut whole = vec![];
    for (chip, first) in firsts.iter().enumerate() {
        // Keys and values are kept as they came, so they stand as bits; the queries are computed
        // on.
        let own = [
            h.array(Bf16, &[4, n(H * D)]),
            h.array(U16, &[4, n(G * D)]),
            h.array(U16, &[4, n(G * D)]),
            h.array(U16, &[n(P), n(C), 2, 1, n(D)]),
            h.array(U16, &[4, n(D)]),
            h.array(U16, &[4, n(D)]),
            h.array(Bf16, &[4, n(H * D)]),
        ];
        for b in own {
            h.on_chip(b.0 as usize, chip);
        }
        let [q, k, v, pool, kept_k, kept_v, out] = own;
        let q = h.row(q, Bf16, (H * D) as i64);
        let pairs = [k, v].map(|b| h.row(b, Bf16, (G * D) as i64));
        let mut run = |x: OperandWire, of: usize, which: usize, some: usize| {
            let words = [1, n(of), n(first[which]), n(some)];
            h.node("coral/slice", &words, &[x], some as i64)
        };
        let [k, v] = pairs;
        let (k, v) = (run(k, G * D, 0, D), run(v, G * D, 1, D));
        let of_key_head = run(q, H * D, 2, 2 * D);
        let mut args = vec![run(of_key_head, 2 * D, 3, D)];
        for half in 0..2 {
            args.push(OperandWire::Input(h.contract.inputs.len() as u64));
            (h.contract.inputs).push(port(pool, tables, [1, D], half, false));
        }
        let words = [1, 1, 1, n(D), 0, 0, 0, 0];
        parts.push(h.node("coral/attention", &words, &args, D as i64));
        h.store(kept_k, Bf16, D as i64, k);
        h.store(kept_v, Bf16, D as i64, v);
        whole.push(out);
    }
    let widths = [vec![1], vec![n(D); CHIPS]].concat();
    let all = h.node("coral/concat", &widths, &parts, (H * D) as i64);
    for out in whole {
        h.store(out, Bf16, (H * D) as i64, all.clone());
    }
    h
}

/// The numbers of every array, given and left, where the runs begin at `firsts`: buffer `b` is
/// array `b - TABLES` of the chips, in order.
fn numbers_at(firsts: Firsts) -> Vec<Vec<f64>> {
    let (given, _) = attended_step();
    let [q, pool, table, lens, starts] = &given[..] else {
        panic!("five arrays");
    };
    let run = |x: &[f64], of: usize, first: usize, some: usize| {
        each_row(ROWS, |t| row(x, of, t)[first..first + some].to_vec())
    };
    let whole = attended_as_said(firsts);
    let (k, v) = (small(ROWS * G * D, 7, 3), small(ROWS * G * D, 9, 5));
    let mut all = vec![table.clone(), lens.clone(), starts.clone()];
    for (chip, first) in firsts.iter().enumerate() {
        // The pool of the chip's own key head, whatever the runs say.
        let own: Vec<f64> = pool
            .chunks(G * D)
            .flat_map(|r| r[chip / 2 * D..][..D].to_vec())
            .collect();
        all.extend([
            q.clone(),
            bf16_bits(&k),
            bf16_bits(&v),
            own,
            bf16_bits(&run(&k, G * D, first[0], D)),
            bf16_bits(&run(&v, G * D, first[1], D)),
            whole.clone(),
        ]);
    }
    all
}

/// The row of all query heads, where chip `c` asks with the numbers that its two runs name, over
/// key head `c / 2`: the meaning of the whole attention with these queries at each head's place.
fn attended_as_said(firsts: Firsts) -> Vec<f64> {
    let (mut given, _) = attended_step();
    let asked = |r: &[f64]| -> Vec<f64> {
        let one = |first: &[usize; 4]| r[first[2] + first[3]..][..D].to_vec();
        firsts.iter().flat_map(one).collect()
    };
    let q: Vec<f64> = given[0].chunks(H * D).flat_map(asked).collect();
    given[0] = q;
    super::attention::attended_rows(&given)
}

/// Whether a module looks something up by the chip's own number.
fn asks_its_chip(h: &Hand) -> bool {
    let module = h.on(CHIPS as u64).expect("one text");
    module
        .steps
        .iter()
        .any(|s| matches!(s.op, Operation::ChipIndex))
}

#[test]
fn each_chip_attends_with_its_query_heads_over_its_key_head() {
    let module = half_form(RIGHT).on(CHIPS as u64).expect("one text");
    let numbers = numbers_at(RIGHT);
    assert_eq!(attended_as_said(RIGHT), attended_step().1);
    case("ranks-half-form", &module, &numbers, ONCE);
    // The planted faults: two entries of a table exchanged, of chips with two key heads, and every
    // chip with chip 0's. Each such text gives the numbers of what it says, and on those chips
    // others than the right ones.
    let kinds = ["keys", "values", "queries", "heads"];
    for (which, kind) in kinds.into_iter().enumerate() {
        let mut exchanged = RIGHT;
        let (a, b) = if which == 3 { (0, 1) } else { (1, 2) };
        (exchanged[a][which], exchanged[b][which]) = (RIGHT[b][which], RIGHT[a][which]);
        let mut first_alone = RIGHT;
        for own in &mut first_alone {
            own[which] = RIGHT[0][which];
        }
        for (fault, firsts) in [("exchanged", exchanged), ("of-chip-0", first_alone)] {
            let module = half_form(firsts).on(CHIPS as u64).expect("one text");
            let said = numbers_at(firsts);
            // What each chip keeps, and the row for the queries.
            let left = match which {
                0 => 4,
                1 => 5,
                _ => 6,
            };
            let differs = |chip: &usize| {
                let at = TABLES + chip * EACH + left;
                said[at] != numbers[at]
            };
            let other: Vec<usize> = (0..CHIPS).filter(differs).collect();
            let wanted = match (which, fault) {
                (2 | 3, _) => vec![0, 1, 2, 3],
                (_, "exchanged") => vec![1, 2],
                _ => vec![2, 3],
            };
            assert_eq!(other, wanted, "{kind} {fault}");
            case(
                &format!("ranks-half-form-{kind}-{fault}"),
                &module,
                &said,
                ONCE,
            );
        }
    }
}

/// Where all chips' runs begin alike the text has no table: it is the text of a unit whose words
/// are equal, which it was before.
#[test]
fn runs_that_begin_alike_ask_no_chip() {
    let alike = [[D, 0, D, 0]; CHIPS];
    assert!(!asks_its_chip(&half_form(alike)));
    for which in 0..4 {
        let mut one = alike;
        one[2][which] = D - one[2][which];
        assert!(asks_its_chip(&half_form(one)), "{which}");
    }
}

/// A run that ends outside of its row is refused when the text is made, on whatever chip.
#[test]
fn a_run_past_the_row_on_one_chip_is_refused() {
    let refused = |firsts| {
        format!(
            "{:?}",
            half_form(firsts).on(CHIPS as u64).expect_err("a refusal")
        )
    };
    for chip in 0..CHIPS {
        let mut firsts = RIGHT;
        firsts[chip][0] = D + 1;
        let why = refused(firsts);
        assert!(why.contains("slice"), "{chip}: {why}");
    }
}

/// Only where a run begins may differ by chip: neither how long it is nor what it is cut out of.
#[test]
fn another_word_of_a_run_on_one_chip_is_refused() {
    for word in [0, 1, 3] {
        let mut h = half_form(RIGHT);
        // The first node of chip 2, which has 5.
        h.ops[2 * 5].attributes[word] += 1;
        let why = format!("{:?}", h.on(CHIPS as u64).expect_err("a refusal"));
        assert!(why.contains("do not all do the same"), "{word}: {why}");
    }
}

/// A run without the word that says where it begins is refused on every chip, in words.
#[test]
fn a_run_that_does_not_say_where_it_begins_is_refused() {
    let mut h = half_form(RIGHT);
    // The first node of each chip, which has 5: the run of its keys.
    for chip in 0..CHIPS {
        h.ops[chip * 5].attributes.truncate(2);
    }
    assert!(h.on(CHIPS as u64).is_err());
}
