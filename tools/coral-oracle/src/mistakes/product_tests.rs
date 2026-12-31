use super::super::{asked, Items, Operands};
use super::{LONGER, MISTAKES};
use crate::oracle::{node, Members, Op, Term};

fn one(values: &[f64]) -> Members<'_> {
    Members(vec![Term {
        values,
        bounds: &[],
    }])
}

/// What mistake `name` gives item 0 of `rows` rows by the weight `w`.
fn wrong(name: &str, words: &[u64; 4], rows: &[&[f64]], w: &[f64]) -> Result<Vec<f64>, String> {
    let all: Vec<Operands<'_>> = rows
        .iter()
        .map(|x| Operands(vec![one(x), one(w)]))
        .collect();
    let m = MISTAKES
        .iter()
        .chain(LONGER)
        .find(|m| m.name == name)
        .expect("a mistake of the list");
    let op = Op::Matmul {
        places: 1,
        out: words[1] as usize,
        inner: words[2] as usize,
    };
    let right = node(&op, &all[0].0).expect("the oracle").values;
    let numbers: Vec<usize> = (0..all.len()).collect();
    (m.wrong)(
        words,
        &Items::new(&all, &numbers, 0, &right).expect("item 0"),
    )
}

/// Two outputs of three terms: every mistake's own numbers.
#[test]
fn each_mistake_gives_its_own_product() {
    let (words, w) = ([1, 2, 3, 0], [1.0, 10.0, 100.0, 2.0, 20.0, 200.0]);
    let rows: [&[f64]; 2] = [&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]];
    let of = |name| wrong(name, &words, &rows, &w).expect(name);
    assert_eq!(of("first-term-left-out"), [320.0, 640.0]);
    assert_eq!(of("last-term-left-out"), [21.0, 42.0]);
    assert_eq!(of("next-row-read"), [654.0, 1308.0]);
    // As three rows of two: (1, 10), (100, 2), (20, 200).
    assert_eq!(of("weight-by-its-other-axis"), [261.0, 614.0]);
    assert_eq!(of("twice-the-result"), [642.0, 1284.0]);
}

/// The sums here are the oracle's: another row's product is that row's own, and the last 16 terms
/// are what is missing without them.
#[test]
fn the_sums_are_the_oracles() {
    let (out, inner) = (5, 37);
    let words = [1, out as u64, inner as u64, 0];
    let x: Vec<f64> = (0..inner)
        .map(|k| (k * 7 % 11) as f64 / 8.0 - 0.5)
        .collect();
    let w: Vec<f64> = (0..out * inner)
        .map(|k| (k * 5 % 13) as f64 / 4.0 - 1.5)
        .collect();
    let right = node(
        &Op::Matmul {
            places: 1,
            out,
            inner,
        },
        &[one(&x), one(&w)],
    )
    .expect("a product")
    .values;
    let other: Vec<f64> = x.iter().map(|x| 1.0 - x).collect();
    let next = wrong("next-row-read", &words, &[&other, &x], &w).expect("a product");
    assert!(
        next.iter().zip(&right).all(|(t, y)| (t - y).abs() < 1e-9),
        "{next:?} {right:?}"
    );
    // The last 16 of 37 terms, on their own.
    let short = wrong("last-sixteen-terms-left-out", &words, &[&x], &w).expect("a product");
    let last = |n: usize| (21..37).map(|k| x[k] * w[n * inner + k]).sum::<f64>();
    assert!((0..out).all(|n| (short[n] + last(n) - right[n]).abs() < 1e-9));
}

/// One row has no next one: that is said, not passed over.
#[test]
fn a_mistake_that_a_case_cannot_show_is_an_error() {
    let e =
        wrong("next-row-read", &[1, 1, 2, 0], &[&[1.0, 2.0]], &[1.0, 1.0]).expect_err("one row");
    assert!(e.contains("no other row"), "{e}");
    let names = |items| {
        asked(
            &[("coral/matmul", MISTAKES)],
            "coral/matmul",
            &[1, 2, 16, 0],
            items,
        )
        .expect("listed")
        .len()
    };
    assert_eq!(
        (names(1), names(2)),
        (MISTAKES.len() - 1, MISTAKES.len()),
        "at one item no next row"
    );
}

/// Two rows in one item: each row's own mistake, as if it were alone.
#[test]
fn an_item_of_several_rows_has_the_mistake_in_each() {
    let w = [1.0, 10.0, 100.0, 2.0, 20.0, 200.0];
    let rows: [&[f64]; 2] = [&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]];
    let both = rows.concat();
    let right = node(
        &Op::Matmul {
            places: 2,
            out: 2,
            inner: 3,
        },
        &[one(&both), one(&w)],
    )
    .expect("a product")
    .values;
    let all = [Operands(vec![one(&both), one(&w)])];
    let items = Items::new(&all, &[0], 0, &right).expect("an item");
    for name in [
        "first-term-left-out",
        "last-term-left-out",
        "weight-by-its-other-axis",
        "twice-the-result",
    ] {
        let m = MISTAKES
            .iter()
            .find(|m| m.name == name)
            .expect("a mistake of the list");
        let each = [0, 1]
            .map(|r| wrong(name, &[1, 2, 3, 0], &[rows[r]], &w).expect(name))
            .concat();
        assert_eq!(
            (m.wrong)(&[2, 2, 3, 0], &items).expect(name),
            each,
            "{name}"
        );
    }
}
