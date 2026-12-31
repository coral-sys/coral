use super::super::{Items, Mistake, Operands};
use super::{CHOICE, PRODUCT, SUM, WEIGHTS};
use crate::oracle::{Members, Term};

fn one(values: &[f64]) -> Members<'_> {
    Members(vec![Term {
        values,
        bounds: &[],
    }])
}

fn wrong(
    list: &[Mistake],
    name: &str,
    words: &[u64],
    all: &[Operands<'_>],
    at: usize,
) -> Result<Vec<f64>, String> {
    let m = list
        .iter()
        .find(|m| m.name == name)
        .expect("a mistake of the list");
    let numbers: Vec<usize> = (0..all.len()).collect();
    (m.wrong)(words, &Items::new(all, &numbers, at, &[]).expect("an item"))
}

/// Four experts, best first 2, 0, 3, 1; the next row has them the other way round.
#[test]
fn each_mistake_of_a_choice_and_its_weights_takes_what_its_name_says() {
    let (row, next) = ([2.0, 0.0, 3.0, 1.0], [1.0, 3.0, 0.0, 2.0]);
    let all = [Operands(vec![one(&row)]), Operands(vec![one(&next)])];
    let of = |name| wrong(CHOICE, name, &[4, 2, 0, 1, 1], &all, 0).expect(name);
    assert_eq!(of("one-rank-late"), [0.0, 3.0]);
    assert_eq!(of("least-likely-first"), [1.0, 3.0]);
    assert_eq!(of("next-rows-scores"), [1.0, 3.0]);
    let (ids, words) = ([2.0, 0.0], [4, 2, 0, 1, 3, 1, 1]);
    let all = [Operands(vec![one(&row), one(&ids)])];
    let of = |name| wrong(WEIGHTS, name, &words, &all, 0).expect(name);
    assert_eq!(of("logits-for-the-shares"), [3.0, 2.0]);
    let near = |got: Vec<f64>, want: [f64; 2]| {
        assert!(
            got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-12),
            "{got:?}, not {want:?}"
        );
    };
    let (two, four) = (
        1.0 + (-1f64).exp(),
        1.0 + (-1f64).exp() + (-2f64).exp() + (-3f64).exp(),
    );
    near(
        of("next-experts-weight"),
        [3.0 * (-1f64).exp() / two, 3.0 / two],
    );
    near(
        of("not-normalized"),
        [3.0 / four, 3.0 * (-1f64).exp() / four],
    );
    near(of("factor-left-out"), [1.0 / two, (-1f64).exp() / two]);
}

/// Three experts, each one row of two; the first item takes the last expert and the first.
#[test]
fn each_mistake_of_a_product_takes_what_its_name_says() {
    let words = [3, 2, 2, 1, 0, 0, 3, 1, 0];
    let (weights, ids) = ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2.0, 0.0]);
    let (x, y) = ([1.0, 10.0], [2.0, 0.0]);
    let all = [&x, &y].map(|x| Operands(vec![one(x), one(&ids), one(&weights)]));
    let of = |name| wrong(PRODUCT, name, &words, &all, 0).expect(name);
    assert_eq!(
        of("next-experts-matrix"),
        [21.0, 43.0],
        "after the last expert the first"
    );
    assert_eq!(of("last-term-left-out"), [5.0, 1.0]);
    assert_eq!(of("next-rows-input"), [10.0, 2.0]);
    let alone = wrong(PRODUCT, "next-rows-input", &words, &all[..1], 0).expect_err("one item");
    assert!(alone.contains("no other row"), "{alone}");
    // Of experts 1 and 2 alone, the first has no matrix here: another device adds it.
    let (part, here) = ([3, 2, 2, 1, 0, 1, 2, 1, 0], [3.0, 4.0, 5.0, 6.0]);
    let all = [Operands(vec![one(&x), one(&ids), one(&here)])];
    assert_eq!(
        wrong(PRODUCT, "last-term-left-out", &part, &all, 0).expect("a value"),
        [5.0, 0.0]
    );
}

#[test]
fn each_mistake_of_a_sum_takes_what_its_name_says() {
    let (weights, results) = ([2.0, 3.0], [1.0, 10.0, 100.0, 1000.0]);
    let all = [Operands(vec![one(&weights), one(&results)])];
    let of = |name| wrong(SUM, name, &[2, 2, 0], &all, 0).expect(name);
    assert_eq!(of("weights-left-out"), [101.0, 1010.0]);
    assert_eq!(of("last-expert-left-out"), [2.0, 20.0]);
    assert_eq!(of("next-experts-weight"), [203.0, 2030.0]);
}
