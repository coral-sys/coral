use super::super::{Items, Mistake, Operands};
use super::{COSINES, PAIRS, SINES};
use crate::oracle::{Members, Term};

fn one(values: &[f64]) -> Members<'_> {
    Members(vec![Term {
        values,
        bounds: &[],
    }])
}

fn wrong(list: &[Mistake], name: &str, words: &[u64], all: &[Operands<'_>]) -> Vec<f64> {
    let m = list
        .iter()
        .find(|m| m.name == name)
        .expect("a mistake of the list");
    let numbers: Vec<usize> = (0..all.len()).collect();
    (m.wrong)(words, &Items::new(all, &numbers, 0, &[]).expect("an item")).expect(name)
}

#[test]
fn each_mistake_of_the_angles_is_the_one_its_name_says() {
    let (position, by) = ([3.0], [1.0, 0.5]);
    let all = [Operands(vec![one(&position), one(&by)])];
    let of = |list, name| wrong(list, name, &[1, 2, 1], &all);
    assert_eq!(of(COSINES, "sine-for-cosine"), [3f64.sin(), 1.5f64.sin()]);
    assert_eq!(of(COSINES, "next-position"), [4f64.cos(), 2f64.cos()]);
    assert_eq!(
        of(COSINES, "frequency-of-the-next-pair"),
        [1.5f64.cos(), 3f64.cos()],
        "after the last the first"
    );
    assert_eq!(of(SINES, "cosine-for-sine"), [3f64.cos(), 1.5f64.cos()]);
    assert_eq!(of(SINES, "next-position"), [4f64.sin(), 2f64.sin()]);
    assert_eq!(
        of(SINES, "frequency-of-the-next-pair"),
        [1.5f64.sin(), 3f64.sin()]
    );
}

/// One head of four: its right turn is `1 c0 - 2 s0, 2 c0 + 1 s0, 3 c1 - 4 s1, 4 c1 + 3 s1`.
#[test]
fn each_mistake_of_the_turn_is_the_one_its_name_says() {
    let (x, c, s) = ([1.0, 2.0, 3.0, 4.0], [10.0, 100.0], [1000.0, 10_000.0]);
    let (other_c, other_s) = ([1.0, 1.0], [0.0, 0.0]);
    let all = [
        Operands(vec![one(&x), one(&c), one(&s)]),
        Operands(vec![one(&x), one(&other_c), one(&other_s)]),
    ];
    let of = |name| wrong(PAIRS, name, &[1, 1, 4, 0], &all);
    assert_eq!(of("not-turned"), x);
    assert_eq!(
        of("turned-the-other-way"),
        [2010.0, -980.0, 40_300.0, -29_600.0]
    );
    assert_eq!(
        of("cosine-and-sine-exchanged"),
        [980.0, 2010.0, 29_600.0, 40_300.0]
    );
    assert_eq!(
        of("halves-paired"),
        [
            10.0 - 3000.0,
            200.0 - 40_000.0,
            30.0 + 1000.0,
            400.0 + 20_000.0
        ]
    );
    assert_eq!(of("next-rows-angles"), x, "the next row's angle is 0");
}
