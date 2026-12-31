use super::super::attend::MISTAKES;
use super::*;
use crate::judge::ops::relation;
use crate::judge::stored::Elem;
use crate::oracle::{judge_node_by, node};
use crate::policy::mistakes::required;

/// 256 places, 4 heads of 8.
const WORDS: [u64; 8] = [256, 4, 4, 8, 0, 0, 0, 0];
const ROW: usize = 32;

/// Numbers of bf16 in `[-2, 2)`.
fn numbers(seed: u64, n: usize) -> Vec<f64> {
    crate::inputs::plain(seed as usize, 3, n)
        .into_iter()
        .map(|x| 2.0 * x)
        .collect()
}

/// A query that leans to its own key and to those of the page half way round.
fn leaning(k: &[f64]) -> Vec<f64> {
    let places = k.len() / ROW;
    let of = |i: usize| {
        let (p, e) = (i / ROW, i % ROW);
        Elem::Bf16.round(1.5 * k[p * ROW + e] + 1.5 * k[(p + places / 2 + 8) % places * ROW + e])
    };
    (0..k.len()).map(of).collect()
}

/// Every mistake that the policy asks of such an attention is refused, and the right result,
/// rounded as a kernel stores it, is not.
#[test]
fn each_mistake_of_a_step_of_many_places_is_refused() {
    let (op, _) = Op::from_attributes("coral/attention", &WORDS).expect("the words");
    let (k, v) = (numbers(1, 256 * ROW), numbers(2, 256 * ROW));
    let q = leaning(&k);
    let operands = Operands([&q, &k, &v].map(|x| Members(vec![term(x)])).into());
    let right = node(&op, &operands.0).expect("a value");
    let rel = relation(&op, Elem::Bf16).expect("a rule");
    let taken = |x: &[f64]| {
        let stored: Vec<u8> = x.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect();
        judge_node_by(rel, &op, Elem::Bf16, &stored, &right, &[], None).admissible
    };
    assert!(taken(&right.values));
    let all = [operands];
    let items = Items::new(&all, &[0], 0, &right.values).expect("an item");
    for name in required("coral/attention", &WORDS, 1).expect("the list") {
        let mistake = MISTAKES
            .iter()
            .find(|m| m.name == name)
            .expect("a function");
        assert!(
            !taken(&(mistake.wrong)(&WORDS, &items).expect(name)),
            "{name}"
        );
    }
}

/// The own key is that of the place asked, also of the first: left out, it is gone from its place
/// alone.
#[test]
fn a_places_own_key_is_its_own() {
    let k = numbers(4, 256 * ROW);
    let (q, v) = (
        leaning(&k),
        (0..256 * ROW)
            .map(|i| (i / ROW) as f64)
            .collect::<Vec<f64>>(),
    );
    let (op, _) = Op::from_attributes("coral/attention", &WORDS).expect("the words");
    let all = [Operands(
        [&q, &k, &v].map(|x| Members(vec![term(x)])).into(),
    )];
    let right = node(&op, &all[0].0).expect("a value").values;
    let items = Items::new(&all, &[0], 0, &right).expect("an item");
    let out = each_place(&WORDS, &items, |w, i| {
        assert_eq!(w[0], 1);
        let own = i.own()[2].0.last().expect("a key").values[0];
        Ok(vec![own; i.right().len()])
    });
    let out = out.expect("a value");
    for r in (0..256).step_by(4).chain([255]) {
        assert!(
            out[r * ROW..][..ROW].iter().all(|x| *x == r as f64),
            "place {r}"
        );
    }
    assert_eq!(
        out[ROW..2 * ROW],
        right[ROW..2 * ROW],
        "a place that is not asked stays right"
    );
    let causal = [256, 4, 4, 8, 1, 0, 0, 0];
    assert!(each_place(&causal, &items, |_, i| Ok(i.right().to_vec())).is_err());
}
