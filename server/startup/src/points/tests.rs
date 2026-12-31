//! The count of a fact's points, on facts of the kernels' forms.
use super::{asked, points};
use coral_plan_schema::data::{AffineWire, AssertWire, LinearWire, VarWire, WordKindWire, WordWire};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use std::collections::BTreeSet;

fn linear(constant: i64, terms: &[(i64, VarWire)]) -> LinearWire {
    LinearWire {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

fn dim(c: i64, d: u64) -> (i64, VarWire) {
    (c, VarWire::Dim(d))
}

fn word(buffer: u64, at: i64, terms: &[(i64, VarWire)]) -> WordWire {
    WordWire {
        buffer: BufferIxWire(buffer),
        index: linear(at, terms),
        kind: WordKindWire::I32,
    }
}

fn affine(linear: LinearWire, words: &[(i64, WordWire)]) -> AffineWire {
    AffineWire {
        linear,
        words: words.to_vec(),
    }
}

/// Place `b` lies at or behind the word of run `r` and before the next run's.
fn between() -> [AffineWire; 2] {
    [
        affine(linear(0, &[dim(1, 1)]), &[(-1, word(1, 40, &[dim(1, 0)]))]),
        affine(linear(-1, &[dim(-1, 1)]), &[(1, word(1, 41, &[dim(1, 0)]))]),
    ]
}

#[test]
fn a_list_costs_its_places_and_not_each_place_for_each_run() {
    let box_of = |n: &[i64]| n.iter().map(|n| linear(*n, &[])).collect::<Vec<_>>();
    assert_eq!(points(&box_of(&[32, 288]), &between(), &[], true), 32 + 288);
    assert_eq!(
        points(&box_of(&[32, 288]), &between()[..1], &[], true),
        32 * 288,
        "nothing ends the run"
    );
    let [from, mut to] = between();
    to.words[0].1.index.constant = 42;
    assert_eq!(
        points(&box_of(&[32, 288]), &[from.clone(), to], &[], true),
        32 * 288,
        "not the next word"
    );
    let [_, mut to] = between();
    to.words[0].1.index.terms = vec![dim(1, 1)];
    assert_eq!(
        points(&box_of(&[32, 288]), &[from, to], &[], true),
        32 * 288,
        "a word that reads the place"
    );
    let mut low = between().to_vec();
    low.push(affine(linear(-1, &[]), &[(1, word(1, 90, &[dim(1, 1)]))]));
    assert_eq!(
        points(&box_of(&[32, 288]), &low, &[], true),
        32 * 288,
        "one more guard, whose word the place finds"
    );
    let mut stride = between().to_vec();
    stride[0].linear.stride_terms = vec![(1, 0)];
    assert_eq!(
        points(&box_of(&[32, 288]), &stride, &[], true),
        32 * 288,
        "a stride"
    );
    // The same runs once more for each of 5 layers, and one run for all: the places are walked
    // again each time.
    let turned = |of: u64| {
        between().map(|mut g| {
            g.linear
                .terms
                .iter_mut()
                .for_each(|(_, v)| *v = VarWire::Dim(2));
            g.words[0].1.index.terms = vec![dim(1, of)];
            g
        })
    };
    assert_eq!(
        points(&box_of(&[5, 32, 288]), &turned(1), &[], true),
        5 * 32 * 288
    );
    let mut fixed = between();
    fixed
        .iter_mut()
        .for_each(|g| g.words[0].1.index.terms.clear());
    assert_eq!(
        points(&box_of(&[32, 288]), &fixed, &[], true),
        32 * 288,
        "a word that is of no run"
    );
    assert_eq!(points(&box_of(&[288, 32, 288]), &[], &[], true), 2_654_208);
    assert_eq!(points(&[], &[], &[], true), 1);
    assert_eq!(
        points(&box_of(&[32, 288]), &between(), &[], false),
        32 * 288,
        "no other fact leaves anything out"
    );
    assert_eq!(
        points(&box_of(&[i64::MAX, i64::MAX]), &[], &[], true),
        u64::MAX
    );
}

#[test]
fn a_bound_takes_the_largest_parameter_and_coordinate() {
    let rows = (1, VarWire::Param(ParamIxWire(1)));
    let params = [(0, 9), (1, 2048)];
    assert_eq!(
        points(
            &[linear(1, std::slice::from_ref(&rows))],
            &[],
            &params,
            true
        ),
        2049
    );
    // A coordinate that is bounded by the one before it: the largest value of that one counts.
    assert_eq!(
        points(
            &[linear(0, &[rows]), linear(1, &[dim(1, 0)])],
            &[],
            &params,
            true
        ),
        2048 * 2048
    );
    assert_eq!(
        points(
            &[linear(5, &[(-1, VarWire::Param(ParamIxWire(0)))])],
            &[],
            &params,
            true
        ),
        5
    );
    assert_eq!(points(&[linear(-5, &[])], &[], &params, true), 0);
}

#[test]
fn only_what_a_batch_evaluates_is_counted() {
    let of = BTreeSet::from([1, 2]);
    let all = |words: &[(i64, WordWire)]| AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(7, &[])],
        guards: vec![],
        conclusion: affine(linear(0, &[]), words),
    };
    let at = |buffer| word(buffer, 0, &[dim(1, 0)]);
    assert_eq!(asked(&all(&[(1, at(1))]), &of, &[]), Some(7));
    assert_eq!(
        asked(&all(&[(1, at(1)), (-1, at(2))]), &of, &[]),
        None,
        "the copy's two buffers have the same words"
    );
    assert_eq!(asked(&all(&[(1, at(1)), (-1, at(1))]), &of, &[]), Some(7));
    let pair = [(1, at(1)), (-1, at(2))];
    let changed = |change: fn(&mut AffineWire)| {
        let mut a = all(&pair);
        let AssertWire::AllHold { conclusion, .. } = &mut a else {
            panic!("an `AllHold`")
        };
        change(conclusion);
        asked(&a, &of, &[])
    };
    assert_eq!(changed(|_| ()), None);
    assert_eq!(
        changed(|c| c.linear.constant = -1),
        Some(7),
        "one is more than the other"
    );
    assert_eq!(changed(|c| c.linear.terms = vec![dim(1, 0)]), Some(7));
    assert_eq!(
        changed(|c| c.words[1].1.index.constant = 1),
        Some(7),
        "the word behind"
    );
    assert_eq!(changed(|c| c.words[0].1.kind = WordKindWire::I64), Some(7));
    assert_eq!(
        changed(|c| c.words.swap(0, 1)),
        Some(7),
        "startup does not know this form"
    );
    // The same family as a `Distinct`: every point of it is walked.
    let (bounds, guards) = (vec![linear(32, &[]), linear(288, &[])], between().to_vec());
    let term = affine(linear(0, &[]), &[(1, at(1))]);
    let kept = AssertWire::AllHold {
        rank: 2,
        bounds: bounds.clone(),
        guards: guards.clone(),
        conclusion: term.clone(),
    };
    assert_eq!(asked(&kept, &of, &[]), Some(32 + 288));
    assert_eq!(
        asked(
            &AssertWire::Distinct {
                rank: 2,
                bounds,
                guards,
                value: term
            },
            &of,
            &[]
        ),
        Some(32 * 288)
    );
    assert_eq!(
        asked(&all(&[(1, at(3))]), &of, &[]),
        None,
        "a word that the copy does not bring"
    );
}
