//! Each mistake at the numbers of a case worked by hand, so that a name says what its function
//! does; and at more sizes the judge refuses each.
use super::super::recurrent::tests::{members, plain, shown, Case};
use super::*;
use crate::judge::stored::Elem;
use crate::mistakes::Operands;

/// One head, every size 2, a gain of 1: the second key place scores 1 and the first 0. As in the
/// tests of `oracle::mla`.
const BY_HAND: [u64; 9] = [1, 1, 2, 2, 2, 2, 1, 1, 0];

fn by_hand() -> Vec<Vec<Vec<f64>>> {
    let weight = [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].concat();
    vec![
        vec![vec![2.0, 0.0]],
        vec![vec![0.0; 2]],
        vec![weight],
        vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        vec![vec![0.0; 2]; 2],
    ]
}

/// What mistake `name` gives of the first item of `case`, whose right value is `right`.
fn wrong(name: &str, words: &[u64], case: &Case, right: &[f64]) -> Result<Vec<f64>, String> {
    let all: Vec<Operands<'_>> = case
        .iter()
        .map(|i| Operands(i.iter().map(|m| members(m)).collect()))
        .collect();
    let numbers: Vec<usize> = (0..all.len()).collect();
    let m = MISTAKES
        .iter()
        .chain(MORE)
        .find(|m| m.name == name)
        .expect("a mistake");
    (m.wrong)(
        words,
        &Items::new(&all, &numbers, 0, right).expect("an item"),
    )
}

fn close(got: &[f64], want: &[f64]) {
    assert!(
        got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-4),
        "{got:?} vs {want:?}"
    );
}

/// The numbers are those that the tests of `oracle::mla` give the same faults.
#[test]
fn each_name_is_the_fault_worked_by_hand() {
    let of = |name: &str, words: &[u64]| {
        wrong(name, words, &vec![by_hand()], &[]).expect("a wrong value")
    };
    close(
        &of("scaled-by-the-part-without-position", &BY_HAND),
        &[0.1956, 0.8044],
    );
    close(&of("latents-turned", &BY_HAND), &[-0.1636, 0.3414]);
    close(&of("key-weight-by-columns", &BY_HAND), &[0.5, 0.5]);
    // With a gain of 2 the right shares are those of scores 0 and 4; without it they are those of a
    // gain of 1.
    let gain = [1, 1, 2, 2, 2, 2, 2, 1, 0];
    close(&of("gain-left-out", &gain), &[0.2689, 0.7311]);
}

/// The next row's newest place is seen beside the own ones, and none of its others.
#[test]
fn the_next_rows_key_is_its_newest() {
    let mut next = by_hand();
    next[3] = vec![vec![9.0, 9.0], vec![0.0, 3.0]];
    let got =
        wrong("next-rows-key-seen", &BY_HAND, &vec![by_hand(), next], &[]).expect("a wrong value");
    // Scores 0, 1 and 3 of the values (1, 0), (0, 1) and (0, 3).
    let (e, sum) = (1f64.exp(), 1.0 + 1f64.exp() + 3f64.exp());
    close(&got, &[1.0 / sum, (e + 3.0 * 3f64.exp()) / sum]);
    assert!(wrong("next-rows-key-seen", &BY_HAND, &vec![by_hand()], &[])
        .expect_err("one row")
        .contains("no other row"));
}

/// Without the newest place the first one has all the weight, and its value is the result; one
/// place alone cannot show it.
#[test]
fn the_newest_place_is_left_out() {
    let got = wrong("own-position-left-out", &BY_HAND, &vec![by_hand()], &[]);
    assert_eq!(got.expect("a wrong value"), [1.0, 0.0]);
    let mut one = by_hand();
    one[3].truncate(1);
    one[4].truncate(1);
    assert!(wrong("own-position-left-out", &BY_HAND, &vec![one], &[])
        .expect_err("one place")
        .contains("one key place"));
}

/// The first two heads' results change places, the third keeps its own; one place cannot show a
/// turn.
#[test]
fn two_heads_change_places() {
    let words = [1, 3, 2, 2, 2, 2, 1, 1, 0];
    let got = wrong(
        "two-heads-exchanged",
        &words,
        &vec![by_hand()],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    assert_eq!(got.expect("a wrong value"), [3.0, 4.0, 1.0, 2.0, 5.0, 6.0]);
    let mut one = by_hand();
    one[3].truncate(1);
    one[4].truncate(1);
    assert!(wrong("latents-turned", &BY_HAND, &vec![one], &[])
        .expect_err("one place")
        .contains("one key place"));
}

/// One request of `places` cached places.
fn request(w: &[u64], r: usize, places: usize) -> Vec<Vec<Vec<f64>>> {
    let [heads, nope, rope, latent, value] = [1, 2, 3, 4, 5].map(|i| w[i] as usize);
    let small = |n, seed| {
        plain(n, seed)
            .into_iter()
            .map(|x| x / 4.0)
            .collect::<Vec<f64>>()
    };
    vec![
        vec![plain(heads * nope, r)],
        vec![plain(heads * rope, 7 + r)],
        vec![small(heads * (nope + value) * latent, 40)],
        (0..places)
            .map(|p| plain(latent, 11 + 5 * r + 3 * p))
            .collect(),
        (0..places)
            .map(|p| plain(rope, 23 + 5 * r + 3 * p))
            .collect(),
    ]
}

/// One request and two, one head and two, over few places and over more: the judge refuses every
/// mistake that the operator lists.
#[test]
fn each_listed_mistake_of_a_latent_attention_is_refused() {
    for heads in [1, 2] {
        for requests in [1, 2] {
            let words = [1, heads, 4, 2, 6, 4, 3, 2, 0];
            let case: Case = (0..requests)
                .map(|r| request(&words, r, 5 + 4 * r))
                .collect();
            let names = shown("coral/mla-attend-latent", &words, Elem::Bf16, &case);
            let more = 2 * usize::from(heads > 1) + usize::from(requests > 1);
            assert_eq!(names.len(), 5 + more, "{words:?}: {names:?}");
        }
    }
}
