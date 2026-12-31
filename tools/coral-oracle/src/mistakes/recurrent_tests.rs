//! Every listed mistake is one that the operator's own judge refuses over small ordinary operands,
//! at one of two items; the right output passes by the same way.
use super::*;
use crate::judge::ops::entry;
use crate::judge::stored::Elem;
use crate::mistakes::{asked, Operands, LISTS};
use crate::oracle::{evaluate, judge_node_by, Op, OpArg, OpNode};

/// The operands of each item, each a list of members: one, or none for a state that a request does
/// not have.
pub(in crate::mistakes) type Case = Vec<Vec<Vec<Vec<f64>>>>;

/// The members of one operand, exact.
pub(in crate::mistakes) fn members(of: &[Vec<f64>]) -> Members<'_> {
    Members(
        of.iter()
            .map(|x| Term {
                values: x,
                bounds: &[],
            })
            .collect(),
    )
}

/// The names of the mistakes of `list` that the judge of `id` refuses at no item of `case`, stored
/// in `elem`: an item that cannot show one says so by an error.
fn unseen(list: &[Mistake], id: &str, words: &[u64], elem: Elem, case: &Case) -> Vec<&'static str> {
    let (op, _) = Op::from_attributes(id, words).expect("the words");
    let rule = entry(id)
        .expect("in the table")
        .rule
        .at(elem)
        .expect("a rule");
    let all: Vec<Operands<'_>> = case
        .iter()
        .map(|item| Operands(item.iter().map(|m| members(m)).collect()))
        .collect();
    let numbers: Vec<usize> = (0..all.len()).collect();
    let node = [OpNode::of(
        op.clone(),
        (0..case[0].len()).map(OpArg::Input).collect(),
    )];
    // The right values of each item, and what the judge says of numbers stored for it.
    let inputs: Vec<Vec<Vec<&[f64]>>> = case
        .iter()
        .map(|item| {
            item.iter()
                .map(|m| m.iter().map(Vec::as_slice).collect())
                .collect()
        })
        .collect();
    let refs: Vec<Vec<&[&[f64]]>> = inputs
        .iter()
        .map(|item| item.iter().map(Vec::as_slice).collect())
        .collect();
    let right: Vec<_> = refs
        .iter()
        .map(|r| evaluate(&node, r).expect("a value").remove(0))
        .collect();
    let taken = |i: usize, got: &[f64]| {
        let bytes: Vec<u8> = got.iter().flat_map(|x| elem.encode(*x)).collect();
        judge_node_by(rule, &op, elem, &bytes, &right[i], &refs[i], None).admissible
    };
    assert!(
        (0..case.len()).all(|i| taken(i, &right[i].values)),
        "{id}: the right output"
    );
    let hides = |m: &&Mistake| {
        (0..case.len()).all(|i| {
            let items = Items::new(&all, &numbers, i, &right[i].values).expect("an item");
            let Ok(wrong) = (m.wrong)(words, &items) else {
                return true;
            };
            assert_eq!(wrong.len(), right[i].values.len(), "{}", m.name);
            taken(i, &wrong)
        })
    };
    list.iter().filter(hides).map(|m| m.name).collect()
}

/// `n` numbers from -2 to 2 that a bf16 holds, no two rows alike.
pub(in crate::mistakes) fn plain(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 37 + seed * 101 + 5) % 61) as f64 / 16.0 - 1.875)
        .collect()
}

/// The names that operator `id` lists for `words` and that some row of `case` shows; every one it
/// lists must have a function.
pub(in crate::mistakes) fn shown(
    id: &str,
    words: &[u64],
    elem: Elem,
    case: &Case,
) -> Vec<&'static str> {
    let named = asked(LISTS, id, words, case.len() as u64).unwrap_or_else(|why| panic!("{why}"));
    let list: Vec<Mistake> = named
        .iter()
        .map(|(name, m)| *m.unwrap_or_else(|| panic!("{id}: {name} has no function")))
        .collect();
    let hidden = unseen(&list, id, words, elem, case);
    assert_eq!(hidden, [""; 0], "{id} {words:?}, {} rows", case.len());
    list.iter().map(|m| m.name).collect()
}

fn conv_item(w: &[u64], r: usize) -> Vec<Vec<Vec<f64>>> {
    let (dim, taps) = conv(w);
    vec![
        vec![plain(dim * taps, r)],
        vec![plain(dim, 7 + r)],
        vec![plain(dim * (taps + 1), 20)],
    ]
}

/// At every size, of one channel and one tap too, each mistake that the operator lists is one.
#[test]
fn each_listed_mistake_of_the_convolution_is_refused() {
    for words in [[8, 3, 0], [8, 1, 0], [1, 3, 0], [1, 1, 0]] {
        for rows in [1, 2] {
            let case: Case = (0..rows).map(|r| conv_item(&words, r)).collect();
            let names = shown("coral/conv-step", &words, Elem::Bf16, &case);
            assert_eq!(
                names.len(),
                4 + usize::from(words[0] > 1) + usize::from(rows > 1),
                "{words:?}: {names:?}"
            );
            let case: Case = case.iter().map(|item| item[..2].to_vec()).collect();
            let names = shown("coral/conv-shift", &words[..2], Elem::Bf16, &case);
            assert_eq!(
                names.len(),
                2 + usize::from(rows > 1 && words[1] > 1),
                "{words:?}: {names:?}"
            );
        }
    }
}

/// The state, the token's row, `beta`, `alpha`, `a_log` and `dt_bias`. The first query and key are
/// short, so that the epsilon shows.
fn step_item(w: &[u64], r: usize) -> Vec<Vec<Vec<f64>>> {
    let h = sizes(w).0;
    let mut row = plain(2 * h.heads * h.k + h.v_heads * h.v, 3 + r);
    for head in [0, h.heads] {
        row[head * h.k..][..h.k]
            .iter_mut()
            .for_each(|x| *x /= 4096.0);
    }
    let heads = |seed| vec![plain(h.v_heads, seed)];
    vec![
        vec![plain(h.v_heads * h.matrix(), r)],
        vec![row],
        heads(11 + r),
        heads(31 + r),
        heads(17),
        heads(23),
    ]
}

/// The same of the step and its read: key heads, value heads, the width of a key and of a value;
/// epsilon `1e-6`.
#[test]
fn each_listed_mistake_of_the_step_and_of_its_read_is_refused() {
    for (sizes, read) in [
        (
            [2, 4, 8, 8],
            &[
                "no-epsilon",
                "no-scale",
                "state-by-key",
                "heads-in-turn",
                "next-rows-state",
            ][..],
        ),
        (
            [1, 4, 8, 8],
            &["no-epsilon", "no-scale", "state-by-key", "next-rows-state"],
        ),
        ([2, 2, 8, 1], &["no-epsilon", "no-scale", "next-rows-state"]),
        ([2, 2, 1, 8], &["no-epsilon", "next-rows-state"]),
        (
            [2, 4, 1, 1],
            &["no-epsilon", "heads-in-turn", "next-rows-state"],
        ),
    ] {
        let words = [&sizes[..], &[1, 1_000_000, 0]].concat();
        for rows in [1, 2] {
            let case: Case = (0..rows).map(|r| step_item(&words, r)).collect();
            let names = shown("coral/gated-delta", &words[..6], Elem::F32, &case);
            assert_eq!(
                names.len(),
                5 + usize::from(rows > 1),
                "{sizes:?}: {names:?}"
            );
            let case: Case = case.iter().map(|item| item[..2].to_vec()).collect();
            let names = shown("coral/gated-delta-read", &words, Elem::Bf16, &case);
            assert_eq!(
                names,
                read[..read.len() - usize::from(rows == 1)],
                "{sizes:?}, {rows} rows"
            );
        }
    }
}

/// Of one head and one number the read has two mistakes left: nothing to scale, to turn or to take
/// in turn.
#[test]
fn the_smallest_read_lists_what_can_go_wrong_there() {
    let named = asked(
        LISTS,
        "coral/gated-delta-read",
        &[1, 1, 1, 1, 1, 1_000_000, 0],
        2,
    )
    .expect("a list");
    assert_eq!(
        named.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
        ["no-epsilon", "next-rows-state"]
    );
}

/// `unseen` sees a mistake that is none.
#[test]
fn a_right_output_is_no_mistake() {
    let none = [Mistake {
        name: "none",
        wrong: |_, i| Ok(i.right().to_vec()),
    }];
    let words = [8, 3, 0];
    let case: Case = (0..2).map(|r| conv_item(&words, r)).collect();
    assert_eq!(
        unseen(&none, "coral/conv-step", &words, Elem::Bf16, &case),
        ["none"]
    );
}

/// An item that starts from no state cannot show what is done to one, and says so.
#[test]
fn a_first_step_cannot_show_a_mistake_of_the_state() {
    let words = [8, 3, 0];
    let mut item = conv_item(&words, 0);
    item[0].clear();
    let operands = || Operands(item.iter().map(|m| members(m)).collect());
    let all = [operands(), operands()];
    let right = vec![0.0; 8];
    let items = Items::new(&all, &[0, 1], 0, &right).expect("an item");
    let none = |list: &[Mistake], words: &[u64]| -> Vec<&'static str> {
        let says =
            |m: &&Mistake| (m.wrong)(words, &items) == Err("the item starts from no state".into());
        list.iter().filter(says).map(|m| m.name).collect()
    };
    assert_eq!(
        none(CONV_STEP, &words),
        ["oldest-input-left-out", "next-rows-state"]
    );
    assert_eq!(
        none(CONV_SHIFT, &words[..2]),
        ["state-not-shifted", "next-rows-state"]
    );
}

/// **Only the epsilon shows at a gated delta step that starts a request**, where the short key of
/// the cases stands: the others are of the state.
#[test]
fn a_first_step_with_a_short_key_shows_the_epsilon() {
    let words = [2, 4, 8, 8, 1, 1_000_000];
    let mut item = step_item(&words, 0);
    item[0].clear();
    let hidden = unseen(
        GATED_DELTA,
        "coral/gated-delta",
        &words,
        Elem::F32,
        &vec![item],
    );
    let of_the_state: Vec<_> = GATED_DELTA
        .iter()
        .map(|m| m.name)
        .filter(|name| *name != "no-epsilon")
        .collect();
    assert_eq!((hidden.len(), hidden), (5, of_the_state));
}
