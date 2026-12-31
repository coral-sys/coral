//! What the rows of an entry and of its lookups show, by the judge and the one table of tolerances.
use super::*;
use crate::inputs::shown::{all_shown, plain_table, Made};
use crate::judge::ops::relation;
use crate::judge::stored::Elem;
use crate::mistakes::{Items, Mistake, Operands};
use crate::oracle::family::operator;
use crate::oracle::{judge_node_by, node, one_tensor, Members, Op, Term};
use crate::policy::mistakes::required;
use std::collections::BTreeSet;

/// A unit of one entry whose items have so many steps.
struct Steps(Vec<usize>);

impl Unit for Steps {
    fn weight(&self, _: usize, _: usize, _: usize) -> Option<Vec<f64>> {
        None
    }

    fn largest(&self, _: usize) -> Option<u64> {
        None
    }

    fn items(&self) -> usize {
        self.0.len()
    }

    fn members(&self, _: usize, item: usize) -> usize {
        self.0[item]
    }

    fn request(&self, item: usize) -> usize {
        item
    }
}

/// The numbers of a port as a kernel reads them, of 32 bits.
fn stored(x: &PortNumbers) -> Vec<f64> {
    let PortNumbers::Of(x) = x else {
        panic!("{x:?} is no row of numbers")
    };
    x.iter().map(|x| f64::from(*x as f32)).collect()
}

/// `x` as steps of `row` numbers.
fn steps(x: &[f64], row: usize) -> Members<'_> {
    Members(
        x.chunks(row)
            .map(|values| Term {
                values,
                bounds: &[],
            })
            .collect(),
    )
}

/// **Each mistake of an entry is refused in each row that names it, once and a half nearer to the
/// right result than it is, and every one that a contract asks for in one row at least**; the right
/// result, rounded as a kernel stores it, in none. Asked at V4's entries, of blocks of 4 with the
/// one before and of 128 alone, over a full window and over a short one.
#[test]
fn each_mistake_of_an_entry_is_refused() {
    for (words, counts) in [
        ([4u64, 1, 128, 0], vec![8, 4, 1]),
        ([4, 1, 512, 0], vec![8]),
        ([128, 0, 512, 0], vec![128, 5]),
    ] {
        let id = "coral/block-entry";
        let (op, _) = Op::from_attributes(id, &words).expect("the words");
        let rel = relation(&op, Elem::Bf16).expect("a rule");
        let row = ((1 + words[1]) * words[2]) as usize;
        let sets = block_mean(&words, &Steps(counts)).expect("rows");
        let [set] = &sets[..] else { panic!("one set") };
        let held: Vec<(Vec<f64>, Vec<f64>)> = set
            .cases
            .iter()
            .map(|case| (stored(&case.items[0][0]), stored(&case.items[0][1])))
            .collect();
        let all: Vec<Operands<'_>> = held
            .iter()
            .map(|(values, gates)| Operands(vec![steps(values, row), steps(gates, row)]))
            .collect();
        let numbers: Vec<usize> = (0..all.len()).collect();
        let list = operator(id).expect("a row");
        let mistakes: Vec<&Mistake> = list.mistakes.iter().chain(list.more).collect();
        let mut seen = BTreeSet::new();
        for (i, case) in set.cases.iter().enumerate() {
            let right = node(&op, &all[i].0).expect("a value");
            let refused = |got: &[f64]| {
                let bytes: Vec<u8> = got.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect();
                judge_node_by(rel, &op, Elem::Bf16, &bytes, &right, &[], None).refusal
            };
            assert_eq!(refused(&right.values), None, "{words:?} {}", case.name);
            let items = Items::new(&all, &numbers, i, &right.values).expect("an item");
            for of in &mistakes {
                let Ok(wrong) = of.gives(&words, &items) else {
                    assert!(
                        !case.shows.contains(&of.name) || i + 4 >= all.len(),
                        "{}",
                        of.name
                    );
                    continue;
                };
                let nearer: Vec<f64> = wrong
                    .iter()
                    .zip(&right.values)
                    .map(|(w, r)| r + (w - r) / 1.5)
                    .collect();
                if refused(&nearer).is_some() {
                    seen.insert(of.name);
                } else {
                    // An entry of one step is that step, whatever its gate.
                    let short = case.name.ends_with("-of-1-steps");
                    assert!(
                        short || !case.shows.contains(&of.name),
                        "{words:?} {}: {}",
                        case.name,
                        of.name
                    );
                }
            }
        }
        for name in required(id, &words, 2).expect("a list") {
            assert!(seen.contains(name), "{words:?}: {name}");
        }
        assert_eq!(
            seen.contains("places-counted-from-the-first-step"),
            words[2] == 128,
            "{words:?}: only an entry of half a window shows it"
        );
    }
}

/// **Each mistake of the two lookups is refused in each row that names it**, at V4's sizes; the
/// positions are such that a row is read by the operator's words alone.
#[test]
fn each_mistake_of_the_lookups_is_refused() {
    let made = |id, words: &[u64], largest| Made {
        id,
        words: words.to_vec(),
        ports: vec![
            (Elem::I64, None),
            (Elem::F32, Some(plain_table((words[0] * words[1]) as usize))),
        ],
        out: Elem::F32,
        largest,
    };
    for words in [[4, 256], [128, 512]] {
        let shown = all_shown(&made("coral/lookup-in-block", &words, Some(524_287)), &[]);
        assert_eq!(shown.rows.len() as u64, words[0], "a row for each place");
    }
    // No position lies in a second block: what leaves the place as it is does not show.
    all_shown(
        &made("coral/lookup-in-block", &[8, 16], Some(7)),
        &["place-not-counted-in-its-block"],
    );
    for (words, largest, rows) in [([8192, 64, 3], Some(8191), 4), ([4096, 64, 127], None, 3)] {
        let shown = all_shown(&made("coral/lookup-back", &words, largest), &[]);
        // The first row, the last one, one half way, and the thousandth block's where there are as
        // many.
        assert_eq!(shown.rows.len(), rows, "{words:?}");
    }
    assert!(back(
        &[64, 8, 63],
        &made("coral/lookup-back", &[64, 8, 63], Some(9))
    )
    .is_err());
}

/// The rows of a table are read as they stand.
#[test]
fn a_position_names_the_row_that_its_name_says() {
    let table = plain_table(64 * 2);
    let (op, _) = Op::from_attributes("coral/lookup-back", &[64, 2, 3]).expect("words");
    let got = node(&op, &[one_tensor(&[10.0]), one_tensor(&table)]).expect("a row");
    assert_eq!(got.values, table[14..16]);
}
