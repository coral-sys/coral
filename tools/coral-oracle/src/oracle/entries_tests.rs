use super::*;
use crate::oracle::{one_tensor, OpArg, OpNode, Term};
use crate::unit::{judge, UnitInputs, UnitItem, UnitOutput};
use coral_operator_values::math::{block_entry, lookup_back, lookup_in_block};

fn op(id: &str, w: &[u64]) -> BlockEntryOp {
    BlockEntryOp::of_words(id, w)
        .expect("the family's")
        .expect("words")
        .0
}

fn members(rows: &[Vec<f64>]) -> Members<'_> {
    Members(
        rows.iter()
            .map(|values| Term {
                values,
                bounds: &[],
            })
            .collect(),
    )
}

/// `n` rows of `len` numbers, `by` times as large as ordinary ones.
fn made(seed: usize, n: usize, len: usize, by: f64) -> Vec<Vec<f64>> {
    let row = |r: usize| crate::inputs::plain(r, seed, len);
    (0..n)
        .map(|r| row(r).iter().map(|x| by * x).collect())
        .collect()
}

/// **An entry is worked out as `coral-operator-values` has it**, by which the walk of the model's
/// graph is held: with a block before and without, over a full window, over fewer steps and over
/// one; and steps before the window are not read.
#[test]
fn an_entry_is_the_models() {
    for (block, before, width) in [(4usize, 1usize, 8usize), (4, 0, 8), (128, 0, 16), (1, 1, 3)] {
        let of = op(
            "coral/block-entry",
            &[block as u64, before as u64, width as u64, 0],
        );
        let window = (1 + before) * block;
        for n in [1, window.div_ceil(2), window, window + 3] {
            let row = (1 + before) * width;
            let (values, gates) = (made(1, n, row, 1.0), made(2, n, row, 20.0));
            let got = of
                .value(&[members(&values), members(&gates)])
                .expect("a value");
            let values: Vec<&[f64]> = values.iter().map(Vec::as_slice).collect();
            let gates: Vec<&[f64]> = gates.iter().map(Vec::as_slice).collect();
            let want = block_entry(&values, &gates, block, before, width);
            assert_eq!((got.values.len(), of.row_len()), (width, width));
            for (i, (got, want)) in got.values.iter().zip(&want).enumerate() {
                assert!(
                    (got - want).abs() <= 1e-12,
                    "{block} {before} {width}, {n} steps, {i}: {got}, {want}"
                );
            }
            assert!(got.bounds.iter().all(|b| *b < 1e-11));
        }
    }
    let of = op("coral/block-entry", &[4, 1, 8, 0]);
    let (short, whole) = (made(1, 4, 8, 1.0), made(1, 4, 16, 1.0));
    assert!(of.value(&[members(&short), members(&whole)]).is_err());
    assert!(of.value(&[members(&whole[1..]), members(&whole)]).is_err());
    assert!(of.value(&[members(&[]), members(&[])]).is_err());
}

/// **What is put in front of an entry gives the result that is wanted.**
#[test]
fn what_stands_in_front_of_an_entry_gives_it() {
    for before in [0, 1] {
        let of = op("coral/block-entry", &[4, before, 8, 0]);
        let want: Vec<f64> = crate::inputs::plain(3, 3, 8);
        let front = of
            .in_front(&want.iter().map(|x| Some(*x)).collect::<Vec<_>>())
            .expect("known");
        let row = (1 + before as usize) * 8;
        let rows = |i: usize| -> Vec<Vec<f64>> {
            assert_eq!(front[i].0, i);
            // Numbers that may be any are far off.
            let all: Vec<f64> = front[i].1.iter().map(|x| x.unwrap_or(77.0)).collect();
            all.chunks(row).map(<[f64]>::to_vec).collect()
        };
        let got = of
            .value(&[members(&rows(0)), members(&rows(1))])
            .expect("a value");
        assert!(got
            .values
            .iter()
            .zip(&want)
            .all(|(a, b)| (a - b).abs() < 1e-14));
    }
}

/// **Both lookups are the model's** at each position, and their rows are copies bit for bit.
#[test]
fn both_lookups_are_the_models() {
    let table = crate::inputs::plain(1, 1, 16 * 4);
    let (within, back) = (
        op("coral/lookup-in-block", &[16, 4]),
        op("coral/lookup-back", &[16, 4, 3]),
    );
    for p in 0..40 {
        let at = [p as f64];
        let args = [one_tensor(&at), one_tensor(&table)];
        let want = lookup_in_block(p as f64, &table, 16, 4);
        assert_eq!(within.value(&args).expect("a row").values, want, "{p}");
        let want = lookup_back(p as f64, &table, 4, 3);
        assert_eq!(back.value(&args).expect("a row").values, want, "{p}");
    }
    for of in [within, back] {
        assert!(of.names_a_row(0) && !of.names_a_row(1));
        for at in [-1.0, 0.5, f64::NAN] {
            let at = [at];
            assert!(of.value(&[one_tensor(&at), one_tensor(&table)]).is_err());
        }
    }
}

/// The unit of the index's entry: the mean, its norm, and the codes and scale of all its numbers.
fn unit() -> Vec<OpNode> {
    let of = |id: &str, w: &[u64], args| {
        let (op, format) = crate::oracle::Op::from_attributes(id, w).expect("words");
        OpNode { op, format, args }
    };
    vec![
        of(
            "coral/block-entry",
            &[4, 1, 128, 0],
            vec![OpArg::Input(0), OpArg::Input(1)],
        ),
        of(
            "coral/rms-norm",
            &[1, 128, 1, 1_000_000, 0],
            vec![OpArg::Body(0), OpArg::Input(2)],
        ),
        of("coral/mx-codes", &[128, 128, 8, 22], vec![OpArg::Body(1)]),
        of("coral/mx-scales", &[128, 128, 8, 22], vec![OpArg::Body(1)]),
    ]
}

/// **Codes of a row that no output holds are judged by what a right kernel may have there.** Taken:
/// those of the exact row, of the row rounded to 16 bits at each step, and of one with a number
/// moved within its room beside the middle of two codes. Refused: a code further than that, another
/// sign, and a scale twice as large.
#[test]
fn codes_of_a_hidden_row_have_the_rooms_of_its_steps() {
    let nodes = unit();
    let (values, gates) = (made(1, 8, 256, 1.0), made(2, 8, 256, 2.0));
    let weight = vec![1.0; 128];
    let inputs = UnitInputs(vec![members(&values), members(&gates), one_tensor(&weight)]);
    let round = |x: Vec<f64>| -> Vec<f64> { x.into_iter().map(|x| Elem::Bf16.round(x)).collect() };
    let value = |j: usize, args: &[Members<'_>]| {
        crate::oracle::node(&nodes[j].op, args)
            .expect("a value")
            .values
    };
    let entry = value(0, &inputs.0[..2]);
    let exact = value(1, &[one_tensor(&entry), one_tensor(&weight)]);
    let entry = round(entry);
    let rounded = round(value(1, &[one_tensor(&entry), one_tensor(&weight)]));
    let outputs = [(2, Elem::E4m3), (3, Elem::F32)].map(|(j, elem)| UnitOutput {
        of: OpArg::Body(j),
        elem,
    });
    let right = |codes: &[f64], scales: &[f64]| {
        let bytes =
            |elem: Elem, x: &[f64]| -> Vec<u8> { x.iter().flat_map(|x| elem.encode(*x)).collect() };
        let (codes, scales) = (bytes(Elem::E4m3, codes), bytes(Elem::F32, scales));
        let item = UnitItem {
            number: 0,
            inputs: inputs.clone(),
            stored: vec![&codes, &scales],
        };
        let all = judge(&nodes, &outputs, &[item]).expect("judged");
        [all[0].right(), all[1].right()]
    };
    let kept = |x: &[f64]| (value(2, &[one_tensor(x)]), value(3, &[one_tensor(x)]));
    let (codes, scales) = kept(&exact);
    assert_eq!(right(&codes, &scales), [true, true]);
    let (other, same) = kept(&rounded);
    assert_eq!(right(&other, &same), [true, true]);
    assert_ne!(codes, other, "no number lies beside a middle");
    let top = (0..128).fold(0, |a, b| {
        if codes[b].abs() > codes[a].abs() {
            b
        } else {
            a
        }
    });
    for wrong in [codes[top] * 0.75, -codes[top], 0.0] {
        let mut codes = codes.clone();
        codes[top] = wrong;
        assert_eq!(right(&codes, &scales), [false, true], "{wrong}");
    }
    assert_eq!(right(&codes, &[2.0 * scales[0]]), [true, false]);
    assert_eq!(right(&codes, &[0.5 * scales[0]]), [true, false]);
}
