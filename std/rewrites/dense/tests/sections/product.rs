//! The product that makes the row `[q | k | v]`: one weight, of which each part takes a run of rows
//! in every section of the result.
use super::*;

/// The numbers in a row of the product's input: Qwen3.6's hidden size.
const HIDDEN: u64 = 2048;
/// The row's three sections followed by the 4,096 numbers of the gate, for a product that makes
/// both.
const WITH_GATE: [u64; 4] = [2048, 2048, 4096, 4096];
/// The word for the number format bf16.
const BF16: u64 = 0;
/// Rows of a weight that share one scale in an 8-bit checkpoint.
const BLOCK: u64 = 128;

/// The split of the product of `places` rows of `inner` numbers with a weight, whose result has the
/// sections `sections`.
fn product(
    parts: &[(u64, u64)],
    extent: u64,
    places: u64,
    inner: u64,
    sections: &[u64],
) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let out: u64 = sections.iter().sum();
    let op = t.op("coral/matmul", &[places, out, inner, BF16]);
    let ops = parts
        .iter()
        .map(|(lo, hi)| {
            t.op(
                "coral/matmul",
                &[places, (hi - lo) * out / extent, inner, BF16],
            )
        })
        .collect();
    let rows: Vec<u64> = sections.iter().map(|n| n * inner).collect();
    let weight = t.slices(parts, extent, 1, &rows);
    let part_use = PartUseData {
        op,
        axis: AxisData::Output,
        extent,
        parts: parts
            .iter()
            .map(|&p| IntervalsData { ranges: vec![p] })
            .collect(),
        ops,
        combine: t.join(parts, extent, places, sections),
        in_axes: vec![None, Some(AxisData::Output)],
        in_slices: vec![None, Some(weight)],
        out_slices: Some(t.slices(parts, extent, places, sections)),
    };
    (t, part_use)
}

/// Changes the weight's slices by `change` and checks that each is still a valid slice by itself.
fn weight(t: &mut Table, u: &PartUseData, change: impl Fn(&mut Table, &OpListData)) {
    let list = OpListData {
        ops: u.in_slices[1].iter().flat_map(|l| l.ops.clone()).collect(),
    };
    assert_eq!(list.ops.len(), u.parts.len(), "the weight is read sliced");
    change(t, &list);
    for o in &list.ops {
        assert!(SectionSlice::check(&t.0[*o as usize].attributes).is_some());
    }
}

/// The split of the real product over two GPUs, changed by `change`, is refused for `why`.
fn refused(why: SectionRefusal, change: impl Fn(&mut Table, &mut PartUseData)) {
    let (mut t, mut u) = product(&HALVES, 2, 1, HIDDEN, &SECTIONS);
    change(&mut t, &mut u);
    assert_eq!(check(&t, &u), Err(why));
}

/// **The real case**: the product of a Qwen3.6 layer over two GPUs, alone and with the gate's 4,096
/// numbers after the row, counted in halves and in the 16 key heads. The same law covers three
/// sections and four, in any order, and an uneven split over three.
#[test]
fn takes_the_halves_of_the_weights_sections() {
    for sections in [&SECTIONS[..], &WITH_GATE, &[4096, 2048, 2048]] {
        for (parts, extent) in [
            (&HALVES[..], 2),
            (&[(0, 8), (8, 16)][..], 16),
            (&[(0, 4), (4, 12), (12, 16)][..], 16),
        ] {
            for places in [1, 7] {
                let (t, u) = product(parts, extent, places, HIDDEN, sections);
                assert_eq!(
                    check(&t, &u),
                    Ok(()),
                    "{sections:?}, extent {extent}, {places} places"
                );
            }
        }
    }
}

/// **A weight cut at other heads than the row.** The first GPU's weight has 9 key heads of q and 7
/// of k, where its row has 8 of each. The number of rows is the same, so no length shows the fault.
#[test]
fn refuses_a_weight_cut_at_other_heads() {
    refused(SectionRefusal::InputSlices, |t, u| {
        weight(t, u, |t, list| {
            let head = 128 * HIDDEN;
            let (first, second) = (list.ops[0] as usize, list.ops[1] as usize);
            t.0[first].attributes[4] = 9 * head;
            t.0[first].attributes[7] = 7 * head;
            (t.0[second].attributes[3], t.0[second].attributes[4]) = (9 * head, 7 * head);
            (t.0[second].attributes[6], t.0[second].attributes[7]) = (7 * head, 9 * head);
        });
    });
}

/// **The weight's runs in another order**: v's rows first, or the second GPU's runs on the first.
#[test]
fn refuses_the_weights_runs_in_another_order() {
    refused(SectionRefusal::InputSlices, |t, u| {
        let rows = [4096, 2048, 2048].map(|n| n * HIDDEN);
        u.in_slices[1] = Some(t.slices(&HALVES, 2, 1, &rows));
    });
    refused(SectionRefusal::InputSlices, |_, u| {
        u.in_slices[1].as_mut().expect("read sliced").ops.reverse();
    });
}

/// **The plain half**: the first GPU's weight has all rows of q and k and the second's all rows of
/// v, while the result is joined by sections.
#[test]
fn refuses_the_plain_half_of_the_weight() {
    refused(SectionRefusal::InputSlices, |t, u| weight(t, u, plain));
    refused(SectionRefusal::OutputSlices, |t, u| {
        let list = OpListData {
            ops: u.out_slices.as_ref().expect("sliced").ops.clone(),
        };
        plain(t, &list);
    });
}

#[test]
fn refuses_each_other_mistake() {
    refused(SectionRefusal::UnknownSplit, |_, u| {
        u.axis = AxisData::Reduction
    });
    refused(SectionRefusal::UnknownSplit, |t, u| {
        t.0[u.op as usize].attributes[2] = 0
    });
    // A part in another number format, of another input width, and one with the whole row.
    refused(SectionRefusal::PartOp, |t, u| {
        t.0[u.ops[1] as usize].attributes[3] = 1
    });
    refused(SectionRefusal::PartOp, |t, u| {
        t.0[u.ops[1] as usize].attributes[2] = HIDDEN / 2
    });
    refused(SectionRefusal::PartOp, |_, u| u.ops[1] = u.op);
    refused(SectionRefusal::PartOp, |_, u| u.ops.truncate(1));
    // The weight read whole, and the input read sliced.
    refused(SectionRefusal::InputShape, |_, u| u.in_slices[1] = None);
    refused(SectionRefusal::InputShape, |t, u| {
        u.in_slices[0] = Some(t.slices(&HALVES, 2, 1, &[HIDDEN]))
    });
    refused(SectionRefusal::OutputSlices, |_, u| u.out_slices = None);
    // One part after the other, as `concat` puts them, and a row of q and k alone.
    refused(SectionRefusal::Join, |t, u| {
        u.combine = t.op("coral/concat", &[1, CHANNELS / 2, CHANNELS / 2])
    });
    refused(SectionRefusal::Sections, |t, u| {
        u.combine = t.join(&HALVES, 2, 1, &SECTIONS[..2])
    });
}

/// **The weight's slices are whole blocks of an 8-bit checkpoint on two GPUs**, but not if the cut
/// is at half a key head. This law knows nothing of scales and accepts both, so refusing the second
/// is up to the law of a quantized operator.
#[test]
fn a_cut_inside_a_block_of_scales_is_not_this_laws() {
    let whole_blocks = |t: &Table, u: &PartUseData| {
        let list = u.in_slices[1].as_ref().expect("read sliced");
        list.ops.iter().all(|o| {
            t.0[*o as usize].attributes[2..]
                .iter()
                .all(|n| n % (BLOCK * HIDDEN) == 0)
        })
    };
    for (parts, extent, blocks) in [
        ([(0, 1), (1, 2)], 2, true),
        ([(0, 8), (8, 16)], 16, true),
        ([(0, 15), (15, 32)], 32, false),
    ] {
        let (t, u) = product(&parts, extent, 1, HIDDEN, &WITH_GATE);
        assert_eq!(
            (check(&t, &u), whole_blocks(&t, &u)),
            (Ok(()), blocks),
            "extent {extent}"
        );
    }
}

/// What the words of `section-slice` take of each row of `t`.
fn sliced(words: &[u64], t: &[i64]) -> Vec<i64> {
    let row = |r: &[i64]| {
        let mut start = 0;
        let mut own = vec![];
        for z in words[2..].chunks(3) {
            own.extend(&r[(start + z[1]) as usize..(start + z[1] + z[2]) as usize]);
            start += z[0];
        }
        own
    };
    t.chunks(words[1] as usize).flat_map(row).collect()
}

/// What the words of `section-concat` make of the parts' runs.
fn joined(words: &[u64], parts: &[Vec<i64>]) -> Vec<i64> {
    let (rows, n) = (words[0] as usize, words[2] as usize);
    let mut at = vec![0; n];
    let mut whole = vec![];
    for _ in 0..rows {
        for z in words[3..].chunks(n + 1) {
            for k in 0..n {
                let count = z[k + 1] as usize;
                whole.extend(&parts[k][at[k]..at[k] + count]);
                at[k] += count;
            }
        }
    }
    whole
}

/// The product that the words of `matmul` describe.
fn multiplied(words: &[u64], v: &[i64], weight: &[i64]) -> Vec<i64> {
    let inner = words[2] as usize;
    assert_eq!(
        (v.len(), weight.len()),
        (words[0] as usize * inner, words[1] as usize * inner)
    );
    let dot = |a: &[i64], b: &[i64]| -> i64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    v.chunks(inner)
        .flat_map(|x| {
            weight
                .chunks(inner)
                .map(|w| dot(w, x))
                .collect::<Vec<i64>>()
        })
        .collect()
}

/// **With numbers**: in an accepted split, each part's product is that part's runs of the whole
/// result, and the parts joined are the whole result.
#[test]
fn the_parts_of_a_product_are_the_product() {
    let (places, inner, sections) = (3, 5, [4, 4, 8, 12]);
    let out: u64 = sections.iter().sum();
    let numbers = |n: u64, step: i64| {
        (0..n as i64)
            .map(|i| (i * i * step + 7 * i) % 101 - 50)
            .collect::<Vec<i64>>()
    };
    let (v, m) = (numbers(places * inner, 3), numbers(out * inner, 11));
    for (parts, extent) in [(&HALVES[..], 2), (&[(0, 1), (1, 4)][..], 4)] {
        let (t, u) = product(parts, extent, places, inner, &sections);
        assert_eq!(check(&t, &u), Ok(()));
        let words = |o: u64| &t.0[o as usize].attributes[..];
        let whole = multiplied(words(u.op), &v, &m);
        let (weights, outs) = (
            u.in_slices[1].as_ref().expect("read sliced"),
            u.out_slices.as_ref().expect("sliced"),
        );
        let own: Vec<Vec<i64>> = (0..parts.len())
            .map(|k| multiplied(words(u.ops[k]), &v, &sliced(words(weights.ops[k]), &m)))
            .collect();
        for (k, part) in own.iter().enumerate() {
            assert_eq!(
                *part,
                sliced(words(outs.ops[k]), &whole),
                "part {k} of extent {extent}"
            );
        }
        assert_eq!(joined(words(u.combine), &own), whole, "extent {extent}");
    }
}
