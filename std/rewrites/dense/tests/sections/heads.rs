//! The split by heads of the gated delta rule's step and read, at Qwen3.6's sizes: 16 key heads and
//! 32 value heads, of 128 entries each. So the token's row has 2,048 + 2,048 + 4,096 numbers, and
//! the recurrent state has 32 x 128 x 128.
use super::*;

/// Key heads, value heads, entries of a key head and of a value head, and epsilon as a fraction.
const DELTA: [u64; 6] = [16, 32, 128, 128, 1, 1_000_000];
const MATRIX: u64 = 128 * 128;
/// One GPU has the first 8 key heads, the other has the last 8.
const HEADS: [(u64, u64); 2] = [(0, 8), (8, 16)];
const THREE: [(u64, u64); 3] = [(0, 3), (3, 12), (12, 16)];

impl Table {
    /// The slices that give each part its run of one row of `width` numbers.
    fn runs(&mut self, parts: &[(u64, u64)], extent: u64, width: u64) -> OpListData {
        OpListData {
            ops: parts
                .iter()
                .map(|(lo, hi)| {
                    self.op(
                        "coral/slice",
                        &[1, width, lo * width / extent, (hi - lo) * width / extent],
                    )
                })
                .collect(),
        }
    }

    /// The partition of the step (`read` false) or of the read over `extent` units of heads, where
    /// the slices `token` cut the token's row.
    fn heads(
        &mut self,
        read: bool,
        parts: &[(u64, u64)],
        extent: u64,
        token: OpListData,
    ) -> PartUseData {
        let id = if read {
            "coral/gated-delta-read"
        } else {
            "coral/gated-delta"
        };
        let words = |units: u64| {
            let mut w = vec![units * 16 / extent, units * 32 / extent];
            w.extend(&DELTA[2..]);
            w.extend(read.then_some(0));
            assert!(
                if read {
                    GatedDeltaRead::check(&w).is_some()
                } else {
                    GatedDelta::check(&w).is_some()
                },
                "{w:?}"
            );
            w
        };
        let op = self.op(id, &words(extent));
        let ops = parts
            .iter()
            .map(|(lo, hi)| self.op(id, &words(hi - lo)))
            .collect();
        let memory = self.runs(parts, extent, 32 * MATRIX);
        let mut in_slices = vec![
            Some(OpListData {
                ops: memory.ops.clone(),
            }),
            Some(token),
        ];
        if !read {
            let gate = self.runs(parts, extent, 32);
            in_slices.extend((0..4).map(|_| {
                Some(OpListData {
                    ops: gate.ops.clone(),
                })
            }));
        }
        let out = if read { 32 * 128 } else { 32 * MATRIX };
        let mut join = vec![1];
        join.extend(parts.iter().map(|(lo, hi)| (hi - lo) * out / extent));
        PartUseData {
            op,
            axis: AxisData::Output,
            extent,
            parts: parts
                .iter()
                .map(|&p| IntervalsData { ranges: vec![p] })
                .collect(),
            ops,
            combine: self.op("coral/concat", &join),
            in_axes: in_slices.iter().map(|_| Some(AxisData::Output)).collect(),
            in_slices,
            out_slices: Some(if read {
                self.runs(parts, extent, out)
            } else {
                memory
            }),
        }
    }
}

/// A correct split of the step or of the read.
fn by_heads(read: bool, parts: &[(u64, u64)], extent: u64) -> (Table, PartUseData) {
    let mut t = Table(Vec::new());
    let token = t.slices(parts, extent, 1, &SECTIONS);
    let u = t.heads(read, parts, extent, token);
    (t, u)
}

/// A correct split over the two GPUs, changed by `change`, is refused for `why`.
fn refused_heads(read: bool, why: SectionRefusal, change: impl Fn(&mut Table, &mut PartUseData)) {
    let (mut t, mut u) = by_heads(read, &HEADS, 16);
    change(&mut t, &mut u);
    assert_eq!(check(&t, &u), Err(why), "read {read}");
}

/// **The real case**: two GPUs, with the axis counted in key heads and in halves; and three parts
/// of unequal size.
#[test]
fn takes_the_memory_by_heads() {
    for read in [false, true] {
        for (parts, extent) in [(&HEADS[..], 16), (&HALVES[..], 2), (&THREE[..], 16)] {
            let (t, u) = by_heads(read, parts, extent);
            assert_eq!(check(&t, &u), Ok(()), "read {read}, extent {extent}");
        }
    }
}

/// **All of q and k on one GPU and all of v on the other is refused.** The op's words fix the
/// sections of the token's row, so such slices are not a split of this op, although they can be one
/// of the convolution (`takes_plain_halves_of_the_channels`).
#[test]
fn the_memory_refuses_the_plain_half() {
    for read in [false, true] {
        refused_heads(read, SectionRefusal::InputSlices, |t, u| {
            let own = t.slices(&HEADS, 16, 1, &SECTIONS);
            plain(t, &own);
            u.in_slices[1] = Some(own);
        });
    }
}

/// The slices of one input, or of the result, are off by one key head, for one part or for both.
#[test]
fn refuses_a_shifted_head() {
    for read in [false, true] {
        for shifted in [[(1, 9), (8, 16)], [(0, 8), (7, 15)], [(0, 9), (9, 16)]] {
            refused_heads(read, SectionRefusal::InputSlices, |t, u| {
                u.in_slices[1] = Some(t.slices(&shifted, 16, 1, &SECTIONS))
            });
            for i in if read { vec![0] } else { vec![0, 2, 3, 4, 5] } {
                let width = if i == 0 { 32 * MATRIX } else { 32 };
                refused_heads(read, SectionRefusal::InputSlices, |t, u| {
                    u.in_slices[i] = Some(t.runs(&shifted, 16, width))
                });
            }
            let width = if read { 32 * 128 } else { 32 * MATRIX };
            refused_heads(read, SectionRefusal::OutputSlices, |t, u| {
                u.out_slices = Some(t.runs(&shifted, 16, width))
            });
        }
    }
}

/// A cut between the two value heads of one key head: 15 value heads on one GPU, 17 on the other.
#[test]
fn refuses_a_cut_inside_a_pair() {
    for read in [false, true] {
        refused_heads(read, SectionRefusal::Heads, |t, u| {
            let parts = [(0, 15), (15, 32)];
            let width = if read { 32 * 128 } else { 32 * MATRIX };
            u.extent = 32;
            u.parts = parts
                .iter()
                .map(|&p| IntervalsData { ranges: vec![p] })
                .collect();
            u.in_slices[0] = Some(t.runs(&parts, 32, 32 * MATRIX));
            u.out_slices = Some(t.runs(&parts, 32, width));
        });
    }
}

#[test]
fn refuses_each_other_mistake_of_the_heads() {
    // A part of the read in another number format. The step has no format word.
    refused_heads(true, SectionRefusal::PartOp, |t, u| {
        t.0[u.ops[1] as usize].attributes[6] = 1
    });
    for read in [false, true] {
        // A part with half of the value heads but all key heads, and one with half of the key heads
        // but all value heads.
        refused_heads(read, SectionRefusal::PartOp, |t, u| {
            t.0[u.ops[0] as usize].attributes[0] = 16
        });
        refused_heads(read, SectionRefusal::PartOp, |t, u| {
            t.0[u.ops[0] as usize].attributes[1] = 32
        });
        // The right number of value heads, but four for each key head. The right number of key
        // heads, but one value head for each.
        refused_heads(read, SectionRefusal::PartOp, |t, u| {
            t.0[u.ops[0] as usize].attributes[0] = 4
        });
        refused_heads(read, SectionRefusal::PartOp, |t, u| {
            t.0[u.ops[0] as usize].attributes[1] = 8
        });
        // Another epsilon.
        refused_heads(read, SectionRefusal::PartOp, |t, u| {
            t.0[u.ops[1] as usize].attributes[5] = 1_000
        });
        refused_heads(read, SectionRefusal::PartOp, |_, u| u.ops.truncate(1));
        // One word more than the op has.
        refused_heads(read, SectionRefusal::Heads, |t, u| {
            t.0[u.op as usize].attributes.push(0)
        });
        refused_heads(read, SectionRefusal::UnknownSplit, |t, u| {
            t.0[u.op as usize].attributes[2] = 0
        });
        refused_heads(read, SectionRefusal::UnknownSplit, |_, u| {
            u.axis = AxisData::Reduction
        });
        refused_heads(read, SectionRefusal::InputShape, |_, u| {
            u.in_slices[0] = None
        });
        refused_heads(read, SectionRefusal::InputShape, |_, u| {
            u.in_slices.truncate(1)
        });
        refused_heads(read, SectionRefusal::OutputSlices, |_, u| {
            u.out_slices = None
        });
        refused_heads(read, SectionRefusal::InputSlices, |_, u| {
            u.in_slices
                .iter_mut()
                .flatten()
                .for_each(|l| l.ops.reverse())
        });
        // A result put back by the sections of the token's row.
        refused_heads(read, SectionRefusal::Join, |t, u| {
            u.combine = t.join(&HEADS, 16, 1, &SECTIONS)
        });
    }
}

/// **One list of slices serves the convolution's result, the step and the read.** A part reads its
/// producer's part directly only if both name the same slice ops, by their numbers in the op table
/// (`chained`, `core/spec/src/optimization/rewrite.rs`). So a plan lists each slice of the token's
/// row once, and the law accepts all three partitions with that one list.
#[test]
fn one_list_of_slices_serves_every_row() {
    for (parts, extent) in [(&HEADS[..], 16), (&HALVES[..], 2)] {
        let (mut t, conv) = split(false, parts, extent);
        let row = conv.out_slices.as_ref().expect("cut").ops.clone();
        let step = t.heads(false, parts, extent, OpListData { ops: row.clone() });
        let read = t.heads(true, parts, extent, OpListData { ops: row.clone() });
        assert_eq!(conv.in_slices[1].as_ref().expect("cut").ops, row);
        for u in [&conv, &step, &read] {
            assert_eq!(check(&t, u), Ok(()));
        }
        // The step's slices of the old state and of the new one are the same list too.
        assert_eq!(
            step.out_slices.expect("cut").ops,
            step.in_slices[0].as_ref().expect("cut").ops
        );
    }
}

// ---------------------------------------------------------------- The numbers
/// The step and the read for one token, at small sizes and in f64, by the formula of
/// `std/ops/dense/src/recurrent/delta.rs`. There are `heads` key heads of 3 entries, each with two
/// value heads of 2. Returns the new state and its read.
fn token(heads: usize, s: &[f64], x: &[f64], gates: [&[f64]; 4]) -> (Vec<f64>, Vec<f64>) {
    let unit = |v: &[f64]| {
        let n = (v.iter().map(|e| e * e).sum::<f64>() + 1e-6).sqrt();
        v.iter().map(|e| e / n).collect::<Vec<_>>()
    };
    let (q, rest) = x.split_at(heads * 3);
    let (k, v) = rest.split_at(heads * 3);
    let (mut to, mut out) = (Vec::new(), Vec::new());
    for h in 0..heads * 2 {
        let g = h / 2;
        let (q, k) = (unit(&q[g * 3..g * 3 + 3]), unit(&k[g * 3..g * 3 + 3]));
        let beta = 1.0 / (1.0 + (-gates[0][h]).exp());
        let keep = (-(gates[2][h].exp() * (1.0 + (gates[1][h] + gates[3][h]).exp()).ln())).exp();
        for e in 0..2 {
            let row = &s[(h * 2 + e) * 3..(h * 2 + e) * 3 + 3];
            let missed = v[h * 2 + e] - keep * row.iter().zip(&k).map(|(a, b)| a * b).sum::<f64>();
            let new: Vec<f64> = (0..3)
                .map(|i| keep * row[i] + beta * missed * k[i])
                .collect();
            out.push(new.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() / 3f64.sqrt());
            to.extend(new);
        }
    }
    (to, out)
}

/// **The parts compute the whole's numbers**, for four key heads over parts of 1 and 3. If each of
/// two parts gets a plain half of the token's row instead, they do not.
#[test]
fn the_parts_make_the_whole_numbers() {
    let numbers = |n: usize, seed: usize| {
        (0..n)
            .map(|i| ((i * 37 + seed * 101) % 97) as f64 / 50.0 - 0.9)
            .collect::<Vec<_>>()
    };
    let (s, x, gates) = (
        numbers(8 * 6, 1),
        numbers(12 + 12 + 16, 2),
        [3, 4, 5, 6].map(|seed| numbers(8, seed)),
    );
    let (to, out) = token(4, &s, &x, [&gates[0], &gates[1], &gates[2], &gates[3]]);
    let part = |lo: usize, hi: usize, x: &[f64]| {
        let g = gates.each_ref().map(|g| &g[lo * 2..hi * 2]);
        token(hi - lo, &s[lo * 12..hi * 12], x, g)
    };
    let cut = |lo: usize, hi: usize| {
        [
            &x[lo * 3..hi * 3],
            &x[12 + lo * 3..12 + hi * 3],
            &x[24 + lo * 4..24 + hi * 4],
        ]
        .concat()
    };
    let (a, b) = (part(0, 1, &cut(0, 1)), part(1, 4, &cut(1, 4)));
    assert_eq!([a.0, b.0].concat(), to);
    assert_eq!([a.1, b.1].concat(), out);
    let (a, b) = (part(0, 2, &x[..20]), part(2, 4, &x[20..]));
    assert_ne!([a.0, b.0].concat(), to);
    assert_ne!([a.1, b.1].concat(), out);
}
