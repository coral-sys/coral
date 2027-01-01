//! **What an operator's formula gives in 64-bit floats**, by its id and its words: for the walk of a model's graph that is held to its authors' code, for the simulated CPU's kernels, and for the
//! oracle that judges a card's. It depends on nothing, and no server uses it.
#![forbid(unsafe_code)]

pub mod math;

use math::*;

/// An input of a node: one row for a value of the same step or a weight; one a step, or one a closed block, oldest first, for a kept value.
pub type Rows<'a> = Vec<&'a [f64]>;

/// The rows of an input in three parts, as `coral/attend-blocks` has them: the last `most` of them, whole.
fn whole(ins: &[Rows], at: usize, most: usize, group: usize) -> Vec<WideNumbers> {
    let count = ins[at].len();
    (count.saturating_sub(most)..count)
        .map(|m| joined(ins[at][m], ins[at + 1][m], ins[at + 2][m], group))
        .collect()
}

/// What `coral/attend-blocks` reads, and how much of it each head takes.
pub struct Attended {
    /// The rows: the last ones of the window, then the entries that are read. Each is its own key and value.
    pub rows: Vec<WideNumbers>,
    /// The share that each head gives to each of them, and at the end the one of its sink.
    pub shares: Vec<WideNumbers>,
}

/// The rows that `coral/attend-blocks` reads with these words. A walk of some thousand words joins no row that nothing reads.
fn attended_rows(w: &[u64], ins: &[Rows]) -> Vec<WideNumbers> {
    let k = |i: usize| w[i] as usize;
    let near = whole(ins, 2, k(4), k(3));
    let entries = if k(5) > 0 {
        whole(ins, 5, usize::MAX, k(3))
    } else {
        vec![]
    };
    let (near_rows, entry_rows): (Rows, Rows) = (
        near.iter().map(|r| &r[..]).collect(),
        entries.iter().map(|r| &r[..]).collect(),
    );
    let choice = (k(6) > 0).then(|| ins[8][0]);
    read_rows(&near_rows, k(4), &entry_rows, choice)
        .into_iter()
        .map(<[f64]>::to_vec)
        .collect()
}

/// The rows and the shares of `coral/attend-blocks` with the words `w`.
pub fn attended(w: &[u64], ins: &[Rows]) -> Attended {
    let rows = attended_rows(w, ins);
    let read: Rows = rows.iter().map(|r| &r[..]).collect();
    let shares = attention_shares([ins[0][0], ins[1][0]], &read);
    Attended { rows, shares }
}

/// `coral/rounded-experts`. `exact`: the operator's own rule for the second rounding and the share; without it the authors' ([`rounded_experts`]).
fn experts(w: &[u64], ins: &[Rows], exact: bool) -> WideNumbers {
    let k = |i: usize| w[i] as usize;
    let one = |i: usize| ins[i][0];
    // An expert's gate stands on its up as one matrix, and its down is another.
    let rows = [2 * k(3), 2 * k(3), k(2), k(2)];
    let own = |i: usize| -> WideNumbers {
        let each = one(3 + i).len() / k(10);
        let back = if i.is_multiple_of(2) {
            from_tiles
        } else {
            from_lanes
        };
        one(3 + i)
            .chunks_exact(each)
            .flat_map(|matrix| back(matrix, rows[i]))
            .collect()
    };
    let laid = if w[12] == 1 {
        [0, 1, 2, 3].map(own)
    } else {
        Default::default()
    };
    let weight = |i: usize| if w[12] == 1 { &laid[i][..] } else { one(3 + i) };
    rounded_experts(
        [one(0), one(1), one(2)],
        [weight(0), weight(1)],
        [weight(2), weight(3)],
        [k(3), k(6), k(8)],
        w[4] as f64 / w[5] as f64,
        (w[7], exact),
        // The scales of the tiles are less by the shift, those of the file by nothing.
        ([k(9), k(10)], (if w[12] == 1 { w[13] } else { 0 }, w[13])),
    )
}

/// The same and one product more.
fn experts_and_product(w: &[u64], ins: &[Rows], exact: bool) -> WideNumbers {
    let chosen = experts(&w[..14], &ins[..7], exact);
    chosen
        .iter()
        .zip(linear(ins[8][0], ins[7][0]))
        .map(|(a, b)| a + b)
        .collect()
}

/// **What the authors of DeepSeek-V4 give where the experts' own formula is another.** They multiply an expert's share in before its last product and round by a power of two; the operator, as vLLM
/// 0.34.0's kernels, brings a group's largest number to 448 itself and multiplies by the share behind the product. The least scale is the words'. For a walk that holds the graph to the authors' own
/// numbers. `None` for every other operator.
///
/// # Panics
/// As [`value`].
pub fn by_the_authors(id: &str, w: &[u64], ins: &[Rows]) -> Option<WideNumbers> {
    match id {
        "coral/rounded-experts" if w[12] <= 1 => Some(experts(w, ins, false)),
        "coral/rounded-experts-and-product" if w[12] <= 1 => {
            Some(experts_and_product(w, ins, false))
        }
        _ => None,
    }
}

/// The result of the operator `id` with the words `w`, of `ins` in the operator's order: `None` for an operator that is not here, or for a form of one that DeepSeek-V4 does not have.
///
/// # Panics
/// Inputs of other lengths than the words give.
pub fn value(id: &str, w: &[u64], ins: &[Rows]) -> Option<WideNumbers> {
    let k = |i: usize| w[i] as usize;
    let over = |i: usize| w[i] as f64 / w[i + 1] as f64;
    let one = |i: usize| -> &[f64] {
        assert_eq!(ins[i].len(), 1, "{id}: input {i}");
        ins[i][0]
    };
    Some(match id {
        "coral/lookup" if w[0] == 1 => one(1).chunks_exact(k(2)).nth(one(0)[0] as usize)?.to_vec(),
        "coral/repeat-slice" => (0..k(2) * k(3)).map(|i| one(0)[k(1) + i % k(2)]).collect(),
        "coral/matmul" if w[0] == 1 => linear(one(1), one(0)),
        "coral/rms-norm" if w[0] == 1 => rms_norm(one(0), one(1), over(2)),
        // The sum of what the cards made, or of what one made alone.
        "coral/add" => (1..k(1)).fold(one(0).to_vec(), |sum, part| {
            sum.iter().zip(one(part)).map(|(a, b)| a + b).collect()
        }),
        "coral/slice" => one(0)
            .chunks_exact(k(1))
            .flat_map(|r| r[k(2)..k(2) + k(3)].to_vec())
            .collect(),
        "coral/concat" => {
            let part = |r: usize, i: usize| &one(i)[r * k(i + 1)..(r + 1) * k(i + 1)];
            let row = |r| (0..w.len() - 1).flat_map(move |i| part(r, i).to_vec());
            (0..k(0)).flat_map(row).collect()
        }
        "coral/lookup-back" => lookup_back(one(0)[0], one(1), k(1), k(2)),
        "coral/lookup-in-block" => lookup_in_block(one(0)[0], one(1), k(0), k(1)),
        "coral/mx-codes" => {
            let [codes, _] = mx_parts(one(0), k(1), w[2], w[3]);
            codes
        }
        "coral/mx-scales" => {
            let [_, scales] = mx_parts(one(0), k(1), w[2], w[3]);
            scales
        }
        "coral/quant-mx" => quant_mx(one(0), k(1), w[2], w[3]),
        "coral/rotate-pairs" if w[0] == 1 => rotate_pairs(one(0), k(2), one(1), one(2), 1.0),
        "coral/unrotate-pairs" => rotate_pairs(one(0), k(1), one(1), one(2), -1.0),
        "coral/hyper-weights" => hyper_weights(
            [one(0), one(1), one(2), one(3)],
            k(0),
            k(2),
            over(3),
            over(5),
        ),
        "coral/hyper-last" => hyper_last([one(0), one(1), one(2), one(3)], over(2), over(4)),
        "coral/hyper-in" => hyper_in(one(0), one(1), k(1)),
        "coral/hyper-out" => hyper_out(one(0), one(1), one(2), one(3)),
        "coral/rms-scale" => rms_scale(one(0), k(1), over(2)),
        "coral/hadamard" => hadamard(one(0), k(1)),
        "coral/block-entry" => block_entry(&ins[0], &ins[1], k(0), k(1), k(2)),
        "coral/block-choice" | "coral/block-choice-part" => {
            let parts = ins[2].iter().zip(&ins[3]);
            let entries: Vec<WideNumbers> = parts
                .map(|(codes, scales)| joined(codes, scales, &[], k(4)))
                .collect();
            let entries: Rows = entries.iter().map(|e| &e[..]).collect();
            if id == "coral/block-choice" {
                block_choice(one(0), one(1), &entries, k(3))
            } else {
                block_choice_part(one(0), one(1), &entries, k(3), [k(5), k(6), k(7)])
            }
        }
        "coral/block-scores" => {
            let parts = ins[2].iter().zip(&ins[3]);
            let entries: Vec<WideNumbers> = parts
                .map(|(codes, scales)| joined(codes, scales, &[], k(3)))
                .collect();
            let entries: Rows = entries.iter().map(|e| &e[..]).collect();
            block_scores_part(one(0), one(1), &entries, k(7), [k(4), k(5), k(6)])?
        }
        "coral/entries-of-part" => entries_of_part(ins[0].len(), k(3), [k(0), k(1), k(2)])?,
        "coral/choice-by-scores" => {
            choice_by_scores(&(0..k(0)).map(one).collect::<Rows>(), k(1), k(2))
        }
        "coral/attend-taken-blocks" => {
            let names = taken_by(one(8), ins[5].len());
            let rows = if names.is_empty() {
                whole(ins, 2, k(4), k(3))
            } else {
                let mut named = ins.to_vec();
                named[8] = vec![&names];
                attended_rows(w, &named)
            };
            let read: Rows = rows.iter().map(|r| &r[..]).collect();
            attend([one(0), one(1)], &read)
        }
        "coral/choice-of-parts" => choice_of_parts(&(0..k(0)).map(one).collect::<Rows>(), k(1)),
        "coral/attend-blocks" => {
            let rows = attended_rows(w, ins);
            let read: Rows = rows.iter().map(|r| &r[..]).collect();
            attend([one(0), one(1)], &read)
        }
        "coral/grouped-matmul" => grouped_matmul(one(0), one(1), k(0)),
        "coral/routed-choice" => routed_choice(one(0), one(1), k(1)),
        "coral/routed-weights" => routed_weights(one(0), one(1), over(2)),
        "coral/cut-gated-silu" => cut_gated_silu(one(0), one(1), over(1)),
        "coral/rounded-experts" if w[12] <= 1 => experts(w, ins, true),
        "coral/rounded-experts-and-product" if w[12] <= 1 => experts_and_product(w, ins, true),
        "coral/sample" => vec![largest(one(0), 1)[0] as f64],
        _ => return None,
    })
}
