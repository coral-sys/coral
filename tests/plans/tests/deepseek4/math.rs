//! Each operator's function alone, on numbers worked by hand or by another way of computing them.
use coral_operator_values::math::*;
use crate::published::max_abs_difference;
use coral_test_plans::deepseek4::hash;
use coral_operator_values::Rows;

/// The rows as an operator gets them.
fn refs(rows: &[WideNumbers]) -> Rows<'_> {
    rows.iter().map(|r| &r[..]).collect()
}

/// `n` numbers between -1 and 1, others for each `name`.
fn some(name: &str, n: usize) -> WideNumbers {
    (0..n as u64)
        .map(|i| (hash(name, i) % 2001) as f64 / 1000.0 - 1.0)
        .collect()
}

fn near(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .for_each(|(x, y)| assert!((x - y).abs() < 1e-12, "{x} and {y}"));
}

/// `Compressor.forward` of the authors for one token at a time, with its two buffers: the entry of
/// each token that closes a block. `overlap` as there.
fn authors_entries(
    kv: &[WideNumbers],
    score: &[WideNumbers],
    ape: &[f64],
    ratio: usize,
    overlap: bool,
    d: usize,
) -> Vec<(usize, WideNumbers)> {
    let all = if overlap { 2 * d } else { d };
    let places = if overlap { 2 * ratio } else { ratio };
    let (mut kv_state, mut score_state) = (
        vec![vec![0.0; all]; places],
        vec![vec![f64::NEG_INFINITY; all]; places],
    );
    let mut out = vec![];
    for (start_pos, (kv, score)) in kv.iter().zip(score).enumerate() {
        let place = start_pos % ratio;
        let at = place + if overlap { ratio } else { 0 };
        kv_state[at] = kv.clone();
        score_state[at] = score
            .iter()
            .zip(&ape[place * all..])
            .map(|(s, a)| s + a)
            .collect();
        if (start_pos + 1) % ratio != 0 {
            continue;
        }
        let number = |e: usize| {
            let column = |p: usize| if overlap && p >= ratio { d + e } else { e };
            let share: WideNumbers = (0..places)
                .map(|p| score_state[p][column(p)].exp())
                .collect();
            let sum: f64 = share.iter().sum();
            (0..places)
                .map(|p| share[p] / sum * kv_state[p][column(p)])
                .sum()
        };
        out.push((start_pos, (0..d).map(number).collect()));
        if overlap {
            let (first, last) = kv_state.split_at_mut(ratio);
            first.clone_from_slice(last);
            let (first, last) = score_state.split_at_mut(ratio);
            first.clone_from_slice(last);
        }
    }
    out
}

/// At every step that closes a block the entry is the authors', the first block among them, which
/// has none before it. At every other step it is a number too.
#[test]
fn an_entry_is_the_authors_where_a_block_closes_and_a_number_everywhere() {
    for (ratio, overlap, d) in [(4, true, 5), (4, false, 5), (7, false, 3), (6, true, 2)] {
        let (before, all) = (usize::from(overlap), if overlap { 2 * d } else { d });
        let rows = |name: &str| {
            (0..19)
                .map(|t| some(&format!("{name}/{t}"), all))
                .collect::<Vec<WideNumbers>>()
        };
        let (kv, score, ape) = (rows("kv"), rows("score"), some("ape", ratio * all));
        // The gate of each token has the weight of its place in it.
        let placed = |(at, gate): (usize, &WideNumbers)| -> WideNumbers {
            gate.iter()
                .zip(lookup_in_block(at as f64, &ape, ratio, all))
                .map(|(g, w)| g + w)
                .collect()
        };
        let (values, gates) = (
            &kv,
            score.iter().enumerate().map(placed).collect::<Vec<_>>(),
        );
        let made = |n: usize| {
            // The graph hands over the last rows alone.
            let from = n.saturating_sub((1 + before) * ratio);
            block_entry(
                &refs(&values[from..n]),
                &refs(&gates[from..n]),
                ratio,
                before,
                d,
            )
        };
        let authors = authors_entries(&kv, &score, &ape, ratio, overlap, d);
        assert_eq!(authors.len(), 19 / ratio);
        for (step, entry) in authors {
            near(&made(step + 1), &entry);
        }
        for n in 1..=19 {
            assert!(
                made(n).iter().all(|x| x.is_finite() && x.abs() <= 1.0),
                "{n} rows: a mean of numbers up to 1"
            );
        }
        // One row alone: its own numbers, for the block that ends there.
        near(&made(1), &kv[0][all - d..]);
    }
}

/// FP8 and FP4 on numbers worked by hand: the scale, the halves between two neighbours, the largest
/// number and the least scale.
#[test]
fn a_group_is_rounded_by_its_own_power_of_two() {
    // 6 fits the FP4 numbers with scale 1: 1.25 and 2.5 and 5 lie between two of them and go to the
    // even code.
    near(
        &quant_mx(&[6.0, 1.25, 2.5, -5.0], 4, 4, 126),
        &[6.0, 1.0, 2.0, -4.0],
    );
    // 6.5 does not: the scale is 2, and it is the halves of the numbers that are rounded.
    near(
        &quant_mx(&[6.5, 1.5, 0.4, -7.5], 4, 4, 126),
        &[6.0, 2.0, 0.0, -8.0],
    );
    // Two groups, two scales.
    near(
        &quant_mx(&[6.0, 0.7, 0.75, 0.7], 2, 4, 126),
        &[6.0, 0.5, 0.75, 0.75],
    );
    // FP8: the scale of 448 is 1, of 449 it is 2. 17 lies between 16 and 18, 19 between 18 and 20;
    // with scale 2, 17 is 8.5, between 8 and 9.
    near(
        &quant_mx(&[448.0, 17.0, 19.0, 1.0625], 4, 8, 22),
        &[448.0, 16.0, 20.0, 1.0],
    );
    near(
        &quant_mx(&[449.0, 17.0, 34.0, 0.0], 4, 8, 22),
        &[448.0, 16.0, 32.0, 0.0],
    );
    // `kernel.py`, `act_quant_kernel`: `T.max(amax_local[i], 1e-4)`, so the least scale is that of
    // 1e-4, which is 2^-22, and the least step of FP8 with it is 2^-31. 1.3 such steps go to 1.
    // With a least scale of 2^-33 they would be 1.25.
    let step = 2f64.powi(-31);
    let steps = |least| quant_mx(&[1.3 * step], 1, 8, least)[0] / step;
    assert_eq!((steps(22), steps(33)), (1.0, 1.25));
}

/// The scale that brings the largest number to 448 itself. A factor before the rounding is then the
/// same factor behind it, which no power of two as the scale gives.
#[test]
fn an_exact_scale_lets_a_factor_through() {
    // 449 over 449 / 448 is 448; 17 over it is 16.96, between 16 and 18, and goes to 16.
    let s = 449.0 / 448.0;
    near(&quant_exact(&[449.0, 17.0], 2), &[449.0, 16.0 * s]);
    let (x, times) = (some("x", 8), |x: &[f64]| {
        x.iter().map(|x| 0.3 * x).collect::<WideNumbers>()
    });
    near(&quant_exact(&times(&x), 4), &times(&quant_exact(&x, 4)));
    assert!(
        max_abs_difference(
            &quant_mx(&times(&x), 4, 8, 22),
            &times(&quant_mx(&x, 4, 8, 22))
        ) > 1e-4
    );
    assert_eq!(quant_exact(&[0.0, 0.0], 2), [0.0, 0.0]);
    // 8.5 lies in the middle of 8 and 9. What the last bits of a 64-bit number make of it goes to 8
    // as well, on both sides, and what is really above it to 9.
    let of = |x: f64| quant_exact(&[448.0, x], 2)[1];
    assert_eq!(
        [1.0, 1.0 - 1e-14, 1.0 + 1e-14, 1.0 + 1e-9].map(|near| of(8.5 * near)),
        [8.0, 8.0, 8.0, 9.0]
    );
}

/// **Below the authors' least scale**: a product's input keeps a number of `2^-32` where no scale
/// is below `2^-33`, and theirs, `2^-22`, leaves nothing of it.
#[test]
fn the_least_scale_of_an_input_is_vllm_s() {
    let x = [2f64.powi(-32), 0.0];
    assert_eq!(
        (quant_mx(&x, 2, 8, 33), quant_mx(&x, 2, 8, 22)),
        (x.to_vec(), vec![0.0, 0.0])
    );
    let nine = [9.0 * 2f64.powi(-32), 0.0];
    assert_eq!(
        (quant_mx(&nine, 2, 8, 33)[0], quant_mx(&nine, 2, 8, 22)[0]),
        (nine[0], 8.0 * 2f64.powi(-32))
    );
}

/// A row in its parts: the numbers of the format, a scale a group, and after them the numbers that
/// have none. Their product is the rounded row.
#[test]
fn a_kept_row_is_its_numbers_times_their_scales() {
    let x = [449.0, 17.0, 3.0, 1.0625];
    let [codes, scales] = mx_parts(&x, 2, 8, 22);
    // 449 needs the scale 2: 224.5 goes to 224, and 8.5 to 8. The second group's scale is the least
    // power of two that brings 3 within 448.
    assert_eq!(
        (&codes[..2], scales[0], scales[1]),
        (&[224.0, 8.0][..], 2.0, 2f64.powi(-7))
    );
    near(
        &joined(&codes, &scales, &[7.0, -5.0], 2),
        &[&quant_mx(&x, 2, 8, 22)[..], &[7.0, -5.0]].concat(),
    );
}

/// The row so many places back. Before the first row stands the first: a block that is closed never
/// meets that, since it ends at place `back` or later.
#[test]
fn a_position_reads_the_row_so_many_places_back() {
    let table = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
    let first = |position: f64, back| lookup_back(position, &table, 2, back)[0];
    assert_eq!([3.0, 2.0, 1.0, 0.0].map(|p| first(p, 3)), [0.0; 4]);
    assert_eq!(
        [0.0, 1.0, 3.0, 9.0].map(|p| first(p, 0)),
        [0.0, 1.0, 3.0, 3.0]
    );
    // The last places of the closed blocks of 2 are 1 and 3, whose first tokens are 0 and 2.
    for block in [1usize, 2, 4] {
        for closed in 1..=4 / block {
            let last = closed * block - 1;
            assert_eq!(
                first(last as f64, block - 1),
                (last + 1 - block) as f64,
                "block {closed} of {block} places"
            );
        }
    }
}

/// The matrix of the mixing has rows and columns that add up to nearly 1, and new copy `j` takes
/// its column.
#[test]
fn the_mixing_is_balanced_and_goes_by_columns() {
    let (k, d) = (4, 6);
    let mix = (2 + k) * k;
    let of = [
        some("x", k * d),
        some("f", mix * k * d),
        vec![0.7, -1.1, 1.9],
        some("base", mix),
    ];
    let made = |rounds| hyper_weights([&of[0], &of[1], &of[2], &of[3]], k, rounds, 1e-6, 1e-6);
    // How far the rows and the columns are from adding up to 1. The columns come last, so they do;
    // the rows come nearer with each round.
    let off = |w: &[f64]| {
        let matrix = &w[2 * k..];
        let sum =
            |of: &dyn Fn(usize) -> usize| ((0..k).map(|j| matrix[of(j)]).sum::<f64>() - 1.0).abs();
        let worst = |at: &dyn Fn(usize, usize) -> usize| {
            (0..k).map(|i| sum(&|j| at(i, j))).fold(0.0, f64::max)
        };
        (worst(&|i, j| i * k + j), worst(&|i, j| j * k + i))
    };
    let w = made(20);
    let ((rows, columns), (first, _)) = (off(&w), off(&made(1)));
    assert!(
        columns < 1e-5 && rows < first / 5.0,
        "columns {columns}, rows {rows} after 20 rounds and {first} after one"
    );
    assert!(made(19) != w, "a round fewer");
    // A matrix that moves copy 0 to copy 1 and back, and a result that goes into copy 2 alone.
    let mut matrix = vec![0.0; k * k];
    matrix[1] = 1.0;
    matrix[k] = 5.0;
    let out = hyper_out(
        &[1.0, 2.0],
        &[10.0, 11.0, 20.0, 21.0, 0.0, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 3.0, 0.0],
        &matrix,
    );
    near(&out, &[100.0, 105.0, 10.0, 11.0, 3.0, 6.0, 0.0, 0.0]);
}

#[test]
fn turning_back_gives_the_row_again() {
    let (x, f) = (some("x", 16), [0.3, 0.02, 1.7, 0.5]);
    let (cos, sin) = (f.map(f64::cos), f.map(f64::sin));
    near(
        &rotate_pairs(&rotate_pairs(&x, 8, &cos, &sin, 1.0), 8, &cos, &sin, -1.0),
        &x,
    );
}

/// Attention reads the last rows and the entries, all of them or those that a choice names. There
/// may be none.
#[test]
fn attention_reads_the_last_rows_and_the_entries() {
    let entries: [&[f64]; 3] = [&[1.0, 0.0], &[0.0, 3.0], &[2.0, 0.0]];
    // A query of zeros pulls everything alike, and a sink of ln 2 as much as two rows.
    let near_rows: [&[f64]; 3] = [&[100.0, 100.0], &[1.0, 0.0], &[3.0, 0.0]];
    let read = |choice: Option<&[f64]>, entries: &[&[f64]]| {
        attend(
            [&[0.0, 0.0], &[2f64.ln()]],
            &read_rows(&near_rows, 2, entries, choice),
        )
    };
    near(&read(None, &[]), &[4.0 / 4.0, 0.0]);
    near(&read(None, &entries), &[(4.0 + 3.0) / 7.0, 3.0 / 7.0]);
    near(&read(Some(&[1.0, -1.0]), &entries), &[4.0 / 5.0, 3.0 / 5.0]);
    // Of the places as many count as there are entries: a name behind them is not read.
    near(
        &read(Some(&[-1.0, -1.0, -1.0, 0.0]), &entries),
        &read(None, &[]),
    );
    // Two rows and three entries of one pull, and a sink of twice theirs.
    let shares = attention_shares(
        [&[0.0, 0.0], &[2f64.ln()]],
        &read_rows(&near_rows, 2, &entries, None),
    );
    assert_eq!(shares.len(), 1);
    near(
        &shares[0],
        &[
            1.0 / 7.0,
            1.0 / 7.0,
            1.0 / 7.0,
            1.0 / 7.0,
            1.0 / 7.0,
            2.0 / 7.0,
        ],
    );
}

/// The index: what is negative of a query times an entry counts for nothing, a head counts by its
/// weight, of equal scores the lower number is taken, and the names left over are -1.
#[test]
fn the_best_entries_are_chosen_by_what_the_heads_find() {
    let entries: [&[f64]; 4] = [&[1.0, 0.0], &[0.0, 1.0], &[-1.0, 0.0], &[1.0, 0.0]];
    // Two heads of 2: the first finds 3 in entries 0 and 3, the second 5 in entry 1; its weight
    // makes that 2.5.
    let (query, weights) = ([3.0, 0.0, 0.0, 5.0], [1.0, 0.5]);
    assert_eq!(block_choice(&query, &weights, &entries, 3), [0.0, 3.0, 1.0]);
    assert_eq!(block_choice(&query, &[1.0, 1.0], &entries, 2), [1.0, 0.0]);
    assert_eq!(
        block_choice(&query, &weights, &entries, 6),
        [0.0, 3.0, 1.0, 2.0, -1.0, -1.0]
    );
    assert_eq!(block_choice(&query, &weights, &[], 2), [-1.0, -1.0]);
}

/// **The best of the parts' bests is the best of all**, for texts of fewer entries than places and
/// of more, with equal scores among them, and for parts that no entry stands in. An empty place
/// says -1 and 0, and is never taken, whatever stands as its score.
#[test]
fn the_best_of_the_parts_is_the_best_of_all() {
    let (query, weights, chosen) = ([3.0, 0.0, 0.0, 5.0], [1.0, 0.5], 6);
    for n in [0usize, 1, 5, 8, 9, 40, 100] {
        // Seven different entries, so many scores are equal.
        let rows: Vec<[f64; 2]> = (0..n)
            .map(|j| [(j * 5 % 7) as f64 - 2.0, (j * 3 % 7) as f64])
            .collect();
        let entries: Vec<&[f64]> = rows.iter().map(|r| &r[..]).collect();
        let part_results: Vec<WideNumbers> = (0..4)
            .map(|k| block_choice_part(&query, &weights, &entries, chosen, [2, 4, k]))
            .collect();
        let of: Vec<&[f64]> = part_results.iter().map(|t| &t[..]).collect();
        // As good a choice, for the two may take another one of equal scores and have another
        // order.
        let scores = block_scores(&query, &weights, &entries);
        let by_score = |ids: WideNumbers| {
            let mut found: Vec<Option<f64>> = ids
                .iter()
                .map(|j| (*j >= 0.0).then(|| scores[*j as usize]))
                .collect();
            found.sort_by(|a, b| b.partial_cmp(a).expect("numbers"));
            found
        };
        let whole = by_score(block_choice(&query, &weights, &entries, chosen));
        assert_eq!(by_score(choice_of_parts(&of, chosen)), whole, "{n} entries");
        for (k, t) in part_results.iter().enumerate() {
            let there = (0..n).filter(|j| j / 2 % 4 == k).count().min(chosen);
            assert!(
                t[..there].iter().all(|j| *j as usize / 2 % 4 == k),
                "{n} entries, part {k}"
            );
            assert!(
                t[there..chosen].iter().all(|j| *j == -1.0),
                "{n} entries, part {k}"
            );
            assert!(
                t[chosen + there..].iter().all(|s| *s == 0.0),
                "{n} entries, part {k}"
            );
        }
    }
    assert_eq!(choice_of_parts(&[&[-1.0, 9.0], &[4.0, 3.0]], 1), [4.0]);
    assert_eq!(choice_of_parts(&[&[-1.0, 9.0], &[-1.0, 0.0]], 1), [-1.0]);
    // Of equal scores the place in front, though its number is the higher; and the order is that of
    // the places, not of the scores.
    assert_eq!(choice_of_parts(&[&[7.0, 3.0], &[1.0, 3.0]], 1), [7.0]);
    assert_eq!(
        choice_of_parts(&[&[7.0, 3.0, 1.0, 2.0], &[4.0, 6.0, 9.0, 0.0]], 2),
        [3.0, 4.0]
    );
    assert_eq!(
        choice_of_parts(&[&[7.0, 3.0, -0.0, 0.0], &[4.0, -1.0, 0.0, 9.0]], 2),
        [7.0, 3.0]
    );
}

/// The matrix by its rule: number `i` is the sum of the numbers `j`, less where `i` and `j` have an
/// odd number of ones in common. Twice it is the row again.
#[test]
fn the_spreading_of_a_row_is_the_hadamard_matrix() {
    let x = some("x", 16);
    let sign = |i: usize, j: usize| {
        if (i & j).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let by_rule = |r: &[f64]| {
        (0..8)
            .map(|i| (0..8).map(|j| sign(i, j) * r[j]).sum::<f64>() / 8f64.sqrt())
            .collect()
    };
    let want: WideNumbers = x
        .chunks_exact(8)
        .flat_map(|r| -> WideNumbers { by_rule(r) })
        .collect();
    near(&hadamard(&x, 8), &want);
    near(&hadamard(&hadamard(&x, 8), 8), &x);
}

/// The scores, the shares of the named experts, and the gate of the shared one.
#[test]
fn a_share_is_a_score_over_the_sum_of_the_named_ones() {
    let scores = root_softplus(&[(3f64.exp() - 1.0).ln(), 0.0, -800.0, 800.0]);
    near(
        &scores,
        &[3f64.sqrt(), 2f64.ln().sqrt(), 0.0, 800f64.sqrt()],
    );
    // The logits whose scores are 4, 1 and 3.
    let logits = [4.0f64, 1.0, 3.0].map(|s| (s * s).exp_m1().ln());
    near(&routed_weights(&logits, &[1.0, 0.0], 1.5), &[0.3, 1.2]);
    // The bias counts in the choice alone; of equal ones the lower number is taken.
    assert_eq!(routed_choice(&logits, &[0.0; 3], 2), [0.0, 2.0]);
    assert_eq!(routed_choice(&logits, &[0.0, 3.5, 0.0], 2), [1.0, 0.0]);
    assert_eq!(routed_choice(&[0.5; 3], &[0.0; 3], 2), [0.0, 1.0]);
    // A gate is cut above alone, an up on both sides.
    near(
        &cut_gated_silu(&[9.0, -9.0], &[-9.0, 0.5], 2.0),
        &[-2.0 * silu(2.0), 0.5 * silu(-9.0)],
    );
}

/// **A matrix in tiles is the same matrix**: every size and every sign of its codes has a place of
/// its own among all, and what is laid there by these places comes back. The scales in a card's
/// order come back too.
#[test]
fn a_matrix_in_tiles_comes_back() {
    let (rows, columns) = (128, 192);
    let file: WideNumbers = (0..rows * columns / 2)
        .map(|i| (hash("tiles", i as u64) % 256) as f64)
        .collect();
    let code = |bytes: &[f64], e: usize| bytes[e / 2] as usize >> (4 * (e % 2)) & 15;
    let (mut stored, mut seen) = (
        vec![0usize; rows * columns],
        [vec![0; rows * columns], vec![0; rows * columns]],
    );
    for e in 0..rows * columns {
        let [size, sign] = tile_places(rows, e / columns, e % columns);
        seen[0][size] += 1;
        seen[1][sign] += 1;
        stored[size] |= code(&file, e) & 7;
        // A minus zero has no sign on a card.
        stored[sign] |= if code(&file, e) > 8 { 8 } else { 0 };
    }
    assert!(seen.iter().flatten().all(|n| *n == 1));
    let bytes: WideNumbers = stored
        .chunks_exact(2)
        .map(|two| (two[0] | two[1] << 4) as f64)
        .collect();
    let back = from_tiles(&bytes, rows);
    assert!((0..rows * columns)
        .all(|e| code(&back, e) == code(&file, e) || (code(&back, e), code(&file, e)) == (0, 8)));
    // Three blocks a row, each scale another number.
    let scales: WideNumbers = (0..rows * 3).map(|i| i as f64).collect();
    let mut lanes = vec![0.0; rows * 3];
    for (i, scale) in scales.iter().enumerate() {
        let (r, h) = (i / 3, i % 3);
        lanes[h * rows + r / 64 * 64 + r % 8 * 8 + r % 64 / 8] = *scale;
    }
    assert_eq!(from_lanes(&lanes, rows), scales);
}

/// As the authors have it the share is multiplied in before the second rounding, and the codes are
/// read low half first with the scale of their block. As the operator has it, the share stands
/// after the product: that is seen where a share is so small that the second rounding would come to
/// its least scale, `10^-30`.
#[test]
fn an_expert_rounds_its_input_and_what_it_makes_of_it() {
    // Two experts of 2 numbers inside, over a row of 2; a scale for 2 codes. Bytes of code 2 (1.0)
    // and 0 low half first, so the matrices are the identity.
    let identity = [0x02 as f64, 0x20 as f64];
    let both: WideNumbers = [identity; 4].concat();
    let downs: WideNumbers = [identity; 2].concat();
    // The bytes 127 and 129 are the scales 1 and 4.
    let (gates, scales) = (vec![127.0; 8], vec![127.0, 127.0, 129.0, 129.0]);
    let x = [1.03, 0.51];
    let give = |ids: &[f64], shares: &[f64]| {
        rounded_experts(
            [&x, ids, shares],
            [&both, &gates],
            [&downs, &scales],
            [2, 2, 2],
            100.0,
            (22, false),
            ([0, 2], (0, 117)),
        )
    };
    let q = |x: &[f64]| quant_mx(x, 2, 8, 22);
    let rounded = q(&x);
    let inside = |share: f64| -> WideNumbers {
        q(&rounded
            .iter()
            .map(|x| share * silu(*x) * x)
            .collect::<WideNumbers>())
    };
    near(&give(&[0.0], &[0.3]), &inside(0.3));
    // A part that has the second expert alone, whose matrices are then the first in the weight,
    // gives its part of the sum; the first one adds nothing to it.
    let part = rounded_experts(
        [&x, &[0.0, 1.0], &[0.3, 1.2]],
        [&both[4..], &gates[4..]],
        [&downs[2..], &scales[2..]],
        [2, 2, 2],
        100.0,
        (22, false),
        ([1, 1], (0, 117)),
    );
    near(
        &part,
        &inside(1.2).iter().map(|b| 4.0 * b).collect::<WideNumbers>(),
    );
    // The same with 117 taken off each scale: 10 and 12 for 127 and 129.
    let off = |bytes: &[f64]| bytes.iter().map(|b| b - 117.0).collect::<WideNumbers>();
    let shifted = rounded_experts(
        [&x, &[1.0], &[1.2]],
        [&both, &off(&gates)],
        [&downs, &off(&scales)],
        [2, 2, 2],
        100.0,
        (22, false),
        ([0, 2], (117, 117)),
    );
    assert_eq!(shifted, give(&[1.0], &[1.2]));
    // A byte that is no scale has no value: 255, one that is not among the twelve above the shift,
    // and the 0 that is stored for either.
    for (byte, less) in [
        (255.0, 0),
        (130.0, 0),
        (117.0, 0),
        (0.0, 0),
        (0.0, 117),
        (13.0, 117),
    ] {
        assert!(
            std::panic::catch_unwind(|| scale_of(byte, less, 117)).is_err(),
            "{byte}, less by {less}"
        );
    }
    assert_eq!(
        [
            scale_of(118.0, 0, 117),
            scale_of(1.0, 117, 117),
            scale_of(129.0, 0, 117)
        ],
        [-9, -9, 2].map(|e| 2f64.powi(e))
    );
    let two: WideNumbers = inside(0.3)
        .iter()
        .zip(inside(1.2))
        .map(|(a, b)| a + 4.0 * b)
        .collect();
    near(&give(&[0.0, 1.0], &[0.3, 1.2]), &two);
    assert!(
        inside(0.3)
            != q(&rounded
                .iter()
                .map(|x| silu(*x) * x)
                .collect::<WideNumbers>())
            .iter()
            .map(|x| 0.3 * x)
            .collect::<WideNumbers>()
    );
    // The operator's: the exact scale, and the share after.
    let own = |share: f64| {
        rounded_experts(
            [&x, &[0.0], &[share]],
            [&both, &gates],
            [&downs, &scales],
            [2, 2, 2],
            100.0,
            (22, true),
            ([0, 2], (0, 117)),
        )
    };
    let act: WideNumbers = rounded.iter().map(|x| silu(*x) * x).collect();
    let (small, coded) = (1e-30, quant_exact(&act, 2));
    near(
        &own(0.3),
        &coded.iter().map(|x| 0.3 * x).collect::<WideNumbers>(),
    );
    let after = own(small);
    assert!(
        after
            .iter()
            .zip(&coded)
            .all(|(a, x)| (a - small * x).abs() <= 1e-12 * a.abs()),
        "{after:?}"
    );
    let before = quant_exact(&act.iter().map(|a| small * a).collect::<WideNumbers>(), 2);
    assert!(
        (before[0] - after[0]).abs() > 1e-3 * after[0],
        "{before:?} and {after:?}: the side is not seen"
    );
}
