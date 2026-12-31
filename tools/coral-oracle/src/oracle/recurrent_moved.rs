//! **How far one step of the gated delta rule moves where its queries, keys and values do**: a
//! kernel that has the convolution before the rule in one text keeps those numbers to itself, and
//! they are known to a bound alone. Each bound holds for every move within `moved`, not to the
//! first order only.
use super::{sigmoid, softplus, DeltaItem, StepSizes};

/// How far each entry of `x` over its length may move where `x` does: `one` is that quotient, and
/// `root` the length with its epsilon.
///
/// `| |x + d| - |x| |` is `|2 x d + d^2|` over the two lengths' sum, and no more than `|d|`. An
/// entry of a vector of length 1 moves by at most 2.
fn unit_moves(x: &[f64], one: &[f64], root: f64, moved: &[f64]) -> Vec<f64> {
    let square: f64 = moved.iter().map(|m| m * m).sum();
    let along: f64 = x.iter().zip(moved).map(|(x, m)| x.abs() * m).sum();
    let most = square.sqrt();
    if most >= root {
        return vec![2.0; x.len()];
    }
    let longer = ((2.0 * along + square) / (2.0 * root - most)).min(most);
    let least = root - longer;
    let entry = |(one, m): (&f64, &f64)| ((m + one.abs() * longer) / least).min(2.0);
    one.iter().zip(moved).map(entry).collect()
}

/// Of value head `hv` its key or query of length 1, and how far each entry may move.
fn head_moves(
    (h, hv, key): (StepSizes, usize, bool),
    (qkv, moved): (&[f64], &[f64]),
    eps: (u64, u64),
) -> (Vec<f64>, Vec<f64>) {
    let head = hv / (h.v_heads / h.heads) + if key { h.heads } else { 0 };
    let at = head * h.k..(head + 1) * h.k;
    let (x, one) = (&qkv[at.clone()], h.of_head(qkv, hv, key, eps));
    let root = (x.iter().map(|a| a * a).sum::<f64>() + eps.0 as f64 / eps.1 as f64).sqrt();
    let moves = unit_moves(x, &one, root, &moved[at]);
    (one, moves)
}

/// Refuses moves of another number than the row has.
fn as_many(moved: &[f64], row: usize) -> Result<(), String> {
    if moved.len() == row {
        Ok(())
    } else {
        Err(format!("{} moves of a row of {row} numbers", moved.len()))
    }
}

/// **How far each number of the new state may move** where number `i` of the row's queries, keys
/// and values moves by `moved[i]`: with `d` the value less what the state has of its key, and `u`
/// the move of the key, a row of the matrix moves by `write (|dv| + |S1| u)` along the key and by
/// `write |d|` along its move.
///
/// # Errors
/// As [`super::gated_delta`], and another number of moves.
pub fn delta_moves(
    state: &[f64],
    row: &DeltaItem<'_>,
    (a_log, dt_bias): (&[f64], &[f64]),
    h: StepSizes,
    eps: (u64, u64),
    moved: &[f64],
) -> Result<Vec<f64>, String> {
    h.fits(state.len(), row, (a_log, dt_bias), eps)?;
    as_many(moved, h.row_len())?;
    let values = 2 * h.heads * h.k;
    let mut out = Vec::with_capacity(state.len());
    for hv in 0..h.v_heads {
        let (key, off) = head_moves((h, hv, true), (row.qkv, moved), eps);
        let keep = (-a_log[hv].exp() * softplus(row.alpha[hv] + dt_bias[hv])).exp();
        let write = sigmoid(row.beta[hv]);
        for e in 0..h.v {
            let old = &state[(hv * h.v + e) * h.k..][..h.k];
            let kept: f64 = old.iter().zip(&key).map(|(s, x)| s * keep * x).sum();
            let kept_moves: f64 = old
                .iter()
                .zip(&off)
                .map(|(s, u)| (s * keep).abs() * u)
                .sum();
            let at = values + hv * h.v + e;
            let added = write * (row.qkv[at] - kept).abs();
            let added_moves = write * (moved[at] + kept_moves);
            let entry = |(key, off): (&f64, &f64)| added_moves * (key.abs() + off) + added * off;
            out.extend(key.iter().zip(&off).map(entry));
        }
    }
    Ok(out)
}

/// **How far each number that is read may move** where the state's do by `state_moved` and the
/// row's by `moved` (`None`: they stay).
///
/// # Errors
/// As [`super::gated_delta_read`], and another number of moves.
pub fn read_moves(
    (state, state_moved): (&[f64], Option<&[f64]>),
    (qkv, moved): (&[f64], Option<&[f64]>),
    h: StepSizes,
    eps: (u64, u64),
) -> Result<Vec<f64>, String> {
    h.check(
        &[state.len(), qkv.len()],
        &[h.v_heads * h.matrix(), h.row_len()],
        eps,
    )?;
    let stays = vec![0.0; qkv.len()];
    let moved = moved.unwrap_or(&stays);
    as_many(moved, h.row_len())?;
    if let Some(moved) = state_moved {
        as_many(moved, state.len())?;
    }
    let scale = (h.k as f64).sqrt();
    let mut out = Vec::with_capacity(h.v_heads * h.v);
    for hv in 0..h.v_heads {
        let (query, off) = head_moves((h, hv, false), (qkv, moved), eps);
        for e in 0..h.v {
            let at = (hv * h.v + e) * h.k;
            let of_state = |i: usize| state_moved.map_or(0.0, |m| m[at + i]);
            let all = query.iter().zip(&off).enumerate();
            let one = |(i, (q, u)): (usize, (&f64, &f64))| {
                state[at + i].abs() * u + of_state(i) * (q.abs() + u)
            };
            out.push(all.map(one).sum::<f64>() / scale);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{gated_delta, gated_delta_read};
    use super::*;

    const H: StepSizes = StepSizes {
        heads: 2,
        v_heads: 4,
        k: 8,
        v: 6,
    };
    const EPS: (u64, u64) = (1, 1_000_000);

    /// Made numbers from -1 to 1.
    fn made(seed: u64, n: usize) -> Vec<f64> {
        let mut z = seed;
        let one = |_| {
            z = z
                .wrapping_mul(0x5851_F42D_4C95_7F2D)
                .wrapping_add(0x1405_7B7E_F767_814F);
            ((z >> 33) as f64) / f64::from(1u32 << 30) - 1.0
        };
        (0..n).map(one).collect()
    }

    /// The state after a row and its read, for the row's numbers moved by `by`, each to one side or
    /// the other.
    fn ran(state: &[f64], qkv: &[f64], by: &[f64], signs: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let gates = made(5, 4 * H.v_heads);
        let gate = |i: usize| &gates[i * H.v_heads..][..H.v_heads];
        let moved: Vec<f64> = (0..qkv.len()).map(|i| qkv[i] + by[i] * signs[i]).collect();
        let row = DeltaItem {
            qkv: &moved,
            beta: gate(0),
            alpha: gate(1),
        };
        let new = gated_delta(state, &row, gate(2), gate(3), H, EPS).expect("a step");
        let read = gated_delta_read(&new.operand(), &moved, H, EPS).expect("a read");
        (new.values, read.values)
    }

    /// **No move within the bound is farther than what is said, and what is said is no more than
    /// some moves need**: from a 4,096th of each number to its half.
    #[test]
    fn no_row_within_its_bound_moves_the_step_farther() {
        for (seed, share) in [
            (1u64, 1.0 / 4096.0),
            (2, 1.0 / 256.0),
            (3, 1.0 / 16.0),
            (4, 0.5),
        ] {
            let state = made(seed, H.v_heads * H.matrix());
            let qkv = made(seed + 100, H.row_len());
            let by: Vec<f64> = qkv.iter().map(|x| x.abs() * share).collect();
            let none = vec![0.0; qkv.len()];
            let (new, read) = ran(&state, &qkv, &none, &none);
            let gates = made(5, 4 * H.v_heads);
            let gate = |i: usize| &gates[i * H.v_heads..][..H.v_heads];
            let row = DeltaItem {
                qkv: &qkv,
                beta: gate(0),
                alpha: gate(1),
            };
            let laws = (gate(2), gate(3));
            let said = delta_moves(&state, &row, laws, H, EPS, &by).expect("moves");
            let reads = read_moves((&new, Some(&said)), (&qkv, Some(&by)), H, EPS).expect("moves");
            let (mut most, mut most_read) = (0.0f64, 0.0f64);
            for trial in 0..200u64 {
                let signs: Vec<f64> = made(1000 * seed + trial, qkv.len())
                    .iter()
                    .map(|x| if trial % 2 == 0 { x.signum() } else { *x })
                    .collect();
                let (new_now, read_now) = ran(&state, &qkv, &by, &signs);
                for (i, off) in said.iter().enumerate() {
                    let moved = (new_now[i] - new[i]).abs();
                    assert!(
                        moved <= off * (1.0 + 1e-9),
                        "{share}: state {i}: {moved} for {off}"
                    );
                    most = most.max(moved / off);
                }
                for (i, off) in reads.iter().enumerate() {
                    let moved = (read_now[i] - read[i]).abs();
                    assert!(
                        moved <= off * (1.0 + 1e-9),
                        "{share}: read {i}: {moved} for {off}"
                    );
                    most_read = most_read.max(moved / off);
                }
            }
            assert!(
                most > 0.2 && most_read > 0.05,
                "{share}: {most} and {most_read} of what is said"
            );
        }
    }

    /// What stays moves nothing, and a row of another length is refused.
    #[test]
    fn a_row_that_stays_moves_nothing() {
        let state = made(7, H.v_heads * H.matrix());
        let qkv = made(8, H.row_len());
        let zeros = vec![0.0; qkv.len()];
        let g = vec![0.5; H.v_heads];
        let row = DeltaItem {
            qkv: &qkv,
            beta: &g,
            alpha: &g,
        };
        let moves = |of: &[f64]| delta_moves(&state, &row, (&g, &g), H, EPS, of);
        assert!(moves(&zeros).expect("moves").iter().all(|x| *x == 0.0));
        assert!(moves(&zeros[1..]).is_err());
        let reads = |of: Option<&[f64]>| read_moves((&state, None), (&qkv, of), H, EPS);
        assert!(reads(None).expect("moves").iter().all(|x| *x == 0.0));
        assert!(reads(Some(&zeros[1..])).is_err());
    }
}
