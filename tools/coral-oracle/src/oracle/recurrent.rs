//! **The exact values of the layers that carry a state from step to step**: the short convolution
//! over a channel's last inputs, one step of the gated delta rule, and the sigmoid gate that the
//! same model uses. Both follow the model authors' code (transformers, `modeling_qwen3_next.py`:
//! `causal_conv1d_update`, `torch_recurrent_gated_delta_rule`), not a kernel's.
//!
//! Each value has its error bound. Every product, quotient, root and `exp` counts one `U` (`exp`
//! two), each sum of `n` terms `n U` of the sum of their absolute values. The bounds are sums of
//! absolute values, so a cancellation is covered.
use super::sum::{fsum, TINY, U};
use super::{Term, Value};
use crate::judge::stored::Elem;
use crate::policy::MOVED_SHARE;

#[path = "recurrent_moved.rs"]
pub mod moved;

/// The share of itself by which each input of the convolution may move.
pub const CONV_SHARE: f64 = MOVED_SHARE;
/// The share of the largest number of a head's matrix by which each number of a state that is read
/// may move.
pub const READ_SHARE: f64 = MOVED_SHARE;
/// The share of itself by which a sigmoid's gate may move.
pub const GATE_SHARE: f64 = MOVED_SHARE;

/// `ln(1 + e^x)`, within `4 U` of itself, for every `x`.
pub fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `1 / (1 + e^-x)`, within `5 U` of itself.
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// **The sizes of one step's operands.** Each key head serves `v_heads / heads` value heads in a
/// row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepSizes {
    /// Key heads, of the queries and the keys.
    pub heads: usize,
    /// Value heads, each with a state of its own.
    pub v_heads: usize,
    /// A key's width.
    pub k: usize,
    /// A value's width.
    pub v: usize,
}

/// **What one row brings to its step**: the queries, keys and values side by side, and a value
/// head's two gates.
#[derive(Clone, Copy, Debug)]
pub struct DeltaItem<'a> {
    /// `heads` queries of `k`, `heads` keys of `k`, `v_heads` values of `v`.
    pub qkv: &'a [f64],
    /// How much of the new value goes in, before the sigmoid: one a value head.
    pub beta: &'a [f64],
    /// How much is forgotten, before the bias and the softplus: one a value head.
    pub alpha: &'a [f64],
}

/// `x` over its length, the root of its squares and epsilon: each entry within 6 U of itself.
fn unit(x: &[f64], (num, den): (u64, u64)) -> Vec<f64> {
    let (ss, _) = fsum(x.iter().map(|a| a * a));
    let root = (ss + num as f64 / den as f64).sqrt();
    x.iter().map(|a| a / root).collect()
}

/// A sum of `k` products, each factor within 8 U: the sum of their absolute values times this.
fn summed(k: usize) -> f64 {
    (k as f64 + 20.0) * U
}

impl StepSizes {
    /// The numbers of one value head's matrix.
    pub fn matrix(&self) -> usize {
        self.v * self.k
    }

    /// The numbers of a row's queries, keys and values.
    pub fn row_len(&self) -> usize {
        2 * self.heads * self.k + self.v_heads * self.v
    }

    /// Value head `hv`'s query, or its key, both of length 1.
    pub fn of_head(&self, qkv: &[f64], hv: usize, key: bool, eps: (u64, u64)) -> Vec<f64> {
        let head = hv / (self.v_heads / self.heads) + if key { self.heads } else { 0 };
        unit(&qkv[head * self.k..][..self.k], eps)
    }

    /// Whether a state of `state` numbers, the row and the gates' `a_log` and `dt_bias` fit a step
    /// of these sizes.
    ///
    /// # Errors
    /// What does not.
    pub fn fits(
        &self,
        state: usize,
        row: &DeltaItem<'_>,
        (a_log, dt_bias): (&[f64], &[f64]),
        eps: (u64, u64),
    ) -> Result<(), String> {
        let n = self.v_heads;
        let got = [
            state,
            row.qkv.len(),
            row.beta.len(),
            row.alpha.len(),
            a_log.len(),
            dt_bias.len(),
        ];
        self.check(&got, &[n * self.matrix(), self.row_len(), n, n, n, n], eps)
    }

    /// The sizes of a step of one value head with its own key head.
    pub fn one_head(&self) -> StepSizes {
        StepSizes {
            heads: 1,
            v_heads: 1,
            ..*self
        }
    }

    /// The queries, keys and values of `qkv` that value head `hv` reads: a row of
    /// [`StepSizes::one_head`].
    pub fn qkv_of_head(&self, qkv: &[f64], hv: usize) -> Vec<f64> {
        let head = hv / (self.v_heads / self.heads);
        let [query, key] = [head, self.heads + head].map(|at| &qkv[at * self.k..][..self.k]);
        [
            query,
            key,
            &qkv[2 * self.heads * self.k + hv * self.v..][..self.v],
        ]
        .concat()
    }

    /// Sizes that no step has, or operands of another length than `want`.
    fn check(&self, got: &[usize], want: &[usize], eps: (u64, u64)) -> Result<(), String> {
        let StepSizes {
            heads,
            v_heads,
            k,
            v,
        } = *self;
        if [heads, v_heads, k, v].contains(&0)
            || !v_heads.is_multiple_of(heads)
            || eps.0 == 0
            || eps.1 == 0
        {
            return Err(format!(
                "a gated delta step of {self:?}, epsilon {} / {}",
                eps.0, eps.1
            ));
        }
        if got != want {
            return Err(format!(
                "a gated delta step of {self:?} takes operands of {want:?} values, not {got:?}"
            ));
        }
        Ok(())
    }
}

/// **One gated delta step of one request**: the new state. `state` is `v_heads` matrices, each `v`
/// rows of `k`, the order in which vLLM's kernels store it; the authors' tensors hold it by key,
/// then value.
///
/// With `q`, `k` of key head `h heads / v_heads`, both divided by `sqrt(|x|^2 + eps)`, and `q` by
/// `sqrt(k's width)` too:
///
/// ```text
/// S1  = S exp(-exp(a_log) softplus(alpha + dt_bias))
/// S'  = S1 + sigmoid(beta) (v - S1 k) k^T
/// out = S' q                                          ([`gated_delta_read`])
/// ```
///
/// # Errors
/// Operands that do not fit `h`, heads that do not divide, or an epsilon of 0.
pub fn gated_delta(
    state: &[f64],
    row: &DeltaItem<'_>,
    a_log: &[f64],
    dt_bias: &[f64],
    h: StepSizes,
    eps: (u64, u64),
) -> Result<Value, String> {
    let StepSizes {
        heads,
        v_heads,
        k,
        v,
    } = h;
    h.fits(state.len(), row, (a_log, dt_bias), eps)?;
    let values = &row.qkv[2 * heads * k..];
    let mut new = Value::of(
        Vec::with_capacity(state.len()),
        Vec::with_capacity(state.len()),
    );
    for hv in 0..v_heads {
        let key = h.of_head(row.qkv, hv, true, eps);
        let x = row.alpha[hv] + dt_bias[hv];
        let g = -a_log[hv].exp() * softplus(x);
        let (gate, take) = (g.exp(), sigmoid(row.beta[hv]));
        // The sum `x` is off by `U |x|`, and a softplus moves by no more than its own value times
        // that: its slope is under its value. So the exponent is within `(10 + |x|) U` of itself,
        // and the gate within that times `|g|`.
        let forgot = ((10.0 + x.abs()) * g.abs() + 4.0) * U;
        for e in 0..v {
            let old: Vec<f64> = state[(hv * v + e) * k..][..k]
                .iter()
                .map(|s| s * gate)
                .collect();
            let held: f64 = old.iter().zip(&key).map(|(s, x)| (s * x).abs()).sum();
            let (kept, _) = fsum(old.iter().zip(&key).map(|(s, x)| s * x));
            let given = values[hv * v + e];
            let delta = take * (given - kept);
            let delta_off = take * (held * (summed(k) + forgot) + (given.abs() + held) * 10.0 * U);
            for (old, key) in old.iter().zip(&key) {
                let s = old + delta * key;
                new.values.push(s);
                new.bounds.push(
                    old.abs() * forgot
                        + delta_off * key.abs()
                        + (delta * key).abs() * 10.0 * U
                        + s.abs() * U
                        + TINY,
                );
            }
        }
    }
    Ok(new)
}

/// **The read of a state** (`coral/gated-delta-read`): each row of a value head's matrix times the
/// head's query, over the root of its width. `state` is the state after the token.
///
/// # Errors
/// As [`gated_delta`].
pub fn gated_delta_read(
    state: &Term<'_>,
    qkv: &[f64],
    h: StepSizes,
    eps: (u64, u64),
) -> Result<Value, String> {
    let mut out = Value::of(vec![], vec![]);
    each_read(state.values, qkv, h, eps, |at, row, q| {
        let reach: f64 = row.iter().zip(q).map(|(s, q)| (s * q).abs()).sum();
        let off: f64 = q
            .iter()
            .enumerate()
            .map(|(i, q)| state.bound(at + i) * q.abs())
            .sum();
        out.values
            .push(fsum(row.iter().zip(q).map(|(s, q)| s * q)).0);
        out.bounds
            .push(off * (1.0 + summed(h.k)) + reach * summed(h.k) + TINY);
    })?;
    Ok(out)
}

/// **How far a read may move** when every number of the state moves by [`READ_SHARE`] of the
/// largest one of its head's matrix.
///
/// # Errors
/// As [`gated_delta`].
pub fn read_slack(
    state: &[f64],
    qkv: &[f64],
    h: StepSizes,
    eps: (u64, u64),
) -> Result<Vec<f64>, String> {
    let most: Vec<f64> = state
        .chunks(h.matrix().max(1))
        .map(|m| m.iter().fold(0.0, |m, x| x.abs().max(m)))
        .collect();
    let mut out = Vec::new();
    each_read(state, qkv, h, eps, |at, _, q| {
        out.push(READ_SHARE * most[at / h.matrix()] * q.iter().map(|q| q.abs()).sum::<f64>());
    })?;
    Ok(out)
}

/// The rows of a run that a prompt's kernel takes as one square, the last square's fewer.
pub const SQUARE: usize = 64;

/// **What a prompt's kernel may be off by for its square**, for one value head of one run
/// ([`square_room`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SquareRoom {
    /// One number for each entry of each row's read, the rows of the run one behind the other. It
    /// is how far a read may be from that of the exact state. A read held against the state that
    /// the kernel itself left needs none: both come from the same rounded numbers.
    pub reads: Vec<f64>,
    /// One number for each of the head's matrix after the last token.
    pub state: Vec<f64>,
}

/// `x` rounded to the nearest number of bf16 is off by no more. 0 is held exactly.
fn half_unit(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        Elem::Bf16.ulp(x) / 2.0
    }
}

/// **An error that a row left in the state**: up to `most[e]` times `along` in row `e` of the
/// matrix, with either sign.
struct Left {
    along: Vec<f64>,
    most: Vec<f64>,
}

/// An error whose direction is shorter is carried on by its length alone ([`Carried::rest`]).
const SHORT: f64 = 1.0 / 65536.0;

/// The errors that the squares before have left in one head's matrix.
struct Carried {
    left: Vec<Left>,
    /// Beside them, for each row of the matrix, how long an error may be whose direction is not
    /// kept.
    rest: Vec<f64>,
}

impl Carried {
    /// What they may add up to in each row of the matrix, read with `by`.
    fn read(&self, by: &[f64]) -> Vec<f64> {
        let length = dot(by, by).sqrt();
        let mut all: Vec<f64> = self.rest.iter().map(|x| length * x).collect();
        for Left { along, most } in &self.left {
            let share = dot(along, by).abs();
            all.iter_mut()
                .zip(most)
                .for_each(|(all, most)| *all += share * most);
        }
        all
    }

    /// What a token leaves of them: a row of the state goes to itself times
    /// `keep (1 - write key key^T)`, and so does its error. That never makes one longer, for a key
    /// has a length of at most 1.
    fn pass(&mut self, keep: f64, write: f64, key: &[f64]) {
        self.rest.iter_mut().for_each(|x| *x *= keep);
        for Left { along, .. } in &mut self.left {
            let by = write * dot(along, key);
            along
                .iter_mut()
                .zip(key)
                .for_each(|(x, key)| *x = keep * (*x - by * key));
        }
        let rest = &mut self.rest;
        self.left.retain(|Left { along, most }| {
            let length = dot(along, along).sqrt();
            let kept = length >= SHORT;
            if !kept {
                rest.iter_mut()
                    .zip(most)
                    .for_each(|(rest, most)| *rest += length * most);
            }
            kept
        });
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// **The room for a square of [`SQUARE`] rows that is held in 16 bits**: value head `hv` of the run
/// `rows`, from its matrix `old`.
///
/// The kernels of a prompt take such a square of rows at once. With `f(s, t)` the forgetting
/// between two of them, they work out
///
/// ```text
/// G     = (1 + [write(s) f(s, t) k(s) k(t)], t < s)^-1 [write]        in bf16
/// new   = G (v - f(0, .) S k)                                         what each row adds along its key
/// out_t = f(0, t) S q + sum over s <= t of f(t, s) (q(t) k(s)) new(s)
/// ```
///
/// Each number of `G` may be off by half a unit of bf16, so `new(s)` by the sizes of what those
/// half units take of the bracket. In rows that are much alike these all go one way, and then a
/// right kernel is further off than one token's rule lets it be. **The room is that sum of sizes
/// and no more**: it holds whatever the signs are, and is small where the rows differ or a head
/// forgets fast.
///
/// The state that a square leaves is off too: by the error of `new(s)` along the key of row `s`.
/// The next square starts from it. What it works out with the right `G` is what its tokens' own
/// steps give, so each of them leaves `f (1 - write k k^T)` times the error, and a read takes its
/// product with the query. And the half units of the next square act on that error as they do on
/// the values, since it stands in the bracket.
///
/// # Errors
/// As [`gated_delta`].
pub fn square_room(
    old: Option<&[f64]>,
    rows: &[DeltaItem<'_>],
    (a_log, dt_bias): (f64, f64),
    (h, hv): (StepSizes, usize),
    eps: (u64, u64),
) -> Result<SquareRoom, String> {
    let StepSizes {
        heads,
        v_heads,
        k,
        v,
    } = h;
    let mut state = old.map_or_else(|| vec![0.0; h.matrix()], <[f64]>::to_vec);
    if hv >= v_heads {
        return Err(format!("value head {hv} of {v_heads}"));
    }
    for row in rows {
        let got = [state.len(), row.qkv.len(), row.beta.len(), row.alpha.len()];
        h.check(&got, &[h.matrix(), h.row_len(), v_heads, v_heads], eps)?;
    }
    let mut carried = Carried {
        left: Vec::new(),
        rest: vec![0.0; v],
    };
    let mut reads = Vec::with_capacity(rows.len() * v);
    let add =
        |to: &mut [f64], by: f64, x: &[f64]| to.iter_mut().zip(x).for_each(|(to, x)| *to += by * x);
    for square in rows.chunks(SQUARE) {
        let n = square.len();
        let keys: Vec<_> = square
            .iter()
            .map(|r| h.of_head(r.qkv, hv, true, eps))
            .collect();
        let write: Vec<_> = square.iter().map(|r| sigmoid(r.beta[hv])).collect();
        let keep: Vec<_> = square
            .iter()
            .map(|r| -a_log.exp() * softplus(r.alpha[hv] + dt_bias))
            .collect();
        // The logarithm of what is left of the state after each row.
        let kept: Vec<f64> = keep
            .iter()
            .scan(0.0, |sum, x| {
                *sum += x;
                Some(*sum)
            })
            .collect();
        // Summed over the rows between and not taken as a difference: behind a very large gate that
        // would lose the later rows' own.
        let faded = |s: usize, t: usize| keep[t + 1..=s].iter().sum::<f64>().exp();
        // What stands in the bracket of each row, and how large the error may be that stands there
        // too.
        let given = |t: usize| -> (Vec<f64>, Vec<f64>) {
            let (key, by) = (&keys[t], kept[t].exp());
            let values = &square[t].qkv[2 * heads * k + hv * v..][..v];
            let left = values
                .iter()
                .zip(state.chunks(k))
                .map(|(x, s)| x - by * dot(s, key));
            (
                left.collect(),
                carried.read(key).iter().map(|x| by * x).collect(),
            )
        };
        let given: Vec<_> = (0..n).map(given).collect();
        // The inverse, a row after the rows above it.
        let mut inverse: Vec<Vec<f64>> = Vec::with_capacity(n);
        for s in 0..n {
            let mut row = vec![0.0; n];
            for (t, above) in inverse.iter().enumerate() {
                add(
                    &mut row,
                    -write[s] * faded(s, t) * dot(&keys[s], &keys[t]),
                    above,
                );
            }
            row[s] = 1.0;
            inverse.push(row);
        }
        // What each row adds along its key, and by how much that may be off.
        let (mut new, mut off) = (vec![vec![0.0; v]; n], vec![vec![0.0; v]; n]);
        for s in 0..n {
            for (t, (left, error)) in given.iter().enumerate().take(s + 1) {
                let by = inverse[s][t] * write[t];
                let half = half_unit(by);
                add(&mut new[s], by, left);
                let sizes = off[s].iter_mut().zip(left.iter().zip(error));
                sizes.for_each(|(off, (left, error))| *off += half * (left.abs() + error));
            }
        }
        for t in 0..n {
            let query: Vec<f64> = h
                .of_head(square[t].qkv, hv, false, eps)
                .iter()
                .map(|x| x / (k as f64).sqrt())
                .collect();
            carried.pass(keep[t].exp(), write[t], &keys[t]);
            let mut room = carried.read(&query);
            for (s, off) in off[..=t].iter().enumerate() {
                add(&mut room, faded(t, s) * dot(&query, &keys[s]).abs(), off);
            }
            reads.append(&mut room);
        }
        state.iter_mut().for_each(|x| *x *= kept[n - 1].exp());
        for (s, (key, most)) in keys.iter().zip(off).enumerate() {
            let by = faded(n - 1, s);
            for (row, new) in state.chunks_mut(k).zip(&new[s]) {
                add(row, by * new, key);
            }
            carried.left.push(Left {
                along: key.iter().map(|x| by * x).collect(),
                most,
            });
        }
    }
    // Each number of the matrix is a read with a query that is 1 there and 0 elsewhere.
    let mut left = vec![0.0; h.matrix()];
    for (row, (all, rest)) in left.chunks_mut(k).zip(&carried.rest).enumerate() {
        all.fill(*rest);
        for Left { along, most } in &carried.left {
            all.iter_mut()
                .zip(along)
                .for_each(|(all, along)| *all += along.abs() * most[row]);
        }
    }
    Ok(SquareRoom { reads, state: left })
}

/// Calls `f` with each row of the state, its place, and the query it is read with.
fn each_read(
    state: &[f64],
    qkv: &[f64],
    h: StepSizes,
    eps: (u64, u64),
    mut f: impl FnMut(usize, &[f64], &[f64]),
) -> Result<(), String> {
    h.check(
        &[state.len(), qkv.len()],
        &[h.v_heads * h.matrix(), h.row_len()],
        eps,
    )?;
    let scale = (h.k as f64).sqrt();
    for hv in 0..h.v_heads {
        let q: Vec<f64> = h
            .of_head(qkv, hv, false, eps)
            .iter()
            .map(|x| x / scale)
            .collect();
        for e in 0..h.v {
            let at = (hv * h.v + e) * h.k;
            f(at, &state[at..at + h.k], &q);
        }
    }
    Ok(())
}

/// **At most how steep `silu` is at any place up to `top`**: under 1.1 everywhere. At `y <= 0` its
/// slope is `s (1 + y (1 - s))` with `s` its sigmoid, at most `e^y (1 - y)`, which falls towards 0
/// the lower `y` is. So a sum far below 0 may be off by more than its result.
fn max_silu_slope(top: f64) -> f64 {
    if top < 0.0 {
        (top.exp() * (1.0 - top)).min(1.1)
    } else {
        1.1
    }
}

/// **One step of the short convolution** (`coral/conv-step`): for each channel
/// `silu(w_0 h_0 + .. + w_taps h_taps)`, where `h` are its last `taps + 1` inputs, the oldest
/// first. `old` holds the `taps` input rows before this one, the oldest first; `x` is the row, a
/// number a channel; `w` holds the weights channel by channel.
///
/// # Errors
/// Operands that do not fit the sizes.
pub fn conv_step(
    old: &[f64],
    x: &[f64],
    w: &[f64],
    (dim, taps): (usize, usize),
) -> Result<Value, String> {
    let mut out = Value::of(Vec::with_capacity(dim), Vec::with_capacity(dim));
    for terms in products(old, x, w, (dim, taps))?.chunks(taps + 1) {
        let (y, exact) = fsum(terms.iter().copied());
        let s = sigmoid(y);
        let summed = if exact { 0.0 } else { U * y.abs() };
        out.values.push(y * s);
        out.bounds
            .push(max_silu_slope(y + summed) * summed + 8.0 * U * (y * s).abs() + TINY);
    }
    Ok(out)
}

/// The products of each channel's inputs and weights, `taps + 1` a channel, the oldest input's
/// first.
fn products(
    old: &[f64],
    x: &[f64],
    w: &[f64],
    (dim, taps): (usize, usize),
) -> Result<Vec<f64>, String> {
    let all = inputs(old, x, (dim, taps))?;
    if w.len() != dim * (taps + 1) {
        return Err(format!(
            "{} weights for {dim} channels of {}",
            w.len(),
            taps + 1
        ));
    }
    Ok((0..dim)
        .flat_map(|c| (0..=taps).map(move |i| (c, i)))
        .map(|(c, i)| all[i * dim + c] * w[c * (taps + 1) + i])
        .collect())
}

/// Where `silu` is smallest. It falls before and rises after.
const LEAST: f64 = -1.278_464_542_761_074;

/// **How far a channel's result may move, down and up**, when each of its inputs moves by
/// [`CONV_SHARE`] of itself. Its sum then takes every value within that share of its products'
/// absolute values, and the result every value between the least and the largest `silu` there. Near
/// the least value the way down is short however far the way up is.
///
/// # Errors
/// As [`conv_step`].
pub fn conv_ends(
    old: &[f64],
    x: &[f64],
    w: &[f64],
    sizes: (usize, usize),
) -> Result<Vec<[f64; 2]>, String> {
    let silu = |y: f64| y * sigmoid(y);
    let room = |terms: &[f64]| {
        let (y, _) = fsum(terms.iter().copied());
        let d = CONV_SHARE * terms.iter().map(|t| t.abs()).sum::<f64>();
        let (a, b, at) = (silu(y - d), silu(y + d), silu(y));
        let least = if (y - d..=y + d).contains(&LEAST) {
            silu(LEAST)
        } else {
            a.min(b)
        };
        [at - least, a.max(b) - at].map(|x| x.max(0.0))
    };
    Ok(products(old, x, w, sizes)?
        .chunks(sizes.1 + 1)
        .map(room)
        .collect())
}

/// The nearer of a channel's [`conv_ends`]: as far as its result may move whichever way it goes.
///
/// # Errors
/// As [`conv_step`].
pub fn conv_slack(
    old: &[f64],
    x: &[f64],
    w: &[f64],
    sizes: (usize, usize),
) -> Result<Vec<f64>, String> {
    Ok(conv_ends(old, x, w, sizes)?
        .into_iter()
        .map(|[down, up]| down.min(up))
        .collect())
}

/// **What the convolution keeps** (`coral/conv-shift`): the rows without the oldest, and `x` last,
/// bit for bit.
///
/// # Errors
/// As [`conv_step`].
pub fn conv_shift(old: &[f64], x: &[f64], (dim, taps): (usize, usize)) -> Result<Value, String> {
    Ok(Value::exact(inputs(old, x, (dim, taps))?.split_off(dim)))
}

/// The kept rows, then `x`.
fn inputs(old: &[f64], x: &[f64], (dim, taps): (usize, usize)) -> Result<Vec<f64>, String> {
    if taps == 0 || old.len() != dim * taps || x.len() != dim {
        return Err(format!(
            "{} kept inputs and {} new ones: {dim} channels, {taps} taps",
            old.len(),
            x.len()
        ));
    }
    Ok([old, x].concat())
}

/// **The sigmoid gate** (`coral/gated-sigmoid`): `sigmoid(gate[g]) up[g each + e]`, each gate for
/// `each` numbers in a row.
///
/// # Errors
/// Rows that do not fit each other.
pub fn gated_sigmoid(gate: &[f64], up: &[f64], each: usize) -> Result<Value, String> {
    if each == 0 || up.len() != gate.len() * each {
        return Err(format!(
            "{} gates of {each} numbers over {}",
            gate.len(),
            up.len()
        ));
    }
    let values: Vec<f64> = up
        .chunks(each)
        .zip(gate)
        .flat_map(|(u, g)| u.iter().map(move |u| u * sigmoid(*g)))
        .collect();
    // Where the sigmoid underflows it is off by the smallest number, times `up`.
    let bounds = values
        .iter()
        .zip(up)
        .map(|(v, u)| 8.0 * U * v.abs() + TINY * (1.0 + u.abs()))
        .collect();
    Ok(Value::of(values, bounds))
}

/// **The gated values `y` over a gate and numbers that are known within their bounds.** For a gate
/// `g` within `b` the sigmoid lies within `sigmoid(g) (e^b - 1)`: its slope is at most itself, so
/// between two gates it grows by `e^b` at most. One that underflows is taken as the smallest number
/// more. Of exact operands it is `y`.
pub fn carried(mut y: Value, gate: Term<'_>, up: Term<'_>, each: usize) -> Value {
    if gate.is_exact() && up.is_exact() {
        return y;
    }
    for (i, bound) in y.bounds.iter_mut().enumerate() {
        let (at, b) = (sigmoid(gate.values[i / each]) + TINY, gate.bound(i / each));
        let more = at * (up.values[i].abs() * b.exp_m1() + up.bound(i) * b.exp());
        *bound += more * (1.0 + 32.0 * U) + 4.0 * TINY;
    }
    y
}

/// **The gates as a kernel has them that keeps them in bf16**: each rounded once, where that moves
/// it by no more than [`GATE_SHARE`] of itself. The operator allows these gates, and one of them
/// explains a whole row.
pub fn rounded_gates(gate: &[f64]) -> Vec<f64> {
    let round = |g: &f64| {
        let near = Elem::Bf16.round(*g);
        Some(near)
            .filter(|near| (near - g).abs() <= GATE_SHARE * g.abs())
            .unwrap_or(*g)
    };
    gate.iter().map(round).collect()
}

/// **How far a gated value may move** when its gate moves by [`GATE_SHARE`] of itself. The sigmoid
/// rises everywhere, so the ends of the gate's range are the ends of the result's: the nearer of
/// the two counts, less what this arithmetic may be off by.
///
/// 0 where a gate serves more than one value: one moved gate has to explain all of them, and the
/// judge looks at each value alone. So it is stricter there than the operator.
///
/// # Errors
/// As [`gated_sigmoid`].
pub fn gate_slack(gate: &[f64], up: &[f64], each: usize) -> Result<Vec<f64>, String> {
    let _ = gated_sigmoid(gate, up, each)?;
    let room = |g: f64| {
        let (d, at) = (GATE_SHARE * g.abs(), sigmoid(g));
        ((sigmoid(g + d) - at).min(at - sigmoid(g - d)) - 16.0 * U * at).max(0.0)
    };
    if each > 1 {
        return Ok(vec![0.0; up.len()]);
    }
    Ok(up
        .iter()
        .zip(gate)
        .map(|(u, g)| u.abs() * room(*g))
        .collect())
}

#[cfg(test)]
#[path = "recurrent_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "recurrent_tail_tests.rs"]
mod tail_tests;
