//! One step of the gated delta rule in f32, for one row of each of several requests. A request keeps a matrix for each value
//! head, `v` rows of `k` numbers, in a row of a store. The step reads row `from[r]`, forgets by the head's gate, moves the matrix
//! towards the row's value, writes it to row `to[r]`, and reads the new matrix with the query.
//!
//! A request without a state (`started[r]` is 0) starts from zeros and its row `from[r]` is not read. A request whose `to[r]` is 0 is no
//! request: row 0 belongs to nobody, and nothing is written for it.
use super::words::{cell, floats, number, store, Slots};
use crate::device::{KernelArg, DeviceMem, OutOfRange};

/// `ln(1 + e^x)`, also where `e^x` is past every number.
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `x` over the root of its square length and `eps`.
fn unit(x: &[f64], eps: f64) -> Vec<f64> {
    let root = (x.iter().map(|x| x * x).sum::<f64>() + eps).sqrt();
    x.iter().map(|x| x / root).collect()
}

/// The rule for one row: its sizes, and the numbers that every row shares.
pub(super) struct Rule {
    share: usize,
    v_heads: usize,
    k: usize,
    v: usize,
    keys: usize,
    matrix: usize,
    eps: f64,
    a_log: Vec<f64>,
    dt_bias: Vec<f64>,
}

impl Rule {
    /// By the arguments: `a_log` and `dt_bias` in slots 3 and 4, and the sizes from slot `at` on.
    pub(super) fn of(a: &Slots<'_>, at: usize, mem: &DeviceMem) -> Result<Self, OutOfRange> {
        let (heads, v_heads, k, v) = (
            a.count(at)?,
            a.count(at + 1)?,
            a.count(at + 2)?,
            a.count(at + 3)?,
        );
        let (eps_num, eps_den) = (a.scalar(at + 4)?, a.scalar(at + 5)?);
        if eps_den == 0 || k == 0 {
            return Err(OutOfRange);
        }
        let share = v_heads
            .checked_div(heads)
            .filter(|s| *s > 0 && s * heads == v_heads)
            .ok_or(OutOfRange)?;
        let times = |a: usize, b: usize| a.checked_mul(b).ok_or(OutOfRange);
        let (keys, matrix) = (times(heads, k)?, times(v, k)?);
        times(keys, 2)?
            .checked_add(times(v_heads, v)?)
            .ok_or(OutOfRange)?;
        times(v_heads, matrix)?;
        let (a_log, dt_bias) = (
            floats(mem, a.ptr(3)?, v_heads)?,
            floats(mem, a.ptr(4)?, v_heads)?,
        );
        Ok(Self {
            share,
            v_heads,
            k,
            v,
            keys,
            matrix,
            eps: eps_num as f64 / eps_den as f64,
            a_log,
            dt_bias,
        })
    }

    /// The numbers of a state, and of a row's result.
    pub(super) fn state(&self) -> usize {
        self.v_heads * self.matrix
    }

    pub(super) fn values(&self) -> usize {
        self.v_heads * self.v
    }

    /// Row `r` on the state `s`: `rows` are the addresses of the queries, keys and values, of `beta` and of `alpha`. What the new state says to the row's query.
    pub(super) fn step(
        &self,
        mem: &DeviceMem,
        rows: [u64; 3],
        r: usize,
        s: &mut [f64],
    ) -> Result<Vec<f64>, OutOfRange> {
        let of = |at: u64, len: usize| {
            floats(mem, cell(at, r.checked_mul(len).ok_or(OutOfRange)?)?, len)
        };
        let Self {
            share,
            k,
            v,
            keys,
            matrix,
            eps,
            ..
        } = *self;
        let input = of(rows[0], 2 * keys + self.values())?;
        let (beta, alpha) = (of(rows[1], self.v_heads)?, of(rows[2], self.v_heads)?);
        let mut read = Vec::with_capacity(self.values());
        for h in 0..self.v_heads {
            let head = h / share * k;
            let query = unit(&input[head..head + k], eps);
            let key = unit(&input[keys + head..keys + head + k], eps);
            let forget = (-self.a_log[h].exp() * softplus(alpha[h] + self.dt_bias[h])).exp();
            let take = 1.0 / (1.0 + (-beta[h]).exp());
            for e in 0..v {
                let line = &mut s[h * matrix + e * k..][..k];
                line.iter_mut().for_each(|x| *x *= forget);
                let held: f64 = line.iter().zip(&key).map(|(s, x)| s * x).sum();
                let change = take * (input[2 * keys + h * v + e] - held);
                line.iter_mut()
                    .zip(&key)
                    .for_each(|(s, x)| *s += change * x);
                read.push(
                    line.iter().zip(&query).map(|(s, x)| s * x).sum::<f64>() / (k as f64).sqrt(),
                );
            }
        }
        Ok(read)
    }
}

/// Arguments: rows of queries, keys and values side by side; rows of the gates `beta` and of the gates `alpha`; `a_log` and `dt_bias`, one a
/// value head; the store; the tables `from`, `to` and `started`, i32; result rows. Then key heads, value heads, `k`, `v`, epsilon's two words.
/// Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let a = Slots(args);
    let rows = [a.ptr(0)?, a.ptr(1)?, a.ptr(2)?];
    let (kept, from, to, started, out) = (a.ptr(5)?, a.ptr(6)?, a.ptr(7)?, a.ptr(8)?, a.ptr(9)?);
    let rule = Rule::of(&a, 10, mem)?;
    let (state, values) = (rule.state(), rule.values());
    let times = |a: usize, b: usize| a.checked_mul(b).ok_or(OutOfRange);
    // Every read is made, and every row that will be written looked up, before the first write: a store row may be read by one request and written
    // by another, and a launch that is refused has written nothing.
    let mut done = vec![];
    for r in 0..grid[0] as usize {
        let row = |table| usize::try_from(number(mem, table, r, 4)?).map_err(|_| OutOfRange);
        let write = row(to)?;
        if write == 0 {
            continue;
        }
        let mut s = match row(started)? {
            0 => vec![0.0; state],
            _ => floats(mem, cell(kept, times(row(from)?, state)?)?, state)?,
        };
        let (new, result) = (
            cell(kept, times(write, state)?)?,
            cell(out, times(r, values)?)?,
        );
        floats(mem, new, state)?;
        floats(mem, result, values)?;
        let read = rule.step(mem, rows, r, &mut s)?;
        done.push((new, s, result, read));
    }
    for (new, s, result, read) in done {
        store(mem, new, &s)?;
        store(mem, result, &read)?;
    }
    Ok(())
}
