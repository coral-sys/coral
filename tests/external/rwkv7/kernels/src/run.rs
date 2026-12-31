//! The kernels: plain functions for Coral's simulated CPU device, a formula each. [`crate::launch`]
//! has the rest.
use crate::launch::Lies::{Rows, Shared};
use crate::launch::{args, each_row, each_state, tables, Ran};
use coral_simulated_driver::device::{DeviceMem, KernelArg, OutOfRange};

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normed(x: &[f64], scale: &[f64], offset: &[f64], each: usize, epsilon: f64) -> Vec<f64> {
    let mut y = vec![];
    for group in x.chunks_exact(each) {
        let mean = group.iter().sum::<f64>() / each as f64;
        let spread = (group.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / each as f64
            + epsilon)
            .sqrt();
        y.extend(group.iter().map(|v| (v - mean) / spread));
    }
    y.iter()
        .zip(scale)
        .zip(offset)
        .map(|((y, w), b)| y * w + b)
        .collect()
}

fn mixed(before: &[f64], now: &[f64], share: &[f64]) -> Vec<f64> {
    before
        .iter()
        .zip(now)
        .zip(share)
        .map(|((b, x), m)| x + m * (b - x))
        .collect()
}

fn written(k: &[f64], a: &[f64], s: &[f64]) -> Vec<f64> {
    k.iter()
        .zip(a)
        .zip(s)
        .map(|((k, a), s)| k + k * (a - 1.0) * s)
        .collect()
}

/// `group-norm`.
pub fn group_norm(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [groups, each, num, den] = a.words()?;
    let n = groups * each;
    each_row(grid, &a, mem, &[(Rows, n), (Shared, n), (Shared, n)], |x| {
        normed(&x[0], &x[1], &x[2], each, num as f64 / den as f64)
    })
}

/// `token-mix` of two rows of this step.
pub fn token_mix(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [n] = a.words()?;
    each_row(grid, &a, mem, &[(Rows, n); 3], |x| {
        mixed(&x[0], &x[1], &x[2])
    })
}

/// `low-rank`.
pub fn low_rank(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [n, rank, out, inner, outer] = a.words()?;
    let mut of = vec![(Rows, n), (Shared, n * rank), (Shared, rank * out)];
    of.extend((outer != 0).then_some((Shared, out)));
    let through = |x: &[f64], m: &[f64], to: usize| -> Vec<f64> {
        (0..to)
            .map(|j| x.iter().enumerate().map(|(i, x)| x * m[i * to + j]).sum())
            .collect()
    };
    each_row(grid, &a, mem, &of, |x| {
        let between: Vec<f64> = through(&x[0], &x[1], rank)
            .into_iter()
            .map(|v| match inner {
                0 => v,
                1 => v.tanh(),
                _ => sigmoid(v),
            })
            .collect();
        let sum = through(&between, &x[2], out).into_iter().enumerate();
        sum.map(|(j, v)| match outer {
            0 => v,
            1 => sigmoid(v + x[3][j]),
            _ => (-(-0.5f64).exp() * sigmoid(v + x[3][j])).exp(),
        })
        .collect()
    })
}

/// `time-out`.
pub fn time_out(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [heads, size] = a.words()?;
    let n = heads * size;
    let of = [&[(Rows, n); 6][..], &[(Shared, n); 2][..]].concat();
    each_row(grid, &a, mem, &of, |x| {
        let [y, r, k, a, v, g, k_a, r_k] = x else {
            return vec![];
        };
        let k = written(k, a, k_a);
        let own = |h: usize| -> f64 {
            (h * size..(h + 1) * size)
                .map(|j| r[j] * r_k[j] * k[j])
                .sum()
        };
        (0..n)
            .map(|i| (y[i] + own(i / size) * v[i]) * g[i])
            .collect()
    })
}

/// `square-relu`.
pub fn square_relu(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [n] = a.words()?;
    each_row(grid, &a, mem, &[(Rows, n)], |x| {
        x[0].iter()
            .map(|v| if *v > 0.0 { v * v } else { 0.0 })
            .collect()
    })
}

/// A layer norm whose row the next step reads, and the `token-mix`es of that row with the one of
/// the step before: as many as there are results.
pub fn norm_and_mix(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [groups, each, num, den] = a.words()?;
    // The row, its scale and offset, the shares; three for the state, and one for its pieces; and a
    // result for each share.
    let (n, mixes) = (
        groups * each,
        a.at.len().checked_sub(6 + tables(grid)).ok_or(OutOfRange)? / 2,
    );
    let of = [&[(Rows, n)][..], &vec![(Shared, n); 2 + mixes][..]].concat();
    each_state(grid, &a, mem, (of.as_slice(), n), |old, x| {
        let now: Vec<f64> = normed(&x[0], &x[1], &x[2], each, num as f64 / den as f64);
        let outs = x[3..].iter().map(|m| mixed(old, &now, m)).collect();
        (now, outs)
    })
}

/// `state-step` and `state-read`.
pub fn state(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [heads, size] = a.words()?;
    let n = heads * size;
    // The decay, the key, the value and the rate; the key's two scales; the receptance.
    let of = [&[(Rows, n); 4][..], &[(Shared, n); 2][..], &[(Rows, n)][..]].concat();
    each_state(grid, &a, mem, (of.as_slice(), n * size), |old, x| {
        let [w, k, v, a, k_k, k_a, r] = x else {
            return (vec![], vec![]);
        };
        let k2 = written(k, a, k_a);
        let (mut new, mut y) = (vec![], vec![]);
        for h in 0..heads {
            let of = h * size..(h + 1) * size;
            let scaled: Vec<f64> = of.clone().map(|j| k[j] * k_k[j]).collect();
            let length = dot(&scaled, &scaled).sqrt().max(1e-12);
            let u: Vec<f64> = scaled.iter().map(|x| x / length).collect();
            for i in of {
                let line = &old[i * size..(i + 1) * size];
                let answer = dot(line, &u);
                let now: Vec<f64> = (0..size)
                    .map(|j| {
                        line[j] * w[h * size + j] - answer * u[j] * a[h * size + j]
                            + v[i] * k2[h * size + j]
                    })
                    .collect();
                y.push(dot(&now, &r[h * size..(h + 1) * size]));
                new.extend(now);
            }
        }
        (new, vec![y])
    })
}
