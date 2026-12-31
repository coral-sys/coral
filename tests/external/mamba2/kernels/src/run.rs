//! The kernels: plain functions for Coral's simulated CPU device, a formula each.
//! `rwkv7_kernels::launch` has the rest.
use coral_simulated_driver::device::{DeviceMem, KernelArg};
use rwkv7_kernels::launch::Lies::{Rows, Shared};
use rwkv7_kernels::launch::{args, each_state, Ran};

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn softplus(x: f64) -> f64 {
    x.exp().ln_1p()
}

/// `coral/conv-shift` and `conv`.
pub fn conv(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [channels, taps] = a.words()?;
    let of = [
        (Rows, channels),
        (Shared, channels * (taps + 1)),
        (Shared, channels),
    ];
    each_state(grid, &a, mem, (&of[..], channels * taps), |old, x| {
        let [row, weight, bias] = x else {
            return (vec![], vec![]);
        };
        // The kept inputs and this step's row, a row of all channels each, the oldest first.
        let inputs = [old, row].concat();
        let sum = |c: usize| -> f64 {
            (0..=taps)
                .map(|i| inputs[i * channels + c] * weight[c * (taps + 1) + i])
                .sum::<f64>()
                + bias[c]
        };
        (
            inputs[channels..].to_vec(),
            vec![(0..channels).map(|c| silu(sum(c))).collect()],
        )
    })
}

/// `state-step` and `state-read`.
pub fn state(grid: [u32; 3], _: [u32; 3], all: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let a = args(all)?;
    let [heads, size, states] = a.words()?;
    let n = heads * size;
    // The row, what it writes, the steps; the step's bias and the rate; what it reads; the direct
    // part.
    let of = [
        (Rows, n),
        (Rows, states),
        (Rows, heads),
        (Shared, heads),
        (Shared, heads),
        (Rows, states),
        (Shared, heads),
    ];
    each_state(grid, &a, mem, (&of[..], n * states), |old, x| {
        let [x, b, dt, bias, a_log, c, d] = x else {
            return (vec![], vec![]);
        };
        let (mut new, mut y) = (vec![], vec![]);
        for i in 0..n {
            let h = i / size;
            let t = softplus(dt[h] + bias[h]);
            let keep = (-a_log[h].exp() * t).exp();
            let line: Vec<f64> = (0..states)
                .map(|j| keep * old[i * states + j] + t * b[j] * x[i])
                .collect();
            y.push(line.iter().zip(c).map(|(s, c)| s * c).sum::<f64>() + d[h] * x[i]);
            new.extend(line);
        }
        (new, vec![y])
    })
}
