//! The plain mistakes of `coral/gated-silu`: `g / (1 + e^-g) * u` for a gate `g` and a value `u`.

use super::{tensor, Items, Mistake};

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "gate-and-value-exchanged",
        wrong: |_, i| each(i, |g, u| silu(u) * g),
    },
    Mistake {
        name: "sigmoid-alone",
        wrong: |_, i| each(i, |g, u| sigmoid(g) * u),
    },
    Mistake {
        name: "relu",
        wrong: |_, i| each(i, |g, u| g.max(0.0) * u),
    },
    Mistake {
        name: "gelu",
        wrong: |_, i| each(i, |g, u| gelu(g) * u),
    },
    Mistake {
        name: "gate-left-out",
        wrong: |_, i| each(i, |_, u| u),
    },
];

/// What the table of mistakes asks beside the list.
pub const MORE: &[Mistake] = &[
    Mistake {
        name: "gate-not-activated",
        wrong: |_, i| each(i, |g, u| g * u),
    },
    Mistake {
        name: "value-left-out",
        wrong: |_, i| each(i, |g, _| silu(g)),
    },
    // `g e^g / (1 + e^g)` in 32 bits: an infinity over an infinity from a gate of 89 on.
    Mistake {
        name: "exponential-of-the-gate-overflows",
        wrong: |_, i| each(i, |g, u| overflowing(g) * u),
    },
    // Only a gate from -88 to -8 shows it: `e^-8` of a large one is within the bound.
    Mistake {
        name: "sigmoid-0-or-1-from-8-on",
        wrong: |_, i| each(i, |g, u| cut_off(g) * u),
    },
    Mistake {
        name: "next-rows-gate",
        wrong: |_, i| {
            Ok(pairs(tensor(i.next()?, 0)?, tensor(i.own(), 1)?, |g, u| {
                silu(g) * u
            }))
        },
    },
    // One GPU's build of a row of 14,336: a block of 4,096 results holds the end of a row and the
    // start of the next.
    Mistake {
        name: "first-row-of-a-block",
        wrong: first_row,
    },
];

/// The one served row that is no whole number of its kernel's blocks (`ind_267af156`), and the
/// results of a block.
const WIDE: u64 = 14_336;
const BLOCK: u64 = 4096;

fn sigmoid(g: f64) -> f64 {
    1.0 / (1.0 + (-g).exp())
}

/// `g / (1 + e^-g)`: 0 where the exponential is an infinity.
fn silu(g: f64) -> f64 {
    g * sigmoid(g)
}

/// GELU in its form with `tanh`.
fn gelu(g: f64) -> f64 {
    // Past 10 either way it is the gate or 0; the cube of a large one would be an infinity.
    let x = g.clamp(-10.0, 10.0);
    0.5 * g * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

fn overflowing(g: f64) -> f64 {
    let e = f64::from((g as f32).exp());
    g * e / (1.0 + e)
}

/// The sigmoid's exponential cut off early.
fn cut_off(g: f64) -> f64 {
    match g {
        _ if g >= 8.0 => g,
        _ if g <= -8.0 => 0.0,
        _ => silu(g),
    }
}

/// `f` of each gate and its value.
fn pairs(gate: &[f64], value: &[f64], f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    gate.iter().zip(value).map(|(&g, &u)| f(g, u)).collect()
}

/// [`pairs`] of the asked item.
fn each(items: &Items<'_>, f: fn(f64, f64) -> f64) -> Result<Vec<f64>, String> {
    Ok(pairs(tensor(items.own(), 0)?, tensor(items.own(), 1)?, f))
}

/// A row's gates and then its values lie side by side, and a block goes on past the end of its
/// first row without the step to the next one: for gate `c` of the next row it takes value `c` of
/// the first, and for that value gate `c` of the next.
fn first_row(w: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    if w[0] != WIDE {
        return Err(format!(
            "no block of this kernel holds two rows: a row is {} results",
            w[0]
        ));
    }
    if items.next().is_err() {
        return Err("the case has one judged item, so no block holds two rows".into());
    }
    let (len, at) = (w[0], items.number() as u64);
    let (gate, value) = (tensor(items.own(), 0)?, tensor(items.own(), 1)?);
    let mut out = pairs(gate, value, |g, u| silu(g) * u);
    // The elements of this row in the block that starts in the row before.
    let into = (BLOCK - at * len % BLOCK) % BLOCK;
    if into > 0 {
        let before = items
            .item(items.number().wrapping_sub(1))
            .ok_or("the row before is not judged")?;
        let taken = pairs(tensor(before, 1)?, gate, |g, u| silu(g) * u);
        let n = into as usize;
        out[..n].copy_from_slice(&taken[..n]);
    }
    Ok(out)
}
