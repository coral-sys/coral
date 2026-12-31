//! The plain mistakes of the layers that carry a state: the short convolution, what it keeps, one
//! step of the gated delta rule and its read. Nearly each is the operator itself over operands that
//! a wrong kernel would take, so the reference has one text. A mistake of the state shows at an
//! item that has one: the step that starts a request says that it cannot.

use super::{tensor, Items, Mistake};
use crate::oracle::recurrent::{
    conv_shift, conv_step, gated_delta, gated_delta_read, DeltaItem, StepSizes,
};
use crate::oracle::{Members, Term};

/// The state that `of` starts from.
///
/// # Errors
/// It has none: the step that starts a request.
fn state<'a>(of: &[Members<'a>]) -> Result<&'a [f64], String> {
    match of.first().map(|m| m.0.as_slice()) {
        Some([one]) => Ok(one.values),
        _ => Err("the item starts from no state".into()),
    }
}

/// The convolution's channels and taps.
fn conv(w: &[u64]) -> (usize, usize) {
    (w[0] as usize, w[1] as usize)
}

/// The kept inputs that `of` starts from, zeros where it has none.
fn kept(w: &[u64], of: &[Members<'_>]) -> Vec<f64> {
    let (dim, taps) = conv(w);
    state(of).map_or_else(|_| vec![0.0; dim * taps], <[f64]>::to_vec)
}

/// The convolution of the asked item over the weight whose number `i` of channel `c` is the right
/// one's number `from(c, i)`, by its place.
fn weighed(
    w: &[u64],
    items: &Items<'_>,
    from: impl Fn(usize, usize) -> usize,
) -> Result<Vec<f64>, String> {
    let ((dim, taps), own) = (conv(w), items.own());
    let right = tensor(own, 2)?;
    let wrong: Vec<f64> = (0..dim)
        .flat_map(|c| (0..=taps).map(move |i| (c, i)))
        .map(|(c, i)| right[from(c, i)])
        .collect();
    Ok(conv_step(&kept(w, own), tensor(own, 1)?, &wrong, (dim, taps))?.values)
}

/// **The convolution's list.**
pub const CONV_STEP: &[Mistake] = &[
    Mistake {
        name: "activation-left-out",
        wrong: |w, i| {
            let ((dim, taps), own) = (conv(w), i.own());
            let (old, x, weight) = (kept(w, own), tensor(own, 1)?, tensor(own, 2)?);
            let read = |c: usize, i: usize| if i < taps { old[i * dim + c] } else { x[c] };
            Ok((0..dim)
                .map(|c| {
                    (0..=taps)
                        .map(|i| read(c, i) * weight[c * (taps + 1) + i])
                        .sum()
                })
                .collect())
        },
    },
    Mistake {
        name: "own-input-left-out",
        wrong: |w, i| {
            let own = i.own();
            Ok(conv_step(
                &kept(w, own),
                &vec![0.0; conv(w).0],
                tensor(own, 2)?,
                conv(w),
            )?
            .values)
        },
    },
    Mistake {
        name: "oldest-input-left-out",
        wrong: |w, i| {
            let (own, mut old) = (i.own(), state(i.own())?.to_vec());
            old[..conv(w).0].fill(0.0);
            Ok(conv_step(&old, tensor(own, 1)?, tensor(own, 2)?, conv(w))?.values)
        },
    },
    Mistake {
        name: "weight-from-the-newest-on",
        wrong: |w, i| {
            let taps = conv(w).1;
            weighed(w, i, |c, k| c * (taps + 1) + taps - k)
        },
    },
    Mistake {
        name: "next-channels-weight",
        wrong: |w, i| {
            let (dim, taps) = conv(w);
            weighed(w, i, |c, k| (c + 1) % dim * (taps + 1) + k)
        },
    },
    Mistake {
        name: "next-rows-state",
        wrong: |w, i| {
            Ok(conv_step(
                state(i.next()?)?,
                tensor(i.own(), 1)?,
                tensor(i.own(), 2)?,
                conv(w),
            )?
            .values)
        },
    },
];

/// **The list of what the convolution keeps.**
pub const CONV_SHIFT: &[Mistake] = &[
    Mistake {
        name: "state-not-shifted",
        wrong: |_, i| Ok(state(i.own())?.to_vec()),
    },
    Mistake {
        name: "own-input-left-out",
        wrong: |w, i| Ok(conv_shift(&kept(w, i.own()), &vec![0.0; conv(w).0], conv(w))?.values),
    },
    Mistake {
        name: "next-rows-state",
        wrong: |w, i| Ok(conv_shift(state(i.next()?)?, tensor(i.own(), 1)?, conv(w))?.values),
    },
];

/// The sizes and epsilon that the words of a step name.
fn sizes(w: &[u64]) -> (StepSizes, (u64, u64)) {
    let at = |i: usize| w[i] as usize;
    (
        StepSizes {
            heads: at(0),
            v_heads: at(1),
            k: at(2),
            v: at(3),
        },
        (w[4], w[5]),
    )
}

/// The operands of a step as a wrong kernel takes them.
struct Step<'a> {
    state: Vec<f64>,
    qkv: &'a [f64],
    beta: Vec<f64>,
    alpha: Vec<f64>,
    a_log: Vec<f64>,
    dt_bias: Vec<f64>,
}

impl<'a> Step<'a> {
    /// Those of `items`' asked item, the state of `of`.
    fn of(items: &Items<'a>, of: &[Members<'a>]) -> Result<Step<'a>, String> {
        Step::after(items, state(of)?.to_vec())
    }

    /// Those of `items`' asked item, after the state `state`.
    fn after(items: &Items<'a>, state: Vec<f64>) -> Result<Step<'a>, String> {
        let own = items.own();
        let all = |i: usize| tensor(own, i).map(<[f64]>::to_vec);
        let (beta, alpha, a_log, dt_bias) = (all(2)?, all(3)?, all(4)?, all(5)?);
        Ok(Step {
            state,
            qkv: tensor(own, 1)?,
            beta,
            alpha,
            a_log,
            dt_bias,
        })
    }

    fn made(&self, w: &[u64], eps: (u64, u64)) -> Result<Vec<f64>, String> {
        let row = DeltaItem {
            qkv: self.qkv,
            beta: &self.beta,
            alpha: &self.alpha,
        };
        Ok(gated_delta(
            &self.state,
            &row,
            &self.a_log,
            &self.dt_bias,
            sizes(w).0,
            eps,
        )?
        .values)
    }
}

/// The state after a step whose operands `change` has changed.
fn step(w: &[u64], items: &Items<'_>, change: impl Fn(&mut Step<'_>)) -> Result<Vec<f64>, String> {
    let mut s = Step::of(items, items.own())?;
    change(&mut s);
    s.made(w, sizes(w).1)
}

/// Every number of `x` is `to`.
fn set(x: &mut [f64], to: f64) {
    x.fill(to);
}

/// Its `exp` is 0.
const NOTHING: f64 = -800.0;

/// **The step's list.**
pub const GATED_DELTA: &[Mistake] = &[
    Mistake {
        // A mistake of the key and not of the state: a step that starts a request shows it too,
        // after zeros. Only a short key shows it at all.
        name: "no-epsilon",
        wrong: |w, i| {
            let h = sizes(w).0;
            let old =
                state(i.own()).map_or_else(|_| vec![0.0; h.v_heads * h.matrix()], <[f64]>::to_vec);
            Step::after(i, old)?.made(w, (1, 1 << 60))
        },
    },
    Mistake {
        name: "no-decay",
        wrong: |w, i| step(w, i, |s| set(&mut s.a_log, NOTHING)),
    },
    Mistake {
        name: "bias-left-out",
        wrong: |w, i| step(w, i, |s| set(&mut s.dt_bias, 0.0)),
    },
    Mistake {
        name: "gates-exchanged",
        wrong: |w, i| step(w, i, |s| std::mem::swap(&mut s.alpha, &mut s.beta)),
    },
    Mistake {
        // The decayed state alone, and what a step takes in that does not decay: its state less the
        // one before.
        name: "memory-before-the-decay",
        wrong: |w, i| {
            let decayed = step(w, i, |s| set(&mut s.beta, NOTHING))?;
            let kept = step(w, i, |s| set(&mut s.a_log, NOTHING))?;
            Ok(decayed
                .iter()
                .zip(kept)
                .zip(state(i.own())?)
                .map(|((a, b), old)| a + (b - old))
                .collect())
        },
    },
    Mistake {
        name: "next-rows-state",
        wrong: |w, i| Step::of(i, i.next()?)?.made(w, sizes(w).1),
    },
];

/// The read of `state` with the token's row of the asked item.
fn read(w: &[u64], state: &[f64], items: &Items<'_>, eps: (u64, u64)) -> Result<Vec<f64>, String> {
    let sizes = sizes(w).0;
    Ok(gated_delta_read(
        &Term {
            values: state,
            bounds: &[],
        },
        tensor(items.own(), 1)?,
        sizes,
        eps,
    )?
    .values)
}

/// **The read's list.**
pub const GATED_DELTA_READ: &[Mistake] = &[
    Mistake {
        name: "no-epsilon",
        wrong: |w, i| read(w, tensor(i.own(), 0)?, i, (1, 1 << 60)),
    },
    Mistake {
        name: "no-scale",
        wrong: |w, i| Ok(i.right().iter().map(|x| x * (w[2] as f64).sqrt()).collect()),
    },
    Mistake {
        name: "state-by-key",
        wrong: |w, i| {
            let (h, state) = (sizes(w).0, tensor(i.own(), 0)?);
            let turned = |n: usize| {
                state[n / h.matrix() * h.matrix() + n % h.k * h.v + n % h.matrix() / h.k]
            };
            read(
                w,
                &(0..state.len()).map(turned).collect::<Vec<_>>(),
                i,
                sizes(w).1,
            )
        },
    },
    Mistake {
        // Value head `h` takes query `h % heads` in the place of `h / each`. Head `at` of the read
        // has query `at / each`, so it gets the state of the head that would take this one.
        name: "heads-in-turn",
        wrong: |w, i| {
            let (h, state) = (sizes(w).0, tensor(i.own(), 0)?);
            let each = h.v_heads / h.heads;
            let of = |at: usize| at / each + h.heads * (at % each);
            let moved: Vec<f64> = (0..h.v_heads)
                .flat_map(|at| state[of(at) * h.matrix()..][..h.matrix()].iter().copied())
                .collect();
            let (got, mut out) = (read(w, &moved, i, sizes(w).1)?, vec![0.0; h.v_heads * h.v]);
            for at in 0..h.v_heads {
                out[of(at) * h.v..][..h.v].copy_from_slice(&got[at * h.v..][..h.v]);
            }
            Ok(out)
        },
    },
    Mistake {
        name: "next-rows-state",
        wrong: |w, i| read(w, tensor(i.next()?, 0)?, i, sizes(w).1),
    },
];

#[cfg(test)]
#[path = "recurrent_tests.rs"]
pub(super) mod tests;
