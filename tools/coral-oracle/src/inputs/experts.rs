//! **Inputs for the operators of the routed experts**, with a shared one that has a gate of its own
//! or without. The matrices stay the checkpoint's; what is written is the rows, the experts'
//! numbers and weights, and the shared gate's weight. No kernel, no plan and no case is named here.
//!
//! A row in which everything counts hides a wrong expert behind the others, so in most rows one
//! part counts alone:
//! - `alone0` and on: one of the row's experts, with the weight 1, in the first of them the first
//!   expert of all and in the second the last;
//! - `routed`: all of them, with different weights; `cancel`: two whose results cancel in one
//!   number, where a lost rounding shows;
//! - `tail`: one whose gates all lie where `silu` leaves nearly nothing, one of them past the range
//!   of `exp` in 32 bits. Only here one shows that cuts there;
//! - `first-input`, `last-input`, `first-inner`, `last-inner`: one whose first or last number
//!   leads, for a loop that leaves it out;
//! - `shared`: the shared expert alone, nearly shut; `shared-open`: the same with its gate open,
//!   for a unit whose routed experts cannot be shut; `whole`: everything.
//! - `shared-tail`, `shared-first-input`, `shared-last-input`, `shared-first-inner`,
//!   `shared-last-inner`: what `tail` and the four others are for a routed expert, of the shared
//!   one alone;
//! - `large`: all routed ones for a row of the largest numbers, so that a step kept in 16 bits
//!   overflows; the shared one is shut;
//! - `shared-gate-first`, `shared-gate-last`: the shared expert alone, opened by the first or the
//!   last number of the row, for a loop that leaves it out.
//!
//! The shared gate's weight is zero but at one place, where it is large, and at both ends, where it
//! is 1: so a row's number at the one place says how far the shared expert is open.
//!
//! **A checkpoint's matrix may be nearly singular**: in the first layer of Qwen3.6 up to half of an
//! expert's gate rows are next to 0. A row solved from such a one would pass every range, so the
//! solution is damped (`solved`), and a row that needs a number inside takes the expert in which it
//! is strongest.
use super::unit::JoinedCases;
use super::{routes, PortNumbers, InputCase, Set, Unit};
use crate::fused::UnitStep;
use crate::judge::stored::{bf16_bits, bf16_val, Elem};
use crate::oracle::OpArg;

/// The routed experts whose matrices are read, at least; a row takes its own among them.
const MORE: usize = 2;
/// The size of an expert's gates.
const GATES: f64 = 1.5;
/// The large number of the shared gate's weight, and the sum that shuts it: the sigmoid of -200 is
/// under every number of 32 bits beside 1.
const LOUD: f64 = 4096.0;
const SHUT: f64 = -200.0;
/// The largest number of a row that asks for large ones. No row of a served model has one as large,
/// and the squares of what it gives inside stay far below what 32 bits hold.
const LARGE_ROW: f64 = 16_384.0;
/// The gate's number where the first or the last number of a row alone gives it.
const OPENED: f64 = 3.0;

/// **The sizes of the routed experts.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedSizes {
    /// The routed experts in all.
    pub experts: usize,
    /// Those that a row takes.
    pub chosen: usize,
    /// Length of a row.
    pub hidden: usize,
    /// Length inside an expert.
    pub inner: usize,
    /// Whether a shared expert with a gate of its own is part of the result.
    pub shared: bool,
}

/// **One expert's matrices**, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct OneExpert {
    /// `inner` rows of `hidden`.
    pub gate: Vec<f32>,
    /// The same.
    pub up: Vec<f32>,
    /// `hidden` rows of `inner`.
    pub down: Vec<f32>,
}

/// **One row of the step.**
#[derive(Clone, Debug, PartialEq)]
pub struct RoutedCase {
    /// What it is there for.
    pub name: String,
    /// The row, in numbers of 16 bits.
    pub x: Vec<f64>,
    /// Its experts, all different.
    pub ids: Vec<usize>,
    /// Their weights, in 32 bits.
    pub weights: Vec<f64>,
}

/// **The step**: its rows, and the weight of the shared expert's gate that they are made for.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutedStep {
    /// `hidden` numbers, or none without a shared expert. The checkpoint's own go back behind the
    /// step.
    pub shared_gate: Vec<f64>,
    /// The rows.
    pub rows: Vec<RoutedCase>,
    /// The rows that these matrices give no numbers for, by name, and why. The others are asked all
    /// the same.
    pub left_out: Vec<String>,
}

/// A number as 16 bits hold it.
fn stored(x: f64) -> f64 {
    Elem::Bf16.values(&Elem::Bf16.encode(x))[0]
}

/// `n` numbers in `[-1, 1)`. Another `seed` gives others.
fn drawn(seed: u64, n: usize) -> Vec<f64> {
    let one = |i: usize| {
        let z = (seed << 32 ^ i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f64 / f64::from(1 << 23) - 1.0
    };
    (0..n).map(one).collect()
}

fn dot(a: &[f32], x: &[f64]) -> f64 {
    a.iter().zip(x).map(|(a, x)| f64::from(*a) * x).sum()
}

fn times(matrix: &[f32], x: &[f64]) -> Vec<f64> {
    matrix
        .chunks_exact(x.len())
        .map(|row| dot(row, x))
        .collect()
}

fn square(row: &[f32]) -> f64 {
    row.iter().map(|a| f64::from(*a).powi(2)).sum()
}

/// **The shortest `x` for which `matrix * x` is near `want`**, `matrix` row by row, with a damping
/// of a ten-thousandth of the mean eigenvalue: a direction in which the rows have next to nothing
/// stays short, and misses what is wanted there.
pub(super) fn solved(matrix: &[f64], want: &[f64]) -> Vec<f64> {
    let n = want.len();
    let width = matrix.len() / n;
    let rows: Vec<&[f64]> = matrix.chunks_exact(width).collect();
    let mut l: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..=i)
                .map(|j| rows[i].iter().zip(rows[j]).map(|(a, b)| a * b).sum())
                .collect()
        })
        .collect();
    let damp = 1e-4 * (0..n).map(|i| l[i][i]).sum::<f64>() / n as f64;
    // Cholesky, in place.
    for i in 0..n {
        let (above, row) = l.split_at_mut(i);
        let row = &mut row[0];
        row[i] += damp;
        for (j, other) in above.iter().enumerate() {
            let sum: f64 = row[..j].iter().zip(other).map(|(a, b)| a * b).sum();
            row[j] = (row[j] - sum) / other[j];
        }
        let sum: f64 = row[..i].iter().map(|a| a * a).sum();
        row[i] = (row[i] - sum).sqrt();
    }
    let mut y = want.to_vec();
    for i in 0..n {
        let sum: f64 = l[i][..i].iter().zip(&y).map(|(a, y)| a * y).sum();
        y[i] = (y[i] - sum) / l[i][i];
    }
    for i in (0..n).rev() {
        let sum: f64 = (i + 1..n).map(|k| l[k][i] * y[k]).sum();
        y[i] = (y[i] - sum) / l[i][i];
    }
    let mut x = vec![0.0; width];
    for (row, y) in rows.iter().zip(y) {
        x.iter_mut().zip(*row).for_each(|(x, a)| *x += a * y);
    }
    x
}

/// What an expert gives for `x`.
fn result(of: &OneExpert, x: &[f64]) -> Vec<f64> {
    let silu = |g: f64| g / (1.0 + (-g).exp());
    let inside: Vec<f64> = times(&of.gate, x)
        .into_iter()
        .zip(times(&of.up, x))
        .map(|(g, u)| silu(g) * u)
        .collect();
    times(&of.down, &inside)
}

/// The rows of a step, in order.
fn names(s: RoutedSizes) -> Vec<String> {
    let rest = [
        "routed",
        "cancel",
        "tail",
        "first-input",
        "last-input",
        "first-inner",
        "last-inner",
        "shared",
        "shared-open",
        "shared-gate-first",
        "shared-gate-last",
        "shared-tail",
        "shared-first-input",
        "shared-last-input",
        "shared-first-inner",
        "shared-last-inner",
        "whole",
        "large",
    ];
    let all = (0..s.chosen)
        .map(|j| format!("alone{j}"))
        .chain(rest.map(String::from));
    all.filter(|name| s.shared || !name.starts_with("shared"))
        .collect()
}

/// **What one row leads with**, of the expert that counts in it.
#[derive(Clone, Copy)]
enum Leads {
    /// This number of the row.
    Input(usize),
    /// This number inside.
    Inner(usize),
    /// No one: all gates lie in the tail.
    Tail,
}

/// **How strong an expert is where a row needs it**: what its number of the row gives in both
/// matrices, or its number inside in both and in what leaves it, or, for the tail, the size that
/// nine in ten of its gates have at least.
fn strength(of: &OneExpert, s: RoutedSizes, leads: Leads) -> f64 {
    match leads {
        Leads::Input(c) => {
            let column = |m: &[f32]| {
                m.iter()
                    .skip(c)
                    .step_by(s.hidden)
                    .map(|a| f64::from(*a).powi(2))
                    .sum::<f64>()
            };
            column(&of.gate) * column(&of.up)
        }
        Leads::Inner(c) => {
            let row = |m: &[f32]| square(&m[c * s.hidden..][..s.hidden]);
            let leaves: f64 = of
                .down
                .iter()
                .skip(c)
                .step_by(s.inner)
                .map(|a| f64::from(*a).powi(2))
                .sum();
            row(&of.gate) * row(&of.up) * leaves
        }
        Leads::Tail => {
            let mut all: Vec<f64> = of.gate.chunks_exact(s.hidden).map(square).collect();
            all.sort_by(f64::total_cmp);
            all[s.inner / 10]
        }
    }
}

/// **The step for experts whose matrices `given` reads**, that of number `experts` being the shared
/// one's where there is one.
///
/// # Errors
/// Fewer experts than a row takes, or what `given` says. A row that cannot be made is none: it is
/// named in [`RoutedStep::left_out`].
pub fn routed(
    s: RoutedSizes,
    given: &dyn Fn(usize) -> Result<OneExpert, String>,
    seed: u64,
) -> Result<RoutedStep, String> {
    let n = s.experts.min(s.chosen + MORE);
    if s.chosen < 2 || n < s.chosen || s.inner < 2 || s.hidden < 4 {
        return Err(format!("no rows for {s:?}"));
    }
    // From the first expert to the last.
    let few: Vec<usize> = (0..n).map(|i| i * (s.experts - 1) / (n - 1)).collect();
    let all = few
        .iter()
        .map(|e| given(*e))
        .collect::<Result<Vec<_>, _>>()?;
    let shared = if s.shared {
        Some(given(s.experts)?)
    } else {
        None
    };
    let own = s.hidden / 3;
    let mut shared_gate = vec![0.0; if s.shared { s.hidden } else { 0 }];
    if s.shared {
        (shared_gate[own], shared_gate[0], shared_gate[s.hidden - 1]) = (LOUD, 1.0, 1.0);
    }
    let rows = names(s).into_iter().enumerate().map(|(t, name)| {
        // `alone0` has the first of all experts for its own and `alone1` the last: whether some row
        // of a step chooses one of the two is luck.
        let from = match t {
            0 => 0,
            1 => n - 2,
            _ => 3 * t + 1,
        };
        let mut at: Vec<usize> = (0..s.chosen).map(|j| (from + j) % n).collect();
        // The expert that counts in the row, and what it is there for: a row of the shared one
        // alone is made as that of a routed one is.
        let own_row = shared.as_ref().filter(|_| name.starts_with("shared"));
        let kind = own_row
            .and_then(|_| name.strip_prefix("shared-"))
            .unwrap_or(&name);
        let leads = match kind {
            "first-input" => Some(Leads::Input(0)),
            "last-input" => Some(Leads::Input(s.hidden - 1)),
            "first-inner" => Some(Leads::Inner(0)),
            "last-inner" => Some(Leads::Inner(s.inner - 1)),
            "tail" => Some(Leads::Tail),
            _ => None,
        };
        if let (None, Some(leads)) = (own_row, leads) {
            let strong = |a: &usize, b: &usize| {
                strength(&all[*a], s, leads).total_cmp(&strength(&all[*b], s, leads))
            };
            let best = (0..n).max_by(strong).unwrap_or(0);
            match at.iter().position(|a| *a == best) {
                Some(j) => at.swap(0, j),
                None => at[0] = best,
            }
        }
        let first = own_row.unwrap_or(&all[at[0]]);
        // The column that says how far the shared expert is open is no part of a solution.
        let free = |row: &[f32]| -> Vec<f64> {
            row.iter()
                .enumerate()
                .map(|(c, a)| {
                    if s.shared && c == own {
                        0.0
                    } else {
                        f64::from(*a)
                    }
                })
                .collect()
        };
        let line = |m: &[f32], c: usize| free(&m[c * s.hidden..][..s.hidden]);
        let one = |c: usize| {
            (0..s.hidden)
                .map(|i| f64::from(u8::from(i == c)))
                .collect::<Vec<f64>>()
        };
        let mut x = match leads {
            Some(Leads::Inner(c)) => solved(
                &[line(&first.gate, c), line(&first.up, c)].concat(),
                &[1.0, 1.0],
            ),
            Some(Leads::Input(c)) => one(c),
            Some(Leads::Tail) => {
                let lines: Vec<f64> = first.gate.chunks_exact(s.hidden).flat_map(free).collect();
                let size = |c: &usize| square(&first.gate[c * s.hidden..][..s.hidden]);
                let largest = (0..s.inner).max_by(|a, b| size(a).total_cmp(&size(b)));
                let of = |c: usize| {
                    if Some(c) == largest {
                        -100.0
                    } else {
                        -8.5 - (7 * c % 29) as f64 / 8.0
                    }
                };
                solved(&lines, &(0..s.inner).map(of).collect::<Vec<_>>())
            }
            None => drawn(seed.wrapping_mul(1009) + t as u64, s.hidden),
        };
        if kind != "tail" {
            let gates = times(&first.gate, &x);
            let size = (gates.iter().map(|g| g * g).sum::<f64>() / s.inner as f64).sqrt();
            if size == 0.0 {
                return Err(format!(
                    "row {name}: the expert's gates are 0 whatever the row holds there"
                ));
            }
            x.iter_mut().for_each(|x| *x *= GATES / size);
        }
        if name == "large" {
            // The two numbers that the shared gate reads beside its own are 0: as large as the
            // others they would open it by their rounding.
            (x[0], x[s.hidden - 1]) = (0.0, 0.0);
            let most = x.iter().fold(0f64, |m, x| m.max(x.abs()));
            x.iter_mut().for_each(|x| *x *= LARGE_ROW / most);
        }
        // The gate's number is what three numbers of the row give, and small weights make its first
        // and last one large: the number at `own` takes those back.
        let gate = |x: &[f64]| LOUD * x[own] + x[0] + x[s.hidden - 1];
        let want = match name.as_str() {
            "shared" => -3.0,
            "whole" => 0.5,
            name if name.starts_with("shared-") => OPENED,
            _ => SHUT,
        };
        if s.shared {
            match name.as_str() {
                "shared-gate-first" => (x[own], x[0], x[s.hidden - 1]) = (0.0, OPENED, 0.0),
                "shared-gate-last" => (x[own], x[0], x[s.hidden - 1]) = (0.0, 0.0, OPENED),
                _ => x[own] = (want - stored(x[0]) - stored(x[s.hidden - 1])) / LOUD,
            }
        }
        let x: Vec<f64> = x.into_iter().map(stored).collect();
        // As the row is stored: beside a number of 400 the one at `own` is rounded by up to 1 of
        // the gate, and a gate at 3 may lie from 1 to 5.
        let far = if want == SHUT {
            gate(&x) > SHUT / 2.0
        } else {
            (gate(&x) - want).abs() > 2.0
        };
        if s.shared && far {
            return Err(format!(
                "row {name} has the shared gate at {}, not at {want}",
                gate(&x)
            ));
        }
        if let Some(bad) = x.iter().find(|x| !x.is_finite()) {
            return Err(format!("row {name} holds {bad}"));
        }
        let mut weights = vec![0.0; s.chosen];
        match name.as_str() {
            "routed" | "whole" | "large" => {
                let sum = (s.chosen * (s.chosen + 1) / 2) as f64;
                weights
                    .iter_mut()
                    .enumerate()
                    .for_each(|(j, w)| *w = (s.chosen - j) as f64 / sum);
            }
            "cancel" => {
                let (a, b) = (result(first, &x), result(&all[at[1]], &x));
                let least = |o: &usize| {
                    if a[*o] * b[*o] < 0.0 {
                        a[*o].abs().min(b[*o].abs())
                    } else {
                        0.0
                    }
                };
                let o = (0..s.hidden)
                    .max_by(|p, q| least(p).total_cmp(&least(q)))
                    .unwrap_or(0);
                let sum = a[o].abs() + b[o].abs();
                if least(&o) == 0.0 {
                    return Err(format!(
                        "row {name}: the results of its two experts cancel in no number"
                    ));
                }
                (weights[0], weights[1]) = (b[o].abs() / sum, a[o].abs() / sum);
            }
            name if name.starts_with("shared") => {}
            _ => {
                weights[name
                    .strip_prefix("alone")
                    .and_then(|j| j.parse().ok())
                    .unwrap_or(0)] = 1.0
            }
        }
        let weights: Vec<f64> = weights.into_iter().map(|w| f64::from(w as f32)).collect();
        if let Some(bad) = weights.iter().find(|w| !w.is_finite()) {
            return Err(format!("row {name} has the weight {bad}"));
        }
        Ok(RoutedCase {
            name,
            x,
            ids: at.into_iter().map(|a| few[a]).collect(),
            weights,
        })
    });
    let (mut made, mut left_out) = (Vec::new(), Vec::new());
    for row in rows {
        match row {
            Ok(row) => made.push(row),
            Err(why) => left_out.push(why),
        }
    }
    Ok(RoutedStep {
        shared_gate,
        rows: made,
        left_out,
    })
}

/// Where a matrix of an expert starts: its port, the numbers from one expert's to the next one's,
/// and those before the first.
type Matrix = (usize, usize, usize);

/// **How a row's experts and their weights come in.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Choice {
    /// Each at a port of its own.
    Given { ids: usize, weights: usize },
    /// The unit takes them itself, by the scores at this port.
    Scored(usize),
    /// The unit makes the scores too, from the row by the router's matrix at this port, and each
    /// weight is the expert's part of the softmax over all: [`steered`].
    Routed(usize),
}

impl Choice {
    /// The choice behind the experts `ids` and the weights `weights` of a sum. The port of the row
    /// that a router reads goes to `x`.
    fn of(steps: &[UnitStep], ids: OpArg, weights: OpArg, x: &mut Vec<usize>) -> Option<Choice> {
        if let (Some(ids), Some(weights)) = (port(ids), port(weights)) {
            return Some(Choice::Given { ids, weights });
        }
        let scores = step(steps, ids, "coral/expert-choice")?.args[0];
        let shares = step(steps, weights, "coral/expert-weights")?;
        if shares.args[..] != [scores, ids] {
            return None;
        }
        if let Some(scores) = port(scores) {
            return Some(Choice::Scored(scores));
        }
        let made = step(steps, scores, "coral/matmul")?;
        if shares.words.get(2..6) != Some(&[0, 0, 1, 1]) {
            return None;
        }
        x.push(port(made.args[0])?);
        port(*made.args.get(1)?).map(Choice::Routed)
    }

    /// Writes at its ports that a row takes `ids`, of `experts`, with `weights`. By scores the
    /// weights come out divided by their sum, and as near as a score of 16 bits says them.
    fn put(self, all: &mut [PortNumbers], experts: usize, ids: &[usize], weights: Vec<f64>) {
        match self {
            Choice::Given {
                ids: at,
                weights: w,
            } => {
                all[at] = PortNumbers::Of(ids.iter().map(|e| *e as f64).collect());
                all[w] = PortNumbers::Of(weights);
            }
            Choice::Scored(at) => {
                all[at] = PortNumbers::Of(scores_for(experts, ids, &weights));
            }
            // The row says both.
            Choice::Routed(_) => {}
        }
    }
}

/// Scores by which a row takes the experts `ids`, of `experts`, with shares that stand to each
/// other as `weights` do: their logarithms, the largest 0. An expert with the weight 0 is taken
/// behind all others that are, with a share under `10^-25`.
fn scores_for(experts: usize, ids: &[usize], weights: &[f64]) -> Vec<f64> {
    let most = weights.iter().copied().fold(0.0, f64::max);
    let mut all = vec![-2048.0; experts];
    for (j, (e, w)) in ids.iter().zip(weights).enumerate() {
        let score = if *w > 0.0 {
            (w / most).ln().max(-48.0)
        } else {
            -64.0 - j as f64
        };
        all[*e] = f64::from(bf16_val(bf16_bits(score as f32)));
    }
    all
}

/// The choice's own rows for a unit that has the scores at port `at`, each over the numbers of the
/// first row of `set`.
fn choices(s: RoutedSizes, at: usize, set: &Set, unit: &dyn Unit) -> Result<Set, String> {
    let mut own = routes::choice(&[s.experts as u64, s.chosen as u64], unit)?.remove(0);
    for case in &mut own.cases {
        let mut all = set.cases[0].items[0].clone();
        all[at] = case.items[0][0].clone();
        case.items = vec![all];
    }
    own.put.clone_from(&set.put);
    Ok(own)
}

/// **The ports of a unit that gives the experts' weighted sum**, alone or with a shared expert
/// behind a gate of its own.
struct Ports {
    sizes: RoutedSizes,
    /// Every port by which the row comes in: a graph that rounds it once for the routed experts and
    /// once for the shared one reads it twice.
    x: Vec<usize>,
    choice: Choice,
    /// Gate, up and down of the routed experts, and of the shared one.
    routed: [Matrix; 3],
    shared: Option<[Matrix; 3]>,
    shared_gate: Option<usize>,
}

/// The step that gives `arg`, if its operator is `id`.
fn step<'a>(steps: &'a [UnitStep], arg: OpArg, id: &str) -> Option<&'a UnitStep> {
    let OpArg::Body(j) = arg else { return None };
    steps.get(j).filter(|s| s.id == id)
}

fn port(arg: OpArg) -> Option<usize> {
    if let OpArg::Input(p) = arg {
        Some(p)
    } else {
        None
    }
}

/// The port of the row that `arg` gives, as it is or rounded to codes.
fn row_port(steps: &[UnitStep], arg: OpArg) -> Option<usize> {
    port(step(steps, arg, "coral/quant-fp8-e4m3").map_or(arg, |s| s.args[0]))
}

/// The gate and the value, multiplied, that `arg` gives, as they are or rounded to codes.
fn activation(steps: &[UnitStep], arg: OpArg) -> Option<&UnitStep> {
    let arg = step(steps, arg, "coral/quant-fp8-e4m3").map_or(arg, |s| s.args[0]);
    step(steps, arg, "coral/gated-silu").or_else(|| step(steps, arg, "coral/gated-silu-tail"))
}

/// The matrices of `numbers` each behind `arg`: a port of nothing else, a slice of the columns of
/// one, or a run of one, and so on through slices of slices.
fn matrix(steps: &[UnitStep], arg: OpArg, numbers: usize) -> Option<Matrix> {
    if let Some(p) = port(arg) {
        return Some((p, numbers, 0));
    }
    let slice = step(steps, arg, "coral/slice")?;
    let [rows, columns, first, _] = slice.words[..] else {
        return None;
    };
    let (columns, first) = (usize::try_from(columns).ok()?, usize::try_from(first).ok()?);
    let (port, _, before) = matrix(steps, slice.args[0], columns)?;
    Some((
        port,
        if rows == 1 { numbers } else { columns },
        before + first,
    ))
}

impl Ports {
    /// The ports of the weighted sum that step `sum` gives, whatever stands beside it; `None` if
    /// its experts are not over one row, or one of their matrices is no port.
    fn of_routed(steps: &[UnitStep], sum: usize) -> Option<Ports> {
        let word = |s: &UnitStep, at: usize| usize::try_from(*s.words.get(at)?).ok();
        let down = step(steps, *steps[sum].args.get(1)?, "coral/expert-product")?;
        let act = activation(steps, down.args[0])?;
        let [gate, up] = [0, 1].map(|k| {
            act.args
                .get(k)
                .and_then(|a| step(steps, *a, "coral/expert-product"))
        });
        let (gate, up) = (gate?, up?);
        let (experts, chosen) = (word(gate, 0)?, word(gate, 1)?);
        let (hidden, inner) = (word(gate, 2)?, word(gate, 3)?);
        let mut x = vec![row_port(steps, gate.args[0])?];
        let choice = Choice::of(steps, gate.args[1], steps[sum].args[0], &mut x)?;
        if up.args[..2] != gate.args[..2] || down.args[1] != gate.args[1] {
            return None;
        }
        let routed = [
            matrix(steps, *gate.args.get(2)?, inner * hidden)?,
            matrix(steps, *up.args.get(2)?, inner * hidden)?,
            matrix(steps, *down.args.get(2)?, hidden * inner)?,
        ];
        Some(Ports {
            sizes: RoutedSizes {
                experts,
                chosen,
                hidden,
                inner,
                shared: false,
            },
            x,
            choice,
            routed,
            shared: None,
            shared_gate: None,
        })
    }

    /// `None` for a unit that is no weighted sum of experts over one row, of which all matrices are
    /// ports.
    fn of(steps: &[UnitStep]) -> Option<Ports> {
        let sum = steps.iter().position(|s| s.id == "coral/expert-sum")?;
        let mut of =
            Ports::of_routed(steps, sum).filter(|of| !matches!(of.choice, Choice::Routed(_)))?;
        let RoutedSizes { hidden, inner, .. } = of.sizes;
        if sum + 1 == steps.len() {
            return Some(of);
        }
        // The sum and the shared expert's result, which the sigmoid of its gate's number opens.
        let last = steps
            .last()
            .filter(|s| s.id == "coral/add" && s.args.len() == 2)?;
        let open = last
            .args
            .iter()
            .find_map(|a| step(steps, *a, "coral/gated-sigmoid"))?;
        let logit = step(steps, open.args[0], "coral/matmul")?;
        let down = step(steps, open.args[1], "coral/matmul")?;
        let act = activation(steps, down.args[0])?;
        let [gate, up] = [0, 1].map(|k| {
            act.args
                .get(k)
                .and_then(|a| step(steps, *a, "coral/matmul"))
        });
        let (gate, up) = (gate?, up?);
        of.x.extend([
            row_port(steps, gate.args[0])?,
            row_port(steps, up.args[0])?,
            port(logit.args[0])?,
        ]);
        of.x.sort_unstable();
        of.x.dedup();
        let one = |s: &UnitStep| matrix(steps, *s.args.get(1)?, hidden * inner);
        of.shared = Some([one(gate)?, one(up)?, one(down)?]);
        of.shared_gate = Some(port(logit.args[1])?);
        of.sizes.shared = true;
        Some(of)
    }

    /// The matrices of expert `e`, the shared one's behind the routed ones.
    fn expert(&self, unit: &dyn Unit, e: usize) -> Result<OneExpert, String> {
        let s = self.sizes;
        let (of, e) = if e == s.experts {
            (self.shared.ok_or("no shared expert")?, 0)
        } else {
            (self.routed, e)
        };
        read(unit, of, e, s.hidden * s.inner)
    }
}

/// The matrices `of` of expert `e`, each of `numbers`.
fn read(unit: &dyn Unit, of: [Matrix; 3], e: usize, numbers: usize) -> Result<OneExpert, String> {
    let one = |(port, each, first): Matrix| {
        let x = unit.weight(port, e * each + first, numbers);
        let x = x.ok_or_else(|| format!("port {port} has no matrix of expert {e}"))?;
        Ok::<_, String>(x.into_iter().map(|x| x as f32).collect())
    };
    Ok(OneExpert {
        gate: one(of[0])?,
        up: one(of[1])?,
        down: one(of[2])?,
    })
}

/// **What the row `name` is there for**, of the mistakes that the unit's operators list: a run over
/// many rows looks there first. A row for a kernel that works by expert names none, since those
/// kernels' mistakes are of the order and in no list.
fn shows(name: &str, chosen: usize) -> &'static [&'static str] {
    match name {
        "alone0" => &[
            "one-column-off",
            "next-experts-matrix",
            "next-rows-input",
            "gate-and-value-exchanged",
            "sigmoid-alone",
            "relu",
            "gate-left-out",
            "weights-left-out",
            "next-experts-weight",
            "gate-not-activated",
        ],
        "tail" | "shared-tail" => &["relu", "gelu"],
        "last-expert" => &["last-expert-left-out"],
        "first-input" | "first-inner" | "shared-first-input" | "shared-first-inner"
        | "shared-gate-first" => &["first-term-left-out"],
        "last-input" | "shared-last-input" | "shared-last-inner" | "shared-gate-last" => {
            &["last-term-left-out"]
        }
        // The row behind it opens the shared expert.
        "last-inner" => &[
            "last-term-left-out",
            "next-row-read",
            "next-rows-gate",
            "last-addend-of-the-next-row",
        ],
        "shared" => &[
            "gate-and-value-exchanged",
            "sigmoid-alone",
            "relu",
            "gelu",
            "gate-left-out",
            "twice-the-result",
            "weight-by-its-other-axis",
            "next-row-read",
            "last-addend-left-out",
            "last-addend-subtracted",
        ],
        _ if name.strip_prefix("alone").and_then(|j| j.parse().ok()) == Some(chosen - 1) => {
            &["last-expert-left-out"]
        }
        _ => &[],
    }
}

/// **The rows of a unit that gives the experts' weighted sum**, by its own ports, of which it has
/// `ports`; `None` for any other unit.
pub fn cases(
    steps: &[UnitStep],
    ports: usize,
    unit: &dyn Unit,
) -> Option<Result<JoinedCases, String>> {
    let of = Ports::of(steps)?;
    let case = |r: RoutedCase| {
        let mut all = vec![PortNumbers::Held; ports];
        of.x.iter()
            .for_each(|p| all[*p] = PortNumbers::Of(r.x.clone()));
        of.choice.put(&mut all, of.sizes.experts, &r.ids, r.weights);
        let shows = shows(&r.name, of.sizes.chosen);
        InputCase::one(r.name, shows, all)
    };
    let given = |e| of.expert(unit, e);
    let made = routed(of.sizes, &given, 1).and_then(|step| {
        // The rows and the load for a kernel that works by expert, with the same weight of the
        // shared gate.
        let own = step
            .shared_gate
            .iter()
            .position(|x| *x == LOUD)
            .unwrap_or(0);
        let mut left_out = step.left_out;
        let loads = order::loads(of.sizes, own, unit.items(), &given).unwrap_or_else(|why| {
            left_out.push(format!("the load for a kernel that works by expert: {why}"));
            vec![]
        });
        let of_step =
            |rows: Vec<RoutedCase>| rows.into_iter().map(case).collect::<Vec<InputCase>>();
        let put: Vec<_> = of
            .shared_gate
            .map(|p| (p, PortNumbers::Of(step.shared_gate.clone())))
            .into_iter()
            .collect();
        let mut sets = vec![Set {
            put: put.clone(),
            ..Set::of(of_step(step.rows))
        }];
        sets.extend(loads.into_iter().map(|load| {
            Set {
                put: put.clone(),
                cases: of_step(load.rows),
                beside: of_step(load.beside)
                    .into_iter()
                    .flat_map(|r| r.items)
                    .collect(),
            }
        }));
        // The word of the rounding behind the activation: how the inner numbers' scales are made.
        let roundings = || steps.iter().filter(|s| s.id == "coral/quant-fp8-e4m3");
        let codes = roundings()
            .find(|s| activation(steps, s.args[0]).is_some())
            .or_else(|| roundings().next())
            .map(|s| s.words[3]);
        for (name, small) in small_group::sets(&of, unit, codes) {
            let small = match small {
                Ok(small) => small,
                Err(why) => {
                    left_out.push(format!("{name}, for a rounding to codes: {why}"));
                    continue;
                }
            };
            let mut all = vec![PortNumbers::Held; ports];
            of.x.iter()
                .for_each(|p| all[*p] = PortNumbers::Of(small.x.clone()));
            of.choice
                .put(&mut all, of.sizes.experts, &small.ids, small.weights);
            sets.push(Set {
                put: small.put,
                ..Set::of(vec![InputCase::one(name, &[], all)])
            });
        }
        // The router's own rows, over the row that the first set begins with.
        if let Choice::Scored(at) = of.choice {
            let mut own = choices(of.sizes, at, &sets[0], unit)?;
            // By scores no row takes all weight from the routed experts, so one more silences them:
            // the shared one is seen by itself there.
            if of.sizes.shared {
                match halves::quiet(of.sizes, &given, &step.shared_gate) {
                    Ok(row) => own.cases.push(case(row)),
                    Err(why) => left_out.push(format!("row shared-quiet: {why}")),
                }
            }
            sets.push(own);
        }
        Ok(JoinedCases { sets, left_out })
    });
    Some(made)
}

#[path = "experts_halves.rs"]
pub mod halves;

#[path = "experts_open.rs"]
pub mod open;

#[path = "experts_steered.rs"]
mod steered;

#[path = "order.rs"]
mod order;

#[path = "small_group.rs"]
mod small_group;

#[cfg(test)]
#[path = "experts_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "experts_fp8_tests.rs"]
mod fp8_tests;

#[cfg(test)]
#[path = "order_fp8_tests.rs"]
mod order_fp8_tests;

#[cfg(test)]
#[path = "scale_fp8_tests.rs"]
mod scale_fp8_tests;
