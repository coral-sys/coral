//! **Inputs for the routed experts over two GPUs**, each with half of every expert's inner numbers,
//! the shared one's too: one unit, whose value adds the two halves' results. The rows are those of
//! the whole experts ([`super::routed`]), given each expert's two halves joined; both GPUs hold the
//! same rows and the same choice.
//!
//! What the pair needs beside them: the first and the last inner number of each half alone, of a
//! routed expert's and of the shared one's, for a loop on one GPU that leaves it out. So four rows
//! are made of the halves in the other order.
//!
//! **A unit that chooses the experts itself** gets no list and no weights but the scores that give
//! them (`scored`). A choice stands with its best expert first, so no row can give all the weight
//! to a later place: where the whole experts have such a row, the experts up to that place weigh
//! alike. And the weights are 1 in all, so no row takes them from the routed experts. One more row,
//! `shared-quiet` (`quiet`), silences them instead: the expert that has all the weight has every
//! gate far under 0, where `silu` leaves nothing, and the shared one is seen by itself.
use super::*;

/// How far under the best score an expert of no weight stands. Its weight is nothing beside 1, in
/// 32 bits too.
const NO_WEIGHT: f64 = 60.0;
/// How far under the last one taken the others stand: so near that weights which are not divided by
/// their sum are others, and too far for a tie.
const NOT_TAKEN: f64 = 1.0;

/// The gates of a silenced expert: `silu` leaves a hundred-thousandth of such a number.
const SILENT: f64 = -14.0;
/// The shared expert's gates beside it lie around the first number, at most the second one away:
/// there `silu` leaves five times what `gelu` does, and beside a gate over 0 the two are nearly
/// alike.
const DIFFER: [f64; 2] = [-2.0, 1.0];
/// The number of its own gate there: the sigmoid of twice this is under half of its sigmoid, and
/// over 0 the two are nearly alike.
const HALF_OPEN: f64 = -1.0;
/// What a silenced expert may still give, beside the shared one's result.
const HEARD: f64 = 1.0 / 256.0;
/// The routed experts that are tried for it.
const TRIED: usize = 4;

/// The size of a result: the root of its mean square.
fn size(of: &[f64]) -> f64 {
    (of.iter().map(|x| x * x).sum::<f64>() / of.len() as f64).sqrt()
}

/// One GPU's part: its rows, its list of the experts taken, and its half of each matrix.
#[derive(Clone, Copy)]
struct Half {
    x: usize,
    routed: [Matrix; 3],
    shared: [Matrix; 3],
}

/// Where the choice of the experts comes from, one for both GPUs.
#[derive(Clone, Copy)]
enum Choice {
    /// Each GPU's port of the list, and the one of the weights.
    Given { ids: [usize; 2], weights: usize },
    /// The port of the scores, from which the unit makes both.
    Scored(usize),
}

/// The ports of the unit.
struct Ports {
    /// Of the whole experts.
    sizes: RoutedSizes,
    choice: Choice,
    shared_gate: usize,
    halves: [Half; 2],
}

/// The two parts that `arg` adds.
fn parts(steps: &[UnitStep], arg: OpArg) -> Option<[OpArg; 2]> {
    step(steps, arg, "coral/add")?.args[..].try_into().ok()
}

/// The choice by which the products read `ids`, one operand a GPU, and the sum `weights`. `None`
/// where the two are not of one choice.
fn choice(steps: &[UnitStep], ids: [OpArg; 2], weights: OpArg) -> Option<Choice> {
    if let ([OpArg::Input(a), OpArg::Input(b)], OpArg::Input(weights)) = (ids, weights) {
        return Some(Choice::Given {
            ids: [a, b],
            weights,
        });
    }
    let (list, of) = (
        step(steps, ids[0], "coral/expert-choice")?,
        step(steps, weights, "coral/expert-weights")?,
    );
    // The softmax of the scores, over those taken alone.
    let one = ids[0] == ids[1]
        && of.args == [list.args[0], ids[0]]
        && of.words.get(2..6) == Some(&[0, 1, 1, 1]);
    port(list.args[0]).filter(|_| one).map(Choice::Scored)
}

/// **The scores of `experts` experts whose choice is `ids` with the weights `weights`**, the best
/// one first.
fn scored(experts: usize, ids: &[usize], weights: &[f64]) -> Vec<f64> {
    let most = weights.iter().copied().fold(0.0, f64::max);
    let score = |w: &f64| {
        if *w > 0.0 {
            (w / most).ln().max(-NO_WEIGHT)
        } else {
            -NO_WEIGHT
        }
    };
    let taken: Vec<f64> = weights.iter().map(score).collect();
    let mut all = vec![taken.iter().copied().fold(0.0, f64::min) - NOT_TAKEN; experts];
    ids.iter().zip(taken).for_each(|(e, score)| all[*e] = score);
    all.into_iter().map(stored).collect()
}

impl Ports {
    /// `None` for any other unit.
    fn of(steps: &[UnitStep]) -> Option<Ports> {
        let word = |s: &UnitStep, at: usize| usize::try_from(*s.words.get(at)?).ok();
        let last = steps
            .last()
            .filter(|s| s.id == "coral/add" && s.args.len() == 2)?;
        let sum = last
            .args
            .iter()
            .find_map(|a| step(steps, *a, "coral/expert-sum"))?;
        let open = last
            .args
            .iter()
            .find_map(|a| step(steps, *a, "coral/gated-sigmoid"))?;
        let logit = step(steps, open.args[0], "coral/matmul")?;
        let (routed, shared) = (
            parts(steps, *sum.args.get(1)?)?,
            parts(steps, *open.args.get(1)?)?,
        );
        let first = step(
            steps,
            step(steps, routed[0], "coral/expert-product")?.args[0],
            "coral/gated-silu",
        )?;
        let gate = step(steps, first.args[0], "coral/expert-product")?;
        let (experts, chosen) = (word(gate, 0)?, word(gate, 1)?);
        let (hidden, half) = (word(gate, 2)?, word(gate, 3)?);
        let numbers = hidden * half;
        let one = |q: usize| {
            // The three products of a half, routed or shared: the operand that holds the matrix is
            // the last one.
            let of = |down: OpArg, id: &str| {
                let down = step(steps, down, id)?;
                let act = step(steps, down.args[0], "coral/gated-silu")?;
                let [gate, up] = [step(steps, act.args[0], id)?, step(steps, act.args[1], id)?];
                let behind = |s: &UnitStep| matrix(steps, *s.args.last()?, numbers);
                (gate.args[0] == up.args[0])
                    .then_some((gate, [behind(gate)?, behind(up)?, behind(down)?]))
            };
            let (gate, routed) = of(routed[q], "coral/expert-product")?;
            let (own, shared) = of(shared[q], "coral/matmul")?;
            let x = port(gate.args[0])?;
            (own.args[0] == gate.args[0]).then_some((Half { x, routed, shared }, gate.args[1]))
        };
        let ((zero, of_zero), (other, of_other)) = (one(0)?, one(1)?);
        let halves = [zero, other];
        // The gate reads the row that the experts read: another port would keep what the step left
        // there.
        if !halves
            .iter()
            .any(|half| port(logit.args[0]) == Some(half.x))
        {
            return None;
        }
        Some(Ports {
            sizes: RoutedSizes {
                experts,
                chosen,
                hidden,
                inner: 2 * half,
                shared: true,
            },
            choice: choice(steps, [of_zero, of_other], sum.args[0])?,
            shared_gate: port(logit.args[1])?,
            halves,
        })
    }

    /// Expert `e` whole, the half of GPU `first` in front.
    fn expert(&self, unit: &dyn Unit, first: usize, e: usize) -> Result<OneExpert, String> {
        let s = self.sizes;
        let half = |q: usize| {
            let of = self.halves[q];
            let (of, e) = if e == s.experts {
                (of.shared, 0)
            } else {
                (of.routed, e)
            };
            read(unit, of, e, s.hidden * s.inner / 2)
        };
        let (a, b) = (half(first)?, half(1 - first)?);
        let columns = a.down.chunks(s.inner / 2).zip(b.down.chunks(s.inner / 2));
        Ok(OneExpert {
            gate: [a.gate, b.gate].concat(),
            up: [a.up, b.up].concat(),
            down: columns.flat_map(|(a, b)| [a, b].concat()).collect(),
        })
    }
}

/// **The row in which the routed experts are silent and the shared one speaks**, for a unit that
/// chooses by scores: one routed expert has all the weight, and the row gives each of its gates
/// [`SILENT`]. The same row gives the shared expert's gates numbers around -2 ([`DIFFER`]), and its
/// own gate [`HALF_OPEN`]. So what a kernel does wrong with the shared expert stands beside nothing
/// else. `shared_gate` is the weight of that gate in the rows, and `expert` reads an expert whole.
///
/// # Errors
/// Fewer numbers in a row than gates to set, no routed expert that a row silences, or a gate that
/// the stored row does not open so.
pub(super) fn quiet(
    s: RoutedSizes,
    expert: &dyn Fn(usize) -> Result<OneExpert, String>,
    shared_gate: &[f64],
) -> Result<RoutedCase, String> {
    let own = shared_gate
        .iter()
        .position(|w| *w == LOUD)
        .ok_or("the shared gate's weight has no large number")?;
    if s.hidden <= 2 * s.inner {
        return Err(format!(
            "a row of {} numbers does not set {} gates",
            s.hidden,
            2 * s.inner
        ));
    }
    let shared = expert(s.experts)?;
    // The number at `own` says how far the shared expert is open, and nothing else.
    let lines = |of: &OneExpert| -> Vec<f64> {
        of.gate
            .iter()
            .enumerate()
            .map(|(i, w)| {
                if i % s.hidden == own {
                    0.0
                } else {
                    f64::from(*w)
                }
            })
            .collect()
    };
    let spread = drawn(77, s.inner)
        .into_iter()
        .map(|g| DIFFER[0] + DIFFER[1] * g);
    let want: Vec<f64> = vec![SILENT; s.inner].into_iter().chain(spread).collect();
    let n = s.experts.min(s.chosen + TRIED);
    let few: Vec<usize> = (0..n).map(|i| i * (s.experts - 1) / (n - 1)).collect();
    let mut least: Option<(f64, usize, Vec<f64>)> = None;
    for e in few.iter().take(TRIED) {
        let routed = expert(*e)?;
        let mut x = solved(&[lines(&routed), lines(&shared)].concat(), &want);
        x[own] = (HALF_OPEN - stored(x[0]) - stored(x[s.hidden - 1])) / LOUD;
        let x: Vec<f64> = x.into_iter().map(stored).collect();
        let open: f64 = shared_gate.iter().zip(&x).map(|(w, x)| w * x).sum();
        // As the row is stored: a number at `own` that was rounded away opens the gate elsewhere.
        if x.iter().any(|x| !x.is_finite()) || !(-2.0..=-0.25).contains(&open) {
            continue;
        }
        let heard = size(&result(&routed, &x)) * (1.0 + (-open).exp()) / size(&result(&shared, &x));
        if least.as_ref().is_none_or(|(of, ..)| heard < *of) {
            least = Some((heard, *e, x));
        }
        if heard <= HEARD {
            break;
        }
    }
    let (heard, silent, x) =
        least.ok_or("no row silences a routed expert with the shared one's gate half open")?;
    if heard > HEARD {
        return Err(format!(
            "the most silent routed expert, {silent}, still gives {heard:.4} of the shared one's"
        ));
    }
    let ids: Vec<usize> = [silent]
        .into_iter()
        .chain(few.into_iter().filter(|e| *e != silent))
        .take(s.chosen)
        .collect();
    let weights = (0..s.chosen).map(|j| f64::from(u8::from(j == 0))).collect();
    Ok(RoutedCase {
        name: "shared-quiet".into(),
        x,
        ids,
        weights,
    })
}

/// **The rows of a unit that gives the experts' weighted sum from two GPUs' halves**, by its own
/// ports, of which it has `ports`; `None` for any other unit.
pub fn cases(
    steps: &[UnitStep],
    ports: usize,
    unit: &dyn Unit,
) -> Option<Result<JoinedCases, String>> {
    let of = Ports::of(steps)?;
    let made = |first: usize| routed(of.sizes, &|e| of.expert(unit, first, e), 1);
    let case = |r: RoutedCase| {
        let mut all = vec![PortNumbers::Held; ports];
        for half in of.halves {
            all[half.x] = PortNumbers::Of(r.x.clone());
        }
        match of.choice {
            Choice::Given { ids, weights } => {
                let list: Vec<f64> = r.ids.iter().map(|e| *e as f64).collect();
                ids.iter()
                    .for_each(|p| all[*p] = PortNumbers::Of(list.clone()));
                all[weights] = PortNumbers::Of(r.weights);
            }
            Choice::Scored(scores) => {
                // All the weight at a later place: here every place up to it has as much.
                let alone = r
                    .name
                    .strip_prefix("alone")
                    .and_then(|j| j.parse::<usize>().ok());
                let alike = |j: usize| {
                    (0..r.ids.len())
                        .map(|k| f64::from(u8::from(k <= j)))
                        .collect()
                };
                let weights: Vec<f64> = alone.map_or(r.weights, alike);
                all[scores] = PortNumbers::Of(scored(of.sizes.experts, &r.ids, &weights));
            }
        }
        InputCase::one(r.name, &[], all)
    };
    let named = |mut r: RoutedCase| {
        r.name = match r.name.as_str() {
            "first-inner" => "first-inner of GPU 1".into(),
            "last-inner" => "last-inner of GPU 0".into(),
            "shared-first-inner" => "shared-first-inner of GPU 1".into(),
            "shared-last-inner" => "shared-last-inner of GPU 0".into(),
            _ => return None,
        };
        Some(r)
    };
    let set = || {
        let (whole, turned) = (made(0)?, made(1)?);
        // The rows and the load for a kernel that works by expert, as the whole experts have them.
        let own = whole
            .shared_gate
            .iter()
            .position(|x| *x == LOUD)
            .unwrap_or(0);
        let mut left_out = whole.left_out;
        left_out.extend(
            turned
                .left_out
                .into_iter()
                .map(|why| format!("the halves in the other order: {why}")),
        );
        let loads = order::loads(of.sizes, own, unit.items(), &|e| of.expert(unit, 0, e))
            .unwrap_or_else(|why| {
                left_out.push(format!("the load for a kernel that works by expert: {why}"));
                vec![]
            });
        let quiet = match of.choice {
            Choice::Scored(_) => quiet(of.sizes, &|e| of.expert(unit, 0, e), &whole.shared_gate),
            Choice::Given { .. } => Err(String::new()),
        };
        let quiet = quiet.map_err(|why| {
            if !why.is_empty() {
                left_out.push(format!("row shared-quiet: {why}"));
            }
        });
        let put = vec![(of.shared_gate, PortNumbers::Of(whole.shared_gate))];
        let rows = whole
            .rows
            .into_iter()
            .chain(quiet)
            .chain(turned.rows.into_iter().filter_map(named))
            .map(case)
            .collect();
        let mut sets = vec![Set {
            put: put.clone(),
            ..Set::of(rows)
        }];
        sets.extend(loads.into_iter().map(|load| {
            Set {
                put: put.clone(),
                cases: load.rows.into_iter().map(case).collect(),
                beside: load
                    .beside
                    .into_iter()
                    .flat_map(|r| case(r).items)
                    .collect(),
            }
        }));
        Ok(JoinedCases { sets, left_out })
    };
    Some(set())
}

#[cfg(test)]
#[path = "experts_halves_tests.rs"]
mod tests;
