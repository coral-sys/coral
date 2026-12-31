//! **Inputs for routed experts beside one that every row takes and that no gate weighs**, whole or
//! in pieces, each with a part of its inner numbers: the unit adds what the pieces give, and adds
//! that to the routed experts' weighted sum.
//!
//! No number of a row shuts that expert, so it would hide the routed ones in most rows. What a row
//! can set are the routed experts' weights, numbers of 32 bits:
//! - **the routed experts' rows** are those of [`super::routed`] without a shared one. Their
//!   weights are times a power of two, so that what they give is 1,024 times what the shared one
//!   gives beside them, whose right result is part of the sum there. In `whole` the two are alike
//!   in size.
//! - **the shared expert's rows** have the weight 0 for each routed one: `shared`, and one for each
//!   end of a loop: the first and the last number of the row, and the first and the last inner
//!   number of each piece, since a piece is computed by a loop of its own;
//! - **a low gate of each piece**: one inner number has its gate at -2, where `silu` leaves five
//!   times what `gelu` does, and the others are next to nothing. In the rows before, a gate that
//!   differs so stands among all the others, and what 2,816 of them may be off by hides it.
//!
//! **No row lays all gates of the shared expert where `silu` leaves next to nothing**, as `tail`
//! does for a routed one: a row sets as many gates as it has numbers itself, and the shared expert
//! may have more. A kernel that cuts there is told by `tail` where the shared expert's pieces and
//! the routed experts go through one launch: in the contracts `halved_experts_*` of the H100 that
//! is the launch `silu` (`silu_and_mul`, one block a choice of a row), whose choices are the routed
//! experts and behind them the pieces. A unit whose shared expert has a launch of its own for it is
//! not asked that here.
//!
//! **Where the unit takes the experts itself**, no weight is above 1 or 0 for all
//! (`experts_steered.rs` has what then becomes of these rows). By a router's matrix a row's numbers
//! have to say the experts too. By scores at a port they stay as they are; one more row,
//! `last-expert`, has all the weight at its experts and shows whether the last one is left out; and
//! the choice's own rows (`routes.rs`) come behind them, each over the numbers of the first row.
use super::steered::{Keeps, Router};
use super::*;
use std::cell::RefCell;
use std::collections::BTreeMap;

/// How much larger than the shared expert's result the routed ones' is in a row of theirs.
const OVER: f64 = 1024.0;

/// What a low gate and its value are.
const LOW: [f64; 2] = [-2.0, 2.0];

/// The gate and the value of the number by which the last expert of a row speaks.
const ALONE: [f64; 2] = [2.0, 2.0];

/// How far above the other experts one stands in the scores of a row for its low gate. In
/// DeepSeek-V2-Lite's first and last layer with experts a gate by `gelu` lies some four times past
/// its room at 4 and 6, reckoned by hand. Where a row is far shorter than an expert is wide, none
/// of these shows it: the row that steers the router moves all the expert's numbers.
const LEADS: [f64; 3] = [2.0, 4.0, 6.0];

/// A row for a low gate, the two lines that make it, one behind the other, and how much the number
/// leaves beside what the row's length lets the others give.
struct LowGate {
    x: Vec<f64>,
    lines: Vec<f64>,
    loud: f64,
}

/// The ports of the unit.
struct Open {
    routed: Ports,
    /// Of each piece of the shared expert how many numbers it has inside, and its gate, up and
    /// down.
    pieces: Vec<(usize, [Matrix; 3])>,
}

/// The size of a result: the root of its mean square.
fn size(of: &[f64]) -> f64 {
    (of.iter().map(|x| x * x).sum::<f64>() / of.len() as f64).sqrt()
}

/// The power of two next to `x`.
fn power(x: f64) -> f64 {
    x.log2().round().exp2()
}

impl Open {
    /// `None` for any other unit.
    fn of(steps: &[UnitStep]) -> Option<Open> {
        let word = |s: &UnitStep, at: usize| usize::try_from(*s.words.get(at)?).ok();
        let sum = steps.iter().position(|s| s.id == "coral/expert-sum")?;
        let mut routed = Ports::of_routed(steps, sum)?;
        let hidden = routed.sizes.hidden;
        let last = steps
            .last()
            .filter(|s| s.id == "coral/add" && s.args.len() == 2)?;
        let of_routed = last.args.iter().position(|a| *a == OpArg::Body(sum))?;
        let (mut pieces, mut more) = (Vec::new(), vec![last.args[1 - of_routed]]);
        while let Some(arg) = more.pop() {
            if let Some(add) = step(steps, arg, "coral/add") {
                more.extend(add.args.iter().rev());
                continue;
            }
            let down = step(steps, arg, "coral/matmul")?;
            let act = activation(steps, down.args[0])?;
            let [gate, up] = [0, 1].map(|k| {
                act.args
                    .get(k)
                    .and_then(|a| step(steps, *a, "coral/matmul"))
            });
            let (gate, up) = (gate?, up?);
            let inner = word(gate, 1)?;
            if gate.args[0] != up.args[0] || (word(gate, 0)?, word(gate, 2)?) != (1, hidden) {
                return None;
            }
            routed.x.push(row_port(steps, gate.args[0])?);
            let one = |s: &UnitStep| matrix(steps, *s.args.get(1)?, hidden * inner);
            pieces.push((inner, [one(gate)?, one(up)?, one(down)?]));
        }
        routed.x.sort_unstable();
        routed.x.dedup();
        Some(Open { routed, pieces })
    }

    /// The shared expert, its pieces joined in their order.
    fn shared(&self, unit: &dyn Unit) -> Result<OneExpert, String> {
        let hidden = self.routed.sizes.hidden;
        let pieces: Vec<OneExpert> = self
            .pieces
            .iter()
            .map(|(inner, of)| read(unit, *of, 0, hidden * inner))
            .collect::<Result<_, _>>()?;
        let down = |o: usize| {
            pieces
                .iter()
                .zip(&self.pieces)
                .flat_map(move |(p, (n, _))| &p.down[o * n..][..*n])
        };
        Ok(OneExpert {
            gate: pieces.iter().flat_map(|p| &p.gate).copied().collect(),
            up: pieces.iter().flat_map(|p| &p.up).copied().collect(),
            down: (0..hidden).flat_map(down).copied().collect(),
        })
    }

    /// **The rows in which `shared` speaks alone**, and what makes each the row that it is; `ids`
    /// are the experts of no weight.
    fn alone(&self, shared: &OneExpert, ids: &[usize]) -> Vec<Result<(RoutedCase, Keeps), String>> {
        let hidden = self.routed.sizes.hidden;
        let mut all = vec![("shared".to_string(), None)];
        all.extend(
            [("first", 0), ("last", hidden - 1)]
                .map(|(end, c)| (format!("shared-{end}-input"), Some(Leads::Input(c)))),
        );
        let mut first = 0;
        for (k, (inner, _)) in self.pieces.iter().enumerate() {
            for (end, c) in [("first", first), ("last", first + inner - 1)] {
                all.push((
                    format!("shared-{end}-inner of piece {k}"),
                    Some(Leads::Inner(c)),
                ));
            }
            first += inner;
        }
        let line = |m: &[f32], c: usize| {
            m[c * hidden..][..hidden]
                .iter()
                .map(|a| f64::from(*a))
                .collect::<Vec<_>>()
        };
        let finished = |name: String, x: Vec<f64>, gates: f64, keeps: Keeps| match x
            .iter()
            .find(|x| !x.is_finite())
        {
            Some(bad) => Err(format!(
                "row {name} holds {bad}: the shared expert's gates are {gates} there"
            )),
            None => Ok((
                RoutedCase {
                    name,
                    x,
                    ids: ids.to_vec(),
                    weights: vec![0.0; ids.len()],
                },
                keeps,
            )),
        };
        let row = |(name, leads): (String, Option<Leads>)| {
            let x = match leads {
                Some(Leads::Inner(c)) => solved(
                    &[line(&shared.gate, c), line(&shared.up, c)].concat(),
                    &[1.0, 1.0],
                ),
                Some(Leads::Input(c)) => (0..hidden).map(|i| f64::from(u8::from(i == c))).collect(),
                Some(Leads::Tail) | None => drawn(0x5a4e_d000, hidden),
            };
            let gates = size(&times(&shared.gate, &x));
            let x: Vec<f64> = x.into_iter().map(|x| stored(x * GATES / gates)).collect();
            let keeps = match leads {
                Some(Leads::Inner(c)) => {
                    Keeps::Lines([line(&shared.gate, c), line(&shared.up, c)].concat())
                }
                Some(Leads::Input(c)) => Keeps::Number(c),
                Some(Leads::Tail) | None => Keeps::Nothing,
            };
            finished(name, x, gates, keeps)
        };
        let mut first = 0;
        let low = self.pieces.iter().enumerate().map(|(k, (inner, _))| {
            let of = first..first + inner;
            first = of.end;
            let name = format!("shared-low-gate of piece {k}");
            let low = low_gate(shared, hidden, of).map_err(|why| format!("row {name}: {why}"))?;
            finished(name, low.x, LOW[0], Keeps::Lines(low.lines))
        });
        let low: Vec<_> = low.collect();
        all.into_iter().map(row).chain(low).collect()
    }
}

/// How loud the inner number `c` of `expert` is in the shortest row that gives it its gate and its
/// value: what its column of the way down holds, for the length of that row.
fn clear(expert: &OneExpert, hidden: usize, c: usize) -> f64 {
    let inside = expert.gate.len() / hidden;
    let long: f64 = [&expert.gate, &expert.up]
        .iter()
        .map(|m| square(&m[c * hidden..][..hidden]).recip())
        .sum();
    let leaves: f64 = expert
        .down
        .iter()
        .skip(c)
        .step_by(inside)
        .map(|a| f64::from(*a).powi(2))
        .sum();
    leaves / long
}

/// **A short row by which one of the inner numbers `of` of `expert` has the gate and the value
/// [`LOW`]**, and that number's two lines: the one that leaves the expert loudest so. The longer
/// the row, the more the others give.
///
/// # Errors
/// No number, or one whose lines have no such row: two that are nearly one, or zeros.
fn low_gate(
    expert: &OneExpert,
    hidden: usize,
    of: std::ops::Range<usize>,
) -> Result<LowGate, String> {
    let c = of
        .max_by(|a, b| clear(expert, hidden, *a).total_cmp(&clear(expert, hidden, *b)))
        .ok_or("a piece without a number")?;
    let lines = [&expert.gate, &expert.up].map(|m| &m[c * hidden..][..hidden]);
    let wide = lines.map(|line| line.iter().map(|a| f64::from(*a)).collect::<Vec<f64>>());
    let x: Vec<f64> = solved(&wide.concat(), &LOW)
        .into_iter()
        .map(stored)
        .collect();
    // As the row is stored.
    let [gate, up] = lines.map(|line| dot(line, &x));
    if !((gate - LOW[0]).abs() < 0.5 && (up - LOW[1]).abs() < 0.5) {
        return Err(format!(
            "number {c} has the gate {gate} and the value {up}, not {LOW:?}"
        ));
    }
    Ok(LowGate {
        x,
        lines: wide.concat(),
        loud: clear(expert, hidden, c),
    })
}

/// `row` with weights by which its experts give `over` times as much as `shared` does beside them.
///
/// # Errors
/// What `given` says, and a row for which one of the two gives nothing.
fn louder(
    mut row: RoutedCase,
    over: f64,
    shared: &OneExpert,
    given: &dyn Fn(usize) -> Result<OneExpert, String>,
) -> Result<(RoutedCase, f64), String> {
    let mut own = vec![0.0; row.x.len()];
    for (e, w) in row.ids.iter().zip(&row.weights).filter(|x| *x.1 != 0.0) {
        own.iter_mut()
            .zip(result(&given(*e)?, &row.x))
            .for_each(|(own, x)| *own += w * x);
    }
    let by = power(over * size(&result(shared, &row.x)) / size(&own));
    if !by.is_normal() {
        return Err(format!(
            "row {}: its experts or the shared one give nothing",
            row.name
        ));
    }
    row.weights.iter_mut().for_each(|w| *w *= by);
    match row.weights.iter().find(|w| !(**w as f32).is_finite()) {
        Some(bad) => Err(format!("row {} has the weight {bad}", row.name)),
        None => Ok((row, by)),
    }
}

/// **The rows of a unit that gives the experts' weighted sum and an expert without a gate**, by its
/// own ports, of which it has `ports`; `None` for any other unit.
pub fn cases(
    steps: &[UnitStep],
    ports: usize,
    unit: &dyn Unit,
) -> Option<Result<JoinedCases, String>> {
    let of = Open::of(steps)?;
    let sizes = of.routed.sizes;
    // A row reads its experts again, to weigh them.
    let known = RefCell::new(BTreeMap::<usize, OneExpert>::new());
    let given = |e: usize| -> Result<OneExpert, String> {
        if let Some(one) = known.borrow().get(&e) {
            return Ok(one.clone());
        }
        let one = of.routed.expert(unit, e)?;
        known.borrow_mut().insert(e, one.clone());
        Ok(one)
    };
    let case = |r: RoutedCase| {
        let mut all = vec![PortNumbers::Held; ports];
        of.routed
            .x
            .iter()
            .for_each(|p| all[*p] = PortNumbers::Of(r.x.clone()));
        match of.routed.choice {
            // The scores of all experts, as [`Router`] laid them.
            Choice::Scored(at) => all[at] = PortNumbers::Of(r.weights),
            choice => choice.put(&mut all, sizes.experts, &r.ids, r.weights),
        }
        let shows = shows(&r.name, sizes.chosen);
        InputCase::one(r.name, shows, all)
    };
    let set = || {
        let shared = of.shared(unit)?;
        let step = routed(sizes, &given, 1)?;
        if let Some(router) = Router::of(sizes, unit, of.routed.choice)? {
            return steered(&of, &shared, step, &router, &given, unit, &case);
        }
        let mut left_out = step.left_out;
        let over = |name: &str| if name == "whole" { 1.0 } else { OVER };
        let ids = step
            .rows
            .first()
            .ok_or("no row for the routed experts")?
            .ids
            .clone();
        let louder_rows = step.rows.into_iter().map(|r| {
            let over = over(&r.name);
            louder(r, over, &shared, &given).map(|x| x.0)
        });
        let mut made = Vec::new();
        let alone = of.alone(&shared, &ids).into_iter().map(|r| r.map(|r| r.0));
        for r in louder_rows.chain(alone) {
            match r {
                Ok(r) => made.push(case(r)),
                Err(why) => left_out.push(why),
            }
        }
        let mut sets = vec![Set::of(made)];
        // The load for a kernel that works by expert: each counts alike there, the shared one too.
        // The first row says how much for all of them, since a step may have thousands.
        let loads = order::loads(sizes, 0, unit.items(), &given).unwrap_or_else(|why| {
            left_out.push(format!("the load for a kernel that works by expert: {why}"));
            vec![]
        });
        for load in loads {
            let by = match load
                .rows
                .first()
                .map(|first| louder(first.clone(), 1.0, &shared, &given))
            {
                Some(Ok((_, by))) => by,
                Some(Err(why)) => {
                    left_out.push(format!("the load for a kernel that works by expert: {why}"));
                    continue;
                }
                None => continue,
            };
            let louder = |mut r: RoutedCase| {
                r.weights.iter_mut().for_each(|w| *w *= by);
                case(r)
            };
            sets.push(Set {
                cases: load.rows.into_iter().map(louder).collect(),
                beside: load
                    .beside
                    .into_iter()
                    .flat_map(|r| louder(r).items)
                    .collect(),
                ..Set::default()
            });
        }
        if steps.iter().any(|s| s.id == "coral/quant-fp8-e4m3") {
            left_out.push(
                "a rounding to codes beside an expert without a gate: no row rests on it".into(),
            );
        }
        Ok(JoinedCases { sets, left_out })
    };
    Some(set())
}

/// **The sets of a unit that takes the experts itself**: the rows of `step` that a router's row can
/// be, the shared expert's, a low gate of the first expert, the loads for a kernel that works by
/// expert, and behind them the choice's own rows where the scores have a port.
fn steered(
    of: &Open,
    shared: &OneExpert,
    step: RoutedStep,
    router: &Router,
    given: &dyn Fn(usize) -> Result<OneExpert, String>,
    unit: &dyn Unit,
    case: &dyn Fn(RoutedCase) -> InputCase,
) -> Result<JoinedCases, String> {
    let (sizes, mut left_out) = (of.routed.sizes, step.left_out);
    let ids = step
        .rows
        .first()
        .ok_or("no row for the routed experts")?
        .ids
        .clone();
    let hidden = sizes.hidden;
    let mut made: Vec<Result<RoutedCase, String>> = Vec::new();
    for r in step.rows {
        let keeps = match r.name.as_str() {
            // The shared expert beside it hides what a routed one gives in its tail, and a rounding
            // that is lost where two of them cancel. The low gate stands for the first.
            "tail" | "cancel" => continue,
            // Its numbers are so large that rounding one to 16 bits moves each score by more than
            // two of them differ.
            "large" => {
                made.push(router.taken(r));
                continue;
            }
            "first-input" => Keeps::Number(0),
            "last-input" => Keeps::Number(hidden - 1),
            name @ ("first-inner" | "last-inner") => {
                let first = given(r.ids[0])?;
                let c = if name == "first-inner" {
                    0
                } else {
                    sizes.inner - 1
                };
                let lines = [&first.gate, &first.up].map(|m| &m[c * hidden..][..hidden]);
                Keeps::Lines(lines.concat().iter().map(|a| f64::from(*a)).collect())
            }
            _ => Keeps::Nothing,
        };
        made.push(router.row(r, &keeps));
    }
    for r in of.alone(shared, &ids) {
        made.push(r.and_then(|(r, keeps)| router.row(r, &keeps)));
    }
    // The last one that is taken speaks in its loudest number alone, and weighs as much as the
    // others: with a small share beside the shared expert nothing shows that it is left out.
    if let Some(last) = ids.last() {
        let own = given(*last)?;
        let c = (0..sizes.inner)
            .max_by(|a, b| clear(&own, hidden, *a).total_cmp(&clear(&own, hidden, *b)))
            .ok_or("an expert without a number inside")?;
        let lines = [&own.gate, &own.up].map(|m| &m[c * hidden..][..hidden]);
        let lines: Vec<f64> = lines.concat().into_iter().map(f64::from).collect();
        let row = RoutedCase {
            name: "last-expert".into(),
            x: solved(&lines, &ALONE).into_iter().map(stored).collect(),
            ids: ids.clone(),
            weights: vec![],
        };
        made.extend(router.all_weight(row));
    }
    // The expert whose number is loudest leads. The further it does, the more it counts and the
    // longer is the row, by which its other numbers grow: which of the two weighs more is the
    // matrices' matter.
    let mut loudest: Option<(f64, usize, LowGate)> = None;
    for (j, e) in ids.iter().enumerate() {
        match low_gate(&given(*e)?, hidden, 0..sizes.inner) {
            Ok(low) if loudest.as_ref().is_none_or(|(most, ..)| low.loud > *most) => {
                loudest = Some((low.loud, j, low));
            }
            Ok(_) => {}
            Err(why) => left_out.push(format!("row low-gate of expert {e}: {why}")),
        }
    }
    if let Some((_, j, low)) = loudest {
        let mut ids = ids;
        ids.swap(0, j);
        for lead in LEADS {
            let row = RoutedCase {
                name: format!("low-gate led by {lead}"),
                x: low.x.clone(),
                ids: ids.clone(),
                weights: vec![],
            };
            made.push(router.led(row, lead, &Keeps::Lines(low.lines.clone())));
        }
    }
    let mut rows = Vec::new();
    for r in made {
        match r {
            Ok(r) => rows.push(case(r)),
            Err(why) => left_out.push(why),
        }
    }
    let mut sets = vec![Set::of(rows)];
    let loads = order::loads(sizes, 0, unit.items(), given).and_then(|loads| {
        let turned = |rows: Vec<RoutedCase>| -> Result<Vec<InputCase>, String> {
            rows.into_iter()
                .map(|r| router.row(r, &Keeps::Nothing).map(case))
                .collect()
        };
        let set = |load: order::Load| {
            Ok(Set {
                cases: turned(load.rows)?,
                beside: turned(load.beside)?
                    .into_iter()
                    .flat_map(|r| r.items)
                    .collect(),
                ..Set::default()
            })
        };
        loads
            .into_iter()
            .map(set)
            .collect::<Result<Vec<_>, String>>()
    });
    match loads {
        Ok(loads) => sets.extend(loads),
        Err(why) => left_out.push(format!("the load for a kernel that works by expert: {why}")),
    }
    if let Choice::Scored(at) = of.routed.choice {
        let own = choices(sizes, at, &sets[0], unit)?;
        sets.push(own);
    }
    Ok(JoinedCases { sets, left_out })
}

#[cfg(test)]
#[path = "experts_open_tests.rs"]
mod tests;
