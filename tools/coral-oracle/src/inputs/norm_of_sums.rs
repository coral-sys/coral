//! **Rows for a norm whose mistakes hide in the sum that it goes into**, in two forms:
//! - a unit computes `norm(r + norm(a))` and stores nothing before the last norm, which takes out
//!   what all of its row has in common. So a wrong scale of the first norm shows only against
//!   another addend;
//! - a sum has two norms in it, `(r + norm(a)) + norm(b)`. What is allowed of each is allowed of
//!   the sum, so there is twice the room for a mistake of one.
//!
//! Beside ordinary numbers it shows too little there: where a kernel leaves the eight numbers of
//! one lane out of its sum of squares, the scale is 6 % off, and with some weights that is less
//! than the limit. In the second form the norm's ordinary rows show it too, over the weights that
//! the tests make; over a model's own nobody has looked.
//!
//! So the addend beside the norm takes its right result back and leaves ordinary numbers of a
//! smaller size in its place: `r = t - norm(a)`, and every other addend is nothing. The sum is `t`
//! in a right kernel, and in a wrong one it is off by the whole mistake of a result that is many
//! times larger than `t`. The rows are the norm's own ([`super::norms`]).
//!
//! A norm that is stored, or alone in a sum that is, shows its mistakes in the other rows, and gets
//! none of these. **A norm of the two forms that these rows cannot be made for is named**, whatever
//! stands between: one that shows only behind a later norm, or goes into a sum that has another
//! norm in it, through steps of any kind; one over a sum; and one whose sum has it twice, reads a
//! port twice or reads a port that holds a weight. That may name one whose mistakes do show: it
//! says that nobody has looked, not that they hide.
//!
//! What is stored is not told here: a sum is taken for a stored one where no step reads it, as a
//! unit's list has the sums that it stores a second time. A sum that is stored and read, and not
//! listed so, gets rows that it does not need.
use super::{norms, plain, size, InputCase, PortNumbers, Unit};
use crate::fused::UnitStep;
use crate::oracle::OpArg;

/// What a norm adds to its weight; `None` for another operator.
fn offset(step: &UnitStep) -> Option<f64> {
    match step.id.as_str() {
        "coral/rms-norm" => Some(0.0),
        "coral/rms-norm-plus-one" => Some(1.0),
        _ => None,
    }
}

/// Whether a step of `reached` is an operand of `step`.
fn reads(step: &UnitStep, reached: &[usize]) -> bool {
    step.args
        .iter()
        .any(|a| matches!(a, OpArg::Body(j) if reached.contains(j)))
}

/// **The steps that norm `at` reaches**: itself and what reads one of these, up to the next norm,
/// whose own result is not among them.
fn reach(steps: &[UnitStep], at: usize) -> Vec<usize> {
    let mut reached = vec![at];
    for (j, step) in steps
        .iter()
        .enumerate()
        .skip(at + 1)
        .filter(|(_, s)| offset(s).is_none())
    {
        if reads(step, &reached) {
            reached.push(j);
        }
    }
    reached
}

/// Whether the steps `reached` show only behind a later norm: each is read by a step, and what no
/// step reads is stored.
fn behind_a_norm(steps: &[UnitStep], reached: &[usize]) -> bool {
    reached
        .iter()
        .all(|j| steps.iter().any(|s| reads(s, &[*j])))
}

/// Whether step `j` is worked out from another norm than `at`; what `at` itself reads does not
/// count.
fn has_another_norm(steps: &[UnitStep], j: usize, at: usize) -> bool {
    let mut from = vec![false; steps.len()];
    for (k, step) in steps
        .iter()
        .enumerate()
        .take(j + 1)
        .filter(|(k, _)| *k != at)
    {
        let read = |a: &OpArg| matches!(a, OpArg::Body(b) if from.get(*b) == Some(&true));
        from[k] = offset(step).is_some() || step.args.iter().any(read);
    }
    from.get(j) == Some(&true)
}

/// **What stands beside a norm in its sums**, all of it, whether these rows can write it or not.
#[derive(Default)]
struct Beside {
    /// The ports that are added as they are.
    plain: Vec<usize>,
    /// The rows of other norms.
    other_norm_ports: Vec<usize>,
    /// The first thing that these rows cannot write.
    why: Option<String>,
}

impl Beside {
    /// Adds what a sum's operand `of` adds up.
    fn add(&mut self, steps: &[UnitStep], of: OpArg) {
        let j = match of {
            OpArg::Input(p) => return self.plain.push(p),
            OpArg::Body(j) => j,
        };
        let Some(step) = steps.get(j) else {
            self.why.get_or_insert_with(|| format!("no operator {j}"));
            return;
        };
        if step.id == "coral/add" {
            return step.args.iter().for_each(|a| self.add(steps, *a));
        }
        match step.args.first() {
            Some(OpArg::Input(p)) if offset(step).is_some() => self.other_norm_ports.push(*p),
            _ => {
                self.why
                    .get_or_insert_with(|| format!("the result of operator {j} stands beside it"));
            }
        }
    }
}

/// How large the numbers are that stay in the sum: a sixteenth of the norm's largest, by a power of
/// two, so that bf16 holds them. (What is written beside the norm, such a number less the norm's
/// result, is rounded to bf16 as every input is, and the judge has it as it is stored.) Models'
/// weights are of all sizes: in Gemma 3's inner norms `1 + w` is 0.05 in the first layers and 150
/// in the last ones, and there the room for the norm's own rounding would cover numbers near 1. A
/// result next to nothing is no measure.
fn below(result: &[f64]) -> f64 {
    let largest = result.iter().fold(0f64, |m, y| m.max(y.abs()));
    if largest > 1e-4 {
        2f64.powi((largest / 16.0).log2().round() as i32)
    } else {
        1.0
    }
}

/// The rows for norm `at`, which reaches the steps `reached`, in a unit of `ports` ports. None
/// where neither form is the unit's.
fn taken_back(
    steps: &[UnitStep],
    (at, reached): (usize, &[usize]),
    ports: usize,
    unit: &dyn Unit,
) -> Result<Vec<InputCase>, String> {
    let mut there = Beside::default();
    // A sum that is stored stands in the unit a second time: its operands count once.
    let again = |j: &usize| {
        steps[..*j].iter().any(|s| {
            (&s.id, &s.words, &s.args) == (&steps[*j].id, &steps[*j].words, &steps[*j].args)
        })
    };
    // Whether a sum has more in it than this one result that has a norm's room.
    let mut shared = false;
    // The sum that adds the norm itself; every later one has it by this one, and so the number that
    // takes it back.
    let mut first = None;
    let of_reached = |a: &OpArg| matches!(a, OpArg::Body(j) if reached.contains(j));
    for j in reached
        .iter()
        .filter(|j| steps[**j].id == "coral/add" && !again(j))
    {
        let args = &steps[*j].args;
        args.iter()
            .filter(|a| !of_reached(a))
            .for_each(|a| there.add(steps, *a));
        shared |= has_another_norm(steps, *j, at);
        if args.iter().filter(|a| of_reached(a)).count() > 1 {
            shared = true;
            there
                .why
                .get_or_insert_with(|| format!("operator {j} adds it up twice"));
        }
        if args.contains(&OpArg::Body(at)) {
            if first.replace(*j).is_some() {
                there
                    .why
                    .get_or_insert_with(|| format!("operator {j} adds it up for itself"));
            } else if there.plain.is_empty() {
                there
                    .why
                    .get_or_insert_with(|| "no port is added to it".into());
            }
        }
    }
    if !shared && !behind_a_norm(steps, reached) {
        return Ok(Vec::new());
    }
    let Beside {
        plain: own,
        other_norm_ports: normed,
        why,
    } = there;
    if let Some(j) = reached
        .iter()
        .skip(1)
        .find(|j| steps[**j].id != "coral/add")
    {
        return Err(format!("operator {j} stands between it and what is stored"));
    }
    why.map_or(Ok(()), Err)?;
    let step = &steps[at];
    let (rows, width) = (size(&step.words, 0)?, size(&step.words, 1)?);
    let (&[OpArg::Input(x), OpArg::Input(w)], &[_, _, num, den, ..], 1) =
        (&step.args[..], &step.words[..], rows)
    else {
        return Err("its row or its weight is no port, or it has several rows an item".into());
    };
    let weight = Some(w)
        .filter(|w| *w < ports)
        .and_then(|w| unit.weight(w, 0, width))
        .ok_or("its weight is not known")?;
    let beside = *own.first().ok_or("no port is added to it")?;
    // Each of these gets numbers of its own, so none may stand there twice or hold what every row
    // reads.
    let written: Vec<usize> = [x].iter().chain(&own).chain(&normed).copied().collect();
    for (i, p) in written.iter().enumerate() {
        if *p >= ports || unit.weight(*p, 0, 1).is_some() {
            return Err(format!("port {p} is no row of the unit's"));
        }
        if written[..i].contains(p) {
            return Err(format!("port {p} stands in its sum twice"));
        }
    }
    let (offset, epsilon) = (offset(step).unwrap_or(0.0), num as f64 / den as f64);
    let mut all = Vec::new();
    for (i, row) in norms::own_weight(&step.words)?
        .cases
        .into_iter()
        .enumerate()
    {
        let Some(PortNumbers::Of(a)) = row.items.first().and_then(|ports| ports.first()) else {
            continue;
        };
        let scale = 1.0 / (a.iter().map(|a| a * a).sum::<f64>() / width as f64 + epsilon).sqrt();
        let result: Vec<f64> = a
            .iter()
            .zip(&weight)
            .map(|(a, w)| a * scale * (offset + w))
            .collect();
        let small = below(&result);
        let back = result
            .iter()
            .zip(plain(i, beside, width))
            .map(|(y, t)| t * small - y);
        let mut item = vec![PortNumbers::Held; ports];
        // The other addends are nothing: they would stand beside the mistake.
        own.iter()
            .chain(&normed)
            .for_each(|p| item[*p] = PortNumbers::Of(vec![0.0; width]));
        item[beside] = PortNumbers::Of(back.collect());
        item[x] = PortNumbers::Of(a.clone());
        all.push(InputCase::one(
            format!("{at} {} {}, taken back beside it", step.id, row.name),
            &[],
            item,
        ));
    }
    Ok(all)
}

/// **The rows of each norm of the unit `steps` whose mistakes hide in its sum**; one that gets
/// none, though it needs them, is named in `left_out`.
pub fn cases(
    steps: &[UnitStep],
    ports: usize,
    unit: &dyn Unit,
    left_out: &mut Vec<String>,
) -> Vec<InputCase> {
    let mut all = Vec::new();
    for at in (0..steps.len()).filter(|j| offset(&steps[*j]).is_some()) {
        match taken_back(steps, (at, &reach(steps, at)), ports, unit) {
            Ok(rows) => all.extend(rows),
            Err(why) => left_out.push(format!(
                "{at} {}, whose mistakes hide in a sum: {why}",
                steps[at].id
            )),
        }
    }
    all
}

#[cfg(test)]
#[path = "norm_of_sums_tests.rs"]
mod tests;
