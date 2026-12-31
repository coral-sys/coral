//! **A unit of routed experts over the experts that some rows take**, and no others
//! ([`SomeExperts::of`]). A model has 256 of them, 6 GB in 64-bit numbers, and a row takes eight;
//! an expert that no row takes changes no result, by the operator's own words. So the same steps
//! are made with fewer experts, which are numbered anew, and the caller reads and decodes the
//! matrices of those alone.
//!
//! The rows' picks in the new numbers are **one more port** behind the unit's own. The products
//! read it; whoever else reads the picks, such as the operator of their weights, goes on reading
//! the old place, and so the old numbers. A unit that chooses the experts itself keeps that step
//! whole, over all experts, and its products go by the picks that it stored.
//!
//! **What a right unit stores is the same**, and so is what the judge says of any stored bytes.
//! With a listed mistake it is the same too, but for the two that read past the matrix of a row's
//! own expert, `next-experts-matrix` and a slice's `one-column-off`: they find the next expert
//! *that is kept* there. That is another one than the row's, as it has to be, since each part of
//! the matrices keeps two at least.
use crate::fused::UnitStep;
use crate::oracle::OpArg;
use std::ops::Range;

const PRODUCT: &str = "coral/expert-product";
const SLICE: &str = "coral/slice";
const CHOICE: &str = "coral/expert-choice";

/// **A unit over some of its experts.**
#[derive(Clone, Debug)]
pub struct SomeExperts {
    /// The steps with their words for so many experts.
    steps: Vec<UnitStep>,
    /// Where the products read the picks.
    ids: OpArg,
    /// The experts' old numbers, rising; an expert's place is its new number.
    kept: Vec<usize>,
    /// The ports of matrices.
    cut: Vec<CutPort>,
}

/// A port of matrices, and which of its numbers stay, in order.
#[derive(Clone, Debug)]
struct CutPort {
    port: usize,
    stay: Vec<Range<usize>>,
}

/// The matrices of one operand of a product: the port, the first number of the first expert, the
/// numbers an expert, and the experts that it has.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Part {
    port: usize,
    start: usize,
    each: usize,
    has: Range<usize>,
}

impl Part {
    /// Its numbers in the port.
    fn all(&self) -> Range<usize> {
        self.start..self.start + self.has.len() * self.each
    }
}

/// The slices between a product and its port: the one that takes some of each expert's numbers, and
/// the run that takes the experts out of a port that holds more, as the shared one behind them.
#[derive(Clone, Copy, Debug, Default)]
struct Through {
    columns: Option<usize>,
    run: Option<usize>,
}

/// **A run of a port**, a slice of one row: the port, its numbers in all, the first one taken and
/// how many.
fn run_of(step: &UnitStep) -> Option<(usize, usize, usize, usize)> {
    let ([1, total, first, count], [OpArg::Input(port)]) = (&sizes(step)?[..], &step.args[..])
    else {
        return None;
    };
    (step.id == SLICE).then_some((*port, *total, *first, *count))
}

/// The size words of `step`.
fn sizes(step: &UnitStep) -> Option<Vec<usize>> {
    step.words
        .iter()
        .map(|w| usize::try_from(*w).ok())
        .collect()
}

/// **The operand `arg` of a product, as a port of matrices**: a port as it is, a run of one, or a
/// slice of each expert's numbers in either. `one` is how many numbers the product takes of an
/// expert.
fn part(steps: &[UnitStep], arg: OpArg, one: usize, has: &Range<usize>) -> Option<(Part, Through)> {
    // `each` numbers an expert, side by side, behind `arg`.
    let behind = |arg: OpArg, each: usize| match arg {
        OpArg::Input(port) => Some((
            Part {
                port,
                start: 0,
                each,
                has: has.clone(),
            },
            None,
        )),
        OpArg::Body(j) => {
            let (port, _, start, count) = run_of(steps.get(j)?)?;
            (count == has.len() * each).then(|| {
                (
                    Part {
                        port,
                        start,
                        each,
                        has: has.clone(),
                    },
                    Some(j),
                )
            })
        }
    };
    if let OpArg::Body(j) = arg {
        let slice = steps.get(j).filter(|s| s.id == SLICE)?;
        let [rows, columns, _, count] = sizes(slice)?[..] else {
            return None;
        };
        if rows == has.len() && count == one {
            let (part, run) = behind(*slice.args.first()?, columns)?;
            return Some((
                part,
                Through {
                    columns: Some(j),
                    run,
                },
            ));
        }
    }
    behind(arg, one).map(|(part, run)| (part, Through { columns: None, run }))
}

impl SomeExperts {
    /// **The unit `steps`, which has `ports` ports, over the experts `taken`**: each number that a
    /// row's picks name, in any order, again and again if need be.
    ///
    /// `None` for a unit that is judged whole: one without a product of routed experts; one that
    /// keeps all of them; one whose products do not all read the picks of one port or of one step
    /// that chooses; and one of which something else reads the matrices, but for a run of what
    /// stands beside them in their port, or whose products have parts that overlap.
    ///
    /// Where the unit chooses the experts itself, `taken` has to name those that it stored
    /// ([`SomeExperts::ids`]).
    ///
    /// # Errors
    /// An expert that the unit does not have.
    pub fn of(
        steps: &[UnitStep],
        ports: usize,
        taken: &[usize],
    ) -> Result<Option<SomeExperts>, String> {
        let products: Vec<usize> = (0..steps.len())
            .filter(|j| steps[*j].id == PRODUCT)
            .collect();
        let Some(experts) = products
            .first()
            .and_then(|j| sizes(&steps[*j])?.first().copied())
        else {
            return Ok(None);
        };
        if let Some(e) = taken.iter().find(|e| **e >= experts) {
            return Err(format!("{e} is no expert of {experts}"));
        }
        Ok(SomeExperts::over(steps, ports, (experts, taken), &products))
    }

    fn over(
        steps: &[UnitStep],
        ports: usize,
        (experts, taken): (usize, &[usize]),
        products: &[usize],
    ) -> Option<SomeExperts> {
        let ids = steps[*products.first()?].args.get(1).copied()?;
        // Of what a step makes, a choice alone: that has to be stored, so the caller has the
        // kernel's own.
        if matches!(ids, OpArg::Body(j) if steps.get(j).is_none_or(|s| s.id != CHOICE)) {
            return None;
        }
        // The matrices of each product, part by part, and the slices that they go through.
        let (mut parts, mut slices, mut runs): (Vec<Part>, Vec<usize>, Vec<(usize, Part)>) =
            (vec![], vec![], vec![]);
        for j in products {
            let [all, _, inner, out, _, from, count, many, _] = sizes(&steps[*j])?[..] else {
                return None;
            };
            let same = all == experts && steps[*j].args.get(1) == Some(&ids);
            if !same || many == 0 || !count.is_multiple_of(many) || steps[*j].args.len() != 2 + many
            {
                return None;
            }
            let long = count / many;
            for (k, arg) in steps[*j].args[2..].iter().enumerate() {
                let has = from + k * long..from + (k + 1) * long;
                if has.end > experts {
                    return None;
                }
                let (part, through) = part(steps, *arg, inner * out, &has)?;
                slices.extend(through.columns);
                runs.extend(through.run.map(|j| (j, part.clone())));
                parts.push(part);
            }
        }
        // Nothing else may read a port of matrices or a slice of one, and each has one meaning. A
        // run of what stands before or behind them in the port may.
        let mut others: Vec<usize> = vec![];
        for (j, step) in steps.iter().enumerate() {
            let own =
                products.contains(&j) || slices.contains(&j) || runs.iter().any(|(r, _)| *r == j);
            for (at, arg) in step.args.iter().enumerate() {
                let of_matrices = match arg {
                    OpArg::Input(p) => parts.iter().any(|x| x.port == *p),
                    OpArg::Body(b) => slices.contains(b) || runs.iter().any(|(r, _)| r == b),
                };
                if !of_matrices || own && (at >= 2 || !products.contains(&j)) {
                    continue;
                }
                let beside = run_of(step).filter(|(port, _, first, count)| {
                    let end = first.checked_add(*count).filter(|end| end > first);
                    let of_port = parts.iter().filter(|x| x.port == *port);
                    end.is_some_and(|end| {
                        of_port
                            .into_iter()
                            .all(|x| end <= x.start || x.all().end <= *first)
                    })
                });
                beside?;
                others.push(j);
            }
        }
        let apart =
            |a: &Range<usize>, b: &Range<usize>| a == b || a.end <= b.start || b.end <= a.start;
        if parts.iter().any(|a| {
            parts
                .iter()
                .any(|b| !apart(&a.has, &b.has) || a.port == b.port && a != b)
        }) {
            return None;
        }
        // Each part of a product has as many experts as the next, and two at least, so that there
        // is a wrong one.
        let mut keep = vec![false; experts];
        taken.iter().for_each(|e| keep[*e] = true);
        let held =
            |keep: &[bool], has: &Range<usize>| keep[has.clone()].iter().filter(|k| **k).count();
        let most = parts
            .iter()
            .map(|p| held(&keep, &p.has).max(p.has.len().min(2)))
            .max()?;
        for part in &parts {
            let more = most.checked_sub(held(&keep, &part.has))?;
            let free: Vec<usize> = part.has.clone().filter(|e| !keep[*e]).take(more).collect();
            if free.len() < more {
                return None;
            }
            free.into_iter().for_each(|e| keep[e] = true);
        }
        let kept: Vec<usize> = (0..experts).filter(|e| keep[*e]).collect();
        if kept.len() == experts {
            return None;
        }
        let mut new = steps.to_vec();
        for j in products {
            let words = &mut new[*j].words;
            let from = kept.iter().filter(|e| (**e as u64) < words[5]).count();
            (words[0], words[5], words[6]) =
                (kept.len() as u64, from as u64, most as u64 * words[7]);
            new[*j].args[1] = OpArg::Input(ports);
        }
        slices.iter().for_each(|j| new[*j].words[0] = most as u64);
        // A port that holds more than matrices keeps the rest, which moves up to those that stay.
        let gone = |x: &Part| (x.has.len() - most) * x.each;
        let mut totals: Vec<(usize, usize)> = vec![];
        for (j, part) in &runs {
            let (port, total, ..) = run_of(&steps[*j])?;
            let words = [1, total - gone(part), part.start, most * part.each];
            new[*j].words = words.map(|w| w as u64).to_vec();
            totals.push((port, total));
        }
        for j in others {
            let (port, total, first, count) = run_of(&steps[j])?;
            // Without a run of the matrices the port holds nothing else, and this one would be no
            // part of it.
            let part = runs
                .iter()
                .map(|(_, part)| part)
                .find(|part| part.port == port)?;
            let first = if first < part.start {
                first
            } else {
                first - gone(part)
            };
            new[j].words = [1, total - gone(part), first, count]
                .map(|w| w as u64)
                .to_vec();
        }
        let mut cut: Vec<CutPort> = vec![];
        for part in parts {
            if cut.iter().any(|c| c.port == part.port) {
                continue;
            }
            let at = |e: usize| part.start + (e - part.has.start) * part.each;
            let own = kept
                .iter()
                .filter(|e| part.has.contains(e))
                .map(|e| at(*e)..at(*e) + part.each);
            let total = totals
                .iter()
                .find(|(port, _)| *port == part.port)
                .map_or(part.all().end, |(_, total)| *total);
            let rest = [0..part.start, part.all().end..total];
            let [before, behind] = rest.map(|r| Some(r).filter(|r| !r.is_empty()));
            cut.push(CutPort {
                port: part.port,
                stay: before.into_iter().chain(own).chain(behind).collect(),
            });
        }
        Some(SomeExperts {
            steps: new,
            ids,
            kept,
            cut,
        })
    }

    /// The steps, whose products read the picks at the port behind the unit's own.
    #[must_use]
    pub fn steps(&self) -> &[UnitStep] {
        &self.steps
    }

    /// **Where the picks are that [`SomeExperts::picks`] takes**: a port of the unit, or the step
    /// that chooses. Then they are what the unit stored for that step, and the step stays as it is,
    /// over all experts, so a wrong choice is refused as in the whole unit. What is said of the
    /// numbers behind a wrong one means nothing.
    #[must_use]
    pub fn ids(&self) -> OpArg {
        self.ids
    }

    /// The experts that stay, by their old numbers.
    #[must_use]
    pub fn kept(&self) -> &[usize] {
        &self.kept
    }

    /// **Which numbers of port `port` stay**, in this order; `None`: all of them. A caller reads
    /// these alone.
    #[must_use]
    pub fn numbers(&self, port: usize) -> Option<&[Range<usize>]> {
        self.cut
            .iter()
            .find(|c| c.port == port)
            .map(|c| c.stay.as_slice())
    }

    /// **A row's picks in the new numbers**: what the port behind the unit's own holds for it. A
    /// number below 0, which names no expert, stays as it is.
    ///
    /// # Errors
    /// An expert that is not among those that stay, or a number that is none.
    pub fn picks(&self, ids: &[f64]) -> Result<Vec<f64>, String> {
        let one = |id: &f64| {
            if *id < 0.0 {
                return Ok(*id);
            }
            let at = self.kept.iter().position(|e| *e as f64 == *id);
            at.map(|at| at as f64).ok_or_else(|| {
                format!("expert {id} is not among the {} that stay", self.kept.len())
            })
        };
        ids.iter().map(one).collect()
    }
}

/// **What step `at` of `steps` rests on, and that step as the last one**: how a unit chooses a
/// row's experts, without the experts.
#[must_use]
pub fn steps_up_to(steps: &[UnitStep], at: usize) -> Vec<UnitStep> {
    let mut needed = vec![false; at + 1];
    needed[at] = true;
    for j in (0..=at).rev() {
        if needed[j] {
            for arg in &steps[j].args {
                if let OpArg::Body(b) = arg {
                    needed[*b] = true;
                }
            }
        }
    }
    // A step's place among those that stay.
    let place = |j: usize| needed[..j].iter().filter(|x| **x).count();
    let mut own = vec![];
    for (step, _) in steps.iter().zip(&needed).filter(|x| *x.1) {
        let mut step = step.clone();
        for arg in &mut step.args {
            if let OpArg::Body(b) = arg {
                *b = place(*b);
            }
        }
        own.push(step);
    }
    own
}

#[cfg(test)]
#[path = "few_tests.rs"]
mod tests;
