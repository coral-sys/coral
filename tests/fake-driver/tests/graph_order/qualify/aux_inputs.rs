//! **The steps of the plans that go with auxiliary inputs of requests**
//! ([`crate::engine::aux_inputs`]): one for a plan that makes something of a value, and those for a
//! plan of rows that read it. A target without such plans gets none, and its other steps are what
//! they were.
use super::steps::Step;
use crate::drive::Fixed;
use crate::engine::aux_inputs::{kinds, Kind};
use coral_planner_lm::plan::PlanRole;

type R<T> = Result<T, String>;

/// A plan of a target that no step of tokens alone takes.
pub struct Beside {
    /// Its number.
    pub plan: usize,
    /// What the command calls it, for `--plans`.
    pub name: String,
    /// The most requests and rows.
    pub size: (usize, usize),
    /// The kind that it makes something of. `None`: its rows read it.
    pub makes: Option<Kind>,
}

/// Those plans, first the ones that make: their store is empty then, and its places are taken in
/// their order.
///
/// # Errors
/// As [`kinds`]; a plan of the first sort that takes in a value of no kind; and plans of the second
/// where the rule names two kinds, since nobody wrote how both stand in a prompt.
pub fn plans(f: &Fixed<'_>) -> R<Vec<Beside>> {
    let kinds = kinds(f)?;
    let number = |n: u64| usize::try_from(n).map_err(|e| e.to_string());
    let (mut out, mut uses) = (vec![], vec![]);
    for (plan, p) in f.plans.plans.iter().enumerate() {
        match &p.role {
            PlanRole::Value(c) => {
                let makes = kinds.iter().find(|k| k.plan == plan).cloned();
                let makes = Some(makes.ok_or(format!(
                    "plan {plan} makes something of an auxiliary input that no request may have"
                ))?);
                let size = (number(c.requests)?, number(c.tokens)?);
                out.push(Beside {
                    plan,
                    name: format!("value:{}x{}", c.requests, c.tokens),
                    size,
                    makes,
                });
            }
            PlanRole::Using(c) => {
                let size = (number(c.requests)?, number(c.tokens)?);
                uses.push(Beside {
                    plan,
                    name: format!("using:{}x{}", c.requests, c.tokens),
                    size,
                    makes: None,
                });
            }
            _ => {}
        }
    }
    if !uses.is_empty() && kinds.len() != 1 {
        return Err(format!(
            "{} plans whose rows read a value, and {} kinds of value",
            uses.len(),
            kinds.len()
        ));
    }
    out.extend(uses);
    Ok(out)
}

/// The one step of a plan that makes something of one value.
#[must_use]
pub fn one(size: (usize, usize)) -> Step {
    Step {
        size,
        running: false,
        requests: vec![(1, 0)],
    }
}

/// Whether some request of `step` has room for a value among the rows that the step takes in.
#[must_use]
pub fn holds(k: &Kind, step: &Step) -> bool {
    step.requests
        .iter()
        .any(|(all, before)| k.holds(all - before))
}

/// As [`super::windows::beside_fewest`], with a value among the rows that the longest request takes
/// in, for a request of `rows` rows beside the fewest others, `fewest`.
#[must_use]
pub fn beside_fewest(
    k: &Kind,
    size: (usize, usize),
    fewest: (usize, usize),
    rows: usize,
) -> Option<Step> {
    let others = fewest.0.checked_sub(1)?;
    let live = fewest.1.checked_sub(others)?.max(k.room(1));
    let mut requests = vec![(1, 0); others];
    requests.push((rows, rows.checked_sub(live).filter(|before| *before > 0)?));
    Some(Step {
        size,
        running: false,
        requests,
    })
    .filter(|s| s.rows() <= size.1)
}
