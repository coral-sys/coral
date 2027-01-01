//! What a launch may rely on, compared as a whole: a fact of the contract is one that a text rests
//! on if both are the same in the one form of their sums.
use super::view::{guards_form, linear_form, sum_form, Not};
use coral_plan_schema::data::{AssertWire, FamilyWire, LinearWire};

fn bounds_form(bounds: &[LinearWire]) -> Result<Vec<LinearWire>, Not> {
    bounds.iter().map(|b| linear_form(b, &[])).collect()
}

fn family_form(f: &FamilyWire) -> Result<FamilyWire, Not> {
    Ok(FamilyWire {
        rank: f.rank,
        bounds: bounds_form(&f.bounds)?,
        guards: guards_form(&f.guards, &[])?,
        value: sum_form(&f.value, &[])?,
    })
}

/// A fact in the one form of its sums, whose guards have no order.
pub(super) fn fact_form(fact: &AssertWire) -> Result<AssertWire, Not> {
    Ok(match fact {
        AssertWire::Stores { .. } => fact.clone(),
        AssertWire::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } => AssertWire::AllHold {
            rank: *rank,
            bounds: bounds_form(bounds)?,
            guards: guards_form(guards, &[])?,
            conclusion: sum_form(conclusion, &[])?,
        },
        AssertWire::Distinct {
            rank,
            bounds,
            guards,
            value,
        } => AssertWire::Distinct {
            rank: *rank,
            bounds: bounds_form(bounds)?,
            guards: guards_form(guards, &[])?,
            value: sum_form(value, &[])?,
        },
        AssertWire::Apart { left, right } => AssertWire::Apart {
            left: family_form(left)?,
            right: family_form(right)?,
        },
    })
}

/// The first of the `wanted` facts, each with the refusal of a unit that does not ask for it, that
/// is none of `facts`.
pub(super) fn unsaid(
    facts: &[AssertWire],
    wanted: impl IntoIterator<Item = (AssertWire, Not)>,
) -> Result<Option<Not>, Not> {
    let has: Vec<AssertWire> = facts.iter().filter_map(|f| fact_form(f).ok()).collect();
    for (fact, why) in wanted {
        if !has.contains(&fact_form(&fact)?) {
            return Ok(Some(why));
        }
    }
    Ok(None)
}
