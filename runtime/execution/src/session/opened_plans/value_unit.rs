//! **The unit that a record writes is the one that the session notes for it** (`unit_opened`).
//!
//! A record that computes an auxiliary input of a request leaves it in one unit of a store on the
//! device, and a parameter of its plan says which unit. The session chooses the unit, notes that it
//! holds the value from then on, and sets the record's parameter to it (`ParamNames::buffer_part`).
//! Every batch token that uses the value reads that unit. So the two must be the same parameter.
//! Otherwise the record would write a unit that nobody noted, and the noted one would keep its old
//! content, another request's image, without any fault.
//!
//! The parameter is read from the plan's exit facts: the last term of the cell's offset in each
//! fact that leaves a value (`value_after`, `device_unit_is`). It is not read from the parameters'
//! ranges, since a parameter with a single value would be missed there, and another one might
//! precede it. A plan is refused if two facts name two parameters, or if it leaves no value
//! (`OpenRefusal::UnitOfValue`).
//!
//! **The kind of the value comes from the plan too** (`makes_opened`). The session notes the unit
//! under the kind that it was asked for, so the plan must leave a value of that kind and of no
//! other. A plan that is not for values may leave none, since nobody would note it
//! (`OpenRefusal::ValueMade`). `makes_alone` states this about the plan's facts.
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::InvocationParams;
use coral_plan_ir::data::{AssertData, DeploymentData, VarData};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{restored_unit::device_unit_is, kept_values::value_after};
use coral_plan_dataflow::kept_values::value_after_x;
use coral_plan_dataflow::kept_values_kind::made_kind_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_values_kind::makes_alone;
use vstd::prelude::*;

verus! {

/// **Plan `p` leaves a value, and each exit fact that leaves one names the unit by parameter `s`**,
/// which is a parameter of the plan.
#[verifier::opaque]
pub open spec fn unit_named(d: DeploymentData, p: int, s: u64) -> bool {
    let ls = d.plans@[p].exit@;
    &&& s < d.plans@[p].frame.params@.len() && exists|y: int|
        0 <= y < ls.len() && value_after(#[trigger] ls[y])
    &&& forall|y: int|
        0 <= y < ls.len() && value_after(#[trigger] ls[y]) ==> device_unit_is(ls[y], s)
}

/// **A plan whose records compute values sets the unit at the parameter by which its facts name the
/// unit.** It says nothing about other plans.
// verus-lint: allow(no-new-open-spec): one field against an opaque fact of the plan
pub open spec fn unit_opened(
    d: DeploymentData,
    p: int,
    kind: InvocationKind,
    x: Option<InvocationParams>,
) -> bool {
    kind is TakesValue ==> (x matches Some(x) && unit_named(d, p, x.names.buffer_part))
}

/// **A plan whose records compute values makes values of kind `makes` only, and every other plan
/// makes none.**
// verus-lint: allow(no-new-open-spec): one field against an opaque fact of the plan
pub open spec fn makes_opened(
    d: DeploymentData,
    p: int,
    kind: InvocationKind,
    makes: Option<u64>,
) -> bool {
    makes is Some == (kind is TakesValue) && makes_alone(d, p, makes)
}

/// The kind of the values that plan `p` makes (`makes_opened`). `Err(Some(i))`: exit fact `i` shows
/// a second kind. `Err(None)`: a plan for values makes none, or another plan makes some.
pub fn kind_made(d: &DeploymentData, p: usize, kind: InvocationKind) -> (r: Result<
    Option<u64>,
    Option<usize>,
>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Ok(k) ==> makes_opened(*d, p as int, kind, k),
{
    match made_kind_x(d, p) {
        Ok(k) => if k.is_some() == matches!(kind, InvocationKind::TakesValue) {
            Ok(k)
        } else {
            Err(None)
        },
        Err(fact) => Err(Some(fact)),
    }
}

/// The parameter by which a fact that leaves a value names the unit. `None`: the fact leaves no
/// value.
fn unit_in(e: &AssertData) -> (u: Option<u64>)
    ensures
        u is Some == value_after(*e),
        u matches Some(u) ==> device_unit_is(*e, u),
{
    if !value_after_x(e) {
        return None;
    }
    match e {
        AssertData::Stores {
            view,
            ..
        } => match view.cells[0].offset.linear.terms[view.cells[0].offset.linear.terms.len()
            - 1].1 {
            VarData::Param(p) => Some(p.0),
            _ => None,
        },
        _ => None,
    }
}

/// The parameter by which the facts of plan `p` name the unit of its value (`unit_named`).
/// `Err(Some(i))`: fact `i` names a different parameter than a fact before it, or one that the plan
/// does not have. `Err(None)`: no fact leaves a value.
pub fn unit_of(d: &DeploymentData, p: usize) -> (r: Result<u64, Option<usize>>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Ok(s) ==> unit_named(*d, p as int, s),
{
    let ls = &d.plans[p].exit;
    let mut found: Option<u64> = None;
    let mut y: usize = 0;
    while y < ls.len()
        invariant
            p < d.plans@.len() && ls@ == d.plans@[p as int].exit@ && y <= ls@.len(),
            found matches Some(s) ==> s < d.plans@[p as int].frame.params@.len() && exists|i: int|
                0 <= i < y && value_after(#[trigger] ls@[i]),
            forall|i: int|
                0 <= i < y && value_after(#[trigger] ls@[i]) ==> (found matches Some(s)
                    && device_unit_is(ls@[i], s)),
        decreases ls@.len() - y,
    {
        if let Some(u) = unit_in(&ls[y]) {
            let other = match found {
                Some(s) => s != u,
                None => false,
            };
            if other || u >= d.plans[p].frame.params.len() as u64 {
                return Err(Some(y));
            }
            found = Some(u);
            assert(value_after(ls@[y as int]));
        }
        y += 1;
    }
    match found {
        Some(s) => {
            proof {
                reveal(unit_named);
            }
            Ok(s)
        },
        None => Err(None),
    }
}

} // verus!
#[cfg(test)]
#[path = "value_unit_tests.rs"]
mod tests;
