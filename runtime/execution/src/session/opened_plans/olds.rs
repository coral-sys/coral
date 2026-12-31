//! **The old positions that a unit of a copying plan counts are those of a page that the plan
//! reads** (`olds_named`).
//!
//! Such a unit names old positions of a request by integers of the record: the batched request, and
//! the position from which to count. What the session knows about these integers comes from the
//! plan's entry facts, each of which is about a page of the request. A unit that counted from
//! another integer would name positions that the request is not known to have, and the form of its
//! key would not show it.
//!
//! So verified startup requires an entry fact with the same batched request, the same first
//! position and at least as many rows, and a batch index that is never negative (-1 stands for the
//! load step). Otherwise it refuses the plan (`OpenRefusal::CopyOlds`).
#[cfg(verus_keep_ghost)]
use crate::session::names::plan_takes::lemma_unit;
use coral_plan_ir::data::{
    AffineData, AssertData, BindingData, ContractData, DeploymentData, FrameData, VarData,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{PlanData, ViewData};
use coral_plan_ir::terms::affine_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_param, old_key};
use coral_plan_units::key_forms::{check_is_constant, check_old_position_key};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::by_param;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, plan_unit};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Linear, MemAssert, Var};
use vstd::prelude::*;

verus! {

/// The term is a constant.
// verus-lint: allow(no-new-open-spec): two empty lists
pub open spec fn plain_number(l: Linear) -> bool {
    l.terms.len() == 0 && l.stride_terms.len() == 0
}

/// Unit `u` of plan `q` counts its items as entry fact `x` of the plan counts its rows: for the
/// same batched request, from the same position, and no more of them. The fact has at least one
/// row, and the batch index is not negative in any record.
// verus-lint: allow(no-new-open-spec): what verified startup compares, which the session's proof reads
pub open spec fn olds_by(raw: DeploymentData, q: int, u: int, x: int) -> bool {
    let (d, a) = (raw.den(), raw.plans@[q].entry@[x]);
    let (b, items) = (plan_unit(d, q as nat, u).binding, contract_of(d, q as nat, u).items);
    &&& 0 <= x < raw.plans@[q].entry@.len() && by_param(a)
    &&& a.den() matches MemAssert::Stores { view, target } && target.group == b.item_group
        && target.index == b.item_index && view.bounds.len() > 0 && plain_number(view.bounds[0])
        && items.words.len() == 0 && plain_number(items.linear) && items.linear.constant
        <= view.bounds[0].constant && 0 < view.bounds[0].constant
    &&& b.item_group.linear.terms.len() > 0 && (b.item_group.linear.terms[0].1 matches Var::Param(p)
        && d.plans[q].frame.params.contains_key(p) && 0 <= d.plans[q].frame.params[p].lo)
}

/// **If the items of a unit of plan `q` are old positions of a batched request, an entry fact of
/// the plan counts them the same way.**
#[verifier::opaque]
pub open spec fn olds_named(raw: DeploymentData, q: int) -> bool {
    forall|u: int|
        #![trigger plan_unit(raw.den(), q as nat, u)]
        0 <= u < raw.den().plans[q].units.len() && old_key(
            plan_unit(raw.den(), q as nat, u).binding.item_group,
            plan_unit(raw.den(), q as nat, u).binding.item_index,
        ) ==> exists|x: int| #[trigger] olds_by(raw, q, u, x)
}

/// Whether the fact `a` counts its rows as binding `b` of a unit with contract `k` counts its
/// items: the same batched request, the same first position, and at least as many.
fn counts_as(b: &BindingData, k: &ContractData, a: &AssertData) -> (r: bool)
    requires
        old_key(b.item_group.den(), b.item_index.den()),
    ensures
        r ==> by_param(*a) && (a.den() matches MemAssert::Stores { view, target } && target.group
            == b.den().item_group && target.index == b.den().item_index && view.bounds.len() > 0
            && plain_number(view.bounds[0]) && k.den().items.words.len() == 0 && plain_number(
            k.den().items.linear,
        ) && k.den().items.linear.constant <= view.bounds[0].constant && 0
            < view.bounds[0].constant),
{
    let (view, target) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => return false,
    };
    if view.bounds.is_empty() || !affine_eq(&target.group, &b.item_group) || !affine_eq(
        &target.index,
        &b.item_index,
    ) {
        return false;
    }
    let rows = &view.bounds[0];
    if !rows.terms.is_empty() || !rows.stride_terms.is_empty() || !check_is_constant(
        &k.items,
        k.items.linear.constant,
    ) || k.items.linear.constant > rows.constant || rows.constant <= 0 {
        return false;
    }
    proof {
        reveal(old_key);
        reveal(AssertData::den);
        reveal(ContractData::den);
        reveal(ViewData::den);
        assert(view.den().bounds[0] == rows.den());
        assert(rows.den().terms.len() == rows.terms@.len() && rows.den().stride_terms.len()
            == rows.stride_terms@.len());
        assert(is_param(target.group.den()));
    }
    true
}

/// Whether the parameter in `g` that gives the batch index is one of the plan's and is never
/// negative.
fn row_param_not_negative(g: &AffineData, f: &FrameData) -> (r: bool)
    ensures
        r ==> g.den().linear.terms.len() > 0 && (g.den().linear.terms[0].1 matches Var::Param(p)
            && f.den().params.contains_key(p) && 0 <= f.den().params[p].lo),
{
    if g.linear.terms.is_empty() {
        return false;
    }
    let VarData::Param(p) = g.linear.terms[0].1 else {
        return false;
    };
    proof {
        reveal(FrameData::den);
        assert(g.den().linear.terms[0].1 == g.linear.terms@[0].1.den());
    }
    p.0 < f.params.len() as u64 && f.params[p.0 as usize].0 >= 0
}

/// Whether some entry fact of plan `q` counts what its unit `u` counts (`olds_by`).
fn unit_counted(d: &DeploymentData, q: usize, u: usize) -> (r: bool)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
        old_key(
            d.plans@[q as int].units@[u as int].binding.item_group.den(),
            d.plans@[q as int].units@[u as int].binding.item_index.den(),
        ),
    ensures
        r ==> exists|x: int| #[trigger] olds_by(*d, q as int, u as int, x),
{
    let unit = &d.plans[q].units[u];
    if unit.contract.0 >= d.contracts.len() as u64 {
        return false;
    }
    if !row_param_not_negative(&unit.binding.item_group, &d.plans[q].frame) {
        return false;
    }
    let (k, facts) = (&d.contracts[unit.contract.0 as usize], &d.plans[q].entry);
    proof {
        lemma_unit(*d, q as int, u as int);
    }
    let mut x: usize = 0;
    while x < facts.len()
        invariant
            x <= facts@.len() && facts@ == d.plans@[q as int].entry@,
            old_key(unit.binding.item_group.den(), unit.binding.item_index.den()),
            plan_unit(d.den(), q as nat, u as int).binding == unit.binding.den() && contract_of(
                d.den(),
                q as nat,
                u as int,
            ) == k.den(),
            unit.binding.item_group.den().linear.terms.len() > 0 && (
            unit.binding.item_group.den().linear.terms[0].1 matches Var::Param(p)
                && d.den().plans[q as int].frame.params.contains_key(p) && 0
                <= d.den().plans[q as int].frame.params[p].lo),
        decreases facts@.len() - x,
    {
        if counts_as(&unit.binding, k, &facts[x]) {
            assert(olds_by(*d, q as int, u as int, x as int));
            return true;
        }
        x += 1;
    }
    false
}

/// Checks `olds_named`. `Err` names the first unit of plan `q` that no fact counts, or whose
/// contract is not listed.
pub fn check_olds(d: &DeploymentData, q: usize) -> (r: Result<(), usize>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> olds_named(*d, q as int),
{
    let units = &d.plans[q].units;
    let mut u: usize = 0;
    while u < units.len()
        invariant
            q < d.plans@.len() && u <= units@.len() && units@ == d.plans@[q as int].units@,
            forall|w: int|
                0 <= w < u && old_key(
                    (#[trigger] units@[w]).binding.item_group.den(),
                    units@[w].binding.item_index.den(),
                ) ==> exists|x: int| #[trigger] olds_by(*d, q as int, w, x),
        decreases units@.len() - u,
    {
        let b = &units[u].binding;
        if check_old_position_key(&b.item_group, &b.item_index) && !unit_counted(d, q, u) {
            return Err(u);
        }
        u += 1;
    }
    proof {
        reveal(olds_named);
        reveal(PlanData::den);
        assert forall|w: int|
            0 <= w < d.den().plans[q as int].units.len() && old_key(
                (#[trigger] plan_unit(d.den(), q as nat, w)).binding.item_group,
                plan_unit(d.den(), q as nat, w).binding.item_index,
            ) implies exists|x: int| #[trigger] olds_by(*d, q as int, w, x) by {
            assert(d.den().plans[q as int].units[w] == units@[w].den());
        }
    }
    Ok(())
}

} // verus!
#[cfg(test)]
#[path = "olds_tests.rs"]
mod tests;
