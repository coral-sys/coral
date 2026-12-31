//! **What the release claim gives a reader of one row**, by the core's public text alone: how many
//! rows a call computes has a value, and each of them whose key reads no word of memory, or whose
//! key is one of the listed rows, is a step that the record lists. No word about the devices is
//! asked.
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::Mem;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, plan_unit};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{item_count, item_step};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::eval_affine;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{computed_items_listed, unit_items_listed};
use vstd::prelude::*;

verus! {

/// Unit `u` of record `k` computes: its contract has a body.
pub open spec fn computes(t: SessionTrace, k: int, u: int) -> bool {
    &&& 0 <= k < t.submitted_invocations.len() && 0 <= u
        < t.opened.d.plans[t.submitted_invocations[k].plan as int].units.len()
    &&& contract_of(t.opened.d, t.submitted_invocations[k].plan, u).body.len() > 0
}

/// **How many rows it computes**, by the claim alone, whatever the memory `m` holds: a number, and
/// no more than the record lists steps.
pub proof fn rows_are_counted(t: SessionTrace, k: int, u: int, m: Mem) -> (n: int)
    requires
        release_claim(t) && computes(t, k, u),
    ensures
        eval_affine(
            m,
            t.submitted_invocations[k].args,
            Seq::empty(),
            contract_of(t.opened.d, t.submitted_invocations[k].plan, u).items,
        ) == Some(n),
        0 <= n <= t.submitted_invocations[k].steps.len(),
{
    reveal(release_claim);
    reveal(computed_items_listed);
    assert(unit_items_listed(t.opened.d, t.submitted_invocations[k], u, m));
    reveal(unit_items_listed);
    eval_affine(
        m,
        t.submitted_invocations[k].args,
        Seq::empty(),
        contract_of(t.opened.d, t.submitted_invocations[k].plan, u).items,
    )->Some_0
}

/// **The step of a computed row**, by the claim alone: item `i` of a unit whose keys read no word
/// of memory is the listed step `i` places behind the one that item 0's key names: the unit's rows
/// are one run of the record's.
pub proof fn row_is_listed_step(t: SessionTrace, k: int, u: int, m: Mem, i: int) -> (r: (
    int,
    StepId,
))
    requires
        release_claim(t) && computes(t, k, u),
        0 <= i < item_count(
            m,
            t.submitted_invocations[k].args,
            contract_of(t.opened.d, t.submitted_invocations[k].plan, u),
        ),
        plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding.item_index.words.len()
            == 0,
    ensures
        eval_affine(
            m,
            t.submitted_invocations[k].args,
            seq![0int],
            plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding.item_index,
        ) == Some(r.0),
        0 <= r.0 + i < t.submitted_invocations[k].steps.len() && r.1
            == t.submitted_invocations[k].steps[r.0 + i],
        item_step(
            m,
            t.submitted_invocations[k].args,
            t.submitted_invocations[k].names,
            plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding,
            i,
        ) == Some(r.1),
{
    reveal(release_claim);
    reveal(computed_items_listed);
    assert(unit_items_listed(t.opened.d, t.submitted_invocations[k], u, m));
    reveal(unit_items_listed);
    let x = eval_affine(
        m,
        t.submitted_invocations[k].args,
        seq![0int],
        plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding.item_index,
    )->Some_0;
    (x, t.submitted_invocations[k].steps[x + i])
}

/// **The step of a picked row**, by the claim alone: where the word that item `i` reads is `x`, one
/// of the listed rows, the item is the `x`-th listed step.
pub proof fn picked_is_listed_step(t: SessionTrace, k: int, u: int, m: Mem, i: int, x: int) -> (s:
    StepId)
    requires
        release_claim(t) && computes(t, k, u),
        0 <= i < item_count(
            m,
            t.submitted_invocations[k].args,
            contract_of(t.opened.d, t.submitted_invocations[k].plan, u),
        ),
        eval_affine(
            m,
            t.submitted_invocations[k].args,
            seq![i],
            plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding.item_index,
        ) == Some(x),
        0 <= x < t.submitted_invocations[k].steps.len(),
    ensures
        s == t.submitted_invocations[k].steps[x],
        item_step(
            m,
            t.submitted_invocations[k].args,
            t.submitted_invocations[k].names,
            plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding,
            i,
        ) == Some(s),
{
    reveal(release_claim);
    reveal(computed_items_listed);
    assert(unit_items_listed(t.opened.d, t.submitted_invocations[k], u, m));
    reveal(unit_items_listed);
    t.submitted_invocations[k].steps[x]
}

/// **A pick that points past the listed rows is no step**, by the claim alone: so its miss is on no
/// client's account.
pub proof fn pick_past_the_rows_is_nameless(t: SessionTrace, k: int, u: int, m: Mem, i: int, x: int)
    requires
        release_claim(t) && computes(t, k, u),
        0 <= i < item_count(
            m,
            t.submitted_invocations[k].args,
            contract_of(t.opened.d, t.submitted_invocations[k].plan, u),
        ),
        eval_affine(
            m,
            t.submitted_invocations[k].args,
            seq![i],
            plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding.item_index,
        ) == Some(x),
        x < 0 || x >= t.submitted_invocations[k].steps.len(),
    ensures
        item_step(
            m,
            t.submitted_invocations[k].args,
            t.submitted_invocations[k].names,
            plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding,
            i,
        ) is None,
{
    reveal(release_claim);
    reveal(computed_items_listed);
    assert(unit_items_listed(t.opened.d, t.submitted_invocations[k], u, m));
    reveal(unit_items_listed);
}

} // verus!
