//! **Wherever a run comes to a unit, each operand that goes on has a number of tensors.** The
//! claim's own `binding_ok`, which every unit of a run has, asks for it (`lemma_others_there`). So
//! the condition `others_defined` of a start leaves out no memory from which a run comes to the
//! unit, and a contract that can be met has right values from each (`lemma_met_where_bound`).
#[cfg(verus_keep_ghost)]
use super::check::{can_be_met, starts_here};
#[cfg(verus_keep_ghost)]
use super::met::*;
#[cfg(verus_keep_ghost)]
use super::rows::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
use coral_plan_units::unit::UnitLens;
use coral_plan_units::unit_sound::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::unit_starts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// `binding_ok` asks of such an operand that its count is a number, and no less than what its port
/// shows.
pub proof fn lemma_others_there(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        binding_ok(w, k, b, args, names, m),
    ensures
        others_defined(k, args, m),
{
    reveal(others_defined);
    assert forall|i: int, bi: int, a: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
            && goes_on(k.body[bi].args[a]) implies (#[trigger] others_count(
        k,
        args,
        m,
        i,
        k.body[bi].args[a],
    ) matches Some(n) && n >= 0) by {
        assert(members_exact(w, k, b, args, names, m, i, bi, a));
        reveal(extended_members_exact);
    }
}

/// **A contract that can be met has right values wherever a run comes to its unit**: from every
/// memory in which its facts hold, where the unit starts as the plan's check shows it and is bound
/// to the graph as the claim asks of each unit of a run. No condition on the operands is left.
pub proof fn lemma_met_where_bound(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    h: Here,
    l: UnitLens,
) -> (vals: IMap<(int, int), Tensor>)
    requires
        can_be_met(sem, k, ps),
        h.k == k && binding_ok(h.w, k, h.b, h.args, h.names, h.m),
        starts_with(h, l) && params_in(h.args, ps) && rows_placed(k, h.args),
        ints_hold(k.events[0].int_pre, h.m, h.args),
        k.events.len() == 1 && all_rows(k) is None ==> outputs_written(k, h.args, h.m),
    ensures
        values_good(sem, k, h.args, h.m, vals),
{
    lemma_others_there(h.w, k, h.b, h.args, h.names, h.m);
    assert(starts_here(k, ps, h, l));
    reveal(can_be_met);
    choose|vals: IMap<(int, int), Tensor>| #[trigger] values_good(sem, k, h.args, h.m, vals)
}

} // verus!
