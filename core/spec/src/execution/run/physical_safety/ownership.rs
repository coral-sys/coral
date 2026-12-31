//! What ownership is stated with: that the ops below an op met their integer facts
//! (`entry_facts_hold_below`), and that each integer fact at an invocation's entry is one at the
//! exit of the invocation before, for arguments that stay (`entry_facts_at_exits`).
#![allow(unused_imports)]
use crate::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use crate::execution::memory::*;
use crate::execution::run::*;
use vstd::prelude::*;
use super::holds::*;
verus! {

/// Every op below `n` met its integer precondition.
#[verifier::opaque]
pub open spec fn entry_facts_hold_below(d: Deployment, r: Run, n: int) -> bool {
    forall|i: int| 0 <= i < n ==> #[trigger] op_entry_facts_hold(d, r, i)
}

/// **Every plan passes on every integer entry fact** (static, the plan check over all plans of a
/// deployment): each integer entry fact of any plan is, word for word (buffer and parameter ids
/// included), an exit fact of every plan.
#[verifier::opaque]
pub open spec fn entry_facts_at_exits(d: Deployment) -> bool {
    forall|q: int, q2: int, x: int|
        0 <= q < d.plans.len() && 0 <= q2 < d.plans.len() && 0 <= x < d.plans[q2].entry.len() && !(
        d.plans[q2].entry[x] is Stores) ==> #[trigger] in_exits(
            d.plans[q].exit,
            d.plans[q2].entry[x],
        )
}

/// Parameter `p` has one value in every plan: each plan's frame has it, with its least and greatest
/// value equal, and equal to plan 0's.
#[verifier::opaque]
pub open spec fn param_fixed(d: Deployment, p: ParamId) -> bool {
    &&& d.plans.len() > 0
    &&& forall|q: int|
        0 <= q < d.plans.len() ==> (#[trigger] d.plans[q]).frame.params.contains_key(p)
            && d.plans[q].frame.params[p].lo == d.plans[q].frame.params[p].hi
            && d.plans[q].frame.params[p].lo == d.plans[0].frame.params[p].lo
}

/// **Every parameter an integer entry fact names is fixed** (static, the plan check beside
/// `entry_facts_at_exits`): with it, two invocations whose arguments fit their plans agree on every
/// parameter a carried integer fact names, which is the parameter half of `neighbour_args_agree`.
#[verifier::opaque]
pub open spec fn entry_params_fixed(d: Deployment) -> bool {
    forall|q: int, x: int, p: ParamId|
        0 <= q < d.plans.len() && 0 <= x < d.plans[q].entry.len() && !(
        d.plans[q].entry[x] is Stores) && #[trigger] assert_uses_param(d.plans[q].entry[x], p)
            ==> param_fixed(d, p)
}

/// Fact `a` is one of the exit facts `xs`, word for word.
#[verifier::opaque]
pub open spec fn in_exits(xs: Seq<MemAssert>, a: MemAssert) -> bool {
    exists|y: int| 0 <= y < xs.len() && xs[y] == a
}

} // verus!
