//! **An entry fact of the first invocation** ([`lemma_past_first_invocation`]). It holds in the
//! trace's first memory (`startup_ints_ok`), where `past_mem(n)` starts. Every op applied in
//! `past_mem(n)` is of the first invocation too, and misses the fact's bytes.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use super::super::ownership::*;
use coral_spec::execution::run::physical_safety::ownership::*;
use super::super::holds::*;
#[cfg(verus_keep_ghost)]
use super::carried::lemma_past_from_start;
use crate::execution::run::physical_safety::past_induction::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::run::past_run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Fact `f` of op `n`, whose source is entry fact `x` of the first invocation, holds on `n`'s own
/// past.
pub(crate) proof fn lemma_past_first_invocation(d: Deployment, r: Run, n: int, f: int, x: nat)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        entry_fact(d, r, n, f, x),
        r.trace.ops[n].step == 0,
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
{
    assert(entry_of(d, r, 0)[x as int] == n_fact(d, r, n, f) && x < entry_of(d, r, 0).len()) by {
        reveal(entry_fact);
        lemma_past_parts(d, r, n);
    }
    assert(chain_from(d, r, -1, 0, n_fact(d, r, n, f), n_args(r, n))) by {
        reveal(chain_from);
    }
    lemma_past_from_start(d, r, n, f, x, x as int);
}

} // verus!
