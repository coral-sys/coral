//! **The step** ([`lemma_past_step`]): op `n` met its integer facts on its own past, fact by fact,
//! by the source the plan verifier found for it (`int_facts_sourced`).
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use super::super::ownership::*;
use coral_spec::execution::run::physical_safety::ownership::*;
use super::super::holds::*;
use coral_spec::execution::run::physical_safety::holds::*;
use crate::execution::run::physical_safety::past_induction::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::past_run::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::carried::lemma_past_carried;
#[cfg(verus_keep_ghost)]
use super::first_record::lemma_past_first_invocation;
#[cfg(verus_keep_ghost)]
use super::same_record::lemma_past_same_invocation;

verus! {

/// `past_ctx` holds `int_carry_next`.
proof fn lemma_past_carry(d: Deployment, r: Run)
    requires
        past_ctx(d, r),
    ensures
        int_carry_next(d, r),
{
    reveal(past_ctx);
}

/// An entry fact: of the first invocation, or carried from the invocation before.
proof fn lemma_past_entry(d: Deployment, r: Run, n: int, f: int, x: nat)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        entry_fact(d, r, n, f, x),
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
{
    assert(0 <= n < r.trace.ops.len()) by {
        reveal(entry_fact);
    }
    let k = r.trace.ops[n].step as int;
    if k == 0 {
        lemma_past_first_invocation(d, r, n, f, x);
    } else {
        lemma_past_parts(d, r, n);
        lemma_past_carry(d, r);
        assert(0 <= x < entry_of(d, r, k).len() && !(entry_of(d, r, k)[x as int] is Stores)) by {
            reveal(entry_fact);
        }
        reveal(int_carry_next);
        let y = choose|y: int|
            0 <= y < exit_of(d, r, k - 1).len() && #[trigger] carried(d, r, k - 1, y, k, x as int);
        lemma_past_carried(d, r, n, f, x, y);
    }
}

/// Fact `f` of op `n` holds in `past_mem(n)`.
proof fn lemma_past_fact(d: Deployment, r: Run, n: int, f: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        has_fact(d, r, n, f),
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
{
    lemma_past_parts(d, r, n);
    let o = r.trace.ops[n];
    let (q, u, j, a, args) = (
        o.plan,
        o.unit as int,
        o.local as int,
        n_fact(d, r, n, f),
        n_args(r, n),
    );
    assert(int_fact_sourced(d, q, args, u, j, f));
    let s = choose|s: IntFactSource| #[trigger]
        int_fact_source_valid(d, q, u, j, a, s) && no_writer_between(d, q, args, u, j, a, s);
    match s {
        IntFactSource::Post(_, _, _) => {
            lemma_past_same_invocation(d, r, n, f, s);
        },
        IntFactSource::Entry(x) => {
            assert(entry_fact(d, r, n, f, x)) by {
                reveal(entry_fact);
            }
            lemma_past_entry(d, r, n, f, x);
        },
        IntFactSource::Args => {
            reveal(args_fact);
            assert(holds(no_codecs(), past_mem(d, r, n), args, IMap::empty(), a, IMap::empty()));
            assert(past_run(d, r).trace.ops[n] == past_op(d, r, n));
        },
    }
}

/// The step of the induction: op `n` met its integer facts on its own past.
pub(crate) proof fn lemma_past_step(d: Deployment, r: Run, n: int)
    requires
        past_ctx(d, r),
        0 <= n < r.trace.ops.len(),
        in_order_before(d, r, n),
    ensures
        entry_facts_hold_below(d, past_run(d, r), n + 1),
{
    let p = past_run(d, r);
    assert(p.trace.ops[n] == past_op(d, r, n));
    assert(op_entry_facts_hold(d, p, n)) by {
        assert forall|f: int| 0 <= f < ev_of(d, r, n).int_pre.len() implies !(ev_of(
            d,
            r,
            n,
        ).int_pre[f] is Stores) && holds(
            no_codecs(),
            past_mem(d, r, n),
            n_args(r, n),
            IMap::empty(),
            #[trigger] ev_of(d, r, n).int_pre[f],
            IMap::empty(),
        ) by {
            lemma_past_fact(d, r, n, f);
            assert(n_fact(d, p, n, f) == ev_of(d, r, n).int_pre[f]);
        }
    }
    reveal(entry_facts_hold_below);
}

} // verus!
