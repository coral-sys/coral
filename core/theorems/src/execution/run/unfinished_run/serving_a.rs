//! The serving assumptions hold of the cut: each finished kernel unit of the cut kept to its bytes
//! and copied exactly, by `kernel_units_ok` (per unit, once its own ops agree), and each
//! engine-built unit meets its contract, by `host_built_ok`.
//!
//! Every op of an invocation in `0..=k` is kept, so a unit of the cut is staged exactly when it is
//! in `r`, and one that is finished or agreeing in the cut is so in `r`: a kept op starts from
//! bytes that agree with `r`'s on what it loads, and `r`'s invocations replay its ops of
//! invocations `0..=k`. The invocations themselves are `r`'s, so the contracts they meet are too.
#[cfg(verus_keep_ghost)]
use super::serving_b::lemma_read_start;
#[cfg(verus_keep_ghost)]
use super::trace::{kept_at, lemma_cut_op, lemma_kept_at};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::trace::kept;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What the assumptions read of the unfinished run.
proof fn lemma_unfinished_run_assumptions(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        contracts_apart(d, r),
        invocations_replay_through(d, r, k),
{
    lemma_unfinished(d, r, k);
}

/// A unit of an invocation in `0..=k` has a staged op in the cut exactly when it has one in `r`.
proof fn lemma_cut_staged_unit(r: Run, k: nat, k2: int, u: int)
    requires
        k < r.invocations.len(),
        0 <= k2 <= k,
    ensures
        unit_staged(cut(r, k), k2, u) == unit_staged(r, k2, u),
{
    let c = cut(r, k);
    reveal(unit_staged);
    lemma_cut_parts(r, k);
    if unit_staged(c, k2, u) {
        let t = choose|t: int|
            0 <= t < c.trace.ops.len() && #[trigger] c.trace.ops[t].step == k2
                && c.trace.ops[t].unit == u && c.trace.ops[t].staged is Some;
        lemma_cut_op(r, k, t);
        let i = kept(r, k)[t];
        assert(r.trace.ops[i].step == k2 && r.trace.ops[i].unit == u
            && r.trace.ops[i].staged is Some);
    }
    if unit_staged(r, k2, u) {
        let i = choose|i: int|
            0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k2
                && r.trace.ops[i].unit == u && r.trace.ops[i].staged is Some;
        lemma_kept_at(r, k, i);
        let t = kept_at(r, k, i);
        lemma_cut_op(r, k, t);
        assert(c.trace.ops[t].step == k2 && c.trace.ops[t].unit == u
            && c.trace.ops[t].staged is Some);
    }
}

/// A unit of an invocation in `0..=k` that finished in the cut finished in `r`: each event's
/// finished op is `r`'s.
proof fn lemma_cut_finished_unit(r: Run, k: nat, k2: int, u: int)
    requires
        k < r.invocations.len(),
        0 <= k2 <= k,
        unit_finished(cut(r, k), k2, u),
    ensures
        unit_finished(r, k2, u),
{
    let c = cut(r, k);
    reveal(unit_finished);
    reveal(event_finished);
    lemma_cut_parts(r, k);
    assert(c.invocations[k2] == r.invocations[k2]);
    assert forall|j: int|
        0 <= j < r.invocations[k2].units[u].events.len() implies #[trigger] event_finished(
        r,
        k2,
        u,
        j,
    ) by {
        assert(event_finished(c, k2, u, j));
        let t = choose|t: int|
            0 <= t < c.trace.ops.len() && #[trigger] c.trace.ops[t].step == k2
                && c.trace.ops[t].unit == u && c.trace.ops[t].local == j && finished(
                c.trace.ops[t],
            );
        lemma_cut_op(r, k, t);
        let i = kept(r, k)[t];
        assert(r.trace.ops[i].step == k2 && r.trace.ops[i].unit == u && r.trace.ops[i].local == j
            && finished(r.trace.ops[i]));
    }
}

/// A unit of an invocation in `0..=k` whose ops agree in the cut has agreeing ops in `r`: a kept op
/// starts from bytes that agree with `r`'s on what it loads, and `r`'s invocations replay the ops
/// of invocations `0..=k`.
pub proof fn lemma_cut_agree_unit(d: Deployment, r: Run, k: nat, k2: int, u: int)
    requires
        unfinished_physical(d, r, k),
        0 <= k2 <= k,
        unit_ops_agree(cut(r, k), k2, u),
    ensures
        unit_ops_agree(r, k2, u),
{
    let c = cut(r, k);
    lemma_unfinished_run_assumptions(d, r, k);
    lemma_submission_prefix_rules(d, r);
    reveal(unit_ops_agree);
    reveal(invocations_replay_through);
    lemma_cut_parts(r, k);
    assert(c.invocations[k2] == r.invocations[k2]);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step == k2 && r.trace.ops[i].unit
            == u implies op_loads_agree(r, i) && op_replayed(r, i) by {
        lemma_read_start(d, r, k, i);
        let t = kept_at(r, k, i);
        lemma_cut_op(r, k, t);
        assert(c.trace.ops[t].step == k2 && c.trace.ops[t].unit == u);
        assert(op_loads_agree(c, t));
        assert forall|x: Addr| #[trigger] r.trace.ops[i].event.loads.contains(x) implies (
        r.invocations[k2].units[u].events[r.trace.ops[i].local as int].m0.bytes.contains_key(x)
            <==> r.trace.ops[i].event.m0.bytes.contains_key(x)) && (
        r.invocations[k2].units[u].events[r.trace.ops[i].local as int].m0.bytes.contains_key(x)
            ==> r.invocations[k2].units[u].events[r.trace.ops[i].local as int].m0.bytes[x]
            == r.trace.ops[i].event.m0.bytes[x]) by {
            assert(op_consults(d, r, i).contains(x));
        }
    }
}

/// **The cut's kernel units kept to their bytes and copied exactly** (`meets_frame`): each is
/// `r`'s, not engine-built, finished and agreeing there too.
proof fn lemma_cut_kernel_units(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
        kernel_units_ok(sem, d, r),
    ensures
        kernel_units_ok(sem, d, cut(r, k)),
{
    reveal(kernel_units_ok);
    let c = cut(r, k);
    lemma_unfinished_run_assumptions(d, r, k);
    lemma_cut_parts(r, k);
    assert forall|k2: int, u: int|
        0 <= k2 < c.invocations.len() && 0 <= u < c.invocations[k2].units.len()
            && !unit_engine_built(d, c, k2, u) && unit_finished(c, k2, u) && unit_ops_agree(
            c,
            k2,
            u,
        ) && invocation_shape_ok(d, c.invocations[k2]) implies meets_frame(
        contract_of(d, c.invocations[k2].plan, u),
        sem.codecs,
        #[trigger] c.invocations[k2].units[u],
    ) by {
        assert(c.invocations[k2] == r.invocations[k2]);
        lemma_cut_staged_unit(r, k, k2, u);
        lemma_cut_finished_unit(r, k, k2, u);
        lemma_cut_agree_unit(d, r, k, k2, u);
        assert(meets_frame(
            contract_of(d, r.invocations[k2].plan, u),
            sem.codecs,
            r.invocations[k2].units[u],
        ));
    }
}

/// The cut's engine-built ops stay in their events.
proof fn lemma_cut_host_physical(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        host_built_physical_ok(d, cut(r, k)),
{
    lemma_unfinished(d, r, k);
    super::event::lemma_cut_ops_in_events(d, r, k);
}

/// **The cut's engine-built units meet their contracts**: each is `r`'s, engine-built and finished
/// there too.
proof fn lemma_cut_host_built(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
        host_built_ok_through(sem, d, r, k),
    ensures
        host_built_ok(sem, d, cut(r, k)),
{
    reveal(host_built_ok_through);
    let c = cut(r, k);
    lemma_unfinished_run_assumptions(d, r, k);
    lemma_cut_parts(r, k);
    lemma_cut_host_physical(d, r, k);
    assert forall|k2: int, u: int|
        0 <= k2 < c.invocations.len() && 0 <= u < c.invocations[k2].units.len()
            && unit_engine_built(d, c, k2, u) && unit_finished(c, k2, u) implies meets(
        contract_of(d, c.invocations[k2].plan, u),
        sem,
        #[trigger] c.invocations[k2].units[u],
    ) && numbers_stay(
        sem,
        contract_of(d, c.invocations[k2].plan, u),
        c.invocations[k2].units[u],
    ) by {
        assert(c.invocations[k2] == r.invocations[k2]);
        lemma_cut_staged_unit(r, k, k2, u);
        lemma_cut_finished_unit(r, k, k2, u);
        assert(meets(contract_of(d, r.invocations[k2].plan, u), sem, r.invocations[k2].units[u]));
    }
}

/// **The serving assumptions hold of the cut**: of its finished kernel units and of its
/// engine-built ones.
pub proof fn lemma_cut_serving_assumptions(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        unfinished_serving(sem, d, r, k),
    ensures
        kernel_units_ok(sem, d, cut(r, k)),
        host_built_ok(sem, d, cut(r, k)),
{
    lemma_unfinished_serving(sem, d, r, k);
    lemma_cut_kernel_units(sem, d, r, k);
    lemma_cut_host_built(sem, d, r, k);
}

} // verus!
