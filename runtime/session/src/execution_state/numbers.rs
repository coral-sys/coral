//! **A session has nothing tainted if numbers stay numbers in it and every kernel is right**
//! (`lemma_session_untainted`): no value of it faulted, and none was missed, up to the last
//! collected record. So the claim about values covers every token that a client got.
//!
//! An item faults if it stores something that is not a number, or reads such a thing. The second
//! case follows from the first, for the units before: what a unit reads was stored by one of them,
//! or is a leaf (a weight, a request's token, padding), and a leaf is a number. So it is enough to
//! ask of each unit: **if it read numbers, it stored numbers** (`numbers_stay`).
//! `theorem_clean_by_stored` is the induction, over the units of a record (`fold_env`) and over the
//! records (`run_env`), both the core's own.
//!
//! For the units that the host computes this is proved here (`HostKernel::lemma_numbers`). For the
//! GPUs' kernels it is a premise, and so is that each of their results is one that its contract
//! accepts. Neither is shown of a kernel that is served: a contract excuses an item that stored a
//! NaN.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::proved::host_serving::lemma_session_units;
#[cfg(verus_keep_ghost)]
use super::proved::lines::lemma_session_lines;
#[cfg(verus_keep_ghost)]
use super::proved::ops_met::lemma_ops_met;
use super::steps::lines::*;
#[cfg(verus_keep_ghost)]
use super::theorem::{lemma_session_physical, lemma_session_values_facts};
use super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::e2e_serving;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::ran_physical;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::serves::{accepted, lemma_serving_sets};
use coral_runtime_plugin::plugin::backend::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::piece::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::run_miss::lemma_all_meet_taint;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::env_facts::lemma_world_fields;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::pre::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::serve_proof::lemma_serve_invariant_after_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::serve_step::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::sem_of;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::named_holds::run_marks;
use coral_spec::execution::run::*;

verus! {

/// No item of a unit that computes something faulted: it read numbers and stored numbers.
#[verifier::opaque]
pub closed spec fn unit_unfaulted(cx: CodecEnv, d: Deployment, st: PlanInvocation, u: int) -> bool {
    let (k, ev) = (contract_of(d, st.plan, u), st.units[u]);
    k.body.len() > 0 ==> forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) ==> !#[trigger] item_faulted(cx, k, ev, i)
}

/// Every value that `env` names is a number's.
#[verifier::opaque]
pub closed spec fn all_values_unfaulted(env: Env) -> bool {
    forall|id: ValueId| #[trigger] env.contains_key(id) ==> env[id] is Ok
}

// ---------------------------------------------------------------- One unit
/// A unit reads numbers, if all that is named so far are numbers.
proof fn lemma_reads_numbers(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
)
    requires
        binding_ok(w, k, b, ev.args, names, entry(ev)),
        inputs_hold(w.codecs, entry(ev), ev.args, names, k, b, env),
        all_values_unfaulted(env) && 0 <= i < item_count(entry(ev), ev.args, k),
    ensures
        item_inputs(w.codecs, entry(ev), ev.args, k, i) is Some,
{
    assert forall|p: int, j: int|
        #![trigger member_id(entry(ev), ev.args, names, b.inputs[p], i, j)]
        0 <= p < k.inputs.len() && 0 <= j < member_count(
            entry(ev),
            ev.args,
            k.inputs[p],
            i,
        ) implies match member_id(entry(ev), ev.args, names, b.inputs[p], i, j) {
        Some(x) => env.contains_key(x) && env[x] is Ok,
        None => false,
    } by {
        reveal(all_values_unfaulted);
    }
    lemma_item_inputs_some(w, k, b, ev, names, env, i);
}

/// Every unit of `st` met its contract. A wrong result is not excluded by `device_ok`; this asks
/// for none.
#[verifier::opaque]
pub open spec fn units_right(sem: Sem, d: Deployment, st: PlanInvocation) -> bool {
    forall|u: int|
        0 <= u < st.units.len() ==> meets(contract_of(d, st.plan, u), sem, #[trigger] st.units[u])
}

/// So what is named after the unit are numbers too.
proof fn lemma_adds_numbers(
    w: EvaluationContext,
    un: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env: Env,
)
    requires
        binding_ok(w, k, un.binding, ev.args, names, entry(ev)),
        all_values_unfaulted(env),
        k.body.len() > 0 ==> forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, k) ==> !#[trigger] item_tainted(
                sem_of(w),
                k,
                ev,
                i,
            ),
    ensures
        all_values_unfaulted(extend_at(true, w, un, k, ev, names, env)),
{
    let (b, e2) = (un.binding, extend_at(true, w, un, k, ev, names, env));
    assert forall|id: ValueId| #[trigger] e2.contains_key(id) implies e2[id] is Ok by {
        if defines(k, b, ev, names, id) {
            lemma_item_and_body_index_of(k, b, ev, names, id);
            let ib = item_and_body_index_of(k, b, ev, names, id);
            assert(0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len());
            let r = UnitRun { sem: sem_of(w), k, b, ev, names, env };
            assert(run_sound(r, 0, ib.0)) by {
                assert(!follows_the_item_before(w, k, b, ev, names, 0)) by {
                    reveal(follows_the_item_before);
                }
                lemma_piece_starts(w, k, b, ev, names, 0);
                reveal(all_values_unfaulted);
                reveal(run_sound);
                reveal(items_sound);
            }
            lemma_run_unfaulted(w, r, 0, ib.0, ib.1);
            lemma_out_less(r, ib.0, ib.1);
        } else {
            reveal(all_values_unfaulted);
        }
    }
    reveal(all_values_unfaulted);
}

/// An item that read numbers and stored numbers did not fault.
proof fn lemma_item_unfaulted(cx: CodecEnv, k: KernelContract, ev: UnitEvent, i: int)
    requires
        item_inputs(cx, entry(ev), ev.args, k, i) is Some && !output_nonfinite(cx, k, ev, i),
    ensures
        !item_faulted(cx, k, ev, i),
{
}

/// An item that neither faulted nor missed is not tainted.
proof fn lemma_item_untainted(sem: Sem, k: KernelContract, ev: UnitEvent, i: int)
    requires
        !item_faulted(sem.codecs, k, ev, i) && !item_missed(sem, k, ev, i),
    ensures
        !item_tainted(sem, k, ev, i),
{
    hide(item_faulted);
    hide(item_missed);
    reveal(item_tainted);
}

/// An item that read numbers, stored numbers and met its contract neither faulted nor is it
/// tainted.
proof fn lemma_item_right(sem: Sem, k: KernelContract, ev: UnitEvent, i: int)
    requires
        item_inputs(sem.codecs, entry(ev), ev.args, k, i) is Some && !output_nonfinite(
            sem.codecs,
            k,
            ev,
            i,
        ) && !item_missed(sem, k, ev, i),
    ensures
        !item_faulted(sem.codecs, k, ev, i) && !item_tainted(sem, k, ev, i),
{
    lemma_item_unfaulted(sem.codecs, k, ev, i);
    lemma_item_untainted(sem, k, ev, i);
}

/// A unit that read numbers, stored numbers and met its contract has no item that faulted or
/// missed.
proof fn lemma_items_right(sem: Sem, k: KernelContract, ev: UnitEvent)
    requires
        meets(k, sem, ev) && all_int_pre(k, ev) && numbers_stay(sem, k, ev) && k.body.len() > 0,
        forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, k) ==> #[trigger] item_inputs(
                sem.codecs,
                entry(ev),
                ev.args,
                k,
                i,
            ) is Some,
    ensures
        forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, k) ==> !#[trigger] item_faulted(
                sem.codecs,
                k,
                ev,
                i,
            ),
        forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, k) ==> !#[trigger] item_tainted(sem, k, ev, i),
{
    lemma_meets_split(k, sem, ev);
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) implies !#[trigger] item_faulted(
        sem.codecs,
        k,
        ev,
        i,
    ) && !item_tainted(sem, k, ev, i) by {
        assert(item_inputs(sem.codecs, entry(ev), ev.args, k, i) is Some);
        assert(!output_nonfinite(sem.codecs, k, ev, i)) by {
            reveal(numbers_stay);
        }
        assert(!item_missed(sem, k, ev, i));
        lemma_item_right(sem, k, ev, i);
    }
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) implies !#[trigger] item_tainted(
        sem,
        k,
        ev,
        i,
    ) by {
        assert(!item_faulted(sem.codecs, k, ev, i));
    }
}

// ---------------------------------------------------------------- One record
/// What the core says of unit `u` of record `st`, from the values `env` named before the record.
#[verifier::opaque]
pub(super) closed spec fn unit_known(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    u: int,
) -> bool {
    let (k, b, ev) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, st.units[u]);
    &&& inputs_hold(w.codecs, entry(ev), ev.args, st.names, k, b, fold_env(w, d, st, env, u as nat))
    &&& all_int_pre(k, ev) && binding_ok(w, k, b, ev.args, st.names, entry(ev)) && meets(
        k,
        sem_of(w),
        ev,
    )
}

/// `unit_known` holds of every unit of the record.
#[verifier::opaque]
pub(super) closed spec fn units_ready(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
) -> bool {
    forall|u: int| 0 <= u < st.units.len() ==> #[trigger] unit_known(w, d, st, env, u)
}

/// The core gives `units_ready` for every record of a reachable run.
proof fn lemma_units_ready(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_premises(pe, sem, d, r) && k < r.invocations.len(),
        units_right(sem, d, r.invocations[k as int]),
    ensures
        units_ready(
            evaluation_context_of(sem, d, r),
            d,
            r.invocations[k as int],
            run_env(sem, d, r, k),
        ),
{
    let (w, st, env) = (
        evaluation_context_of(sem, d, r),
        r.invocations[k as int],
        run_env(sem, d, r, k),
    );
    lemma_serve_invariant_after_invocations(pe, sem, d, r, k);
    lemma_compose_ready(pe, sem, d, r, k);
    lemma_run_env_pads(pe, sem, d, r, k);
    lemma_compose_units(w, d, st, run_marks(sem, d, r), env);
    lemma_world_fields(sem, d, r);
    assert(sem_of(w) == sem);
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_known(
        w,
        d,
        st,
        env,
        u,
    ) by {
        assert(st.units[u].args == st.args);
        assert(all_int_pre(contract_of(d, st.plan, u), st.units[u]));
        assert(meets(contract_of(d, st.plan, u), sem, st.units[u])) by {
            reveal(units_right);
        }
        reveal(unit_known);
    }
    reveal(units_ready);
}

/// If all values named before unit `u` are numbers, no item of the unit faulted, and all values
/// named after it are numbers too.
proof fn lemma_unit_clean(
    w: EvaluationContext,
    sem: Sem,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    u: int,
)
    requires
        units_ready(w, d, st, env) && sem_of(w) == sem && w.codecs == sem.codecs && 0 <= u
            < st.units.len(),
        all_values_unfaulted(fold_env(w, d, st, env, u as nat)),
        numbers_stay(sem, contract_of(d, st.plan, u), st.units[u]),
    ensures
        all_values_unfaulted(
            extend_at(
                true,
                w,
                plan_unit(d, st.plan, u),
                contract_of(d, st.plan, u),
                st.units[u],
                st.names,
                fold_env(w, d, st, env, u as nat),
            ),
        ),
        unit_unfaulted(sem.codecs, d, st, u),
{
    hide(inputs_hold);
    hide(binding_ok);
    hide(meets);
    hide(all_int_pre);
    hide(extend_at);
    hide(fold_env);
    hide(item_count);
    hide(item_inputs);
    hide(item_faulted);
    let (k, un, ev, before) = (
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u),
        st.units[u],
        fold_env(w, d, st, env, u as nat),
    );
    assert(unit_known(w, d, st, env, u)) by {
        reveal(units_ready);
    }
    reveal(unit_known);
    if k.body.len() > 0 {
        assert forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, k) implies #[trigger] item_inputs(
            sem.codecs,
            entry(ev),
            ev.args,
            k,
            i,
        ) is Some by {
            lemma_reads_numbers(w, k, un.binding, ev, st.names, before, i);
        }
        lemma_items_right(sem, k, ev);
    }
    lemma_adds_numbers(w, un, k, ev, st.names, before);
    reveal(unit_unfaulted);
}

/// **After the record's first `n` units all named values are numbers, and no item of those units
/// faulted.**
proof fn lemma_record_clean(
    w: EvaluationContext,
    sem: Sem,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    n: nat,
)
    requires
        units_ready(w, d, st, env) && all_values_unfaulted(env) && sem_of(w) == sem && w.codecs
            == sem.codecs,
        n <= st.units.len(),
        forall|u: int|
            0 <= u < st.units.len() ==> numbers_stay(
                sem,
                contract_of(d, st.plan, u),
                #[trigger] st.units[u],
            ),
    ensures
        all_values_unfaulted(fold_env(w, d, st, env, n)),
        forall|u: int| 0 <= u < n ==> #[trigger] unit_unfaulted(sem.codecs, d, st, u),
    decreases n,
{
    hide(extend_at);
    if n > 0 {
        let u = n - 1;
        lemma_record_clean(w, sem, d, st, env, u as nat);
        lemma_unit_clean(w, sem, d, st, env, u);
    }
}

// ---------------------------------------------------------------- The run
/// The leaves are numbers.
proof fn lemma_leaves_numbers(d: Deployment, r: Run)
    ensures
        all_values_unfaulted(leaf_env(d, r)),
{
    reveal(all_values_unfaulted);
}

/// All that is named after `k` records are numbers, and each of their units is clean.
proof fn lemma_records_clean(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_premises(pe, sem, d, r) && k <= r.invocations.len(),
        forall|q: int, u: int|
            0 <= q < r.invocations.len() && 0 <= u < r.invocations[q].units.len() ==> numbers_stay(
                sem,
                contract_of(d, r.invocations[q].plan, u),
                #[trigger] r.invocations[q].units[u],
            ),
        forall|q: int|
            0 <= q < r.invocations.len() ==> units_right(sem, d, #[trigger] r.invocations[q]),
    ensures
        all_values_unfaulted(run_env(sem, d, r, k)),
        forall|q: int, u: int|
            0 <= q < k && 0 <= u < r.invocations[q].units.len() ==> #[trigger] unit_unfaulted(
                sem.codecs,
                d,
                r.invocations[q],
                u,
            ),
    decreases k,
{
    if k == 0 {
        lemma_leaves_numbers(d, r);
    } else {
        let m = (k - 1) as nat;
        lemma_records_clean(pe, sem, d, r, m);
        let (w, st, env) = (
            evaluation_context_of(sem, d, r),
            r.invocations[m as int],
            run_env(sem, d, r, m),
        );
        lemma_units_ready(pe, sem, d, r, m);
        lemma_world_fields(sem, d, r);
        assert(sem_of(w) == sem);
        lemma_record_clean(w, sem, d, st, env, st.units.len());
        lemma_run_env_succ(sem, d, r, m);
    }
}

/// **If every unit that read numbers stored numbers, then no item of the run faulted, and none of
/// its values.** The theorem asks nothing of what a unit read.
pub proof fn theorem_clean_by_stored(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
        forall|q: int, u: int|
            0 <= q < r.invocations.len() && 0 <= u < r.invocations[q].units.len() ==> numbers_stay(
                sem,
                contract_of(d, r.invocations[q].plan, u),
                #[trigger] r.invocations[q].units[u],
            ),
        forall|q: int|
            0 <= q < r.invocations.len() ==> units_right(sem, d, #[trigger] r.invocations[q]),
    ensures
        forall|q: int, u: int|
            0 <= q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
                ==> #[trigger] unit_unfaulted(sem.codecs, d, r.invocations[q], u),
        run_faults(sem.codecs, d, r) == ISet::<ValueId>::empty(),
{
    lemma_records_clean(pe, sem, d, r, r.invocations.len());
    lemma_no_faults(sem.codecs, d, r);
}

/// No item faulted, so no value did.
proof fn lemma_no_faults(cx: CodecEnv, d: Deployment, r: Run)
    requires
        forall|q: int, u: int|
            0 <= q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
                ==> #[trigger] unit_unfaulted(cx, d, r.invocations[q], u),
    ensures
        run_faults(cx, d, r) == ISet::<ValueId>::empty(),
{
    assert forall|id: ValueId| !run_faults(cx, d, r).contains(id) by {
        if run_faults(cx, d, r).contains(id) {
            let k = choose|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_faults(
                    cx,
                    d,
                    r.invocations[k],
                ).contains(id);
            let st = r.invocations[k];
            let u = choose|u: int|
                0 <= u < st.units.len() && #[trigger] unit_faults(
                    cx,
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                ).contains(id);
            let (c, ev) = (contract_of(d, st.plan, u), st.units[u]);
            assert(unit_faults(cx, c, plan_unit(d, st.plan, u).binding, ev, st.names).contains(id));
            let ib = choose|ib: (int, int)|
                0 <= ib.0 < item_count(entry(ev), ev.args, c) && 0 <= ib.1 < c.body.len()
                    && item_faulted(cx, c, ev, ib.0) && #[trigger] body_value_id(
                    entry(ev),
                    ev.args,
                    st.names,
                    plan_unit(d, st.plan, u).binding,
                    ib.0,
                    ib.1,
                ) == Some(id);
            assert(unit_unfaulted(cx, d, st, u));
            reveal(unit_unfaulted);
            assert(item_faulted(cx, c, ev, ib.0));
        }
    }
    assert(run_faults(cx, d, r) =~= ISet::<ValueId>::empty());
}

// ---------------------------------------------------------------- A session
/// **The session gives the core's premises for its run up to the last collected record.**
pub(super) proof fn lemma_cut_ready<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>, w: Served, k: nat)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w) && k + 1 == s.reads.collected(),
        ran_physical(s.session(), w.d, w.r) && device_ok(w.sem, w.d, w.r),
    ensures
        k < w.r.invocations.len() && serve_premises(
            s.path.startup().served().pe(),
            w.sem,
            w.d,
            cut(w.r, k),
        ),
        unfinished_serving(w.sem, w.d, w.r, k),
{
    let (h, o, v) = (s.session(), s.path.startup(), s.path.startup().served());
    let (rule, startup) = (
        o.step_rule(),
        (o.spec_opened_plans().spec_checked_checkpoint(), o.opened_from().load_plan, ck),
    );
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_session_physical::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_session_values_facts::<P, L, R, F, B, K, W>(s, w, k, ck);
    assert(accepted::<L, R>(v, rule) && ck.model == v.model() && startup.0.checked::<F, L::Codecs>(
        v.model(),
        v.raw(),
        startup.1,
        ck.files,
        ck.pins,
    )) by {
        reveal(startup_facts);
    }
    lemma_serving_sets::<L, R, B, K, F>(v, rule, h, startup, w, k);
    reveal(e2e_serving);
    lemma_cut_serving(w.sem, w.d, w.r, k);
    lemma_pre_intro(v.pe(), w.sem, w.d, cut(w.r, k));
}

/// Every unit of a collected record is finished.
proof fn lemma_units_finished(d: Deployment, r: Run, k: nat, q: int, u: int)
    requires
        invocations_complete(d, r, k as int) && 0 <= q <= k && q < r.invocations.len() && 0 <= u
            < r.invocations[q].units.len(),
    ensures
        unit_finished(r, q, u),
{
    reveal(unit_finished);
    lemma_invocations_complete(d, r, k as int);
    assert forall|j: int|
        0 <= j < r.invocations[q].units[u].events.len() implies #[trigger] event_finished(
        r,
        q,
        u,
        j,
    ) by {
        lemma_event_op(d, r, k as int, q, u, j);
        let i = choose|i: int|
            0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == q && r.trace.ops[i].unit
                == u && r.trace.ops[i].local == j;
        assert(finished(r.trace.ops[i]));
        reveal(event_finished);
    }
}

/// **The units that no GPU kernel ran need no premise**: each met its contract, by the engine's own
/// proof, and numbers stay numbers in it.
proof fn lemma_engine_units<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>, w: Served, k: nat)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w) && k + 1 == s.reads.collected(),
        ran_physical(s.session(), w.d, w.r) && device_ok(w.sem, w.d, w.r),
    ensures
        forall|q: int, u: int|
            0 <= q <= k && q < w.r.invocations.len() && 0 <= u < w.r.invocations[q].units.len()
                && unit_engine_built(w.d, w.r, q, u) ==> meets(
                contract_of(w.d, w.r.invocations[q].plan, u),
                w.sem,
                #[trigger] w.r.invocations[q].units[u],
            ),
        forall|q: int, u: int|
            0 <= q <= k && q < w.r.invocations.len() && 0 <= u < w.r.invocations[q].units.len() && (
            unit_host_built(w.d, w.r.invocations[q].plan, u) || contract_of(
                w.d,
                w.r.invocations[q].plan,
                u,
            ).body.len() == 0) ==> numbers_stay(
                w.sem,
                contract_of(w.d, w.r.invocations[q].plan, u),
                #[trigger] w.r.invocations[q].units[u],
            ),
{
    let (d, r) = (w.d, w.r);
    lemma_cut_ready::<P, L, R, F, B, K, W>(s, ck, w, k);
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_session_physical::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_ops_met::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_session_units::<P, L, R, F, B, K, W>(s, w, k);
    assert(invocations_complete(d, r, k as int)) by {
        reveal(unfinished_serving);
        reveal(unfinished_physical);
    }
    assert(host_built_ok_through(w.sem, d, r, k)) by {
        reveal(unfinished_serving);
    }
    assert forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
            && unit_engine_built(d, r, q, u) implies meets(
        contract_of(d, r.invocations[q].plan, u),
        w.sem,
        #[trigger] r.invocations[q].units[u],
    ) by {
        lemma_units_finished(d, r, k, q, u);
        reveal(host_built_ok_through);
    }
    assert forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len() && (
        unit_host_built(d, r.invocations[q].plan, u) || contract_of(
            d,
            r.invocations[q].plan,
            u,
        ).body.len() == 0) implies numbers_stay(
        w.sem,
        contract_of(d, r.invocations[q].plan, u),
        #[trigger] r.invocations[q].units[u],
    ) by {
        lemma_units_finished(d, r, k, q, u);
        if unit_host_built(d, r.invocations[q].plan, u) {
            reveal(host_built_ok_through);
        } else {
            reveal(numbers_stay);
        }
    }
}

/// **Nothing of the session is tainted, up to the last collected record**, if each GPU kernel's
/// result was one that its contract accepts and numbers stayed numbers in it.
pub(super) proof fn lemma_session_untainted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>, w: Served, k: nat)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w) && k + 1 == s.reads.collected(),
        ran_physical(s.session(), w.d, w.r) && device_ok(w.sem, w.d, w.r),
        forall|q: int, u: int|
            0 <= q <= k && q < w.r.invocations.len() && 0 <= u < w.r.invocations[q].units.len()
                && !unit_engine_built(w.d, w.r, q, u) && unit_finished(w.r, q, u) ==> meets(
                contract_of(w.d, w.r.invocations[q].plan, u),
                w.sem,
                #[trigger] w.r.invocations[q].units[u],
            ),
        forall|q: int, u: int|
            0 <= q <= k && q < w.r.invocations.len() && 0 <= u < w.r.invocations[q].units.len()
                && !unit_host_built(w.d, w.r.invocations[q].plan, u) && contract_of(
                w.d,
                w.r.invocations[q].plan,
                u,
            ).body.len() > 0 ==> numbers_stay(
                w.sem,
                contract_of(w.d, w.r.invocations[q].plan, u),
                #[trigger] w.r.invocations[q].units[u],
            ),
    ensures
        run_taint(w.sem, w.d, cut(w.r, k)) == ISet::<ValueId>::empty(),
{
    let (pe, c) = (s.path.startup().served().pe(), cut(w.r, k));
    lemma_cut_ready::<P, L, R, F, B, K, W>(s, ck, w, k);
    lemma_cut_parts(w.r, k);
    lemma_engine_units::<P, L, R, F, B, K, W>(s, ck, w, k);
    assert(invocations_complete(w.d, w.r, k as int)) by {
        reveal(unfinished_serving);
        reveal(unfinished_physical);
    }
    assert forall|q: int, u: int|
        0 <= q < c.invocations.len() && 0 <= u < c.invocations[q].units.len() implies numbers_stay(
        w.sem,
        contract_of(w.d, c.invocations[q].plan, u),
        #[trigger] c.invocations[q].units[u],
    ) && meets(contract_of(w.d, c.invocations[q].plan, u), w.sem, c.invocations[q].units[u]) by {
        assert(c.invocations[q] == w.r.invocations[q]);
        assert(w.r.invocations[q].units[u] == c.invocations[q].units[u]);
        lemma_units_finished(w.d, w.r, k, q, u);
    }
    assert forall|q: int| 0 <= q < c.invocations.len() implies units_right(
        w.sem,
        w.d,
        #[trigger] c.invocations[q],
    ) by {
        reveal(units_right);
        assert forall|u: int| 0 <= u < c.invocations[q].units.len() implies meets(
            contract_of(w.d, c.invocations[q].plan, u),
            w.sem,
            #[trigger] c.invocations[q].units[u],
        ) by {}
    }
    theorem_clean_by_stored(pe, w.sem, w.d, c);
    assert(reachable(w.sem, w.d, c) && seal_physical(w.d)) by {
        reveal(serve_premises);
    }
    lemma_all_meet_taint(w.sem, w.d, c);
}

} // verus!
