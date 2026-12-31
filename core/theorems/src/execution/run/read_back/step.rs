//! **One invocation more over the seen run** (`lemma_seen_step`): what the first `k` invocations
//! left is what invocation `k` finds, and `lemma_seen_invocation` takes it from there. The facts
//! about memory are those of `serve_step.rs`, said of the leaves as memory holds them.
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_induct::defined_before;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::record::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::unit::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::points::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::pre::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::serve_step::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Each read word has the length of its value, and none is of a padding step: each was read through
/// an exit of its invocation.
pub proof fn lemma_words_sized(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
)
    requires
        serve_premises(pe, sem, d, r),
        reads_backed(sem, d, r, rd),
    ensures
        words_sized(d, r, a, rd),
{
    reveal(words_sized);
    assert forall|id: ValueId| (#[trigger] word_out(rd, a, id)) is Some implies word_out(
        rd,
        a,
        id,
    )->0.len() == (optimized_graph(d).lens)(id) && !is_pad(
        optimized_graph(d),
        r.step_graph,
        id.step,
    ) by {
        let e = lemma_word_out(rd, a, id);
        reveal(reads_backed);
        assert(emission_backed(sem.codecs, d, r, rd[e]));
        lemma_pre_not_pad(pe, sem, d, r, rd[e].invocation as int, id.step);
    }
}

/// The leaves as held keep the run's leaf values.
proof fn lemma_held_leaves(d: Deployment, r: Run, a: TokenSources, rd: Seq<Emission>, env: Env)
    requires
        kept(leaf_env(d, seen_run(r, a, rd)), env),
    ensures
        kept(leaf_env(d, r), as_held(d, r, a, env)),
{
    let (l, z) = (leaf_env(d, r), leaf_env(d, seen_run(r, a, rd)));
    lemma_seen_rest(r, a, rd);
    assert forall|id: ValueId| #[trigger] l.contains_key(id) implies as_held(
        d,
        r,
        a,
        env,
    ).contains_key(id) && as_held(d, r, a, env)[id] == l[id] by {
        lemma_seen_leaf(r, a, rd, id);
        assert(z.contains_key(id));
        assert(env.contains_key(id));
    }
}

/// The seen run has the run's leaves, each with a value.
pub proof fn lemma_leaf_keys(d: Deployment, r: Run, a: TokenSources, rd: Seq<Emission>)
    ensures
        forall|id: ValueId| #[trigger]
            leaf_env(d, seen_run(r, a, rd)).contains_key(id) == leaf_env(d, r).contains_key(id),
{
    lemma_seen_rest(r, a, rd);
    assert forall|id: ValueId| #[trigger]
        leaf_env(d, seen_run(r, a, rd)).contains_key(id) == leaf_env(d, r).contains_key(id) by {
        lemma_seen_leaf(r, a, rd, id);
    }
}

/// Invocation `k`'s entry facts hold of what the first `k` invocations left, with the leaves as
/// held.
proof fn lemma_seen_entry(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    k: nat,
)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        seen_inv(sem, d, r, a, rd, k),
    ensures
        entry_holds(
            sem.codecs,
            d,
            r.invocations[k as int],
            as_held(d, r, a, seen_env(sem, d, r, a, rd, k)),
        ),
{
    let cx = sem.codecs;
    let held = as_held(d, r, a, seen_env(sem, d, r, a, rd, k));
    let ki = k as int;
    let st = r.invocations[ki];
    reveal(seen_inv);
    lemma_held_leaves(d, r, a, rd, seen_env(sem, d, r, a, rd, k));
    assert forall|x: int| 0 <= x < d.plans[st.plan as int].entry.len() implies holds(
        cx,
        invocation_entry(st),
        st.args,
        st.names,
        #[trigger] d.plans[st.plan as int].entry[x],
        held,
    ) by {
        assert(entry_of(d, r, ki) == d.plans[st.plan as int].entry);
        lemma_pre_sourced(pe, sem, d, r, ki, x);
        let f = entry_of(d, r, ki)[x];
        if is_ingress_assert(d, f) && arrives(d, r, ki, f) {
            lemma_pre_ingress(pe, sem, d, r, ki, x);
            lemma_holds_mono(cx, invocation_entry(st), st.args, st.names, f, leaf_env(d, r), held);
        } else if ki == 0 && !(f is Stores) {
            lemma_pre_startup(pe, sem, d, r, x);
            lemma_holds_int(
                no_codecs(),
                cx,
                invocation_entry(st),
                st.args,
                IMap::empty(),
                st.names,
                f,
                IMap::empty(),
                held,
            );
        } else {
            lemma_entry_carried(d, r, ki, x);
            if !(exists|j: int, y: int|
                0 <= j < ki && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(
                    d,
                    r,
                    j,
                    y,
                    ki,
                    x,
                )) {
                lemma_pre_points(pe, sem, d, r, ki, x, held);
            } else {
                let (j, y) = choose|j: int, y: int|
                    0 <= j < ki && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(
                        d,
                        r,
                        j,
                        y,
                        ki,
                        x,
                    );
                assert(holds(
                    cx,
                    invocation_exit(r.invocations[j]),
                    r.invocations[j].args,
                    r.invocations[j].names,
                    exit_of(d, r, j)[y],
                    held,
                ));
                lemma_pre_carry(pe, sem, d, r, j, y, ki, x, held);
            }
        }
    }
}

/// Invocation `k` defines no value that is there already.
proof fn lemma_seen_fresh(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    k: nat,
)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        seen_inv(sem, d, r, a, rd, k),
    ensures
        invocation_fresh(d, r.invocations[k as int], seen_env(sem, d, r, a, rd, k)),
{
    let env = seen_env(sem, d, r, a, rd, k);
    let ki = k as int;
    let st = r.invocations[ki];
    reveal(seen_inv);
    assert forall|u: int, id: ValueId|
        0 <= u < st.units.len() && #[trigger] defines(
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        ) implies !env.contains_key(id) by {
        lemma_defined_in_invocation(pe, sem, d, r, ki, u, id);
        if env.contains_key(id) {
            let j = choose|j: int| 0 <= j < k && #[trigger] in_invocation(r, j, id.step);
            lemma_pre_unique(pe, sem, d, r, j, ki, id.step);
        }
    }
}

/// Every padding value is there from the start.
proof fn lemma_seen_pads(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    env: Env,
)
    requires
        serve_premises(pe, sem, d, r),
        kept(leaf_env(d, seen_run(r, a, rd)), env),
    ensures
        pads_present(evaluation_context_of(sem, d, r), env),
{
    hide(optimized_graph);
    lemma_world_fields(sem, d, r);
    lemma_pre_kinds(pe, sem, d, r);
    lemma_leaf_keys(d, r, a, rd);
    assert forall|id: ValueId|
        #![trigger instantiated(evaluation_context_of(sem, d, r).operator_graph, evaluation_context_of(sem, d, r).step_graph, id)]
        instantiated(optimized_graph(d), r.step_graph, id) && is_pad(
            optimized_graph(d),
            r.step_graph,
            id.step,
        ) implies env.contains_key(id) by {
        assert(optimized_graph(d).nodes.contains_key(id.node));
        assert(leaf_env(d, r).contains_key(id));
        assert(leaf_env(d, seen_run(r, a, rd)).contains_key(id));
    }
}

/// Under the invariant, the seen run explains the valuation, and its leaves are in it.
proof fn lemma_seen_explained(
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    k: nat,
)
    requires
        seen_inv(sem, d, r, a, rd, k),
    ensures
        explains(
            evaluation_context_of(sem, d, seen_run(r, a, rd)),
            run_taint(sem, d, r),
            seen_env(sem, d, r, a, rd, k),
        ),
        kept(leaf_env(d, seen_run(r, a, rd)), seen_env(sem, d, r, a, rd, k)),
{
    reveal(seen_inv);
}

/// What invocation `k` is, in the run as it was: the first half of `invocation_ready`.
#[verifier::opaque]
spec fn invocation_ground(sn: ReadRun, k: int) -> bool {
    let (w, st, taint) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        sn.r.invocations[k],
        run_taint(sn.sem, sn.d, sn.r),
    );
    &&& 0 <= k < sn.r.invocations.len() && seal(sn.sem.policy, sn.d) && step_graph_wf(
        sn.r.step_graph,
    )
    &&& invocation_shape_ok(sn.d, st) && invocation_args_ok(sn.d, st) && invocation_names_ok(
        w,
        sn.d,
        st,
    ) && invocation_framed(sn.sem, sn.d, st)
    &&& invocation_taint(sn.sem, sn.d, st).subset_of(taint)
    &&& explains(w, taint, leaf_env(sn.d, sn.r))
}

proof fn lemma_invocation_ground(pe: SemanticsEnv, sn: ReadRun, k: int)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r),
        0 <= k < sn.r.invocations.len(),
    ensures
        invocation_ground(sn, k),
{
    lemma_pre_world(pe, sn.sem, sn.d, sn.r);
    lemma_pre_invocation(pe, sn.sem, sn.d, sn.r, k);
    lemma_pre_leaves(pe, sn.sem, sn.d, sn.r);
    lemma_invocation_taint_sub(sn.sem, sn.d, sn.r, k);
    reveal(invocation_ground);
}

/// What the valuation `env` before invocation `k` says of the seen run and of the invocation's
/// entry: the other half.
#[verifier::opaque]
spec fn invocation_before(sn: ReadRun, k: int, env: Env) -> bool {
    let (w, st) = (evaluation_context_of(sn.sem, sn.d, sn.r), sn.r.invocations[k]);
    &&& explains(
        evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
        run_taint(sn.sem, sn.d, sn.r),
        env,
    )
    &&& entry_holds(sn.sem.codecs, sn.d, st, as_held(sn.d, sn.r, sn.a, env))
    &&& invocation_fresh(sn.d, st, env)
    &&& pads_present(w, env)
}

proof fn lemma_invocation_before(pe: SemanticsEnv, sn: ReadRun, k: nat)
    requires
        serve_premises(pe, sn.sem, sn.d, sn.r),
        k < sn.r.invocations.len(),
        seen_inv(sn.sem, sn.d, sn.r, sn.a, sn.rd, k),
    ensures
        invocation_before(sn, k as int, seen_env(sn.sem, sn.d, sn.r, sn.a, sn.rd, k)),
{
    hide(explains);
    hide(entry_holds);
    hide(invocation_fresh);
    hide(pads_present);
    hide(as_held);
    lemma_seen_entry(pe, sn.sem, sn.d, sn.r, sn.a, sn.rd, k);
    lemma_seen_fresh(pe, sn.sem, sn.d, sn.r, sn.a, sn.rd, k);
    lemma_seen_explained(sn.sem, sn.d, sn.r, sn.a, sn.rd, k);
    lemma_seen_pads(
        pe,
        sn.sem,
        sn.d,
        sn.r,
        sn.a,
        sn.rd,
        seen_env(sn.sem, sn.d, sn.r, sn.a, sn.rd, k),
    );
    reveal(invocation_before);
}

/// `invocation_ready` from its two halves.
proof fn lemma_invocation_intro(sn: ReadRun, k: int, env: Env)
    requires
        invocation_ground(sn, k),
        invocation_before(sn, k, env),
    ensures
        invocation_ready(sn, k, run_taint(sn.sem, sn.d, sn.r), env),
{
    hide(invocation_names_ok);
    hide(invocation_shape_ok);
    hide(invocation_args_ok);
    hide(seal);
    hide(step_graph_wf);
    hide(explains);
    hide(entry_holds);
    hide(invocation_fresh);
    hide(pads_present);
    hide(as_held);
    reveal(invocation_ground);
    reveal(invocation_before);
    reveal(invocation_ready);
}

/// Invocation `k` has all that `lemma_seen_invocation` asks.
proof fn lemma_seen_ready(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    k: nat,
)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        seen_inv(sem, d, r, a, rd, k),
    ensures
        invocation_ready(
            ReadRun { sem, d, r, a, rd },
            k as int,
            run_taint(sem, d, r),
            seen_env(sem, d, r, a, rd, k),
        ),
{
    let sn = ReadRun { sem, d, r, a, rd };
    lemma_invocation_ground(pe, sn, k as int);
    lemma_invocation_before(pe, sn, k);
    lemma_invocation_intro(sn, k as int, seen_env(sem, d, r, a, rd, k));
}

/// More values, more held values.
proof fn lemma_held_kept(d: Deployment, r: Run, a: TokenSources, env: Env, env1: Env)
    requires
        kept(env, env1),
    ensures
        kept(as_held(d, r, a, env), as_held(d, r, a, env1)),
{
    let (h, h1) = (as_held(d, r, a, env), as_held(d, r, a, env1));
    assert forall|id: ValueId| #[trigger] h.contains_key(id) implies h1.contains_key(id) && h1[id]
        == h[id] by {
        assert(env.contains_key(id));
    }
}

/// Every value after invocation `k` is a leaf or of one of the first `k + 1` invocations: `env1`
/// has the values of `env` and those that the invocation's units define.
proof fn lemma_names_recorded(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: nat,
    env: Env,
    env1: Env,
)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        forall|id: ValueId| #[trigger]
            env.contains_key(id) ==> leaf_env(d, r).contains_key(id) || exists|j: int|
                0 <= j < k && #[trigger] in_invocation(r, j, id.step),
        forall|id: ValueId| #[trigger]
            env1.contains_key(id) ==> env.contains_key(id) || defined_before(
                d,
                r.invocations[k as int],
                r.invocations[k as int].units.len(),
                id,
            ),
    ensures
        forall|id: ValueId| #[trigger]
            env1.contains_key(id) ==> leaf_env(d, r).contains_key(id) || exists|j: int|
                0 <= j < k + 1 && #[trigger] in_invocation(r, j, id.step),
{
    let (ki, st) = (k as int, r.invocations[k as int]);
    assert forall|id: ValueId| #[trigger] env1.contains_key(id) implies leaf_env(d, r).contains_key(
        id,
    ) || exists|j: int| 0 <= j < k + 1 && #[trigger] in_invocation(r, j, id.step) by {
        if env.contains_key(id) {
            if !leaf_env(d, r).contains_key(id) {
                let j = choose|j: int| 0 <= j < k && #[trigger] in_invocation(r, j, id.step);
                assert(in_invocation(r, j, id.step));
            }
        } else {
            let u = choose|u: int|
                0 <= u < st.units.len() && #[trigger] defines(
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                    id,
                );
            lemma_defined_in_invocation(pe, sem, d, r, ki, u, id);
            assert(in_invocation(r, ki, id.step));
        }
    }
}

/// `env1` has every value that the first `k + 1` invocations define, if `env` has those of the
/// first `k` and `env1` adds those of invocation `k`.
proof fn lemma_defined_next(d: Deployment, r: Run, k: nat, env: Env, env1: Env)
    requires
        k < r.invocations.len(),
        forall|j: int, u: int, id: ValueId|
            0 <= j < k && 0 <= u < r.invocations[j].units.len() && #[trigger] defines(
                contract_of(d, r.invocations[j].plan, u),
                plan_unit(d, r.invocations[j].plan, u).binding,
                r.invocations[j].units[u],
                r.invocations[j].names,
                id,
            ) ==> env.contains_key(id),
        forall|id: ValueId| #[trigger]
            env1.contains_key(id) <==> env.contains_key(id) || defined_before(
                d,
                r.invocations[k as int],
                r.invocations[k as int].units.len(),
                id,
            ),
    ensures
        forall|j: int, u: int, id: ValueId|
            0 <= j < k + 1 && 0 <= u < r.invocations[j].units.len() && #[trigger] defines(
                contract_of(d, r.invocations[j].plan, u),
                plan_unit(d, r.invocations[j].plan, u).binding,
                r.invocations[j].units[u],
                r.invocations[j].names,
                id,
            ) ==> env1.contains_key(id),
{
    assert forall|j: int, u: int, id: ValueId|
        0 <= j < k + 1 && 0 <= u < r.invocations[j].units.len() && #[trigger] defines(
            contract_of(d, r.invocations[j].plan, u),
            plan_unit(d, r.invocations[j].plan, u).binding,
            r.invocations[j].units[u],
            r.invocations[j].names,
            id,
        ) implies env1.contains_key(id) by {
        if j < k {
            assert(env.contains_key(id));
        } else {
            assert(defined_before(
                d,
                r.invocations[k as int],
                r.invocations[k as int].units.len(),
                id,
            ));
        }
    }
}

/// `seen_inv`, from its parts.
proof fn lemma_inv_from(
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    k: nat,
    env: Env,
)
    requires
        env == seen_env(sem, d, r, a, rd, k),
        explains(evaluation_context_of(sem, d, seen_run(r, a, rd)), run_taint(sem, d, r), env)
            && kept(leaf_env(d, seen_run(r, a, rd)), env),
        forall|id: ValueId| #[trigger]
            env.contains_key(id) ==> leaf_env(d, r).contains_key(id) || exists|j: int|
                0 <= j < k && #[trigger] in_invocation(r, j, id.step),
        forall|j: int, y: int|
            #![trigger exit_of(d, r, j)[y]]
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() ==> holds(
                sem.codecs,
                invocation_exit(r.invocations[j]),
                r.invocations[j].args,
                r.invocations[j].names,
                exit_of(d, r, j)[y],
                as_held(d, r, a, env),
            ),
        forall|j: int, u: int, id: ValueId|
            0 <= j < k && 0 <= u < r.invocations[j].units.len() && #[trigger] defines(
                contract_of(d, r.invocations[j].plan, u),
                plan_unit(d, r.invocations[j].plan, u).binding,
                r.invocations[j].units[u],
                r.invocations[j].names,
                id,
            ) ==> env.contains_key(id),
    ensures
        seen_inv(sem, d, r, a, rd, k),
{
    reveal(seen_inv);
}

/// **One invocation more**: what holds of the seen run after `k` invocations holds after `k + 1`.
pub proof fn lemma_seen_step(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    k: nat,
)
    requires
        seen_asks(pe, sem, d, r, a, rd),
        k < r.invocations.len(),
        seen_inv(sem, d, r, a, rd, k),
    ensures
        seen_inv(sem, d, r, a, rd, k + 1),
{
    lemma_pre_intro(pe, sem, d, r);
    lemma_words_sized(pe, sem, d, r, a, rd);
    lemma_seen_ready(pe, sem, d, r, a, rd, k);
    let (cx, ki, st, taint) = (sem.codecs, k as int, r.invocations[k as int], run_taint(sem, d, r));
    let (env, env1) = (seen_env(sem, d, r, a, rd, k), seen_env(sem, d, r, a, rd, k + 1));
    lemma_seen_invocation(ReadRun { sem, d, r, a, rd }, ki, taint, env);
    assert(env1 == seen_fold(ReadRun { sem, d, r, a, rd }, st, env, st.units.len()));
    lemma_submap_kept(env, env1);
    lemma_held_kept(d, r, a, env, env1);
    reveal(seen_inv);
    lemma_kept_trans(leaf_env(d, seen_run(r, a, rd)), env, env1);
    lemma_names_recorded(pe, sem, d, r, k, env, env1);
    let (held, held1) = (as_held(d, r, a, env), as_held(d, r, a, env1));
    assert forall|j: int, y: int|
        #![trigger exit_of(d, r, j)[y]]
        0 <= j < k + 1 && 0 <= y < exit_of(d, r, j).len() implies holds(
        cx,
        invocation_exit(r.invocations[j]),
        r.invocations[j].args,
        r.invocations[j].names,
        exit_of(d, r, j)[y],
        held1,
    ) by {
        if j < ki {
            assert(holds(
                cx,
                invocation_exit(r.invocations[j]),
                r.invocations[j].args,
                r.invocations[j].names,
                exit_of(d, r, j)[y],
                held,
            ));
            lemma_holds_mono(
                cx,
                invocation_exit(r.invocations[j]),
                r.invocations[j].args,
                r.invocations[j].names,
                exit_of(d, r, j)[y],
                held,
                held1,
            );
        } else {
            assert(exit_of(d, r, j) == d.plans[st.plan as int].exit);
        }
    }
    lemma_defined_next(d, r, k, env, env1);
    lemma_inv_from(sem, d, r, a, rd, k + 1, env1);
}

} // verus!
